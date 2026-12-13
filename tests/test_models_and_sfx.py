"""Tests for the model downloader, LaMa letterboxing, and SFX helpers. Synthetic data only."""
import hashlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import config as cfg_mod  # noqa: E402
from core import inpaint as ip  # noqa: E402
from core import sfx  # noqa: E402


# ------------------------------------------------------------------ downloader
class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture()
def downloader(tmp_path, monkeypatch):
    payload = b"pretend this is an onnx model" * 100
    monkeypatch.setattr(cfg_mod, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(cfg_mod.urllib.request, "urlopen", lambda *a, **k: FakeResp(payload))
    spec = {"label": "t", "size_hint": "-", "files": {"m.onnx": "https://example.invalid/m.onnx"},
            "sha256": {"m.onnx": hashlib.sha256(payload).hexdigest()}}
    monkeypatch.setitem(cfg_mod.MODEL_SPECS, "fake_model", spec)
    return tmp_path / "fake_model", spec, payload


def test_download_accepts_the_pinned_checksum(downloader):
    folder, spec, payload = downloader
    cfg_mod.download_model("fake_model")
    assert (folder / "m.onnx").read_bytes() == payload
    assert not (folder / "m.onnx.part").exists()


def test_download_rejects_a_corrupted_payload_and_cleans_up(downloader):
    folder, spec, payload = downloader
    spec["sha256"]["m.onnx"] = "0" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        cfg_mod.download_model("fake_model")
    assert not (folder / "m.onnx").exists()
    assert not (folder / "m.onnx.part").exists()


def test_download_replaces_a_tampered_existing_file(downloader):
    folder, spec, payload = downloader
    folder.mkdir(parents=True)
    (folder / "m.onnx").write_bytes(b"tampered")
    cfg_mod.download_model("fake_model")
    assert (folder / "m.onnx").read_bytes() == payload


def test_every_pinned_model_has_a_sha256_for_each_file():
    for key, spec in cfg_mod.MODEL_SPECS.items():
        for fn in spec["files"]:
            h = (spec.get("sha256") or {}).get(fn, "")
            assert len(h) == 64 and int(h, 16) >= 0, f"{key}/{fn} has no valid SHA-256"


# ------------------------------------------------------------------ LaMa letterbox
class StubLama:
    """Stands in for the ONNX session. Records what it was fed and paints the hole red."""
    def __init__(self, out_scale=255.0, paint=True):
        self.out_scale = out_scale
        self.paint = paint
        self.seen = None

    class _In:
        def __init__(self, name):
            self.name = name

    def get_inputs(self):
        return [self._In("image"), self._In("mask")]

    def run(self, _outs, feed):
        img, msk = feed["image"], feed["mask"]
        self.seen = (img.copy(), msk.copy())
        out = img.copy()
        if self.paint:
            hole = msk[0, 0] > 0.5
            out[0, 0][hole], out[0, 1][hole], out[0, 2][hole] = 1.0, 0.0, 0.0
        return [out * self.out_scale]


def crop_and_mask(h, w, fill):
    img = np.full((h, w, 3), fill, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[h // 2 - 5:h // 2 + 5, w // 2 - 20:w // 2 + 20] = 255  # a 40x10 hole
    return img, mask


@pytest.mark.parametrize("h,w", [(100, 400), (400, 100), (250, 250)])
def test_letterbox_keeps_aspect_ratio_and_shape(monkeypatch, h, w):
    stub = StubLama()
    monkeypatch.setattr(ip, "_get_lama_session", lambda *a, **k: stub)
    img, mask = crop_and_mask(h, w, 200)
    out = ip._lama_letterbox_inpaint(img, mask, size=512)
    assert out.shape == (h, w, 3) and out.dtype == np.uint8
    # What the model saw: the 40x10 hole must still be 4:1, i.e. the crop was padded, not stretched.
    _img, m = stub.seen
    ys, xs = np.where(m[0, 0] > 0.5)
    box_w, box_h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert box_w / box_h == pytest.approx(4.0, rel=0.15)
    assert m.shape == (1, 1, 512, 512)


def test_letterbox_fills_only_the_hole(monkeypatch):
    monkeypatch.setattr(ip, "_get_lama_session", lambda *a, **k: StubLama())
    img, mask = crop_and_mask(100, 400, 200)
    out = ip._lama_letterbox_inpaint(img, mask, size=512)
    rgb_in = img[:, :, ::-1]
    far = mask == 0
    far[40:60, 160:240] = False  # ignore the hole's soft resampled edge
    assert np.abs(out.astype(int) - rgb_in.astype(int))[far].max() <= 2
    assert out[50, 200, 0] > 240 and out[50, 200, 1] < 15  # the hole came back red


def test_zero_to_one_models_are_scaled_up(monkeypatch):
    monkeypatch.setattr(ip, "_get_lama_session", lambda *a, **k: StubLama(out_scale=1.0))
    img, mask = crop_and_mask(100, 400, 200)
    out = ip._lama_letterbox_inpaint(img, mask, size=512)
    assert out[10, 10].max() >= 190  # 200 stayed about 200, not 0.78


def test_nearly_black_crop_does_not_turn_white(monkeypatch):
    """A tiny output maximum on a dark panel must not be mistaken for a 0..1 model."""
    monkeypatch.setattr(ip, "_get_lama_session", lambda *a, **k: StubLama(out_scale=255.0, paint=False))
    img, mask = crop_and_mask(100, 400, 1)  # almost black: values of 1, not 0
    out = ip._lama_letterbox_inpaint(img, mask, size=512)
    assert out[10, 10].max() <= 3


# ------------------------------------------------------------------ SFX
@pytest.mark.parametrize("word,role", [
    ("BOOM", "impact"), ("쾅", "impact"), ("WHOOSH", "motion"), ("휘익", "motion"),
    ("SMILE", "soft"), ("CLICK", "mech"), ("CREAK", "horror"), ("HELLO THERE", "dialogue"),
])
def test_offline_sfx_classification(word, role):
    assert sfx.classify_sfx(word, None) == role


def test_valid_llm_tag_wins_and_garbage_tag_is_ignored():
    assert sfx.classify_sfx("HELLO", "horror") == "horror"
    assert sfx.classify_sfx("BOOM", "<img src=x onerror=alert(1)>") == "impact"


def test_sampled_style_finds_fill_colour():
    img = np.full((80, 200, 3), 255, np.uint8)
    img[30:50, 20:180] = (200, 30, 30)  # a solid red bar standing in for lettering
    mask = np.zeros((80, 200), np.uint8)
    mask[30:50, 20:180] = 255
    style = sfx.sample_style(mask, img)
    fill = style.get("fill") if isinstance(style, dict) else getattr(style, "fill", None)
    assert fill is not None
    assert all(abs(int(a) - b) <= 10 for a, b in zip(fill, (200, 30, 30)))


def test_a_dropped_in_manga_lama_wins_over_the_downloaded_one():
    from core import inpaint
    assert inpaint.LAMA_FILE_PREFERENCE[0] == "lama_manga.onnx"
    assert "lama_fp32.onnx" in inpaint.LAMA_FILE_PREFERENCE
