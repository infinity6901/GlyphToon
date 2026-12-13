"""Regression tests for bugs found while polishing 1.4.

Run:  python -m pytest -q tests/
Synthetic images only — no copyrighted pages.
"""
import http.client
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glyphtoon as g  # noqa: E402
from core import ocr as ocr_mod  # noqa: E402
from core.config import APP_VERSION, Block, Line, Page  # noqa: E402
from core.inpaint import clean_bubble, clean_page, clear_inpaint_cache  # noqa: E402
import core.inpaint as inpaint_mod  # noqa: E402


@pytest.fixture(scope="module")
def font_path():
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    return fonts[0]["path"]


# --------------------------------------------------------------- VLM reading
def test_vlm_recognize_crop_sends_image_and_reads_reply(monkeypatch):
    """_vlm_recognize_crop used os/base64/urllib/json/Image without importing
    them, so the Vision-LLM recognizer always crashed. Mock the HTTP call
    and check the request shape and the parsed reply."""
    seen = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "HELLO THERE"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = dict(req.header_items())
        seen["payload"] = json.loads(req.data.decode())
        seen["timeout"] = timeout
        return FakeResp()

    monkeypatch.setattr(ocr_mod.urllib.request, "urlopen", fake_urlopen)
    crop = np.full((40, 120, 3), 255, np.uint8)
    cfg = {"vlm_base_url": "http://127.0.0.1:11434/v1",
           "vlm_model": "qwen2.5vl:7b", "vlm_api_key": "sk-test"}
    txt, score = ocr_mod._vlm_recognize_crop(crop, cfg)
    assert txt == "HELLO THERE"
    assert score > 0
    assert seen["url"].endswith("/chat/completions")
    assert seen["payload"]["model"] == "qwen2.5vl:7b"
    img_url = seen["payload"]["messages"][0]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")
    assert seen["headers"].get("Authorization") == "Bearer sk-test"


# ------------------------------------------------------------- page cleaning
def _block_with_fake_text(bid, box, page_shape):
    x0, y0, x1, y1 = box
    mask = np.full((y1 - y0, x1 - x0), 255, np.uint8)
    b = Block(id=bid, box=box, text="OLD TEXT", line_h=20.0,
              lines=[Line(box, "OLD TEXT", 0.9)], flat=True, auto=True,
              avail=box, roi=box, mask=mask, clean_mode="flat")
    return b


def test_clean_page_cleans_every_enabled_bubble(font_path):
    """clean_page used to re-clean from the original page for every bubble,
    so only the last bubble stayed cleaned. Both boxes must end up blank
    (edits replace the text with empty strings)."""
    img = np.full((240, 300, 3), 255, np.uint8)  # white page (BGR)
    boxes = [(30, 30, 150, 70), (160, 140, 280, 180)]
    for x0, y0, x1, _y1 in boxes:
        # Fake lettering: thin strokes like real text (a solid filled block
        # is far harder than any real bubble and inpainters rightly balk).
        for off in (10, 18, 26):
            img[y0 + off:y0 + off + 3, x0 + 12:x1 - 12] = 0
    blocks = [_block_with_fake_text(i, box, img.shape) for i, box in enumerate(boxes)]
    page = Page(id="t", name="t.png", raw=b"", mime="image/png", bgr=img,
                blocks=blocks)
    settings = {"font_path": font_path, "size": 100, "spacing": 100, "bold": 0,
                "upper": False, "color_mode": "auto", "color": "#000000",
                "clean_mode": "flat", "clean_engine": "opencv"}
    edits = {0: {"text": "", "enabled": True}, 1: {"text": "", "enabled": True}}
    out = np.array(clean_page(page, edits, settings=settings))
    for x0, y0, x1, y1 in boxes:
        region = out[y0:y1, x0:x1]
        assert region.mean() > 200, "a bubble was not cleaned (still dark)"


def test_clean_cache_stores_crops_not_pages():
    """The inpaint cache held whole cleaned pages (512 x ~10 MB worst case).
    It must hold only the small cleaned crop per bubble."""
    clear_inpaint_cache()
    img = np.full((200, 200, 3), 240, np.uint8)
    img[60:90, 60:140] = 0
    box = (50, 50, 150, 100)
    mask = np.full((50, 100), 255, np.uint8)
    b = Block(id=7, box=box, text="X", line_h=20.0, lines=[], flat=True,
              auto=True, avail=box, roi=box, mask=mask, clean_mode="flat")
    clean_bubble(img, b, clean_mode="flat", engine="opencv")
    assert inpaint_mod._inpaint_cache, "expected a cache entry"
    for crop, _engine in inpaint_mod._inpaint_cache.values():
        assert crop.shape != img.shape
        assert crop.shape[0] <= 250 and crop.shape[1] <= 250


# ---------------------------------------------------------------- web files
@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(g, "_app_settings", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), g.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def req(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    headers = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    return r.status, headers, body


def test_web_files_served_no_store_and_versioned(server):
    status, headers, body = req(server, "/")
    assert status == 200
    assert headers.get("cache-control") == "no-store"
    text = body.decode()
    assert f"style.css?v={APP_VERSION}" in text
    assert f"app.js?v={APP_VERSION}" in text
    for name in ("style.css", "app.js"):
        status, headers, _ = req(server, f"/{name}?v={APP_VERSION}")
        assert status == 200, name
        assert headers.get("cache-control") == "no-store", name


def test_web_whitelist_refuses_other_files(server):
    status, _, _ = req(server, "/../glyphtoon.py")
    assert status in (403, 404)
    status, _, _ = req(server, "/config.py")
    assert status == 404


# ---------------------------------------------------------------- Phase 1-3 regression fixes
def test_save_app_settings_preserves_inpaint_and_detector_types(tmp_path, monkeypatch):
    from core import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(cfg_mod, "_app_settings", None)
    saved, changed = cfg_mod.save_app_settings({
        "inpaint_mask_dilate": "7",
        "inpaint_feather": 4,
        "inpaint_crop_pad": "48",
        "inpaint_size": 512,
        "inpaint_strength": "0.75",
        "inpaint_flat_thresh": 0.9,
        "det_conf_thresh": "0.35",
        "det_mask_thresh": 0.3,
        "det_include_sfx": "False",
    })
    assert changed is True
    assert saved["inpaint_mask_dilate"] == 7 and isinstance(saved["inpaint_mask_dilate"], int)
    assert saved["inpaint_feather"] == 4 and isinstance(saved["inpaint_feather"], int)
    assert saved["inpaint_crop_pad"] == 48 and isinstance(saved["inpaint_crop_pad"], int)
    assert saved["inpaint_strength"] == 0.75 and isinstance(saved["inpaint_strength"], float)
    assert saved["det_conf_thresh"] == 0.35 and isinstance(saved["det_conf_thresh"], float)
    assert saved["det_include_sfx"] is False


def test_render_page_with_sfx_bubble_does_not_crash(font_path):
    from core.render import render_page
    img = np.full((240, 260, 3), 255, np.uint8)
    img[60:110, 50:190] = (40, 40, 220)  # coloured SFX stroke (BGR)
    box = (40, 50, 200, 120)
    roi = (30, 40, 210, 130)
    mask = np.zeros((90, 180), np.uint8)
    mask[20:70, 20:160] = 255
    b = Block(id=0, box=box, text="BOOM!", line_h=28.0,
              lines=[Line(box, "BOOM!", 0.95)],
              flat=False, auto=True, avail=box, roi=roi, mask=mask,
              sfx_cat="impact", sfx_style="auto", sfx_tilt=12, sfx_shadow=True)
    page = Page(id="sfx1", name="sfx.png", raw=b"", mime="image/png", bgr=img, blocks=[b])
    out = render_page(
        page,
        {"font_path": font_path, "size": 100, "spacing": 100, "bold": 0,
         "upper": False, "color_mode": "auto", "color": "#000000",
         "clean_mode": "flat", "clean_engine": "opencv"},
        {0: {"text": "BOOM!\nCRASH!", "enabled": True, "sfx_cat": "impact"}},
    )
    assert out.size == (260, 240)


def test_clean_bubble_preserves_unmasked_pixels():
    clear_inpaint_cache()
    img = np.full((200, 200, 3), 120, np.uint8)
    img[20:40, 20:40] = (10, 200, 30)  # artwork inside crop_pad outside mask
    box = (60, 60, 140, 100)
    mask = np.zeros((40, 80), np.uint8)
    mask[10:30, 15:65] = 255
    b = Block(id=11, box=box, text="HI", line_h=20.0, lines=[],
              flat=False, auto=True, avail=box, roi=box, mask=mask)
    out_rgb, _m, _e = clean_bubble(img, b, clean_mode="flat", engine="opencv")
    assert np.array_equal(out_rgb[20:40, 20:40], img[20:40, 20:40, ::-1])


def test_gemini_translate_uses_header_system_instruction_and_usage(monkeypatch):
    from core import translate as tr_mod
    seen = {}

    class FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({
                "candidates": [{"content": {"parts": [{"text": json.dumps({"translations": [{"id": 0, "text": "HI"}]})}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "totalTokenCount": 16},
            }).encode()

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["payload"] = json.loads(req.data.decode())
        return FakeResp()

    monkeypatch.setattr(tr_mod.urllib.request, "urlopen", fake_urlopen)
    translations, usage = tr_mod._translate_once("gemini", "", "gemini-2.5-flash", "AIza-secret", "hello")
    assert translations == [{"id": 0, "text": "HI"}]
    assert usage["total_tokens"] == 16
    assert "key=" not in seen["url"]
    assert seen["headers"].get("x-goog-api-key") == "AIza-secret"
    assert "systemInstruction" in seen["payload"]


def test_autocorrect_middle_insertion():
    assert ocr_mod.autocorrect_english("withut") == "without"


def test_migan_engine_option_accepted_and_falls_back(font_path):
    from core.render import sanitize_render_settings
    s = sanitize_render_settings({"clean_engine": "migan_onnx", "clean_mode": "auto"}, font_path)
    assert s["clean_engine"] == "migan_onnx"
    img = np.full((160, 160, 3), 240, np.uint8)
    box = (30, 30, 120, 90)
    mask = np.full((60, 90), 255, np.uint8)
    b = Block(id=20, box=box, text="HI", line_h=20.0, lines=[], flat=False, auto=True, avail=box, roi=box, mask=mask)
    out_rgb, _m, eng = clean_bubble(img, b, clean_mode="auto", engine="migan_onnx")
    assert out_rgb.shape == img.shape
    assert eng in ("migan_onnx", "lama_onnx", "opencv")
def test_split_multiline_boxes_splits_two_lines():
    # White bubble with two dark horizontal text bands separated by a clean white gap
    img = np.full((400, 400, 3), 255, np.uint8)
    img[218:242, 130:270] = 20
    img[272:296, 140:260] = 20
    parts = ocr_mod._split_multiline_boxes(img, (100, 200, 300, 320))
    assert len(parts) == 2
    assert parts[0][1] < parts[1][1]
    assert parts[0][3] <= parts[1][1] + 10


def test_is_noise_text_filters_line_art_glitches():
    assert ocr_mod._is_noise_text("-")
    assert ocr_mod._is_noise_text(".")
    assert ocr_mod._is_noise_text("|")
    assert not ocr_mod._is_noise_text("?!")
    assert not ocr_mod._is_noise_text("!!")
    assert not ocr_mod._is_noise_text("...")
    assert not ocr_mod._is_noise_text("쾅")
    assert not ocr_mod._is_noise_text("HI")


def test_spiky_white_bubble_not_tagged_over_artwork():
    # Dark purple background with a white interior bubble tightly framing text
    img = np.full((240, 240, 3), (75, 40, 60), np.uint8)
    img[45:195, 45:195] = 255
    img[90:150, 75:165] = 20  # dark text inside bubble
    blk = Block(id=0, box=(75, 90, 165, 150), text="말도 안 되는 소리", line_h=28.0, lines=[])
    ocr_mod.analyze_block(img, blk)
    assert blk.flat is True
    assert blk.auto is True


def test_sfx_expanded_and_elongated_matching():
    from core import sfx as sfx_mod
    assert sfx_mod.classify_sfx("쾅쾅!!") == "impact"
    assert sfx_mod.classify_sfx("두근두근") == "soft"
    assert sfx_mod.classify_sfx("쿠우웅") == "impact"
    assert sfx_mod.classify_sfx("서걱") == "slash"
    assert sfx_mod.classify_sfx("BOOOOM!") == "impact"
    assert sfx_mod.classify_sfx("WHOOOOSH") == "motion"
    assert sfx_mod.classify_sfx("말도 안 되는 소리") == "dialogue"
def test_resolve_sfx_font_matches_packs_and_role_files(tmp_path):
    from core import sfx as sfx_mod
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    names = [
        "BeelzebrushBB_Reg.otf",
        "MechEffectsBB_Reg.otf",
        "MightMakesRightBB_Reg.otf",
        "BrushzerkerBB_Reg.otf",
        "BlambasticBB_Ital.otf",
        "BiffBamBoom_Reg.otf",
    ]
    for n in names:
        (sfx_dir / n).write_bytes(b"fake-font")
    fb = str(tmp_path / "dialogue.ttf")
    assert sfx_mod.resolve_sfx_font("horror", fb, font_dir=str(tmp_path)).endswith("BeelzebrushBB_Reg.otf")
    assert sfx_mod.resolve_sfx_font("mech", fb, font_dir=str(tmp_path)).endswith("MechEffectsBB_Reg.otf")
    assert sfx_mod.resolve_sfx_font("impact", fb, font_dir=str(tmp_path)).endswith("MightMakesRightBB_Reg.otf")
    assert sfx_mod.resolve_sfx_font("slash", fb, font_dir=str(tmp_path)).endswith("BrushzerkerBB_Reg.otf")
    assert sfx_mod.resolve_sfx_font("motion", fb, font_dir=str(tmp_path)).endswith("BlambasticBB_Ital.otf")
    assert sfx_mod.resolve_sfx_font("soft", fb, font_dir=str(tmp_path)).endswith("BiffBamBoom_Reg.otf")
    assert sfx_mod.resolve_sfx_font("dialogue", fb, font_dir=str(tmp_path)) == fb
def test_koharu_sfx_and_bubble_classes_feed_sfx_handler_and_avail(monkeypatch):
    from core import layout as lay_mod, sfx as sfx_mod
    img = np.full((300, 300, 3), (80, 50, 60), np.uint8)
    img[20:140, 20:160] = 255  # white speech bubble
    monkeypatch.setattr(
        lay_mod,
        "detect_layout",
        lambda crop, device_pref=None: [
            (40, 50, 140, 90, "text", 0.92),
            (20, 20, 160, 140, "bubble", 0.95),
            (180, 180, 270, 240, "onomatopoeia", 0.88),
        ],
    )
    hulls = []
    boxes = ocr_mod.detect_boxes(img, cfg={"ocr_detector": "koharu", "ocr_recognizer": "vlm"}, bubble_hulls_out=hulls)
    kinds = [b[4] for b in boxes]
    assert "line" in kinds and "sfx" in kinds
    assert len(hulls) == 1

    # Verify group_lines keeps SFX separate and preserves SFX role even for unknown stylized text
    l1 = ocr_mod.Line((40, 50, 140, 90), "HELLO", 0.95, is_sfx=False, bubble_box=hulls[0])
    l2 = ocr_mod.Line((180, 180, 270, 240), "홱", 0.70, is_sfx=True)
    blks = ocr_mod.group_lines([l1, l2])
    assert len(blks) == 2
    dlg = next(b for b in blks if b.text == "HELLO")
    sfx_b = next(b for b in blks if b.text == "홱")
    assert dlg.sfx_cat == "dialogue" and dlg.bubble_box == hulls[0]
    assert sfx_b.sfx_cat in sfx_mod.SFX_ROLES
    sfx_mod.sync_blocks_sfx(blks)
    assert sfx_b.sfx_cat in sfx_mod.SFX_ROLES
    ocr_mod.analyze_block(img, sfx_b)
    assert sfx_b.flat is False
