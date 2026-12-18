"""Regression tests for problems found in a code review. No OCR or inpainting models needed."""
import io
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import config as C  # noqa: E402
from core import inpaint as I  # noqa: E402
from core import maskedit  # noqa: E402
from core import ocr as O  # noqa: E402
from core import render as R  # noqa: E402
from core import server as S  # noqa: E402
from core import sfx  # noqa: E402
from core.config import Block, Page  # noqa: E402
from tests.test_translate import call, server  # noqa: E402,F401

JSON = {"Content-Type": "application/json"}


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(C, "_app_settings", None)
    I.clear_inpaint_cache()


@pytest.fixture
def font():
    fonts = R.list_fonts()
    if not fonts:
        pytest.skip("no fonts available")
    return fonts[0]["path"]


def make_page(pid="p", h=600, w=400, raw=b""):
    return Page(pid, pid + ".png", raw, "image/png", np.full((h, w, 3), 255, np.uint8))


def make_block(bid=0, box=(100, 100, 300, 160), **kw):
    mask = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8)
    mask[10:-10, 10:-10] = 255
    return Block(id=bid, box=box, text="HELLO", line_h=30, lines=[], avail=box, roi=box, mask=mask, **kw)


def red_rows(img):
    a = np.array(img)
    return np.argwhere((a[..., 0] > 180) & (a[..., 1] < 80))[:, 0]


RED = {"color_mode": "custom", "color": "#ff0000"}


def test_only_scan_settings_invalidate_scans(server):  # noqa: F811
    page = make_page("keep")
    page.blocks, page.det_boxes = [make_block()], []
    S.PAGES["keep"] = page
    try:
        status, body = call(server, "POST", "/api/settings", json.dumps({"translate_glossary": "a = b"}).encode(), JSON)
        assert status == 200 and json.loads(body)["ocr_changed"] is False and page.blocks
        status, body = call(server, "POST", "/api/settings", json.dumps({"ocr_detector": "ctd"}).encode(), JSON)
        assert status == 200 and json.loads(body)["ocr_changed"] is True
        assert page.blocks is None and page.det_boxes is None
    finally:
        S.PAGES.pop("keep", None)


def test_global_floating_mode_leaves_the_bubble_alone(font):
    page = make_page()
    page.blocks = [make_block()]
    out = R.render_page(page, dict(RED, font_path=font, clean_mode="floating"), {})
    assert red_rows(out).min() > 160  # beside the bubble (below it), not on top of the old text


def test_floating_text_is_placed_correctly_on_a_seam_page(font):
    page, prev = make_page("b"), make_page("a")
    page.blocks = [make_block(0, (100, 300, 300, 360), clean_mode="floating"),
                   make_block(1, (100, -30, 300, 30), seam="top")]
    out = R.render_page(page, dict(RED, font_path=font), {1: {"enabled": True, "text": " "}}, prev_page=prev)
    assert out.size == (400, 600)
    rows = red_rows(out)
    assert len(rows) and rows.min() > 360


@pytest.mark.parametrize("clean_mode", ["auto", "flat", "neural"])
def test_seam_bubble_renders_after_its_neighbour_was_closed(font, clean_mode):
    page = make_page()
    page.blocks = [make_block(0, (100, -40, 300, 30), seam="top"), make_block(1, (100, -90, 300, -20), seam="top")]
    assert R.render_page(page, {"font_path": font, "clean_mode": clean_mode}, {}).size == (400, 600)


def test_seam_shift_keeps_every_block_field():
    block = make_block(sfx_cat="impact", bubble_box=(90, 90, 310, 170))
    moved = O._shift_block(block, -50, "top", "k")
    assert moved.sfx_cat == "impact" and moved.bubble_box == (90, 40, 310, 120) and moved.seam == "top"


def test_ui_null_sfx_shadow_stays_automatic():
    page = make_page()
    page.blocks = [make_block()]
    R._combined_blocks(page, {0: {"sfx_shadow": None}}, None, None)
    assert page.blocks[0].sfx_shadow is None


@pytest.mark.parametrize("text", ["DON'T SMILE AT ME", "ONE STEP CLOSER AND I SHOOT", "LOCK THE DOOR",
                                  "그만 좀 해 확 그냥"])
def test_dialogue_containing_an_sfx_word_is_dialogue(text):
    assert sfx.classify_sfx(text) == "dialogue"


def test_text_made_of_sound_effects_is_still_sfx():
    assert sfx.classify_sfx("BOOM! CRASH!") == "impact"
    assert sfx.classify_sfx("두근 두근") == "soft"


@pytest.mark.parametrize("top,bottom", [(820, 1220), (700, 1300), (1000, 2300)])
def test_tall_box_crossing_tile_edges_is_detected_once(monkeypatch, top, bottom):
    img = np.zeros((3000, 800, 3), np.uint8)

    def fake_ctd(crop, *_a):
        ys = (crop.__array_interface__["data"][0] - img.__array_interface__["data"][0]) // img.strides[0]
        y0, y1 = max(0, top - ys), min(crop.shape[0], bottom - ys)
        return [(100, y0, 500, y1)] if y1 > y0 else []

    monkeypatch.setattr(O, "_ctd_detect_boxes", fake_ctd)
    assert O.detect_boxes(img, {"ocr_detector": "ctd"}) == [(100, top, 500, bottom, "line")]


def test_brush_strokes_far_from_the_box_are_cleaned():
    page = make_page(h=800)
    cv2.circle(page.bgr, (200, 400), 10, (0, 0, 0), -1)
    block = make_block()
    maskedit.apply_op(block, "stroke", {"mode": "add", "radius": 20, "points": [[200, 400]]}, 400, 800)
    out = I.clean_bubble(page.bgr, block, clean_mode="flat", engine="opencv")[0]
    assert out[400, 200].min() > 200


def test_only_the_preferred_neural_model_is_loaded(monkeypatch):
    asked = []
    monkeypatch.setattr(I, "_get_lama_session", lambda *a, **k: asked.append("lama") or object())
    monkeypatch.setattr(I, "_get_migan_session", lambda *a, **k: asked.append("migan") or object())
    monkeypatch.setattr(I, "_migan_inpaint", lambda img, mask, **k: img.copy())
    I.clean_bubble(make_page().bgr, make_block(flat=False), clean_mode="auto", engine="auto_hybrid")
    assert "lama" not in asked


def test_inpaint_cache_is_bounded_by_bytes(monkeypatch):
    monkeypatch.setattr(I, "_MAX_CACHE_BYTES", 250)
    for i in range(5):
        I._cache_put(str(i), (np.zeros(100, np.uint8), "opencv"))
    assert list(I._inpaint_cache) == ["3", "4"]


def test_old_decoded_pages_are_evicted_and_decoded_again(monkeypatch):
    monkeypatch.setattr(C, "DECODED_CACHE_BYTES", 0)
    pages = []
    for i in range(C.DECODED_MIN_PAGES + 3):
        arr = np.full((20, 30, 3), i, np.uint8)
        pages.append(Page(str(i), "x.png", cv2.imencode(".png", arr)[1].tobytes(), "image/png", arr))
        pages[-1].erase_cache["k"] = arr
    assert pages[0]._bgr is None and not pages[0].erase_cache
    assert pages[0].bgr.shape == (20, 30, 3) and int(pages[0].bgr[0, 0, 0]) == 0


def test_cbz_with_non_latin_name_downloads_and_dots_survive(server, font, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(S, "OUT_DIR", str(tmp_path))
    page = make_page("cbz")
    page.book, page.blocks = "bk", []
    S.PAGES["cbz"] = page
    fid = R.list_fonts()[0]["id"]
    try:
        for name in ("만화 1화", "Vol. 2"):
            S.BOOKS["bk"] = {"name": name, "comicinfo": None}
            status, body = call(server, "POST", "/api/save_cbz?download=1",
                                json.dumps({"font_id": fid, "pages": [{"id": "cbz"}]}).encode(), JSON)
            assert status == 200 and zipfile.ZipFile(io.BytesIO(body)).namelist()
            assert (tmp_path / f"{name}_retyped.cbz").is_file()
    finally:
        S.PAGES.pop("cbz", None)
        S.BOOKS.pop("bk", None)


def test_oversized_archive_is_refused(server, monkeypatch):  # noqa: F811
    monkeypatch.setattr(S, "MAX_CBZ_TOTAL_BYTES", 10)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("1.png", b"x" * 100)
    status, body = call(server, "POST", "/api/open_cbz", buf.getvalue(), {"X-Filename": "a.cbz"})
    assert status == 400 and b"unpacks" in body


def test_broken_font_upload_keeps_the_installed_one(server, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(S, "FONT_DIR", str(tmp_path))
    good = tmp_path / "Mine.ttf"
    good.write_bytes(b"the good font")
    status, _ = call(server, "POST", "/api/upload_font", b"junk", {"X-Filename": "Mine.ttf"})
    assert status == 400 and good.read_bytes() == b"the good font"
    assert os.listdir(tmp_path) == ["Mine.ttf"]


def test_font_ids_do_not_depend_on_list_position():
    fonts = R.list_fonts(refresh=True)
    assert all(f["id"] == R.font_id(f["path"]) < 2 ** 53 for f in fonts)
    assert len({f["id"] for f in fonts}) == len(fonts)


def test_sfx_on_a_plain_background_follows_include_sfx(monkeypatch):
    def fake_group(_lines):
        return [make_block(sfx_cat="impact")]

    monkeypatch.setattr(O, "detect_boxes", lambda *a, **k: [])
    monkeypatch.setattr(O, "recognize_boxes", lambda *a, **k: [])
    monkeypatch.setattr(O, "group_lines", fake_group)
    monkeypatch.setattr(O, "analyze_block", lambda *a: None)
    for include in (False, True):
        C.save_app_settings({"det_include_sfx": include})
        page = make_page()
        O.scan_page(page, force=True)
        assert page.blocks[0].auto is include
