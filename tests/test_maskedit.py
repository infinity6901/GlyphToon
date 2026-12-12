"""Manual mask brush: stroke replay, undo/reset, ROI growth, keep-mask, endpoints and security."""
import base64
import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import maskedit as M  # noqa: E402
from core.config import Block, Line  # noqa: E402
from core import inpaint  # noqa: E402
from tests.test_translate import call, open_blank_page, server  # noqa: E402,F401

W, H = 200, 120


def make_block():
    base = np.zeros((20, 40), np.uint8)
    base[5:15, 5:35] = 255
    return Block(id=0, box=(50, 40, 90, 60), text="x", line_h=10.0,
                 lines=[Line((50, 40, 90, 60), "x", 0.9)], roi=(50, 40, 90, 60), mask=base)


def stroke(mode, pts, r=3):
    return {"mode": mode, "radius": r, "points": pts}


def test_untouched_block_keeps_detector_mask():
    b = make_block()
    M.apply_op(b, "reset", {}, W, H)
    assert b.roi == (50, 40, 90, 60) and b.mask.sum() == make_block().mask.sum() and b.keep is None


def test_add_stroke_paints_and_grows_the_roi_beyond_the_box():
    b = make_block()
    M.apply_op(b, "stroke", stroke("add", [[20, 20], [30, 20]], r=4), W, H)
    x0, y0, x1, y1 = b.roi
    assert x0 <= 16 and x1 >= 90 and b.mask.shape == (y1 - y0, x1 - x0)
    assert b.mask[20 - y0, 25 - x0] == 255            # painted
    assert b.mask[50 - y0, 60 - x0] == 255            # the detector's pixels are still there


def test_erase_stroke_clears_pixels_and_records_keep():
    b = make_block()
    M.apply_op(b, "stroke", stroke("erase", [[60, 50]], r=3), W, H)
    x0, y0 = b.roi[:2]
    assert b.mask[50 - y0, 60 - x0] == 0 and b.keep[50 - y0, 60 - x0] == 255
    M.apply_op(b, "stroke", stroke("add", [[60, 50]], r=2), W, H)   # painting back wins
    assert b.mask[50 - y0, 60 - x0] == 255 and b.keep is None or b.keep[50 - y0, 60 - x0] == 0


def test_undo_and_reset_restore_the_original_exactly():
    b = make_block()
    orig = b.mask.copy()
    M.apply_op(b, "stroke", stroke("add", [[10, 10]], 5), W, H)
    M.apply_op(b, "stroke", stroke("erase", [[60, 50]], 4), W, H)
    M.apply_op(b, "undo", {}, W, H)
    assert len(b.strokes) == 1
    M.apply_op(b, "reset", {}, W, H)
    assert b.roi == (50, 40, 90, 60) and np.array_equal(b.mask, orig) and b.keep is None


def test_strokes_are_clamped_to_the_page_and_validated():
    b = make_block()
    M.apply_op(b, "stroke", stroke("add", [[-500, -500], [9999, 9999]], r=9999), W, H)
    x0, y0, x1, y1 = b.roi
    assert x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H
    for bad in ({"mode": "paint", "points": [[1, 1]]}, {"mode": "add", "points": []},
                {"mode": "add", "points": [["a", "b"]]}, "junk", {"mode": "add", "radius": "x", "points": [[1, 1]]}):
        with pytest.raises(M.MaskEditError):
            M.apply_op(b, "stroke", bad, W, H)
    with pytest.raises(M.MaskEditError):
        M.apply_op(b, "explode", {}, W, H)


def test_stroke_count_is_capped():
    b = make_block()
    for _ in range(M.MAX_STROKES):
        b.strokes.append({"mode": "add", "r": 1, "pts": [(1, 1)]})
    with pytest.raises(M.MaskEditError):
        M.apply_op(b, "stroke", stroke("add", [[2, 2]]), W, H)


def test_seam_halves_are_not_editable():
    b = make_block()
    b.seam = "top"
    assert not M.can_edit(b)


def test_cleaner_uses_the_painted_mask_and_does_not_dilate_over_erased_pixels(monkeypatch):
    monkeypatch.setattr(inpaint, "_get_lama_session", lambda *a, **k: None)
    monkeypatch.setattr(inpaint, "_get_migan_session", lambda *a, **k: None)
    img = np.full((H, W, 3), 255, np.uint8)
    img[40:60, 50:90] = (0, 0, 0)  # a black patch where the "text" is
    b = make_block()
    b.flat = True
    cfg = {"inpaint_engine": "opencv", "inpaint_mask_dilate": 5, "inpaint_feather": 0, "inpaint_crop_pad": 30}
    M.apply_op(b, "stroke", stroke("erase", [[70, 50]], r=3), W, H)
    _, mask_d, _ = inpaint.clean_bubble(img, b, clean_mode="flat", engine="opencv", settings=cfg)
    cx0, cy0 = max(0, 50 - 30), max(0, 40 - 30)
    assert mask_d[50 - cy0, 70 - cx0] == 0                       # erased pixel stays out despite dilation
    assert mask_d[50 - cy0, 55 - cx0] > 0                        # the rest is still cleaned


# ------------------------------------------------------------------ endpoints
def _decode(overlay_png):
    arr = cv2.imdecode(np.frombuffer(base64.b64decode(overlay_png), np.uint8), cv2.IMREAD_UNCHANGED)
    return arr


def test_endpoint_paint_undo_reset_roundtrip(server):  # noqa: F811
    from core import server as server_mod
    pid = open_blank_page(server)
    page = server_mod.PAGES[pid]
    b = page.blocks[0]
    b.mask, b.roi = np.zeros((8, 50), np.uint8), (0, 0, 50, 8)
    h = {"Content-Type": "application/json"}
    status, data = call(server, "GET", f"/api/mask/{pid}/0")
    assert status == 200 and json.loads(data)["strokes"] == 0
    body = json.dumps({"op": "stroke", "mode": "add", "radius": 4, "points": [[20, 40], [60, 40]]}).encode()
    status, data = call(server, "POST", f"/api/mask/{pid}/0", body, h)
    out = json.loads(data)
    assert status == 200 and out["strokes"] == 1
    rgba = _decode(out["png"])
    x0, y0, x1, y1 = out["roi"]
    assert rgba.shape[:2] == (y1 - y0, x1 - x0) and rgba[40 - y0, 40 - x0, 3] > 0
    from PIL import Image  # what the browser sees: red, not blue
    import io as _io
    r, g, b_, a = Image.open(_io.BytesIO(base64.b64decode(out["png"]))).convert("RGBA").getpixel((40 - x0, 40 - y0))
    assert r > 200 and b_ < 100 and a > 0
    page.erase_cache["stale"] = 1
    call(server, "POST", f"/api/mask/{pid}/0", json.dumps({"op": "undo"}).encode(), h)
    assert "stale" not in page.erase_cache and not b.strokes
    status, data = call(server, "POST", f"/api/mask/{pid}/0", json.dumps({"op": "reset"}).encode(), h)
    assert status == 200 and json.loads(data)["roi"] == [0, 0, 50, 8]


def test_endpoint_errors(server):  # noqa: F811
    pid = open_blank_page(server)
    h = {"Content-Type": "application/json"}
    assert call(server, "GET", "/api/mask/nope/0")[0] == 404
    assert call(server, "GET", f"/api/mask/{pid}/99")[0] == 404
    assert call(server, "GET", f"/api/mask/{pid}/zero")[0] == 400
    assert call(server, "GET", f"/api/mask/{pid}/0")[0] == 400  # fixture blocks carry no mask
    assert call(server, "POST", f"/api/mask/{pid}/0", b'{"op":"stroke","mode":"add","points":[[1,1]]}', h)[0] == 400


def test_endpoint_refuses_cross_site_writes(server):  # noqa: F811
    pid = open_blank_page(server)
    for hdr in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
        assert call(server, "POST", f"/api/mask/{pid}/0", b'{"op":"reset"}', hdr)[0] == 403
    assert call(server, "GET", f"/api/mask/{pid}/0", None, {"Host": "evil.example"})[0] == 403


def test_flat_erase_path_cleans_painted_pixels_outside_the_original_roi():
    from core.config import Page
    from core.render import erase_page
    img = np.full((H, W, 3), 255, np.uint8)
    img[45:55, 55:85] = 0          # detected text (inside the detector mask)
    img[100:110, 150:170] = 0      # a missed mark far from the bubble
    b = make_block()
    page = Page(id="p", name="p", raw=b"", mime="image/png", bgr=img, blocks=[b])
    M.apply_op(b, "stroke", stroke("add", [[155, 105], [165, 105]], r=8), W, H)
    out = erase_page(page, {0})
    assert out[105, 160].min() > 200 and out[50, 70].min() > 200   # both cleaned
