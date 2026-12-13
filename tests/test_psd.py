"""Layered PSD export."""
import io
import json
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import psdexport  # noqa: E402
from core import render as R  # noqa: E402
from core.config import Block, Line, Page  # noqa: E402
from tests.test_translate import call, server  # noqa: E402,F401

psd_tools = pytest.importorskip("psd_tools")


def test_build_psd_has_three_named_layers_and_hidden_original():
    o = Image.new("RGB", (40, 30), (10, 10, 10))
    c = Image.new("RGB", (40, 30), (255, 255, 255))
    t = Image.new("RGBA", (40, 30), (0, 0, 0, 0))
    t.putpixel((3, 3), (255, 0, 0, 255))
    psd = psd_tools.PSDImage.open(io.BytesIO(psdexport.build_psd(o, c, t)))
    assert [(l.name, l.visible) for l in psd] == [("Original", False), ("Cleaned page", True), ("Lettering", True)]
    flat = psd.composite()  # what Photoshop shows: hidden original ignored, lettering over the clean page
    assert flat.getpixel((3, 3))[:3] == (255, 0, 0)
    assert flat.getpixel((20, 20))[:3] == (255, 255, 255)  # transparent lettering lets the clean page through


def test_oversized_pages_are_refused_politely():
    big = Image.new("RGB", (1, psdexport.PSD_MAX_SIDE + 1))
    with pytest.raises(psdexport.PsdExportError):
        psdexport.build_psd(big, big, big.convert("RGBA"))


def _font():
    fonts = R.list_fonts()
    return fonts[0]["path"] if fonts else None


def test_render_layers_separates_cleaned_page_from_lettering():
    import numpy as np
    font = _font()
    if not font:
        pytest.skip("no fonts available")
    bgr = np.full((60, 120, 3), 255, np.uint8)
    bgr[20:30, 20:80] = 0
    mask = np.zeros((16, 66), np.uint8)
    mask[3:13, 3:63] = 255
    b = Block(id=0, box=(20, 20, 80, 30), text="x", line_h=10.0, lines=[Line((20, 20, 80, 30), "x", 0.9)],
              roi=(17, 17, 83, 33), mask=mask, color=(255, 0, 0), avail=(10, 10, 110, 50))
    page = Page(id="p", name="p", raw=b"", mime="image/png", bgr=bgr, blocks=[b])
    settings = {"font_path": font, "size": 100, "spacing": 100, "bold": 0, "upper": True,
                "color_mode": "custom", "color": "#ff0000"}
    clean, text = R.render_page(page, settings, {0: {"text": "HELLO", "enabled": True}}, layers=True)
    assert clean.mode == "RGB" and text.mode == "RGBA" and clean.size == text.size == (120, 60)
    assert clean.getpixel((50, 25)) == (255, 255, 255)           # old lettering erased, no new text baked in
    px = [text.getpixel((x, y)) for x in range(20, 80) for y in range(18, 32)]
    assert max(p[3] for p in px) >= 180 and min(p[3] for p in px) == 0   # lettering on a transparent layer
    assert all(p[:3] == (255, 0, 0) for p in px if p[3] > 0)             # no dark fringe from the layer mode


def test_endpoint_saves_a_psd(server, tmp_path, monkeypatch):  # noqa: F811
    from core import server as server_mod
    from tests.test_translate import open_blank_page
    monkeypatch.setattr(server_mod, "OUT_DIR", str(tmp_path))
    fonts = R.list_fonts()
    if not fonts:
        pytest.skip("no fonts available")
    pid = open_blank_page(server)
    server_mod.PAGES[pid].blocks = []
    body = json.dumps({"font_id": fonts[0]["id"], "settings": {}, "blocks": [], "extra_blocks": []}).encode()
    status, data = call(server, "POST", f"/api/save/{pid}?fmt=psd", body, {"Content-Type": "application/json"})
    assert status == 200, data
    path = json.loads(data)["path"]
    assert path.endswith(".psd") and len(psd_tools.PSDImage.open(path)) == 3
