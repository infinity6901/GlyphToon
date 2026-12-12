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
