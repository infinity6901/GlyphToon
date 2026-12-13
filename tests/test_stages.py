"""The pipeline stages: Detect (boxes) -> Scan (OCR) -> Inpaint (clean page) with real OCR on a synthetic page."""
import json
import os
import sys

import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from core import ocr as O  # noqa: E402
from core import render as R  # noqa: E402
from core import server as server_mod  # noqa: E402
from smoke_test import make_page  # noqa: E402
from tests.test_translate import call, server  # noqa: E402,F401

JSON = {"Content-Type": "application/json"}


def open_page(port):
    status, body = call(port, "POST", "/api/open", make_page(0), {"X-Filename": "t.png"})
    assert status == 200
    return json.loads(body)["id"]


def test_detect_returns_boxes_without_reading_text(server):  # noqa: F811
    pid = open_page(server)
    status, data = call(server, "POST", f"/api/detect/{pid}", b"{}", JSON)
    out = json.loads(data)
    assert status == 200 and len(out["boxes"]) == 3 and out["scanned"] is False
    assert all(len(b) == 4 for b in out["boxes"]) and set(out["kinds"]) == {"line"}
    assert server_mod.PAGES[pid].blocks is None            # nothing was read yet
    assert len(server_mod.PAGES[pid].det_boxes) == 3


def test_scan_reuses_the_detected_boxes_instead_of_detecting_again(server, monkeypatch):  # noqa: F811
    pid = open_page(server)
    call(server, "POST", f"/api/detect/{pid}", b"{}", JSON)

    def boom(*a, **k):
        raise AssertionError("detection ran again")
    monkeypatch.setattr(O, "detect_boxes", boom)
    status, data = call(server, "POST", f"/api/scan/{pid}", b'{"force": false}', JSON)
    texts = [b["text"] for b in json.loads(data)["blocks"]]
    assert status == 200 and any("TOWER" in t for t in texts)


def test_scan_alone_still_works_and_remembers_its_boxes(server):  # noqa: F811
    pid = open_page(server)
    status, data = call(server, "POST", f"/api/scan/{pid}", b'{"force": false}', JSON)
    assert status == 200 and json.loads(data)["blocks"]
    assert len(server_mod.PAGES[pid].det_boxes) == 3


def test_redetect_with_force_discards_the_old_scan(server):  # noqa: F811
    pid = open_page(server)
    call(server, "POST", f"/api/scan/{pid}", b'{"force": false}', JSON)
    assert server_mod.PAGES[pid].blocks
    status, data = call(server, "POST", f"/api/detect/{pid}", b'{"force": true}', JSON)
    assert status == 200 and server_mod.PAGES[pid].blocks is None


def test_inpaint_stage_returns_the_page_without_any_lettering(server):  # noqa: F811
    import io
    fonts = R.list_fonts()
    if not fonts:
        pytest.skip("no fonts available")
    pid = open_page(server)
    _, data = call(server, "POST", f"/api/scan/{pid}", b'{"force": false}', JSON)
    blocks = [{"id": b["id"], "text": "ZZZZ ZZZZ", "enabled": True} for b in json.loads(data)["blocks"]]
    body = json.dumps({"font_id": fonts[0]["id"], "settings": {}, "blocks": blocks}).encode()
    s1, clean = call(server, "POST", f"/api/render/{pid}?fmt=png&stage=clean", body, JSON)
    s2, full = call(server, "POST", f"/api/render/{pid}?fmt=png", body, JSON)
    assert s1 == s2 == 200
    c = Image.open(io.BytesIO(clean)).convert("L")
    f = Image.open(io.BytesIO(full)).convert("L")
    import numpy as np
    dark = lambda im: int((np.asarray(im) < 100).sum())  # noqa: E731
    assert dark(c) < dark(f)   # the lettered result has text the clean stage does not


def test_detect_unknown_page_and_cross_site(server):  # noqa: F811
    assert call(server, "POST", "/api/detect/nope", b"{}", JSON)[0] == 404
    assert call(server, "POST", "/api/detect/nope", b"{}", {"Origin": "https://evil.example"})[0] == 403
