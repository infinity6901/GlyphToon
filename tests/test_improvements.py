"""Tests for the 1.3 improvements: zip font packs, WebP export, SFX tags.

Run:  pip install pytest && pytest -q
"""
import http.client
import io
import json
import os
import sys
import threading
import zipfile
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glyphtoon as g  # noqa: E402
from core import render as render_mod  # noqa: E402
from core import server as server_mod  # noqa: E402
from core.config import Block, Line  # noqa: E402


def _a_real_font():
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    return fonts[0]["path"]


def _font_zip_bytes(font_path, extra_members=None):
    with open(font_path, "rb") as f:
        data = f.read()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("pack/" + os.path.basename(font_path), data)
        z.writestr("pack/readme.txt", "a comic font pack")
        for name, payload in (extra_members or {}).items():
            z.writestr(name, payload)
    return buf.getvalue()


# ------------------------------------------------------------------ font zips
def test_font_zip_extraction_is_safe_and_complete(tmp_path):
    font_path = _a_real_font()
    zpath = tmp_path / "My Comic Pack.zip"
    zpath.write_bytes(_font_zip_bytes(font_path,
                                      {"../evil.ttf": b"not a font",
                                       "/abs/evil2.ttf": b"not a font"}))
    out = g._extract_font_zip(str(zpath))
    assert out, "expected the packed font to be extracted"
    dest = tmp_path / "My Comic Pack"
    for p in out:
        assert os.path.isfile(p)
        assert os.path.commonpath([p, str(dest)]) == str(dest)
    assert not (tmp_path / "evil.ttf").exists()
    assert not os.path.exists("/abs/evil2.ttf")
    # second run is a no-op that still reports the font
    assert g._extract_font_zip(str(zpath)) == out


def test_font_zip_pack_appears_in_listing(tmp_path, monkeypatch):
    font_path = _a_real_font()
    (tmp_path / "Listing Pack.zip").write_bytes(_font_zip_bytes(font_path))
    monkeypatch.setattr(render_mod, "FONT_DIR", str(tmp_path))
    monkeypatch.setattr(render_mod, "font_dirs", lambda: [str(tmp_path)])
    monkeypatch.setattr(render_mod, "_font_list", None)
    fonts = render_mod.list_fonts(refresh=True)
    assert fonts and all(f["mine"] for f in fonts)
    assert (tmp_path / "Listing Pack").is_dir()


# --------------------------------------------------------------------- server
@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(g, "OUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(g, "_app_settings", None)
    monkeypatch.setattr(server_mod, "FONT_DIR", str(tmp_path / "fonts"))
    monkeypatch.setattr(render_mod, "FONT_DIR", str(tmp_path / "fonts"))
    monkeypatch.setattr(render_mod, "_font_list", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), g.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def _png_page_bytes():
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _no_ocr_scan(captured):
    """scan_page replacement: mark scanned with no blocks (fast, deterministic)."""
    def fake_scan(page, **kw):
        if page.blocks is None:
            page.blocks = []
        captured.append(page.id)
    return fake_scan


def test_upload_font_zip_pack(server, tmp_path):
    font_path = _a_real_font()
    status, body = req(server, "POST", "/api/upload_font",
                       _font_zip_bytes(font_path),
                       {"X-Filename": "Uploaded%20Pack.zip"})
    assert status == 200, body
    fid = json.loads(body).get("id")
    assert fid is not None
    fonts_dir = tmp_path / "fonts"
    assert any(p.suffix.lower() in (".ttf", ".otf")
               for p in fonts_dir.rglob("*") if p.is_file())
    status, body = req(server, "GET", "/api/fonts?refresh=1")
    assert status == 200 and json.loads(body)


def test_render_webp_and_bad_format_falls_back(server, monkeypatch):
    seen = []
    monkeypatch.setattr(server_mod, "scan_page", _no_ocr_scan(seen))
    monkeypatch.setattr(render_mod, "scan_page", _no_ocr_scan(seen))
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    status, body = req(server, "POST", "/api/open", _png_page_bytes(),
                       {"X-Filename": "page.png"})
    assert status == 200, body
    pid = json.loads(body)["id"]
    payload = json.dumps({"font_id": fonts[0]["id"],
                          "settings": {"size": 100, "spacing": 100, "bold": 0,
                                       "upper": False, "color_mode": "auto"},
                          "blocks": []}).encode()
    status, img = req(server, "POST", f"/api/render/{pid}?fmt=webp", payload,
                      {"Content-Type": "application/json"})
    assert status == 200, img[:200]
    assert img[:4] == b"RIFF" and img[8:12] == b"WEBP"
    status, img = req(server, "POST", f"/api/render/{pid}?fmt=bogus", payload,
                      {"Content-Type": "application/json"})
    assert status == 200 and img[:2] == b"\xff\xd8"  # JPEG fallback


def test_cbz_export_webp(server, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(server_mod, "scan_page", _no_ocr_scan(seen))
    monkeypatch.setattr(render_mod, "scan_page", _no_ocr_scan(seen))
    monkeypatch.setattr(server_mod, "OUT_DIR", str(tmp_path / "out"))
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    status, body = req(server, "POST", "/api/open", _png_page_bytes(),
                       {"X-Filename": "page.png"})
    pid = json.loads(body)["id"]
    payload = json.dumps({"font_id": fonts[0]["id"], "fmt": "webp",
                          "settings": {"size": 100, "spacing": 100, "bold": 0,
                                       "upper": False, "color_mode": "auto"},
                          "pages": [{"id": pid, "blocks": []}]}).encode()
    status, body = req(server, "POST", "/api/save_cbz", payload,
                       {"Content-Type": "application/json"})
    assert status == 200, body
    out_path = json.loads(body)["path"]
    with zipfile.ZipFile(out_path) as z:
        members = z.namelist()
        assert any(m.endswith(".webp") for m in members), members
        webp = z.read([m for m in members if m.endswith(".webp")][0])
        assert webp[:4] == b"RIFF" and webp[8:12] == b"WEBP"


def test_translation_sfx_tag_is_applied_to_block(server, monkeypatch):
    monkeypatch.setattr(server_mod, "translate_with_retry",
                        lambda *a, **kw: ([{"id": 0, "text": "BOOM",
                                             "sfx_cat": "impact"}], None))
    status, body = req(server, "POST", "/api/open", _png_page_bytes(),
                       {"X-Filename": "page.png"})
    pid = json.loads(body)["id"]
    page = server_mod.PAGES[pid]
    page.blocks = [Block(id=0, box=(0, 0, 50, 30), text="쾅", line_h=20.0,
                         lines=[Line((0, 0, 50, 30), "쾅", 0.9)])]
    payload = json.dumps({"blocks": [{"id": 0, "text": "쾅"}]}).encode()
    status, body = req(server, "POST", f"/api/translate/{pid}", payload,
                       {"Content-Type": "application/json"})
    assert status == 200, body
    assert page.blocks[0].sfx_cat == "impact"
