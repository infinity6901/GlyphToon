"""Unit tests for GlyphToon's core logic. Run:  pip install pytest && pytest -q"""
import http.client
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glyphtoon as g  # noqa: E402


@pytest.fixture(scope="module")
def font_path():
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    bold = [f for f in fonts if "bold" in f["style"].lower()]
    return (bold or fonts)[0]["path"]


def render_words(words, font_path, gap, size=28):
    """Draw words on white with an exact pixel gap; return (BGR array, box)."""
    font = ImageFont.truetype(font_path, size)
    widths = [font.getlength(w) for w in words]
    total = int(sum(widths) + gap * (len(words) - 1)) + 40
    img = Image.new("RGB", (total, size * 2), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x = 20
    for w, wd in zip(words, widths):
        d.text((x, size), w, font=font, fill=(0, 0, 0), anchor="lm")
        x += wd + gap
    arr = np.array(img)[:, :, ::-1].copy()
    return arr, (10, size // 2, total - 10, size + size // 2 + 6)


# ---------------------------------------------------------------- text handling
def test_restore_spaces_splits_merged_words(font_path):
    img, box = render_words(["JUST", "LOOK", "HOW"], font_path, gap=9)
    line = g.Line(box, "JUSTLOOKHOW", 0.9)
    g.restore_spaces(img, line)
    assert line.text == "JUST LOOK HOW"


def test_restore_spaces_leaves_good_text_alone(font_path):
    img, box = render_words(["JUST", "LOOK", "HOW"], font_path, gap=9)
    line = g.Line(box, "JUST LOOK HOW", 0.9)
    g.restore_spaces(img, line)
    assert line.text == "JUST LOOK HOW"


def test_restore_spaces_does_not_split_real_long_word(font_path):
    img, box = render_words(["WEAKLINGS"], font_path, gap=9)
    line = g.Line(box, "WEAKLINGS", 0.9)
    g.restore_spaces(img, line)
    assert line.text == "WEAKLINGS"


def test_clean_ocr_text_ellipsis_and_case():
    assert g.clean_ocr_text("WAIT..") == "WAIT..."
    assert g.clean_ocr_text("GROwN") == "GROWN"


def test_natural_sort_order():
    names = ["ch/10.png", "ch/2.png", "ch/1.png"]
    assert sorted(names, key=g.natural_key) == ["ch/1.png", "ch/2.png", "ch/10.png"]


def test_safe_stem_strips_odd_characters():
    assert "/" not in g.safe_stem("../../evil/na<me>.png")
    assert g.safe_stem("") == "page"


# ---------------------------------------------------------------------- layout
def test_layout_never_breaks_a_word_mid_word(font_path):
    px, sw, lines, lh = g.layout_text("JUSTLOOKHOW MUCH", font_path, 26, 100, 100, 200, 1.0, 0)
    assert "JUSTLOOKHOW" in lines and "MUCH" in lines


def test_layout_fits_inside_the_box(font_path):
    w, h = 220, 90
    px, sw, lines, lh = g.layout_text("THESE SWEET POTATOES JUST LOOK HOW MUCH THEY HAVE GROWN",
                                      font_path, 30, w, w, h, 1.0, 0)
    font = ImageFont.truetype(font_path, px)
    assert lh * len(lines) <= h + 1
    assert all(font.getlength(ln) <= w for ln in lines)


# ---------------------------------------------------------------- local server
@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(g, "OUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(g, "_app_settings", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), g.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_server_serves_the_app(server):
    status, body = req(server, "GET", "/")
    assert status == 200 and b"GlyphToon" in body


def test_server_refuses_cross_site_post(server):
    status, _ = req(server, "POST", "/api/settings", b'{"vlm_base_url":"http://evil/v1"}',
                    {"Origin": "https://evil.example", "Content-Type": "text/plain"})
    assert status == 403
    _, body = req(server, "GET", "/api/settings")
    assert "evil" not in json.loads(body)["settings"]["vlm_base_url"]


def test_server_refuses_dns_rebinding(server):
    status, _ = req(server, "GET", "/api/settings", headers={"Host": "evil.example"})
    assert status == 403


def test_server_accepts_same_origin_settings_and_hides_api_key(server):
    h = {"Origin": f"http://127.0.0.1:{server}", "Content-Type": "application/json"}
    status, _ = req(server, "POST", "/api/settings", json.dumps({"vlm_api_key": "sk-secret"}).encode(), h)
    assert status == 200
    _, body = req(server, "GET", "/api/settings")
    assert "sk-secret" not in body.decode()


def test_autocorrect_is_off_by_default():
    assert g.DEFAULT_APP_SETTINGS["ocr_autocorrect"] is False
