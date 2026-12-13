"""The stdio MCP server: protocol basics, tools against a live local GlyphToon, and safety checks."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import glyphtoon_mcp as M  # noqa: E402
from core import render as R  # noqa: E402
from core import server as server_mod  # noqa: E402
from core.config import Block, Line  # noqa: E402
from tests.test_translate import server  # noqa: E402,F401


def rpc(app, method, params=None, mid=1):
    return M.handle(app, {"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})


def call(app, name, **args):
    r = rpc(app, "tools/call", {"name": name, "arguments": args})["result"]
    return r.get("isError", False), json.loads(r["content"][0]["text"]) if not r.get("isError") else r["content"][0]["text"]


@pytest.fixture()
def png(tmp_path):
    p = tmp_path / "page.png"
    img = Image.new("RGB", (160, 100), (255, 255, 255))
    img.save(p)
    return str(p)


def test_handshake_and_tool_list():
    app = M.GlyphToon("http://127.0.0.1:1")
    init = rpc(app, "initialize", {"protocolVersion": "2025-06-18"})["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    assert M.handle(app, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = [t["name"] for t in rpc(app, "tools/list")["result"]["tools"]]
    assert names == ["glyphtoon_list_fonts", "glyphtoon_open_image", "glyphtoon_scan_page",
                     "glyphtoon_translate_page", "glyphtoon_set_text", "glyphtoon_save_page"]
    assert rpc(app, "nope")["error"]["code"] == -32601
    assert rpc(app, "tools/call", {"name": "rm_rf"})["error"]["code"] == -32602


def test_only_localhost_urls_are_accepted():
    with pytest.raises(M.ToolError):
        M.GlyphToon("http://evil.example:8765")


def test_errors_are_reported_to_the_agent_not_raised(png, tmp_path):
    app = M.GlyphToon("http://127.0.0.1:1")  # nothing listens there
    assert call(app, "glyphtoon_open_image", path=png)[0] is True            # cannot reach the app
    assert "Start it" in call(app, "glyphtoon_open_image", path=png)[1]
    assert "Only .png" in call(app, "glyphtoon_open_image", path=str(tmp_path / "x.exe"))[1]
    assert "No such file" in call(app, "glyphtoon_open_image", path=str(tmp_path / "x.png"))[1]
    assert "Missing argument" in call(app, "glyphtoon_scan_page")[1]
    assert "Unknown page_id" in call(app, "glyphtoon_scan_page", page_id="zzz")[1]


def test_open_scan_translate_edit_save_round_trip(server, png, tmp_path, monkeypatch):  # noqa: F811
    fonts = R.list_fonts()
    if not fonts:
        pytest.skip("no fonts available")
    monkeypatch.setattr(server_mod, "OUT_DIR", str(tmp_path))
    mask = np.zeros((26, 66), np.uint8)
    mask[3:23, 3:63] = 255

    def fake_scan(page, **kw):  # a page with two known bubbles, no OCR models needed
        page.blocks = [Block(id=i, box=(20, 10 + 40 * i, 80, 30 + 40 * i), text="한글", line_h=10.0,
                             lines=[Line((20, 10 + 40 * i, 80, 30 + 40 * i), "한글", 0.9)],
                             roi=(17, 7 + 40 * i, 83, 33 + 40 * i), mask=mask.copy(), avail=(10, 5, 150, 95))
                       for i in range(2)]
    monkeypatch.setattr(server_mod, "scan_page", fake_scan)
    monkeypatch.setattr(server_mod, "translate_with_retry",
                        lambda *a, **k: ([{"id": 0, "text": "HELLO"}], {}))
    app = M.GlyphToon(f"http://127.0.0.1:{server}")

    assert call(app, "glyphtoon_list_fonts")[1]
    err, opened = call(app, "glyphtoon_open_image", path=png)
    assert not err and opened["width"] == 160
    pid = opened["page_id"]
    err, scan = call(app, "glyphtoon_scan_page", page_id=pid)
    assert [b["id"] for b in scan["bubbles"]] == [0, 1]
    err, tr = call(app, "glyphtoon_translate_page", page_id=pid)
    assert tr["translations"] == {"0": "HELLO"} or tr["translations"] == {0: "HELLO"}
    assert tr["untranslated_ids"] == [1]
    assert call(app, "glyphtoon_set_text", page_id=pid, block_id=1, text="BYE")[1]["text"] == "BYE"
    assert call(app, "glyphtoon_set_text", page_id=pid, block_id=9, text="x")[0] is True
    assert app.pages[pid]["edits"] == {0: "HELLO", 1: "BYE"}
    err, saved = call(app, "glyphtoon_save_page", page_id=pid, format="png", font=fonts[0]["name"])
    assert not err and os.path.getsize(saved["saved_to"]) > 500
    assert call(app, "glyphtoon_save_page", page_id=pid, format="exe")[0] is True
    assert call(app, "glyphtoon_save_page", page_id=pid, font="No Such Font")[0] is True


def test_stdio_process_speaks_json_rpc():
    env = dict(os.environ, GLYPHTOON_URL="http://127.0.0.1:1")
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "glyphtoon_mcp.py")],
                         input="\n".join(json.dumps(m) for m in msgs) + "\nnot json\n",
                         capture_output=True, text=True, env=env, timeout=30)
    lines = [json.loads(x) for x in out.stdout.splitlines()]
    assert [x["id"] for x in lines] == [1, 2, None]  # the notification got no reply; bad JSON got an error
    assert lines[2]["error"]["code"] == -32700 and len(lines[1]["result"]["tools"]) == 6


def test_main_refuses_a_non_local_url():
    env = dict(os.environ, GLYPHTOON_URL="http://example.com")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "glyphtoon_mcp.py")],
                         input="", capture_output=True, text=True, env=env, timeout=30)
    assert out.returncode == 2 and "this computer" in out.stderr
