#!/usr/bin/env python3
"""GlyphToon MCP server (stdio): lets an AI agent open, scan, translate and save comic pages.

It talks to a *running* GlyphToon (start it first: `python glyphtoon.py --no-browser`) over its local
HTTP API, so every model, setting and API key stays inside GlyphToon. Nothing here needs the `mcp`
package: the protocol is plain JSON-RPC lines on stdin/stdout.

Register it with an MCP client, e.g. in a Claude Desktop / Claude Code config:
    {"mcpServers": {"glyphtoon": {"command": "python", "args": ["scripts/glyphtoon_mcp.py"]}}}
Set GLYPHTOON_URL if the app is not on http://127.0.0.1:8765. Only localhost URLs are accepted.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from urllib.parse import quote, urlparse

PROTOCOL_VERSION = "2025-03-26"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_IMAGE_BYTES = 60 * 1024 * 1024
SAVE_FORMATS = ("png", "jpg", "webp", "psd")


class ToolError(Exception):
    """A problem the agent should read and react to (reported as isError, not a crash)."""


class GlyphToon:
    """Thin client for the local GlyphToon API, holding the text edits an agent makes per page."""

    def __init__(self, base_url=None):
        base = (base_url or os.environ.get("GLYPHTOON_URL") or "http://127.0.0.1:8765").rstrip("/")
        host = urlparse(base).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ToolError("GLYPHTOON_URL must point at this computer (127.0.0.1 / localhost).")
        self.base = base
        self.pages = {}  # page_id -> {"name", "blocks": [..], "edits": {block_id: text}}

    # -- http -----------------------------------------------------------
    def _call(self, method, path, body=None, headers=None, timeout=600):
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        h = dict(headers or {})
        if isinstance(body, (dict, list)):
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8", "replace")).get("error", "")
            except Exception:
                msg = ""
            raise ToolError(msg or f"GlyphToon answered HTTP {e.code} for {path}")
        except (urllib.error.URLError, OSError) as e:
            raise ToolError(f"Cannot reach GlyphToon at {self.base} ({e}). Start it with "
                            "`python glyphtoon.py --no-browser`.")
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def _page(self, page_id):
        if page_id not in self.pages:
            raise ToolError(f"Unknown page_id {page_id!r}. Call glyphtoon_open_image first.")
        return self.pages[page_id]

    # -- tools ----------------------------------------------------------
    def list_fonts(self):
        return [{"name": f["name"], "style": f.get("style", "")} for f in self._call("GET", "/api/fonts")]

    def open_image(self, path):
        path = os.path.abspath(os.path.expanduser(str(path)))
        if not path.lower().endswith(IMAGE_EXT):
            raise ToolError("Only .png, .jpg, .jpeg, .webp and .bmp pages can be opened.")
        if not os.path.isfile(path):
            raise ToolError(f"No such file: {path}")
        if os.path.getsize(path) > MAX_IMAGE_BYTES:
            raise ToolError("That image is larger than 60 MB.")
        with open(path, "rb") as f:
            raw = f.read()
        out = self._call("POST", "/api/open", raw, {"X-Filename": quote(os.path.basename(path))})
        self.pages[out["id"]] = {"name": out["name"], "blocks": [], "edits": {}}
        return {"page_id": out["id"], "name": out["name"], "width": out["w"], "height": out["h"]}

    def scan_page(self, page_id):
        page = self._page(page_id)
        out = self._call("POST", f"/api/scan/{page_id}", {"force": True})
        page["blocks"] = out["blocks"]
        page["edits"] = {}
        return {"page_id": page_id, "bubbles": [{"id": b["id"], "text": b["text"], "box": b["box"],
                                                 "sfx": b.get("sfx_cat", "dialogue")} for b in out["blocks"]]}

    def translate_page(self, page_id):
        page = self._page(page_id)
        if not page["blocks"]:
            raise ToolError("Nothing to translate: scan the page first (or it has no text).")
        sent = [{"id": b["id"], "text": page["edits"].get(b["id"], b["text"]), "seam_key": b.get("seam_key", "")}
                for b in page["blocks"]
                if b.get("auto", True) and (page["edits"].get(b["id"], b["text"]) or "").strip()]
        out = self._call("POST", f"/api/translate/{page_id}", {"blocks": sent})
        for k, v in (out.get("translations") or {}).items():
            page["edits"][int(k)] = v
        return {"page_id": page_id, "translations": {int(k): v for k, v in (out.get("translations") or {}).items()},
                "untranslated_ids": out.get("missing", [])}

    def set_text(self, page_id, block_id, text):
        page = self._page(page_id)
        if int(block_id) not in {b["id"] for b in page["blocks"]}:
            raise ToolError(f"Bubble {block_id} is not on this page.")
        page["edits"][int(block_id)] = str(text)
        return {"page_id": page_id, "block_id": int(block_id), "text": str(text)}

    def save_page(self, page_id, format="png", font=None):
        page = self._page(page_id)
        if format not in SAVE_FORMATS:
            raise ToolError(f"format must be one of {', '.join(SAVE_FORMATS)}.")
        fonts = self._call("GET", "/api/fonts")
        if not fonts:
            raise ToolError("GlyphToon has no fonts installed. Add one to its fonts folder.")
        chosen = next((f for f in fonts if font and f["name"].lower() == str(font).lower()), None) \
            if font else fonts[0]
        if chosen is None:
            raise ToolError(f"Unknown font {font!r}. Call glyphtoon_list_fonts.")
        blocks = [{"id": b["id"], "text": page["edits"].get(b["id"], b["text"]),
                   "enabled": b.get("auto", True) or b["id"] in page["edits"]}
                  for b in page["blocks"]]
        out = self._call("POST", f"/api/save/{page_id}?fmt={format}",
                         {"font_id": chosen["id"], "settings": {}, "blocks": blocks})
        return {"page_id": page_id, "saved_to": out["path"]}


TOOLS = [
    ("glyphtoon_list_fonts", "List the fonts GlyphToon can letter with.", {}, [], "list_fonts"),
    ("glyphtoon_open_image", "Open a local page image (png/jpg/webp/bmp) in GlyphToon. Returns its page_id.",
     {"path": {"type": "string", "description": "Absolute path of the image file"}}, ["path"], "open_image"),
    ("glyphtoon_scan_page", "OCR a page and return its bubbles (id, text, box, sfx category).",
     {"page_id": {"type": "string"}}, ["page_id"], "scan_page"),
    ("glyphtoon_translate_page",
     "Translate every bubble with the provider set up in GlyphToon's Settings. Edits are kept for saving.",
     {"page_id": {"type": "string"}}, ["page_id"], "translate_page"),
    ("glyphtoon_set_text", "Replace one bubble's text (for example after proofreading).",
     {"page_id": {"type": "string"}, "block_id": {"type": "integer"}, "text": {"type": "string"}},
     ["page_id", "block_id", "text"], "set_text"),
    ("glyphtoon_save_page", "Clean the page, letter it with the edited text and save it into GlyphToon's output "
     "folder. format: png, jpg, webp or psd (layers).",
     {"page_id": {"type": "string"}, "format": {"type": "string", "enum": list(SAVE_FORMATS)},
      "font": {"type": "string", "description": "Font name from glyphtoon_list_fonts (default: first font)"}},
     ["page_id"], "save_page"),
]


def handle(app, msg):
    """One JSON-RPC message -> response dict, or None for notifications."""
    mid, method, params = msg.get("id"), msg.get("method", ""), msg.get("params") or {}
    if mid is None:  # notification (initialized, cancelled, ...)
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, text):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": text}}

    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "glyphtoon", "version": "1.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{"name": n, "description": d,
                              "inputSchema": {"type": "object", "properties": props, "required": req}}
                             for n, d, props, req, _m in TOOLS]})
    if method == "tools/call":
        spec = next((t for t in TOOLS if t[0] == params.get("name")), None)
        if spec is None:
            return err(-32602, f"Unknown tool {params.get('name')!r}")
        args = params.get("arguments") or {}
        try:
            missing = [k for k in spec[3] if k not in args]
            if missing:
                raise ToolError("Missing argument(s): " + ", ".join(missing))
            result = getattr(app, spec[4])(**{k: v for k, v in args.items() if k in spec[2]})
            return ok({"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]})
        except ToolError as e:
            return ok({"content": [{"type": "text", "text": str(e)}], "isError": True})
        except Exception as e:  # never let a bad call kill the server
            return ok({"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True})
    return err(-32601, f"Method not found: {method}")


def main():
    try:
        app = GlyphToon()
    except ToolError as e:
        print(str(e), file=sys.stderr)
        return 2
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle(app, json.loads(line))
        except ValueError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
