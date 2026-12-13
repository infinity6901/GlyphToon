#!/usr/bin/env python3
"""Smoke test for a running (or packaged) GlyphToon.

  python scripts/smoke_test.py --exe path/to/GlyphToon[.exe] --cycles 3
  python scripts/smoke_test.py --source glyphtoon.py --cycles 2     # run from source

Starts the app headless, then repeatedly: open a page -> scan -> render -> save, plus a .cbz
round trip and a cross-site request check. Exits non-zero on the first failure.
Needs only the standard library plus Pillow (to draw the test page).
"""
import argparse
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

from PIL import Image, ImageDraw, ImageFont


def make_page(n=0):
    img = Image.new("RGB", (800, 700), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 740, 360), fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    try:
        font = ImageFont.load_default(size=34)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    lines = ["THE TOWER IS NOT A", "PLACE FOR WEAKLINGS", f"TRY NUMBER {n}"]
    for i, ln in enumerate(lines):
        d.text((400, 160 + i * 52), ln, font=font, fill=(0, 0, 0), anchor="mm")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class Client:
    def __init__(self, base):
        self.base = base

    def call(self, method, path, data=None, headers=None, expect=200):
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                code, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, body = e.code, e.read()
        if expect is not None and code != expect:
            raise SystemExit(f"FAIL {method} {path}: HTTP {code} (wanted {expect}): {body[:200]!r}")
        return code, body

    def json(self, method, path, obj=None, headers=None, expect=200):
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        _, body = self.call(method, path, None if obj is None else json.dumps(obj).encode(), h, expect)
        return json.loads(body) if body else {}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--exe")
    g.add_argument("--source")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--startup-timeout", type=int, default=180)
    a = ap.parse_args()

    port = free_port()
    home = tempfile.mkdtemp(prefix="glyphtoon-smoke-")
    env = dict(os.environ, HOME=home, USERPROFILE=home)
    cmd = ([a.exe] if a.exe else [sys.executable, a.source]) + ["--no-browser", "--port", str(port)]
    print("starting:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = Client(f"http://127.0.0.1:{port}")
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"FAIL app exited early with code {proc.returncode}")
            try:
                c.call("GET", "/api/settings")
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                if time.time() - t0 > a.startup_timeout:
                    raise SystemExit("FAIL app did not start in time")
                time.sleep(1)
        print(f"up after {time.time() - t0:.1f}s", flush=True)

        # --- the web frontend must be served (catches a packaged app that
        # forgot to bundle the web/ data files in)
        _, home = c.call("GET", "/")
        if b"GlyphToon" not in home or b"app.js" not in home:
            raise SystemExit("FAIL homepage did not serve the GlyphToon web UI")
        _, js = c.call("GET", "/app.js")
        if len(js) < 1000:
            raise SystemExit("FAIL app.js missing or suspiciously small")
        print("ok  web UI served", flush=True)

        # --- security: cross-site requests must be refused, the API key must not be echoed
        c.call("POST", "/api/settings", b'{"vlm_base_url":"http://attacker.example/v1"}',
               {"Origin": "https://evil.example", "Content-Type": "text/plain"}, expect=403)
        c.call("GET", "/api/settings", headers={"Host": "evil.example"}, expect=403)
        s = c.json("GET", "/api/settings")["settings"]
        assert s.get("vlm_api_key", "") == "", "API key must not be sent to the page"
        assert "attacker" not in s.get("vlm_base_url", ""), "foreign request changed settings"
        print("ok  cross-site requests refused", flush=True)

        fonts = c.json("GET", "/api/fonts")
        if not fonts:
            raise SystemExit("FAIL no fonts found on this machine")
        fid = fonts[0]["id"]
        st = {"size": 100, "spacing": 100, "bold": 0, "upper": False, "color_mode": "auto"}

        pages = []
        for n in range(1, a.cycles + 1):
            t = time.time()
            png = make_page(n)
            _, body = c.call("POST", "/api/open", png, {"X-Filename": f"page{n}.png"})
            pid = json.loads(body)["id"]
            _, body = c.call("POST", f"/api/scan/{pid}", b"")
            blocks = json.loads(body)["blocks"]
            if not blocks:
                raise SystemExit(f"FAIL cycle {n}: no text found on the test page")
            text = " ".join(b["text"] for b in blocks).upper()
            if not any(w in text for w in ("TOWER", "WEAK", "PLACE", "NUMBER")):
                raise SystemExit(f"FAIL cycle {n}: OCR read nothing sensible: {text!r}")
            payload = {"font_id": fid, "settings": st,
                       "blocks": [{"id": b["id"], "text": b["text"], "enabled": True} for b in blocks]}
            _, img = c.call("POST", f"/api/render/{pid}?fmt=jpg", json.dumps(payload).encode(),
                            {"Content-Type": "application/json"})
            if len(img) < 2000 or img[:2] != b"\xff\xd8":
                raise SystemExit(f"FAIL cycle {n}: render did not return a JPEG")
            saved = c.json("POST", f"/api/save/{pid}?fmt=png", payload)["path"]
            if not os.path.isfile(saved) or os.path.getsize(saved) < 2000:
                raise SystemExit(f"FAIL cycle {n}: saved file missing: {saved}")
            if n == 1:  # layered PSD export must work in the frozen app too
                psd = c.json("POST", f"/api/save/{pid}?fmt=psd", payload)["path"]
                with open(psd, "rb") as f:
                    if f.read(4) != b"8BPS":
                        raise SystemExit("FAIL PSD export did not write a Photoshop file")
            pages.append((pid, payload))
            print(f"ok  cycle {n}/{a.cycles}  ({len(blocks)} blocks, {time.time() - t:.1f}s)", flush=True)

        # --- .cbz round trip
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w") as z:
            for n in (10, 2, 1):  # deliberately out of natural order
                z.writestr(f"ch/{n}.png", make_page(n))
            z.writestr("ComicInfo.xml", "<ComicInfo><Title>Smoke</Title></ComicInfo>")
        _, body = c.call("POST", "/api/open_cbz", mem.getvalue(), {"X-Filename": "Smoke%20Book.cbz"})
        info = json.loads(body)
        names = [p["name"] for p in info["pages"]]
        if names != ["ch/1.png", "ch/2.png", "ch/10.png"]:
            raise SystemExit(f"FAIL cbz page order: {names}")
        out = c.json("POST", "/api/save_cbz", {
            "font_id": fid, "settings": st, "fmt": "jpg",
            "pages": [{"id": p["id"], "blocks": []} for p in info["pages"]]})
        with zipfile.ZipFile(out["path"]) as z:
            members = z.namelist()
            if len([m for m in members if m.endswith(".jpg")]) != 3 or "ComicInfo.xml" not in members:
                raise SystemExit(f"FAIL cbz contents: {members}")
        print("ok  .cbz open + save round trip", flush=True)
        print("SMOKE TEST PASSED")
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
