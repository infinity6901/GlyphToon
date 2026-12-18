"""GlyphToon core server — HTTP API, static file serving, route dispatch.

Serves the web/ frontend from a fixed whitelist (index.html, style.css, app.js),
never a generic "serve any path" handler. Every web/ response carries
Cache-Control: no-store and index.html references assets with ?v=APP_VERSION.
All mutating endpoints are guarded by _is_local_request(mutating=True).
"""
import io
import json
import os
import re
import sys
import zipfile
import threading

import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlparse, parse_qs

from . import ocr as ocr_mod
from . import translate as tmod
from . import sfx as sfx_mod
from PIL import Image, ImageFont
import cv2

from .config import (
    Page, SETTINGS_PATH, OUT_DIR, FONT_DIR, MODELS_DIR,
    IMG_EXT, MAX_CBZ_ENTRIES, MAX_CBZ_ENTRY_BYTES, MAX_UPLOAD_BYTES,
    MAX_CBZ_BYTES, MAX_CBZ_TOTAL_BYTES, MAX_PAGES, APP_VERSION, MODEL_SPECS, _public_settings,
    SCAN_KEYS, MODEL_KEYS,
    save_app_settings, load_app_settings, get_models_status,
    download_model,
)
from .ocr import (
    SEAM_CACHE, _page_locks, _page_locks_guard, _lock_for_page,
    scan_page, get_device_status,
)
from .render import (
    sanitize_render_settings, list_fonts, _extract_font_zip,
    render_page, inspect_page,
)
from . import maskedit
from .psdexport import build_psd
from .translate import (
    test_connection, translate_with_retry, TranslateCancelled,
)

# DEFAULT_APP_SETTINGS is imported above from .config (re-exported here and
# via glyphtoon.py for anything importing the old monolith names).

# --- App state (mirrors the old module-level globals) ---
PAGES = {}
THUMB_CACHE = {}
BOOKS = {}

SEAM_OVL = ocr_mod.SEAM_OVL


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^\w.\- ]", "_", stem)[:100] or "page"


def safe_title(title):
    """Like safe_stem for a title that has no file extension ("Vol. 2" stays whole)."""
    return re.sub(r"[^\w.\- ]", "_", title)[:100].strip(" .") or "pages"


def content_disposition(filename):
    """HTTP headers are latin-1 only: ASCII fallback plus the real name in UTF-8 (RFC 6266)."""
    ascii_name = re.sub(r'[^\x20-\x7e]|["\\]', "_", filename)
    return "attachment; filename=\"%s\"; filename*=UTF-8''%s" % (ascii_name, quote(filename, safe=""))


def invalidate_scans():
    """Scan settings changed: forget every detection/OCR result so the next scan really runs."""
    SEAM_CACHE.clear()
    for page in list(PAGES.values()):
        with _lock_for_page(page.id):
            page.blocks = page.det_boxes = page.bubble_hulls = page.seam_neighbors = None
            page.manual.clear()
            page.erase_cache.clear()


def unique_path(path):
    """Never overwrite an earlier save: 'page_retyped.png' -> '..._2.png'."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    for i in range(2, 10000):
        cand = "%s_%d%s" % (stem, i, ext)
        if not os.path.exists(cand):
            return cand
    return path


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def block_json(b):
    sfx_cat = getattr(b, "sfx_cat", None) or sfx_mod.classify_sfx(b.text)
    if sfx_cat not in sfx_mod.SFX_ROLES and sfx_cat != sfx_mod.DEFAULT_SFX_CAT:
        sfx_cat = sfx_mod.classify_sfx(b.text)
    return {"id": b.id, "box": list(b.box), "text": b.text,
            "flat": b.flat, "auto": b.auto,
            "bg": list(b.bg), "color": list(b.color),
            "seam": b.seam, "seam_key": b.seam_key,
            "strokes": len(getattr(b, "strokes", None) or []),
            "mask_editable": maskedit.can_edit(b),
            "clean_mode": b.clean_mode,
            "sfx_cat": sfx_cat,
            "sfx_style": getattr(b, "sfx_style", None) or "auto",
            "sfx_tilt": getattr(b, "sfx_tilt", None),
            "sfx_outline": getattr(b, "sfx_outline", None),
            "sfx_shadow": getattr(b, "sfx_shadow", None)}


def _parse_edits(req):
    """(edits, extra_blocks, deleted_ids) from a render/inspect/save payload."""
    req = req if isinstance(req, dict) else {}
    edits = {}
    for e in req.get("blocks") or []:
        try:
            edits[int(e["id"])] = e
        except Exception:
            raise ValueError("A bubble edit was missing its number.")
    extra = req.get("extra_blocks") or []
    if not isinstance(extra, list):
        raise ValueError("Drawn bubbles were in the wrong format.")
    deleted = set()
    for d in req.get("deleted") or []:
        try:
            deleted.add(int(d))
        except Exception:
            raise ValueError("A removed bubble was missing its number.")
    return edits, extra, deleted


def _render_settings_from(req, fonts):
    req = req if isinstance(req, dict) else {}
    font = next((f for f in fonts if f["id"] == req.get("font_id")), None)
    if font is None:
        raise ValueError("Pick a font first.")
    return sanitize_render_settings(req.get("settings"), font["path"])


# ----------------------------------------------------------------------------
# Web / static file serving (Phase 0: cache-busting)
# ----------------------------------------------------------------------------

_WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
_WEB_WHITELIST = {"index.html", "style.css", "app.js"}


def _web_dir_frozen():
    """Resolve the web folder, using sys._MEIPASS when the app is frozen."""
    if getattr(__import__("sys"), "frozen", False):
        import sys as _sys
        return os.path.join(getattr(_sys, "_MEIPASS", ""), "web")
    return _WEB_DIR


def _serve_web_file(handler, filename):
    """Serve one whitelisted web/ file with Cache-Control: no-store."""
    if filename not in _WEB_WHITELIST:
        handler._fail("not found", 404)
        return
    web_dir = _web_dir_frozen()
    path = os.path.join(web_dir, filename)
    if not os.path.isfile(path):
        handler._fail("not found", 404)
        return
    ctype = {"index.html": "text/html; charset=utf-8",
             "style.css": "text/css",
             "app.js": "application/javascript"}[filename]
    with open(path, "rb") as f:
        data = f.read()
    handler._send(200, data, ctype, headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------
# HTTP handler
# ----------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "GlyphToon/" + APP_VERSION

    def log_message(self, *a):
        pass

    # --- helpers -----------------------------------------------------------

    def _send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        extra = dict(headers or {})
        if "Cache-Control" not in extra:
            extra["Cache-Control"] = "no-store"
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _body(self, limit=MAX_UPLOAD_BYTES):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n > limit:
            raise ValueError(
                "That file is too large (max %d MB)." % (limit // (1024 * 1024)))
        return self.rfile.read(n) if n else b""

    def _fail(self, msg, code=400):
        self._send(code, {"error": msg})

    def _is_local_request(self, mutating=False):
        """Block DNS-rebinding and cross-site requests from other web pages."""
        allowed_hosts = {"127.0.0.1", "localhost", "::1"}
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return False
        parsed_host = urlparse("http://" + host_hdr)
        if (parsed_host.hostname or "").lower() not in allowed_hosts:
            return False
        srv_port = getattr(self.server, "server_port", None)
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            if mutating or self.path.startswith("/api/"):
                return False
            if (self.headers.get("Sec-Fetch-Mode") or "").strip().lower() != "navigate":
                return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return False
            ou = urlparse(origin)
            if ou.scheme not in ("http", "https") or (ou.hostname or "").lower() not in allowed_hosts:
                return False
            o_port = ou.port or (443 if ou.scheme == "https" else 80)
            if srv_port and o_port != srv_port:
                return False
        elif mutating:
            ref = (self.headers.get("Referer") or "").strip()
            if ref:
                ru = urlparse(ref)
                if ru.scheme not in ("http", "https") or (ru.hostname or "").lower() not in allowed_hosts:
                    return False
                r_port = ru.port or (443 if ru.scheme == "https" else 80)
                if srv_port and r_port != srv_port:
                    return False
        return True

    # --- GET ---------------------------------------------------------------

    def do_GET(self):
        if not self._is_local_request(mutating=False):
            return self._fail("Forbidden: cross-site or non-local request blocked.", 403)
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]

        # Static web/ files (whitelist, cache-busted)
        if not parts:
            return _serve_web_file(self, "index.html")
        if len(parts) == 1 and parts[0] in _WEB_WHITELIST:
            return _serve_web_file(self, parts[0])

        if parts[:2] == ["api", "fonts"]:
            refresh = "refresh=1" in urlparse(self.path).query
            return self._send(200, [{k: v for k, v in f.items() if k != "path"} for f in list_fonts(refresh=refresh)])
        if parts == ["api", "settings"]:
            cfg = load_app_settings()
            return self._send(200, {
                "settings": _public_settings(cfg),
                "models": get_models_status(cfg),
                "device": get_device_status(cfg),
                "scan_keys": list(SCAN_KEYS),
                "paths": {"output": OUT_DIR, "fonts": FONT_DIR, "models": MODELS_DIR, "settings": SETTINGS_PATH},
            })
        if parts[:2] == ["api", "mask"] and len(parts) == 4:
            return self.api_mask(parts[2], parts[3], write=False)
        if parts[:2] == ["api", "thumb"] and len(parts) == 3:
            return self.api_thumb(parts[2], parse_qs(u.query))
        if parts[:2] == ["api", "original"] and len(parts) == 3:
            p = PAGES.get(parts[2])
            if not p:
                return self._fail("unknown page", 404)
            return self._send(200, p.raw, p.mime,
                              headers={"Cache-Control": "private, max-age=86400, immutable"})
        if parts[:2] == ["api", "fontfile"] and len(parts) == 3:
            return self.api_fontfile(parts[2])
        self._fail("not found", 404)

    def api_thumb(self, pid, q):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        try:
            w = max(48, min(320, int((q.get("w") or ["96"])[0])))
        except Exception:
            w = 96
        key = (pid, w)
        data = THUMB_CACHE.get(key)
        if data is None:
            if len(THUMB_CACHE) > 600:
                THUMB_CACHE.clear()
            h0, w0 = page.bgr.shape[:2]
            nh = max(1, int(round(h0 * w / max(1, w0))))
            import cv2 as _cv2
            small = _cv2.resize(page.bgr, (w, nh), interpolation=_cv2.INTER_AREA)
            ok, buf = _cv2.imencode(".jpg", small, [_cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                return self._fail("could not make a thumbnail", 500)
            data = buf.tobytes()
            THUMB_CACHE[key] = data
        return self._send(200, data, "image/jpeg",
                          headers={"Cache-Control": "private, max-age=3600"})

    def api_fontfile(self, fid):
        try:
            fid = int(fid)
        except Exception:
            return self._fail("unknown font", 404)
        fonts = list_fonts()
        font = next((f for f in fonts if f["id"] == fid), None)
        if font is None or not os.path.isfile(font["path"]):
            return self._fail("unknown font", 404)
        ext = os.path.splitext(font["path"])[1].lower()
        mime = {".ttf": "font/ttf", ".otf": "font/otf"}.get(ext, "application/octet-stream")
        with open(font["path"], "rb") as f:
            data = f.read()
        return self._send(200, data, mime, headers={
            "Cache-Control": "private, max-age=86400",
        })

    # --- POST --------------------------------------------------------------

    def do_POST(self):
        if not self._is_local_request(mutating=True):
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
                if 0 < n <= 65536:
                    self.rfile.read(n)
            except Exception:
                pass
            return self._fail("Forbidden: cross-site or non-local request blocked.", 403)
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        q = parse_qs(u.query)
        try:
            if parts == ["api", "open"]:
                return self.api_open()
            if parts == ["api", "open_cbz"]:
                return self.api_open_cbz()
            if parts == ["api", "save_cbz"]:
                return self.api_save_cbz()
            if parts == ["api", "upload_font"]:
                return self.api_upload_font()
            if parts == ["api", "settings"]:
                return self.api_save_settings()
            if parts == ["api", "models", "download"]:
                return self.api_download_model()
            if parts == ["api", "clear_pages"]:
                return self.api_clear_pages()
            if parts == ["api", "close_page"]:
                return self.api_close_page()
            if parts == ["api", "open_folder"]:
                return self.api_open_folder()
            # --- Translation (Phase 1) ---
            if parts == ["api", "translate", "test"]:
                return self.api_translate_test()
            if parts == ["api", "translate", "cancel"]:
                return self.api_translate_cancel()
            if len(parts) == 3 and parts[:2] == ["api", "translate"]:
                return self.api_translate(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "scan"]:
                return self.api_scan(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "ocr_box"]:
                return self.api_ocr_box(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "inspect"]:
                return self.api_inspect(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "render"]:
                return self.api_render(parts[2], q.get("fmt", ["jpg"])[0], save=False,
                                       stage=q.get("stage", [""])[0])
            if len(parts) == 3 and parts[:2] == ["api", "save"]:
                return self.api_render(parts[2], q.get("fmt", ["png"])[0], save=True)
            if len(parts) == 3 and parts[:2] == ["api", "preview_clean"]:
                return self.api_preview_clean(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "detect"]:
                return self.api_detect(parts[2])
            if len(parts) == 4 and parts[:2] == ["api", "mask"]:
                return self.api_mask(parts[2], parts[3], write=True)
        except ValueError as e:
            return self._fail(str(e), 400)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._fail(f"{type(e).__name__}: {e}", 500)
        self._fail("not found", 404)

    # --- existing API methods ---------------------------------------------

    def api_open(self):
        if len(PAGES) >= MAX_PAGES:
            return self._fail("Too many pages are open. Close some pages first.")
        data = self._body()
        if not data:
            return self._fail("That file was empty.")
        name = unquote(self.headers.get("X-Filename", "page.png"))
        import cv2 as _cv2
        import numpy as _np
        arr = _cv2.imdecode(_np.frombuffer(data, _np.uint8), _cv2.IMREAD_COLOR)
        if arr is None:
            return self._fail("Could not read that image.")
        ext = os.path.splitext(name)[1].lower()
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}.get(ext, "image/png")
        pid = __import__("uuid").uuid4().hex[:10]
        PAGES[pid] = Page(pid, name, data, mime, arr)
        self._send(200, {"id": pid, "name": name, "w": arr.shape[1], "h": arr.shape[0]})

    def api_open_cbz(self):
        data = self._body(MAX_CBZ_BYTES)
        if not data:
            return self._fail("That file was empty.")
        name = os.path.basename(unquote(self.headers.get("X-Filename", "book.cbz")))
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            return self._fail("That doesn't look like a valid .cbz / .zip file.")
        infos = [i for i in zf.infolist()
                 if not i.is_dir() and i.filename.lower().endswith(IMG_EXT)
                 and "__MACOSX" not in i.filename and not os.path.basename(i.filename).startswith("._")]
        if len(infos) > MAX_CBZ_ENTRIES:
            return self._fail(f"Too many images in that archive (max {MAX_CBZ_ENTRIES}).")
        if len(PAGES) + len(infos) > MAX_PAGES:
            return self._fail("Too many pages are open. Close some pages first.")
        if sum(i.file_size for i in infos if i.file_size <= MAX_CBZ_ENTRY_BYTES) > MAX_CBZ_TOTAL_BYTES:
            return self._fail("That archive unpacks to more than %d MB. Split it into smaller files."
                              % (MAX_CBZ_TOTAL_BYTES // (1024 * 1024)))
        infos.sort(key=lambda i: natural_key(i.filename))
        comicinfo = None
        for i in zf.infolist():
            if os.path.basename(i.filename).lower() == "comicinfo.xml" and i.file_size < 2_000_000:
                comicinfo = zf.read(i)
                break
        book = __import__("uuid").uuid4().hex[:8]
        BOOKS[book] = {"name": os.path.splitext(name)[0], "comicinfo": comicinfo}
        out, skipped = [], 0
        for i in infos:
            if i.file_size > MAX_CBZ_ENTRY_BYTES:
                skipped += 1
                continue
            raw = zf.read(i)
            arr = cv2_imdecode(raw)
            if arr is None:
                skipped += 1
                continue
            ext = os.path.splitext(i.filename)[1].lower()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}.get(ext, "image/png")
            pid = __import__("uuid").uuid4().hex[:10]
            label = i.filename.replace("\\", "/")
            PAGES[pid] = Page(pid, label, raw, mime, arr, book=book, entry=label)
            out.append({"id": pid, "name": label, "w": arr.shape[1], "h": arr.shape[0], "book": book})
        self._send(200, {"book": book, "name": BOOKS[book]["name"], "pages": out, "skipped": skipped})

    def api_save_cbz(self):
        req = json.loads(self._body() or b"{}")
        settings = _render_settings_from(req, list_fonts())
        fmt = req.get("fmt", "png")
        if fmt == "psd":  # layered files don't belong inside a reading archive
            fmt = "png"
        items = req.get("pages", [])
        if not items:
            return self._fail("Open some pages first.")
        first_book = next((PAGES[i["id"]].book for i in items if i["id"] in PAGES and PAGES[i["id"]].book), None)
        title = BOOKS[first_book]["name"] if first_book else "GlyphToon pages"
        comicinfo = BOOKS[first_book]["comicinfo"] if first_book else None
        os.makedirs(OUT_DIR, exist_ok=True)
        out = unique_path(os.path.join(OUT_DIR, f"{safe_title(title)}_retyped.cbz"))
        width = len(str(len(items)))
        download = "download=1" in urlparse(self.path).query
        written = 0
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, it in enumerate(items):
                n = idx + 1
                page = PAGES.get(it["id"])
                if page is None:
                    continue
                prev_p = PAGES.get(items[idx - 1]["id"]) if idx > 0 else None
                next_p = PAGES.get(items[idx + 1]["id"]) if idx + 1 < len(items) else None
                written += 1
                scan_page(page, prev_page=prev_p, next_page=next_p)
                edits, extra, deleted = _parse_edits(it)
                img = render_page(page, settings, edits, extra, deleted, prev_page=prev_p, next_page=next_p)
                ibuf = io.BytesIO()
                if fmt == "jpg":
                    img.save(ibuf, "JPEG", quality=95)
                    ext = "jpg"
                elif fmt == "webp":
                    img.save(ibuf, "WEBP", quality=92)
                    ext = "webp"
                else:
                    img.save(ibuf, "PNG")
                    ext = "png"
                zf.writestr(f"{n:0{width}d}_{safe_stem(page.name)}.{ext}", ibuf.getvalue())
            if comicinfo:
                zf.writestr("ComicInfo.xml", comicinfo)
        if download:
            with open(out, "rb") as f:
                data = f.read()
            return self._send(200, data, "application/zip", headers={
                "Content-Disposition": content_disposition("%s_retyped.cbz" % safe_title(title)),
            })
        self._send(200, {"path": out, "pages": written})

    def api_upload_font(self):
        data = self._body(25 * 1024 * 1024)
        name = os.path.basename(unquote(self.headers.get("X-Filename", "font.ttf")))
        os.makedirs(FONT_DIR, exist_ok=True)
        safe = re.sub(r"[^\w.\- ]", "_", name)
        path = os.path.join(FONT_DIR, safe)
        tmp = path + ".upload"  # neither a font nor a zip extension, so it is never listed
        if not name.lower().endswith((".zip", ".ttf", ".otf")):
            return self._fail("Please choose a .ttf/.otf font file, or a .zip font pack.")
        with open(tmp, "wb") as f:
            f.write(data)
        try:
            if name.lower().endswith(".zip"):
                # A whole font pack: keep the zip in the fonts folder (it will be
                # re-unpacked harmlessly on later refreshes) and unpack it now.
                extracted = _extract_font_zip(tmp, os.path.join(FONT_DIR, os.path.splitext(safe)[0].strip() or "fontpack"))
                if not extracted:
                    return self._fail("That zip didn't contain any usable .ttf/.otf fonts.")
                os.replace(tmp, path)
                fonts = list_fonts(refresh=True)
                fid = next((f["id"] for f in fonts if f["path"] in extracted), None)
                if fid is None:  # de-duplicated against an identical installed font
                    bases = {os.path.basename(p).lower() for p in extracted}
                    fid = next((f["id"] for f in fonts
                                if os.path.basename(f["path"]).lower() in bases), None)
                return self._send(200, {"id": fid})
            try:
                ImageFont.truetype(io.BytesIO(data), 12)
            except Exception:
                return self._fail("That file isn't a usable font.")
            os.replace(tmp, path)
            fonts = list_fonts(refresh=True)
            self._send(200, {"id": next((f["id"] for f in fonts if f["path"] == path), None)})
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def api_save_settings(self):
        req = json.loads(self._body() or b"{}")
        before = load_app_settings()
        cfg, _changed = save_app_settings(req)
        rescan = any(before.get(k) != cfg.get(k) for k in SCAN_KEYS)
        if rescan:
            invalidate_scans()
        if any(before.get(k) != cfg.get(k) for k in MODEL_KEYS):
            with ocr_mod._ocr_lock:
                ocr_mod._ocr_cache.clear()
            from .inpaint import clear_inpaint_cache, clear_lama_sessions
            from .layout import clear_layout_session
            clear_inpaint_cache()
            clear_lama_sessions()
            clear_layout_session()
        self._send(200, {
            "settings": _public_settings(cfg),
            "models": get_models_status(cfg),
            "device": get_device_status(cfg),
            "ocr_changed": rescan,
        })

    def api_download_model(self):
        req = json.loads(self._body() or b"{}")
        key = req.get("model", "")
        if key not in MODEL_SPECS:
            return self._fail(f"Unknown model: {key}")
        models = download_model(key)
        self._send(200, {"models": models})

    def api_scan(self, pid):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        prev_p = PAGES.get(req.get("prev_id")) if req.get("prev_id") else None
        next_p = PAGES.get(req.get("next_id")) if req.get("next_id") else None
        force = bool(req.get("force", True))
        scan_page(page, force=force, prev_page=prev_p, next_page=next_p)
        self._send(200, {"blocks": [block_json(b) for b in page.blocks]})

    def api_detect(self, pid):
        """Stage 1: find the text boxes only (no OCR). Boxes are kept for the Scan stage."""
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        boxes = ocr_mod.detect_page(page, force=bool(req.get("force", False)))
        self._send(200, {"boxes": [list(b[:4]) for b in boxes], "kinds": [b[4] for b in boxes],
                         "scanned": page.blocks is not None})

    def api_ocr_box(self, pid):
        """Run OCR on a single user-drawn box [x0, y0, x1, y1] on page pid."""
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        box = req.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return self._fail("Invalid box: expected [x0, y0, x1, y1].", 400)
        try:
            box = [int(round(float(v))) for v in box]
        except Exception:
            return self._fail("Invalid box coordinates.", 400)
        text, score = ocr_mod.ocr_region(page.bgr, box)
        sfx_cat = sfx_mod.classify_sfx(text)
        self._send(200, {"text": text, "score": round(float(score), 4), "sfx_cat": sfx_cat})

    def api_inspect(self, pid):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        scan_page(page)
        req = json.loads(self._body() or b"{}")
        settings = _render_settings_from(req, list_fonts())
        edits, extra, deleted = _parse_edits(req)
        self._send(200, {"blocks": inspect_page(page, settings, edits, extra, deleted)})

    def api_clear_pages(self):
        n = len(PAGES)
        PAGES.clear()
        BOOKS.clear()
        THUMB_CACHE.clear()
        SEAM_CACHE.clear()
        with _page_locks_guard:
            _page_locks.clear()
        tmod.cancel_translations()
        from .inpaint import clear_inpaint_cache
        clear_inpaint_cache()
        self._send(200, {"closed": n})

    def api_close_page(self):
        req = json.loads(self._body() or b"{}")
        pid = str(req.get("id") or "")
        page = PAGES.pop(pid, None)
        for k in [k for k in THUMB_CACHE if k[0] == pid]:
            del THUMB_CACHE[k]
        for k in [k for k in SEAM_CACHE if pid in k]:
            del SEAM_CACHE[k]
        tmod.cancel_translations(pid)
        from .inpaint import clear_inpaint_cache
        clear_inpaint_cache()  # its crops may belong to the closed page
        if page is not None and page.book and not any(p.book == page.book for p in PAGES.values()):
            BOOKS.pop(page.book, None)
        self._send(200, {"closed": page is not None})

    def api_open_folder(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(OUT_DIR)  # noqa: S606 - local-only app, user's own folder
            elif sys.platform == "darwin":
                import subprocess as _subprocess
                _subprocess.run(["open", OUT_DIR], check=True)
            else:
                import subprocess as _subprocess
                _subprocess.run(["xdg-open", OUT_DIR], check=True)
        except Exception as e:
            return self._fail("Could not open the folder: %s" % e)
        self._send(200, {"path": OUT_DIR})

    # --- Translation endpoints (Phase 1) ----------------------------------

    def api_translate(self, pid):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        blocks = tmod.normalise_blocks(req.get("blocks"))
        prev_context = tmod.normalise_context(req.get("prev_context"))
        if not blocks:
            return self._fail("Nothing to translate: no bubbles were sent for this page.", 400)
        # A bubble split across two pages is sent once; its answer is copied to the other copy.
        to_send, aliases = tmod.dedupe_seams(blocks)
        cfg = load_app_settings()
        glossary = req.get("glossary") or cfg.get("translate_glossary", "")
        provider = cfg.get("translate_provider", "gemini")
        base_url = cfg.get("translate_base_url", "http://127.0.0.1:11434/v1")
        model = cfg.get("translate_model", "")
        source_lang = cfg.get("translate_source_lang", "ko")
        target_lang = cfg.get("translate_target_lang", "en")
        style = cfg.get("translate_style", "all_caps_comic")
        api_key, _ = tmod._api_key_for(cfg)

        prompt = tmod._build_prompt(to_send, prev_context, glossary, source_lang, target_lang, style)
        cancel = tmod.begin_translation(pid)
        try:
            translations, usage = translate_with_retry(
                provider, base_url, model, api_key, prompt, cancel=cancel)
            if cancel.is_set():  # Stop was pressed while the request was in flight: drop the answer
                raise TranslateCancelled()
        except TranslateCancelled:
            return self._fail("Translation stopped.", 409)
        finally:
            tmod.end_translation(pid, cancel)

        # Normalise: {id: text} plus the optional sfx_cat tags
        out, tags = {}, {}
        for t in translations or []:
            try:
                bid = int(t["id"])
                out[bid] = str(t.get("text", ""))
                sc = t.get("sfx_cat")
                if sc:
                    tags[bid] = sc
            except Exception:
                continue
        for dup, kept in aliases.items():
            if kept in out:
                out[dup] = out[kept]
            if kept in tags:
                tags[dup] = tags[kept]
        for b in page.blocks or []:
            if b.id in tags:  # tags are keyed by int block id
                b.sfx_cat = tags[b.id]
        sent = {b["id"] for b in blocks if str(b.get("text", "")).strip()}
        missing = sorted(sent - set(out))  # bubbles the model skipped keep their OCR text
        self._send(200, {"translations": out, "sfx_tags": tags, "missing": missing, "usage": usage})

    # --- manual mask brush (Phase 4) ---------------------------------------

    def api_mask(self, pid, bid, write):
        """GET: the bubble's cleaning mask as a red overlay. POST {op: stroke|undo|reset, ...}:
        edit it, then return the new overlay. Strokes are replayed on the detector's mask."""
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        try:
            bid = int(bid)
        except ValueError:
            return self._fail("bubble id must be a number", 400)
        if page.blocks is None:
            return self._fail("Scan this page first.", 409)
        block = next((b for b in page.blocks if b.id == bid), None)
        if block is None:
            return self._fail("bubble not found on this page", 404)
        if not maskedit.can_edit(block):
            return self._fail("This bubble has no editable mask (split bubbles and drawn boxes can't be brushed).", 400)
        if write:
            req = json.loads(self._body() or b"{}")
            H, W = page.bgr.shape[:2]
            with _lock_for_page(page.id):
                maskedit.apply_op(block, str(req.get("op", "stroke")), req, W, H)
                page.erase_cache.clear()  # keyed by bubble ids, not masks
        self._send(200, maskedit.overlay(block))

    def api_translate_cancel(self):
        """Stop button: wake any translation that is waiting to retry and discard in-flight answers."""
        self._send(200, {"cancelled": tmod.cancel_translations()})

    def api_translate_test(self):
        req = json.loads(self._body() or b"{}")
        cfg = load_app_settings()
        provider = req.get("provider") or cfg.get("translate_provider", "gemini")
        base_url = req.get("base_url") or cfg.get("translate_base_url", "http://127.0.0.1:11434/v1")
        model = req.get("model") or cfg.get("translate_model", "")
        api_key = (req.get("api_key") or "").strip()
        if not api_key:
            cfg_for_key = dict(cfg)
            cfg_for_key["translate_provider"] = provider
            api_key, _ = tmod._api_key_for(cfg_for_key)
        result = test_connection(provider, base_url, model, api_key)
        code = 200 if result.get("ok") else 400
        self._send(code, result)

    # --- render ------------------------------------------------------------

    def api_render(self, pid, fmt, save, stage=""):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        prev_p = PAGES.get(req.get("prev_id")) if req.get("prev_id") else None
        next_p = PAGES.get(req.get("next_id")) if req.get("next_id") else None
        scan_page(page, prev_page=prev_p, next_page=next_p)
        settings = _render_settings_from(req, list_fonts())
        edits, extra, deleted = _parse_edits(req)
        if fmt == "psd":
            clean, text = render_page(page, settings, edits, extra, deleted,
                                      prev_page=prev_p, next_page=next_p, layers=True)
            original = Image.fromarray(cv2.cvtColor(page.bgr, cv2.COLOR_BGR2RGB))
            data = build_psd(original, clean, text)  # PsdExportError is a ValueError -> HTTP 400
            if save:
                os.makedirs(OUT_DIR, exist_ok=True)
                out = unique_path(os.path.join(OUT_DIR, f"{safe_stem(page.name)}_retyped.psd"))
                with open(out, "wb") as f:
                    f.write(data)
                return self._send(200, {"path": out})
            return self._send(200, data, "image/vnd.adobe.photoshop")
        if stage == "clean":  # the Inpaint stage on its own: text removed, nothing lettered yet
            img, _text = render_page(page, settings, edits, extra, deleted,
                                     prev_page=prev_p, next_page=next_p, layers=True)
        else:
            img = render_page(page, settings, edits, extra, deleted, prev_page=prev_p, next_page=next_p)
        if fmt not in ("png", "jpg", "webp"):
            fmt = "jpg"
        buf = io.BytesIO()
        if fmt == "png":
            img.save(buf, "PNG")
            ctype, ext = "image/png", "png"
        elif fmt == "webp":
            img.save(buf, "WEBP", quality=95 if save else 88)
            ctype, ext = "image/webp", "webp"
        else:
            img.save(buf, "JPEG", quality=95 if save else 85)
            ctype, ext = "image/jpeg", "jpg"
        if save:
            os.makedirs(OUT_DIR, exist_ok=True)
            out = unique_path(os.path.join(OUT_DIR, f"{safe_stem(page.name)}_retyped.{ext}"))
            with open(out, "wb") as f:
                f.write(buf.getvalue())
            return self._send(200, {"path": out})
        self._send(200, buf.getvalue(), ctype)

    # --- bubble cleaning preview (Phase 2: flat vs neural side-by-side) ---

    def api_preview_clean(self, pid):
        """Return a side-by-side composite PNG: flat fill (left) vs neural
        inpainting (right) for a single detected bubble, so the person can
        pick the better cleaning before exporting."""
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        block_id = req.get("block_id")
        if block_id is None:
            return self._fail("block_id is required", 400)
        try:
            block_id = int(block_id)
        except Exception:
            return self._fail("block_id must be a number", 400)

        scan_page(page)

        block = None
        for b in page.blocks or []:
            if b.id == block_id:
                block = b
                break
        if block is None:
            return self._fail("bubble not found on this page", 404)
        if block.mask is None:
            return self._fail("that bubble has no cleaning mask", 400)

        from .inpaint import clean_bubble
        from .config import load_app_settings
        cfg = load_app_settings()

        flat_rgb, _, _ = clean_bubble(page.bgr, block,
                                      clean_mode="flat", engine="opencv", settings=cfg)
        neural_rgb, _, _ = clean_bubble(page.bgr, block,
                                        clean_mode="neural", engine="auto_hybrid", settings=cfg)

        pad = 24
        x0, y0, x1, y1 = block.box
        H, W = page.bgr.shape[:2]
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)

        flat_crop = flat_rgb[cy0:cy1, cx0:cx1]
        neural_crop = neural_rgb[cy0:cy1, cx0:cx1]

        from PIL import Image, ImageDraw, ImageFont
        import io

        fh, fw = flat_crop.shape[:2]
        nh, nw = neural_crop.shape[:2]
        gap = 26
        label_h = 26
        pad_xy = 10
        total_w = fw + gap + nw + 2 * pad_xy
        total_h = label_h + max(fh, nh) + 2 * pad_xy

        canvas = np.full((total_h, total_w, 3), 248, np.uint8)
        canvas[label_h + pad_xy:label_h + pad_xy + fh,
               pad_xy:pad_xy + fw] = flat_crop
        canvas[label_h + pad_xy:label_h + pad_xy + nh,
               pad_xy + fw + gap:pad_xy + fw + gap + nw] = neural_crop

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        def label_at(cx, text):
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text((cx - tw / 2, label_h / 2 - th / 2), text, font=font, fill=(40, 40, 60))

        label_at(pad_xy + fw / 2, "FLAT FILL")
        label_at(pad_xy + fw + gap + nw / 2, "NEURAL INPAINTING")

        buf = io.BytesIO()
        img.save(buf, "PNG")
        return self._send(200, buf.getvalue(), "image/png")


def cv2_imdecode(data):
    import cv2 as _cv2
    import numpy as _np
    return _cv2.imdecode(_np.frombuffer(data, _np.uint8), _cv2.IMREAD_COLOR)



def main():
    import argparse
    ap = argparse.ArgumentParser(description="GlyphToon — Scan, Translate, Review, Render for comics.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--browser", action="store_true", help="use your web browser instead of a window")
    ap.add_argument("--no-browser", action="store_true", help="just run the server (no window, no browser)")
    args = ap.parse_args()
    os.makedirs(FONT_DIR, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"GlyphToon running at {url}  (Ctrl+C to stop)")
    print(f"Saved pages go to: {OUT_DIR}")
    if args.no_browser:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    if not args.browser:
        try:
            import webview
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            webview.create_window("GlyphToon", url, width=1380, height=860, min_size=(900, 600))
            webview.start()
            return
        except Exception as e:
            print(f"(Native window unavailable: {e}. Using your browser.)")
    import webbrowser
    import threading as _threading
    _threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
