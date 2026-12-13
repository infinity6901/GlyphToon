"""GlyphToon core render — fonts, layout, erase, render page, inspect bubbles."""
import functools
import os
import re
import sys
import threading
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    Line, Block, FONT_DIR,
)
from .ocr import (
    analyze_block, scan_page,
)
from . import sfx as sfx_mod

# ----------------------------------------------------------------------------
# Fonts
# ----------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def load_font(path, px):
    return ImageFont.truetype(path, px)


def wrap_words(words, font, width):
    lines, cur = [], ""
    for w in words:
        trial = w if not cur else cur + " " + w
        if font.getlength(trial) <= width or not cur:
            cur = trial
            # A single word that is too wide gets broken by character.
            while font.getlength(cur) > width and len(cur) > 1:
                k = len(cur)
                while k > 1 and font.getlength(cur[:k]) > width:
                    k -= 1
                lines.append(cur[:k])
                cur = cur[k:]
        else:
            lines.append(cur)
            cur = w
            while font.getlength(cur) > width and len(cur) > 1:
                k = len(cur)
                while k > 1 and font.getlength(cur[:k]) > width:
                    k -= 1
                lines.append(cur[:k])
                cur = cur[k:]
    if cur:
        lines.append(cur)
    return lines


def layout_text(text, font_path, start_px, w_pref, w_lim, h_lim, spacing, bold):
    words = text.split()
    if not words:
        return None
    start_px = max(7, int(start_px))

    def fit(width):
        px = start_px
        while True:
            font = load_font(font_path, px)
            sw = int(round(px * bold))
            lines = wrap_words(words, font, max(10, width - 2 * sw))
            lh = px * 1.1 * spacing
            widest = max(font.getlength(w) for w in words)
            if (lh * len(lines) <= h_lim and widest <= width - 2 * sw) or px <= 7:
                return px, sw, lines, lh, width
            px -= 1

    best = fit(min(w_pref, w_lim))
    if best[0] < 0.85 * start_px and w_lim > w_pref:
        alt = fit(w_lim)
        if alt[0] > best[0]:
            best = alt
    px, sw, lines, lh, width = best
    font = load_font(font_path, px)
    # Balance the lines: smallest width that keeps the same number of lines.
    n = len(lines)
    if n > 1:
        lo = int(max(font.getlength(w) for w in words)) + 1
        hi = int(width - 2 * sw)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(wrap_words(words, font, mid)) <= n:
                hi = mid
            else:
                lo = mid + 1
        lines = wrap_words(words, font, hi)
    return px, sw, lines, lh


def _clamp_num(v, lo, hi, default):
    try:
        return max(lo, min(hi, float(v)))
    except Exception:
        return float(default)


def parse_color(s):
    """'#rrggbb' (or '#rgb') -> (r, g, b). Anything invalid becomes black."""
    try:
        s = str(s or "").strip().lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if len(s) != 6:
            return (0, 0, 0)
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        return (0, 0, 0)


def sanitize_render_settings(raw, font_path):
    """Validate untrusted render settings once, so a bad value can never crash
    a render halfway through a chapter export."""
    from .config import load_app_settings
    cfg = load_app_settings()
    raw = raw if isinstance(raw, dict) else {}
    r, g, b = parse_color(raw.get("color", "#000000"))
    mode = raw.get("color_mode", "auto")
    clean_mode = raw.get("clean_mode", cfg.get("inpaint_clean_mode", "auto"))
    clean_engine = raw.get("clean_engine", cfg.get("inpaint_engine", "auto_hybrid"))
    return {
        "font_path": font_path,
        "size": _clamp_num(raw.get("size", 100), 30, 300, 100),
        "spacing": _clamp_num(raw.get("spacing", 100), 50, 200, 100),
        "bold": _clamp_num(raw.get("bold", 0), 0, 12, 0),
        "upper": bool(raw.get("upper", False)),
        "color_mode": mode if mode in ("auto", "black", "white", "custom") else "auto",
        "color": "#%02x%02x%02x" % (r, g, b),
        "clean_mode": clean_mode if clean_mode in ("auto", "flat", "neural", "floating") else "auto",
        "clean_engine": clean_engine if clean_engine in ("opencv", "lama_onnx", "migan_onnx", "auto_hybrid") else "auto_hybrid",
    }


def build_manual_block(page, spec):
    """Analyzed Block for a bubble the person drew by hand (OCR missed it).
    Analysis is cached per box on the page, so slider drags stay fast."""
    if not isinstance(spec, dict):
        raise ValueError("A drawn bubble had no box.")
    box = spec.get("box") or []
    if len(box) != 4:
        raise ValueError("A drawn bubble needs a box.")
    H, W = page.bgr.shape[:2]
    try:
        x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    except Exception:
        raise ValueError("A drawn bubble box must be numbers.")
    x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
    y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
    if x1 - x0 < 8 or y1 - y0 < 6:
        raise ValueError("That drawn bubble is too small.")
    key = (x0, y0, x1, y1)
    text = str(spec.get("text", "") or "")
    blk = page.manual.get(key)
    if blk is None:
        h = y1 - y0
        line_h = max(10.0, h / 2.0) if h > 44 else float(h)
        mid = spec.get("id", -1)
        try:
            mid = int(mid)
        except Exception:
            mid = -1
        if mid >= 0:  # detected ids are >= 0; keep manual ids negative & unique
            mid = -1 - len(page.manual)
        blk = Block(id=mid, box=key, text=text, line_h=line_h,
                    lines=[Line(key, text, 1.0)])
        analyze_block(page.bgr, blk)
        blk.auto = True
        page.manual[key] = blk
    blk.text = text
    for k in ("sfx_cat", "sfx_style"):
        if k in spec:
            setattr(blk, k, str(spec[k]))
    for k in ("sfx_tilt", "sfx_outline"):
        if spec.get(k) is not None:
            setattr(blk, k, spec[k])
    if "sfx_shadow" in spec:
        blk.sfx_shadow = bool(spec["sfx_shadow"])
    try:  # a redrawn bubble at the same box may arrive with a fresh manual id
        if int(spec.get("id", blk.id)) < 0:
            blk.id = int(spec["id"])
    except Exception:
        pass
    return blk


# ----------------------------------------------------------------------------
# Combined blocks + erase + render + inspect
# ----------------------------------------------------------------------------

def _combined_blocks(page, edits, extra_blocks, deleted_ids):
    """Detected blocks (minus deleted) plus hand-drawn ones, with enabled flags."""
    deleted = set(deleted_ids or ())
    out = []
    for b in page.blocks or []:
        if b.id in deleted:
            continue
        e = edits.get(b.id, {})
        if e.get("clean_mode") is not None:
            b.clean_mode = str(e["clean_mode"])
        for k in ("sfx_cat", "sfx_style"):
            if k in e:
                setattr(b, k, str(e[k]))
        for k in ("sfx_tilt", "sfx_outline"):
            if e.get(k) is not None:
                setattr(b, k, e[k])
        if "sfx_shadow" in e:
            b.sfx_shadow = bool(e["sfx_shadow"])
        out.append((b, e.get("text", b.text), bool(e.get("enabled", b.auto))))
    for spec in extra_blocks or []:
        blk = build_manual_block(page, spec)
        if blk.id in deleted:
            continue
        enabled = spec.get("enabled", True)
        out.append((blk, str(spec.get("text", blk.text) or ""), bool(enabled)))
    return out


def _block_limits(b):
    x0, y0, x1, y1 = b.box
    ax0, ay0, ax1, ay1 = b.avail
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w_lim = 2 * min(cx - ax0, ax1 - cx) * 0.94
    h_lim = 2 * min(cy - ay0, ay1 - cy) * 0.94
    w_lim = max(w_lim, (x1 - x0) * 1.02)
    h_lim = max(h_lim, (y1 - y0) * 1.02)
    return cx, cy, w_lim, h_lim


def _layout_for_block(b, text, settings):
    if settings.get("upper"):
        text = text.upper()
    scale = settings.get("size", 100) / 100.0
    spacing = settings.get("spacing", 100) / 100.0
    bold = settings.get("bold", 0) / 100.0
    x0, y0, x1, y1 = b.box
    cx, cy, w_lim, h_lim = _block_limits(b)
    start_px = b.line_h * 0.88 * scale
    res = layout_text(text, settings["font_path"], start_px,
                      (x1 - x0) * 1.08, w_lim, h_lim, spacing, bold)
    return res, (cx, cy, w_lim, h_lim)


def erase_page(page, enabled_ids, extra_blocks=()):
    """enabled_ids: ids of detected blocks. extra_blocks: analyzed manual Blocks."""
    manual = list(extra_blocks or ())
    key = (tuple(sorted(enabled_ids)),
           tuple((b.id, b.box) for b in manual))
    if key in page.erase_cache:
        return page.erase_cache[key]
    out = page.bgr.copy()
    todo = [b for b in page.blocks if b.id in enabled_ids] + list(manual)
    for b in todo:
        X0, Y0, X1, Y1 = b.roi
        region = np.ascontiguousarray(out[Y0:Y1, X0:X1])
        region = cv2.inpaint(region, b.mask, 3, cv2.INPAINT_TELEA)
        out[Y0:Y1, X0:X1] = region
    page.erase_cache.clear()
    page.erase_cache[key] = out
    return out


def render_page(page, settings, edits, extra_blocks=None, deleted_ids=None,
                prev_page=None, next_page=None, layers=False):
    """edits: {block_id: {"text": str, "enabled": bool}}
    extra_blocks: hand-drawn bubble specs; deleted_ids: detected ids to restore."""
    if page.blocks is None:
        scan_page(page, prev_page=prev_page, next_page=next_page)
    settings = sanitize_render_settings(settings, settings.get("font_path", ""))
    if not settings["font_path"] or not os.path.isfile(settings["font_path"]):
        raise ValueError("Pick a font first.")
    combined = _combined_blocks(page, edits or {}, extra_blocks, deleted_ids)
    enabled_detected = {b.id for b, _t, on in combined if on and b.id >= 0}
    enabled_manual = [b for b, _t, on in combined if on and b.id < 0]

    H, W = page.bgr.shape[:2]
    has_top = any(on and b.seam == "top" for b, _t, on in combined)
    has_bot = any(on and b.seam == "bottom" for b, _t, on in combined)
    from .ocr import SEAM_OVL
    top_pad = min(SEAM_OVL, prev_page.bgr.shape[0]) if (has_top and prev_page is not None and prev_page.bgr.shape[1] == W) else 0
    bot_pad = min(SEAM_OVL, next_page.bgr.shape[0]) if (has_bot and next_page is not None and next_page.bgr.shape[1] == W) else 0

    from .inpaint import clean_bubble
    from .config import load_app_settings

    cfg = load_app_settings()
    engine = settings.get("clean_engine", cfg.get("inpaint_engine", "auto_hybrid"))
    global_clean = settings.get("clean_mode", cfg.get("inpaint_clean_mode", "auto"))

    def _effective_mode(b):
        bm = getattr(b, "clean_mode", "auto") or "auto"
        return global_clean if bm == "auto" else bm

    # Pre-sample SFX styles from the original (un-erased) page image.
    sfx_styles = {}
    for b, text, on in combined:
        if not on:
            continue
        sfx_role = sfx_mod.classify_sfx(text, getattr(b, "sfx_cat", None) or None)
        if sfx_role in sfx_mod.SFX_ROLES:
            rx0, ry0, rx1, ry1 = b.roi if (b.roi and b.roi != (0, 0, 0, 0)) else b.box
            roi_bgr = page.bgr[max(0, ry0):min(H, ry1), max(0, rx0):min(W, rx1)]
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB) if roi_bgr.size else None
            sfx_styles[id(b)] = sfx_mod.resolve_style(b, img=roi_rgb)

    # Only bypass erase_page() cache when at least one block actually needs neural/floating cleaning.
    use_inpaint = any(
        on and b.mask is not None and (
            _effective_mode(b) in ("neural", "floating")
            or (_effective_mode(b) == "auto" and engine in ("lama_onnx", "migan_onnx"))
            or (_effective_mode(b) == "auto" and engine == "auto_hybrid" and not getattr(b, "flat", True))
        )
        for b, _t, on in combined
    )

    if top_pad == 0 and bot_pad == 0:
        if use_inpaint:
            base = page.bgr.copy()
            for b, _t, on in combined:
                if not on or b.mask is None:
                    continue
                mode = _effective_mode(b)
                if mode == "floating":
                    continue  # leave the original bubble pixels untouched
                cleaned_rgb, _mask, _eng = clean_bubble(
                    base, b, clean_mode=mode, engine=engine, settings=cfg)
                base = cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR)
        else:
            base = erase_page(page, enabled_detected, enabled_manual)
    else:
        # Seam path: stitch strips first, then run the exact same clean_bubble()
        # (LaMa / MI-GAN / flat fill) with y-shifted coordinates so neural
        # inpainting works on seam-stitched webtoon strips too.
        parts = []
        if top_pad:
            parts.append(prev_page.bgr[-top_pad:])
        parts.append(page.bgr)
        if bot_pad:
            parts.append(next_page.bgr[:bot_pad])
        base = np.vstack(parts).copy()
        EH = base.shape[0]
        for b, _t, on in combined:
            if not on or b.mask is None:
                continue
            mode = _effective_mode(b)
            if mode == "floating":
                continue
            X0, Y0, X1, Y1 = b.roi
            y0s, y1s = Y0 + top_pad, Y1 + top_pad
            my0, my1 = 0, b.mask.shape[0]
            if y0s < 0:
                my0 = -y0s
                y0s = 0
            if y1s > EH:
                my1 -= (y1s - EH)
                y1s = EH
            if y1s <= y0s or my1 <= my0:
                continue
            if use_inpaint:
                bx0, by0, bx1, by1 = b.box
                shifted = Block(
                    id=b.id,
                    box=(bx0, max(0, by0 + top_pad), bx1, min(EH, by1 + top_pad)),
                    text=b.text,
                    line_h=b.line_h,
                    lines=b.lines,
                    bg=b.bg,
                    color=b.color,
                    flat=b.flat,
                    auto=b.auto,
                    avail=b.avail,
                    roi=(X0, y0s, X1, y1s),
                    mask=np.ascontiguousarray(b.mask[my0:my1, :]),
                    clean_mode=getattr(b, "clean_mode", "auto"),
                    sfx_cat=getattr(b, "sfx_cat", "dialogue"),
                )
                cleaned_rgb, _mask, _eng = clean_bubble(
                    base, shifted, clean_mode=mode, engine=engine, settings=cfg)
                base = cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR)
            else:
                region = np.ascontiguousarray(base[y0s:y1s, X0:X1])
                mask = np.ascontiguousarray(b.mask[my0:my1, :])
                if region.shape[:2] == mask.shape[:2]:
                    base[y0s:y1s, X0:X1] = cv2.inpaint(region, mask, 3, cv2.INPAINT_TELEA)

    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    clean_img = img  # the cleaned page, before any lettering is drawn
    if layers:  # lettering goes on its own transparent layer (PSD export)
        img = Image.new("RGBA", clean_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
    else:
        draw = ImageDraw.Draw(img)

    color_mode = settings.get("color_mode", "auto")
    custom = parse_color(settings.get("color", "#000000"))

    for b, text, on in combined:
        if not on:
            continue
        # Sound effect? (offline dictionary, or the tag set by the
        # translation LLM / a previous scan)
        sfx_role = sfx_mod.classify_sfx(text, getattr(b, "sfx_cat", None) or None)
        block_font_path = settings["font_path"]
        block_settings = settings
        if sfx_role in sfx_mod.SFX_ROLES:
            resolved = sfx_mod.resolve_sfx_font(sfx_role, block_font_path)
            if resolved and resolved != block_font_path:
                block_font_path = resolved
                block_settings = dict(settings, font_path=block_font_path)
        res, (cx, cy, w_lim, h_lim) = _layout_for_block(b, text, block_settings)
        if res is None:
            continue
        px, sw, lines, lh = res
        font = load_font(block_font_path, px)
        if color_mode == "black":
            col = (0, 0, 0)
        elif color_mode == "white":
            col = (255, 255, 255)
        elif color_mode == "custom":
            col = custom
        else:
            col = b.color

        # Floating mode: draw text beside the bubble instead of erasing it.
        if getattr(b, "clean_mode", "auto") == "floating":
            x0, y0, x1, y1 = b.box
            # Try below-center first, then above-center, then right-center.
            candidates = [
                (cx, y1 + lh * 0.6 + 6),
                (cx, y0 - lh * 0.6 - 6),
                (x1 + sw + 6, cy),
                (x0 - sw - 6, cy),
            ]
            placed = False
            for fx, fy in candidates:
                if 0 <= fx < W and 0 <= fy < H:
                    top = fy - lh * len(lines) / 2
                    for i, ln in enumerate(lines):
                        draw.text(
                            (fx, top + lh * (i + 0.5)),
                            ln,
                            font=font,
                            fill=col,
                            anchor="mm",
                            stroke_width=sw,
                            stroke_fill=col,
                        )
                    placed = True
                    break
            if not placed:
                continue
        else:
            # Sound effects are redrawn with their own sampled / chosen
            # style (fill, outline, width, tilt, shadow) instead of the
            # dialogue look.
            if sfx_role in sfx_mod.SFX_ROLES:
                style = sfx_styles.get(id(b)) or sfx_mod.resolve_style(b)
                sfx_img = sfx_mod.render_sfx_image(
                    lines, font,
                    tilt=style.get("tilt", 0),
                    fill=style.get("fill", (0, 0, 0)),
                    outline=style.get("outline", (255, 255, 255)),
                    outline_width=style.get("outline_width", 2),
                    shadow=style.get("shadow", False),
                )
                if sfx_img is not None:
                    sfx_mod.paste_sfx(
                        img, sfx_img, (cx, cy + top_pad),
                        shadow=bool(style.get("shadow", False)))
                continue
            top = (cy + top_pad) - lh * len(lines) / 2
            for i, ln in enumerate(lines):
                draw.text(
                    (cx, top + lh * (i + 0.5)),
                    ln,
                    font=font,
                    fill=col,
                    anchor="mm",
                    stroke_width=sw,
                    stroke_fill=col,
                )
    if top_pad or bot_pad:
        img = img.crop((0, top_pad, W, top_pad + H))
        clean_img = clean_img.crop((0, top_pad, W, top_pad + H))
    return (clean_img, img) if layers else img


def inspect_page(page, settings, edits, extra_blocks=None, deleted_ids=None):
    """Per-bubble layout health for the UI: empty text, or text squeezed so
    small / tall that it likely spills out of its bubble."""
    if page.blocks is None:
        scan_page(page)
    settings = sanitize_render_settings(settings, settings.get("font_path", ""))
    out = []
    for b, text, on in _combined_blocks(page, edits or {}, extra_blocks, deleted_ids):
        info = {"id": b.id, "enabled": on, "empty": not str(text).strip(),
                "overflow": False, "px": 0, "lines": 0, "manual": b.id < 0}
        if on and not info["empty"]:
            try:
                res, (_cx, _cy, _w, h_lim) = _layout_for_block(b, text, settings)
            except Exception:
                res, h_lim = None, 0
            if res is None:
                info["overflow"] = True
            else:
                px, _sw, lines, lh = res
                info["px"] = int(px)
                info["lines"] = len(lines)
                start_px = b.line_h * 0.88 * (settings.get("size", 100) / 100.0)
                info["overflow"] = bool(
                    px <= 8 or lh * len(lines) > h_lim + 1
                    or (start_px > 0 and px < 0.55 * start_px))
        out.append(info)
    return out


# ----------------------------------------------------------------------------
# Fonts directory listing
# ----------------------------------------------------------------------------


def font_dirs():
    home = os.path.expanduser("~")
    dirs = [FONT_DIR]
    if sys.platform.startswith("win"):
        dirs += [
            os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
        ]
    elif sys.platform == "darwin":
        dirs += ["/System/Library/Fonts", "/Library/Fonts", os.path.join(home, "Library", "Fonts")]
    else:
        dirs += ["/usr/share/fonts", "/usr/local/share/fonts", os.path.join(home, ".fonts"),
                 os.path.join(home, ".local", "share", "fonts")]
    return [d for d in dirs if d and os.path.isdir(d)]


_font_list = None
_fonts_lock = threading.RLock()


def list_fonts(refresh=False):
    global _font_list
    with _fonts_lock:
        return _list_fonts_locked(refresh)


_FONT_EXTS = (".ttf", ".otf")
_MAX_FONT_ZIP_TOTAL = 100 * 1024 * 1024   # unpacked size cap for one font pack
_MAX_FONT_FILE = 60 * 1024 * 1024


def _extract_font_zip(zip_path, dest_dir=None):
    """Safely unpack the .ttf/.otf files inside a font-pack .zip.

    People download comic fonts as .zip packs and drop them in the fonts
    folder; until now those stayed invisible because only loose font files
    were listed. Extraction is zip-slip safe (no absolute paths, no '..',
    no symlinks, nothing written outside dest_dir), size-capped, and every
    extracted file must actually load as a font. Files already present with
    the same size are kept as-is. Returns the extracted font paths."""
    base = os.path.splitext(os.path.basename(str(zip_path)))[0]
    stem = re.sub(r"[^\w.\- ]", "_", base).strip() or "fontpack"
    if dest_dir is None:
        dest_dir = os.path.join(os.path.dirname(os.path.abspath(str(zip_path))), stem)
    dest_dir = os.path.abspath(dest_dir)
    out = []
    try:
        zf = zipfile.ZipFile(zip_path)
    except Exception:
        return out
    total = 0
    with zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(_FONT_EXTS):
                continue
            if info.file_size > _MAX_FONT_FILE:
                continue
            total += info.file_size
            if total > _MAX_FONT_ZIP_TOTAL:
                break
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:  # symlink
                continue
            name = info.filename.replace("\\", "/")
            parts = [p for p in name.split("/") if p not in ("", ".", "..") and ":" not in p]
            if not parts:
                continue
            parts = parts[-5:]  # keep any nesting shallow
            target = os.path.abspath(os.path.join(dest_dir, *parts))
            if os.path.commonpath([target, dest_dir]) != dest_dir:
                continue
            try:
                if os.path.isfile(target) and os.path.getsize(target) == info.file_size:
                    out.append(target)
                    continue
                data = zf.read(info)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as f:
                    f.write(data)
                ImageFont.truetype(target, 12)  # must really be a font
                out.append(target)
            except Exception:
                try:
                    if os.path.isfile(target):
                        os.remove(target)
                except OSError:
                    pass
    return out


def _ensure_font_zips():
    """Unpack any font-pack .zip sitting in the app's own fonts folder."""
    try:
        os.makedirs(FONT_DIR, exist_ok=True)
        names = os.listdir(FONT_DIR)
    except OSError:
        return
    for n in names:
        if n.lower().endswith(".zip"):
            _extract_font_zip(os.path.join(FONT_DIR, n))


def _list_fonts_locked(refresh=False):
    global _font_list
    if _font_list is not None and not refresh:
        return _font_list
    _ensure_font_zips()
    found = []
    for d in font_dirs():
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".ttf", ".otf")):
                    p = os.path.join(root, f)
                    try:
                        fam, style = ImageFont.truetype(p, 12).getname()
                    except Exception:
                        continue
                    found.append({"path": p, "name": fam, "style": style,
                                  "mine": d == FONT_DIR})
    seen, uniq = set(), []
    for f in found:
        k = (f["name"], f["style"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(f)
    uniq.sort(key=lambda f: (not f["mine"], f["name"].lower(), f["style"]))
    for i, f in enumerate(uniq):
        f["id"] = i
    _font_list = uniq
    return uniq
