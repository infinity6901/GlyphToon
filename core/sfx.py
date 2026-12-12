"""GlyphToon core sfx - SFX detection, offline classification, style sampling (Phase 3).

Plan section 8: SFX bubbles are recognised (translation LLM tag or the
offline keyword dictionary), their style is sampled from the original mask
(fill colour, outline, tilt, shadow) or taken from the action/soft presets,
and the redrawn SFX text is drawn with that style.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw

SFX_ROLES = ("impact", "slash", "motion", "soft", "mech", "horror")
SFX_MODES = ("auto", "action", "soft")
DEFAULT_SFX_CAT = "dialogue"

_EN_SFX = {
    "BOOM": "impact", "KABOOM": "impact", "BAM": "impact", "CRASH": "impact",
    "SLAM": "impact", "THUD": "impact", "POW": "impact", "KERPOW": "impact",
    "SHING": "slash", "SLASH": "slash", "ZAP": "slash", "SNAP": "slash",
    "CRACK": "slash", "CHOP": "slash", "SLICE": "slash",
    "WHOOSH": "motion", "SWOOSH": "motion", "WIPE": "motion", "WAFT": "motion",
    "DASH": "motion", "WHOOPS": "motion",
    "SMILE": "soft", "PAT": "soft", "BLUSH": "soft", "TAP": "soft", "SIGH": "soft",
    "CLICK": "mech", "BEEP": "mech", "CLANG": "mech", "CLINK": "mech",
    "CREAK": "horror", "GROWL": "horror", "DRIP": "horror", "SHIVER": "horror",
    "SQUELCH": "horror",
}
_KO_SFX = {
    "쾅": "impact", "휘익": "motion", "스윽": "motion", "두근": "soft",
    "챙": "slash", "찌릿": "slash", "덜컹": "mech", "삐빅": "mech",
    "스르륵": "horror", "섬뜩": "horror",
}

DEFAULT_STYLE = {"fill": (0, 0, 0), "outline": (255, 255, 255),
                 "outline_width": 2, "tilt": 0, "shadow": False}
SFX_PRESETS = {
    "action": {"fill": (0, 0, 0), "outline": (255, 255, 255),
               "outline_width": 6, "tilt": 0, "shadow": False},
    "soft": {"fill": (0, 0, 0), "outline": (255, 255, 255),
             "outline_width": 2, "tilt": 0, "shadow": False},
}


# ----------------------------------------------------------------------------
# Classification (offline dictionary + optional LLM tag)
# ----------------------------------------------------------------------------

def _norm_tokens(text):
    t = str(text or "").upper()
    keep = [ch for ch in t if ch.isalnum() or ch.isspace()]
    return "".join(keep).split()


def classify_sfx(text, llm_tag=None):
    """Return "dialogue" or one of SFX_ROLES. A valid LLM tag wins."""
    if llm_tag is not None and (llm_tag in SFX_ROLES or llm_tag == DEFAULT_SFX_CAT):
        return llm_tag
    for tok in _norm_tokens(text):
        if tok in _EN_SFX:
            return _EN_SFX[tok]
        if tok in _KO_SFX:
            return _KO_SFX[tok]
    return DEFAULT_SFX_CAT


def is_sfx(text, llm_tag=None):
    return classify_sfx(text, llm_tag) in SFX_ROLES


def sync_blocks_sfx(blocks, sfx_tags=None):
    """Set b.sfx_cat (Block objects) or b["sfx_cat"] (dicts) for a block list."""
    for b in blocks or []:
        if isinstance(b, dict):
            bid, text = b.get("id"), b.get("text", "")
        else:
            bid, text = getattr(b, "id", None), getattr(b, "text", "")
        tag = None
        if sfx_tags and bid in sfx_tags:
            tag = sfx_tags[bid]
        elif sfx_tags and str(bid) in sfx_tags:
            tag = sfx_tags[str(bid)]
        val = classify_sfx(text, tag)
        if isinstance(b, dict):
            b["sfx_cat"] = val
        else:
            b.sfx_cat = val


# ----------------------------------------------------------------------------
# Style sampling from a mask + page image
# ----------------------------------------------------------------------------

def _stroke_mask(mask):
    m = np.asarray(mask)
    if m.dtype != np.uint8:
        m = m.astype(np.uint8)
    return m > 0


def _ring_width(ring):
    vals = []
    for row in ring:
        run = 0
        best = 0
        for v in row:
            if v:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
        if best:
            vals.append(best)
    if not vals:
        return 1
    return int(round(float(np.median(vals))))


def tilt_from_mask(mask):
    """Rotation angle from minAreaRect, snapped to 0 within +/-4 degrees."""
    m = _stroke_mask(mask).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    c = max(contours, key=cv2.contourArea)
    try:
        rect = cv2.minAreaRect(c)
        ang = float(rect[-1]) % 180.0
        if ang > 90.0:
            ang -= 180.0
    except Exception:
        return 0
    if abs(ang) <= 4:
        return 0
    return int(round(ang))


def _background_color(img):
    h, w = img.shape[:2]
    pts = [img[0, 0], img[0, w - 1], img[h - 1, 0], img[h - 1, w - 1]]
    arr = np.array(pts).reshape(-1, 3).astype(int)
    med = np.median(arr, axis=0)
    return tuple(int(v) for v in med)


def _has_shadow(mask, img=None):
    stroke = _stroke_mask(mask)
    if not stroke.any():
        return False
    k = np.ones((5, 5), np.uint8)
    dil = cv2.dilate(stroke.astype(np.uint8), k) > 0
    halo = dil & ~stroke
    if not halo.any():
        return False
    if img is None:
        return True
    ys, xs = np.where(halo)
    reg = img[ys, xs]
    bg = np.array(_background_color(img))
    diff = np.abs(reg.astype(int) - bg)
    return bool(np.any(diff.max(axis=1) > 40))


def _to_rgb_array(img):
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return np.array(img.convert("RGB"))
    arr = np.asarray(img)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    return arr


def sample_style(mask, img=None):
    """Sample {fill, outline, outline_width, tilt, shadow} from mask + image."""
    stroke = _stroke_mask(mask)
    if not stroke.any():
        return dict(DEFAULT_STYLE)
    img_arr = _to_rgb_array(img)
    if img_arr is not None and img_arr.shape[:2] != stroke.shape[:2]:
        img_arr = cv2.resize(img_arr, (stroke.shape[1], stroke.shape[0]), interpolation=cv2.INTER_AREA)
    k = np.ones((3, 3), np.uint8)
    core = cv2.erode(stroke.astype(np.uint8), k) > 0
    ring = stroke & ~core
    ys, xs = np.where(stroke)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    use = core if core.any() else stroke
    fill = DEFAULT_STYLE["fill"]
    outline = DEFAULT_STYLE["outline"]
    if img_arr is not None and use.any():
        reg = img_arr[y0:y1, x0:x1]
        sub = reg[use[y0:y1, x0:x1]]
        if sub.size:
            med = np.median(sub.reshape(-1, 3), axis=0)
            fill = tuple(int(v) for v in med)
        # Sample outline from a 2px halo just outside the stroke; fall back to contrasting color
        halo = (cv2.dilate(stroke.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~stroke
        if halo.any():
            h_px = img_arr[halo]
            if h_px.size:
                h_med = np.median(h_px.reshape(-1, 3), axis=0)
                if np.abs(h_med - np.array(fill)).max() > 35:
                    outline = tuple(int(v) for v in h_med)
                else:
                    lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
                    outline = (0, 0, 0) if lum > 140 else (255, 255, 255)
    return {
        "fill": fill,
        "outline": outline,
        "outline_width": _ring_width(ring),
        "tilt": tilt_from_mask(mask),
        "shadow": _has_shadow(mask, img_arr),
    }


# ----------------------------------------------------------------------------
# Style resolution (mode + per-block overrides)
# ----------------------------------------------------------------------------

def _block_get(block, name, default=None):
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def resolve_style(block, img=None):
    mode = _block_get(block, "sfx_style", "auto") or "auto"
    if mode not in SFX_MODES:
        mode = "auto"
    if mode in SFX_PRESETS:
        style = dict(SFX_PRESETS[mode])
    else:
        mask = _block_get(block, "mask", None)
        if mask is not None:
            style = sample_style(mask, img)
        else:
            style = dict(DEFAULT_STYLE)
    tilt = _block_get(block, "sfx_tilt", None)
    outline = _block_get(block, "sfx_outline", None)
    shadow = _block_get(block, "sfx_shadow", None)
    if tilt is not None:
        style["tilt"] = int(tilt)
    if outline is not None:
        style["outline_width"] = int(outline)
    if shadow is not None:
        style["shadow"] = bool(shadow)
    style.setdefault("fill", DEFAULT_STYLE["fill"])
    style.setdefault("outline", DEFAULT_STYLE["outline"])
    style.setdefault("outline_width", DEFAULT_STYLE["outline_width"])
    style.setdefault("tilt", 0)
    style.setdefault("shadow", False)
    style["mode"] = mode
    return style


# ----------------------------------------------------------------------------
# Rendering the redrawn SFX text with the style
# ----------------------------------------------------------------------------

def render_sfx_image(lines, font, tilt=0, fill=(0, 0, 0),
                      outline=(255, 255, 255), outline_width=2,
                      shadow=False):
    """Render SFX text lines into a transparent RGBA image, rotated by tilt."""
    lines = [str(l) for l in (lines or []) if str(l).strip()]
    if not lines:
        return None
    pad = max(4, int(outline_width) + 4)
    try:
        widths = [int(round(font.getlength(l))) for l in lines]
        line_h = max(1, int(round(getattr(font, "size", 20) * 1.25)))
        w = max(widths) + 2 * pad
        h = line_h * len(lines) + 2 * pad
    except Exception:
        w, h, line_h = 200, 60, 24
    img = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w / 2.0
    for i, ln in enumerate(lines):
        d.text((cx, pad + line_h * (i + 0.5)), ln, font=font, fill=fill,
               stroke_width=outline_width, stroke_fill=outline, anchor="mm")
    if tilt:
        img = img.rotate(tilt, resample=Image.BICUBIC, expand=True)
    return img


def _paste_clamped(page_img, rgba_img, x, y):
    pw, ph = page_img.size
    iw, ih = rgba_img.size
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(pw, x + iw), min(ph, y + ih)
    if x1 <= x0 or y1 <= y0:
        return
    crop = rgba_img.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    page_img.paste(crop, (x0, y0), crop)


def paste_sfx(page_img, image, center, shadow=False):
    """Paste a rendered SFX image so its centre lands at `center`."""
    if image is None:
        return
    w, h = image.size
    cx, cy = int(round(center[0])), int(round(center[1]))
    x, y = cx - w // 2, cy - h // 2
    if shadow:
        from PIL import ImageFilter
        alpha = image.split()[-1]
        sh_alpha = alpha.point(lambda a: int(a * 0.55)).filter(ImageFilter.GaussianBlur(radius=2))
        sh_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sh_img.putalpha(sh_alpha)
        _paste_clamped(page_img, sh_img, x + 3, y + 3)
    _paste_clamped(page_img, image, x, y)
