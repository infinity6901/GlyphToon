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
    # impact
    "BOOM": "impact", "KABOOM": "impact", "BAM": "impact", "CRASH": "impact",
    "SLAM": "impact", "THUD": "impact", "POW": "impact", "KERPOW": "impact",
    "BANG": "impact", "SMASH": "impact", "WHAM": "impact", "THUMP": "impact",
    "RUMBLE": "impact", "STOMP": "impact", "CLASH": "impact", "CRUNCH": "impact",
    "BONK": "impact", "THWACK": "impact", "PUNCH": "impact", "EXPLODE": "impact",
    # slash
    "SHING": "slash", "SLASH": "slash", "ZAP": "slash", "SNAP": "slash",
    "CRACK": "slash", "CHOP": "slash", "SLICE": "slash", "SWISH": "slash",
    "SLICK": "slash", "RIP": "slash", "TEAR": "slash", "PIERCE": "slash",
    "STAB": "slash", "CLANG": "slash", "SHINK": "slash", "ZING": "slash",
    # motion
    "WHOOSH": "motion", "SWOOSH": "motion", "WIPE": "motion", "WAFT": "motion",
    "DASH": "motion", "WHOOPS": "motion", "ZOOM": "motion", "WOOSH": "motion",
    "FWIP": "motion", "FWOOSH": "motion", "FLAP": "motion", "RUSTLE": "motion",
    "STEP": "motion", "SLIDE": "motion", "SHIFT": "motion", "FLICK": "motion",
    "FLIP": "motion", "SPIN": "motion", "ZIP": "motion", "SWAY": "motion",
    # soft
    "SMILE": "soft", "PAT": "soft", "BLUSH": "soft", "TAP": "soft", "SIGH": "soft",
    "BA-DUMP": "soft", "BADUMP": "soft", "THROB": "soft", "GLANCE": "soft",
    "NOD": "soft", "GASP": "soft", "HUFF": "soft", "PANT": "soft", "SOB": "soft",
    "SNIFF": "soft", "GIGGLE": "soft", "CHUCKLE": "soft", "HEH": "soft",
    "FLINCH": "soft", "TWITCH": "soft", "BLINK": "soft", "SPARKLE": "soft",
    "GRIP": "soft", "CLENCH": "soft", "HUG": "soft", "POKE": "soft",
    # mech
    "CLICK": "mech", "BEEP": "mech", "CLINK": "mech", "CLANK": "mech",
    "RATTLE": "mech", "DING": "mech", "RING": "mech", "BUZZ": "mech",
    "WHIRR": "mech", "TICK": "mech", "TOCK": "mech", "LOCK": "mech",
    "KNOCK": "mech", "CREEK": "mech", "SQUEAK": "mech", "JINGLE": "mech",
    # horror
    "CREAK": "horror", "GROWL": "horror", "DRIP": "horror", "SHIVER": "horror",
    "SQUELCH": "horror", "SHUDDER": "horror", "CHILL": "horror", "GLOOM": "horror",
    "MENACING": "horror", "HISS": "horror", "SCRAPE": "horror", "OOZE": "horror",
}
_KO_SFX = {
    # impact
    "쾅": "impact", "쿵": "impact", "쿠웅": "impact", "쿠우웅": "impact", "쿠과광": "impact", "콰아앙": "impact",
    "쿠구궁": "impact", "우르릉": "impact", "콰앙": "impact", "콰광": "impact",
    "퍼억": "impact", "퍽": "impact", "탁": "impact", "털썩": "impact",
    "철퍼덕": "impact", "우당탕": "impact", "와장창": "impact", "쩌적": "impact",
    "쩍": "impact", "두둥": "impact", "둥": "impact", "텅": "impact",
    "딱": "impact", "짝": "impact", "찰싹": "impact", "투둑": "impact",
    "쿵쾅": "impact", "우지끈": "impact", "바스락": "impact", "쿠당탕": "impact",
    # slash
    "챙": "slash", "찌릿": "slash", "서걱": "slash", "스각": "slash",
    "치익": "slash", "파직": "slash", "쩌렁": "slash", "슈악": "slash",
    "쉭": "slash", "확": "slash", "팍": "slash", "파악": "slash",
    "쩍쩍": "slash", "찌이익": "slash", "스릉": "slash", "츠악": "slash",
    "콰직": "slash", "카앙": "slash", "캉": "slash", "파앙": "slash",
    # motion
    "휘익": "motion", "휘이익": "motion", "스윽": "motion", "스으윽": "motion", "쓱": "motion", "휙": "motion", "화아악": "motion",
    "슈욱": "motion", "슝": "motion", "후욱": "motion", "화악": "motion",
    "펄럭": "motion", "팔랑": "motion", "사락": "motion", "사사삭": "motion",
    "타닥": "motion", "타다닥": "motion", "저벅": "motion", "저벽": "motion", "뚜벅": "motion",
    "터벅": "motion", "성큼": "motion", "폴짝": "motion", "후다닥": "motion",
    "스르르": "motion", "드르륵": "motion", "달칵": "motion", "척": "motion",
    # soft
    "두근": "soft", "콩닥": "soft", "화끈": "soft", "움찔": "soft",
    "흠칫": "soft", "깜짝": "soft", "힐끗": "soft", "슬쩍": "soft",
    "끄덕": "soft", "도리도리": "soft", "하아": "soft", "후우": "soft",
    "흐흑": "soft", "훌쩍": "soft", "피식": "soft", "쿡쿡": "soft",
    "키득": "soft", "반짝": "soft", "번쩍": "soft", "꼬옥": "soft",
    "토닥": "soft", "쓰담": "soft", "꾸욱": "soft", "꾹": "soft",
    "질끈": "soft", "부들": "soft", "바들": "soft", "소근": "soft",
    "속닥": "soft", "중얼": "soft", "투덜": "soft", "머뭇": "soft",
    "물끄러미": "soft", "빤히": "soft", "멍": "soft", "꿀꺽": "soft",
    # mech
    "덜컹": "mech", "삐빅": "mech", "딸깍": "mech", "찰칵": "mech",
    "띠링": "mech", "딩동": "mech", "지잉": "mech", "위잉": "mech",
    "철컥": "mech", "달그락": "mech", "똑똑": "mech", "끼익": "mech",
    "삐그덕": "mech", "째깍": "mech", "달랑": "mech", "딸랑": "mech",
    # horror
    "스르륵": "horror", "섬뜩": "horror", "오싹": "horror", "싸늘": "horror", "덜": "horror", "덜덜": "horror",
    "으르렁": "horror", "뚝뚝": "horror", "질척": "horror", "스산": "horror",
    "우두둑": "horror", "끼이이익": "horror", "서늘": "horror", "소름": "horror",
    "스으으": "horror", "그르릉": "horror",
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


def _squash_repeats(tok):
    """Collapse repeated characters or 1-2 char reduplications (e.g. BOOOOM -> BOOM, 쾅쾅 -> 쾅, 두근두근 -> 두근)."""
    if not tok:
        return []
    cands = [tok]
    # Collapse 3+ identical consecutive chars -> 2 and 1 (e.g. BOOOOM -> BOOM, 쿠우웅 -> 쿠웅)
    import re as _re
    s2 = _re.sub(r"(.)\1{2,}", r"\1\1", tok)
    s1 = _re.sub(r"(.)\1+", r"\1", tok)
    for s in (s2, s1):
        if s not in cands:
            cands.append(s)
    # Handle exact reduplication (ABAB -> AB, AA -> A)
    for base in list(cands):
        n = len(base)
        if n >= 2 and n % 2 == 0 and base[:n // 2] == base[n // 2:]:
            half = base[:n // 2]
            if half not in cands:
                cands.append(half)
    return cands


def classify_sfx(text, llm_tag=None):
    """Return "dialogue" or one of SFX_ROLES. A valid LLM tag wins."""
    if llm_tag is not None and (llm_tag in SFX_ROLES or llm_tag == DEFAULT_SFX_CAT):
        return llm_tag
    toks = _norm_tokens(text)
    if not toks:
        return DEFAULT_SFX_CAT
    # Every word has to be a sound effect: "LOCK" is one, "LOCK THE DOOR" is dialogue.
    roles = [_token_role(tok) for tok in toks]
    if all(roles):
        return roles[0]
    return DEFAULT_SFX_CAT


def _token_role(tok):
    for cand in _squash_repeats(tok):
        if cand in _EN_SFX:
            return _EN_SFX[cand]
        if cand in _KO_SFX:
            return _KO_SFX[cand]
    # Korean SFX with a minor OCR suffix / elongation: at most two extra characters
    for stem, role in _KO_SFX.items():
        if len(stem) >= 2 and stem in tok and len(tok) <= len(stem) + 2:
            return role
    return None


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
        existing = b.get("sfx_cat") if isinstance(b, dict) else getattr(b, "sfx_cat", None)
        val = classify_sfx(text, tag)
        if val == DEFAULT_SFX_CAT and existing in SFX_ROLES and tag is None:
            val = existing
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
    """Rotation angle from minAreaRect, normalized for OpenCV 4.5+ and clamped to +/-35 deg."""
    m = _stroke_mask(mask).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    c = max(contours, key=cv2.contourArea)
    try:
        rect = cv2.minAreaRect(c)
        (rw, rh), ang = rect[1], float(rect[-1])
        if rw < rh:
            ang -= 90.0
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0
    except Exception:
        return 0
    # Snap tiny tilts (<4 deg) and near-vertical/sideways boxes (>35 deg) to 0 so English SFX stays readable
    if abs(ang) <= 4 or abs(ang) > 35:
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
    if page_img.mode == "RGBA":  # transparent text layer: composite, don't blend the alpha twice
        page_img.alpha_composite(crop, (x0, y0))
    else:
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
# ----------------------------------------------------------------------------
# Automatic SFX font selection (fonts/sfx/ + keyword matching)
# ----------------------------------------------------------------------------

_SFX_FONT_KEYWORDS = {
    "horror": ("beelzebrush", "horror", "creepy", "terror", "eerie", "scratch", "haunt", "dread", "zombie", "monster"),
    "mech": ("mecheffects", "mech", "cyber", "robot", "tech", "pixel", "digital", "metal", "sci", "future"),
    "slash": ("brushzerker", "slash", "blade", "katana", "sharp", "cut", "slice", "brush", "shing", "sword"),
    "impact": ("mightmakesright", "impact", "boom", "smash", "heavy", "kaboom", "bang", "crash", "slam", "biffbamboom"),
    "motion": ("blambastic", "motion", "speed", "whoosh", "zoom", "dash", "fast", "action", "swoosh", "whip"),
    "soft": ("biffbamboom", "soft", "hand", "cute", "whisper", "sketch", "gentle", "light", "heart", "blush"),
}


def _norm_font_key(path):
    import os as _os
    import re as _re
    base = _os.path.splitext(_os.path.basename(str(path)))[0].lower()
    return _re.sub(r"[^a-z0-9]+", "", base)


def _unpack_sfx_zips(sfx_dir):
    import os as _os
    import re as _re
    import zipfile as _zipfile
    if not _os.path.isdir(sfx_dir):
        return
    for entry in sorted(_os.listdir(sfx_dir)):
        if not entry.lower().endswith(".zip"):
            continue
        zpath = _os.path.join(sfx_dir, entry)
        if not _os.path.isfile(zpath):
            continue
        stem = _re.sub(r"[^\w.\- ]", "_", _os.path.splitext(entry)[0]).strip() or "pack"
        dest = _os.path.abspath(_os.path.join(sfx_dir, stem))
        try:
            with _zipfile.ZipFile(zpath) as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith((".ttf", ".otf")):
                        continue
                    if info.file_size > 60 * 1024 * 1024:
                        continue
                    if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                        continue
                    fname = _os.path.basename(info.filename)
                    if not fname or fname.startswith("._"):
                        continue
                    out_p = _os.path.abspath(_os.path.join(dest, fname))
                    if not out_p.startswith(dest + _os.sep):
                        continue
                    if _os.path.isfile(out_p) and _os.path.getsize(out_p) == info.file_size:
                        continue
                    _os.makedirs(dest, exist_ok=True)
                    with zf.open(info) as src_f, open(out_p, "wb") as dst_f:
                        dst_f.write(src_f.read())
        except Exception:
            continue


def _collect_fonts(root_dir):
    import os as _os
    out = []
    if not _os.path.isdir(root_dir):
        return out
    for dp, dns, fns in _os.walk(root_dir):
        dns.sort()
        for fn in sorted(fns):
            if fn.lower().endswith((".ttf", ".otf")) and not fn.startswith("._"):
                out.append(_os.path.join(dp, fn))
    return out


def _pick_variant(paths, role):
    """Prefer regular/bold for impact/horror/mech/soft, italic/bold for motion/slash."""
    if len(paths) <= 1:
        return paths[0] if paths else None
    prefer_italic = role in ("motion", "slash")
    def _score(p):
        k = _norm_font_key(p)
        s = 0
        if prefer_italic and ("ital" in k or "obliq" in k):
            s += 3
        elif not prefer_italic and ("ital" not in k and "obliq" not in k):
            s += 3
        if "reg" in k or "bold" in k:
            s += 1
        return (-s, len(k), p)
    return sorted(paths, key=_score)[0]


def resolve_sfx_font(role, fallback_font_path, font_dir=None):
    """Resolve an automatic SFX font for `role` from `<font_dir>/sfx/` (or `<font_dir>`).

    Lookup order:
      1. `<font_dir>/sfx/<role>/*.{ttf,otf}` or `<font_dir>/sfx/<role>.{ttf,otf}`
      2. Keyword match in `<font_dir>/sfx/` (unpacks any dropped `.zip` packs first)
      3. Keyword match in `<font_dir>/`
      4. `<font_dir>/sfx/default.{ttf,otf}` or first font in `<font_dir>/sfx/`
      5. `fallback_font_path` (the active dialogue font)
    """
    import os as _os
    if role not in SFX_ROLES:
        return fallback_font_path
    if font_dir is None:
        from .config import FONT_DIR as _FONT_DIR
        font_dir = _FONT_DIR
    sfx_dir = _os.path.join(font_dir, "sfx")
    _unpack_sfx_zips(sfx_dir)

    # 1. Explicit role file or subfolder
    for ext in (".ttf", ".otf"):
        direct = _os.path.join(sfx_dir, role + ext)
        if _os.path.isfile(direct):
            return direct
    role_sub = _os.path.join(sfx_dir, role)
    sub_fonts = _collect_fonts(role_sub)
    if sub_fonts:
        return _pick_variant(sub_fonts, role)

    # 2. Keyword match inside fonts/sfx/
    sfx_fonts = _collect_fonts(sfx_dir)
    kws = _SFX_FONT_KEYWORDS.get(role, ())
    for kw in kws:
        matches = [p for p in sfx_fonts if kw in _norm_font_key(p) or kw in _norm_font_key(_os.path.dirname(p))]
        if matches:
            return _pick_variant(matches, role)

    # 3. Keyword match inside fonts/ (if user dropped SFX fonts directly in fonts/)
    all_fonts = _collect_fonts(font_dir)
    for kw in kws:
        matches = [p for p in all_fonts if kw in _norm_font_key(p) or kw in _norm_font_key(_os.path.dirname(p))]
        if matches:
            return _pick_variant(matches, role)

    # 4. Generic default inside fonts/sfx/
    for ext in (".ttf", ".otf"):
        default_p = _os.path.join(sfx_dir, "default" + ext)
        if _os.path.isfile(default_p):
            return default_p
    if sfx_fonts:
        return _pick_variant(sfx_fonts, role)

    return fallback_font_path
