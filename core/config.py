"""GlyphToon core config — paths, settings.json, MODEL_SPECS + SHA-256 downloader."""
import hashlib
import json
import os
import sys
import threading
import urllib.request
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field


if getattr(sys, "frozen", False):
    # Packaged app: keep user data somewhere writable.
    APP_DIR = os.path.join(os.path.expanduser("~"), "GlyphToon")
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    # core/ lives one level inside the project; the project root is its parent.
    APP_DIR = os.path.dirname(APP_DIR)
OUT_DIR = os.path.join(APP_DIR, "output")
FONT_DIR = os.path.join(APP_DIR, "fonts")
MODELS_DIR = os.path.join(APP_DIR, "models")
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_CBZ_ENTRIES = 3000
MAX_CBZ_ENTRY_BYTES = 150 * 1024 * 1024
MAX_UPLOAD_BYTES = 60 * 1024 * 1024        # one loose image / font
MAX_CBZ_BYTES = 250 * 1024 * 1024          # a whole .cbz archive
MAX_PAGES = 5000                           # pages kept open in memory
MAX_CBZ_TOTAL_BYTES = 1024 * 1024 * 1024   # all images of one archive, unpacked
DECODED_CACHE_BYTES = 768 * 1024 * 1024    # decoded pages (+ flat-fill copies) kept in RAM
DECODED_MIN_PAGES = 4                      # never evict below this (current page and neighbours)

# Settings that change what a scan produces (existing scans are thrown away) and
# settings that change which models are loaded (sessions are released).
SCAN_KEYS = (
    "ocr_detector", "ocr_recognizer", "ocr_word_refine", "ocr_clean_text", "ocr_autocorrect",
    "ocr_min_score", "ysgyolo_path", "vlm_base_url", "vlm_model", "stitch_seams",
    "det_conf_thresh", "inpaint_flat_thresh", "det_include_sfx",
)
MODEL_KEYS = ("ocr_detector", "ocr_recognizer", "ocr_device", "ysgyolo_path", "inpaint_engine")
APP_VERSION = "1.4"

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------


@dataclass
class Line:
    box: tuple  # x0, y0, x1, y1
    text: str
    score: float
    is_sfx: bool = False
    bubble_box: tuple = None  # outer speech-bubble box (x0, y0, x1, y1) from layout detector


@dataclass
class Block:
    id: int
    box: tuple
    text: str
    line_h: float
    lines: list
    flat: bool = True
    auto: bool = True  # looks like a normal bubble: on by default
    bg: tuple = (255, 255, 255)  # RGB
    color: tuple = (0, 0, 0)  # RGB, estimated original text color
    avail: tuple = (0, 0, 0, 0)
    roi: tuple = (0, 0, 0, 0)  # X0, Y0, X1, Y1 of the erase region
    mask: object = None  # uint8 mask for the roi
    seam: str = ""  # "", "top", or "bottom" when crossing a page boundary
    seam_key: str = ""  # shared key linking both halves across adjacent pages
    clean_mode: str = "auto"  # auto | flat | neural | floating (per-bubble override)
    sfx_cat: str = "dialogue"  # "dialogue" or one of SFX_ROLES (Phase 3)
    sfx_style: str = "auto"  # SFX style mode: auto | action | soft
    sfx_tilt: object = None  # per-bubble tilt override (degrees)
    sfx_outline: object = None  # per-bubble outline width override (px)
    sfx_shadow: object = None  # per-bubble shadow override
    # manual mask brush (core/maskedit.py): the detector's mask is kept apart from the painted strokes
    strokes: list = field(default_factory=list)
    base_mask: object = None
    base_roi: object = None
    keep: object = None  # pixels the brush erased; cleaners must not dilate back over them
    bubble_box: tuple = None  # outer speech-bubble box from layout detector


@dataclass
class Page:
    id: str
    name: str
    raw: bytes
    mime: str
    bgr: object
    blocks: list = None
    erase_cache: dict = field(default_factory=dict)
    book: str = None
    entry: str = None
    manual: dict = field(default_factory=dict)  # box tuple -> analyzed Block drawn by hand
    seam_neighbors: tuple = None  # (prev_id, next_id) used during last scan
    det_boxes: list = None  # stage 1 (Detect) result: [(x0, y0, x1, y1, kind)], None until detected
    bubble_hulls: list = None  # outer speech-bubble boxes from layout detector


# ----------------------------------------------------------------------------
# Decoded page pixels: a webtoon strip is tens of MB once decoded, so only the
# recently used ones stay in RAM. The compressed upload (Page.raw) is always
# kept, and Page.bgr decodes it again on demand.
# ----------------------------------------------------------------------------
_decoded = OrderedDict()  # id(page) -> (weakref to page, bytes)
_decoded_lock = threading.RLock()


def _remember_decoded(page, arr):
    with _decoded_lock:
        key = id(page)
        _decoded[key] = (weakref.ref(page), 2 * arr.nbytes)  # x2: room for the erase_cache copy
        _decoded.move_to_end(key)
        for k in [k for k, (ref, _n) in _decoded.items() if ref() is None]:
            del _decoded[k]
        total = sum(n for _ref, n in _decoded.values())
        while total > DECODED_CACHE_BYTES and len(_decoded) > DECODED_MIN_PAGES:
            _key, (ref, n) = _decoded.popitem(last=False)
            total -= n
            old = ref()
            if old is not None:
                old._bgr = None
                getattr(old, "erase_cache", {}).clear()


def _get_bgr(page):
    arr = page._bgr
    if arr is None and page.raw:
        import cv2
        import numpy as np
        arr = cv2.imdecode(np.frombuffer(page.raw, np.uint8), cv2.IMREAD_COLOR)
        page._bgr = arr
    if arr is not None and page.raw:  # without the upload bytes it could not be rebuilt
        _remember_decoded(page, arr)
    return arr


def _set_bgr(page, arr):
    page._bgr = arr
    if arr is not None and page.raw:
        _remember_decoded(page, arr)


Page.bgr = property(_get_bgr, _set_bgr)


# ----------------------------------------------------------------------------
# App Settings & Model Management
# ----------------------------------------------------------------------------

DEFAULT_APP_SETTINGS = {
    "ocr_detector": "rapidocr",       # rapidocr | ctd | ysgyolo | koharu
    "ocr_recognizer": "rapidocr_v4",  # rapidocr_v4 | ppocr_v5_en | ppocr_v5_ko | manga_ocr | vlm
    "ocr_device": "auto",             # auto | gpu | cpu
    "ocr_word_refine": True,
    "ocr_clean_text": True,
    "ocr_autocorrect": False,
    "ocr_min_score": 0.45,
    "ysgyolo_path": "",
    "vlm_base_url": "http://127.0.0.1:11434/v1",
    "vlm_model": "qwen2.5vl:7b",
    "vlm_api_key": "",
    "default_fmt": "png",
    "stitch_seams": True,
    # --- Translation (Phase 1) ---
    "translate_provider": "gemini",           # gemini | openai_compat
    "translate_base_url": "http://127.0.0.1:11434/v1",
    "translate_model": "",
    "translate_api_key": "",
    "translate_source_lang": "ko",
    "translate_target_lang": "en",
    "translate_style": "all_caps_comic",      # all_caps_comic | natural_comic | literal
    "translate_glossary": "",                 # Korean = English lines
    "translate_context_lines": 6,
    "translate_rpm_limit": 10,
    # --- Inpainting (Phase 2) ---
    "inpaint_engine": "auto_hybrid",          # opencv | lama_onnx | auto_hybrid
    "inpaint_clean_mode": "auto",             # auto | flat | neural | floating
    "inpaint_mask_dilate": 5,
    "inpaint_feather": 3,
    "inpaint_crop_pad": 64,
    "inpaint_size": 512,
    "inpaint_strength": 1.0,
    "inpaint_flat_thresh": 0.85,
    "det_conf_thresh": 0.25,
    "det_mask_thresh": 0.25,
    "det_include_sfx": False,
}

MODEL_SPECS = {
    "ppocr_v5_en": {
        "label": "English PP-OCRv5 (ONNX)",
        "size_hint": "~8 MB",
        "files": {
            "rec.onnx": "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
            "dict.txt": "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
        },
        "sha256": {
            "rec.onnx": "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7",
            "dict.txt": "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
        },
    },
    "ppocr_v5_ko": {
        "label": "Korean PP-OCRv5 (ONNX)",
        "size_hint": "~13 MB",
        "files": {
            "rec.onnx": "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/rec.onnx",
            "dict.txt": "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/dict.txt",
        },
        "sha256": {
            "rec.onnx": "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa",
            "dict.txt": "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7",
        },
    },
    "ctd": {
        "label": "Comic-Text-Detector (ONNX)",
        "size_hint": "~90 MB",
        "files": {
            "comictextdetector.pt.onnx": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
        },
        "sha256": {
            "comictextdetector.pt.onnx": "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f",
        },
    },
    "lama_onnx": {
        "label": "LaMa ONNX neural inpainter",
        "size_hint": "~208 MB",
        "files": {
            "lama_fp32.onnx": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        },
        "sha256": {
            "lama_fp32.onnx": "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        },
    },
    "migan_onnx": {
        "label": "MI-GAN ONNX fast inpainter",
        "size_hint": "~28 MB",
        "files": {
            "migan_pipeline_v2.onnx": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        },
        "sha256": {
            "migan_pipeline_v2.onnx": "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        },
    }
}

# RLock: save_app_settings() calls load_app_settings() while holding the lock.
_settings_lock = threading.RLock()
_app_settings = None


def load_app_settings():
    global _app_settings
    with _settings_lock:
        if _app_settings is None:
            cfg = dict(DEFAULT_APP_SETTINGS)
            if os.path.isfile(SETTINGS_PATH):
                try:
                    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    if isinstance(saved, dict):
                        for k in DEFAULT_APP_SETTINGS:
                            if k in saved:
                                cfg[k] = saved[k]
                except Exception:
                    pass
            _app_settings = cfg
        return dict(_app_settings)


def _public_settings(cfg):
    """Return settings safe for the browser (never echo raw keys)."""
    out = dict(cfg)
    tr_provider = (out.get("translate_provider") or "gemini").lower()
    for key in ("vlm_api_key", "translate_api_key"):
        saved_key = (out.get(key) or "").strip()
        if key == "vlm_api_key":
            env_var = "GLYPHT_VLM_API_KEY"
        elif tr_provider == "gemini":
            env_var = "GEMINI_API_KEY"
        else:
            env_var = "GLYPHT_TRANSLATE_API_KEY"
        env_key = (os.environ.get(env_var) or "").strip()
        out[key] = ""
        out[key + "_set"] = bool(saved_key)
        out[key + "_env"] = bool(env_key)
    return out


def save_app_settings(updates):
    global _app_settings
    ocr_keys = {"ocr_detector", "ocr_recognizer", "ocr_device", "ocr_word_refine", "ocr_clean_text",
                "ocr_autocorrect", "ocr_min_score", "ysgyolo_path", "vlm_base_url",
                "vlm_model", "vlm_api_key", "stitch_seams"}
    translate_keys = {"translate_provider", "translate_base_url", "translate_model",
                      "translate_api_key", "translate_source_lang", "translate_target_lang",
                      "translate_style", "translate_glossary", "translate_context_lines",
                      "translate_rpm_limit"}
    inpaint_keys = {"inpaint_engine", "inpaint_clean_mode", "inpaint_mask_dilate",
                    "inpaint_feather", "inpaint_crop_pad", "inpaint_size",
                    "inpaint_strength", "inpaint_flat_thresh", "det_conf_thresh",
                    "det_mask_thresh", "det_include_sfx"}
    updates = updates or {}
    with _settings_lock:
        cur = dict(_app_settings or load_app_settings())
        old_ocr = {k: cur.get(k) for k in ocr_keys}
        old_translate = {k: cur.get(k) for k in translate_keys}
        old_inpaint = {k: cur.get(k) for k in inpaint_keys}
        if updates.get("vlm_api_key_clear"):
            cur["vlm_api_key"] = ""
        if updates.get("translate_api_key_clear"):
            cur["translate_api_key"] = ""
        for k, v in updates.items():
            if k not in DEFAULT_APP_SETTINGS:
                continue
            if k in ("vlm_api_key", "translate_api_key"):
                val = str(v).strip()
                if val:
                    cur[k] = val
                continue
            if k in ("ocr_word_refine", "ocr_clean_text", "ocr_autocorrect", "stitch_seams", "det_include_sfx"):
                if isinstance(v, str):
                    cur[k] = v.strip().lower() in ("1", "true", "yes", "on")
                else:
                    cur[k] = bool(v)
            elif k in ("ocr_min_score", "det_conf_thresh", "det_mask_thresh"):
                try:
                    cur[k] = max(0.05, min(0.95, float(v)))
                except Exception:
                    pass
            elif k == "inpaint_strength":
                try:
                    cur[k] = max(0.0, min(1.0, float(v)))
                except Exception:
                    pass
            elif k == "inpaint_flat_thresh":
                try:
                    cur[k] = max(0.1, min(1.0, float(v)))
                except Exception:
                    pass
            elif k == "inpaint_mask_dilate":
                try:
                    cur[k] = max(0, min(32, int(v)))
                except Exception:
                    pass
            elif k == "inpaint_feather":
                try:
                    cur[k] = max(0, min(32, int(v)))
                except Exception:
                    pass
            elif k == "inpaint_crop_pad":
                try:
                    cur[k] = max(0, min(256, int(v)))
                except Exception:
                    pass
            elif k == "inpaint_size":
                try:
                    cur[k] = max(128, min(1024, int(v)))
                except Exception:
                    pass
            elif k == "translate_context_lines":
                try:
                    cur[k] = max(0, min(50, int(v)))
                except Exception:
                    pass
            elif k == "translate_rpm_limit":
                try:
                    cur[k] = max(0, min(120, int(v)))
                except Exception:
                    pass
            elif k == "default_fmt":
                if str(v).strip().lower() in ("png", "jpg", "webp"):
                    cur[k] = str(v).strip().lower()
            else:
                cur[k] = str(v).strip()
        _app_settings = cur
        os.makedirs(os.path.dirname(SETTINGS_PATH) or ".", exist_ok=True)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=2)
        if os.name != "nt":
            try:
                os.chmod(SETTINGS_PATH, 0o600)
            except OSError:
                pass
        new_ocr = {k: cur.get(k) for k in ocr_keys}
        new_translate = {k: cur.get(k) for k in translate_keys}
        new_inpaint = {k: cur.get(k) for k in inpaint_keys}
        return dict(cur), (old_ocr != new_ocr) or (old_translate != new_translate) or (old_inpaint != new_inpaint)


def model_file_path(key, filename):
    return os.path.join(MODELS_DIR, key, filename)


def is_model_ready(key):
    spec = MODEL_SPECS.get(key)
    if not spec:
        return False
    return all(os.path.isfile(model_file_path(key, fn)) and os.path.getsize(model_file_path(key, fn)) > 0
               for fn in spec["files"])


def find_ysgyolo_model(cfg=None):
    cfg = cfg or load_app_settings()
    p = (cfg.get("ysgyolo_path") or "").strip()
    if p and os.path.isfile(p):
        return p
    d = os.path.join(MODELS_DIR, "ysgyolo")
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(".onnx"):
                return os.path.join(d, fn)
    return None


def _has_manga_ocr():
    try:
        import importlib.util
        return importlib.util.find_spec("manga_ocr") is not None
    except Exception:
        return False


def get_models_status(cfg=None):
    cfg = cfg or load_app_settings()
    out = {}
    for key, spec in MODEL_SPECS.items():
        ready = is_model_ready(key)
        total = 0
        if ready:
            total = sum(os.path.getsize(model_file_path(key, fn)) for fn in spec["files"])
        out[key] = {
            "label": spec["label"],
            "ready": ready,
            "size_mb": round(total / (1024 * 1024), 1) if ready else None,
            "size_hint": spec["size_hint"],
            "downloadable": True,
        }
    ysg = find_ysgyolo_model(cfg)
    out["ysgyolo"] = {
        "label": "YSGYolo Bubble Detector (ONNX)",
        "ready": bool(ysg),
        "path": ysg or "",
        "downloadable": False,
    }
    out["manga_ocr"] = {
        "label": "Manga-OCR (Japanese)",
        "ready": _has_manga_ocr(),
        "downloadable": False,
    }
    return out


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_model(key):
    spec = MODEL_SPECS.get(key)
    if not spec:
        raise ValueError(f"Unknown downloadable model: {key}")
    target_dir = os.path.join(MODELS_DIR, key)
    os.makedirs(target_dir, exist_ok=True)
    headers = {"User-Agent": "GlyphToon/1.0"}
    expected_hashes = spec.get("sha256") or {}
    for fn, url in spec["files"].items():
        dst = os.path.join(target_dir, fn)
        expected = (expected_hashes.get(fn) or "").lower()
        if os.path.isfile(dst) and os.path.getsize(dst) > 0:
            if not expected or _file_sha256(dst).lower() == expected:
                continue
        tmp = dst + ".part"
        req = urllib.request.Request(url, headers=headers)
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    f.write(chunk)
            digest = h.hexdigest().lower()
            if expected and digest != expected:
                raise ValueError(
                    f"Checksum mismatch for {fn} (expected {expected[:12]}…, got {digest[:12]}…). Download rejected."
                )
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise
    return get_models_status()
