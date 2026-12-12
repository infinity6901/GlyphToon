#!/usr/bin/env python3
"""
GlyphToon
---------
Finds the text in comic / manhwa speech bubbles, erases it, and redraws it in a font you pick.
Opens loose images or .cbz files and saves images or a new .cbz.

Run:   python glyphtoon.py
Opens in its own window (if pywebview is installed) or in your browser at http://127.0.0.1:8765

Everything runs locally on your computer. Nothing is uploaded anywhere.
"""
import argparse
import base64
import zipfile
import functools
import io
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse, parse_qs

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if getattr(sys, "frozen", False):
    # Packaged app: keep user data somewhere writable.
    APP_DIR = os.path.join(os.path.expanduser("~"), "GlyphToon")
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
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
APP_VERSION = "1.2"

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------


@dataclass
class Line:
    box: tuple  # x0, y0, x1, y1
    text: str
    score: float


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


# ----------------------------------------------------------------------------
# App Settings & Model Management
# ----------------------------------------------------------------------------

DEFAULT_APP_SETTINGS = {
    "ocr_detector": "rapidocr",       # rapidocr | ctd | ysgyolo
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
    """Return settings safe for the browser (never echo raw vlm_api_key)."""
    out = dict(cfg)
    saved_key = (out.get("vlm_api_key") or "").strip()
    env_key = (os.environ.get("GLYPHT_VLM_API_KEY") or "").strip()
    out["vlm_api_key"] = ""
    out["vlm_api_key_set"] = bool(saved_key)
    out["vlm_api_key_env"] = bool(env_key)
    return out


def save_app_settings(updates):
    global _app_settings
    ocr_keys = {"ocr_detector", "ocr_recognizer", "ocr_device", "ocr_word_refine", "ocr_clean_text",
                "ocr_autocorrect", "ocr_min_score", "ysgyolo_path", "vlm_base_url",
                "vlm_model", "vlm_api_key", "stitch_seams"}
    updates = updates or {}
    with _settings_lock:
        cur = dict(_app_settings or load_app_settings())
        old_ocr = {k: cur.get(k) for k in ocr_keys}
        if updates.get("vlm_api_key_clear"):
            cur["vlm_api_key"] = ""
        for k, v in updates.items():
            if k not in DEFAULT_APP_SETTINGS:
                continue
            if k == "vlm_api_key":
                val = str(v).strip()
                if val:
                    cur[k] = val
                continue
            if k in ("ocr_word_refine", "ocr_clean_text", "ocr_autocorrect", "stitch_seams"):
                cur[k] = bool(v)
            elif k == "ocr_min_score":
                try:
                    cur[k] = max(0.1, min(0.95, float(v)))
                except Exception:
                    pass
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
        return dict(cur), old_ocr != new_ocr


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


# ----------------------------------------------------------------------------
# OCR Engines
# ----------------------------------------------------------------------------

_ocr_cache = {}
# RLock: scan_page() holds it while detect_lines() creates engines via get_ocr().
_ocr_lock = threading.RLock()


_GPU_PROVIDERS = (
    ("CUDAExecutionProvider", "CUDA"),
    ("DmlExecutionProvider", "DirectML"),
    ("ROCMExecutionProvider", "ROCm"),
    ("CoreMLExecutionProvider", "CoreML"),
)


def _ort_available_providers():
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]


def _ort_gpu_provider():
    avail = _ort_available_providers()
    for ep, label in _GPU_PROVIDERS:
        if ep in avail:
            return ep, label
    return None, None


def get_device_status(cfg=None):
    cfg = cfg or load_app_settings()
    pref = (cfg.get("ocr_device") or "auto").lower()
    ep, label = _ort_gpu_provider()
    use_gpu = pref in ("auto", "gpu") and ep is not None
    return {
        "pref": pref,
        "gpu_available": ep is not None,
        "gpu_provider": ep or "",
        "gpu_label": label or "",
        "active": f"GPU ({label})" if use_gpu else "CPU",
        "active_short": "GPU" if use_gpu else "CPU",
    }


def _make_ort_session(model_path, device_pref="auto"):
    import onnxruntime as ort
    ep, _ = _ort_gpu_provider()
    if device_pref != "cpu" and ep:
        try:
            return ort.InferenceSession(model_path, providers=[ep, "CPUExecutionProvider"])
        except Exception:
            pass
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def get_ocr(recognizer="rapidocr_v4", device_pref=None):
    """Return a cached RapidOCR instance for the given recognizer key and device."""
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    ep, _ = _ort_gpu_provider()
    use_cuda = pref != "cpu" and ep == "CUDAExecutionProvider"
    use_dml = pref != "cpu" and ep == "DmlExecutionProvider"
    dev_tag = "cuda" if use_cuda else ("dml" if use_dml else "cpu")
    with _ocr_lock:
        kw = {}
        if use_cuda:
            kw.update(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
        elif use_dml:
            kw.update(det_use_dml=True, cls_use_dml=True, rec_use_dml=True)

        if recognizer in ("ppocr_v5_en", "ppocr_v5_ko"):
            if not is_model_ready(recognizer):
                download_model(recognizer)
            rec_path = model_file_path(recognizer, "rec.onnx")
            dict_path = model_file_path(recognizer, "dict.txt")
            key = ("rapidocr", recognizer, rec_path, dev_tag)
            if key not in _ocr_cache:
                from rapidocr_onnxruntime import RapidOCR
                try:
                    _ocr_cache[key] = RapidOCR(rec_model_path=rec_path, rec_keys_path=dict_path, **kw)
                except Exception:
                    _ocr_cache[key] = RapidOCR(rec_model_path=rec_path, rec_keys_path=dict_path)
            return _ocr_cache[key]
        key = ("rapidocr", "rapidocr_v4", dev_tag)
        if key not in _ocr_cache:
            from rapidocr_onnxruntime import RapidOCR
            try:
                _ocr_cache[key] = RapidOCR(**kw)
            except Exception:
                _ocr_cache[key] = RapidOCR()
        return _ocr_cache[key]


def _get_ctd_session(device_pref=None):
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    with _ocr_lock:
        if not is_model_ready("ctd"):
            download_model("ctd")
        p = model_file_path("ctd", "comictextdetector.pt.onnx")
        key = ("ctd", p, pref)
        if key not in _ocr_cache:
            _ocr_cache[key] = _make_ort_session(p, pref)
        return _ocr_cache[key]


def _get_yolo_session(model_path, device_pref=None):
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    with _ocr_lock:
        key = ("ysgyolo", model_path, pref)
        if key not in _ocr_cache:
            _ocr_cache[key] = _make_ort_session(model_path, pref)
        return _ocr_cache[key]


def _get_manga_ocr(device_pref=None):
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    with _ocr_lock:
        key = ("manga_ocr", pref)
        if key not in _ocr_cache:
            try:
                from manga_ocr import MangaOcr
            except ImportError:
                raise RuntimeError("Manga-OCR is not installed. Run: pip install manga-ocr")
            _ocr_cache[key] = MangaOcr(force_cpu=(pref == "cpu"))
        return _ocr_cache[key]


def _ctd_detect_boxes(crop):
    """Run Comic-Text-Detector ONNX on a crop and return [(x0, y0, x1, y1), ...] text line boxes."""
    sess = _get_ctd_session()
    H, W = crop.shape[:2]
    S = 1024
    scale = min(S / W, S / H)
    nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((S, S, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    inp = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    inp_name = sess.get_inputs()[0].name
    _, _, det = sess.run(None, {inp_name: inp})
    prob = det[0, 0, :nh, :nw]
    mask = (prob > 0.25).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 4 or h < 3:
            continue
        pad_y = max(3, int(0.45 * h))
        pad_x = max(5, int(0.65 * h))
        x0 = max(0, int((x - pad_x) / scale))
        y0 = max(0, int((y - pad_y) / scale))
        x1 = min(W, int((x + w + pad_x) / scale))
        y1 = min(H, int((y + h + pad_y) / scale))
        boxes.append((x0, y0, x1, y1))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _nms_boxes(boxes, scores, iou_thresh=0.45):
    if not boxes:
        return []
    arr = np.array(boxes, dtype=np.float32)
    sc = np.array(scores, dtype=np.float32)
    order = sc.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(arr[i, 0], arr[rest, 0])
        yy0 = np.maximum(arr[i, 1], arr[rest, 1])
        xx1 = np.minimum(arr[i, 2], arr[rest, 2])
        yy1 = np.minimum(arr[i, 3], arr[rest, 3])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        area_i = (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1])
        area_r = (arr[rest, 2] - arr[rest, 0]) * (arr[rest, 3] - arr[rest, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        order = rest[iou <= iou_thresh]
    return keep


def _ysgyolo_detect_bubbles(crop, model_path, conf_thresh=0.35):
    """Run a YOLO ONNX bubble detector and return [(x0, y0, x1, y1), ...] bubble boxes."""
    sess = _get_yolo_session(model_path)
    inp_meta = sess.get_inputs()[0]
    shape = inp_meta.shape
    S = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
    H, W = crop.shape[:2]
    scale = min(S / W, S / H)
    nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((S, S, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    inp = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {inp_meta.name: inp})[0]
    preds = out[0]
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T  # YOLOv8/v11 [4+C, N] -> [N, 4+C]
    boxes, scores = [], []
    for row in preds:
        if len(row) < 5:
            continue
        cx, cy, w, h = row[:4]
        conf = float(np.max(row[4:]))
        if conf < conf_thresh or w < 6 or h < 6:
            continue
        x0 = max(0, int((cx - w / 2) / scale))
        y0 = max(0, int((cy - h / 2) / scale))
        x1 = min(W, int((cx + w / 2) / scale))
        y1 = min(H, int((cy + h / 2) / scale))
        if x1 > x0 + 6 and y1 > y0 + 6:
            boxes.append((x0, y0, x1, y1))
            scores.append(conf)
    keep = _nms_boxes(boxes, scores)
    return [boxes[i] for i in keep]


def _vlm_recognize_crop(crop, cfg):
    """Recognize text in a crop via an OpenAI-compatible Vision LLM endpoint (Ollama, LM Studio, etc.)."""
    base = (cfg.get("vlm_base_url") or "http://127.0.0.1:11434/v1").rstrip("/")
    model = (cfg.get("vlm_model") or "qwen2.5vl:7b").strip()
    api_key = (os.environ.get("GLYPHT_VLM_API_KEY") or cfg.get("vlm_api_key") or "").strip()
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return "", 0.0
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Transcribe the exact comic text in this image. Return ONLY the text, preserving punctuation and spacing. No explanation.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json", "User-Agent": "GlyphToon/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    txt = " ".join(txt.splitlines()).strip()
    return txt, 0.95 if txt else 0.0


def _recognize_box_crop(crop, cfg, rapid_ocr=None):
    """Recognize a single text line crop using the configured recognizer."""
    rec_mode = cfg.get("ocr_recognizer", "rapidocr_v4")
    if rec_mode == "manga_ocr":
        mocr = _get_manga_ocr()
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        txt = str(mocr(pil)).strip()
        return txt, 0.95 if txt else 0.0
    if rec_mode == "vlm":
        return _vlm_recognize_crop(crop, cfg)
    ocr = rapid_ocr or get_ocr(rec_mode)
    res = recognize_crop(ocr, crop)
    return res if res is not None else ("", 0.0)


def detect_lines(img, cfg=None):
    """Run OCR over the page using the selected detector & recognizer. Tall webtoon strips are tiled."""
    cfg = cfg or load_app_settings()
    det_mode = cfg.get("ocr_detector", "rapidocr")
    rec_mode = cfg.get("ocr_recognizer", "rapidocr_v4")
    min_score = float(cfg.get("ocr_min_score", 0.45))
    use_rapid_rec = rec_mode in ("rapidocr_v4", "ppocr_v5_en", "ppocr_v5_ko")
    rapid_ocr = get_ocr(rec_mode if use_rapid_rec else "rapidocr_v4")

    H, W = img.shape[:2]
    TILE, OVL = min(1100, max(900, int(W * 1.4))), 200
    lines = []

    def add_line(x0, y0, x1, y1, text, score, lo, hi):
        text = str(text).strip()
        if not text or score < min_score:
            return
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        if y0 < lo or y1 > hi:
            return
        # Deduplicate overlapping detections from adjacent tiles by IoU, keeping higher score
        area = max(1, (x1 - x0) * (y1 - y0))
        for idx, ex in enumerate(lines):
            ex0, ey0, ex1, ey1 = ex.box
            ix = max(0, min(x1, ex1) - max(x0, ex0))
            iy = max(0, min(y1, ey1) - max(y0, ey0))
            if ix > 0 and iy > 0:
                inter = ix * iy
                earea = max(1, (ex1 - ex0) * (ey1 - ey0))
                if inter / max(1, area + earea - inter) >= 0.45:
                    if float(score) > ex.score:
                        lines[idx] = Line((x0, y0, x1, y1), text, float(score))
                    return
        lines.append(Line((x0, y0, x1, y1), text, float(score)))

    def run(crop, yoff, lo, hi):
        ch, cw = crop.shape[:2]
        if det_mode == "ctd":
            for bx0, by0, bx1, by1 in _ctd_detect_boxes(crop):
                sub = crop[by0:by1, bx0:bx1]
                if sub.size == 0:
                    continue
                txt, sc = _recognize_box_crop(sub, cfg, rapid_ocr)
                add_line(bx0, by0 + yoff, bx1, by1 + yoff, txt, sc, lo, hi)
            return
        if det_mode == "ysgyolo":
            model_path = find_ysgyolo_model(cfg)
            if not model_path:
                raise RuntimeError("YSGYolo detector selected, but no .onnx model is configured in Settings.")
            for bx0, by0, bx1, by1 in _ysgyolo_detect_bubbles(crop, model_path):
                sub = crop[by0:by1, bx0:bx1]
                if sub.size == 0:
                    continue
                if use_rapid_rec:
                    res, _ = rapid_ocr(sub)
                    for poly, text, score in res or []:
                        pts = np.array(poly, dtype=np.float32)
                        lx0, ly0 = pts.min(0)
                        lx1, ly1 = pts.max(0)
                        add_line(bx0 + lx0, by0 + ly0 + yoff, bx0 + lx1, by0 + ly1 + yoff,
                                 text, float(score), lo, hi)
                else:
                    txt, sc = _recognize_box_crop(sub, cfg, rapid_ocr)
                    add_line(bx0, by0 + yoff, bx1, by1 + yoff, txt, sc, lo, hi)
            return
        # Default: RapidOCR detector
        res, _ = rapid_ocr(crop)
        for poly, text, score in res or []:
            try:
                score = float(score)
            except Exception:
                score = 1.0
            pts = np.array(poly, dtype=np.float32)
            x0, y0 = int(max(0, pts[:, 0].min())), int(max(0, pts[:, 1].min()))
            x1, y1 = int(min(cw, pts[:, 0].max())), int(min(ch, pts[:, 1].max()))
            if not use_rapid_rec:
                sub = crop[y0:y1, x0:x1]
                if sub.size == 0:
                    continue
                text, score = _recognize_box_crop(sub, cfg, rapid_ocr)
            add_line(x0, y0 + yoff, x1, y1 + yoff, text, score, lo, hi)

    if H <= TILE + OVL:
        run(img, 0, -1e9, 1e9)
    else:
        y = 0
        while True:
            y1 = min(H, y + TILE)
            lo = -1e9 if y == 0 else y + 4
            hi = 1e9 if y1 == H else y1 - 4
            run(img[y:y1], y, lo, hi)
            if y1 == H:
                break
            y += TILE - OVL

    do_refine = cfg.get("ocr_word_refine", True) and use_rapid_rec and rec_mode != "ppocr_v5_ko"
    do_clean = cfg.get("ocr_clean_text", True) and rec_mode not in ("ppocr_v5_ko", "manga_ocr")
    do_autocorrect = cfg.get("ocr_autocorrect", False) and rec_mode not in ("ppocr_v5_ko", "manga_ocr")
    for l in lines:
        if do_refine:
            refine_line_ocr(img, l, rapid_ocr)
            restore_spaces(img, l)
        if do_clean:
            l.text = clean_ocr_text(l.text)
        if do_autocorrect:
            l.text = autocorrect_english(l.text)
    return lines


_wordcost = None
_split_fn = None

# Small built-in vocabulary used when the optional `wordninja` package is not
# installed, so comic-font misreads (MLICH -> MUCH, THOLGHT -> THOUGHT,
# WITHOLT -> WITHOUT, ABOLIT -> ABOUT, HOLSE -> HOUSE) are still repaired and
# glued-together words can still be split. A token is only ever corrected to
# a word in this list when the token as read is NOT itself a known word.
_COMMON_WORDS = frozenset("""
a able about above across actually after again against all almost alone along
already also although always among an and another any anyone anything around
ask asked away
back be because become been before began begin behind believe below between
book both boy break bring but by
call came can cannot care carry come could country course
day did do does done door down during
each early earth end enough even every everything
face fact family far father feel few find first for form found from front full
gangster get give go good got great ground group grow
had has have he head hear heart help her here high him his home house how
however
i if in into is it just
keep kind know
last later laugh leave left let life like line little live long look
made make man many may me mean might more most mother much must my
name need never new next night no not now number
of off often oh okay old on once one only open or other our out over own
part people place please point potato potatoes
really right room
said same saw say school second see seem set several she should show side
small so some something soon still strong such sure suddenly
take tell than that the their them then there these they thing think this
those though thought through time to together too took top town true try
turn two
under until up us use very
want war was water way we week well went were what when where which while
white who why will with without word work world would write
you young your yourself
able abroad absent accept access accident ache acid adjust admire admit adopt
adult advance advice advise afraid afternoon age ago agree ahead alarm alike
alive aloud amazed amount anger angry animal answer anxious apart apologize
appear apple apply appoint appreciate approach area argue army arrive arrow
asleep ate attention attract audience author autumn available average avoid
award aware awful
baby bad bag bake balance ball band bank bare bargain barn battle beach beam
bear beat beauty became bed bee beef beg behave behind bell belong belt bend
benefit beside best bet better beyond bicycle big bill bird birth bit blame
blank blind block blood blow blue board boat body boil bold bone boost boot
border born borrow boss bother bottle bottom bounce box brain branch brave
bread breath breeze brick bride brief bright broad broke brother brought brow
brown brush bubble budget build bullet bundle burden burn busy butter button buy
cabin cable cage cake calculate calm camera camp cancel cancer candidate candle
canvas cap capital captain car card career cart case cash cast cat catch cattle
caught cause cell cent center century certain chair chalk chance change chaos
chapter charge chart chase cheap chest chicken chief child choice choose church
circle citizen city civil claim class clean clear clerk clever click climb clock
close cloth cloud club clue coach coal coast coat code coffee coin cold collect
color column combat comfort comic command comment common company compare compete
complain complete complex compose concern concert condition conduct confident
confirm congress connect consent consider constant contain continue contract
control convenience conversation convert cook cool cope copy core corn correct
cost cottage cotton count county couple courage cousin cover crack craft crash
crazy cream create credit creek crew crime crisis critic crop cross crowd
crucial cruel crush cry culture cup current curve custom cut cute cycle
daily damage dance danger dark data date dawn dead deal dear death debate debt
decide decision declare decline decorate decrease deep defeat defend define
degree delay deliver demand depend deposit describe desert deserve design desire
despite destroy detail detect develop device devote diagram dialogue diamond die
diet differ difficult dig dimension dinner direct dirt dirty disagree disappear
disaster discipline discover discuss disease dish dismiss display distant dive
divide doctor dog dollar double doubt dozen draft drag drama draw dream dress
drift drink drive drop dry duck due dull dump dust duty
eager eagle earn ease easily east easy eat echo edge effect effort egg eight
either elbow elder elect elegant element elephant elevator elite else embarrass
embrace emerge emotion employ empty enable encounter enemy energy engine enjoy
enormous ensure enter entire entry envelope episode equal equipment error escape
especially essay establish evening event every evidence evil exact example exceed
excellent except exchange excite excuse exercise exist expect expense experience
experiment expert explain explode explore export expose express extend extra
extreme eye
fabric factor factory fade fail faint faith fall false familiar famous fancy farm
fashion fast fat fate fault favorite fear feather feature february federal fee
feed fellow fence festival fetch fever fiber fiction field fierce fifth fifty
fight figure file fill film final finance fine finger finish fire firm fish fit
five fix flag flame flat flee flesh flight float flood floor flour flow fly focus
fog fold folk follow fond food foot force foreign forest forget forgive fork
formal former fort fortune forward fraction frame free freeze frequent fresh
friend frog frost fruit fuel function fund funny fur furniture further future
gain gallery game gap garage garden garlic garment gas gate gather gaze gear
general genius gentle genuine gesture ghost giant gift girl give glad glance glare
glass glide glimpse globe glory glove glow glue goal goat gold golf government
grab grace grade grain grand grant grape grasp grass grave gray green greet grief
grin grip grocery growth guarantee guard guess guest guide guilty gun guy
habit hair half hall handsome hang happen happy harbor hardly harm harvest hate
hazard health heaven heavy heel height helicopter hell hello helmet helpful hence
hero hesitate hide highlight highway hill hint hire history hobby hockey hold hole
holiday hollow holy honest honey hood hook hope horn horror hospital host hotel hour
huge human humor hunt hurry hurt husband
ice icon idea ideal identify idle ignore ill illegal image imagine immediate impact
import impose improve inch income increase indeed index indoor industry infant
ingredient initial injury inner innocent input insect inside insist inspire install
instance instant instead instrument insurance intend intense interact interest internal
interview introduce invent invest invite involve iron island issue item
jacket jail jar jazz jealous jeans jewel job join joint joke journal journey joy
judge juice jump jungle junior jury
kangaroo keen keep kick kill kingdom kiss kit kitchen knee knife knock
lab label labor lack ladder lady lake lamp land landscape lane language lap large
largely laser late laundry lava law lawn layer lazy lead leader leaf league lean
learn leather lecture leg legal lemon lend length lens less lesson level liberty
library license lie lift light limit line lion liquid list listen little load loan
local locate lock log lonely loose lose loss loud lounge love lovely lover lower
luck luggage lunch lung luxury
machine magazine magic mail main major male mall manage manner many map march
margin marine mark market marriage married mask mass master match material math
matter may mayor meal measure meat media medical meet member memory mental mention
menu mercy mere merit mess metal method middle mild milk mill mind mine minimum
minor minus minute miracle mirror miss missile mission mistake mix mode model
modest modify moment monitor month mood moon moral morning mortgage motion motor
mount mountain mouse mouth move movie multiple muscle museum music mutual myself
mystery myth
nail naked name narrative narrow nasty nation native natural near neat necessary
neck negative neglect negotiate neighbor neither nerve nest net network nevertheless
news nice noble nobody nod noise none noon normal north nose notable note nothing
notice notion novel nuclear nurse nut
obey object obtain obvious occur ocean odd odor offense offer officer official oil
olympic omit onion online onto operate opinion opponent opportunity oppose option
orange orbit order ordinary organ organize origin others otherwise ought ounce
outcome outer outfit outline output outside oven overall overcome owe owner
pace pack package page pain paint pair palace pale palm pan panel panic pant paper
parade parent park part participant particular partner party pass passage passenger
passion patch path patient patrol pattern pause pay peace peak peanut pear peculiar
peer penalty pension pepper perfect perform perhaps period permanent permit person
persist perspective persuade pet phase phone photo phrase physical piano pick picnic
picture piece pig pile pilot pin pink pioneer pipe pit pitch pizza plain plan plane
planet plant plastic plate platform play pleasure plenty plot plus pocket poem poet
pole police policy polish polite poll pond pool poor popular portion pose position
possess possible post pot potential pound pour poverty powder power practical praise
pray precise predict prefer pregnancy premise premium prepare presence present president
press pressure pretend prevent previous price pride priest primarily primary prime
principal print prior prison private prize probably problem procedure proceed process
produce profession professor profit program project promise promote proof proper
property proposal proposed protect proud prove provide public publish pupil purchase
pure purpose pursue push put puzzle qualify quality quarter queen question quick quiet
quit quite quote
race radar radio rail rain raise range rank rapid rare rate rather reach react read
ready real rear reason rebel recall receive recent recipe recognize recommend record
recycle reduce reflect reform refrigerator refuse region register regular regulate
reinforce reject relate relax release relevant relief rely remain remember remind
remote remove render rent repair repeat replace reply report represent request rescue
resemble reservation resolve resort resource respond response responsible rest
restaurant restore restrict result resume retain retire return reveal revenue review
reward rhythm ribbon rice ride rifle rigid ring riot rise risk river road roar roast
rob robe robot robust rock rocket rod role roll roof root rope rose rough round route
routine row rub rude rug rule run rural rush
sack sadly safe sail saint salad salary sale salt sample sanction sand sarcasm sat
satellite satisfy sauce scale scan scandal scarce scare scatter scene schedule scheme
scholar science scissors scope score scout scrap screen screw script sea seal search
season seat secret section security seed seek segment seize select sell semester send
sense sensitive sentence separate sequence series serious serve session settle several
shade shadow shake shallow shame shape share sharp shed sheet shelf shell sheriff
shield shift shine ship shirt shock shoe shoot shop short shot shoulder shout shower
shred shrink sick sigh sight sign signal silence silent silk silly silver similar
simple since sing single sink sir sister sit situation six size ski skill skin skirt
sky slave sleep slice slide slight slim slip slope slow smart smell smile smoke smooth
snake snap snow soccer society sock soft software soil solar soldier solid solution
solve son song sophisticated sorry sort soul sound soup source south southern space
spare spark speak special species specific speech speed spell spend sphere spill spin
spirit split sponsor spoon sport spot spread spring square squeeze stable staff stage
stair stake stand star stare start state statement station statue steady steal steam
steel steep steer stem step stick stir stock stomach stone stop storage store storm
story stove straight strange strategic stream street strengthen stress stretch strict
strike string strip stroke structure struggle student studio study stuff stupid style
subject submit substance succeed sudden suffer sugar suggest suit suite sum summer
super supply support suppose supreme surface surge surprise surround survey survive
suspect sustain swear sweat sweep sweet swim swing switch symbol symptom system
table tackle tail tale talent talk tank tape target task taste tattoo taxi teach team
tear technical technique technology teen telephone telescope television temperature
temple temporary tennis tension tent term terrible territory test thank theater theme
theory therapy thick thief thirsty thorough thousand threat throat throw thumb ticket
tide tie tight tile timber tiny tip tire tissue title tobacco today toe toilet token
tomato tomorrow tone tongue tonight tool tooth topic toss total touch tough tour toward
tower toy trace track trade tragedy trail train transfer transform translate transmit
transport travel tray treasure treat treaty tree trend trial tribe trick trigger trim
trip troop trouble truck trunk trust truth tube tuition tumble tunnel turkey tutor
twelve twenty twice twin type typical
ugly ultimate umbrella unable unaware uncle undergo uniform union unique unit united
universe university unknown unless unlike unlikely unusual upon upper upset urban urge
used useful user usual utility
vacation valley valuable value van variety various vary vast vegetable vehicle vendor
venture venue verb verify version versus vessel veteran via victim victory video view
village vintage violin virtual virus visible vision visual vital vitamin vivid
vocabulary voice volume volunteer vote voter vowel
wage waist wait wake walk wall wander warm warn wash waste watch wave weak wealth
weapon wear weather weave wedding weigh weird welcome west wet whale wheat wheel
whereas whether whip whisper whole whom whose wide widow width wife wild wind window
wine wing winner winter wipe wire wisdom wise wish witch withdraw within witness wolf
woman wonder wood wool workshop worried worry worship worst wound wrap wrist wrong
yard yeah yell yellow yesterday yet yield youth
zone altogether surprised grateful vacation holiday comfortable literally telling supposed staying curious peacefully overcome outrageous circumstance circumstance digging grown feels sweet warm snack break strong young man thank mother father sister brother friend friends love loves like likes look looks
""".split())


def _fallback_split(word):
    """Split a glued-together token into known words (DP), or [word] if that fails."""
    low = word.lower()
    n = len(low)
    if n < 6:
        return [word]
    best = [None] * (n + 1)
    best[0] = []
    for i in range(n):
        if best[i] is None:
            continue
        for j in range(i + 1, n + 1):
            piece = low[i:j]
            if piece in _COMMON_WORDS and (best[j] is None or len(best[i]) + 1 < len(best[j])):
                best[j] = best[i] + [piece]
    parts = best[n]
    if not parts or len(parts) < 2:
        return [word]
    out, pos = [], 0
    for pc in parts:
        out.append(word[pos:pos + len(pc)])
        pos += len(pc)
    return out


def _load_splitter():
    global _wordcost, _split_fn
    if _split_fn is None:
        try:
            import wordninja

            _wordcost = wordninja.DEFAULT_LANGUAGE_MODEL._wordcost
            _split_fn = wordninja.split
        except Exception:
            _wordcost = {w: 5.0 for w in _COMMON_WORDS}
            _split_fn = _fallback_split
    return _split_fn


def _word_spans(img, box, min_frac=0.24):
    """Find word x-spans [(wx0, wx1), ...] and estimated bg color for a line on a flat background."""
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    h = y1 - y0
    if x1 - x0 < 8 or h < 6:
        return None, None
    crop = img[y0:y1, x0:x1].astype(np.int16)
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(edge, axis=0)
    if (np.abs(edge - bg).max(axis=1) < 35).mean() < 0.75:
        return None, None
    ink = (np.abs(crop - bg).max(axis=2) > 55).any(axis=0)
    cols = np.where(ink)[0]
    if len(cols) < 4:
        return None, None
    thresh = max(4, int(min_frac * h))
    spans = []
    start = prev = int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - prev - 1 >= thresh:
            spans.append((x0 + start, x0 + prev + 1))
            start = c
        prev = c
    spans.append((x0 + start, x0 + prev + 1))
    bg_col = tuple(int(v) for v in bg)
    return spans, bg_col


def recognize_crop(ocr, crop):
    """Recognition-only pass on one word crop. Returns (text, score) or None."""
    try:
        r, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
        if r and len(r[0]) >= 2 and isinstance(r[0][0], str):
            return str(r[0][0]), float(r[0][1])
    except Exception:
        pass
    try:
        r, _ = ocr.text_rec([crop])
        if r and r[0]:
            return str(r[0][0]), float(r[0][1])
    except Exception:
        pass
    return None


def refine_line_ocr(img, line, ocr):
    """Re-recognize flat-background lines at the word level with clean padding and upscaling.
    Fixes RapidOCR space collapse, U->L comic glyph confusion, and truncated ellipses (... -> ..)."""
    x0, y0, x1, y1 = line.box
    H, W = img.shape[:2]
    h = y1 - y0
    if h < 6 or x1 - x0 < 8:
        return
    spans, bg_col = _word_spans(img, line.box)
    if not spans:
        return
    if len(spans) == 1 and h >= 44:
        return
    pad_y = max(4, min(10, int(0.25 * h)))
    pad_x = max(4, min(10, int(0.25 * h)))
    sy0, sy1 = max(0, y0 - 2), min(H, y1 + 2)
    scale = min(2.5, max(1.5, 44.0 / h)) if h < 44 else 1.0
    words, scores = [], []
    for wx0, wx1 in spans:
        sub = img[sy0:sy1, wx0:wx1]
        if sub.size == 0:
            continue
        padded = cv2.copyMakeBorder(sub, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg_col)
        if scale > 1.0:
            padded = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        rec = recognize_crop(ocr, padded)
        if rec is None:
            return
        wtxt, wsc = rec
        wtxt = wtxt.strip()
        if not wtxt:
            return
        words.append(wtxt)
        scores.append(wsc)
    if not words:
        return
    avg_score = sum(scores) / len(scores)
    min_req = line.score if len(spans) == 1 else max(0.55, line.score - 0.15)
    if avg_score >= min_req:
        line.text = " ".join(words)
        line.score = avg_score


def clean_ocr_text(text):
    """Fix common comic-font OCR glitches: truncated ellipses (.. -> ...),
    stray lowercase letters in ALL-CAPS words (GROwN -> GROWN), and U/L confusion (MLCH -> MUCH)."""
    text = re.sub(r"\.{2,}", "...", text)
    _load_splitter()
    # Stray lowercase words in an otherwise ALL-CAPS line ("ANYTIME you NEED",
    # "so SURPRISED", "yOu CAN DO THIS"): when most letters are capitals,
    # bring short mostly-lowercase words up to match the bubble.
    _alpha = [c for c in text if c.isalpha()]
    if len(_alpha) >= 6 and sum(c.isupper() for c in _alpha) / len(_alpha) >= 0.62:
        fixed = []
        for t in text.split(" "):
            letters = [c for c in t if c.isalpha()]
            if 1 <= len(letters) <= 5 and sum(c.islower() for c in letters) > sum(c.isupper() for c in letters):
                t = t.upper()
            fixed.append(t)
        text = " ".join(fixed)
    toks = text.split(" ")
    out = []
    for t in toks:
        letters = [c for c in t if c.isalpha()]
        if len(letters) >= 3 and letters[0].isupper() and sum(c.isupper() for c in letters) / len(letters) >= 0.65:
            t = t.upper()
        if _wordcost:
            m = re.fullmatch(r"([^A-Za-z0-9]*)([A-Z0-9]{3,})([^A-Za-z0-9]*)", t)
            if m and m.group(2).lower() not in _wordcost:
                core = m.group(2)
                cands = []
                for old, new in (("UI", "U"), ("LI", "U"), ("L", "U"), ("0", "O"), ("1", "I")):
                    start = 0
                    while True:
                        idx = core.find(old, start)
                        if idx < 0:
                            break
                        cand = core[:idx] + new + core[idx + len(old):]
                        cost = _wordcost.get(cand.lower())
                        if cost is not None and cost < 11.5:
                            cands.append((cost, cand))
                        start = idx + 1
                if cands:
                    cands.sort(key=lambda x: x[0])
                    t = m.group(1) + cands[0][1] + m.group(3)
        out.append(t)
    return " ".join(out)


_AUTOCORRECT_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_COMIC_KEEP_WORDS = {
    "hyung", "hyungnim", "oppa", "noona", "nuna", "unnie", "eonni", "sunbae", "hoobae",
    "dongsaeng", "ahjussi", "ajusshi", "ajumma", "ahjumma", "maknae", "chingu",
    "sensei", "senpai", "kouhai", "sama", "chan", "kun", "san", "dono", "oniisan", "oneesan",
    "manhwa", "manga", "manhua", "webtoon", "toomics", "isekai", "waifu", "chibi", "tsundere",
    "haha", "hahaha", "hehe", "hehehe", "huhu", "pfft", "tsk", "hmph", "mph", "ugh", "urgh",
    "grrr", "arggh", "argh", "aaah", "aahh", "waah", "whoa", "woah", "nah", "yeah", "yep",
    "nope", "yikes", "oof", "ouch", "eek", "ack", "gasp", "sigh", "sob", "sniff",
    "whew", "phew", "waft", "whoosh", "swoosh", "thud", "bam", "pow", "smack", "whack",
    "kyaa", "kyaaa", "nyaa", "meow", "woof", "bark", "clack", "clang", "crash", "creak",
}
_OCR_VISUAL_SWAPS = (
    ("ui", "u"), ("li", "u"), ("ii", "u"), ("rn", "m"), ("vv", "w"), ("cl", "d"),
    ("l", "u"), ("u", "l"), ("l", "i"), ("i", "l"), ("0", "o"), ("1", "i"), ("1", "l"),
    ("5", "s"), ("8", "b"), ("3", "e"), ("7", "t"), ("c", "o"), ("o", "c"),
    ("c", "e"), ("e", "c"), ("n", "h"), ("h", "n"), ("n", "r"), ("r", "n"),
    ("t", "f"), ("f", "t"), ("v", "y"), ("y", "v"), ("d", "b"), ("b", "d"),
    ("g", "q"), ("q", "g"), ("m", "rn"), ("w", "vv"),
)


def _match_word_case(orig, fixed):
    letters = [c for c in orig if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return fixed.upper()
    if letters and letters[0].isupper() and all(c.islower() for c in letters[1:]):
        return fixed.capitalize()
    return fixed


def _autocorrect_word(core):
    low = core.lower()
    if len(low) < 3 or low in _COMIC_KEEP_WORDS or low.isdigit():
        return core
    # Preserve expressive comic elongations & sound effects (BOOOM, NOOOO, WAAAH, SHHHH, GRRRR)
    if re.search(r"(.)\1\1", low):
        return core
    if not _wordcost:
        return core
    if low in _wordcost and _wordcost[low] < 16.5:
        return core
    # Tier 1: high-confidence comic-font visual OCR confusions (e.g. DLMB -> DUMB, MLCH -> MUCH)
    cands = []
    for old, new in _OCR_VISUAL_SWAPS:
        start = 0
        while True:
            idx = low.find(old, start)
            if idx < 0:
                break
            cand = low[:idx] + new + low[idx + len(old):]
            cost = _wordcost.get(cand)
            if cost is not None and cost < 14.5:
                cands.append((cost, cand))
            start = idx + 1
    if cands:
        cands.sort(key=lambda x: x[0])
        return _match_word_case(core, cands[0][1])

    # Tier 2: general edit-distance-1 English spellcheck (strict frequency guard to protect names)
    if len(low) >= 4 and low.isalpha():
        max_cost = 11.5 if len(low) == 4 else 12.8
        splits = [(low[:i], low[i:]) for i in range(len(low) + 1)]
        edits = set()
        for a, b in splits:
            if b:
                edits.add(a + b[1:])
                for ch in _AUTOCORRECT_ALPHABET:
                    edits.add(a + ch + b[1:])
            if len(b) > 1:
                edits.add(a + b[1] + b[0] + b[2:])
            for ch in _AUTOCORRECT_ALPHABET:
                edits.add(a + ch + b)
        e_cands = [(_wordcost[w], w) for w in edits if w in _wordcost and _wordcost[w] < max_cost]
        if e_cands:
            e_cands.sort(key=lambda x: x[0])
            return _match_word_case(core, e_cands[0][1])
    return core


def autocorrect_english(text):
    """Auto-correct English OCR misspellings while preserving casing, contractions, names, and SFX."""
    _load_splitter()
    if not _wordcost:
        return text
    out = []
    for t in text.split(" "):
        m = re.fullmatch(r"([^A-Za-z0-9]*)([A-Za-z0-9]+(?:'[A-Za-z]+)?)([^A-Za-z0-9]*)", t)
        if not m:
            out.append(t)
            continue
        pre, core, post = m.groups()
        if "'" in core:
            low_no_ap = core.lower().replace("'", "")
            base, suffix = core.split("'", 1)
            if low_no_ap in _wordcost or base.lower() in _wordcost:
                out.append(t)
            else:
                out.append(pre + _autocorrect_word(base) + "'" + suffix + post)
        else:
            out.append(pre + _autocorrect_word(core) + post)
    return " ".join(out)


def ink_gaps(img, box, min_frac=0.22):
    """Count the clearly visible gaps between words inside one OCR line box."""
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return 0
    crop = img[y0:y1, x0:x1].astype(np.int16)
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(edge, axis=0)
    ink = (np.abs(crop - bg).max(axis=2) > 60).any(axis=0)
    cols = np.where(ink)[0]
    if len(cols) < 4:
        return 0
    ink = ink[cols[0]:cols[-1] + 1]
    thresh = max(4, int(min_frac * (y1 - y0)))
    gaps, run = 0, 0
    for v in ink:
        if v:
            if run >= thresh:
                gaps += 1
            run = 0
        else:
            run += 1
    return gaps


def restore_spaces(img, line):
    """OCR often drops the narrow spaces of comic fonts ("JUSTLOOKHOW", "GROWN!FEELS").
    If the pixels show more word gaps than the text has spaces, split the likeliest merged words."""
    missing = ink_gaps(img, line.box) - line.text.count(" ")
    if missing <= 0:
        return
    toks = line.text.split(" ")
    # 1) sentence punctuation glued to the next word: "GROWN!FEELS", "POTATOES...JUST"
    out = []
    for t in toks:
        pieces = re.split(r"(?<=[.!?,;:…])(?=[A-Za-z]{2})", t) if missing > 0 and len(t) > 4 else [t]
        # keep abbreviations such as "U.S." or "e.g." intact
        if len(pieces) > 1 and any(len(p.strip(".!?,;:…")) < 2 for p in pieces[:-1]):
            pieces = [t]
        use = min(len(pieces) - 1, max(missing, 0))
        if use < len(pieces) - 1:
            pieces = pieces[:use] + ["".join(pieces[use:])]
        missing -= use
        out.extend(pieces)
    toks = out
    split = _load_splitter()
    if not split or missing <= 0:
        line.text = " ".join(toks)
        return
    # 2) words run together: "JUSTLOOKHOW", "THEMOUT"
    cands = []
    for ti, t in enumerate(toks):
        m = re.fullmatch(r"([^A-Za-z]*)([A-Za-z][A-Za-z']{4,})([^A-Za-z]*)", t)
        if not m or m.group(2).lower() in _wordcost:
            continue
        parts = split(m.group(2))
        if len(parts) > 1 and "".join(parts).lower() == m.group(2).lower():
            cands.append((len(m.group(2)), ti, m, parts))
    cands.sort(key=lambda c: -c[0])
    for _, ti, m, parts in cands:
        if missing <= 0:
            break
        n = min(len(parts) - 1, missing)
        while len(parts) - 1 > n:  # only room for n splits: re-join the shortest neighbours
            k = min(range(len(parts) - 1), key=lambda i: len(parts[i]) + len(parts[i + 1]))
            parts[k:k + 2] = [parts[k] + parts[k + 1]]
        word, pieces, pos = m.group(2), [], 0
        for pc in parts:  # keep the OCR's own letters and case
            pieces.append(word[pos:pos + len(pc)])
            pos += len(pc)
        toks[ti] = m.group(1) + " ".join(pieces) + m.group(3)
        missing -= n
    line.text = " ".join(toks)


def group_lines(lines):
    """Merge OCR lines that belong to the same bubble."""
    n = len(lines)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        a = lines[i].box
        ha, wa = a[3] - a[1], a[2] - a[0]
        for j in range(i + 1, n):
            b = lines[j].box
            hb, wb = b[3] - b[1], b[2] - b[0]
            if ha <= 0 or hb <= 0 or not (0.55 < ha / hb < 1.8):
                continue
            vgap = max(a[1], b[1]) - min(a[3], b[3])
            hov = min(a[2], b[2]) - max(a[0], b[0])
            vov = min(a[3], b[3]) - max(a[1], b[1])
            hgap = max(a[0], b[0]) - min(a[2], b[2])
            stacked = (vgap <= 0.8 * min(ha, hb) and hov > 0.25 * min(wa, wb)) or (vgap <= 1.05 * min(ha, hb) and hov > 0.45 * min(wa, wb))
            same_row = vov > 0.5 * min(ha, hb) and hgap <= 0.8 * min(ha, hb)
            if stacked or same_row:
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(lines[i])

    blocks = []
    for g in groups.values():
        g.sort(key=lambda l: (l.box[1] + l.box[3]) / 2)
        rows, cur = [], [g[0]]
        for l in g[1:]:
            c0 = (cur[0].box[1] + cur[0].box[3]) / 2
            c1 = (l.box[1] + l.box[3]) / 2
            if abs(c1 - c0) < 0.5 * (cur[0].box[3] - cur[0].box[1]):
                cur.append(l)
            else:
                rows.append(cur)
                cur = [l]
        rows.append(cur)
        g = [l for r in rows for l in sorted(r, key=lambda l: l.box[0])]
        x0 = min(l.box[0] for l in g)
        y0 = min(l.box[1] for l in g)
        x1 = max(l.box[2] for l in g)
        y1 = max(l.box[3] for l in g)
        lh = float(np.median([l.box[3] - l.box[1] for l in g]))
        text = " ".join(l.text for l in g)
        blocks.append((y0, x0, (x0, y0, x1, y1), text, lh, g))
    blocks.sort(key=lambda b: (b[0], b[1]))
    return [
        Block(id=i, box=b[2], text=b[3], line_h=b[4], lines=b[5])
        for i, b in enumerate(blocks)
    ]


def analyze_block(img, blk):
    """Work out the background, text colour, free space and erase mask for a block."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = blk.box
    lh = blk.line_h
    pad = int(max(8, 0.6 * lh))
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(W, x1 + pad), min(H, y1 + pad)
    roi = img[Y0:Y1, X0:X1]
    rh, rw = roi.shape[:2]

    # Mask of the OCR line boxes (a little larger than the boxes).
    tm = np.zeros((rh, rw), np.uint8)
    for l in blk.lines:
        a, b, c, d = l.box
        cv2.rectangle(tm, (a - X0 - 3, b - Y0 - 3), (c - X0 + 3, d - Y0 + 3), 255, -1)

    ring = roi[tm == 0]
    if len(ring) < 40:
        blk.flat = False
        ring = roi.reshape(-1, 3)
    bg = np.median(ring, axis=0)
    d_ring = np.abs(ring.astype(np.int16) - bg).max(axis=1)
    blk.flat = bool((d_ring < 28).mean() >= 0.85) and len(ring) >= 40
    bg_rgb = tuple(int(v) for v in bg[::-1])
    blk.bg = bg_rgb
    bg_lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    blk.auto = blk.flat and (bg_lum > 200 or bg_lum < 60)

    diff = np.abs(roi.astype(np.int16) - bg).max(axis=2)
    if blk.flat:
        core = (diff > 40) & (tm > 0)
    else:
        core = tm > 0
    if blk.flat:
        # Also catch small marks the OCR box missed (full stops, dots, tails of letters).
        m = int(0.5 * lh)
        nonbg = ((diff > 40) * 255).astype(np.uint8)
        n_c, lab, st, _ = cv2.connectedComponentsWithStats(nonbg, connectivity=8)
        lx0, ly0, lx1, ly1 = x0 - X0 - m, y0 - Y0 - m, x1 - X0 + m, y1 - Y0 + m
        for c in range(1, n_c):
            cx, cy, cw, ch, area = st[c]
            if cx >= lx0 and cy >= ly0 and cx + cw <= lx1 and cy + ch <= ly1 and cw < 2.5 * lh and ch < 2.5 * lh:
                core |= lab == c
    mask = cv2.dilate(core.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=2)
    if not blk.flat:
        mask = cv2.bitwise_and(mask, cv2.dilate(tm, np.ones((3, 3), np.uint8), iterations=1))
    blk.mask = mask
    blk.roi = (X0, Y0, X1, Y1)

    # Estimated original text colour.
    sel_mask = (diff > 40) & (tm > 0)
    if sel_mask.sum() > 10:
        d_sel = diff[sel_mask]
        px = roi[sel_mask][d_sel >= np.percentile(d_sel, 60)]
        col = np.median(px, axis=0)[::-1]
        blk.color = tuple(int(v) for v in col)
    else:
        lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        blk.color = (0, 0, 0) if lum > 140 else (255, 255, 255)

    # Free space: the connected region that looks like the background around the text.
    ex, ey = int(0.2 * (x1 - x0)) + 4, int(0.2 * (y1 - y0)) + 4
    CX0, CY0 = max(0, x0 - ex), max(0, y0 - ey)
    CX1, CY1 = min(W, x1 + ex), min(H, y1 + ey)
    crop = img[CY0:CY1, CX0:CX1].astype(np.int16)
    similar = (np.abs(crop - bg).max(axis=2) < 30).astype(np.uint8)
    n, labels = cv2.connectedComponents(similar, connectivity=4)
    avail = (x0, y0, x1, y1)
    if n > 1:
        # Look at the pixels just outside the text box to choose the component.
        ring_mask = np.zeros(similar.shape, np.uint8)
        cv2.rectangle(
            ring_mask,
            (x0 - CX0 - 4, y0 - CY0 - 4),
            (x1 - CX0 + 4, y1 - CY0 + 4),
            1,
            -1,
        )
        cv2.rectangle(ring_mask, (x0 - CX0, y0 - CY0), (x1 - CX0, y1 - CY0), 0, -1)
        cand = labels[(ring_mask > 0) & (similar > 0)]
        cand = cand[cand > 0]
        if len(cand):
            lab = np.bincount(cand).argmax()
            ys, xs = np.where(labels == lab)
            avail = (
                min(x0, CX0 + int(xs.min())),
                min(y0, CY0 + int(ys.min())),
                max(x1, CX0 + int(xs.max()) + 1),
                max(y1, CY0 + int(ys.max()) + 1),
            )
    blk.avail = avail


_page_locks = {}
_page_locks_guard = threading.Lock()


def _lock_for_page(page_id):
    with _page_locks_guard:
        return _page_locks.setdefault(page_id, threading.Lock())


SEAM_OVL = 500
SEAM_CACHE = {}  # (prev_id, next_id) -> (ovl, [Block])


def _boxes_overlap(a, b, min_ratio=0.12):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ba) >= min_ratio


def _shift_block(b, dy, seam_side, seam_key):
    return Block(
        id=b.id,
        box=(b.box[0], b.box[1] + dy, b.box[2], b.box[3] + dy),
        text=b.text,
        line_h=b.line_h,
        lines=[Line((l.box[0], l.box[1] + dy, l.box[2], l.box[3] + dy), l.text, l.score) for l in b.lines],
        flat=b.flat,
        auto=b.auto,
        bg=b.bg,
        color=b.color,
        avail=(b.avail[0], b.avail[1] + dy, b.avail[2], b.avail[3] + dy),
        roi=(b.roi[0], b.roi[1] + dy, b.roi[2], b.roi[3] + dy),
        mask=b.mask,
        seam=seam_side,
        seam_key=seam_key,
    )


def get_seam_blocks(prev_page, next_page, force=False):
    if prev_page is None or next_page is None:
        return 0, []
    if prev_page.bgr.shape[1] != next_page.bgr.shape[1]:
        return 0, []
    ovl = min(SEAM_OVL, prev_page.bgr.shape[0], next_page.bgr.shape[0])
    if ovl < 40:
        return 0, []
    key = (prev_page.id, next_page.id)
    if not force and key in SEAM_CACHE:
        return SEAM_CACHE[key]
    seam_bgr = np.vstack([prev_page.bgr[-ovl:], next_page.bgr[:ovl]])
    with _ocr_lock:
        lines = detect_lines(seam_bgr)
    blocks = group_lines(lines)
    crossing = []
    for b in blocks:
        if b.box[1] < ovl + 8 and b.box[3] > ovl - 8:
            analyze_block(seam_bgr, b)
            crossing.append(b)
    SEAM_CACHE[key] = (ovl, crossing)
    return ovl, crossing


def scan_page(page, force=False, prev_page=None, next_page=None):
    """OCR + analyze a page (with optional seam stitching against adjacent pages).
    force=False reuses an existing scan; force=True always re-runs detection."""
    neighbors = (prev_page.id if prev_page else None, next_page.id if next_page else None)
    with _lock_for_page(page.id):
        if page.blocks is not None and not force:
            return
        with _ocr_lock:
            lines = detect_lines(page.bgr)
        blocks = group_lines(lines)
        for b in blocks:
            analyze_block(page.bgr, b)

        cfg = load_app_settings()
        if cfg.get("stitch_seams", True):
            H, W = page.bgr.shape[:2]
            seam_blocks = []
            if prev_page is not None and prev_page.bgr.shape[1] == W:
                ovl, sblocks = get_seam_blocks(prev_page, page, force=force)
                for idx, sb in enumerate(sblocks):
                    seam_blocks.append(_shift_block(sb, -ovl, "top", f"{prev_page.id}:{page.id}:{idx}"))
            if next_page is not None and next_page.bgr.shape[1] == W:
                ovl, sblocks = get_seam_blocks(page, next_page, force=force)
                for idx, sb in enumerate(sblocks):
                    seam_blocks.append(_shift_block(sb, H - ovl, "bottom", f"{page.id}:{next_page.id}:{idx}"))
            if seam_blocks:
                kept = [b for b in blocks if not any(_boxes_overlap(b.box, sb.box) for sb in seam_blocks)]
                blocks = kept + seam_blocks
                blocks.sort(key=lambda b: (b.box[1], b.box[0]))
                for i, b in enumerate(blocks):
                    b.id = i

        page.blocks = blocks
        page.seam_neighbors = neighbors
        page.manual.clear()
        page.erase_cache.clear()


# ----------------------------------------------------------------------------
# Rendering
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
    raw = raw if isinstance(raw, dict) else {}
    r, g, b = parse_color(raw.get("color", "#000000"))
    mode = raw.get("color_mode", "auto")
    return {
        "font_path": font_path,
        "size": _clamp_num(raw.get("size", 100), 30, 300, 100),
        "spacing": _clamp_num(raw.get("spacing", 100), 50, 200, 100),
        "bold": _clamp_num(raw.get("bold", 0), 0, 12, 0),
        "upper": bool(raw.get("upper", False)),
        "color_mode": mode if mode in ("auto", "black", "white", "custom") else "auto",
        "color": "#%02x%02x%02x" % (r, g, b),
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
    try:  # a redrawn bubble at the same box may arrive with a fresh manual id
        if int(spec.get("id", blk.id)) < 0:
            blk.id = int(spec["id"])
    except Exception:
        pass
    return blk


def _combined_blocks(page, edits, extra_blocks, deleted_ids):
    """Detected blocks (minus deleted) plus hand-drawn ones, with enabled flags."""
    deleted = set(deleted_ids or ())
    out = []
    for b in page.blocks or []:
        if b.id in deleted:
            continue
        e = edits.get(b.id, {})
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


def render_page(page, settings, edits, extra_blocks=None, deleted_ids=None, prev_page=None, next_page=None):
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
    top_pad = min(SEAM_OVL, prev_page.bgr.shape[0]) if (has_top and prev_page is not None and prev_page.bgr.shape[1] == W) else 0
    bot_pad = min(SEAM_OVL, next_page.bgr.shape[0]) if (has_bot and next_page is not None and next_page.bgr.shape[1] == W) else 0

    if top_pad == 0 and bot_pad == 0:
        base = erase_page(page, enabled_detected, enabled_manual)
    else:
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
            region = np.ascontiguousarray(base[y0s:y1s, X0:X1])
            mask = np.ascontiguousarray(b.mask[my0:my1, :])
            if region.shape[:2] == mask.shape[:2]:
                base[y0s:y1s, X0:X1] = cv2.inpaint(region, mask, 3, cv2.INPAINT_TELEA)

    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    color_mode = settings.get("color_mode", "auto")
    custom = parse_color(settings.get("color", "#000000"))

    for b, text, on in combined:
        if not on:
            continue
        res, (cx, cy, w_lim, h_lim) = _layout_for_block(b, text, settings)
        if res is None:
            continue
        px, sw, lines, lh = res
        font = load_font(settings["font_path"], px)
        if color_mode == "black":
            col = (0, 0, 0)
        elif color_mode == "white":
            col = (255, 255, 255)
        elif color_mode == "custom":
            col = custom
        else:
            col = b.color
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
    return img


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
# Fonts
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


def _list_fonts_locked(refresh=False):
    global _font_list
    if _font_list is not None and not refresh:
        return _font_list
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


# ----------------------------------------------------------------------------
# Server
# ----------------------------------------------------------------------------

PAGES = {}
THUMB_CACHE = {}  # (page id, width) -> JPEG bytes for the page-list pictures


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^\w.\- ]", "_", stem)[:100] or "page"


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


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


BOOKS = {}  # book id -> {"name": str, "comicinfo": bytes|None}


def block_json(b):
    # "flat" = clean bubble background (safe to retype); "auto" = narrower
    # "on by default" set (flat + strong black/white contrast).
    return {"id": b.id, "box": list(b.box), "text": b.text,
            "flat": b.flat, "auto": b.auto,
            "bg": list(b.bg), "color": list(b.color),
            "seam": b.seam, "seam_key": b.seam_key}


class Handler(BaseHTTPRequestHandler):
    server_version = "GlyphToon/" + APP_VERSION

    def log_message(self, *a):
        pass

    # helpers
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
            # Allow top-level GET navigation to "/" while blocking all cross-site /api/* or POST requests.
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

    def do_GET(self):
        if not self._is_local_request(mutating=False):
            return self._fail("Forbidden: cross-site or non-local request blocked.", 403)
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        if not parts:
            return self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        if parts[:2] == ["api", "fonts"]:
            return self._send(200, [{k: v for k, v in f.items() if k != "path"} for f in list_fonts()])
        if parts == ["api", "settings"]:
            cfg = load_app_settings()
            return self._send(200, {
                "settings": _public_settings(cfg),
                "models": get_models_status(cfg),
                "device": get_device_status(cfg),
                "paths": {"output": OUT_DIR, "fonts": FONT_DIR, "models": MODELS_DIR, "settings": SETTINGS_PATH},
            })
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
        """A small JPEG of a page for the page list (the full original of a
        tall webtoon strip would be far too heavy to use as a picture)."""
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
            small = cv2.resize(page.bgr, (w, nh), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                return self._fail("could not make a thumbnail", 500)
            data = buf.tobytes()
            THUMB_CACHE[key] = data
        return self._send(200, data, "image/jpeg",
                          headers={"Cache-Control": "private, max-age=3600"})

    def api_close_page(self):
        req = json.loads(self._body() or b"{}")
        pid = str(req.get("id") or "")
        page = PAGES.pop(pid, None)
        for k in [k for k in THUMB_CACHE if k[0] == pid]:
            del THUMB_CACHE[k]
        for k in [k for k in SEAM_CACHE if pid in k]:
            del SEAM_CACHE[k]
        if page is not None and page.book and not any(p.book == page.book for p in PAGES.values()):
            BOOKS.pop(page.book, None)
        self._send(200, {"closed": page is not None})

    def api_fontfile(self, fid):
        """Serve one font file (by list index) so the UI can preview real
        typefaces. The client never sends a path, so this can't be abused
        to read arbitrary files."""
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

    def do_POST(self):
        if not self._is_local_request(mutating=True):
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
            if len(parts) == 3 and parts[:2] == ["api", "scan"]:
                return self.api_scan(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "inspect"]:
                return self.api_inspect(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "render"]:
                return self.api_render(parts[2], q.get("fmt", ["jpg"])[0], save=False)
            if len(parts) == 3 and parts[:2] == ["api", "save"]:
                return self.api_render(parts[2], q.get("fmt", ["png"])[0], save=True)
        except ValueError as e:  # bad request from the UI: say so, keep serving
            return self._fail(str(e), 400)
        except Exception as e:  # keep the server alive, show the error in the UI
            import traceback

            traceback.print_exc()
            return self._fail(f"{type(e).__name__}: {e}", 500)
        self._fail("not found", 404)

    def api_open(self):
        if len(PAGES) >= MAX_PAGES:
            return self._fail("Too many pages are open. Close some pages first.")
        data = self._body()
        if not data:
            return self._fail("That file was empty.")
        name = unquote(self.headers.get("X-Filename", "page.png"))
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            return self._fail("Could not read that image.")
        ext = os.path.splitext(name)[1].lower()
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}.get(ext, "image/png")
        pid = uuid.uuid4().hex[:10]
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
        infos.sort(key=lambda i: natural_key(i.filename))
        comicinfo = None
        for i in zf.infolist():
            if os.path.basename(i.filename).lower() == "comicinfo.xml" and i.file_size < 2_000_000:
                comicinfo = zf.read(i)
                break
        book = uuid.uuid4().hex[:8]
        BOOKS[book] = {"name": os.path.splitext(name)[0], "comicinfo": comicinfo}
        out, skipped = [], 0
        for i in infos:
            if i.file_size > MAX_CBZ_ENTRY_BYTES:
                skipped += 1
                continue
            raw = zf.read(i)
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                skipped += 1
                continue
            ext = os.path.splitext(i.filename)[1].lower()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}.get(ext, "image/png")
            pid = uuid.uuid4().hex[:10]
            label = i.filename.replace("\\", "/")
            PAGES[pid] = Page(pid, label, raw, mime, arr, book=book, entry=label)
            out.append({"id": pid, "name": label, "w": arr.shape[1], "h": arr.shape[0], "book": book})
        self._send(200, {"book": book, "name": BOOKS[book]["name"], "pages": out, "skipped": skipped})

    def api_save_cbz(self):
        req = json.loads(self._body() or b"{}")
        settings = _render_settings_from(req, list_fonts())
        fmt = req.get("fmt", "png")
        items = req.get("pages", [])
        if not items:
            return self._fail("Open some pages first.")
        first_book = next((PAGES[i["id"]].book for i in items if i["id"] in PAGES and PAGES[i["id"]].book), None)
        title = BOOKS[first_book]["name"] if first_book else "GlyphToon pages"
        comicinfo = BOOKS[first_book]["comicinfo"] if first_book else None
        os.makedirs(OUT_DIR, exist_ok=True)
        out = unique_path(os.path.join(OUT_DIR, f"{safe_stem(title)}_retyped.cbz"))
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
                "Content-Disposition": 'attachment; filename="%s_retyped.cbz"' % safe_stem(title),
            })
        self._send(200, {"path": out, "pages": written})

    def api_upload_font(self):
        data = self._body(25 * 1024 * 1024)
        name = os.path.basename(unquote(self.headers.get("X-Filename", "font.ttf")))
        if not name.lower().endswith((".ttf", ".otf")):
            return self._fail("Please choose a .ttf or .otf font file.")
        os.makedirs(FONT_DIR, exist_ok=True)
        path = os.path.join(FONT_DIR, re.sub(r"[^\w.\- ]", "_", name))
        with open(path, "wb") as f:
            f.write(data)
        try:
            ImageFont.truetype(path, 12)
        except Exception:
            os.remove(path)
            return self._fail("That file isn't a usable font.")
        fonts = list_fonts(refresh=True)
        fid = next((f["id"] for f in fonts if f["path"] == path), None)
        self._send(200, {"id": fid})

    def api_save_settings(self):
        req = json.loads(self._body() or b"{}")
        cfg, ocr_changed = save_app_settings(req)
        if ocr_changed:
            SEAM_CACHE.clear()
            with _ocr_lock:
                _ocr_cache.clear()
        self._send(200, {
            "settings": _public_settings(cfg),
            "models": get_models_status(cfg),
            "device": get_device_status(cfg),
            "ocr_changed": ocr_changed,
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
        self._send(200, {"closed": n})

    def api_open_folder(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(OUT_DIR)  # noqa: S606 - local-only app, user's own folder
            elif sys.platform == "darwin":
                subprocess.run(["open", OUT_DIR], check=True)
            else:
                subprocess.run(["xdg-open", OUT_DIR], check=True)
        except Exception as e:
            return self._fail("Could not open the folder: %s" % e)
        self._send(200, {"path": OUT_DIR})

    def api_render(self, pid, fmt, save):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        req = json.loads(self._body() or b"{}")
        prev_p = PAGES.get(req.get("prev_id")) if req.get("prev_id") else None
        next_p = PAGES.get(req.get("next_id")) if req.get("next_id") else None
        scan_page(page, prev_page=prev_p, next_page=next_p)
        settings = _render_settings_from(req, list_fonts())
        edits, extra, deleted = _parse_edits(req)
        img = render_page(page, settings, edits, extra, deleted, prev_page=prev_p, next_page=next_p)
        buf = io.BytesIO()
        if fmt == "png":
            img.save(buf, "PNG")
            ctype, ext = "image/png", "png"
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


def main():
    ap = argparse.ArgumentParser(description="Change the font of text in comic / manhwa speech bubbles.")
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
            import webview  # pywebview: gives GlyphToon its own window

            threading.Thread(target=srv.serve_forever, daemon=True).start()
            webview.create_window("GlyphToon", url, width=1380, height=860, min_size=(900, 600))
            webview.start()
            return
        except Exception as e:  # not installed or no GUI backend: fall back to the browser
            print(f"(Native window unavailable: {e}. Using your browser.)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------------------
# Front end
# ----------------------------------------------------------------------------

INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GlyphToon</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%236355e8'/%3E%3Ctext x='32' y='45' font-size='36' font-family='sans-serif' font-weight='bold' fill='white' text-anchor='middle'%3EG%3C/text%3E%3C/svg%3E">
<style>
:root{
  color-scheme: light dark;
  --bg:#f2f3f7; --canvas:#e8eaf0; --panel:#ffffff; --card:#f7f8fb; --elev:#ffffff;
  --ink:#14151a; --ink2:#3e414d; --mute:#6d7280; --line:#e2e5ee; --line2:#d2d6e3;
  --acc:#6355e8; --acc-h:#5244d6; --acc-soft:#6355e81a; --acc-ring:#6355e840;
  --ok:#16a34a; --ok-soft:#16a34a1a; --warn:#d97706; --warn-soft:#d977061a;
  --shadow:0 8px 28px rgba(15,18,30,.08);
  --r:10px; --r-sm:7px;
}
:root[data-theme="dark"]{
  --bg:#111217; --canvas:#0b0c10; --panel:#16181f; --card:#1d2029; --elev:#242834;
  --ink:#eef0f6; --ink2:#c5c9d6; --mute:#8b90a0; --line:#262936; --line2:#333849;
  --acc:#7c6cff; --acc-h:#8e80ff; --acc-soft:#7c6cff22; --acc-ring:#7c6cff44;
  --ok:#22c55e; --ok-soft:#22c55e1c; --warn:#f59e0b; --warn-soft:#f59e0b1c;
  --shadow:0 12px 36px rgba(0,0,0,.45);
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#111217; --canvas:#0b0c10; --panel:#16181f; --card:#1d2029; --elev:#242834;
  --ink:#eef0f6; --ink2:#c5c9d6; --mute:#8b90a0; --line:#262936; --line2:#333849;
  --acc:#7c6cff; --acc-h:#8e80ff; --acc-soft:#7c6cff22; --acc-ring:#7c6cff44;
  --ok:#22c55e; --ok-soft:#22c55e1c; --warn:#f59e0b; --warn-soft:#f59e0b1c;
  --shadow:0 12px 36px rgba(0,0,0,.45);
}}
*{box-sizing:border-box}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px;border-radius:4px}
html,body{height:100%;margin:0}
body{
  background:var(--canvas); color:var(--ink);
  font:13.5px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
  display:grid; grid-template-columns:288px minmax(0,1fr) 332px; grid-template-rows:100%;
  overflow:hidden; -webkit-font-smoothing:antialiased;
}

/* Custom sleek scrollbars */
*{scrollbar-width:thin; scrollbar-color:var(--line2) transparent}
::-webkit-scrollbar{width:7px;height:7px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--line2);border-radius:99px}
::-webkit-scrollbar-thumb:hover{background:var(--mute)}

/* Sidebars */
aside{
  background:var(--panel); border-right:1px solid var(--line);
  display:flex; flex-direction:column; min-height:0; overflow:hidden;
}
aside.right{border-right:0; border-left:1px solid var(--line)}
.side-hd{
  padding:14px 16px 12px; border-bottom:1px solid var(--line);
  display:flex; align-items:center; justify-content:space-between; gap:8px; flex-shrink:0;
}
.brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:15px;letter-spacing:-.01em}
.brand-dot{
  width:24px;height:24px;border-radius:7px;background:linear-gradient(135deg,var(--acc),#a78bfa);
  display:grid;place-items:center;color:#fff;font-size:13px;font-weight:800;box-shadow:0 2px 8px var(--acc-ring);
}
.side-body{flex:1;overflow-y:auto;padding:14px 16px 18px;display:flex;flex-direction:column;gap:16px}
.side-ft{
  padding:12px 16px; border-top:1px solid var(--line); background:var(--panel);
  display:flex; flex-direction:column; gap:8px; flex-shrink:0;
}
.sec{display:flex;flex-direction:column;gap:8px}
.sec-hd{
  display:flex;align-items:center;justify-content:space-between;
  font-size:11px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:var(--mute);
}

/* Buttons & inputs */
button,select,input,textarea{font:inherit;color:inherit}
button{
  background:var(--card); border:1px solid var(--line); border-radius:var(--r-sm);
  padding:6px 11px; cursor:pointer; display:inline-flex; align-items:center; justify-content:center;
  gap:6px; font-weight:500; transition:background .12s,border-color .12s,color .12s,transform .06s;
  white-space:nowrap;
}
button:hover:not(:disabled){background:var(--elev);border-color:var(--line2)}
button:active:not(:disabled){transform:translateY(.5px)}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
button.primary:hover:not(:disabled){background:var(--acc-h);border-color:var(--acc-h)}
button.ghost{background:transparent;border-color:transparent;color:var(--ink2);padding:5px 8px}
button.ghost:hover:not(:disabled){background:var(--card);color:var(--ink)}
button.sm{padding:4px 8px;font-size:12px}
button:disabled{opacity:.45;cursor:default}
button svg{width:14px;height:14px;flex-shrink:0;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}

.row{display:flex;gap:6px;align-items:center}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:6px}

input[type=text],input[type=password],input[type=number],input[type=search],select,textarea{
  width:100%; border:1px solid var(--line); border-radius:var(--r-sm);
  background:var(--card); padding:7px 9px; outline:none; transition:border-color .12s,box-shadow .12s;
}
input[type=text]:focus,input[type=password]:focus,input[type=number]:focus,input[type=search]:focus,select:focus,textarea:focus{
  border-color:var(--acc); box-shadow:0 0 0 3px var(--acc-ring);
}
input[type=text]::placeholder{color:var(--mute)}
select{cursor:pointer}

/* Custom range slider */
label.ctl{display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--ink2);margin-top:2px}
label.ctl span{font-variant-numeric:tabular-nums;color:var(--mute);font-size:11.5px;background:var(--card);padding:1px 6px;border-radius:5px;border:1px solid var(--line)}
input[type=range]{
  -webkit-appearance:none; appearance:none; width:100%; height:5px;
  border-radius:99px; background:var(--line2); outline:none; margin:4px 0 6px; cursor:pointer;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none; appearance:none; width:14px; height:14px; border-radius:50%;
  background:var(--acc); border:2px solid var(--panel); box-shadow:0 1px 4px rgba(0,0,0,.35);
  transition:transform .1s;
}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.15)}
input[type=range]::-moz-range-thumb{
  width:14px;height:14px;border-radius:50%;background:var(--acc);border:2px solid var(--panel);
}

/* Custom checkbox & color swatch */
input[type=checkbox]{
  width:15px;height:15px;accent-color:var(--acc);cursor:pointer;margin:0;border-radius:4px;flex-shrink:0;
}
input[type=color]{
  -webkit-appearance:none; appearance:none; width:34px; height:32px; padding:2px;
  border:1px solid var(--line); border-radius:var(--r-sm); background:var(--card); cursor:pointer; flex-shrink:0;
}
input[type=color]::-webkit-color-swatch-wrapper{padding:0}
input[type=color]::-webkit-color-swatch{border:0;border-radius:4px}

/* Pages list */
.pages{
  display:flex; flex-direction:column; gap:3px; max-height:232px; overflow-y:auto;
  border:1px solid var(--line); border-radius:var(--r); padding:4px; background:var(--bg);
}
.pages:empty{display:none}
.pg{
  flex-shrink:0; display:flex; align-items:center; gap:7px; padding:6px 8px;
  border-radius:var(--r-sm); cursor:pointer; font-size:12.5px; color:var(--ink2);
  transition:background .1s,color .1s;
}
.pg:hover{background:var(--card);color:var(--ink)}
.pg.on{background:var(--acc-soft);color:var(--acc);font-weight:600}
.pg-idx{font-size:10.5px;color:var(--mute);min-width:18px;font-variant-numeric:tabular-nums}
.pg.on .pg-idx{color:var(--acc)}
.pg-name{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pg-dot{width:6px;height:6px;border-radius:50%;background:var(--ok);flex-shrink:0;opacity:0}
.pg.scanned .pg-dot{opacity:1}

/* Custom Font Picker */
.font-list{
  border:1px solid var(--line); border-radius:var(--r); background:var(--bg);
  max-height:172px; overflow-y:auto; padding:4px; display:flex; flex-direction:column; gap:2px;
}
.font-item{
  flex-shrink:0; display:flex; align-items:center; justify-content:space-between; gap:6px;
  padding:6px 8px; border-radius:var(--r-sm); cursor:pointer; font-size:12.5px; color:var(--ink2);
  transition:background .1s,color .1s;
}
.font-item:hover{background:var(--card);color:var(--ink)}
.font-item.on{background:var(--acc);color:#fff;font-weight:600}
.font-item .f-name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.font-item .f-meta{font-size:10.5px;opacity:.7;white-space:nowrap;flex-shrink:0}

/* Main workspace */
main{display:flex;flex-direction:column;min-width:0;min-height:0;position:relative}
.bar{
  display:flex; gap:8px; align-items:center; padding:9px 14px;
  border-bottom:1px solid var(--line); background:var(--panel); flex-shrink:0;
  flex-wrap:wrap;
}
#prog{height:3px;background:transparent;flex-shrink:0;overflow:hidden}
#progFill{height:100%;width:0;background:var(--acc);transition:width .25s ease}
#prog.indet #progFill{animation:indet 1.1s ease-in-out infinite}
@keyframes indet{0%{margin-left:0;width:8%}50%{margin-left:55%;width:35%}100%{margin-left:92%;width:8%}}
.pg img.thumb{width:26px;height:34px;object-fit:cover;border-radius:3px;border:1px solid var(--line);flex-shrink:0;background:var(--card)}
.font-item .f-star{border:0;background:transparent;padding:2px 5px;color:inherit;opacity:.5;font-size:13px;line-height:1}
.font-item .f-star:hover{opacity:1;background:transparent}
.font-item .f-star.on{opacity:1;color:#f59e0b}
.font-item.on .f-star{color:#fde68a}
.seg{
  display:inline-flex; background:var(--bg); border:1px solid var(--line);
  border-radius:var(--r-sm); padding:2px; gap:2px;
}
.seg button{border:0;background:transparent;padding:4px 10px;font-size:12.5px;color:var(--ink2);border-radius:5px}
.seg button:hover{color:var(--ink);background:var(--card)}
.seg button.on{background:var(--acc);color:#fff}
.sep{width:1px;height:20px;background:var(--line);margin:0 2px}
.pill{
  font-size:11.5px; padding:4px 9px; border-radius:99px; background:var(--card);
  border:1px solid var(--line); color:var(--ink2); cursor:pointer; display:inline-flex; align-items:center; gap:5px;
}
.pill:hover{border-color:var(--acc);color:var(--ink)}
.pill-dot{width:6px;height:6px;border-radius:50%;background:var(--ok)}
#status{margin-left:auto;color:var(--mute);font-size:12px;display:flex;align-items:center;gap:6px;white-space:nowrap}
.spin{
  width:12px;height:12px;border:2px solid var(--line2);border-top-color:var(--acc);
  border-radius:50%;animation:sp .7s linear infinite;display:inline-block;
}
@keyframes sp{to{transform:rotate(360deg)}}

#view{
  flex:1; overflow:auto; padding:20px 24px 64px; text-align:center; position:relative;
  background-image:radial-gradient(var(--line) 1px,transparent 1px);
  background-size:20px 20px;
}
#stack{
  display:inline-flex; flex-direction:column; align-items:stretch; gap:0;
  box-shadow:var(--shadow); border-radius:4px; overflow:hidden; background:#fff;
  transition:width .1s ease-out; max-width:100%; width:min(100%, 820px);
}
#stack.single .page-slot{display:none}
#stack.single .page-slot.cur{display:block}
.page-slot{
  position:relative; width:100%; line-height:0; background:var(--card);
}
.page-slot img.slot-img{display:block;width:100%;height:auto;user-select:none;-webkit-user-drag:none}
.page-slot img.slot-top{position:absolute;left:0;top:0;width:100%;height:100%;display:none;pointer-events:none;user-select:none;-webkit-user-drag:none;will-change:clip-path;transform:translateZ(0)}
.page-slot .cmp-handle{
  position:absolute;top:0;bottom:0;width:2px;background:var(--acc);display:none;
  pointer-events:none;z-index:5;box-shadow:0 0 8px rgba(0,0,0,.35);will-change:left;
}
.page-slot .cmp-handle::after{
  content:"◂▸";position:absolute;top:16px;left:50%;transform:translateX(-50%);
  background:var(--acc);color:#fff;font-size:10px;line-height:1;padding:5px 7px;
  border-radius:99px;white-space:nowrap;
}
.page-slot.cmp{cursor:ew-resize;touch-action:none;user-select:none}
.page-slot.drawing{cursor:crosshair}
.page-slot .pg-badge{
  position:absolute; top:8px; left:8px; z-index:4; pointer-events:none;
  background:rgba(15,16,24,.68); color:#fff; font:600 11px/1.2 inherit;
  padding:3px 7px; border-radius:99px; opacity:0; transition:opacity .15s;
}
.page-slot:hover .pg-badge{opacity:1}
.tag.seam{background:var(--acc-soft);color:var(--acc)}
button.danger{background:var(--warn-soft);border-color:var(--warn);color:var(--warn)}
.bx{
  position:absolute; border:2px solid var(--acc); background:var(--acc-soft);
  cursor:pointer; border-radius:3px; transition:background .1s,border-color .1s;
}
.bx:hover{background:#7c6cff38}
.bx.off{border-style:dashed;border-color:var(--warn);background:var(--warn-soft)}
.bx.hl{box-shadow:0 0 0 3px var(--acc-ring)}

/* Compare (before/after) overlay */
#imgTop{position:absolute;left:0;top:0;width:100%;height:100%;display:none}
#cmpHandle{
  position:absolute;top:0;bottom:0;width:2px;background:var(--acc);display:none;
  pointer-events:none;z-index:5;box-shadow:0 0 8px rgba(0,0,0,.35);
}
#cmpHandle::after{
  content:"◂▸";position:absolute;top:16px;left:50%;transform:translateX(-50%);
  background:var(--acc);color:#fff;font-size:10px;line-height:1;padding:5px 7px;
  border-radius:99px;white-space:nowrap;
}
#wrap.cmp{cursor:ew-resize}
#wrap.drawing{cursor:crosshair}
.bx.manual{border-style:solid;border-color:var(--ok);background:#16a34a14}
.draw-box{
  position:absolute;border:2px solid var(--ok);background:#16a34a22;border-radius:3px;
  pointer-events:none;z-index:6;
}
.font-spec{
  border:1px solid var(--line);border-radius:var(--r);background:var(--bg);
  padding:8px 11px;min-height:44px;display:flex;align-items:center;gap:10px;overflow:hidden;
}
.font-spec .spec-sample{font-size:19px;line-height:1.15;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.font-spec .spec-name{font-size:10.5px;color:var(--mute);white-space:nowrap;flex-shrink:0;margin-left:auto}
.blk-meta{font-size:10.5px;color:var(--mute);text-align:right;margin-top:3px;font-variant-numeric:tabular-nums}
.tag.ok{background:var(--ok-soft);color:var(--ok)}
.tag.bad{background:#dc262622;color:#dc2626}
.pg-x{
  flex-shrink:0;width:18px;height:18px;padding:0;border-radius:50%;font-size:11px;line-height:1;
  display:grid;place-items:center;color:var(--mute);
}
.pg-x:hover{color:#dc2626;background:#dc26261a}
#pageNum{
  width:42px;text-align:center;padding:3px 2px;font-size:12px;
  font-variant-numeric:tabular-nums;
}
input[type=number]::-webkit-inner-spin-button{opacity:.4}
.panel-toggle{display:none}
#cmpCtl{display:none;align-items:center;gap:6px;font-size:11px;color:var(--mute)}
#cmpCtl.on{display:inline-flex}
#cmpCtl input[type=range]{width:120px;margin:0}
.kbd{
  display:inline-block;padding:0 5px;border:1px solid var(--line2);border-bottom-width:2px;
  border-radius:4px;background:var(--card);font-size:11px;font-family:ui-monospace,Consolas,monospace;
}
.help-table{border-collapse:collapse;width:100%;font-size:12.5px}
.help-table td{padding:5px 8px;border-bottom:1px solid var(--line);color:var(--ink2)}
.help-table td:first-child{white-space:nowrap;width:150px;color:var(--ink)}
.chips{display:flex;gap:6px;flex-wrap:wrap;justify-content:center;margin-top:2px}
.chip{font-size:11px;padding:3px 9px;border-radius:99px;background:var(--acc-soft);color:var(--acc);font-weight:600}
.scrim{display:none;position:fixed;inset:0;background:rgba(10,10,16,.5);z-index:39}
.scrim.on{display:block}

.empty{
  max-width:380px; margin:16vh auto 0; padding:28px 24px; border-radius:16px;
  border:1.5px dashed var(--line2); background:var(--panel); color:var(--ink2);
  display:flex; flex-direction:column; align-items:center; gap:10px;
}
.empty-ic{
  width:44px;height:44px;border-radius:12px;background:var(--acc-soft);color:var(--acc);
  display:grid;place-items:center;
}
.empty h3{margin:2px 0 0;font-size:15px;color:var(--ink)}
.empty p{margin:0;font-size:12.5px;color:var(--mute);line-height:1.5}

/* Drag-and-drop overlay */
.drop-ov{
  position:fixed;inset:0;background:rgba(15,16,24,.72);backdrop-filter:blur(4px);
  display:none;align-items:center;justify-content:center;z-index:80;pointer-events:none;
}
.drop-ov.on{display:flex}
.drop-box{
  padding:28px 42px;border-radius:16px;border:2px dashed var(--acc);background:var(--panel);
  color:var(--ink);font-size:16px;font-weight:600;box-shadow:var(--shadow);
}

/* Right sidebar: detected text cards */
.blk{
  border:1px solid var(--line); border-radius:var(--r); padding:9px 10px;
  background:var(--card); transition:border-color .12s,opacity .12s,box-shadow .12s;
}
.blk:hover{border-color:var(--line2)}
.blk.hl{border-color:var(--acc);box-shadow:0 0 0 3px var(--acc-ring)}
.blk.off{opacity:.58}
.blk header{
  display:flex; gap:7px; align-items:center; font-size:12px; color:var(--mute);
  margin-bottom:6px; cursor:pointer; user-select:none;
}
.blk-num{font-weight:600;color:var(--ink2);font-variant-numeric:tabular-nums}
.blk textarea{
  background:var(--panel); resize:none; overflow:hidden; min-height:36px;
  font-size:12.5px; line-height:1.45; padding:6px 8px;
}
.tag{background:var(--warn-soft);color:var(--warn);border-radius:99px;padding:1px 7px;font-size:10.5px;font-weight:600}

/* Toast */
#toast{
  position:fixed; left:50%; bottom:22px; transform:translateX(-50%);
  background:var(--ink); color:var(--panel); padding:9px 16px; border-radius:10px;
  max-width:80vw; font-size:12.5px; font-weight:500; box-shadow:var(--shadow);
  display:none; z-index:90;
}
small{color:var(--mute);font-size:11.5px;line-height:1.4}

/* Settings Modal */
.modal-bg{
  position:fixed; inset:0; background:rgba(0,0,0,.58); backdrop-filter:blur(3px);
  display:none; align-items:center; justify-content:center; z-index:60; padding:16px;
}
.modal-bg.open{display:flex}
.modal{
  background:var(--panel); border:1px solid var(--line); border-radius:14px;
  width:min(620px,100%); max-height:88vh; display:flex; flex-direction:column;
  box-shadow:var(--shadow); overflow:hidden;
}
.modal-hd{
  display:flex; align-items:center; justify-content:space-between;
  padding:14px 18px; border-bottom:1px solid var(--line);
}
.modal-hd h3{margin:0;font-size:15px;font-weight:600}
.tabs{display:flex;gap:4px;padding:6px 18px 0;border-bottom:1px solid var(--line)}
.tabs button{
  border:0; border-bottom:2px solid transparent; border-radius:0;
  padding:8px 12px; color:var(--mute); background:transparent;
}
.tabs button:hover{color:var(--ink);background:transparent}
.tabs button.on{color:var(--acc);border-bottom-color:var(--acc);font-weight:600}
.modal-bd{padding:16px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:14px}
.modal-ft{display:flex;gap:8px;justify-content:flex-end;padding:12px 18px;border-top:1px solid var(--line)}
.field{display:flex;flex-direction:column;gap:5px}
.field label{font-size:12px;color:var(--ink2);display:flex;justify-content:space-between;align-items:center;font-weight:500}
.field-row{display:flex;gap:8px;align-items:center}
.field-row select,.field-row input{flex:1}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;background:var(--card);border:1px solid var(--line);color:var(--mute);white-space:nowrap}
.badge.ok{background:var(--ok-soft);border-color:transparent;color:var(--ok);font-weight:600}
.badge.warn{background:var(--warn-soft);border-color:transparent;color:var(--warn);font-weight:600}
.subbox{border:1px solid var(--line);border-radius:var(--r);padding:11px 12px;background:var(--card);display:flex;flex-direction:column;gap:9px}
.pathbox{font:11.5px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--mute);word-break:break-all}

/* Narrow windows / tablets: side panels become slide-over drawers instead of
   disappearing (the detected-text list must stay reachable on small screens). */
@media (max-width:1080px){
  body{grid-template-columns:248px minmax(0,1fr)}
  aside.right{
    position:fixed;top:0;right:0;bottom:0;width:min(340px,92vw);z-index:40;
    transform:translateX(105%);transition:transform .18s ease-out;box-shadow:var(--shadow);
  }
  body.show-right aside.right{transform:none}
  .panel-toggle.right-t{display:inline-flex}
}
@media (max-width:760px){
  body{grid-template-columns:minmax(0,1fr)}
  aside.leftp{
    position:fixed;top:0;left:0;bottom:0;width:min(300px,88vw);z-index:40;
    transform:translateX(-105%);transition:transform .18s ease-out;box-shadow:var(--shadow);
  }
  body.show-left aside.leftp{transform:none}
  .panel-toggle.left-t{display:inline-flex}
  #status{margin-left:0;flex-basis:100%}
  #view{padding:12px}
}
</style></head>
<body>

<aside class="leftp">
  <div class="side-hd">
    <div class="brand"><div class="brand-dot">G</div>GlyphToon</div>
    <span id="pageCount" class="badge" style="display:none">0 pages</span>
    <button class="ghost sm" id="themeBtn" onclick="cycleTheme()" title="Switch light / dark theme" aria-label="Switch light or dark theme"></button>
  </div>

  <div class="side-body">
    <div class="sec">
      <div class="grid2">
        <button class="primary" onclick="pick.click()">
          <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          Open / .cbz
        </button>
        <button onclick="pickDir.click()">
          <svg viewBox="0 0 24 24"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
          Folder
        </button>
      </div>
      <input id="pick" type="file" accept="image/*,.cbz,.zip" multiple hidden>
      <input id="pickDir" type="file" webkitdirectory hidden>
      <div class="pages" id="pages"></div>
      <div class="grid2">
        <button class="sm" id="scanAllBtn" onclick="scanAll()" title="Run text detection on every open page now">Scan all pages</button>
        <button class="sm" onclick="clearAll()" title="Close every page and forget all edits">Close all</button>
      </div>
      <div class="grid2">
        <button class="sm ghost" onclick="exportProject()" title="Download a backup of your text edits, drawn bubbles and font choice">Backup edits</button>
        <button class="sm ghost" onclick="projUp.click()" title="Restore edits from a backup file (open the same pages first)">Restore edits</button>
      </div>
      <input id="projUp" type="file" accept=".json,application/json" hidden>
    </div>

    <div class="sec">
      <div class="sec-hd">
        <span>Font</span>
        <span class="row" style="gap:2px">
          <button class="ghost sm" id="favOnlyBtn" onclick="toggleFavOnly()" title="Show only your favourite fonts (star a font in the list)" aria-pressed="false">★ Favourites</button>
          <button class="ghost sm" onclick="fontUp.click()" title="Upload a .ttf or .otf font">+ Add font</button>
        </span>
      </div>
      <input type="text" id="fontFilter" placeholder="Search fonts…" aria-label="Search fonts">
      <div class="font-list" id="fontList" role="listbox" aria-label="Fonts"></div>
      <div class="font-spec" title="Preview of the selected font">
        <span class="spec-sample" id="fontSpecSample">AaBbCc Gg Rr 123</span>
        <span class="spec-name" id="fontSpecName">No font picked</span>
      </div>
      <input id="fontUp" type="file" accept=".ttf,.otf" hidden>
    </div>

    <div class="sec">
      <div class="sec-hd">
        <span>Typography</span>
        <button class="ghost sm" onclick="resetLook()" title="Reset size, spacing, and boldness">Reset</button>
      </div>
      <div>
        <label class="ctl">Size <span id="vSize">100%</span></label>
        <input type="range" id="size" min="50" max="160" value="100">
      </div>
      <div>
        <label class="ctl">Line spacing <span id="vSpacing">100%</span></label>
        <input type="range" id="spacing" min="70" max="140" value="100">
      </div>
      <div>
        <label class="ctl">Boldness <span id="vBold">0</span></label>
        <input type="range" id="bold" min="0" max="8" value="0">
      </div>
      <div class="row" style="margin-top:2px">
        <select id="colorMode" style="flex:1">
          <option value="auto">Original colour</option>
          <option value="black">Black</option>
          <option value="white">White</option>
          <option value="custom">Custom colour</option>
        </select>
        <input type="color" id="color" value="#000000" title="Custom text colour">
      </div>
      <label class="row" style="gap:8px;cursor:pointer;margin-top:2px;font-size:12.5px;color:var(--ink2)">
        <input type="checkbox" id="upper"> Force ALL CAPS
      </label>
    </div>
  </div>

  <div class="side-ft">
    <div class="row">
      <select id="fmt" style="flex:1" aria-label="Save format">
        <option value="png">PNG (lossless)</option>
        <option value="jpg">JPG (smaller)</option>
      </select>
      <button onclick="saveCurrent()" id="saveOne" title="Save current page into the output folder">Save page</button>
    </div>
    <div class="grid2">
      <button onclick="downloadCurrent()" title="Download the current page to your downloads folder">Download page</button>
      <button class="primary" onclick="downloadCbz()" title="Download a retyped .cbz of every open page">Download .cbz</button>
    </div>
    <div class="grid2">
      <button onclick="saveAll()" id="saveAll" title="Save every page into the output folder">Save all</button>
      <button onclick="saveCbz()" id="saveCbz" title="Save a retyped .cbz into the output folder">Export .cbz</button>
    </div>
    <small id="outPath" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></small>
  </div>
</aside>

<main>
  <div class="bar">
    <button class="ghost sm panel-toggle left-t" onclick="togglePanel('left')" aria-label="Show pages and font panel">☰</button>
    <div class="seg" role="group" aria-label="View mode">
      <button id="mRes" class="on" onclick="setMode('res')" aria-pressed="true">Result</button>
      <button id="mCmp" onclick="setMode('cmp')" aria-pressed="false" title="Drag the divider to compare original and result">Compare</button>
      <button id="mOrig" onclick="setMode('orig')" aria-pressed="false">Original + boxes</button>
    </div>
    <div class="seg" role="group" aria-label="Scroll mode" title="Switch between continuous manhwa scroll and single page">
      <button id="vScroll" class="on" onclick="setViewMode('scroll')" aria-pressed="true">Scroll</button>
      <button id="vSingle" onclick="setViewMode('single')" aria-pressed="false">Page</button>
    </div>
    <span id="cmpCtl">Before <input type="range" id="cmpRange" min="2" max="98" value="50" aria-label="Compare divider position"> After</span>

    <div class="sep"></div>

    <div class="row" style="gap:3px">
      <button class="ghost sm" id="btnPrev" onclick="stepPage(-1)" title="Previous page (Left arrow)" aria-label="Previous page" disabled>
        <svg viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg>
      </button>
      <input type="number" id="pageNum" min="1" value="1" disabled title="Page number — type and press Enter" aria-label="Page number">
      <span id="navIdx" style="font-size:12px;color:var(--mute);text-align:center;font-variant-numeric:tabular-nums">pages</span>
      <button class="ghost sm" id="btnNext" onclick="stepPage(1)" title="Next page (Right arrow)" aria-label="Next page" disabled>
        <svg viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg>
      </button>
    </div>

    <div class="sep"></div>

    <div class="row" style="gap:3px">
      <button class="ghost sm" onclick="zoomStep(-15)" title="Zoom out (−)" aria-label="Zoom out">−</button>
      <button class="ghost sm" id="btnZoom" onclick="setZoom(0)" title="Click to fit width (0)" style="min-width:46px;font-variant-numeric:tabular-nums">Fit</button>
      <button class="ghost sm" onclick="zoomStep(15)" title="Zoom in (+)" aria-label="Zoom in">+</button>
    </div>

    <div class="sep"></div>

    <button class="sm" onclick="rescan()" title="Re-run OCR on this page">
      <svg viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
      Re-scan
    </button>
    <button class="sm primary" id="btnProcOne" onclick="processCurrentPage()" title="Scan &amp; render the current page">
      <svg viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"/></svg>
      Process Page
    </button>
    <button class="sm" id="btnProcAll" onclick="processAllPages()" title="Scan &amp; pre-render all loaded pages">
      <svg viewBox="0 0 24 24"><polygon points="13 19 22 12 13 5 13 19"/><polygon points="2 19 11 12 2 5 2 19"/></svg>
      Process All
    </button>
    <button class="sm" id="btnAddBubble" onclick="toggleAddBubble()" aria-pressed="false" title="Draw a box around a missed bubble on the Original view, then type its text">
      <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>
      Add bubble
    </button>
    <button class="pill" id="ocrPill" onclick="openSettings()" title="Click to configure OCR engine &amp; settings">
      <span class="pill-dot"></span>
      <span id="ocrPillTxt">OCR Settings</span>
    </button>
    <button class="ghost sm panel-toggle right-t" onclick="togglePanel('right')" aria-label="Show detected text panel">Text</button>
    <button class="ghost sm" onclick="openHelp()" title="Help and keyboard shortcuts" aria-label="Help">?</button>

    <span id="status" aria-live="polite"></span>
  </div>
  <div id="prog" style="display:none"><div id="progFill"></div></div>

  <div id="view">
    <div class="empty" id="empty">
      <div class="empty-ic">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
      </div>
      <h3>Drop comic pages or a .cbz here</h3>
      <p>GlyphToon detects speech bubbles, erases the original lettering, and redraws it in any font you pick—100% locally.</p>
      <div class="chips"><span class="chip">1 · Detect text</span><span class="chip">2 · Pick a font</span><span class="chip">3 · Export .cbz</span></div>
      <button class="primary" onclick="pick.click()" style="margin-top:4px">Open pages or .cbz…</button>
      <small>Missed a bubble? Use <b>Add bubble</b> and drag a box around it.</small>
    </div>
    <div id="stack" class="scroll" style="display:none"></div>
  </div>
</main>

<aside class="right">
  <div class="side-hd">
    <div style="display:flex;align-items:center;gap:7px">
      <span style="font-weight:600;font-size:13.5px">Detected text</span>
      <span id="blkCount" class="badge" style="display:none">0</span>
    </div>
    <div class="row" style="gap:3px">
      <button class="ghost sm" id="undoBtn" onclick="undoPage()" title="Undo last change on this page (Ctrl+Z)" aria-label="Undo" disabled>↩</button>
      <button class="ghost sm" id="redoBtn" onclick="redoPage()" title="Redo (Ctrl+Shift+Z)" aria-label="Redo" disabled>↪</button>
    </div>
  </div>
  <div style="padding:8px 16px;border-bottom:1px solid var(--line);display:flex;gap:3px;flex-wrap:wrap;flex-shrink:0">
    <button class="ghost sm" onclick="toggleAllBlocks('all')" title="Retype every bubble, including text over artwork">All</button>
    <button class="ghost sm" onclick="toggleAllBlocks('flat')" title="Retype only clean speech bubbles (skip text over artwork)">Flat only</button>
    <button class="ghost sm" onclick="toggleAllBlocks('none')" title="Disable all blocks">None</button>
    <button class="ghost sm" onclick="checkBubbles()" title="Warn about empty bubbles or text squeezed too small to fit">Check</button>
  </div>
  <div style="padding:10px 16px;border-bottom:1px solid var(--line);flex-shrink:0">
    <input type="text" id="blkFilter" placeholder="Filter bubbles by text…" aria-label="Filter bubbles by text">
    <details id="frDetails" style="margin-top:8px">
      <summary style="cursor:pointer;font-size:12px;color:var(--ink2)">Find &amp; replace text…</summary>
      <div class="subbox" style="margin-top:8px">
        <input type="text" id="frFind" placeholder="Find this text" aria-label="Text to find">
        <input type="text" id="frRepl" placeholder="Replace with" aria-label="Replacement text">
        <select id="frScope" aria-label="Where to replace">
          <option value="page">This page only</option>
          <option value="all">All open pages</option>
        </select>
        <label class="row" style="gap:8px;font-size:12px;color:var(--ink2);cursor:pointer"><input type="checkbox" id="frCase"> Match case exactly</label>
        <button class="sm primary" onclick="findReplace()">Replace everywhere it appears</button>
        <small>Handy for fixing the same misread on every page. ALL-CAPS bubbles stay ALL CAPS.</small>
      </div>
    </details>
  </div>
  <div class="side-body" id="blocks" style="gap:8px">
    <small>Open a page to detect and edit speech-bubble text here.</small>
  </div>
</aside>

<div class="scrim" id="scrim" onclick="closePanels()"></div>
<div class="drop-ov" id="dropOv"><div class="drop-box">Drop images or .cbz files to open</div></div>
<div id="toast" role="status" aria-live="polite"></div>

<div class="modal-bg" id="settingsModal" onclick="if(event.target===this)closeSettings()">
  <div class="modal" role="dialog" aria-modal="true" aria-label="Settings">
    <div class="modal-hd">
      <h3>Settings</h3>
      <button class="ghost sm" onclick="closeSettings()">✕</button>
    </div>
    <div class="tabs">
      <button id="tabOcr" class="on" onclick="setSettingsTab('ocr')">OCR</button>
      <button id="tabGen" onclick="setSettingsTab('gen')">General</button>
    </div>
    <div class="modal-bd" id="paneOcr">
      <div class="field">
        <label>Text detector <span id="detBadge" class="badge"></span></label>
        <div class="field-row">
          <select id="sDet" onchange="refreshSettingsUI()">
            <option value="rapidocr">RapidOCR PP-OCRv4 (Built-in · fast)</option>
            <option value="ctd">Comic-Text-Detector (ONNX · manhwa/manga)</option>
            <option value="ysgyolo">YSGYolo Bubble Detector (Custom ONNX)</option>
          </select>
          <button id="btnDlDet" onclick="dlModel('ctd')" style="display:none">Download</button>
        </div>
        <small id="detHint"></small>
      </div>

      <div class="subbox" id="boxYsg" style="display:none">
        <div class="field">
          <label>YSGYolo .onnx model path</label>
          <input type="text" id="sYsgPath" placeholder="Leave blank to auto-load from models/ysgyolo/*.onnx">
        </div>
      </div>

      <div class="field">
        <label>Text recognizer <span id="recBadge" class="badge"></span></label>
        <div class="field-row">
          <select id="sRec" onchange="refreshSettingsUI()">
            <option value="rapidocr_v4">RapidOCR PP-OCRv4 (Built-in)</option>
            <option value="ppocr_v5_en">English PP-OCRv5 (ONNX · best for English manhwa)</option>
            <option value="ppocr_v5_ko">Korean PP-OCRv5 (ONNX · Hangul)</option>
            <option value="manga_ocr">Manga-OCR (Japanese · requires pip install manga-ocr)</option>
            <option value="vlm">Vision LLM / PaddleOCR-VL (OpenAI-compatible API)</option>
          </select>
          <button id="btnDlRec" onclick="dlModel($('sRec').value)" style="display:none">Download</button>
        </div>
        <small id="recHint"></small>
      </div>

      <div class="subbox" id="boxVlm" style="display:none">
        <div class="field">
          <label>API Base URL (Ollama, LM Studio, vLLM, etc.)</label>
          <input type="text" id="sVlmUrl" placeholder="http://127.0.0.1:11434/v1">
        </div>
        <div class="field">
          <label>Model name</label>
          <input type="text" id="sVlmModel" placeholder="qwen2.5vl:7b or paddleocr-vl">
        </div>
        <div class="field">
          <label>API Key (optional)</label>
          <div class="field-row">
            <input type="password" id="sVlmKey" placeholder="Leave empty for local servers" autocomplete="off">
            <button type="button" id="btnClearVlmKey" class="sm" onclick="clearVlmKey()" style="display:none">Clear</button>
          </div>
        </div>
      </div>

      <div class="field">
        <label>Hardware acceleration <span id="devBadge" class="badge"></span></label>
        <select id="sDevice" onchange="refreshSettingsUI()">
          <option value="auto">Auto (GPU if available, else CPU)</option>
          <option value="gpu">Prefer GPU (CUDA / DirectML)</option>
          <option value="cpu">CPU only</option>
        </select>
        <small id="devHint"></small>
      </div>

      <div class="subbox">
        <label class="row" style="gap:8px;cursor:pointer">
          <input type="checkbox" id="sWordRefine"> Word-level re-recognition (fixes comic spacing &amp; U/L)
        </label>
        <label class="row" style="gap:8px;cursor:pointer">
          <input type="checkbox" id="sCleanText"> Clean comic OCR glitches (ellipses, ALL-CAPS, U/L)
        </label>
        <label class="row" style="gap:8px;cursor:pointer">
          <input type="checkbox" id="sAutocorrect"> Auto-correct English OCR misspellings (e.g. DLMB → DUMB)
        </label>
        <div class="field" style="margin-top:2px">
          <label>Minimum confidence <span id="vMinScore">0.45</span></label>
          <input type="range" id="sMinScore" min="0.20" max="0.85" step="0.05" value="0.45" oninput="$('vMinScore').textContent=(+this.value).toFixed(2)">
        </div>
      </div>
    </div>

    <div class="modal-bd" id="paneGen" style="display:none">
      <div class="subbox">
        <label class="row" style="gap:8px;cursor:pointer">
          <input type="checkbox" id="sStitchSeams"> Stitch speech bubbles split across consecutive pages
        </label>
        <small>Detects and re-typesets bubbles sliced across page boundaries as one seamless block, keeping exported page sizes unchanged.</small>
      </div>
      <div class="field">
        <label>Default save format</label>
        <select id="sDefFmt">
          <option value="png">PNG (lossless)</option>
          <option value="jpg">JPG (smaller)</option>
        </select>
      </div>
      <div class="subbox">
        <div style="font-size:12px;font-weight:600">App folders</div>
        <div class="pathbox" id="pathsInfo"></div>
        <div><button class="sm" onclick="openOutFolder()">Open the save folder</button></div>
      </div>
      <small>Saved pages and .cbz files go to the output folder above. Use <b>Download page</b> / <b>Download .cbz</b> (left panel) to save straight to your browser downloads instead.</small>
    </div>

    <div class="modal-ft">
      <button onclick="closeSettings()">Cancel</button>
      <button class="primary" onclick="saveSettings()">Save settings</button>
    </div>
  </div>
</div>

<div class="modal-bg" id="helpModal" onclick="if(event.target===this)closeHelp()">
  <div class="modal" role="dialog" aria-modal="true" aria-label="Help and shortcuts" style="width:min(520px,100%)">
    <div class="modal-hd"><h3>Help &amp; shortcuts</h3><button class="ghost sm" onclick="closeHelp()" aria-label="Close help">✕</button></div>
    <div class="modal-bd">
      <div>
        <div style="font-weight:600;font-size:13px;margin-bottom:6px">Missed a bubble?</div>
        <small style="font-size:12.5px">Switch to <b>Original + boxes</b>, press <b>Add bubble</b>, then drag a box around the missed text on the page. Type its text in the list on the right. Use <b>Delete</b> on a bubble card to restore the original lettering there.</small>
      </div>
      <div>
        <div style="font-weight:600;font-size:13px;margin-bottom:6px">Compare view</div>
        <small style="font-size:12.5px">In <b>Compare</b> mode, drag the purple divider on the page (or use the slider) to wipe between the original and your retyped page.</small>
      </div>
      <table class="help-table">
        <tr><td><span class="kbd">←</span> <span class="kbd">→</span></td><td>Previous / next page</td></tr>
        <tr><td><span class="kbd">Home</span> / <span class="kbd">End</span></td><td>First / last page</td></tr>
        <tr><td><span class="kbd">PgUp</span> / <span class="kbd">PgDn</span></td><td>Previous / next page</td></tr>
        <tr><td><span class="kbd">+</span> <span class="kbd">−</span> <span class="kbd">0</span></td><td>Zoom in / out / fit width</td></tr>
        <tr><td><span class="kbd">Ctrl</span>+wheel</td><td>Zoom the page</td></tr>
        <tr><td><span class="kbd">Ctrl</span>+<span class="kbd">S</span></td><td>Save current page to the output folder</td></tr>
        <tr><td><span class="kbd">Ctrl</span>+<span class="kbd">Z</span> / <span class="kbd">Ctrl</span>+<span class="kbd">Shift</span>+<span class="kbd">Z</span></td><td>Undo / redo your last change on this page</td></tr>
        <tr><td><span class="kbd">Ctrl</span>+<span class="kbd">Enter</span></td><td>In a text box: jump to the next bubble</td></tr>
        <tr><td><span class="kbd">Esc</span></td><td>Close dialogs / cancel drawing a bubble</td></tr>
      </table>
      <div>
        <div style="font-weight:600;font-size:13px;margin-bottom:6px">Same mistake on many pages?</div>
        <small style="font-size:12.5px">Use <b>Find &amp; replace</b> at the top of the Detected text list to fix a misread word everywhere at once. Star fonts in the font list to keep your favourites handy, and use the <b>↩</b> button (or Ctrl+Z) to undo any change on the current page.</small>
      </div>
      <small>Tip: <b>Backup edits</b> (left panel) downloads a small file with all your text fixes. Reopen the same pages later and choose <b>Restore edits</b> to bring them back. Everything runs locally — nothing is uploaded.</small>
    </div>
    <div class="modal-ft"><button class="primary" onclick="closeHelp()">Got it</button></div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
let pages=[],cur=-1,fonts=[],fontId=null,mode='res',viewMode='scroll',renderN=0,timer=null,scrollTimer=null,zoom=0,ignoreScroll=false;
let batchAbort=false,batchRunning=false;
function neighborsOf(idx){
  return {
    prev_id: idx>0 ? pages[idx-1].id : null,
    next_id: idx>=0 && idx+1<pages.length ? pages[idx+1].id : null,
  };
}
function markOthersStale(){pages.forEach((p,i)=>{if(i!==cur)p.stale=true})}
let nextManualId=-1,addBubble=false,selectN=0,lastFocus=null,openModalId=null;
let fontFavs=new Set(),favOnly=false;
const fontFaceCache={};
const fontKey=f=>f.name+'|'+f.style;
const MOON='<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
const SUN='<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';

function toast(t,ms=3500){const e=$('toast');e.textContent=t;e.style.display='block';clearTimeout(e._t);e._t=setTimeout(()=>e.style.display='none',ms)}
function status(t,busy=false){$('status').innerHTML=t?(busy?'<span class="spin"></span>':'')+t:''}
function setProgress(pct){const w=$('prog'),f=$('progFill');if(!w)return;if(pct==null){w.style.display='none';w.classList.remove('indet');f.style.width='0'}else{w.style.display='block';w.classList.remove('indet');f.style.marginLeft='0';f.style.width=Math.max(0,Math.min(100,pct))+'%'}}
function setProgressIndet(on){const w=$('prog');if(!w)return;w.style.display=on?'block':'none';w.classList.toggle('indet',!!on)}
async function api(path,opt){const r=await fetch(path,opt);if(!r.ok){let m='Request failed';try{m=(await r.json()).error||m}catch(e){}throw new Error(m)}return r}

// ---- remembered preferences (font, look, format, theme) in this browser
function loadPrefs(){try{return JSON.parse(localStorage.getItem('glyph-prefs')||'{}')||{}}catch(e){return{}}}
function savePrefs(){
  try{
    const f=fonts.find(x=>x.id===fontId);
    localStorage.setItem('glyph-prefs',JSON.stringify({
      fontKey:f?f.name+'|'+f.style:null,
      size:$('size').value,spacing:$('spacing').value,bold:$('bold').value,
      colorMode:$('colorMode').value,color:$('color').value,upper:$('upper').checked,
      fmt:$('fmt').value,theme:document.documentElement.dataset.theme||null,
      favs:[...fontFavs],favOnly:favOnly}));
  }catch(e){}
}
function applyPrefs(){
  const p=loadPrefs();
  if(p.size)$('size').value=p.size; if(p.spacing)$('spacing').value=p.spacing;
  if(p.bold)$('bold').value=p.bold;
  if(p.colorMode)$('colorMode').value=p.colorMode; if(p.color)$('color').value=p.color;
  if('upper' in p)$('upper').checked=!!p.upper;
  if(p.fmt)$('fmt').value=p.fmt;
  if(p.theme)document.documentElement.dataset.theme=p.theme;
  fontFavs=new Set(Array.isArray(p.favs)?p.favs:[]);
  favOnly=!!p.favOnly;
  const fb=$('favOnlyBtn');if(fb){fb.classList.toggle('primary',favOnly);fb.setAttribute('aria-pressed',favOnly?'true':'false')}
  $('vSize').textContent=$('size').value+'%';
  $('vSpacing').textContent=$('spacing').value+'%';
  $('vBold').textContent=$('bold').value;
  updateThemeBtn();
}
function updateThemeBtn(){
  const dark=document.documentElement.dataset.theme==='dark' ||
    (!document.documentElement.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches);
  $('themeBtn').innerHTML=dark?SUN:MOON;
  $('themeBtn').title=dark?'Switch to light theme':'Switch to dark theme';
}
function cycleTheme(){
  const cur=document.documentElement.dataset.theme;
  const darkNow=cur==='dark'||(!cur&&matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme=darkNow?'light':'dark';
  updateThemeBtn();savePrefs();
}

// ---- slide-over panels on narrow windows
function togglePanel(which){
  const b=document.body, other=which==='left'?'right':'left';
  b.classList.toggle('show-'+which,!b.classList.contains('show-'+which));
  b.classList.remove('show-'+other);
  syncScrim();
}
function closePanels(){document.body.classList.remove('show-left','show-right');syncScrim()}
function syncScrim(){$('scrim').classList.toggle('on',document.body.classList.contains('show-left')||document.body.classList.contains('show-right'))}

// ---- help dialog (settings dialog shares the same focus handling)
function openHelp(){lastFocus=document.activeElement;openModalId='helpModal';$('helpModal').classList.add('open');$('helpModal').querySelector('button')?.focus()}
function closeHelp(){$('helpModal').classList.remove('open');if(openModalId==='helpModal'){openModalId=null;lastFocus?.focus?.()}}

// ---- fonts (with real typeface previews via /api/fontfile/<id>)
function ensureFontFace(f){
  if(!f)return Promise.resolve(false);
  if(fontFaceCache[f.id])return fontFaceCache[f.id];
  if(!window.FontFace)return Promise.resolve(false);
  const fam='glyph'+f.id;
  const p=new FontFace(fam,`url(/api/fontfile/${f.id})`).load()
    .then(face=>{document.fonts.add(face);return true})
    .catch(()=>false);
  fontFaceCache[f.id]=p;return p;
}
async function applyFontPreview(f){
  const sample=$('fontSpecSample'),name=$('fontSpecName');
  if(!f){sample.style.fontFamily='';name.textContent='No font picked';return}
  name.textContent=f.name+(f.style&&f.style!=='Regular'?' · '+f.style:'');
  sample.style.fontFamily='';
  if(await ensureFontFace(f))sample.style.fontFamily=`glyph${f.id}, sans-serif`;
}
async function loadFonts(selectId){
  fonts=await (await api('/api/fonts')).json();
  if(selectId!=null)fontId=selectId;
  else if(fontId==null&&fonts.length){
    const saved=loadPrefs().fontKey;
    const byKey=saved?fonts.find(f=>(f.name+'|'+f.style)===saved):null;
    const pref=byKey||fonts.find(f=>/bold/i.test(f.style)&&/(comic|bangers|anime|wild|cc|sans)/i.test(f.name))||fonts[0];
    fontId=pref.id;
  }
  drawFonts(true);
}
function toggleFavOnly(){
  favOnly=!favOnly;
  const b=$('favOnlyBtn');b.classList.toggle('primary',favOnly);b.setAttribute('aria-pressed',favOnly?'true':'false');
  savePrefs();drawFonts();
}
function drawFonts(scrollSel){
  const q=$('fontFilter').value.trim().toLowerCase(), box=$('fontList');
  const keepScroll=box.scrollTop;
  box.innerHTML='';
  const list=fonts.filter(f=>(!favOnly||fontFavs.has(fontKey(f)))&&(!q||(f.name+' '+f.style).toLowerCase().includes(q))).slice(0,300);
  if(!list.length){box.innerHTML='<small style="padding:8px">'+(favOnly?'No favourite fonts yet — star a font in the list to pin it here.':'No matching fonts.')+'</small>';applyFontPreview(null);return}
  list.forEach(f=>{
    const d=document.createElement('div');
    d.className='font-item'+(f.id===fontId?' on':'');
    d.setAttribute('role','option');d.setAttribute('aria-selected',f.id===fontId?'true':'false');
    d.tabIndex=0;
    const meta=(f.style&&f.style!=='Regular'?f.style:'')+(f.mine?' · yours':'');
    const isFav=fontFavs.has(fontKey(f));
    d.innerHTML=`<span class="f-name"></span>${meta?`<span class="f-meta"></span>`:''}<button class="f-star${isFav?' on':''}" title="${isFav?'Remove from favourites':'Add to favourites'}" aria-label="Favourite font">${isFav?'★':'☆'}</button>`;
    const star=d.querySelector('.f-star');
    star.onclick=e=>{e.stopPropagation();const k=fontKey(f);if(fontFavs.has(k))fontFavs.delete(k);else fontFavs.add(k);savePrefs();drawFonts()};
    const nameEl=d.querySelector('.f-name');nameEl.textContent=f.name;
    if(meta)d.querySelector('.f-meta').textContent=meta.trim();
    const pick=()=>{fontId=f.id;markOthersStale();drawFonts();savePrefs();queue(0)};
    d.onclick=pick;
    d.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick()}};
    d.onmouseenter=async()=>{if(await ensureFontFace(f))nameEl.style.fontFamily=`glyph${f.id}, sans-serif`};
    d.onmouseleave=()=>{nameEl.style.fontFamily=''};
    if(f.id===fontId)ensureFontFace(f).then(ok=>{if(ok&&f.id===fontId)nameEl.style.fontFamily=`glyph${f.id}, sans-serif`});
    box.appendChild(d);
  });
  const sel=box.querySelector('.font-item.on');
  if(sel&&scrollSel){
    requestAnimationFrame(()=>{
      const br=box.getBoundingClientRect(),er=sel.getBoundingClientRect();
      box.scrollTop+=(er.top-br.top)-(box.clientHeight-er.height)/2;
    });
  }else if(!scrollSel)box.scrollTop=keepScroll;
  applyFontPreview(fonts.find(f=>f.id===fontId));
}
$('fontFilter').oninput=()=>drawFonts();
$('fontUp').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{const r=await (await api('/api/upload_font',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f})).json();
    $('fontFilter').value='';await loadFonts(r.id);markOthersStale();queue(0);toast('Font added.')}catch(err){toast(err.message)}
  e.target.value='';
};

// ---- zoom, scroll mode & stage stack
function applyZoom(){
  const st=$('stack'), p=pages[cur]||pages[0];
  if(!p){return}
  if(zoom<=0){
    st.style.width=viewMode==='scroll'?'min(100%, 820px)':'';
    st.style.maxWidth='100%';
    $('btnZoom').textContent='Fit';
  }else{
    st.style.maxWidth='none'; st.style.width=Math.round(p.w*zoom/100)+'px';
    $('btnZoom').textContent=zoom+'%';
  }
}
function setViewMode(vm){
  viewMode=vm;
  $('vScroll').classList.toggle('on',vm==='scroll');$('vScroll').setAttribute('aria-pressed',vm==='scroll');
  $('vSingle').classList.toggle('on',vm==='single');$('vSingle').setAttribute('aria-pressed',vm==='single');
  const st=$('stack');
  st.classList.toggle('scroll',vm==='scroll');
  st.classList.toggle('single',vm==='single');
  applyZoom();
  if(vm==='scroll'&&cur>=0)scrollToSlot(cur,false);
  drawBoxesAll();
}
let slotObserver=null;
function initSlotObserver(){
  if(slotObserver)slotObserver.disconnect();
  if(!('IntersectionObserver' in window))return;
  slotObserver=new IntersectionObserver(entries=>{
    entries.forEach(en=>{
      if(!en.isIntersecting)return;
      const idx=parseInt(en.target.dataset.idx,10);
      if(Number.isFinite(idx))ensureSlotLoaded(idx);
    });
  },{root:$('view'),rootMargin:'2500px 0px'});
}
function ensureSlotLoaded(i){
  const p=pages[i], im=$('pimg-'+i);
  if(!p||!im)return;
  p._loaded=true;
  updateSlotVisual(i);
}
function rebuildStack(){
  const st=$('stack');
  st.innerHTML='';
  if(!pages.length){
    if(slotObserver)slotObserver.disconnect();
    $('empty').style.display='';
    st.style.display='none';
    return;
  }
  $('empty').style.display='none';
  st.style.display='inline-flex';
  initSlotObserver();
  pages.forEach((p,i)=>{
    const slot=document.createElement('div');
    slot.className='page-slot'+(i===cur?' cur':'')+(mode==='cmp'&&i===cur?' cmp':'')+(addBubble&&i===cur?' drawing':'');
    slot.id='slot-'+i;
    slot.dataset.idx=String(i);
    slot.style.aspectRatio=`${p.w} / ${p.h}`;
    slot.innerHTML=`<span class="pg-badge">${i+1} · ${p.name.split('/').pop()}</span><img class="slot-img" id="pimg-${i}" decoding="async" draggable="false" alt="Comic page"><img class="slot-top" id="ptop-${i}" decoding="async" draggable="false" alt=""><div class="cmp-handle" id="phandle-${i}"></div>`;
    const im=slot.querySelector('.slot-img');
    im.onerror=()=>{if(im.dataset.retried)return;im.dataset.retried='1';setTimeout(()=>{const s=im.getAttribute('src');if(s){im.removeAttribute('src');im.src=s}},250)};
    slot.onclick=e=>{
      if(e.target.classList.contains('bx')||addBubble||mode==='cmp')return;
      if(cur!==i)select(i,{scroll:false});
    };
    st.appendChild(slot);
    if(slotObserver)slotObserver.observe(slot);
    if(p._loaded||Math.abs(i-Math.max(0,cur))<=2)ensureSlotLoaded(i);
  });
  applyZoom();
  drawBoxesAll();
}
function updateSlotVisual(i){
  const p=pages[i], im=$('pimg-'+i), top=$('ptop-'+i), h=$('phandle-'+i), slot=$('slot-'+i);
  if(!p||!im||!slot)return;
  slot.classList.toggle('cur',i===cur);
  slot.classList.toggle('cmp',mode==='cmp'&&i===cur);
  slot.classList.toggle('drawing',addBubble&&i===cur);
  if(!p._loaded&&Math.abs(i-Math.max(0,cur))>2&&!p.preview)return;
  p._loaded=true;
  const origUrl='/api/original/'+p.id;
  if(mode==='res'){
    const want=p.preview||origUrl;
    if(im.getAttribute('src')!==want)im.src=want;
    top.style.display='none';h.style.display='none';
  }else if(mode==='cmp'){
    if(im.getAttribute('src')!==origUrl)im.src=origUrl;
    if(i===cur&&p.preview){
      if(top.getAttribute('src')!==p.preview)top.src=p.preview;
      top.style.display='block';h.style.display='block';
      const v=+$('cmpRange').value;
      top.style.clipPath=`inset(0 0 0 ${v}%)`;
      h.style.left=v+'%';
    }else if(p.preview){
      if(im.getAttribute('src')!==p.preview)im.src=p.preview;
      top.style.display='none';h.style.display='none';
    }else{
      top.style.display='none';h.style.display='none';
    }
  }else{
    if(im.getAttribute('src')!==origUrl)im.src=origUrl;
    top.style.display='none';h.style.display='none';
  }
}
function scrollToSlot(i,smooth=true){
  const slot=$('slot-'+i), v=$('view');
  if(!slot||!v)return;
  ignoreScroll=true;
  v.scrollTo({top:Math.max(0,slot.offsetTop-8),behavior:smooth?'smooth':'auto'});
  clearTimeout(v._ig);
  v._ig=setTimeout(()=>{ignoreScroll=false},smooth?450:80);
}
let rafScroll=0;
$('view').addEventListener('scroll',()=>{
  if(viewMode!=='scroll'||ignoreScroll||!pages.length)return;
  if(rafScroll)return;
  rafScroll=requestAnimationFrame(()=>{
    rafScroll=0;
    const v=$('view'), probe=v.scrollTop+Math.min(260,v.clientHeight*0.35);
    let found=cur<0?0:cur;
    for(let i=0;i<pages.length;i++){
      const el=$('slot-'+i);
      if(!el)continue;
      if(el.offsetTop+el.offsetHeight>probe){found=i;break}
      found=i;
    }
    if(found!==cur){
      const old=cur;
      cur=found;
      if(old>=0)updateSlotVisual(old);
      for(let k=Math.max(0,cur-2);k<=Math.min(pages.length-1,cur+2);k++)ensureSlotLoaded(k);
      drawPages();updateNav();drawBlocks();
      const row=$('pages').children[cur];
      if(row)row.scrollIntoView({block:'nearest'});
      clearTimeout(scrollTimer);
      scrollTimer=setTimeout(()=>ensureActiveReady(found),260);
    }
  });
});
async function ensureActiveReady(i){
  const p=pages[i];
  if(!p||!p.scanned||batchRunning)return;
  try{
    if((mode==='res'||mode==='cmp')&&p.preview&&p.stale&&fontId!=null){
      status('Rendering…',true);
      await renderToPreview(p,i);
      status('');
    }
  }catch(err){status('');toast(err.message)}
}
function setZoom(z){ // absolute percent; 0 means Fit width
  zoom=z<=0?0:Math.max(30,Math.min(300,z));
  applyZoom();
}
function zoomStep(d){ // +/- buttons: from Fit, + goes to 115%, − shrinks to 70%
  if(zoom===0)zoom=d>0?115:70;
  else zoom=Math.max(30,Math.min(300,zoom+d));
  applyZoom();
}
function updateNav(){
  $('btnPrev').disabled=cur<=0;
  $('btnNext').disabled=cur<0||cur>=pages.length-1;
  $('navIdx').textContent=pages.length?`of ${pages.length}`:'pages';
  const pn=$('pageNum');
  pn.disabled=!pages.length;pn.max=pages.length;
  if(document.activeElement!==pn)pn.value=pages.length?cur+1:'';
  const pc=$('pageCount');
  pc.style.display=pages.length?'inline-block':'none';
  pc.textContent=pages.length+(pages.length===1?' page':' pages');
}
function stepPage(d){const n=cur+d;if(n>=0&&n<pages.length)select(n)}
function gotoPage(n){
  n=parseInt(n,10);if(!Number.isFinite(n)||!pages.length)return;
  select(Math.max(0,Math.min(pages.length-1,n-1)));
}
$('pageNum').addEventListener('keydown',e=>{if(e.key==='Enter')gotoPage(e.target.value)});
$('pageNum').addEventListener('blur',e=>gotoPage(e.target.value));
// Ctrl+wheel zooms the page instead of scrolling it
$('view').addEventListener('wheel',e=>{
  if(!e.ctrlKey)return;e.preventDefault();zoomStep(e.deltaY<0?15:-15);
},{passive:false});

// ---- pages
const natural=(a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true});
async function addFiles(list){
  const files=[...list].filter(f=>/\.(png|jpe?g|webp|bmp|cbz|zip)$/i.test(f.name)).sort(natural);
  if(!files.length){toast('No supported images or .cbz files found.');return}
  const first=pages.length;
  for(let i=0;i<files.length;i++){
    status(`Loading ${i+1}/${files.length}…`,true);setProgress((i+1)/files.length*100);
    if(/\.(cbz|zip)$/i.test(files[i].name)){
      try{const r=await (await api('/api/open_cbz',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
        r.pages.forEach(pg=>pages.push({...pg,bookName:r.name,blocks:null,scanned:false,manuals:[],deletedIds:[]}));
        if(r.skipped)toast(`${r.skipped} unreadable image(s) skipped in ${files[i].name}`)}catch(err){toast(files[i].name+': '+err.message)}
      continue;
    }
    try{const r=await (await api('/api/open',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
      pages.push({...r,blocks:null,scanned:false,manuals:[],deletedIds:[]})}catch(err){toast(files[i].name+': '+err.message)}
  }
  status('');setProgress(null);rebuildStack();drawPages();updateNav();if(pages.length>first)select(first,{scroll:true});
}
$('pick').onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('pickDir').onchange=e=>{addFiles(e.target.files);e.target.value=''};

// Drag & drop files anywhere (ignore internal DOM drags like sliders/images)
let dragN=0;
const hasFiles=e=>Array.from(e.dataTransfer?.types||[]).includes('Files');
window.addEventListener('dragenter',e=>{if(!hasFiles(e))return;e.preventDefault();if(++dragN===1)$('dropOv').classList.add('on')});
window.addEventListener('dragover',e=>{if(!hasFiles(e))return;e.preventDefault()});
window.addEventListener('dragleave',e=>{if(!hasFiles(e))return;e.preventDefault();if(--dragN<=0){dragN=0;$('dropOv').classList.remove('on')}});
window.addEventListener('drop',e=>{dragN=0;$('dropOv').classList.remove('on');if(!hasFiles(e))return;e.preventDefault();if(e.dataTransfer?.files?.length)addFiles(e.dataTransfer.files)});

// Keyboard shortcuts (page keys work when not typing in a field)
window.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    closeSettings();closeHelp();closePanels();
    if(addBubble)toggleAddBubble(false);
    document.querySelector('.draw-box')?.remove();
    return;
  }
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();saveCurrent();return}
  if((e.ctrlKey||e.metaKey)&&['z','y'].includes(e.key.toLowerCase())){
    const ae=document.activeElement;
    const bubbleTa=ae?.tagName==='TEXTAREA'&&ae.closest&&ae.closest('#blocks');
    if(bubbleTa||!/INPUT|TEXTAREA|SELECT/.test(ae?.tagName||'')){
      e.preventDefault();
      if(e.key.toLowerCase()==='z'&&!e.shiftKey)undoPage();else redoPage();
      return;
    }
  }
  if(/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName||''))return;
  if(e.key==='ArrowLeft'||e.key==='PageUp')stepPage(-1);
  else if(e.key==='ArrowRight'||e.key==='PageDown')stepPage(1);
  else if(e.key==='Home'&&pages.length)select(0);
  else if(e.key==='End'&&pages.length)select(pages.length-1);
  else if(e.key==='+'||e.key==='=')zoomStep(15);
  else if(e.key==='-')zoomStep(-15);
  else if(e.key==='0')setZoom(0);
});

function drawPages(){
  const box=$('pages');box.innerHTML='';
  pages.forEach((p,i)=>{
    const d=document.createElement('div');
    d.className='pg'+(i===cur?' on':'')+(p.scanned?' scanned':'');
    d.title=p.name;
    d.innerHTML=`<img class="thumb" loading="lazy" alt="" src="/api/thumb/${p.id}?w=52"><span class="pg-idx">${i+1}</span><span class="pg-name"></span><span class="pg-dot"></span><button class="pg-x" title="Close this page" aria-label="Close page">×</button>`;
    d.querySelector('.pg-name').textContent=p.name.split('/').pop();
    d.onclick=()=>select(i);
    d.querySelector('.pg-x').onclick=e=>{e.stopPropagation();removePage(i)};
    box.appendChild(d);
  });
}
function normalizePage(p){p.manuals=p.manuals||[];p.deletedIds=p.deletedIds||[];p.deletedBoxes=p.deletedBoxes||[];return p}
function removePage(i){
  const wasCur=i===cur;
  const gone=pages[i];
  pages.splice(i,1);
  if(gone)api('/api/close_page',{method:'POST',body:JSON.stringify({id:gone.id})}).catch(()=>{});
  if(cur>=pages.length)cur=pages.length-1;
  if(!pages.length){
    cur=-1;renderN++;rebuildStack();
    drawBlocks();drawPages();updateNav();return;
  }
  rebuildStack();
  if(wasCur)select(Math.max(0,cur),{scroll:true});else{drawPages();updateNav()}
}
async function clearAll(){
  if(!pages.length)return;
  if(!confirm('Close all pages? Your unsaved text edits will be lost (use Backup edits first to keep them).'))return;
  try{await api('/api/clear_pages',{method:'POST',body:'{}'})}catch(e){}
  pages=[];cur=-1;renderN++;
  rebuildStack();
  drawBlocks();drawPages();updateNav();status('');toast('All pages closed.');
}
let scanAbort=false, scanRunning=false;
async function scanAll(){
  if(scanRunning){scanAbort=true;return}
  if(!pages.length){toast('Open some pages first.');return}
  scanRunning=true;scanAbort=false;
  const btn=$('scanAllBtn'), origTxt=btn.textContent;
  btn.classList.add('danger');btn.textContent='Stop scan';
  let scannedN=0;
  try{
    for(let i=0;i<pages.length;i++){
      if(scanAbort)break;
      setProgress((i+1)/pages.length*100);
      if(pages[i].scanned)continue;
      status(`Scanning ${i+1}/${pages.length}: ${pages[i].name.split('/').pop()}…`,true);
      await ensureScanned(pages[i],i);
      scannedN++;
      drawPages();
      drawBoxesFor(i);
      if(i===cur)drawBlocks();
    }
    status('');
    toast(scanAbort?`Scan stopped (${scannedN} new page(s) scanned).`:`Scan complete (OCR only — click Process Page or Process All to render).`,4500);
  }catch(err){
    status('');toast(err.message);
  }finally{
    scanRunning=false;scanAbort=false;
    btn.classList.remove('danger');btn.textContent=origTxt;
    setTimeout(()=>setProgress(null),300);
  }
}
async function ensureScanned(p,idx,force=false){
  normalizePage(p);
  if(p.scanned&&!force)return;
  const i=idx!=null?idx:pages.indexOf(p);
  status('Scanning text…',true);
  const body=JSON.stringify({...neighborsOf(i),force});
  const r=await (await api('/api/scan/'+p.id,{method:'POST',body})).json();
  p.blocks=r.blocks.map(b=>({...b,enabled:b.auto!==undefined?b.auto:b.flat}));p.scanned=true;
}
async function select(i,{scroll=true}={}){
  if(i<0||i>=pages.length)return;
  ++selectN;
  const old=cur;
  cur=i;
  if(old>=0&&old<pages.length)updateSlotVisual(old);
  for(let k=Math.max(0,i-2);k<=Math.min(pages.length-1,i+2);k++)ensureSlotLoaded(k);
  drawPages();updateNav();
  if(viewMode==='scroll'&&scroll)scrollToSlot(i,true);
  const p=normalizePage(pages[i]);
  drawBlocks();drawBoxesFor(i);
  if(p.scanned&&(mode==='res'||mode==='cmp')&&p.preview&&p.stale)queue(0);
  else status('');
}
async function rescan(){
  if(cur<0)return;
  const i=cur, p=pages[i];
  pushUndo(p);p.scanned=false;p.preview=null;p.stale=true;p.manuals=[];p.deletedIds=[];p.deletedBoxes=[];
  try{await ensureScanned(p,i,true)}catch(err){status('');toast(err.message);return}
  drawPages();drawBlocks();drawBoxesFor(i);queue(0);
}
async function renderToPreview(p,idx){
  if(fontId==null)throw new Error('Pick a font first.');
  const i=idx!=null?idx:pages.indexOf(p);
  const blob=await (await api('/api/render/'+p.id+'?fmt=jpg',{method:'POST',body:payload(p,i)})).blob();
  const old=p.preview;
  p.preview=URL.createObjectURL(blob);p.stale=false;
  if(old)URL.revokeObjectURL(old);
  updateSlotVisual(i);
}
async function processCurrentPage(){
  if(cur<0){toast('Open a page first.');return}
  if(fontId==null){toast('Pick a font first.');return}
  const i=cur, p=pages[i];
  try{
    status('Processing page…',true);
    await ensureScanned(p,i);
    drawPages();drawBlocks();
    await renderToPreview(p,i);
    setMode('res',true);
    status('');toast(`Processed ${p.name.split('/').pop()}`);
  }catch(err){status('');toast(err.message)}
}
async function processAllPages(){
  if(batchRunning){batchAbort=true;return}
  if(!pages.length){toast('Open some pages first.');return}
  if(fontId==null){toast('Pick a font first.');return}
  batchRunning=true;batchAbort=false;
  const btn=$('btnProcAll'), origHtml=btn.innerHTML;
  btn.classList.add('danger');btn.textContent='Stop';
  setProgress(0);
  let done=0;
  try{
    for(let i=0;i<pages.length;i++){
      if(batchAbort)break;
      const p=pages[i];
      status(`Processing ${i+1}/${pages.length}: ${p.name.split('/').pop()}…`,true);
      await ensureScanned(p,i);
      await renderToPreview(p,i);
      done++;
      setProgress(done/pages.length*100);
      drawPages();drawBoxesFor(i);
      if(i===cur)drawBlocks();
    }
    status('');
    toast(batchAbort?`Stopped after ${done}/${pages.length} pages.`:`Processed all ${done} page(s).`,5000);
  }catch(err){
    status('');toast(err.message);
  }finally{
    batchRunning=false;batchAbort=false;
    btn.classList.remove('danger');btn.innerHTML=origHtml;
    setTimeout(()=>setProgress(null),350);
  }
}
function syncSeamEdit(b){
  if(!b||!b.seam_key)return;
  pages.forEach((op,oi)=>{
    if(oi===cur||!op.scanned||!op.blocks)return;
    const match=op.blocks.find(x=>x.seam_key===b.seam_key);
    if(match){
      match.text=b.text;match.enabled=b.enabled;op.stale=true;
      if((mode==='res'||mode==='cmp')&&fontId!=null)renderToPreview(op,oi).catch(()=>{});
    }
  });
}

// ---- undo / redo (per page, bubble text + on/off + drawn/deleted bubbles)
function snapPage(p){
  return JSON.stringify({
    blocks:(p.blocks||[]).map(b=>({id:b.id,box:b.box,text:b.text,enabled:b.enabled,flat:b.flat,auto:b.auto,bg:b.bg,color:b.color})),
    manuals:p.manuals||[],deletedIds:p.deletedIds||[],deletedBoxes:p.deletedBoxes||[]});
}
function pushUndo(p){
  if(!p)return;
  p.undoStack=p.undoStack||[];p.redoStack=p.redoStack||[];
  const s=snapPage(p);
  if(p.undoStack[p.undoStack.length-1]!==s){
    p.undoStack.push(s);if(p.undoStack.length>40)p.undoStack.shift();p.redoStack=[];
  }
  updateUndoBtns();
}
function applySnap(p,s){
  const d=JSON.parse(s);
  p.blocks=d.blocks;p.manuals=d.manuals||[];p.deletedIds=d.deletedIds||[];p.deletedBoxes=d.deletedBoxes||[];
  p.scanned=true;
}
function undoPage(){
  const p=pages[cur];if(!p||!(p.undoStack||[]).length){toast('Nothing to undo on this page.');return}
  p.redoStack=p.redoStack||[];p.redoStack.push(snapPage(p));
  applySnap(p,p.undoStack.pop());drawBlocks();updateUndoBtns();queue(0);toast('Undone.');
}
function redoPage(){
  const p=pages[cur];if(!p||!(p.redoStack||[]).length){toast('Nothing to redo on this page.');return}
  p.undoStack=p.undoStack||[];p.undoStack.push(snapPage(p));
  applySnap(p,p.redoStack.pop());drawBlocks();updateUndoBtns();queue(0);toast('Redone.');
}
function updateUndoBtns(){
  const p=pages[cur];
  const u=$('undoBtn'),r=$('redoBtn');if(!u||!r)return;
  u.disabled=!p||!(p.undoStack||[]).length;
  r.disabled=!p||!(p.redoStack||[]).length;
}

// ---- find & replace bubble text (this page or every open page)
function findReplace(){
  const find=$('frFind').value,repl=$('frRepl').value;
  if(!find){toast('Type the text to find first.');return}
  const scope=$('frScope').value,matchCase=$('frCase').checked;
  const esc=find.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  const re=new RegExp(esc,matchCase?'g':'gi');
  let total=0,changedPages=0,skipped=0;
  const targets=scope==='all'?pages.slice():(cur>=0?[pages[cur]]:[]);
  for(const p of targets){
    if(!p||!p.scanned){skipped++;continue}
    normalizePage(p);
    const planned=[];
    [...(p.blocks||[]),...p.manuals].forEach(b=>{const m=(b.text||'').match(re);if(m)planned.push({b,n:m.length})});
    if(!planned.length)continue;
    pushUndo(p);
    planned.forEach(({b,n})=>{
      b.text=(b.text||'').replace(re,m=>{
        const alpha=m.replace(/[^A-Za-z]/g,'');
        return (!matchCase&&alpha.length>1&&m===m.toUpperCase()&&repl!==repl.toUpperCase())?repl.toUpperCase():repl;
      });
      total+=n;
    });
    changedPages++;
  }
  if(cur>=0){drawBlocks();queue(0)}
  toast(total?`Replaced ${total} occurrence(s) on ${changedPages} page(s). Undo with Ctrl+Z.`
    :'Nothing matched that text.'+(skipped&&scope==='all'?` (${skipped} unscanned page(s) skipped — scan them first.)`:''));
}

// ---- blocks (detected + hand-drawn)
function autoResize(ta){ta.style.height='auto';ta.style.height=Math.max(36,ta.scrollHeight)+'px'}
function allBlocks(p){
  if(!p)return[];
  normalizePage(p);
  p.manuals.forEach(m=>{m.manual=true;m.flat=true});
  return [...(p.blocks||[]),...p.manuals];
}
function wordMeta(t){
  const words=(t||'').trim()? (t||'').trim().split(/\s+/).length:0;
  return `${words} word${words===1?'':'s'} · ${(t||'').length} chars`;
}
function updateBlkCount(){
  const p=pages[cur],bc=$('blkCount');if(!p)return;
  const all=allBlocks(p);
  bc.style.display='inline-block';
  bc.textContent=`${all.filter(b=>b.enabled).length}/${all.length}`;
}
function drawBlocks(){
  updateUndoBtns();
  const box=$('blocks');box.innerHTML='';
  const p=pages[cur], bc=$('blkCount');
  if(!p||!p.blocks){bc.style.display='none';box.innerHTML=p?'<small>Not processed yet. Click <b>Process Page</b> or <b>Process All</b> in the toolbar to scan and retype.</small>':'<small>Open a page to detect and edit speech-bubble text here.</small>';drawBoxes();return}
  normalizePage(p);
  const all=allBlocks(p);
  updateBlkCount();
  if(!all.length){box.innerHTML='<small>No text found on this page. Missed one? Switch to Original + boxes, press Add bubble, and drag a box around it.</small>';drawBoxes();return}
  all.forEach(b=>{
    const d=document.createElement('div');d.className='blk'+(b.enabled?'':' off');d.id='blk'+b.id;
    const tags=[];
    if(b.manual)tags.push('<span class="tag ok">drawn by you</span>');
    else{
      if(b.seam)tags.push('<span class="tag seam">split bubble</span>');
      if(!b.flat)tags.push('<span class="tag">over artwork</span>');
    }
    if(b.enabled&&!(b.text||'').trim())tags.push('<span class="tag bad">empty — will erase the bubble</span>');
    if(b.overflow)tags.push('<span class="tag bad" title="This text is squeezed too small / too tall for its bubble at the current size. Shorten it or reduce Size.">may overflow</span>');
    d.innerHTML=`<header><input type="checkbox" ${b.enabled?'checked':''} aria-label="Retype this bubble"><span class="blk-num">#${b.manual?'✎':b.id+1}</span>${tags.join('')}<span style="margin-left:auto"></span></header><textarea rows="1" aria-label="Bubble text"></textarea><div class="blk-meta"></div>`;
    const head=d.querySelector('header'),cb=d.querySelector('input'),ta=d.querySelector('textarea'),meta=d.querySelector('.blk-meta');
    ta.value=b.text;meta.textContent=wordMeta(b.text);
    const copyBtn=document.createElement('button');copyBtn.className='ghost sm';copyBtn.textContent='Copy';copyBtn.title='Copy this text';
    copyBtn.onclick=e=>{e.stopPropagation();
      const done=()=>toast('Copied.');
      if(navigator.clipboard?.writeText)navigator.clipboard.writeText(b.text).then(done,()=>{ta.select();document.execCommand('copy');done()});
      else{ta.select();document.execCommand('copy');done()}};
    const delBtn=document.createElement('button');delBtn.className='ghost sm';delBtn.textContent='Delete';
    delBtn.title=b.manual?'Remove this drawn bubble':'Restore the original lettering here (bubble will not be retyped)';
    delBtn.onclick=e=>{e.stopPropagation();deleteBlock(b)};
    head.appendChild(copyBtn);head.appendChild(delBtn);
    cb.onchange=()=>{pushUndo(pages[cur]);b.enabled=cb.checked;d.classList.toggle('off',!b.enabled);updateBlkCount();syncSeamEdit(b);drawBoxesFor(cur);queue()};
    ta.addEventListener('focus',()=>pushUndo(pages[cur]));
    ta.oninput=()=>{b.text=ta.value;d.dataset.search=ta.value.toLowerCase();meta.textContent=wordMeta(b.text);autoResize(ta,b);syncSeamEdit(b);queue()};
    ta.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();focusNextBlock(ta)}};
    head.onclick=e=>{if(e.target===cb||e.target===copyBtn||e.target===delBtn)return;jump(b)};
    d.dataset.search=(b.text||'').toLowerCase();
    box.appendChild(d);
    autoResize(ta);
  });
  applyBlkFilter();
  drawBoxes();
}
function focusNextBlock(fromTa){
  const tas=[...document.querySelectorAll('#blocks textarea')];
  const i=tas.indexOf(fromTa),next=tas[i+1]||tas[0];
  if(next){next.focus();next.select()}
}
function deleteBlock(b){
  const p=pages[cur];if(!p)return;
  if(b.manual){
    pushUndo(p);
    p.manuals=p.manuals.filter(m=>m.id!==b.id);
  }else{
    if(!confirm('Restore the original lettering in this bubble? It will no longer be retyped.'))return;
    pushUndo(p);
    p.deletedIds=[...new Set([...p.deletedIds,b.id])];
    p.deletedBoxes=[...p.deletedBoxes,b.box.slice()];
    p.blocks=p.blocks.filter(x=>x.id!==b.id);
  }
  drawBlocks();queue(0);toast(b.manual?'Drawn bubble removed.':'Original lettering restored there.');
}
function applyBlkFilter(){
  const q=($('blkFilter').value||'').trim().toLowerCase();
  document.querySelectorAll('#blocks .blk').forEach(d=>{
    d.style.display=!q||(d.dataset.search||'').includes(q)?'':'none';
  });
}
$('blkFilter').addEventListener('input',applyBlkFilter);
async function checkBubbles(){
  const p=pages[cur];
  if(!p||!p.scanned){toast('Open and scan a page first.');return}
  try{
    status('Checking bubbles…',true);
    const r=await (await api('/api/inspect/'+p.id,{method:'POST',body:payload(p)})).json();
    const byId={};r.blocks.forEach(x=>{byId[x.id]=x});
    allBlocks(p).forEach(b=>{const x=byId[b.id];if(x){b.overflow=x.overflow;b.empty=x.empty}});
    status('');drawBlocks();
    const bad=r.blocks.filter(x=>x.overflow).length,empty=r.blocks.filter(x=>x.empty&&x.enabled).length;
    toast(bad||empty?`${bad} bubble(s) may overflow, ${empty} empty enabled bubble(s).`:'All bubbles fit nicely.');
  }catch(err){status('');toast(err.message)}
}
function toggleAllBlocks(how){
  const p=pages[cur];if(!p||!p.blocks)return;
  normalizePage(p);pushUndo(p);
  [...p.blocks,...p.manuals].forEach(b=>{
    b.enabled=how==='all'?true:how==='flat'?(b.manual?true:b.flat):false;
  });
  drawBlocks();queue(0);
}
function jump(b){
  const p=pages[cur],slot=$('slot-'+cur),im=$('pimg-'+cur),v=$('view');
  if(!p||!slot||!im)return;
  const k=im.clientWidth/p.w;
  ignoreScroll=true;
  v.scrollTo({top:Math.max(0,slot.offsetTop+Math.max(0,b.box[1])*k-120),behavior:'smooth'});
  clearTimeout(v._ig);v._ig=setTimeout(()=>{ignoreScroll=false},450);
  document.querySelectorAll('.blk,.bx').forEach(x=>x.classList.remove('hl'));
  $('blk'+b.id)?.classList.add('hl');
  $(`bx-${cur}-${b.id}`)?.classList.add('hl');
}
function drawBoxesFor(i){
  const slot=$('slot-'+i), p=pages[i];
  if(!slot)return;
  slot.querySelectorAll('.bx').forEach(x=>x.remove());
  if(!p||!p.blocks||mode!=='orig')return;
  allBlocks(p).forEach(b=>{
    const d=document.createElement('div');d.id=`bx-${i}-${b.id}`;
    d.className='bx'+(b.enabled?'':' off')+(b.manual?' manual':'');
    const [x0,y0,x1,y1]=b.box;
    const cy0=Math.max(0,y0), cy1=Math.min(p.h,y1);
    d.style.cssText=`left:${x0/p.w*100}%;top:${cy0/p.h*100}%;width:${(x1-x0)/p.w*100}%;height:${Math.max(1,cy1-cy0)/p.h*100}%`;
    d.title=(b.manual?'Drawn bubble':'#'+(b.id+1))+' – click to toggle';
    d.onclick=e=>{e.stopPropagation();if(addBubble)return;if(cur!==i)select(i,{scroll:false});pushUndo(pages[i]);b.enabled=!b.enabled;syncSeamEdit(b);drawBlocks();queue()};
    slot.appendChild(d);
  });
}
function drawBoxesAll(){pages.forEach((_,i)=>drawBoxesFor(i))}
function drawBoxes(){drawBoxesAll()}

// ---- rendering
function settings(){return{size:+$('size').value,spacing:+$('spacing').value,bold:+$('bold').value,upper:$('upper').checked,color_mode:$('colorMode').value,color:$('color').value}}
function payloadObj(p,idx){
  normalizePage(p);
  const i=idx!=null?idx:pages.indexOf(p);
  return {font_id:fontId,settings:settings(),...neighborsOf(i),
    blocks:(p.blocks||[]).map(b=>({id:b.id,text:b.text,enabled:b.enabled})),
    extra_blocks:p.manuals.map(m=>({id:m.id,box:m.box,text:m.text,enabled:m.enabled})),
    deleted:p.deletedIds};
}
function payload(p,idx){return JSON.stringify(payloadObj(p,idx))}
function queue(ms=220){clearTimeout(timer);timer=setTimeout(render,ms)}
async function render(){
  const i=cur, p=pages[i];if(!p||!p.scanned||fontId==null)return;
  const n=++renderN;status('Rendering…',true);
  try{
    const blob=await (await api('/api/render/'+p.id+'?fmt=jpg',{method:'POST',body:payload(p,i)})).blob();
    if(n!==renderN||pages[cur]!==p)return;
    const old=p.preview;
    p.preview=URL.createObjectURL(blob);p.stale=false;status('');
    if(old)URL.revokeObjectURL(old);
    updateSlotVisual(i);
  }catch(err){status('');toast(err.message)}
}
function applyCompare(){
  if(cur<0)return;
  const v=+$('cmpRange').value,top=$('ptop-'+cur),h=$('phandle-'+cur);
  if(top)top.style.clipPath=`inset(0 0 0 ${v}%)`;
  if(h)h.style.left=v+'%';
}
function setMode(m,keep=false){
  mode=m;
  $('mRes').classList.toggle('on',m==='res');$('mRes').setAttribute('aria-pressed',m==='res');
  $('mCmp').classList.toggle('on',m==='cmp');$('mCmp').setAttribute('aria-pressed',m==='cmp');
  $('mOrig').classList.toggle('on',m==='orig');$('mOrig').setAttribute('aria-pressed',m==='orig');
  $('cmpCtl').classList.toggle('on',m==='cmp');
  if(m!=='orig'&&addBubble)toggleAddBubble(false);
  pages.forEach((_,i)=>updateSlotVisual(i));
  drawBoxesAll();
  if(!keep&&(m==='res'||m==='cmp')&&cur>=0&&pages[cur]&&pages[cur].preview&&pages[cur].stale)queue(0);
}
$('cmpRange').addEventListener('input',applyCompare);
// Dragging on the active page moves the compare divider (Compare mode only, pure GPU mask wipe)
(function(){
  let draggingCmp=false, cmpRaf=0, lastX=0;
  const stack=$('stack');
  stack.addEventListener('pointerdown',e=>{
    if(mode!=='cmp'||addBubble||cur<0||e.button!==0)return;
    const slot=$('slot-'+cur);
    if(!slot||!slot.contains(e.target))return;
    e.preventDefault();
    draggingCmp=true;lastX=e.clientX;
    try{stack.setPointerCapture(e.pointerId)}catch(_){}
    scheduleCmp();
  });
  stack.addEventListener('pointermove',e=>{
    if(!draggingCmp)return;
    e.preventDefault();lastX=e.clientX;scheduleCmp();
  });
  const stopCmp=()=>{draggingCmp=false};
  stack.addEventListener('pointerup',stopCmp);
  stack.addEventListener('pointercancel',stopCmp);
  function scheduleCmp(){
    if(cmpRaf)return;
    cmpRaf=requestAnimationFrame(()=>{
      cmpRaf=0;
      const slot=$('slot-'+cur);if(!slot)return;
      const r=slot.getBoundingClientRect();if(!r.width)return;
      const v=Math.max(2,Math.min(98,(lastX-r.left)/r.width*100));
      $('cmpRange').value=v;applyCompare();
    });
  }
})();
function resetLook(){
  $('size').value=100;$('spacing').value=100;$('bold').value=0;
  $('colorMode').value='auto';$('upper').checked=false;
  $('vSize').textContent='100%';$('vSpacing').textContent='100%';$('vBold').textContent='0';
  markOthersStale();savePrefs();queue(0);
}
['size','spacing','bold'].forEach(k=>$(k).oninput=()=>{
  $('vSize').textContent=$('size').value+'%';$('vSpacing').textContent=$('spacing').value+'%';$('vBold').textContent=$('bold').value;markOthersStale();queue();savePrefs()});
['upper','colorMode','color'].forEach(k=>$(k).oninput=()=>{if(k==='color')$('colorMode').value='custom';markOthersStale();queue();savePrefs()});
$('fmt').onchange=savePrefs;

// ---- drawing a bubble by hand where OCR missed the text
function toggleAddBubble(force){
  addBubble=force===undefined?!addBubble:!!force;
  $('btnAddBubble').setAttribute('aria-pressed',addBubble);
  $('btnAddBubble').classList.toggle('primary',addBubble);
  if(cur>=0)updateSlotVisual(cur);
  if(addBubble){
    if(mode!=='orig')setMode('orig');
    status('Drag a box around the missed bubble on the page (Esc cancels).');
  }else status('');
}
(function(){
  let start=null,boxEl=null,activeSlot=null,activeIdx=-1;
  const stack=$('stack');
  function toImage(e,idx){
    const im=$('pimg-'+idx),p=pages[idx];if(!im||!p)return null;
    const r=im.getBoundingClientRect();if(!r.width)return null;
    return {
      x:Math.max(0,Math.min(p.w,(e.clientX-r.left)/r.width*p.w)),
      y:Math.max(0,Math.min(p.h,(e.clientY-r.top)/r.height*p.h))};
  }
  stack.addEventListener('pointerdown',e=>{
    if(!addBubble||mode!=='orig'||cur<0)return;
    const slot=e.target.closest('.page-slot');
    if(!slot)return;
    const idx=parseInt(slot.id.replace('slot-',''),10);
    if(!Number.isFinite(idx)||!pages[idx])return;
    if(idx!==cur)select(idx,{scroll:false});
    const pt=toImage(e,idx);if(!pt)return;
    e.preventDefault();activeSlot=slot;activeIdx=idx;start={x:e.clientX,y:e.clientY};
    boxEl=document.createElement('div');boxEl.className='draw-box';slot.appendChild(boxEl);
    try{stack.setPointerCapture(e.pointerId)}catch(_){}
  });
  stack.addEventListener('pointermove',e=>{
    if(!start||!boxEl||!activeSlot)return;
    const r=activeSlot.getBoundingClientRect();
    const x=Math.min(start.x,e.clientX)-r.left,y=Math.min(start.y,e.clientY)-r.top;
    const w=Math.abs(e.clientX-start.x),h=Math.abs(e.clientY-start.y);
    boxEl.style.cssText=`left:${x/activeSlot.clientWidth*100}%;top:${y/activeSlot.clientHeight*100}%;width:${w/activeSlot.clientWidth*100}%;height:${h/activeSlot.clientHeight*100}%`;
  });
  stack.addEventListener('pointerup',e=>{
    if(!start||activeIdx<0)return;
    const idx=activeIdx;
    const a=toImage({clientX:start.x,clientY:start.y},idx),b=toImage(e,idx);
    start=null;activeSlot=null;activeIdx=-1;boxEl?.remove();boxEl=null;
    if(!a||!b)return;
    const x0=Math.round(Math.min(a.x,b.x)),x1=Math.round(Math.max(a.x,b.x));
    const y0=Math.round(Math.min(a.y,b.y)),y1=Math.round(Math.max(a.y,b.y));
    if(x1-x0<16||y1-y0<10){toast('That box is too small — drag a bigger box around the whole bubble.');return}
    const p=normalizePage(pages[idx]);
    pushUndo(p);
    const m={id:nextManualId--,box:[x0,y0,x1,y1],text:'',enabled:true,manual:true,flat:true};
    p.manuals.push(m);
    toggleAddBubble(false);
    drawBlocks();queue(0);
    const card=$('blk'+m.id);
    card?.scrollIntoView({block:'center'});
    card?.querySelector('textarea')?.focus();
    toast('Bubble added — type its text on the right.');
  });
})();

// ---- saving & downloading
function downloadBlob(blob,name){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;
  document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}
function cbzPayload(){
  return JSON.stringify({font_id:fontId,settings:settings(),fmt:$('fmt').value,
    pages:pages.map(p=>{
      const o=payloadObj(p);
      return {id:p.id,blocks:p.scanned?o.blocks:[],extra_blocks:o.extra_blocks,deleted:o.deleted};
    })});
}
async function saveOne(p){
  await ensureScanned(p);
  const r=await (await api('/api/save/'+p.id+'?fmt='+$('fmt').value,{method:'POST',body:payload(p)})).json();
  return r.path;
}
async function saveCurrent(){
  if(cur<0){toast('Open a page first.');return}
  try{status('Saving…',true);const path=await saveOne(pages[cur]);status('');toast('Saved: '+path,6000)}catch(err){status('');toast(err.message)}
}
async function downloadCurrent(){
  if(cur<0){toast('Open a page first.');return}
  const p=pages[cur];
  try{
    status('Preparing download…',true);await ensureScanned(p);
    const fmt=$('fmt').value;
    const blob=await (await api('/api/render/'+p.id+'?fmt='+fmt,{method:'POST',body:payload(p)})).blob();
    status('');downloadBlob(blob,safeDownloadStem(p.name)+'_retyped.'+(fmt==='jpg'?'jpg':'png'));
    toast('Download started.');
  }catch(err){status('');toast(err.message)}
}
function safeDownloadStem(name){
  return (name.split('/').pop().replace(/\.[^.]+$/,'')||'page').replace(/[^\w.\- ]/g,'_');
}
async function downloadCbz(){
  if(!pages.length){toast('Open some pages first.');return}
  try{
    status(`Building .cbz (${pages.length} pages)…`,true);setProgressIndet(true);
    const blob=await (await api('/api/save_cbz?download=1',{method:'POST',body:cbzPayload()})).blob();
    setProgressIndet(false);status('');
    const bookPage=pages.find(p=>p.bookName);
    downloadBlob(blob,safeDownloadStem(bookPage?bookPage.bookName:'glyphtoon')+'_retyped.cbz');toast('Download started.');
  }catch(err){setProgressIndet(false);status('');toast(err.message)}
}
async function saveCbz(){
  if(!pages.length){toast('Open some pages first.');return}
  try{
    status(`Building .cbz (${pages.length} pages)…`,true);setProgressIndet(true);
    const r=await (await api('/api/save_cbz',{method:'POST',body:cbzPayload()})).json();
    setProgressIndet(false);status('');toast('Saved: '+r.path,8000)
  }catch(err){setProgressIndet(false);status('');toast(err.message)}
}

// ---- backup / restore of all text edits (small JSON, no images inside)
function exportProject(){
  if(!pages.length){toast('Open some pages first.');return}
  const f=fonts.find(x=>x.id===fontId);
  const data={app:'GlyphToon',version:1,exportedAt:new Date().toISOString(),
    font:f?{name:f.name,style:f.style}:null,settings:settings(),fmt:$('fmt').value,
    pages:pages.map(p=>{
      normalizePage(p);
      return {name:p.name,
        blocks:(p.blocks||[]).map(b=>({box:b.box,text:b.text,enabled:b.enabled})),
        deletedBoxes:(p.deletedBoxes||[]).map(b=>b.slice()),
        manuals:p.manuals.map(m=>({box:m.box,text:m.text,enabled:m.enabled}))};
    })};
  downloadBlob(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),'glyphtoon-edits-backup.json');
  toast('Backup downloaded. Keep it with your comic folder.');
}
function boxMatch(a,b){
  if(!a||!b)return 0;
  const x0=Math.max(a[0],b[0]),y0=Math.max(a[1],b[1]),x1=Math.min(a[2],b[2]),y1=Math.min(a[3],b[3]);
  const inter=Math.max(0,x1-x0)*Math.max(0,y1-y0);
  const areaA=(a[2]-a[0])*(a[3]-a[1]),areaB=(b[2]-b[0])*(b[3]-b[1]);
  return inter/Math.max(1,Math.min(areaA,areaB));
}
async function restoreProject(data){
  if(!data||data.app!=='GlyphToon'||!Array.isArray(data.pages))throw new Error('That is not a GlyphToon edits backup.');
  let matched=0;
  if(data.font){
    const f=fonts.find(x=>x.name===data.font.name&&x.style===data.font.style);
    if(f){fontId=f.id;drawFonts()}
  }
  if(data.settings){
    const s=data.settings;
    if(s.size!=null)$('size').value=s.size; if(s.spacing!=null)$('spacing').value=s.spacing;
    if(s.bold!=null)$('bold').value=s.bold;
    if(s.color_mode)$('colorMode').value=s.color_mode; if(s.color)$('color').value=s.color;
    if('upper' in s)$('upper').checked=!!s.upper;
    $('vSize').textContent=$('size').value+'%';$('vSpacing').textContent=$('spacing').value+'%';$('vBold').textContent=$('bold').value;
  }
  if(data.fmt)$('fmt').value=data.fmt;
  for(let i=0;i<data.pages.length;i++){
    const sp=data.pages[i];
    let idx=pages.findIndex(p=>p.name===sp.name||p.name.split('/').pop()===(sp.name||'').split('/').pop());
    if(idx<0&&pages[i])idx=i;
    if(idx<0)continue;
    const p=normalizePage(pages[idx]);
    status(`Restoring ${idx+1}/${pages.length}…`,true);
    await ensureScanned(p);pushUndo(p);
    p.deletedBoxes=[];
    (sp.blocks||[]).forEach(sb=>{
      let best=null,bestScore=0;
      (p.blocks||[]).forEach(b=>{const sc=boxMatch(sb.box,b.box);if(sc>bestScore){bestScore=sc;best=b}});
      if(best&&bestScore>0.4){best.text=sb.text;best.enabled=sb.enabled!==false}
    });
    (sp.deletedBoxes||[]).forEach(box=>{
      let best=null,bestScore=0;
      (p.blocks||[]).forEach(b=>{const sc=boxMatch(box,b.box);if(sc>bestScore){bestScore=sc;best=b}});
      if(best&&bestScore>0.4&&!p.deletedIds.includes(best.id)){
        p.deletedIds.push(best.id);p.deletedBoxes.push(best.box.slice());
        p.blocks=p.blocks.filter(b=>b.id!==best.id);
      }
    });
    p.manuals=(sp.manuals||[]).map(m=>({id:nextManualId--,box:m.box,text:m.text||'',enabled:m.enabled!==false,manual:true,flat:true}));
    matched++;
  }
  status('');
  if(cur>=0){drawBlocks();queue(0)}
  savePrefs();
  toast(matched?`Restored edits on ${matched} page(s).`:'No matching pages found — open the same pages first, then restore.');
}
$('projUp').onchange=async e=>{
  const f=e.target.files[0];e.target.value='';if(!f)return;
  try{await restoreProject(JSON.parse(await f.text()))}
  catch(err){status('');toast('Restore failed: '+err.message)}
};
async function saveAll(){
  if(!pages.length){toast('Open some pages first.');return}
  let last='';
  try{
    for(let i=0;i<pages.length;i++){status(`Saving ${i+1}/${pages.length}…`,true);setProgress((i+1)/pages.length*100);last=await saveOne(pages[i]);drawPages()}
    setProgress(null);status('');toast(`Saved ${pages.length} pages. Last: ${last}`,7000)
  }catch(err){setProgress(null);status('');toast(err.message)}
}

// ---- settings
let appCfg={},modelStatus={},deviceStatus={},appPaths={};
const DET_SHORT={rapidocr:'RapidOCR',ctd:'CTD',ysgyolo:'YSGYolo'};
const REC_SHORT={rapidocr_v4:'PP-v4',ppocr_v5_en:'EN v5',ppocr_v5_ko:'KO v5',manga_ocr:'MangaOCR',vlm:'VLM'};
function updateOcrPill(){
  const d=DET_SHORT[appCfg.ocr_detector]||'RapidOCR', r=REC_SHORT[appCfg.ocr_recognizer]||'PP-v4';
  const hw=deviceStatus.active_short?` · ${deviceStatus.active_short}`:'';
  $('ocrPillTxt').textContent=`${d} · ${r}${hw}`;
}
async function loadAppSettings(){
  try{
    const r=await (await api('/api/settings')).json();
    appCfg=r.settings||{};modelStatus=r.models||{};deviceStatus=r.device||{};appPaths=r.paths||{};
    if(appCfg.default_fmt&&!loadPrefs().fmt)$('fmt').value=appCfg.default_fmt;
    if(appPaths.output){$('outPath').textContent='Saves go to '+appPaths.output;$('outPath').title=appPaths.output}
    updateOcrPill();
  }catch(e){}
}
async function openOutFolder(){
  try{await api('/api/open_folder',{method:'POST',body:'{}'});toast('Opened the save folder.')}
  catch(err){toast('Could not open folder: '+err.message)}
}
function setSettingsTab(t){
  $('tabOcr').classList.toggle('on',t==='ocr');$('tabGen').classList.toggle('on',t==='gen');
  $('paneOcr').style.display=t==='ocr'?'flex':'none';$('paneGen').style.display=t==='gen'?'flex':'none';
}
function setBadge(el,ok,txt){el.className='badge '+(ok?'ok':'warn');el.textContent=txt}
function refreshSettingsUI(){
  const det=$('sDet').value,rec=$('sRec').value;
  $('boxYsg').style.display=det==='ysgyolo'?'flex':'none';
  $('boxVlm').style.display=rec==='vlm'?'flex':'none';
  const db=$('detBadge'),dh=$('detHint'),dbd=$('btnDlDet');
  dbd.style.display='none';
  if(det==='rapidocr'){setBadge(db,true,'Built-in');dh.textContent='Fast general text line detector bundled with GlyphToon.';}
  else if(det==='ctd'){
    const m=modelStatus.ctd||{};
    setBadge(db,!!m.ready,m.ready?`Ready (${m.size_mb} MB)`:`Not downloaded (${m.size_hint||'~90 MB'})`);
    dbd.style.display=m.ready?'none':'inline-block';
    dh.textContent='Dedicated comic/manhwa text detector. Auto-downloads on first scan if not downloaded now.';
  }else if(det==='ysgyolo'){
    const m=modelStatus.ysgyolo||{};
    setBadge(db,!!m.ready,m.ready?'Model found':'Model missing');
    dh.textContent='Detects speech bubbles while skipping SFX and watermarks. Provide a YOLO .onnx file path.';
  }
  const rb=$('recBadge'),rh=$('recHint'),rbd=$('btnDlRec');
  rbd.style.display='none';
  if(rec==='rapidocr_v4'){setBadge(rb,true,'Built-in');rh.textContent='Bundled PP-OCRv4 recognizer with word-level comic refinement.';}
  else if(rec==='ppocr_v5_en'||rec==='ppocr_v5_ko'){
    const m=modelStatus[rec]||{};
    setBadge(rb,!!m.ready,m.ready?`Ready (${m.size_mb} MB)`:`Not downloaded (${m.size_hint||'~10 MB'})`);
    rbd.style.display=m.ready?'none':'inline-block';
    rh.textContent=rec==='ppocr_v5_en'?'Trained on spaced English text; avoids comic space collapse and U/L errors.':'Korean Hangul recognizer for raw manhwa.';
  }else if(rec==='manga_ocr'){
    const m=modelStatus.manga_ocr||{};
    setBadge(rb,!!m.ready,m.ready?'Installed':'Not installed');
    rh.textContent='Best for vertical Japanese manga. Install inside your venv with: pip install manga-ocr';
  }else if(rec==='vlm'){
    setBadge(rb,true,'API');
    rh.textContent='Sends each detected line crop to a local/remote OpenAI-compatible Vision LLM (e.g. Ollama, LM Studio, PaddleOCR-VL).';
  }
  const dev=$('sDevice').value, devB=$('devBadge'), devH=$('devHint');
  if(dev==='cpu'){
    setBadge(devB,true,'CPU');
    devH.textContent='Forces CPU execution for all local ONNX / Manga-OCR models.';
  }else if(deviceStatus.gpu_available){
    setBadge(devB,true,`GPU (${deviceStatus.gpu_label})`);
    devH.textContent=`Using ${deviceStatus.gpu_provider} for ONNX OCR & detection, with automatic CPU fallback.`;
  }else{
    setBadge(devB,false,'CPU (no GPU provider)');
    devH.textContent='No ONNX GPU provider detected. On Windows, run: pip uninstall onnxruntime -y && pip install onnxruntime-directml (or onnxruntime-gpu for CUDA).';
  }
}
async function openSettings(){
  await loadAppSettings();
  $('sDet').value=appCfg.ocr_detector||'rapidocr';
  $('sRec').value=appCfg.ocr_recognizer||'rapidocr_v4';
  $('sDevice').value=appCfg.ocr_device||'auto';
  $('sWordRefine').checked=appCfg.ocr_word_refine!==false;
  $('sCleanText').checked=appCfg.ocr_clean_text!==false;
  $('sAutocorrect').checked=appCfg.ocr_autocorrect===true;
  $('sMinScore').value=appCfg.ocr_min_score!=null?appCfg.ocr_min_score:0.45;
  $('vMinScore').textContent=(+$('sMinScore').value).toFixed(2);
  $('sYsgPath').value=appCfg.ysgyolo_path||'';
  $('sVlmUrl').value=appCfg.vlm_base_url||'http://127.0.0.1:11434/v1';
  $('sVlmModel').value=appCfg.vlm_model||'qwen2.5vl:7b';
  vlmKeyCleared=false;
  $('sVlmKey').value='';
  $('sVlmKey').placeholder=appCfg.vlm_api_key_set?'Saved (leave blank to keep)':(appCfg.vlm_api_key_env?'Using GLYPHT_VLM_API_KEY env var':'Leave empty for local servers');
  $('btnClearVlmKey').style.display=appCfg.vlm_api_key_set?'':'none';
  $('sStitchSeams').checked=appCfg.stitch_seams!==false;
  $('sDefFmt').value=appCfg.default_fmt||'png';
  $('pathsInfo').innerHTML=`Output: ${appPaths.output||''}<br>Fonts: ${appPaths.fonts||''}<br>Models: ${appPaths.models||''}<br>Settings: ${appPaths.settings||''}`;
  refreshSettingsUI();
  setSettingsTab('ocr');
  lastFocus=document.activeElement;openModalId='settingsModal';
  $('settingsModal').classList.add('open');
  $('sDet').focus();
}
let vlmKeyCleared=false;
function clearVlmKey(){
  vlmKeyCleared=true;
  $('sVlmKey').value='';
  $('sVlmKey').placeholder='Will be cleared on Save';
  $('btnClearVlmKey').style.display='none';
}
function closeSettings(){
  const was=$('settingsModal').classList.contains('open');
  $('settingsModal').classList.remove('open');
  if(was&&openModalId==='settingsModal'){openModalId=null;lastFocus?.focus?.()}
}
async function dlModel(key){
  status(`Downloading ${key}…`,true);
  toast(`Downloading ${key} model…`,6000);
  try{
    const r=await (await api('/api/models/download',{method:'POST',body:JSON.stringify({model:key})})).json();
    modelStatus=r.models||modelStatus;
    refreshSettingsUI();
    status('');toast(`${key} model ready.`);
  }catch(err){status('');toast('Download failed: '+err.message,6000)}
}
async function saveSettings(){
  const body={
    ocr_detector:$('sDet').value,
    ocr_recognizer:$('sRec').value,
    ocr_device:$('sDevice').value,
    ocr_word_refine:$('sWordRefine').checked,
    ocr_clean_text:$('sCleanText').checked,
    ocr_autocorrect:$('sAutocorrect').checked,
    ocr_min_score:+$('sMinScore').value,
    ysgyolo_path:$('sYsgPath').value.trim(),
    vlm_base_url:$('sVlmUrl').value.trim(),
    vlm_model:$('sVlmModel').value.trim(),
    vlm_api_key:$('sVlmKey').value.trim(),
    vlm_api_key_clear:vlmKeyCleared,
    stitch_seams:$('sStitchSeams').checked,
    default_fmt:$('sDefFmt').value,
  };
  try{
    const r=await (await api('/api/settings',{method:'POST',body:JSON.stringify(body)})).json();
    appCfg=r.settings;modelStatus=r.models;deviceStatus=r.device||deviceStatus;$('fmt').value=appCfg.default_fmt||'png';
    updateOcrPill();
    closeSettings();
    if(r.ocr_changed){
      pages.forEach((p,i)=>{p.scanned=false;p.blocks=null;p.preview=null;p.stale=true;updateSlotVisual(i)});
      drawPages();drawBlocks();drawBoxesAll();
      toast('Settings saved. Click Process Page or Process All to scan with the new settings.');
    }else{
      toast('Settings saved.');
    }
  }catch(err){toast(err.message)}
}

applyPrefs();
updateNav();
loadFonts();
loadAppSettings();
</script>
</body></html>
"""
if __name__ == "__main__":
    main()