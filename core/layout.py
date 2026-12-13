"""Koharu layout detector (RF-DETR Seg 2XL, ONNX) - boxes for text / onomatopoeia / bubble / panel.

The ONNX file is built once with ``scripts/convert_koharu_layout.py`` and lives at
``models/layout_onnx/koharu_layout.onnx``.  Input is one RGB page squashed to 1920x1920 and
ImageNet-normalised; outputs are 300 queries of ``dets`` (cx, cy, w, h, 0..1), ``labels``
(sigmoid logits, 4 classes + 1 unused) and ``masks`` (480x480, unused here).
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from .config import MODELS_DIR

LAYOUT_FILE = os.path.join(MODELS_DIR, "layout_onnx", "koharu_layout.onnx")
SIZE = 1920
CLASSES = ("text", "onomatopoeia", "bubble", "panel")
# Thresholds recommended by the model card, in CLASSES order.
THRESHOLDS = (0.25, 0.30, 0.50, 0.40)
NUM_SELECT = 160
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_lock = threading.Lock()
_sessions = {}
_dlls_preloaded = False


def is_available() -> bool:
    return os.path.isfile(LAYOUT_FILE)


def clear_layout_session():
    with _lock:
        _sessions.clear()


def _providers_for(device_pref):
    global _dlls_preloaded
    import onnxruntime as ort
    if not _dlls_preloaded:
        _dlls_preloaded = True
        fn = getattr(ort, "preload_dlls", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    if device_pref == "cpu":
        return ["CPUExecutionProvider"], None
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return [
            ("CUDAExecutionProvider", {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": "1",
            }),
            "CPUExecutionProvider",
        ], None
    if "DmlExecutionProvider" in avail:
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ["DmlExecutionProvider", "CPUExecutionProvider"], so
    return ["CPUExecutionProvider"], None


def _get_session(device_pref=None):
    from .config import load_app_settings
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    with _lock:
        if pref not in _sessions:
            if not is_available():
                raise RuntimeError(
                    "Koharu layout detector selected, but models/layout_onnx/koharu_layout.onnx is missing. "
                    "Build it with scripts/convert_koharu_layout.py (see README).")
            import onnxruntime as ort
            providers, so = _providers_for(pref)
            try:
                _sessions[pref] = (
                    ort.InferenceSession(LAYOUT_FILE, sess_options=so, providers=providers)
                    if so is not None
                    else ort.InferenceSession(LAYOUT_FILE, providers=providers)
                )
            except Exception:
                _sessions[pref] = ort.InferenceSession(LAYOUT_FILE, providers=["CPUExecutionProvider"])
        return _sessions[pref]


def decode(dets, labels, width, height, thresholds=THRESHOLDS, num_select=NUM_SELECT):
    """Raw model outputs -> [(x0, y0, x1, y1, class_name, score)] in page pixels, best first.

    One query may yield several classes; each (query, class) pair is judged on its own class threshold.
    """
    probs = 1.0 / (1.0 + np.exp(-np.asarray(labels, np.float64)[:, :len(CLASSES)]))
    flat = np.argsort(-probs, axis=None)[:num_select]
    q, c = np.unravel_index(flat, probs.shape)
    th = np.asarray(thresholds)
    keep = probs[q, c] >= th[c]
    q, c = q[keep], c[keep]
    out = []
    for qi, ci in zip(q, c):
        cx, cy, w, h = (float(v) for v in dets[qi])
        x0 = min(max((cx - w / 2) * width, 0), width)
        y0 = min(max((cy - h / 2) * height, 0), height)
        x1 = min(max((cx + w / 2) * width, 0), width)
        y1 = min(max((cy + h / 2) * height, 0), height)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            out.append((round(x0), round(y0), round(x1), round(y1), CLASSES[ci], float(probs[qi, ci])))
    return out


def _dedupe(items, iou=0.8):
    """The model card warns about double detections: drop same-class near-duplicates."""
    kept = []
    for it in sorted(items, key=lambda t: -t[5]):
        dup = False
        for k in kept:
            if k[4] != it[4]:
                continue
            ix = max(0, min(k[2], it[2]) - max(k[0], it[0]))
            iy = max(0, min(k[3], it[3]) - max(k[1], it[1]))
            inter = ix * iy
            union = (k[2] - k[0]) * (k[3] - k[1]) + (it[2] - it[0]) * (it[3] - it[1]) - inter
            if union > 0 and inter / union >= iou:
                dup = True
                break
        if not dup:
            kept.append(it)
    return kept


def detect_layout(img_bgr, device_pref=None):
    """Run the detector on one BGR page (or tile). Returns decoded, de-duplicated detections."""
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if max(h, w) > SIZE else cv2.INTER_LINEAR
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=interp).astype(np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)
    sess = _get_session(device_pref=device_pref)
    inp_name = sess.get_inputs()[0].name
    try:
        with _lock:
            dets, labels, _masks = sess.run(None, {inp_name: x})
    except Exception:
        cpu_sess = _get_session(device_pref="cpu")
        with _lock:
            dets, labels, _masks = cpu_sess.run(None, {cpu_sess.get_inputs()[0].name: x})
    return _dedupe(decode(dets[0], labels[0], w, h))
