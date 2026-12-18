"""GlyphToon core OCR — RapidOCR, CTD, YSGYolo, Manga-OCR, VLM, tiling, autocorrect, GPU routing."""
import base64
import json
import os
import threading
import re
import urllib.request
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

from . import sfx as sfx_mod
from .config import (
    Block, Line, load_app_settings, model_file_path, is_model_ready,
    find_ysgyolo_model,
)

# ----------------------------------------------------------------------------
# OCR session cache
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


_ort_dlls_preloaded = False


def _preload_ort_dlls():
    global _ort_dlls_preloaded
    if _ort_dlls_preloaded:
        return
    _ort_dlls_preloaded = True
    try:
        import onnxruntime as ort
        fn = getattr(ort, "preload_dlls", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def _ort_available_providers():
    try:
        _preload_ort_dlls()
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
    cfg = cfg or __import__("core.config", fromlist=["load_app_settings"]).load_app_settings()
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
            so = ort.SessionOptions()
            if ep == "DmlExecutionProvider":
                # DirectML requires mem_pattern disabled and sequential execution to avoid native crashes
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return ort.InferenceSession(model_path, sess_options=so, providers=[ep, "CPUExecutionProvider"])
        except Exception:
            pass
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def get_ocr(recognizer="rapidocr_v4", device_pref=None):
    """Return a cached RapidOCR instance for the given recognizer key and device."""
    from .config import load_app_settings
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    ep, _ = _ort_gpu_provider()
    use_cuda = pref != "cpu" and ep == "CUDAExecutionProvider"
    use_dml = pref != "cpu" and ep == "DmlExecutionProvider"
    dev_tag = "cuda" if use_cuda else ("dml" if use_dml else "cpu")
    with _ocr_lock:
        kw = {}
        if use_cuda:
            kw.update(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
        else:
            # DirectML crashes natively inside rapidocr_onnxruntime on dynamic-width OCR crops;
            # explicitly disable DML for RapidOCR sessions (CTD / inpaint still use DirectML safely).
            kw.update(det_use_dml=False, cls_use_dml=False, rec_use_dml=False)

        if recognizer in ("ppocr_v5_en", "ppocr_v5_ko"):
            if not is_model_ready(recognizer):
                from .config import download_model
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
    from .config import load_app_settings, is_model_ready, download_model, model_file_path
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
    from .config import load_app_settings
    pref = (device_pref or load_app_settings().get("ocr_device") or "auto").lower()
    with _ocr_lock:
        key = ("ysgyolo", model_path, pref)
        if key not in _ocr_cache:
            _ocr_cache[key] = _make_ort_session(model_path, pref)
        return _ocr_cache[key]


def _get_manga_ocr(device_pref=None):
    from .config import load_app_settings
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


def _split_multiline_boxes(crop, box):
    """If a detected box contains multiple stacked horizontal text lines, split it
    into individual single-line boxes using row ink projection so single-line
    recognizers (PP-OCRv4/v5) do not garble or drop lines."""
    x0, y0, x1, y1 = box
    bh, bw = y1 - y0, x1 - x0
    if bh < 34 or bw < 16:
        return [box]
    sub = crop[y0:y1, x0:x1]
    if sub.size == 0:
        return [box]
    # Estimate local background from border pixels of the crop
    edge = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]], axis=0)
    bg = np.median(edge.astype(np.int16), axis=0)
    diff = np.abs(sub.astype(np.int16) - bg).max(axis=2)
    row_ink = (diff > 42).sum(axis=1)
    # A row is "ink" if it has at least 2px (or 1.5% of width) differing from bg
    min_row_px = max(2, int(bw * 0.015))
    has_ink = row_ink >= min_row_px
    # Find contiguous vertical ink bands
    bands = []
    in_band = False
    start = 0
    for r, v in enumerate(has_ink):
        if v and not in_band:
            start = r
            in_band = True
        elif not v and in_band:
            if r - start >= 6:
                bands.append([start, r])
            in_band = False
    if in_band and bh - start >= 6:
        bands.append([start, bh])
    if len(bands) <= 1:
        return [box]
    # Merge tiny vertical gaps (e.g. Hangul jamo or accents separated by 1-3 px)
    merged = [bands[0]]
    for b0, b1 in bands[1:]:
        prev_h = merged[-1][1] - merged[-1][0]
        gap = b0 - merged[-1][1]
        if gap <= max(3, int(0.14 * min(prev_h, b1 - b0))):
            merged[-1][1] = b1
        else:
            merged.append([b0, b1])
    if len(merged) <= 1:
        return [box]
    out = []
    H, W = crop.shape[:2]
    for b0, b1 in merged:
        lh = b1 - b0
        if lh < 8:
            continue
        py = max(2, min(8, int(0.15 * lh)))
        ny0 = max(0, y0 + b0 - py)
        ny1 = min(H, y0 + b1 + py)
        # Tighten horizontal bounds to the ink in this line
        line_diff = diff[b0:b1]
        col_ink = np.where((line_diff > 42).any(axis=0))[0]
        if len(col_ink) >= 4:
            px = max(3, min(12, int(0.22 * lh)))
            nx0 = max(0, x0 + int(col_ink[0]) - px)
            nx1 = min(W, x0 + int(col_ink[-1]) + 1 + px)
        else:
            nx0, nx1 = x0, x1
        if nx1 - nx0 >= 10 and ny1 - ny0 >= 8:
            out.append((nx0, ny0, nx1, ny1))
    return out if len(out) >= 2 else [box]


def _is_noise_text(text):
    """Filter out single-punctuation / line-art false positives (e.g. '-', '.', '|')
    while preserving real comic punctuation bubbles like '?!', '!!', '...'."""
    t = str(text or "").strip()
    if not t:
        return True
    # Keep if it has any letter, digit, Hangul, Kana, or CJK character
    for ch in t:
        if ch.isalnum():
            return False
    # Pure punctuation: keep only expressive multi-char comic punctuation
    if len(t) >= 2 and all(ch in "!?…." for ch in t):
        return False
    return True


def _ctd_detect_boxes(crop, cfg=None):
    """Run Comic-Text-Detector ONNX on a crop and return [(x0, y0, x1, y1), ...] text line boxes."""
    cfg = cfg or load_app_settings()
    conf_thresh = float(cfg.get("det_conf_thresh", 0.25))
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
    mask = (prob > conf_thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 6 or h < 5:
            continue
        pad_y = max(2, min(14, int(0.18 * h)))
        pad_x = max(3, min(18, int(0.25 * h)))
        x0 = max(0, int((x - pad_x) / scale))
        y0 = max(0, int((y - pad_y) / scale))
        x1 = min(W, int((x + w + pad_x) / scale))
        y1 = min(H, int((y + h + pad_y) / scale))
        if x1 - x0 < 12 or y1 - y0 < 10:
            continue
        boxes.extend(_split_multiline_boxes(crop, (x0, y0, x1, y1)))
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
    res = recognize_line(ocr, crop)
    return res if res is not None else ("", 0.0)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, union)


def _tiles(H, W):
    """(y_start, y_end, lo, hi) windows over the page; tall webtoon strips are cut into overlapping tiles.
    Boxes that touch a tile's inner edge (outside lo..hi) belong to the neighbouring tile."""
    TILE, OVL = min(1400, max(1000, int(W * 1.5))), 360
    if H <= TILE + OVL:
        return [(0, H, -1e9, 1e9)]
    out, y = [], 0
    while True:
        y1 = min(H, y + TILE)
        out.append((y, y1, -1e9 if y == 0 else y + 4, 1e9 if y1 == H else y1 - 4))
        if y1 == H:
            return out
        y += TILE - OVL


def _overlap_of_smaller(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / max(1, smaller)


def _join_cut_boxes(cut, accepted):
    """Boxes (x0, y0, x1, y1, kind) clipped by a tile edge. Drop those another tile saw whole; join the
    rest (the pieces of one box taller than the tile overlap) into their union."""
    pieces = []
    for c in cut:
        area = max(1, (c[2] - c[0]) * (c[3] - c[1]))
        covered = any(
            (len(a) < 5 or a[4] == c[4])
            and max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1])) >= 0.6 * area
            for a in accepted)
        if not covered:
            pieces.append(c)
    merged = True
    while merged:
        merged = False
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                a, b = pieces[i], pieces[j]
                if a[4] == b[4] and _overlap_of_smaller(a, b) >= 0.5:
                    pieces[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4])
                    del pieces[j]
                    merged = True
                    break
            if merged:
                break
    return pieces


def detect_boxes(img, cfg=None, bubble_hulls_out=None):
    """Stage 1 - DETECT: find where the text is, without reading it.
    Returns [(x0, y0, x1, y1, kind)] in page coordinates; kind is 'line' (one text line) or 'bubble'
    (a whole bubble that holds several lines, from the YSGYolo detector)."""
    cfg = cfg or load_app_settings()
    det_mode = cfg.get("ocr_detector", "rapidocr")
    rec_mode = cfg.get("ocr_recognizer", "rapidocr_v4")
    use_rapid_rec = rec_mode in ("rapidocr_v4", "ppocr_v5_en", "ppocr_v5_ko")
    H, W = img.shape[:2]
    boxes = []
    cut_boxes, cut_hulls = [], []  # touching a tile's inner edge: maybe only part of the text

    def add(x0, y0, x1, y1, kind, lo, hi):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        if x1 - x0 < 10 or y1 - y0 < 8:
            return
        if y0 < lo or y1 > hi:
            cut_boxes.append((x0, y0, x1, y1, kind))
            return
        for ex in boxes:  # the same text seen from two overlapping tiles
            if ex[4] == kind and _iou(ex, (x0, y0, x1, y1)) >= 0.45:
                return
        boxes.append((x0, y0, x1, y1, kind))

    for ys, ye, lo, hi in _tiles(H, W):
        crop = img[ys:ye]
        ch, cw = crop.shape[:2]
        if det_mode == "ctd":
            for bx0, by0, bx1, by1 in _ctd_detect_boxes(crop, cfg):
                add(bx0, by0 + ys, bx1, by1 + ys, "line", lo, hi)
        elif det_mode == "koharu":
            from .layout import detect_layout
            kind = "bubble" if use_rapid_rec else "line"
            for bx0, by0, bx1, by1, cls, _score in detect_layout(crop, device_pref=cfg.get("ocr_device")):
                if cls == "text":
                    add(bx0, by0 + ys, bx1, by1 + ys, kind, lo, hi)
                elif cls == "onomatopoeia":
                    add(bx0, by0 + ys, bx1, by1 + ys, "sfx", lo, hi)
                elif cls == "bubble" and bubble_hulls_out is not None:
                    hb = (int(bx0), int(by0 + ys), int(bx1), int(by1 + ys))
                    if hb[2] - hb[0] >= 16 and hb[3] - hb[1] >= 16:
                        if hb[1] < lo or hb[3] > hi:
                            cut_hulls.append(hb + ("hull",))
                        elif not any(_iou(ex, hb) >= 0.45 for ex in bubble_hulls_out):
                            bubble_hulls_out.append(hb)
        elif det_mode == "ysgyolo":
            model_path = find_ysgyolo_model(cfg)
            if not model_path:
                raise RuntimeError("YSGYolo detector selected, but no .onnx model is configured in Settings.")
            kind = "bubble" if use_rapid_rec else "line"
            for bx0, by0, bx1, by1 in _ysgyolo_detect_bubbles(crop, model_path):
                add(bx0, by0 + ys, bx1, by1 + ys, kind, lo, hi)
        else:  # RapidOCR's own text detector (recognition switched off)
            rapid = get_ocr(rec_mode if use_rapid_rec else "rapidocr_v4")
            # Call the detector directly: 1.2.x ignores use_rec=False, and the attribute was renamed in 1.3+
            det = getattr(rapid, "text_detector", None) or rapid.text_det
            res, _ = det(crop)
            for poly in res if res is not None else []:
                pts = np.array(poly, dtype=np.float32)
                x0, y0 = int(max(0, pts[:, 0].min())), int(max(0, pts[:, 1].min()))
                x1, y1 = int(min(cw, pts[:, 0].max())), int(min(ch, pts[:, 1].max()))
                add(x0, y0 + ys, x1, y1 + ys, "line", lo, hi)
    boxes.extend(_join_cut_boxes(cut_boxes, boxes))
    if bubble_hulls_out is not None:
        bubble_hulls_out.extend(h[:4] for h in _join_cut_boxes(cut_hulls, bubble_hulls_out))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def _enclosing_bubble(box, bubble_hulls):
    """Return the smallest speech-bubble hull containing >=60% of `box`, else None."""
    if not bubble_hulls:
        return None
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    best = None
    best_area = None
    for hb in bubble_hulls:
        ix = max(0, min(x1, hb[2]) - max(x0, hb[0]))
        iy = max(0, min(y1, hb[3]) - max(y0, hb[1]))
        if (ix * iy) / area >= 0.60:
            ha = (hb[2] - hb[0]) * (hb[3] - hb[1])
            if best_area is None or ha < best_area:
                best = hb
                best_area = ha
    return best


def recognize_boxes(img, boxes, cfg=None, bubble_hulls=None):
    """Stage 2 - SCAN (OCR): read the text inside already-detected boxes. Returns [Line]."""
    cfg = cfg or load_app_settings()
    rec_mode = cfg.get("ocr_recognizer", "rapidocr_v4")
    min_score = float(cfg.get("ocr_min_score", 0.45))
    sfx_min_score = min(min_score, 0.20)
    use_rapid_rec = rec_mode in ("rapidocr_v4", "ppocr_v5_en", "ppocr_v5_ko")
    rapid_ocr = get_ocr(rec_mode if use_rapid_rec else "rapidocr_v4")
    H, W = img.shape[:2]
    lines = []

    def add_line(x0, y0, x1, y1, text, score, is_sfx=False):
        text = str(text).strip()
        thresh = sfx_min_score if is_sfx else min_score
        if not text or score < thresh or _is_noise_text(text):
            return
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        if x1 - x0 < 10 or y1 - y0 < 8:
            return
        bbox = None if is_sfx else _enclosing_bubble((x0, y0, x1, y1), bubble_hulls)
        for idx, ex in enumerate(lines):  # same line read twice (e.g. a bubble box and a line box)
            if _iou(ex.box, (x0, y0, x1, y1)) >= 0.45:
                if float(score) > ex.score or (is_sfx and not ex.is_sfx):
                    lines[idx] = Line((x0, y0, x1, y1), text, float(score), is_sfx=is_sfx or ex.is_sfx, bubble_box=bbox or ex.bubble_box)
                return
        lines.append(Line((x0, y0, x1, y1), text, float(score), is_sfx=is_sfx, bubble_box=bbox))

    for x0, y0, x1, y1, kind in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        sub = img[y0:y1, x0:x1]
        if sub.size == 0:
            continue
        if kind == "sfx":
            # SFX / onomatopoeia box from layout detector: try direct crop rec (or split), then RapidOCR fallback
            sub_boxes = _split_multiline_boxes(img, (x0, y0, x1, y1)) if use_rapid_rec else [(x0, y0, x1, y1)]
            texts, scores = [], []
            for bx0, by0, bx1, by1 in sub_boxes:
                scrop = img[by0:by1, bx0:bx1]
                if scrop.size == 0:
                    continue
                t, s = _recognize_box_crop(scrop, cfg, rapid_ocr)
                t = str(t or "").strip()
                if t and float(s) >= sfx_min_score:
                    texts.append(t)
                    scores.append(float(s))
            if not texts and use_rapid_rec:
                res, _ = rapid_ocr(sub)
                for _poly, t, s in res or []:
                    t = str(t or "").strip()
                    if t and float(s) >= sfx_min_score:
                        texts.append(t)
                        scores.append(float(s))
            if texts:
                add_line(x0, y0, x1, y1, " ".join(texts), sum(scores) / len(scores), is_sfx=True)
            continue
        if kind == "bubble" and use_rapid_rec:  # several lines inside: let RapidOCR split and read them
            res, _ = rapid_ocr(sub)
            for poly, text, score in res or []:
                pts = np.array(poly, dtype=np.float32)
                lx0, ly0 = pts.min(0)
                lx1, ly1 = pts.max(0)
                add_line(x0 + lx0, y0 + ly0, x0 + lx1, y0 + ly1, text, float(score))
            continue
        # one line: a little context around the box helps the recognizer on tight detections
        px, py = 2, 2
        padded = img[max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)]
        text, score = _recognize_box_crop(padded, cfg, rapid_ocr)
        add_line(x0, y0, x1, y1, text, score)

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
    lines.sort(key=lambda l: (l.box[1], l.box[0]))
    return lines


def detect_lines(img, cfg=None):
    """Detect + read in one go (what scan_page does when no separate Detect step was run)."""
    cfg = cfg or load_app_settings()
    return recognize_boxes(img, detect_boxes(img, cfg), cfg)


def ocr_region(img, box, cfg=None):
    """Run the configured OCR recognizer on a user-drawn box (supports multi-line)."""
    cfg = cfg or load_app_settings()
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
    y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
    if x1 - x0 < 8 or y1 - y0 < 6:
        return "", 0.0
    rec_mode = cfg.get("ocr_recognizer", "rapidocr_v4")
    use_rapid_rec = rec_mode in ("rapidocr_v4", "ppocr_v5_en", "ppocr_v5_ko")
    with _ocr_lock:
        rapid_ocr = get_ocr(rec_mode) if use_rapid_rec else None
        sub_boxes = _split_multiline_boxes(img, (x0, y0, x1, y1)) if use_rapid_rec else [(x0, y0, x1, y1)]
        texts, scores = [], []
        for bx0, by0, bx1, by1 in sub_boxes:
            sub = img[by0:by1, bx0:bx1]
            if sub.size == 0:
                continue
            txt, sc = _recognize_box_crop(sub, cfg, rapid_ocr)
            txt = str(txt or "").strip()
            if txt:
                texts.append(txt)
                scores.append(float(sc))
        # Fallback: if splitting produced nothing, try full RapidOCR det+rec on the crop
        if not texts and use_rapid_rec and rapid_ocr is not None:
            res, _ = rapid_ocr(img[y0:y1, x0:x1])
            for _poly, txt, sc in res or []:
                txt = str(txt or "").strip()
                if txt:
                    texts.append(txt)
                    scores.append(float(sc))
    joined = " ".join(texts).strip()
    if joined and cfg.get("ocr_clean_text", True) and rec_mode not in ("ppocr_v5_ko", "manga_ocr"):
        joined = clean_ocr_text(joined)
    if joined and cfg.get("ocr_autocorrect", False) and rec_mode not in ("ppocr_v5_ko", "manga_ocr"):
        joined = autocorrect_english(joined)
    avg_sc = sum(scores) / len(scores) if scores else 0.0
    return joined, avg_sc


# ----------------------------------------------------------------------------
# OCR text cleanup (fallback word list, comic-font fixes)
# ----------------------------------------------------------------------------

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
eager eagle earn ease easily east easy eat echo effect effort egg eight
either elbow elder elect elegant element elephant elevator elite else embarrass
embrace emerge emotion employ empty enable encounter enemy engine enjoy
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
sky slave sleep slice slide slight slim slip slope slow smart smell smoke smooth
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
table tackle tail tale talent talk tank tape target taste tattoo taxi teach team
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


def recognize_line(ocr, crop):
    """Recognize one detected text line. Returns (text, score) or None.
    rapidocr_onnxruntime 1.2.x ignores use_det=False, so its recognizer is called directly."""
    for attr in ("text_recognizer", "text_rec"):
        rec = getattr(ocr, attr, None)
        if rec is None:
            continue
        try:
            r, _ = rec([crop])
            if r and r[0]:
                return str(r[0][0]), float(r[0][1])
        except Exception:
            pass
    return recognize_crop(ocr, crop)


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
            if getattr(lines[i], "is_sfx", False) != getattr(lines[j], "is_sfx", False):
                continue
            bi, bj = getattr(lines[i], "bubble_box", None), getattr(lines[j], "bubble_box", None)
            if bi is not None and bj is not None and bi != bj:
                continue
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
    out = []
    for i, b in enumerate(blocks):
        glines = b[5]
        is_sfx_blk = any(getattr(l, "is_sfx", False) for l in glines)
        bbox = next((getattr(l, "bubble_box", None) for l in glines if getattr(l, "bubble_box", None)), None)
        sfx_cat = "dialogue"
        if is_sfx_blk:
            sfx_cat = sfx_mod.classify_sfx(b[3])
            if sfx_cat == "dialogue":
                sfx_cat = "impact"  # detector explicitly classified as onomatopoeia/SFX
        out.append(Block(id=i, box=b[2], text=b[3], line_h=b[4], lines=glines, sfx_cat=sfx_cat, bubble_box=bbox))
    return out


def analyze_block(img, blk):
    """Work out the background, text colour, free space and erase mask for a block."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = blk.box
    cfg = load_app_settings()
    flat_thresh = float(cfg.get("inpaint_flat_thresh", 0.85))
    lh = blk.line_h
    pad = int(max(8, min(22, 0.4 * lh)))
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(W, x1 + pad), min(H, y1 + pad)
    roi = img[Y0:Y1, X0:X1]
    rh, rw = roi.shape[:2]

    # Mask of the OCR line boxes (a little larger than the boxes).
    tm = np.zeros((rh, rw), np.uint8)
    for l in blk.lines:
        a, b, c, d = l.box
        cv2.rectangle(tm, (a - X0 - 6, b - Y0 - 6), (c - X0 + 6, d - Y0 + 6), 255, -1)
    if not blk.lines:
        cv2.rectangle(tm, (x0 - X0 - 6, y0 - Y0 - 6), (x1 - X0 + 6, y1 - Y0 + 6), 255, -1)

    # Sample a tight ring right around the text (avoids spilling past spiky bubble borders)
    ring_pad = max(5, min(12, int(0.25 * lh)))
    near = cv2.dilate(tm, np.ones((ring_pad * 2 + 1, ring_pad * 2 + 1), np.uint8), iterations=1)
    ring = roi[(near > 0) & (tm == 0)]
    if len(ring) < 40:
        ring = roi[tm == 0]
    if len(ring) < 40:
        blk.flat = False
        ring = roi.reshape(-1, 3)
    bg = np.median(ring, axis=0)
    d_ring = np.abs(ring.astype(np.int16) - bg).max(axis=1)
    ring_span = float((np.percentile(ring, 95, axis=0) - np.percentile(ring, 5, axis=0)).max()) if len(ring) >= 40 else 999.0
    # Require tight uniformity AND low p95-p05 span (<14) so smooth gradient bubbles
    # are cleaned with neural inpainting instead of flat-fill blotches.
    blk.flat = (
        len(ring) >= 40
        and bool((d_ring < 16).mean() >= flat_thresh)
        and ring_span < 14.0
    )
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
    if getattr(blk, "sfx_cat", "dialogue") != "dialogue":
        blk.flat = False
    if getattr(blk, "bubble_box", None):
        bx0, by0, bx1, by1 = blk.bubble_box
        inset_x = max(6, int(0.08 * (bx1 - bx0)))
        inset_y = max(6, int(0.08 * (by1 - by0)))
        ibx0, iby0 = min(x0, bx0 + inset_x), min(y0, by0 + inset_y)
        ibx1, iby1 = max(x1, bx1 - inset_x), max(y1, by1 - inset_y)
        if ibx1 > ibx0 and iby1 > iby0:
            avail = (
                max(ibx0, min(avail[0], x0)),
                max(iby0, min(avail[1], y0)),
                min(ibx1, max(avail[2], x1)),
                min(iby1, max(avail[3], y1)),
            )
            # If color-component avail didn't expand (e.g. gradient/textured bubble), use the bubble interior
            if avail == (x0, y0, x1, y1):
                avail = (ibx0, iby0, ibx1, iby1)
    blk.avail = avail


# ----------------------------------------------------------------------------
# Page locks + seam stitching
# ----------------------------------------------------------------------------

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
    def moved(box):
        return None if box is None else (box[0], box[1] + dy, box[2], box[3] + dy)

    return replace(
        b,
        box=moved(b.box),
        lines=[replace(l, box=moved(l.box), bubble_box=moved(l.bubble_box)) for l in b.lines],
        avail=moved(b.avail),
        roi=moved(b.roi),
        bubble_box=moved(b.bubble_box),
        strokes=[],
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
            if page.det_boxes is None or force:  # no separate Detect step was run (or a re-scan was asked for)
                hulls = []
                page.det_boxes = detect_boxes(page.bgr, bubble_hulls_out=hulls)
                page.bubble_hulls = hulls
            lines = recognize_boxes(page.bgr, page.det_boxes, bubble_hulls=page.bubble_hulls)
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

        sfx_mod.sync_blocks_sfx(blocks)
        for b in blocks:
            if b.sfx_cat != sfx_mod.DEFAULT_SFX_CAT:  # sound effects follow the "include SFX" setting
                b.auto = bool(cfg.get("det_include_sfx"))

        page.blocks = blocks
        page.seam_neighbors = neighbors
        page.manual.clear()
        page.erase_cache.clear()


def detect_page(page, force=False):
    """Stage 1 on a page: find the text boxes and keep them, so Scan can read them without detecting again.
    Re-running with force=True replaces the boxes (and invalidates any earlier scan)."""
    with _lock_for_page(page.id):
        if page.det_boxes is not None and not force:
            return page.det_boxes
        with _ocr_lock:
            hulls = []
            page.det_boxes = detect_boxes(page.bgr, bubble_hulls_out=hulls)
            page.bubble_hulls = hulls
        if force:
            page.blocks = None
            page.manual.clear()
            page.erase_cache.clear()
        return page.det_boxes
