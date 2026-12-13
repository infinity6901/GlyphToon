"""GlyphToon core inpainting — flat fill, LaMa ONNX neural inpainting, crop cache.

Cleaning strategies (clean_mode per bubble):
  - "flat"      : OpenCV inpainting (fast, best for solid-colour bubbles)
  - "neural"    : LaMa ONNX neural inpainting (best for text over artwork)
  - "auto"      : flat for flat bubbles, neural for non-flat / SFX
  - "floating"  : leave the original pixels, render the new text beside the bubble

Engines (inpaint_engine setting):
  - "opencv"    : OpenCV only
  - "lama_onnx" : LaMa ONNX only (falls back to OpenCV if the model is missing)
  - "auto_hybrid": LaMa when available and the bubble needs it, else OpenCV
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .config import (
    load_app_settings, model_file_path, MODEL_SPECS,
)

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# LaMa model spec (ONNX). Verified against the community ONNX export
# Carve/LaMa-ONNX on Hugging Face (Apache-2.0, created 2024). SHA-256 below
# matches the published `lama.onnx`; the app degrades gracefully to OpenCV
# inpainting when the model is not present.
# ----------------------------------------------------------------------------
if "lama_onnx" not in MODEL_SPECS:
    MODEL_SPECS["lama_onnx"] = {
        "label": "LaMa ONNX neural inpainter",
        "size_hint": "~208 MB",
        "files": {
            "lama_fp32.onnx": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        },
        "sha256": {
            "lama_fp32.onnx": "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        },
    }
if "migan_onnx" not in MODEL_SPECS:
    MODEL_SPECS["migan_onnx"] = {
        "label": "MI-GAN ONNX fast inpainter",
        "size_hint": "~28 MB",
        "files": {
            "migan_pipeline_v2.onnx": "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
        },
        "sha256": {
            "migan_pipeline_v2.onnx": "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        },
    }

# ----------------------------------------------------------------------------
# Inpainting settings keys
# ----------------------------------------------------------------------------
INPAINT_KEYS = {
    "inpaint_engine", "inpaint_clean_mode",
    "inpaint_mask_dilate", "inpaint_feather", "inpaint_crop_pad",
    "inpaint_size", "inpaint_strength", "inpaint_flat_thresh",
    "det_conf_thresh", "det_mask_thresh", "det_include_sfx",
}

DEFAULT_INPAINT_SETTINGS = {
    "inpaint_engine": "auto_hybrid",      # opencv | lama_onnx | auto_hybrid
    "inpaint_clean_mode": "auto",         # auto | flat | neural | floating
    "inpaint_mask_dilate": 5,             # px to dilate the text mask before inpainting
    "inpaint_feather": 3,                 # px feather for the mask edge
    "inpaint_crop_pad": 64,               # px padding around each bubble crop
    "inpaint_size": 512,                  # LaMa fixed input size (letterboxed, not stretched)
    "inpaint_strength": 1.0,              # blend strength for neural result (0..1)
    "inpaint_flat_thresh": 0.85,          # background uniformity threshold for "flat" classification
    "det_conf_thresh": 0.25,              # CTD mask confidence threshold
    "det_mask_thresh": 0.25,              # CTD mask binarisation threshold
    "det_include_sfx": False,             # include sound-effect bubbles in cleaning
}

# ----------------------------------------------------------------------------
# Crop cache: (block_id, crop_hash, mask_hash, settings_key) -> (cleaned RGB
# crop, engine). Only the crop is cached, never a whole page, so a long
# chapter cannot grow memory without bound. Keying on the crop bytes (not
# on id(page)) means entries survive the fresh page copies made while
# cleaning several bubbles, and never collide between different pages.
# ----------------------------------------------------------------------------
_inpaint_cache = {}
_inpaint_cache_lock = threading.RLock()
_MAX_CACHE_ENTRIES = 512
_MAX_CACHE_BYTES = 256 * 1024 * 1024
_lama_last_error = ""


def _cache_key(block_id, crop, mask, settings):
    m = hashlib.sha256()
    m.update(str(block_id).encode())
    m.update(b"|")
    m.update(repr(crop.shape).encode() if crop is not None else b"none")
    m.update(b"|")
    m.update(crop.tobytes() if crop is not None else b"")
    m.update(b"|")
    m.update(mask.tobytes() if mask is not None else b"")
    m.update(b"|")
    m.update(str(settings).encode())
    return m.hexdigest()


def _cache_get(key):
    with _inpaint_cache_lock:
        return _inpaint_cache.get(key)


def _cache_put(key, value):
    with _inpaint_cache_lock:
        _inpaint_cache[key] = value
        total = sum(crop.nbytes for crop, _engine in _inpaint_cache.values())
        while _inpaint_cache and (len(_inpaint_cache) > _MAX_CACHE_ENTRIES or total > _MAX_CACHE_BYTES):
            total -= _inpaint_cache.pop(next(iter(_inpaint_cache)))[0].nbytes


# ----------------------------------------------------------------------------
# Mask helpers
# ----------------------------------------------------------------------------

def dilate_mask(mask, px):
    """Dilate a uint8 mask by `px` pixels (covers outlines, shadows, halos)."""
    if px <= 0 or mask is None:
        return mask
    kernel = np.ones((max(1, px * 2 + 1), max(1, px * 2 + 1)), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def feather_mask(mask, px):
    """Return a float32 alpha mask (0..1) with softened edges."""
    if mask is None:
        return None
    if px <= 0:
        return (mask > 0).astype(np.float32)
    # Distance from each inside pixel to the nearest outside pixel.
    # Pixels deep inside get alpha=1; pixels near the edge get alpha<1;
    # pixels outside get alpha=0.
    dist_inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    alpha = np.zeros_like(mask, np.float32)
    inside = mask > 0
    alpha[inside] = np.clip(dist_inside[inside] / float(px), 0.0, 1.0)
    return alpha


# ----------------------------------------------------------------------------
# LaMa ONNX session
# ----------------------------------------------------------------------------

_lama_sessions = {}
_migan_sessions = {}
_lama_session_lock = threading.Lock()
_inpaint_run_lock = threading.Lock()


def clear_lama_sessions():
    with _lama_session_lock:
        _lama_sessions.clear()
        _migan_sessions.clear()


def _find_lama_model_path():
    for fn in ("lama_fp32.onnx", "lama.onnx"):
        p = model_file_path("lama_onnx", fn)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def _get_lama_session(device_pref=None):
    """Create (cached) ONNX session for LaMa (prefers lama_fp32.onnx, falls back to lama.onnx)."""
    global _lama_last_error
    from .config import load_app_settings
    cfg = load_app_settings()
    pref = (device_pref or cfg.get("ocr_device") or "auto").lower()
    candidates = [
        model_file_path("lama_onnx", fn)
        for fn in LAMA_FILE_PREFERENCE
        if os.path.isfile(model_file_path("lama_onnx", fn)) and os.path.getsize(model_file_path("lama_onnx", fn)) > 0
    ]
    if not candidates:
        return None
    with _lama_session_lock:
        for model_path in candidates:
            key = (model_path, pref)
            if key in _lama_sessions:
                return _lama_sessions[key]
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                if os.path.basename(model_path) == "lama.onnx":
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                ep, _ = _ort_gpu_provider()
                if pref != "cpu" and ep == "DmlExecutionProvider":
                    so.enable_mem_pattern = False
                    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                providers = _ort_providers_for(ep, pref)
                sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
                _lama_sessions[key] = sess
                return sess
            except Exception as exc:
                _lama_last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("LaMa model %s could not be loaded (%s)", os.path.basename(model_path), _lama_last_error)
        return None


def _get_migan_session(device_pref=None):
    """Create (cached) ONNX session for MI-GAN (migan_pipeline_v2.onnx)."""
    from .config import load_app_settings
    cfg = load_app_settings()
    pref = (device_pref or cfg.get("ocr_device") or "auto").lower()
    model_path = model_file_path("migan_onnx", "migan_pipeline_v2.onnx")
    if not os.path.isfile(model_path) or os.path.getsize(model_path) == 0:
        return None
    key = (model_path, pref)
    with _lama_session_lock:
        if key in _migan_sessions:
            return _migan_sessions[key]
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            ep, _ = _ort_gpu_provider()
            if pref != "cpu" and ep == "DmlExecutionProvider":
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = _ort_providers_for(ep, pref)
            sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
            _migan_sessions[key] = sess
            return sess
        except Exception as exc:
            logger.warning("MI-GAN model could not be loaded (%s: %s)", type(exc).__name__, exc)
            return None


# A manga-tuned LaMa export dropped in as models/lama_onnx/lama_manga.onnx wins over the downloaded
# general-purpose one; delete the file to go back. (Check it with scripts/inspect_onnx.py first.)
LAMA_FILE_PREFERENCE = ("lama_manga.onnx", "lama_fp32.onnx", "lama.onnx")
_inpaint_ort_preloaded = False


def _ort_providers_for(ep, pref):
    if pref == "cpu" or not ep:
        return ["CPUExecutionProvider"]
    if ep == "CUDAExecutionProvider":
        return [
            ("CUDAExecutionProvider", {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": "1",
            }),
            "CPUExecutionProvider",
        ]
    return [ep, "CPUExecutionProvider"]


def _ort_gpu_provider():
    global _inpaint_ort_preloaded
    try:
        import onnxruntime as ort
        if not _inpaint_ort_preloaded:
            _inpaint_ort_preloaded = True
            fn = getattr(ort, "preload_dlls", None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        for ep in ("CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider", "CoreMLExecutionProvider"):
            if ep in ort.get_available_providers():
                return ep, ep
    except Exception:
        pass
    return None, None


# ----------------------------------------------------------------------------
# LaMa letterbox inpainting
# ----------------------------------------------------------------------------

def _lama_letterbox_inpaint(image_bgr, mask_uint8, size=512, strength=1.0):
    """Run LaMa ONNX on a (image, mask) pair.

    Letterboxes the crop to a square without stretching, runs inference,
    then un-letterboxes back to the original size. Returns an RGB numpy array
    of the same shape as `image_bgr`.
    """
    sess = _get_lama_session()
    if sess is None:
        return None

    h, w = image_bgr.shape[:2]
    if h == 0 or w == 0:
        return None

    # LaMa expects two separate inputs: the RGB image (0..1) and the mask (0..1),
    # each letterboxed to a square without stretching.
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    msk = (mask_uint8 > 0).astype(np.float32)

    # Letterbox: scale so long side == size, pad short side.
    scale = size / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    msk_resized = cv2.resize(msk, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    top_pad, bot_pad = y0, size - new_h - y0
    left_pad, right_pad = x0, size - new_w - x0
    canvas = cv2.copyMakeBorder(img_resized, top_pad, bot_pad, left_pad, right_pad, cv2.BORDER_REFLECT_101)
    mask_canvas = np.zeros((size, size), np.float32)
    mask_canvas[y0:y0 + new_h, x0:x0 + new_w] = msk_resized

    image_input = canvas.transpose(2, 0, 1)[None].astype(np.float32)  # [1, 3, size, size]
    mask_input = mask_canvas[None, None, ...].astype(np.float32)      # [1, 1, size, size]

    try:
        feed = {}
        for inp in sess.get_inputs():
            name = inp.name.lower()
            if "image" in name:
                feed[inp.name] = image_input
            elif "mask" in name:
                feed[inp.name] = mask_input
        if len(feed) != len(sess.get_inputs()):
            logger.warning("LaMa model inputs (%s) did not match the expected image/mask pair",
                           [i.name for i in sess.get_inputs()])
            return None
        with _inpaint_run_lock:
            out = sess.run(None, feed)[0]
    except Exception as exc:
        # If DirectML/GPU failed on LaMa (e.g. DFT ops), retry once on CPU before giving up
        try:
            cpu_sess = _get_lama_session(device_pref="cpu")
            if cpu_sess is not None and cpu_sess is not sess:
                with _inpaint_run_lock:
                    out = cpu_sess.run(None, feed)[0]
            else:
                raise exc
        except Exception as exc2:
            logger.warning("LaMa inpainting failed (%s: %s); falling back",
                           type(exc2).__name__, exc2)
            return None

    result = out[0].transpose(1, 2, 0)  # [size, size, 3] RGB
    unmasked = mask_canvas < 0.5
    inp_mean = float(canvas[unmasked].mean()) if unmasked.any() else float(canvas.mean())
    out_mean = float(result[unmasked].mean()) if unmasked.any() else float(result.mean())
    if (
        float(np.max(result)) <= 1.5
        and float(np.min(result)) >= -0.1
        and (inp_mean < 1e-6 or out_mean < inp_mean * 16.0)
    ):
        result = result * 255.0
    result = np.clip(result, 0.0, 255.0)
    result = result[y0:y0 + new_h, x0:x0 + new_w]
    result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)
    result_rgb = result.round().astype(np.uint8)

    # Blend with original based on strength: where strength < 1, mix inpainted
    # pixels with original pixels outside the mask.
    if strength < 1.0:
        alpha = (mask_uint8 > 0).astype(np.float32) * strength
        orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result_rgb = (orig_rgb * (1 - alpha[..., None]) + result_rgb * alpha[..., None]).round().astype(np.uint8)

    return result_rgb


def _migan_inpaint(image_bgr, mask_uint8, strength=1.0):
    """Run MI-GAN ONNX (migan_pipeline_v2.onnx) on an (image, mask) pair.

    MI-GAN takes uint8 RGB [1, 3, H, W] and uint8 mask [1, 1, H, W] where
    0 = area to inpaint (hole) and 255 = keep.
    """
    sess = _get_migan_session()
    if sess is None:
        return None
    h, w = image_bgr.shape[:2]
    if h == 0 or w == 0:
        return None
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_input = img_rgb.transpose(2, 0, 1)[None].astype(np.uint8)
    # Invert mask: MI-GAN expects 0 = inpaint, 255 = keep
    msk_inv = np.where(mask_uint8 > 0, np.uint8(0), np.uint8(255))
    msk_input = msk_inv[None, None, ...].astype(np.uint8)
    try:
        feed = {}
        for inp in sess.get_inputs():
            name = inp.name.lower()
            if "image" in name:
                feed[inp.name] = img_input
            elif "mask" in name:
                feed[inp.name] = msk_input
        if len(feed) != len(sess.get_inputs()):
            inps = sess.get_inputs()
            if len(inps) >= 2:
                feed = {inps[0].name: img_input, inps[1].name: msk_input}
            else:
                return None
        with _inpaint_run_lock:
            out = sess.run(None, feed)[0]
    except Exception as exc:
        logger.warning("MI-GAN inpainting failed (%s: %s); falling back to OpenCV cleaning",
                       type(exc).__name__, exc)
        return None
    result_rgb = np.clip(out[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
    if strength < 1.0:
        alpha = (mask_uint8 > 0).astype(np.float32) * strength
        result_rgb = (img_rgb * (1 - alpha[..., None]) + result_rgb * alpha[..., None]).round().astype(np.uint8)
    return result_rgb


# ----------------------------------------------------------------------------
# Per-bubble cleaning
# ----------------------------------------------------------------------------

@dataclass
class CleanResult:
    image_rgb: np.ndarray      # full page RGB with this bubble cleaned
    mask_used: np.ndarray      # the mask that was applied
    engine_used: str           # "opencv" or "lama_onnx"


def clean_bubble(page_bgr, block, clean_mode=None, engine=None, settings=None):
    """Clean one bubble off a page image.

    Returns (cleaned_rgb_image, mask_used, engine_used). The page is not
    modified in place — a new array is returned.
    """
    cfg = settings or load_app_settings()
    engine = engine or cfg.get("inpaint_engine", "auto_hybrid")
    if clean_mode is None:
        clean_mode = getattr(block, "clean_mode", None)
    clean_mode = clean_mode or cfg.get("inpaint_clean_mode", "auto")

    dilate = int(cfg.get("inpaint_mask_dilate", 5))
    if not getattr(block, "flat", True) or getattr(block, "sfx_cat", "dialogue") not in (None, "", "dialogue"):
        dilate = max(dilate + 8, 13)
    feather = int(cfg.get("inpaint_feather", 3))
    pad = int(cfg.get("inpaint_crop_pad", 64))
    size = int(cfg.get("inpaint_size", 512))
    strength = float(cfg.get("inpaint_strength", 1.0))
    # inpaint_flat_thresh is accepted for compatibility; analyze_block()
    # already classified the bubble, so it is not needed here.

    block_flat = getattr(block, "flat", True)

    # Decide cleaning strategy
    if clean_mode == "floating":
        # Floating: no erasure, caller handles text placement beside the
        # bubble. Return RGB like every other path below (the input is BGR).
        return (cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB),
                np.zeros(page_bgr.shape[:2], np.uint8), "opencv")

    if clean_mode == "flat":
        use_neural = False
    elif clean_mode == "neural":
        use_neural = True
    else:  # auto
        use_neural = (engine in ("lama_onnx", "migan_onnx")) or (
            engine == "auto_hybrid" and not block_flat
        )
        if engine == "auto_hybrid" and block_flat:
            use_neural = False

    # Force neural off if neither LaMa nor MI-GAN is available
    # Ask for the preferred model first: `and` stops there, so the other one is never loaded into VRAM.
    if use_neural:
        first, second = _get_lama_session, _get_migan_session
        if engine in ("auto_hybrid", "migan_onnx"):
            first, second = second, first
        if first() is None and second() is None:
            use_neural = False

    # Work on a crop around the bubble
    x0, y0, x1, y1 = block.box
    H, W = page_bgr.shape[:2]
    roi = block.roi
    if not roi or roi == (0, 0, 0, 0):
        roi = block.box
    rx0, ry0, rx1, ry1 = roi
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
    if getattr(block, "strokes", None):  # painted areas may reach far outside the text box
        cx0, cy0 = min(cx0, max(0, rx0 - dilate)), min(cy0, max(0, ry0 - dilate))
        cx1, cy1 = max(cx1, min(W, rx1 + dilate)), max(cy1, min(H, ry1 + dilate))
    crop = page_bgr[cy0:cy1, cx0:cx1].copy()

    # Build mask for this block within the crop (intersect ROI with crop)
    mask = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    if block.mask is not None and block.mask.shape[0] > 0 and block.mask.shape[1] > 0:
        rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)
        bmask = block.mask
        if bmask.shape[:2] != (rh, rw):
            bmask = cv2.resize(bmask, (rw, rh), interpolation=cv2.INTER_NEAREST)
        ix0, iy0 = max(rx0, cx0), max(ry0, cy0)
        ix1, iy1 = min(rx1, cx1), min(ry1, cy1)
        if ix1 > ix0 and iy1 > iy0:
            sub = bmask[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
            mask[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = np.maximum(
                mask[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0], sub
            )

    # Dilate mask to cover outlines/halos, then compute feathered alpha for compositing
    # so pixels outside the mask remain untouched.
    mask_d = dilate_mask(mask, dilate)
    keep = getattr(block, "keep", None)
    if keep is not None and keep.size:  # pixels erased with the mask brush stay untouched
        kc = np.zeros_like(mask)
        ix0, iy0, ix1, iy1 = max(rx0, cx0), max(ry0, cy0), min(rx1, cx1), min(ry1, cy1)
        if ix1 > ix0 and iy1 > iy0 and keep.shape[:2] == (ry1 - ry0, rx1 - rx0):
            kc[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = keep[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
        mask_d[kc > 0] = 0
    alpha = feather_mask(mask_d, feather)
    if alpha is None:
        alpha = (mask_d > 0).astype(np.float32)

    cache_key = _cache_key(block.id, crop, mask_d, {
        "engine": engine, "clean_mode": clean_mode, "dilate": dilate,
        "feather": feather, "pad": pad, "size": size, "strength": strength,
    })
    cached = _cache_get(cache_key)
    if cached is not None:
        cached_crop, engine_used = cached
        if cached_crop.shape == crop.shape[:2] + (3,):
            out_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
            out_rgb[cy0:cy1, cx0:cx1] = cached_crop
            return out_rgb, mask_d, engine_used

    if use_neural:
        prefer_migan = (engine == "migan_onnx") or (
            engine == "auto_hybrid" and _get_migan_session() is not None
        )
        if prefer_migan:
            result_rgb = _migan_inpaint(crop, mask_d, strength=strength)
            engine_used = "migan_onnx"
            if result_rgb is None:
                result_rgb = _lama_letterbox_inpaint(crop, mask_d, size=size, strength=strength)
                engine_used = "lama_onnx" if result_rgb is not None else "opencv"
        else:
            result_rgb = _lama_letterbox_inpaint(crop, mask_d, size=size, strength=strength)
            engine_used = "lama_onnx"
            if result_rgb is None:
                result_rgb = _migan_inpaint(crop, mask_d, strength=strength)
                engine_used = "migan_onnx" if result_rgb is not None else "opencv"
        if result_rgb is None:
            result_rgb = _opencv_inpaint_crop(crop, mask_d)
            engine_used = "opencv"
    else:
        result_rgb = _opencv_inpaint_crop(crop, mask_d)
        engine_used = "opencv"

    # Alpha-composite only inside the feathered mask so unmasked artwork is preserved.
    orig_crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    composited = (orig_crop_rgb * (1.0 - alpha[..., None]) + result_rgb * alpha[..., None]).round().astype(np.uint8)

    # Cache only the cleaned crop, then composite it back onto the page.
    _cache_put(cache_key, (composited.copy(), engine_used))
    out_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
    out_rgb[cy0:cy1, cx0:cx1] = composited
    return out_rgb, mask_d, engine_used


def _opencv_inpaint_crop(crop_bgr, mask_uint8):
    """OpenCV Telea inpainting on a single crop."""
    if mask_uint8 is None or mask_uint8.sum() == 0:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    mask_u8 = (mask_uint8 > 0).astype(np.uint8) * 255
    result = cv2.inpaint(crop_bgr, mask_u8, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------
# Full-page cleaning
# ----------------------------------------------------------------------------

def clean_page(page, edits, extra_blocks=None, deleted_ids=None, settings=None,
               prev_page=None, next_page=None):
    """Clean all enabled blocks on a page, then render text on top.

    Delegates to render.render_page, which already cleans bubbles one by
    one (accumulating each cleaned result), handles floating/SFX/seam
    bubbles, and honours colour settings. Returns a PIL Image.
    """
    from .render import render_page

    cfg = settings or load_app_settings()
    return render_page(page, cfg, edits or {}, extra_blocks, deleted_ids,
                       prev_page=prev_page, next_page=next_page)


def clear_inpaint_cache():
    with _inpaint_cache_lock:
        _inpaint_cache.clear()
