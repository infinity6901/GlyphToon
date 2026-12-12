"""Manual mask brush: paint extra pixels into, or erase pixels from, one bubble's cleaning mask.

The detector's mask stays untouched in ``block.base_mask``. What the person paints is kept as a short
list of strokes and replayed on top of it, so undo and "reset to auto" are exact, and a stroke costs a
few hundred bytes however long the page is. ``block.mask`` / ``block.roi`` always hold the combined
result, so the flat-fill and neural cleaners and every cache keyed on the mask pick it up unchanged.
Pixels that were erased with the brush are also kept in ``block.keep``: the cleaners dilate the mask
to cover outline halos, and ``keep`` stops that dilation from growing back over what was erased.
"""
from __future__ import annotations

import base64
import math

import cv2
import numpy as np

MAX_STROKES = 200
MAX_POINTS = 4000
MIN_RADIUS, MAX_RADIUS = 1, 150


class MaskEditError(ValueError):
    pass


def sanitize_stroke(raw, width, height):
    """Validate one client stroke -> {"mode", "r", "pts"}; raises MaskEditError on nonsense."""
    if not isinstance(raw, dict):
        raise MaskEditError("A stroke must be an object.")
    mode = raw.get("mode")
    if mode not in ("add", "erase"):
        raise MaskEditError("Stroke mode must be 'add' or 'erase'.")
    try:
        r = int(round(float(raw.get("radius", 8))))
    except (TypeError, ValueError):
        raise MaskEditError("Brush radius must be a number.")
    r = max(MIN_RADIUS, min(MAX_RADIUS, r))
    pts = []
    for p in raw.get("points") or []:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pts.append((int(round(min(max(x, 0), width - 1))), int(round(min(max(y, 0), height - 1)))))
        if len(pts) >= MAX_POINTS:
            break
    if not pts:
        raise MaskEditError("A stroke needs at least one point.")
    return {"mode": mode, "r": r, "pts": pts}


def can_edit(block):
    """Seam-stitched halves live in a shifted coordinate space; only whole bubbles can be painted."""
    return block.mask is not None and not block.seam


def _capture_base(block):
    if getattr(block, "base_roi", None) is None:
        block.base_roi = tuple(block.roi) if block.roi and tuple(block.roi) != (0, 0, 0, 0) else tuple(block.box)
        block.base_mask = None if block.mask is None else block.mask.copy()


def rebuild(block, page_w, page_h):
    """Recompute block.mask / roi / keep from the base mask plus the stroke list."""
    _capture_base(block)
    strokes = block.strokes
    bx0, by0, bx1, by1 = block.base_roi
    if not strokes:
        block.roi, block.mask, block.keep = block.base_roi, block.base_mask, None
        return
    x0, y0, x1, y1 = bx0, by0, bx1, by1
    for st in strokes:
        xs, ys = [p[0] for p in st["pts"]], [p[1] for p in st["pts"]]
        x0, y0 = min(x0, min(xs) - st["r"]), min(y0, min(ys) - st["r"])
        x1, y1 = max(x1, max(xs) + st["r"] + 1), max(y1, max(ys) + st["r"] + 1)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(page_w, x1), min(page_h, y1)
    w, h = x1 - x0, y1 - y0
    canvas = np.zeros((h, w), np.uint8)
    keep = np.zeros((h, w), np.uint8)
    base = block.base_mask
    if base is not None and base.size:
        rw, rh = max(1, bx1 - bx0), max(1, by1 - by0)
        if base.shape[:2] != (rh, rw):
            base = cv2.resize(base, (rw, rh), interpolation=cv2.INTER_NEAREST)
        ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
        if ix1 > ix0 and iy1 > iy0:
            canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = base[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    for st in strokes:
        layer = np.zeros((h, w), np.uint8)
        pts = [(px - x0, py - y0) for px, py in st["pts"]]
        thick = 2 * st["r"] + 1
        for a, b in zip(pts, pts[1:]):
            cv2.line(layer, a, b, 255, thick)
        for p in pts:  # round caps and single-click dots
            cv2.circle(layer, p, st["r"], 255, -1)
        on = layer > 0
        if st["mode"] == "add":
            canvas[on], keep[on] = 255, 0
        else:
            canvas[on], keep[on] = 0, 255
    block.roi, block.mask = (x0, y0, x1, y1), canvas
    block.keep = keep if keep.any() else None


def apply_op(block, op, req, page_w, page_h):
    """Run one edit ('stroke' | 'undo' | 'reset') and rebuild the mask."""
    if op == "stroke":
        if len(block.strokes) >= MAX_STROKES:
            raise MaskEditError(f"Too many strokes on one bubble (max {MAX_STROKES}). Reset and start over.")
        block.strokes.append(sanitize_stroke(req, page_w, page_h))
    elif op == "undo":
        if block.strokes:
            block.strokes.pop()
    elif op == "reset":
        block.strokes.clear()
    else:
        raise MaskEditError("Unknown mask operation.")
    rebuild(block, page_w, page_h)


def overlay(block):
    """What the editor draws: the bubble's mask as a red RGBA PNG plus where it sits on the page."""
    mask = block.mask if block.mask is not None else np.zeros((1, 1), np.uint8)
    bgra = np.zeros(mask.shape[:2] + (4,), np.uint8)  # OpenCV writes channels as B, G, R, A
    bgra[mask > 0] = (60, 40, 255, 150)  # red
    ok, buf = cv2.imencode(".png", bgra)
    roi = block.roi if block.roi and tuple(block.roi) != (0, 0, 0, 0) else block.box
    return {"roi": list(roi), "png": base64.b64encode(buf.tobytes()).decode("ascii") if ok else "",
            "strokes": len(block.strokes)}
