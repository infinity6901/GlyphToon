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
import zipfile
import functools
import io
import json
import os
import re
import sys
import threading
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
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_CBZ_ENTRIES = 3000
MAX_CBZ_ENTRY_BYTES = 150 * 1024 * 1024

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


# ----------------------------------------------------------------------------
# OCR
# ----------------------------------------------------------------------------

_ocr = None
_ocr_lock = threading.Lock()


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr = RapidOCR()
    return _ocr


def detect_lines(img):
    """Run OCR over the page. Tall webtoon strips are cut into overlapping tiles."""
    ocr = get_ocr()
    H, W = img.shape[:2]
    TILE, OVL = 1800, 240
    lines = []

    def run(crop, yoff, lo, hi):
        res, _ = ocr(crop)
        for poly, text, score in res or []:
            try:
                score = float(score)
            except Exception:
                score = 1.0
            text = str(text).strip()
            if not text or score < 0.45:
                continue
            pts = np.array(poly, dtype=np.float32)
            pts[:, 1] += yoff
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            cy = (y0 + y1) / 2
            if lo <= cy < hi:
                lines.append(Line((int(x0), int(y0), int(x1), int(y1)), text, score))

    if H <= TILE + OVL:
        run(img, 0, -1e9, 1e9)
    else:
        y = 0
        while True:
            y1 = min(H, y + TILE)
            lo = -1e9 if y == 0 else y + OVL / 2
            hi = 1e9 if y1 == H else y1 - OVL / 2
            run(img[y:y1], y, lo, hi)
            if y1 == H:
                break
            y += TILE - OVL
    for l in lines:
        refine_line_ocr(img, l, ocr)
        restore_spaces(img, l)
        l.text = clean_ocr_text(l.text)
    return lines


_wordcost = None
_split_fn = None


def _load_splitter():
    global _wordcost, _split_fn
    if _split_fn is None:
        try:
            import wordninja

            _wordcost = wordninja.DEFAULT_LANGUAGE_MODEL._wordcost
            _split_fn = wordninja.split
        except Exception:
            _split_fn = False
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


def _text_cost(text):
    """Lower = reads more like real English. Unknown tokens cost more the longer they are."""
    total = 0.0
    for tok in text.split():
        w = re.sub(r"[^a-z']", "", tok.lower())
        if w:
            total += _wordcost.get(w, 2.5 * len(w))
    return total


def recognize_crop(ocr, crop):
    """Recognition-only pass on one word crop. Returns (text, score) or None.
    (rapidocr_onnxruntime ignores use_det=False, so call its recognizer directly.)"""
    try:
        rec_res, _ = ocr.text_recognizer([crop])
        if rec_res:
            text, score = rec_res[0][0], rec_res[0][1]
            return str(text), float(score)
        return None
    except Exception:
        pass
    try:  # fallback: full pipeline on the crop, joined left to right
        res, _ = ocr(crop)
        if not res:
            return None
        res = sorted(res, key=lambda r: min(pt[0] for pt in r[0]))
        return " ".join(str(r[1]) for r in res), sum(float(r[2]) for r in res) / len(res)
    except Exception:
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
    # Skip if already high-res single word with no missing spaces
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
    # For a single-word line, only replace if the padded/upscaled read is more confident.
    min_req = line.score if len(spans) == 1 else max(0.55, line.score - 0.15)
    new_text = " ".join(words)
    # Only keep the word-level re-read if it reads more like real words than what we had.
    # (Guards against clipped letters such as "SW EET" or "OU...".)
    if avg_score >= min_req and _load_splitter() and _text_cost(new_text) <= _text_cost(line.text):
        line.text = new_text
        line.score = avg_score


def clean_ocr_text(text):
    """Fix common comic-font OCR glitches: truncated ellipses (.. -> ...),
    stray lowercase letters in ALL-CAPS words (GROwN -> GROWN), and U/L confusion (MLCH -> MUCH)."""
    text = re.sub(r"\.{2,}", "...", text)
    _load_splitter()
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
                for old, new in (("LI", "U"), ("L", "U"), ("0", "O"), ("1", "I")):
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
        pieces = re.split(r"(?<=[.!?,;:\u2026])(?=[A-Za-z]{2})", t) if missing > 0 and len(t) > 4 else [t]
        # keep abbreviations such as "U.S." or "e.g." intact
        if len(pieces) > 1 and any(len(p.strip(".!?,;:\u2026")) < 2 for p in pieces[:-1]):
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
            stacked = vgap <= 0.8 * min(ha, hb) and hov > 0.25 * min(wa, wb)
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


def scan_page(page):
    with _ocr_lock:
        lines = detect_lines(page.bgr)
    blocks = group_lines(lines)
    for b in blocks:
        analyze_block(page.bgr, b)
    page.blocks = blocks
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


def erase_page(page, enabled_ids):
    key = tuple(sorted(enabled_ids))
    if key in page.erase_cache:
        return page.erase_cache[key]
    out = page.bgr.copy()
    for b in page.blocks:
        if b.id not in enabled_ids:
            continue
        X0, Y0, X1, Y1 = b.roi
        region = np.ascontiguousarray(out[Y0:Y1, X0:X1])
        region = cv2.inpaint(region, b.mask, 3, cv2.INPAINT_TELEA)
        out[Y0:Y1, X0:X1] = region
    page.erase_cache.clear()
    page.erase_cache[key] = out
    return out


def parse_color(s):
    s = s.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def render_page(page, settings, edits):
    """edits: {block_id: {"text": str, "enabled": bool}}"""
    enabled = {b.id for b in page.blocks if edits.get(b.id, {}).get("enabled", b.auto)}
    base = erase_page(page, enabled)
    img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    font_path = settings["font_path"]
    scale = settings.get("size", 100) / 100.0
    spacing = settings.get("spacing", 100) / 100.0
    bold = settings.get("bold", 0) / 100.0
    upper = settings.get("upper", False)
    color_mode = settings.get("color_mode", "auto")
    custom = parse_color(settings.get("color", "#000000"))

    for b in page.blocks:
        if b.id not in enabled:
            continue
        text = edits.get(b.id, {}).get("text", b.text)
        if upper:
            text = text.upper()
        x0, y0, x1, y1 = b.box
        ax0, ay0, ax1, ay1 = b.avail
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w_lim = 2 * min(cx - ax0, ax1 - cx) * 0.94
        h_lim = 2 * min(cy - ay0, ay1 - cy) * 0.94
        w_lim = max(w_lim, (x1 - x0) * 1.02)
        h_lim = max(h_lim, (y1 - y0) * 1.02)
        start_px = b.line_h * 0.88 * scale
        res = layout_text(text, font_path, start_px, (x1 - x0) * 1.08, w_lim, h_lim, spacing, bold)
        if res is None:
            continue
        px, sw, lines, lh = res
        font = load_font(font_path, px)
        if color_mode == "black":
            col = (0, 0, 0)
        elif color_mode == "white":
            col = (255, 255, 255)
        elif color_mode == "custom":
            col = custom
        else:
            col = b.color
        top = cy - lh * len(lines) / 2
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
    return img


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


def list_fonts(refresh=False):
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


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^\w.\- ]", "_", stem)[:100] or "page"


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


BOOKS = {}  # book id -> {"name": str, "comicinfo": bytes|None}


def block_json(b):
    return {"id": b.id, "box": list(b.box), "text": b.text, "flat": b.auto}


class Handler(BaseHTTPRequestHandler):
    server_version = "GlyphToon/1.0"

    def log_message(self, *a):
        pass

    # helpers
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n) if n else b""

    def _fail(self, msg, code=400):
        self._send(code, {"error": msg})

    def do_GET(self):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        if not parts:
            return self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        if parts[:2] == ["api", "fonts"]:
            return self._send(200, [{k: v for k, v in f.items() if k != "path"} for f in list_fonts()])
        if parts[:2] == ["api", "original"] and len(parts) == 3:
            p = PAGES.get(parts[2])
            if not p:
                return self._fail("unknown page", 404)
            return self._send(200, p.raw, p.mime)
        self._fail("not found", 404)

    def do_POST(self):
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
            if len(parts) == 3 and parts[:2] == ["api", "scan"]:
                return self.api_scan(parts[2])
            if len(parts) == 3 and parts[:2] == ["api", "render"]:
                return self.api_render(parts[2], q.get("fmt", ["jpg"])[0], save=False)
            if len(parts) == 3 and parts[:2] == ["api", "save"]:
                return self.api_render(parts[2], q.get("fmt", ["png"])[0], save=True)
        except Exception as e:  # keep the server alive, show the error in the UI
            import traceback

            traceback.print_exc()
            return self._fail(f"{type(e).__name__}: {e}", 500)
        self._fail("not found", 404)

    def api_open(self):
        data = self._body()
        name = unquote(self.headers.get("X-Filename", "page.png"))
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            return self._fail("Could not read that image.")
        ext = os.path.splitext(name)[1].lower()
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
        pid = uuid.uuid4().hex[:10]
        PAGES[pid] = Page(pid, name, data, mime, arr)
        self._send(200, {"id": pid, "name": name, "w": arr.shape[1], "h": arr.shape[0]})

    def api_open_cbz(self):
        data = self._body()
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
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
            pid = uuid.uuid4().hex[:10]
            label = i.filename.replace("\\", "/")
            PAGES[pid] = Page(pid, label, raw, mime, arr, book=book, entry=label)
            out.append({"id": pid, "name": label, "w": arr.shape[1], "h": arr.shape[0], "book": book})
        self._send(200, {"book": book, "name": BOOKS[book]["name"], "pages": out, "skipped": skipped})

    def api_save_cbz(self):
        req = json.loads(self._body() or b"{}")
        fonts = list_fonts()
        font = next((f for f in fonts if f["id"] == req.get("font_id")), None)
        if font is None:
            return self._fail("Pick a font first.")
        fmt = req.get("fmt", "png")
        settings = dict(req.get("settings", {}), font_path=font["path"])
        items = req.get("pages", [])
        if not items:
            return self._fail("Open some pages first.")
        first_book = next((PAGES[i["id"]].book for i in items if i["id"] in PAGES and PAGES[i["id"]].book), None)
        title = BOOKS[first_book]["name"] if first_book else "GlyphToon pages"
        comicinfo = BOOKS[first_book]["comicinfo"] if first_book else None
        os.makedirs(OUT_DIR, exist_ok=True)
        out = os.path.join(OUT_DIR, f"{safe_stem(title)}_retyped.cbz")
        width = len(str(len(items)))
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
            for n, it in enumerate(items, 1):
                page = PAGES.get(it["id"])
                if page is None:
                    continue
                if page.blocks is None:
                    scan_page(page)
                edits = {int(e["id"]): e for e in it.get("blocks", [])}
                img = render_page(page, settings, edits)
                buf = io.BytesIO()
                if fmt == "jpg":
                    img.save(buf, "JPEG", quality=95)
                    ext = "jpg"
                else:
                    img.save(buf, "PNG")
                    ext = "png"
                zf.writestr(f"{n:0{width}d}_{safe_stem(page.name)}.{ext}", buf.getvalue())
            if comicinfo:
                zf.writestr("ComicInfo.xml", comicinfo)
        self._send(200, {"path": out, "pages": len(items)})

    def api_upload_font(self):
        data = self._body()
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

    def api_scan(self, pid):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        scan_page(page)
        self._send(200, {"blocks": [block_json(b) for b in page.blocks]})

    def api_render(self, pid, fmt, save):
        page = PAGES.get(pid)
        if not page:
            return self._fail("unknown page", 404)
        if page.blocks is None:
            scan_page(page)
        req = json.loads(self._body() or b"{}")
        fonts = list_fonts()
        fid = req.get("font_id")
        font = next((f for f in fonts if f["id"] == fid), None)
        if font is None:
            return self._fail("Pick a font first.")
        settings = dict(req.get("settings", {}), font_path=font["path"])
        edits = {int(e["id"]): e for e in req.get("blocks", [])}
        img = render_page(page, settings, edits)
        buf = io.BytesIO()
        if fmt == "png":
            img.save(buf, "PNG")
            ctype, ext = "image/png", "png"
        else:
            img.save(buf, "JPEG", quality=95 if save else 85)
            ctype, ext = "image/jpeg", "jpg"
        if save:
            os.makedirs(OUT_DIR, exist_ok=True)
            out = os.path.join(OUT_DIR, f"{safe_stem(page.name)}_retyped.{ext}")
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
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--acc:#5b4bdb;--acc2:#ece9ff}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--panel:#202023;--ink:#ececee;--mute:#9a9aa2;--line:#33333a;--acc:#8b7dff;--acc2:#2b2850}}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;display:grid;grid-template-columns:290px 1fr 320px;grid-template-rows:100%;overflow:hidden}
aside{background:var(--panel);overflow:auto;padding:14px;border-right:1px solid var(--line)}
aside.right{border-right:0;border-left:1px solid var(--line)}
h1{font-size:16px;margin:0 0 12px}
h2{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute);margin:18px 0 6px}
button,select,input,textarea{font:inherit;color:inherit}
button{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 11px;cursor:pointer}
button:hover{border-color:var(--acc)}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
button:disabled{opacity:.5;cursor:default}
.row{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
label.ctl{display:block;margin:10px 0 2px;color:var(--mute);font-size:12px;display:flex;justify-content:space-between}
input[type=range]{width:100%;accent-color:var(--acc)}
input[type=text],select,textarea{width:100%;border:1px solid var(--line);border-radius:8px;background:var(--bg);padding:6px 8px}
select[size]{padding:2px}
select[size] option{padding:3px 6px;border-radius:5px}
.pages{display:flex;flex-direction:column;gap:3px;max-height:200px;overflow:auto}
.pg{padding:5px 8px;border-radius:7px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pg.on{background:var(--acc2)}
main{display:flex;flex-direction:column;min-width:0;min-height:0}
.bar{display:flex;gap:8px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--line);background:var(--panel)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;border-radius:0}
.seg button.on{background:var(--acc);color:#fff}
#status{margin-left:auto;color:var(--mute);font-size:12px}
#view{flex:1;overflow:auto;padding:16px;text-align:center}
#wrap{position:relative;display:inline-block;max-width:100%;box-shadow:0 2px 16px #0002;line-height:0}
#wrap img{max-width:100%;height:auto}
.bx{position:absolute;border:2px solid var(--acc);background:#5b4bdb22;cursor:pointer}
.bx.off{border-style:dashed;border-color:#e0813a;background:#e0813a1c}
.empty{color:var(--mute);margin-top:18vh;line-height:1.6}
.blk{border:1px solid var(--line);border-radius:10px;padding:8px;margin-bottom:8px;background:var(--bg)}
.blk.hl{border-color:var(--acc)}
.blk header{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--mute);margin-bottom:5px;cursor:pointer}
.blk textarea{resize:vertical;min-height:46px}
.tag{background:#e0813a22;color:#c46a22;border-radius:5px;padding:0 5px}
#toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 14px;border-radius:9px;max-width:80vw;display:none}
small{color:var(--mute)}
@media (max-width:1000px){body{grid-template-columns:240px 1fr}aside.right{display:none}}
</style></head>
<body>
<aside>
  <h1>GlyphToon</h1>
  <div class="row">
    <button class="primary" onclick="pick.click()">Open pages / .cbz…</button>
    <button onclick="pickDir.click()">Open folder…</button>
  </div>
  <input id="pick" type="file" accept="image/*,.cbz,.zip" multiple hidden>
  <input id="pickDir" type="file" webkitdirectory hidden>
  <div class="pages" id="pages"></div>

  <h2>Font</h2>
  <input type="text" id="fontFilter" placeholder="Search fonts…">
  <select id="fontSel" size="7" style="margin-top:6px"></select>
  <div class="row"><button onclick="fontUp.click()">Add a .ttf / .otf…</button></div>
  <input id="fontUp" type="file" accept=".ttf,.otf" hidden>

  <h2>Look</h2>
  <label class="ctl">Size <span id="vSize">100%</span></label>
  <input type="range" id="size" min="50" max="160" value="100">
  <label class="ctl">Line spacing <span id="vSpacing">100%</span></label>
  <input type="range" id="spacing" min="70" max="140" value="100">
  <label class="ctl">Boldness <span id="vBold">0</span></label>
  <input type="range" id="bold" min="0" max="8" value="0">
  <label class="ctl">Colour</label>
  <div class="row" style="align-items:center">
    <select id="colorMode" style="width:auto"><option value="auto">Keep original</option><option value="black">Black</option><option value="white">White</option><option value="custom">Custom</option></select>
    <input type="color" id="color" value="#000000">
  </div>
  <label class="row" style="gap:8px;align-items:center"><input type="checkbox" id="upper"> ALL CAPS</label>

  <h2>Save</h2>
  <div class="row">
    <button onclick="saveCurrent()" id="saveOne">Save this page</button>
    <button onclick="saveAll()" id="saveAll">Save all pages</button>
    <button onclick="saveCbz()" id="saveCbz">Save all as .cbz</button>
  </div>
  <div class="row"><select id="fmt" style="width:auto"><option value="png">PNG (best quality)</option><option value="jpg">JPG (smaller)</option></select></div>
  <small>Saved files go to the <b>output</b> folder next to the script.</small>
</aside>

<main>
  <div class="bar">
    <div class="seg"><button id="mRes" class="on" onclick="setMode('res')">Result</button><button id="mOrig" onclick="setMode('orig')">Original + boxes</button></div>
    <button onclick="rescan()" title="Run text detection again on this page">Re-scan</button>
    <span id="status"></span>
  </div>
  <div id="view"><div class="empty" id="empty">Open comic pages or a .cbz file to start.<br><small>Then pick a font on the left. The preview updates as you change things.</small></div>
    <div id="wrap" style="display:none"><img id="img" alt=""></div>
  </div>
</main>

<aside class="right">
  <h2 style="margin-top:0">Detected text</h2>
  <small>Fix any misread words here. Untick a box to leave it untouched. Orange ones sit on top of artwork and are off by default.</small>
  <div id="blocks" style="margin-top:10px"></div>
</aside>
<div id="toast"></div>

<script>
const $=id=>document.getElementById(id);
let pages=[],cur=-1,fonts=[],fontId=null,mode='res',renderN=0,timer=null;

function toast(t,ms=3500){const e=$('toast');e.textContent=t;e.style.display='block';clearTimeout(e._t);e._t=setTimeout(()=>e.style.display='none',ms)}
function status(t){$('status').textContent=t||''}
async function api(path,opt){const r=await fetch(path,opt);if(!r.ok){let m='Request failed';try{m=(await r.json()).error||m}catch(e){}throw new Error(m)}return r}

// ---- fonts
async function loadFonts(selectId){
  fonts=await (await api('/api/fonts')).json();
  if(selectId!=null)fontId=selectId;
  else if(fontId==null&&fonts.length){const pref=fonts.find(f=>/bold/i.test(f.style)&&/(comic|bangers|anime|wild|cc|sans)/i.test(f.name))||fonts[0];fontId=pref.id}
  drawFonts();
}
function drawFonts(){
  const q=$('fontFilter').value.toLowerCase(),s=$('fontSel');s.innerHTML='';
  fonts.filter(f=>!q||(f.name+' '+f.style).toLowerCase().includes(q)).slice(0,400).forEach(f=>{
    const o=document.createElement('option');o.value=f.id;o.textContent=f.name+(f.style&&f.style!=='Regular'?' – '+f.style:'')+(f.mine?'  ★':'');
    if(f.id===fontId)o.selected=true;s.appendChild(o)});
}
$('fontFilter').oninput=drawFonts;
$('fontSel').onchange=e=>{fontId=+e.target.value;queue()};
$('fontUp').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{const r=await (await api('/api/upload_font',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f})).json();
    $('fontFilter').value='';await loadFonts(r.id);queue();toast('Font added.')}catch(err){toast(err.message)}
  e.target.value='';
};

// ---- pages
const natural=(a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true});
async function addFiles(list){
  const files=[...list].filter(f=>/\.(png|jpe?g|webp|bmp|cbz|zip)$/i.test(f.name)).sort(natural);
  if(!files.length){toast('No images found.');return}
  const first=pages.length;
  for(let i=0;i<files.length;i++){
    status(`Loading ${i+1}/${files.length}…`);
    if(/\.(cbz|zip)$/i.test(files[i].name)){
      try{const r=await (await api('/api/open_cbz',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
        r.pages.forEach(pg=>pages.push({...pg,blocks:null,scanned:false}));
        if(r.skipped)toast(`${r.skipped} unreadable image(s) skipped in ${files[i].name}`)}catch(err){toast(files[i].name+': '+err.message)}
      continue;
    }
    try{const r=await (await api('/api/open',{method:'POST',headers:{'X-Filename':encodeURIComponent(files[i].name)},body:files[i]})).json();
      pages.push({...r,blocks:null,scanned:false})}catch(err){toast(files[i].name+': '+err.message)}
  }
  status('');drawPages();if(pages.length>first)select(first);
}
$('pick').onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('pickDir').onchange=e=>{addFiles(e.target.files);e.target.value=''};
function drawPages(){
  $('pages').innerHTML='';
  pages.forEach((p,i)=>{const d=document.createElement('div');d.className='pg'+(i===cur?' on':'');d.textContent=(p.scanned?'✓ ':'')+p.name;d.onclick=()=>select(i);$('pages').appendChild(d)});
}
async function ensureScanned(p){
  if(p.scanned)return;
  status('Reading text…');
  const r=await (await api('/api/scan/'+p.id,{method:'POST'})).json();
  p.blocks=r.blocks.map(b=>({...b,enabled:b.flat}));p.scanned=true;
}
async function select(i){
  cur=i;drawPages();const p=pages[i];
  $('empty').style.display='none';$('wrap').style.display='inline-block';
  $('img').src='/api/original/'+p.id;
  try{await ensureScanned(p)}catch(err){status('');toast(err.message);return}
  drawPages();drawBlocks();queue(0);
}
async function rescan(){
  if(cur<0)return;const p=pages[cur];p.scanned=false;
  try{await ensureScanned(p)}catch(err){toast(err.message);return}
  drawBlocks();queue(0);
}

// ---- blocks
function drawBlocks(){
  const box=$('blocks');box.innerHTML='';
  const p=pages[cur];if(!p)return;
  if(!p.blocks.length){box.innerHTML='<small>No text found on this page.</small>';drawBoxes();return}
  p.blocks.forEach(b=>{
    const d=document.createElement('div');d.className='blk';d.id='blk'+b.id;
    d.innerHTML=`<header><input type="checkbox" ${b.enabled?'checked':''}><span>#${b.id+1}</span>${b.flat?'':'<span class="tag">over artwork</span>'}</header><textarea></textarea>`;
    const cb=d.querySelector('input'),ta=d.querySelector('textarea');ta.value=b.text;
    cb.onchange=()=>{b.enabled=cb.checked;drawBoxes();queue()};
    ta.oninput=()=>{b.text=ta.value;queue()};
    d.querySelector('header').onclick=e=>{if(e.target===cb)return;jump(b)};
    box.appendChild(d);
  });
  drawBoxes();
}
function jump(b){
  const p=pages[cur],im=$('img'),k=im.clientWidth/p.w,v=$('view');
  v.scrollTop=Math.max(0,im.offsetTop+b.box[1]*k-120);
  document.querySelectorAll('.blk').forEach(x=>x.classList.remove('hl'));$('blk'+b.id).classList.add('hl');
}
function drawBoxes(){
  document.querySelectorAll('.bx').forEach(x=>x.remove());
  const p=pages[cur];if(!p||mode!=='orig')return;
  p.blocks.forEach(b=>{
    const d=document.createElement('div');d.className='bx'+(b.enabled?'':' off');
    const [x0,y0,x1,y1]=b.box;
    d.style.cssText=`left:${x0/p.w*100}%;top:${y0/p.h*100}%;width:${(x1-x0)/p.w*100}%;height:${(y1-y0)/p.h*100}%`;
    d.title='#'+(b.id+1)+' – click to turn on/off';
    d.onclick=()=>{b.enabled=!b.enabled;drawBlocks();queue()};
    $('wrap').appendChild(d);
  });
}

// ---- rendering
function settings(){return{size:+$('size').value,spacing:+$('spacing').value,bold:+$('bold').value,upper:$('upper').checked,color_mode:$('colorMode').value,color:$('color').value}}
function payload(p){return JSON.stringify({font_id:fontId,settings:settings(),blocks:p.blocks.map(b=>({id:b.id,text:b.text,enabled:b.enabled}))})}
function queue(ms=250){clearTimeout(timer);timer=setTimeout(render,ms)}
async function render(){
  const p=pages[cur];if(!p||!p.scanned||fontId==null)return;
  const n=++renderN;status('Updating preview…');
  try{
    const blob=await (await api('/api/render/'+p.id+'?fmt=jpg',{method:'POST',body:payload(p)})).blob();
    if(n!==renderN)return;
    p.preview=URL.createObjectURL(blob);status('');
    if(mode==='res')$('img').src=p.preview;
  }catch(err){status('');toast(err.message)}
}
function setMode(m){
  mode=m;$('mRes').classList.toggle('on',m==='res');$('mOrig').classList.toggle('on',m==='orig');
  const p=pages[cur];if(!p)return;
  $('img').src=m==='res'&&p.preview?p.preview:'/api/original/'+p.id;
  drawBoxes();if(m==='res')queue(0);
}
['size','spacing','bold'].forEach(k=>$(k).oninput=()=>{
  $('vSize').textContent=$('size').value+'%';$('vSpacing').textContent=$('spacing').value+'%';$('vBold').textContent=$('bold').value;queue()});
['upper','colorMode','color'].forEach(k=>$(k).oninput=()=>{if(k==='color')$('colorMode').value='custom';queue()});

// ---- saving
async function saveOne(p){
  await ensureScanned(p);
  const r=await (await api('/api/save/'+p.id+'?fmt='+$('fmt').value,{method:'POST',body:payload(p)})).json();
  return r.path;
}
async function saveCurrent(){
  if(cur<0){toast('Open a page first.');return}
  try{status('Saving…');const path=await saveOne(pages[cur]);status('');toast('Saved: '+path,6000)}catch(err){status('');toast(err.message)}
}
async function saveCbz(){
  if(!pages.length){toast('Open some pages first.');return}
  try{
    status(`Building .cbz from ${pages.length} pages… this can take a while`);
    const body=JSON.stringify({font_id:fontId,settings:settings(),fmt:$('fmt').value,
      pages:pages.map(p=>({id:p.id,blocks:p.scanned?p.blocks.map(b=>({id:b.id,text:b.text,enabled:b.enabled})):[]}))});
    const r=await (await api('/api/save_cbz',{method:'POST',body})).json();
    status('');toast('Saved: '+r.path,8000)
  }catch(err){status('');toast(err.message)}
}
async function saveAll(){
  if(!pages.length){toast('Open some pages first.');return}
  let last='';
  try{
    for(let i=0;i<pages.length;i++){status(`Saving ${i+1}/${pages.length}…`);last=await saveOne(pages[i]);drawPages()}
    status('');toast(`Saved ${pages.length} pages. Last: ${last}`,7000)
  }catch(err){status('');toast(err.message)}
}

loadFonts();
</script>
</body></html>
"""

if __name__ == "__main__":
    main()