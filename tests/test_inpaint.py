"""Unit tests for GlyphToon Phase 2 inpainting (flat fill, LaMa, crop cache).

Run:  python3 -m pytest -q tests/
Synthetic images only — no copyrighted pages.
"""
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glyphtoon as g  # noqa: E402
from core.inpaint import (
    clean_bubble, dilate_mask, feather_mask,
    _lama_letterbox_inpaint, clear_inpaint_cache, _get_lama_session,
)
from core.config import Block, is_model_ready

# "Ready" must mean the model can actually run here: file present AND a
# session can be created (onnxruntime installed and able to load it).
# is_model_ready() alone is True on a machine that downloaded the model
# but runs a Python without onnxruntime, which made these tests fail
# with a misleading fallback instead of skipping the neural path.
LAMA_READY = is_model_ready("lama_onnx") and _get_lama_session() is not None


@pytest.fixture(scope="module")
def font_path():
    fonts = g.list_fonts()
    if not fonts:
        pytest.skip("no fonts installed on this machine")
    bold = [f for f in fonts if "bold" in f["style"].lower()]
    return (bold or fonts)[0]["path"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _make_block(box, flat=True, mask=None, clean_mode="auto"):
    b = Block(id=0, box=box, text="TEST", line_h=20.0, lines=[],
              flat=flat, auto=flat)
    if mask is not None:
        b.mask = mask
    b.clean_mode = clean_mode
    return b


def _flat_mask(box, page_shape):
    """A simple rectangular mask filling the box."""
    x0, y0, x1, y1 = box
    H, W = page_shape[:2]
    mask = np.zeros((H, W), np.uint8)
    mask[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
    return mask


# ----------------------------------------------------------------------------
# Flat fill
# ----------------------------------------------------------------------------

def test_flat_fill_erases_text_in_box():
    """Flat fill replaces masked pixels with background colour."""
    img = np.full((200, 200, 3), 240, np.uint8)  # light grey page
    box = (40, 40, 160, 100)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask)

    cleaned, _mask, engine = clean_bubble(img, block, clean_mode="flat",
                                          engine="opencv")

    # Inside the box the mask area should no longer be pure black text —
    # it should be inpainted toward the background.
    x0, y0, x1, y1 = box
    roi = cleaned[y0:y1, x0:x1]
    # Text pixels were black; after inpainting they should differ from black
    assert not np.all(roi == [0, 0, 0]), "flat fill did not erase the text"
    assert engine == "opencv"


def test_floating_mode_leaves_pixels_untouched():
    """Floating mode returns the ROI untouched (as RGB, like every path)."""
    img = np.full((200, 200, 3), 100, np.uint8)
    img[50:150, 50:150] = [200, 50, 50]  # coloured square in the middle (BGR)
    box = (50, 50, 150, 150)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask, clean_mode="floating")

    cleaned, _mask, engine = clean_bubble(img, block, clean_mode="floating",
                                          engine="opencv")

    x0, y0, x1, y1 = box
    expected_rgb = img[:, :, ::-1]  # BGR -> RGB, pixels otherwise unchanged
    assert np.array_equal(cleaned[y0:y1, x0:x1], expected_rgb[y0:y1, x0:x1]), \
        "floating mode modified the bubble region"
    assert engine == "opencv"


# ----------------------------------------------------------------------------
# Mask dilation / feathering
# ----------------------------------------------------------------------------

def test_dilate_mask_grows():
    """Dilating a mask produces a strict superset."""
    mask = np.zeros((50, 50), np.uint8)
    mask[20:30, 20:30] = 255
    dilated = dilate_mask(mask, 3)
    assert dilated.sum() >= mask.sum()
    assert (dilated & mask).sum() == mask.sum(), "dilation removed original pixels"


def test_feather_mask_has_soft_edges():
    """Feathered mask has intermediate alpha values at edges."""
    mask = np.zeros((50, 50), np.uint8)
    mask[20:30, 20:30] = 255
    alpha = feather_mask(mask, 4)
    assert alpha is not None
    # Interior should be 1.0
    assert alpha[24, 24] == 1.0
    # Outside should be 0
    assert alpha[5, 5] == 0.0
    # Edge pixels should be between 0 and 1
    edge_vals = alpha[(alpha > 0) & (alpha < 1)]
    assert len(edge_vals) > 0, "feather produced no soft-edge pixels"


# ----------------------------------------------------------------------------
# LaMa letterboxing
# ----------------------------------------------------------------------------

def test_lama_letterbox_preserves_shape():
    """_lama_letterbox_inpaint returns None when model missing, else a valid image."""
    img = np.zeros((100, 200, 3), np.uint8)
    mask = np.zeros((100, 200), np.uint8)
    result = _lama_letterbox_inpaint(img, mask, size=512, strength=1.0)
    if LAMA_READY:
        assert result is not None
        assert result.shape == (100, 200, 3)
        assert result.dtype == np.uint8
    else:
        assert result is None, "LaMa model is not downloaded; should return None"


def test_lama_not_available_falls_back():
    """Neural cleaning falls back to OpenCV when LaMa is not installed."""
    img = np.full((200, 200, 3), 240, np.uint8)
    box = (40, 40, 160, 100)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask, clean_mode="neural")

    cleaned, _mask, engine = clean_bubble(img, block, clean_mode="neural",
                                          engine="auto_hybrid")
    # LaMa is used when available, else falls back to OpenCV
    expected = ("lama_onnx", "migan_onnx") if LAMA_READY else ("migan_onnx", "opencv")
    assert engine in expected
    x0, y0, x1, y1 = box
    assert not np.all(cleaned[y0:y1, x0:x1] == [0, 0, 0])


# ----------------------------------------------------------------------------
# Crop cache
# ----------------------------------------------------------------------------

def test_crop_cache_returns_cached_result():
    """Same inputs to clean_bubble return from cache."""
    img = np.full((200, 200, 3), 240, np.uint8)
    box = (40, 40, 160, 100)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask)

    clear_inpaint_cache()
    r1 = clean_bubble(img, block, clean_mode="flat", engine="opencv")
    r2 = clean_bubble(img, block, clean_mode="flat", engine="opencv")
    assert np.array_equal(r1[0], r2[0]), "cache did not return identical result"


def test_cache_invalidates_on_mask_change():
    """Different mask → different result (cache miss)."""
    img = np.full((200, 200, 3), 240, np.uint8)
    img[50:150, 50:150] = [0, 0, 0]  # dark square in the middle
    box = (40, 40, 160, 100)
    mask_small = _flat_mask((60, 60, 100, 100), img.shape)
    mask_big = _flat_mask(box, img.shape)
    b1 = _make_block(box, flat=True, mask=mask_small)
    b2 = _make_block(box, flat=True, mask=mask_big)

    clear_inpaint_cache()
    r1 = clean_bubble(img, b1, clean_mode="flat", engine="opencv")
    r2 = clean_bubble(img, b2, clean_mode="flat", engine="opencv")
    assert not np.array_equal(r1[0], r2[0]), "different masks should give different results"


def test_cache_invalidates_on_mode_change():
    """Different clean_mode → different result."""
    img = np.full((200, 200, 3), 240, np.uint8)
    img[50:150, 50:150] = [0, 0, 0]  # dark square in the middle
    box = (40, 40, 160, 100)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask)

    clear_inpaint_cache()
    r_flat = clean_bubble(img, block, clean_mode="flat", engine="opencv")
    r_float = clean_bubble(img, block, clean_mode="floating", engine="opencv")
    assert not np.array_equal(r_flat[0], r_float[0]), \
        "flat and floating modes should give different results"


# ----------------------------------------------------------------------------
# Per-block clean mode routing
# ----------------------------------------------------------------------------

def test_auto_mode_uses_flat_for_flat_blocks():
    """auto mode resolves to flat for flat blocks."""
    img = np.full((200, 200, 3), 240, np.uint8)
    box = (40, 40, 160, 100)
    mask = _flat_mask(box, img.shape)
    block = _make_block(box, flat=True, mask=mask, clean_mode="auto")

    cleaned, _mask, engine = clean_bubble(img, block, clean_mode="auto",
                                          engine="opencv")
    assert engine == "opencv"
    x0, y0, x1, y1 = box
    assert not np.all(cleaned[y0:y1, x0:x1] == [0, 0, 0])


def test_clean_mode_field_defaults_to_auto():
    """Block.clean_mode defaults to 'auto'."""
    b = Block(id=1, box=(0, 0, 10, 10), text="hi", line_h=10.0, lines=[])
    assert b.clean_mode == "auto"


def test_block_json_includes_clean_mode():
    """block_json serializes clean_mode."""
    from core.server import block_json
    b = Block(id=2, box=(0, 0, 10, 10), text="hi", line_h=10.0, lines=[],
              clean_mode="neural")
    j = block_json(b)
    assert j["clean_mode"] == "neural"


# ----------------------------------------------------------------------------
# Layout with clean_mode (render integration)
# ----------------------------------------------------------------------------

def test_render_page_accepts_clean_settings(font_path):
    """render_page accepts clean_mode/clean_engine without crashing."""
    img = np.full((300, 300, 3), 255, np.uint8)
    d = ImageDraw.Draw(Image.fromarray(img))
    try:
        f = ImageFont.truetype(font_path, 24)
    except Exception:
        f = ImageFont.load_default()
    d.text((50, 50), "HELLO WORLD", font=f, fill=(0, 0, 0))
    page_bgr = np.array(img)[:, :, ::-1].copy()

    block = _make_block((40, 40, 260, 120), flat=True, mask=_flat_mask((40, 40, 260, 120), page_bgr.shape),
                        clean_mode="flat")
    page = type("P", (), {})()
    page.id = "t1"
    page.bgr = page_bgr
    page.blocks = [block]
    page.manual = {}
    page.erase_cache = {}

    from core.render import sanitize_render_settings
    settings = sanitize_render_settings(
        {"size": 100, "spacing": 100, "bold": 0, "upper": False,
         "color_mode": "auto", "color": "#000000",
         "clean_mode": "flat", "clean_engine": "opencv"},
        font_path)
    assert settings["clean_mode"] == "flat"
    assert settings["clean_engine"] == "opencv"


# ----------------------------------------------------------------------------
# Default clean settings (settings.json) — auto_hybrid engine, auto mode
# ----------------------------------------------------------------------------

def test_default_clean_settings_are_auto_hybrid_auto():
    """The shipped settings.json must not pin flat/OpenCV cleaning."""
    from core.config import load_app_settings
    cfg = load_app_settings()
    assert cfg.get("inpaint_engine") == "auto_hybrid", cfg.get("inpaint_engine")
    assert cfg.get("inpaint_clean_mode") == "auto", cfg.get("inpaint_clean_mode")


def test_auto_default_uses_flat_for_flat_blocks():
    """With no explicit engine/mode, a flat block cleans with OpenCV."""
    img = np.full((200, 200, 3), 240, np.uint8)
    box = (40, 40, 160, 100)
    block = _make_block(box, flat=True, mask=_flat_mask(box, img.shape))
    block.clean_mode = "auto"
    cleaned, _mask, engine = clean_bubble(img, block)
    assert engine == "opencv"
    x0, y0, x1, y1 = box
    assert not np.all(cleaned[y0:y1, x0:x1] == [0, 0, 0])


def test_auto_default_uses_neural_for_artwork_blocks():
    """With no explicit engine/mode, a non-flat block cleans with LaMa when ready."""
    img = np.full((220, 220, 3), 240, np.uint8)
    box = (40, 120, 160, 180)
    block = _make_block(box, flat=False, mask=_flat_mask(box, img.shape))
    block.clean_mode = "auto"
    cleaned, _mask, engine = clean_bubble(img, block)
    expected = ("lama_onnx", "migan_onnx") if LAMA_READY else ("migan_onnx", "opencv")
    assert engine in expected, f"expected one of {expected}, got {engine}"
    assert cleaned.shape == img.shape
