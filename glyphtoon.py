#!/usr/bin/env python3
"""
GlyphToon
---------
Finds the text in comic / manhwa speech bubbles, erases it, and redraws it in a font you pick.
Opens loose images or .cbz files and saves images or a new .cbz.

Run:   python glyphtoon.py
Opens in its own window (if pywebview is installed) or in your browser at http://127.0.0.1:8765

Everything runs locally on your computer. Nothing is uploaded anywhere.

This is a thin entry point. The real logic lives in the core/ package:
  core/config.py   paths, settings.json, MODEL_SPECS + SHA-256 downloader
  core/ocr.py      RapidOCR, CTD, YSGYolo, Manga-OCR, VLM, tiling, cleanup
  core/render.py   fonts, layout, erase, render page, inspect bubbles
  core/server.py   HTTP server, /api routes, static file serving
  core/translate.py Gemini + OpenAI-compatible translation (Phase 1)
  web/             index.html, style.css, app.js (frontend)
"""
import sys
import os

# Make sure the project root is on sys.path so `import glyphtoon` works
# whether run from source or from a frozen bundle.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from core.server import main, Handler  # noqa: E402
from core.config import (  # noqa: E402
    APP_DIR, OUT_DIR, FONT_DIR, MODELS_DIR, SETTINGS_PATH,
    IMG_EXT, MAX_CBZ_ENTRIES, MAX_CBZ_ENTRY_BYTES, MAX_UPLOAD_BYTES,
    MAX_CBZ_BYTES, MAX_PAGES, APP_VERSION,
    DEFAULT_APP_SETTINGS, MODEL_SPECS,
    _app_settings, _settings_lock,
    Line, Block, Page,
    load_app_settings, save_app_settings, _public_settings,
    get_models_status, is_model_ready,
    model_file_path, download_model, find_ysgyolo_model,
)
from core.server import (  # noqa: E402
    PAGES, THUMB_CACHE,
)
from core.ocr import (  # noqa: E402
    SEAM_CACHE, SEAM_OVL,
    detect_lines, scan_page, group_lines, analyze_block,
    get_ocr, restore_spaces, clean_ocr_text, autocorrect_english,
    ink_gaps, refine_line_ocr, recognize_crop,
    get_device_status,
    _ocr_cache, _ocr_lock, _wordcost, _split_fn, _COMMON_WORDS,
    _ort_available_providers, _ort_gpu_provider,
)
from core.render import (  # noqa: E402
    list_fonts, load_font, wrap_words, layout_text, _extract_font_zip,
    _clamp_num, parse_color, sanitize_render_settings,
    build_manual_block, _combined_blocks, _block_limits, _layout_for_block,
    erase_page, render_page, inspect_page,
    font_dirs,
    _font_list, _fonts_lock,
)
from core.server import (  # noqa: E402
    BOOKS, safe_stem, unique_path, natural_key, block_json,
    _parse_edits, _render_settings_from,
)

# Keep the module-level names the old monolith exposed, for backward
# compatibility with tests and any external importers.
__all__ = [
    "main", "Handler",
    "APP_DIR", "OUT_DIR", "FONT_DIR", "MODELS_DIR", "SETTINGS_PATH",
    "IMG_EXT", "MAX_CBZ_ENTRIES", "MAX_CBZ_ENTRY_BYTES", "MAX_UPLOAD_BYTES",
    "MAX_CBZ_BYTES", "MAX_PAGES", "APP_VERSION",
    "DEFAULT_APP_SETTINGS", "MODEL_SPECS",
    "_app_settings", "_settings_lock",
    "Line", "Block", "Page",
    "load_app_settings", "save_app_settings", "_public_settings",
    "get_models_status", "get_device_status", "is_model_ready",
    "model_file_path", "download_model", "find_ysgyolo_model",
    "PAGES", "THUMB_CACHE", "SEAM_CACHE", "SEAM_OVL",
    "detect_lines", "scan_page", "group_lines", "analyze_block",
    "get_ocr", "restore_spaces", "clean_ocr_text", "autocorrect_english",
    "ink_gaps", "refine_line_ocr", "recognize_crop",
    "_ocr_cache", "_ocr_lock", "_wordcost", "_split_fn", "_COMMON_WORDS",
    "_ort_available_providers", "_ort_gpu_provider",
    "list_fonts", "load_font", "wrap_words", "layout_text", "_extract_font_zip",
    "_clamp_num", "parse_color", "sanitize_render_settings",
    "build_manual_block", "_combined_blocks", "_block_limits", "_layout_for_block",
    "erase_page", "render_page", "inspect_page", "font_dirs",
    "_font_list", "_fonts_lock",
    "BOOKS", "safe_stem", "unique_path", "natural_key", "block_json",
    "_parse_edits", "_render_settings_from",
]


if __name__ == "__main__":
    main()
