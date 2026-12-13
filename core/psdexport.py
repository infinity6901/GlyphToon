"""Layered PSD export: the untouched page, the cleaned page and the lettering as three layers,
so a typesetter can finish the job in Photoshop, Krita or GIMP."""
from __future__ import annotations

import io

PSD_MAX_SIDE = 30000  # the PSD format's limit (PSB would be needed beyond it)


class PsdExportError(ValueError):
    pass


def build_psd(original, cleaned, text):
    """original / cleaned: RGB PIL images, text: RGBA PIL image, all the same size. Returns PSD bytes."""
    try:
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
    except ImportError as e:  # pragma: no cover - only without the optional dependency
        raise PsdExportError("PSD export needs the 'psd-tools' package (pip install psd-tools).") from e
    w, h = cleaned.size
    if max(w, h) > PSD_MAX_SIDE:
        raise PsdExportError(f"This page is {w}x{h}px; PSD files are limited to {PSD_MAX_SIDE}px per side. "
                             "Use PNG instead.")
    psd = PSDImage.new("RGB", (w, h))
    # bottom to top; the first layer added sits at the bottom of the stack
    for name, im, visible in (("Original", original.convert("RGB"), False),
                              ("Cleaned page", cleaned.convert("RGB"), True),
                              ("Lettering", text.convert("RGBA"), True)):
        layer = PixelLayer.frompil(im, psd, name, top=0, left=0)
        layer.visible = visible
        psd.append(layer)
    buf = io.BytesIO()
    psd.save(buf)
    return buf.getvalue()
