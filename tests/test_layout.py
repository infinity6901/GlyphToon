import numpy as np

from core import layout


def _raw(entries):
    """entries: (cx, cy, w, h, class, prob) -> (dets, labels) with 300 queries."""
    dets = np.zeros((300, 4), np.float32)
    labels = np.full((300, 5), -9.0, np.float32)
    for i, (cx, cy, w, h, c, p) in enumerate(entries):
        dets[i] = (cx, cy, w, h)
        labels[i, c] = np.log(p / (1 - p))
    return dets, labels


def test_decode_scales_boxes_and_applies_class_thresholds():
    dets, labels = _raw([(0.5, 0.5, 0.2, 0.1, 0, 0.30),    # text, above 0.25
                         (0.2, 0.2, 0.1, 0.1, 2, 0.45),    # bubble, below 0.50 -> dropped
                         (0.8, 0.8, 0.2, 0.2, 1, 0.31)])   # SFX, above 0.30
    out = layout.decode(dets, labels, 1000, 2000)
    assert [o[4] for o in out] == ["onomatopoeia", "text"] or {o[4] for o in out} == {"text", "onomatopoeia"}
    text = next(o for o in out if o[4] == "text")
    assert text[:4] == (400, 900, 600, 1100)
    assert all(o[4] != "bubble" for o in out)


def test_decode_clamps_to_page():
    dets, labels = _raw([(0.99, 0.5, 0.2, 0.2, 3, 0.9)])
    x0, y0, x1, y1, cls, _ = layout.decode(dets, labels, 100, 100)[0]
    assert cls == "panel" and x1 == 100 and 0 <= x0 < x1


def test_dedupe_drops_same_class_duplicates_only():
    a = (0, 0, 100, 100, "text", 0.9)
    items = [a, (2, 2, 100, 100, "text", 0.5), (2, 2, 100, 100, "bubble", 0.6)]
    out = layout._dedupe(items)
    assert len(out) == 2 and a in out and any(o[4] == "bubble" for o in out)
