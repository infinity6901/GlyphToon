#!/usr/bin/env python3
"""Describe an ONNX model so it can be wired in (and pinned) without guessing.

    python scripts/inspect_onnx.py path/to/model.onnx [--image page.png]

Prints the SHA-256 (for MODEL_SPECS), inputs/outputs with shapes and types, and the metadata.
With --image it also runs one forward pass on that page (resized to the model's input) and prints each
output's shape and value range, which is what's needed to write a decoder for a detector.
Paste the output into the chat; it contains no image data.
"""
import argparse
import hashlib
import os
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--image", help="optional page image for a test forward pass")
    a = ap.parse_args()
    import onnxruntime as ort

    print(f"file    : {os.path.basename(a.model)}  ({os.path.getsize(a.model) / 1e6:.1f} MB)")
    print(f"sha256  : {sha256(a.model)}")
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    for kind, items in (("input", sess.get_inputs()), ("output", sess.get_outputs())):
        for i in items:
            print(f"{kind:7s} : {i.name}  shape={i.shape}  type={i.type}")
    meta = sess.get_modelmeta()
    print(f"meta    : producer={meta.producer_name!r} domain={meta.domain!r} custom={dict(meta.custom_metadata_map)}")
    if not a.image:
        return 0
    import cv2
    import numpy as np
    img = cv2.imread(a.image)
    if img is None:
        print("could not read the image", file=sys.stderr)
        return 1
    feed = {}
    for i in sess.get_inputs():
        shp = [d if isinstance(d, int) and d > 0 else None for d in i.shape]
        if len(shp) == 4:  # NCHW image input; dynamic sides default to 1024 (rounded to 32)
            h, w = (shp[2] or 1024), (shp[3] or 1024)
            x = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            feed[i.name] = x.transpose(2, 0, 1)[None]
        else:
            print(f"note: input {i.name} has shape {i.shape}; supply it by hand if the run fails")
            feed[i.name] = np.zeros([s or 1 for s in shp], np.float32)
    outs = sess.run(None, feed)
    for o, v in zip(sess.get_outputs(), outs):
        v = np.asarray(v)
        print(f"result  : {o.name}  shape={v.shape}  dtype={v.dtype}  min={v.min():.4g}  max={v.max():.4g}  mean={v.mean():.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
