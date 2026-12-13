#!/usr/bin/env python3
"""Describe a .safetensors checkpoint without PyTorch: metadata, parameter count, and the layer layout.

    python scripts/inspect_safetensors.py model.safetensors [--names 60]

Only the file's JSON header is read (a few KB), so it is instant even for a 200 MB model, and the
output contains no weights. Paste it into the chat together with the model's config.json and README.md.
It is what's needed to rebuild the network in PyTorch and export it to ONNX.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import struct
import sys


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 100 * 1024 * 1024:
            raise SystemExit("This does not look like a safetensors file (header too large).")
        return json.loads(f.read(n))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--names", type=int, default=60, help="how many tensor names to list (default 60)")
    a = ap.parse_args()
    hdr = read_header(a.model)
    meta = hdr.pop("__metadata__", {})
    params = sum(math.prod(v["shape"]) for v in hdr.values())
    dtypes = collections.Counter(v["dtype"] for v in hdr.values())
    print(f"file     : {os.path.basename(a.model)}  ({os.path.getsize(a.model) / 1e6:.1f} MB)")
    print(f"sha256   : {sha256(a.model)}")
    print(f"tensors  : {len(hdr)}   parameters: {params / 1e6:.2f} M   dtypes: {dict(dtypes)}")
    print(f"metadata : {meta}")
    groups = collections.OrderedDict()
    for k, v in hdr.items():
        g = ".".join(k.split(".")[:2])
        c, p = groups.get(g, (0, 0))
        groups[g] = (c + 1, p + math.prod(v["shape"]))
    print("\nlayer groups (first two name parts: tensors, parameters)")
    for g, (c, p) in list(groups.items())[:40]:
        print(f"  {g:48s} {c:5d} {p / 1e6:8.3f} M")
    if len(groups) > 40:
        print(f"  ... {len(groups) - 40} more groups")
    print(f"\nfirst {a.names} tensors")
    for k in list(hdr)[:a.names]:
        print(f"  {k:70s} {hdr[k]['shape']} {hdr[k]['dtype']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
