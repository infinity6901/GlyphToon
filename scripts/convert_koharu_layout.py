#!/usr/bin/env python3
"""One-off converter: Koharu layout detector (RF-DETR Seg 2XL, safetensors) -> ONNX.

Model: https://huggingface.co/mayocream/koharu-layout-highres  (Apache-2.0, trained on Manga109,
i.e. Japanese manga: check it on your own pages).  Needs torch, rfdetr, safetensors, onnx
(NOT app requirements; run once)::

    pip install torch rfdetr safetensors onnx onnxscript
    python scripts/convert_koharu_layout.py model.safetensors

Writes ``models/layout_onnx/koharu_layout.onnx`` (~180 MB, fixed 1920x1920, input ``input``).
Select "Koharu layout" under Settings -> Text detector afterwards.

Two export details matter:
* Attention is rewritten in query chunks.  A plain export materialises a 25600x25600 attention
  matrix per head (about 16 GB); chunking keeps the graph the same maths with ~0.6 GB peaks.
* Gradients are off during tracing, which keeps the exporter under ~6 GB of RAM.

The input checkpoint's SHA-256 is verified first.  Expect several minutes and ~6 GB RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE_SHA256 = "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255"
OUT_DEFAULT = Path("models/layout_onnx/koharu_layout.onnx")
RES, NUM_CLASSES, NUM_SELECT = 1920, 4, 160


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", type=Path, help="model.safetensors")
    ap.add_argument("-o", "--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--chunk", type=int, default=512, help="attention query chunk size")
    ap.add_argument("--allow-unpinned", action="store_true")
    args = ap.parse_args(argv)

    got = sha256(args.checkpoint)
    if got != SOURCE_SHA256 and not args.allow_unpinned:
        print(f"SHA-256 mismatch for {args.checkpoint}:\n  expected {SOURCE_SHA256}\n  got      {got}\n"
              "(a Git LFS pointer file is ~130 bytes: run `git lfs pull` first)", file=sys.stderr)
        return 2

    import torch
    from safetensors.torch import load_file
    torch.set_grad_enabled(False)

    sdpa = torch.nn.functional.scaled_dot_product_attention

    def chunked(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        L, S = q.shape[-2], k.shape[-2]
        if attn_mask is not None or L * S <= 4096 * 4096:
            return sdpa(q, k, v, attn_mask, dropout_p, is_causal, scale=scale)
        sc = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
        kt = k.transpose(-2, -1)
        outs = [torch.matmul(torch.softmax(torch.matmul(q[..., i:i + args.chunk, :] * sc, kt), -1), v)
                for i in range(0, L, args.chunk)]
        return torch.cat(outs, -2)

    torch.nn.functional.scaled_dot_product_attention = chunked

    from rfdetr import RFDETRSeg2XLarge
    from rfdetr.export.prepare import prepare_export_graph

    m = RFDETRSeg2XLarge(pretrain_weights=None, num_classes=NUM_CLASSES, resolution=RES,
                         num_select=NUM_SELECT, positional_encoding_size=RES // 12, device="cpu")
    net = m.model.model
    res = net.load_state_dict(load_file(str(args.checkpoint)), strict=False)
    if res.unexpected_keys or [k for k in res.missing_keys if not k.startswith("_")]:
        print("checkpoint does not fit the architecture:", res, file=sys.stderr)
        return 3
    net.eval()
    if hasattr(net, "export"):
        net.export()
    for p in net.parameters():
        p.requires_grad_(False)
    cfg = SimpleNamespace(num_channels=3, projector_scale=m.model_config.projector_scale,
                          segmentation_head=True, use_grouppose_keypoints=False)
    g = prepare_export_graph(net, cfg, shape=(RES, RES), device="cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inp = g.input_tensors if isinstance(g.input_tensors, torch.Tensor) and g.input_tensors.ndim == 4 else torch.zeros(1, 3, RES, RES)
    torch.onnx.export(g.model, (inp,), str(args.out), input_names=["input"],
                      output_names=list(g.output_names), opset_version=args.opset,
                      do_constant_folding=False, dynamo=False)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB); outputs {g.output_names}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
