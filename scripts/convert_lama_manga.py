#!/usr/bin/env python3
"""One-off converter: Big-LaMa *manga* TorchScript checkpoint -> ONNX.

The upstream checkpoint (Sanster/models, ``anime-manga-big-lama.pt``) is a
TorchScript module whose Fourier units use ``aten::fft_rfftn`` /
``aten::fft_irfftn``.  Those ops cannot be exported to ONNX, so this script
re-builds the generator in plain PyTorch, loads the checkpoint's weights, and
replaces every FFT with an equivalent *fixed-size DFT done by matrix
multiplication*.  The result is checked numerically against the original
TorchScript module before it is written.

Needs torch + onnx + onnxruntime (NOT app requirements; run once)::

    pip install torch onnx onnxruntime numpy
    python scripts/convert_lama_manga.py anime-manga-big-lama.pt

Writes ``models/lama_onnx/lama_manga.onnx`` (fixed 512x512, inputs ``image``
[1,3,512,512] in 0..1 and ``mask`` [1,1,512,512] in 0..1; output ``output``
[1,3,512,512] in 0..1, already composited with the untouched pixels).

The source checkpoint's SHA-256 is pinned below and verified before loading.
Check the checkpoint's licence terms before redistributing the ONNX file.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

SOURCE_URL = ("https://github.com/Sanster/models/releases/download/"
              "AnimeMangaInpainting/anime-manga-big-lama.pt")
SOURCE_SHA256 = "479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823"
SIZE = 512
OUT_DEFAULT = Path("models/lama_onnx/lama_manga.onnx")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(torch):
    nn, F = torch.nn, torch.nn.functional

    def dft_mats(n):
        k = torch.arange(n, dtype=torch.float64)
        ang = 2 * math.pi * torch.outer(k, k) / n
        return torch.cos(ang).float(), torch.sin(ang).float()

    class DFT(nn.Module):
        """ortho rfftn/irfftn over the last two dims at a fixed size."""

        def __init__(self, h, w):
            super().__init__()
            ch, sh = dft_mats(h)
            cw, sw = dft_mats(w)
            kk = w // 2 + 1
            wt = torch.full((kk,), 2.0)
            wt[0] = 1.0
            if w % 2 == 0:
                wt[-1] = 1.0
            self.register_buffer("ch", ch, persistent=False)
            self.register_buffer("sh", sh, persistent=False)
            self.register_buffer("cw", cw[:, :kk].contiguous(), persistent=False)  # (W, K)
            self.register_buffer("sw", sw[:, :kk].contiguous(), persistent=False)
            self.register_buffer("wt", wt.view(1, 1, 1, kk), persistent=False)
            self.scale = 1.0 / math.sqrt(h * w)

        def forward(self, x):          # (B,C,H,W) -> (re, im) (B,C,H,K)
            xr = torch.matmul(x, self.cw)
            xi = -torch.matmul(x, self.sw)
            yr = torch.matmul(self.ch, xr) + torch.matmul(self.sh, xi)
            yi = torch.matmul(self.ch, xi) - torch.matmul(self.sh, xr)
            return yr * self.scale, yi * self.scale

        def inverse(self, zr, zi):     # (B,C,H,K) -> (B,C,H,W)
            ar = torch.matmul(self.ch, zr) - torch.matmul(self.sh, zi)
            ai = torch.matmul(self.ch, zi) + torch.matmul(self.sh, zr)
            ar, ai = ar * self.wt, ai * self.wt
            out = torch.matmul(ar, self.cw.t()) - torch.matmul(ai, self.sw.t())
            return out * self.scale

    def rconv(cin, cout, k, stride=1, pad=0):
        return nn.Sequential(nn.ReflectionPad2d(pad) if pad else nn.Identity(),
                             nn.Conv2d(cin, cout, k, stride, 0, bias=False))

    class FourierUnit(nn.Module):
        def __init__(self, c, size):
            super().__init__()
            self.conv_layer = nn.Conv2d(c * 2, c * 2, 1, bias=False)
            self.bn = nn.BatchNorm2d(c * 2)
            self.dft = DFT(size, size)

        def forward(self, x):
            b = x.shape[0]
            re, im = self.dft(x)
            f = torch.stack([re, im], dim=2)                 # B,C,2,H,K
            f = f.reshape(b, -1, f.shape[3], f.shape[4])
            f = F.relu(self.bn(self.conv_layer(f)))
            f = f.reshape(b, -1, 2, f.shape[2], f.shape[3])
            return self.dft.inverse(f[:, :, 0], f[:, :, 1])

    class Spectral(nn.Module):
        def __init__(self, cin, cout, size):
            super().__init__()
            h = cout // 2
            self.conv1 = nn.Sequential(nn.Conv2d(cin, h, 1, bias=False),
                                       nn.BatchNorm2d(h), nn.ReLU())
            self.fu = FourierUnit(h, size)
            self.conv2 = nn.Conv2d(h, cout, 1, bias=False)

        def forward(self, x):
            x = self.conv1(x)
            return self.conv2(x + self.fu(x))

    class FFC(nn.Module):
        def __init__(self, cl, cg, size):
            super().__init__()
            self.convl2l = rconv(cl, cl, 3, pad=1)
            self.convl2g = rconv(cl, cg, 3, pad=1)
            self.convg2l = rconv(cg, cl, 3, pad=1)
            self.convg2g = Spectral(cg, cg, size)

        def forward(self, xl, xg):
            return (self.convl2l(xl) + self.convg2l(xg),
                    self.convl2g(xl) + self.convg2g(xg))

    class FFCBNA(nn.Module):
        def __init__(self, cl, cg, size):
            super().__init__()
            self.ffc = FFC(cl, cg, size)
            self.bn_l, self.bn_g = nn.BatchNorm2d(cl), nn.BatchNorm2d(cg)

        def forward(self, xl, xg):
            l, g = self.ffc(xl, xg)
            return F.relu(self.bn_l(l)), F.relu(self.bn_g(g))

    class Block(nn.Module):
        def __init__(self, cl, cg, size):
            super().__init__()
            self.conv1 = FFCBNA(cl, cg, size)
            self.conv2 = FFCBNA(cl, cg, size)

        def forward(self, xl, xg):
            l, g = self.conv2(*self.conv1(xl, xg))
            return xl + l, xg + g

    class Generator(nn.Module):
        def __init__(self, size):
            super().__init__()
            s = size // 8
            # layer names follow the checkpoint's numbering (see map_state)
            self.l1 = nn.ModuleDict({"ffc": nn.ModuleDict({"convl2l": rconv(4, 64, 7, pad=0)}),
                                     "bn_l": nn.BatchNorm2d(64)})
            self.l2 = nn.ModuleDict({"ffc": nn.ModuleDict({"convl2l": rconv(64, 128, 3, 2, 1)}),
                                     "bn_l": nn.BatchNorm2d(128)})
            self.l3 = nn.ModuleDict({"ffc": nn.ModuleDict({"convl2l": rconv(128, 256, 3, 2, 1)}),
                                     "bn_l": nn.BatchNorm2d(256)})
            self.l4 = nn.ModuleDict({"ffc": nn.ModuleDict({"convl2l": rconv(256, 128, 3, 2, 1),
                                                           "convl2g": rconv(256, 384, 3, 2, 1)}),
                                     "bn_l": nn.BatchNorm2d(128), "bn_g": nn.BatchNorm2d(384)})
            self.blocks = nn.ModuleList([Block(128, 384, s) for _ in range(18)])
            self.u1 = nn.ConvTranspose2d(512, 256, 3, 2, 1, output_padding=1)
            self.u1bn = nn.BatchNorm2d(256)
            self.u2 = nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1)
            self.u2bn = nn.BatchNorm2d(128)
            self.u3 = nn.ConvTranspose2d(128, 64, 3, 2, 1, output_padding=1)
            self.u3bn = nn.BatchNorm2d(64)
            self.out = nn.Conv2d(64, 3, 7)

        def forward(self, x):
            x = F.pad(x, [3, 3, 3, 3], mode="reflect")
            x = F.relu(self.l1["bn_l"](self.l1["ffc"]["convl2l"](x)))
            x = F.relu(self.l2["bn_l"](self.l2["ffc"]["convl2l"](x)))
            x = F.relu(self.l3["bn_l"](self.l3["ffc"]["convl2l"](x)))
            xl = F.relu(self.l4["bn_l"](self.l4["ffc"]["convl2l"](x)))
            xg = F.relu(self.l4["bn_g"](self.l4["ffc"]["convl2g"](x)))
            for blk in self.blocks:
                xl, xg = blk(xl, xg)
            x = torch.cat([xl, xg], 1)
            x = F.relu(self.u1bn(self.u1(x)))
            x = F.relu(self.u2bn(self.u2(x)))
            x = F.relu(self.u3bn(self.u3(x)))
            x = F.pad(x, [3, 3, 3, 3], mode="reflect")
            return torch.sigmoid(self.out(x))

    class Wrapper(nn.Module):
        def __init__(self, size):
            super().__init__()
            self.g = Generator(size)

        def forward(self, image, mask):
            mask = torch.where(mask > 0.5, torch.ones_like(mask), mask)
            inp = torch.cat([image * (1 - mask), mask], 1)
            return mask * self.g(inp) + (1 - mask) * image

    return Wrapper


def map_state(sd):
    """Checkpoint key -> Wrapper key."""
    out = {}
    pre = "model.generator.model."
    for k, v in sd.items():
        if not k.startswith(pre) or k.endswith("num_batches_tracked"):
            continue
        parts = k[len(pre):].split(".")
        n = int(parts[0])
        rest = parts[1:]
        if n in (1, 2, 3, 4):
            if rest[0] == "ffc":
                rest = ["ffc", rest[1], "1"] + rest[2:]      # rconv Sequential idx 1
            nk = f"g.l{n}." + ".".join(rest)
        elif 5 <= n <= 22:
            r = rest
            if r[1] == "ffc" and r[2] in ("convl2l", "convl2g", "convg2l"):
                r = r[:3] + ["1"] + r[3:]
            elif r[1] == "ffc" and r[2] == "convg2g":
                # conv1.0 / conv1.1 -> conv1.0 / conv1.1 ; fu.* ; conv2
                pass
            nk = f"g.blocks.{n - 5}." + ".".join(r)
        elif n in (24, 27, 30):
            nk = f"g.u{(n - 24) // 3 + 1}." + rest[0]
        elif n in (25, 28, 31):
            nk = f"g.u{(n - 25) // 3 + 1}bn." + rest[0]
        elif n == 34:
            nk = "g.out." + rest[0]
        else:
            raise KeyError(k)
        out[nk] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", type=Path, help="anime-manga-big-lama.pt")
    ap.add_argument("-o", "--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="skip the SHA-256 check of the source checkpoint")
    args = ap.parse_args(argv)

    got = sha256(args.checkpoint)
    if got != SOURCE_SHA256 and not args.allow_unpinned:
        print(f"SHA-256 mismatch for {args.checkpoint}:\n  expected {SOURCE_SHA256}\n"
              f"  got      {got}\nDownload it again from {SOURCE_URL}", file=sys.stderr)
        return 2

    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    ref = torch.jit.load(str(args.checkpoint), map_location="cpu").eval()
    net = build(torch)(SIZE).eval()
    missing = net.load_state_dict(map_state(ref.state_dict()), strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        print("weight mapping incomplete:", missing, file=sys.stderr)
        return 3

    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 3, SIZE, SIZE, generator=g)
    mask = torch.zeros(1, 1, SIZE, SIZE)
    mask[..., 100:260, 150:400] = 1
    a, b = ref(img, mask), net(img, mask)
    d = (a - b).abs()
    print(f"eager vs TorchScript: max|d|={d.max():.2e} mean={d.mean():.2e}")
    if d.max() > 1e-2:
        print("re-implementation does not match the original", file=sys.stderr)
        return 4

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (img, mask), str(args.out), input_names=["image", "mask"],
                      output_names=["output"], opset_version=args.opset, dynamo=False)

    import onnxruntime as ort
    s = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    o = s.run(None, {"image": img.numpy(), "mask": mask.numpy()})[0]
    d2 = np.abs(o - a.numpy())
    print(f"onnxruntime vs TorchScript: max|d|={d2.max():.2e} mean={d2.mean():.2e}")
    if d2.max() > 1e-2:
        print("ONNX output does not match the original", file=sys.stderr)
        return 5
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
