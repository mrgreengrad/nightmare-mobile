"""Z-Image decoder (FLUX.1-style AutoencoderKL, 16 latent channels, no quant_conv) for QNN.

Exports ONE fixed tile: z [1,16,T,T] -> img [1,3,8T,8T] (T=64 -> 512 px), matching
engines/hexanima/export_vae_moss.py's role for MOSS (FLUX.2, 32 ch). The decoder is the
same graph verified by zimage_research/zimage_vae_decode.py (GroupNorm32/SiLU/Resnet/
Attention/Upsample).

usage: python export_vae_zimage.py VAE.safetensors OUT.onnx T
env NOREF=1 skips the fp32 reference forward.
"""
import json
import math
import os
import struct
import sys

import torch
import torch.nn.functional as F

vae_path, out, T = sys.argv[1], sys.argv[2], int(sys.argv[3])


def load_sd(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
    mm = open(path, "rb").read()
    out_sd = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        if meta["dtype"] != "F32":
            raise SystemExit("unexpected dtype %s for %s" % (meta["dtype"], k))
        t = torch.frombuffer(bytearray(mm[base + s:base + e]), dtype=torch.float32)
        out_sd[k] = t.reshape(tuple(meta["shape"])).clone()
    return out_sd


sd = load_sd(vae_path)


def shape(k):
    v = sd[k]
    o, i, kh, kw = v.shape
    return v.reshape(o, i, kh, kw)


def group_norm(x, prefix):
    return F.group_norm(x, 32, sd[prefix + ".weight"], sd[prefix + ".bias"], eps=1e-6)


def resnet(x, prefix):
    skip = x
    h = F.silu(group_norm(x, prefix + ".norm1"))
    h = F.conv2d(h, shape(prefix + ".conv1.weight"), sd[prefix + ".conv1.bias"], padding=1)
    h = F.silu(group_norm(h, prefix + ".norm2"))
    h = F.conv2d(h, shape(prefix + ".conv2.weight"), sd[prefix + ".conv2.bias"], padding=1)
    if prefix + ".nin_shortcut.weight" in sd:
        skip = F.conv2d(skip, shape(prefix + ".nin_shortcut.weight"), sd[prefix + ".nin_shortcut.bias"])
    return skip + h


def attend(x, prefix):
    B, C, H, W = x.shape
    h = group_norm(x, prefix + ".norm")
    q = F.conv2d(h, shape(prefix + ".q.weight"), sd[prefix + ".q.bias"])
    k = F.conv2d(h, shape(prefix + ".k.weight"), sd[prefix + ".k.bias"])
    v = F.conv2d(h, shape(prefix + ".v.weight"), sd[prefix + ".v.bias"])
    q = q.reshape(B, C, -1).transpose(1, 2)
    k = k.reshape(B, C, -1)
    v = v.reshape(B, C, -1).transpose(1, 2)
    p = torch.matmul(q, k) / math.sqrt(C)
    p = torch.softmax(p, dim=-1)
    o = torch.matmul(p, v).transpose(1, 2).reshape(B, C, H, W)
    return F.conv2d(o, shape(prefix + ".proj_out.weight"), sd[prefix + ".proj_out.bias"])


class ZImageDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        names = sorted(k for k in sd if k.startswith("decoder.") or k in ("post_quant_conv.weight", "post_quant_conv.bias"))
        # register tensors as parameters so the ONNX exporter sees constant initializers
        self._names = names
        self._p = torch.nn.ParameterDict({n.replace(".", "__"): torch.nn.Parameter(sd[n]) for n in names})

    def _v(self, k):
        return self._p[k.replace(".", "__")]

    def _conv(self, x, prefix, pad=1):
        return F.conv2d(x, self._v(prefix + ".weight"), self._v(prefix + ".bias"), padding=pad)

    def _gn(self, x, prefix):
        return F.group_norm(x, 32, self._v(prefix + ".weight"), self._v(prefix + ".bias"), eps=1e-6)

    def _res(self, x, prefix):
        skip = x
        h = F.silu(self._gn(x, prefix + ".norm1"))
        h = self._conv(h, prefix + ".conv1")
        h = F.silu(self._gn(h, prefix + ".norm2"))
        h = self._conv(h, prefix + ".conv2")
        if (prefix + ".nin_shortcut.weight") in self._names:
            skip = self._conv(skip, prefix + ".nin_shortcut", pad=0)
        return skip + h

    def _attn(self, x, prefix):
        B, C, H, W = x.shape
        h = self._gn(x, prefix + ".norm")
        q = self._conv(h, prefix + ".q", pad=0)
        k = self._conv(h, prefix + ".k", pad=0)
        v = self._conv(h, prefix + ".v", pad=0)
        q = q.reshape(B, C, -1).transpose(1, 2)
        k = k.reshape(B, C, -1)
        v = v.reshape(B, C, -1).transpose(1, 2)
        p = torch.softmax(torch.matmul(q, k) / math.sqrt(C), dim=-1)
        o = torch.matmul(p, v).transpose(1, 2).reshape(B, C, H, W)
        return self._conv(o, prefix + ".proj_out", pad=0)

    def forward(self, z):
        h = self._conv(z, "decoder.conv_in")
        h = self._res(h, "decoder.mid.block_1")
        h = h + self._attn(h, "decoder.mid.attn_1")
        h = self._res(h, "decoder.mid.block_2")
        for i in [3, 2, 1, 0]:
            for j in range(3):
                h = self._res(h, "decoder.up.%d.block.%d" % (i, j))
            up = "decoder.up.%d.upsample" % i
            if any(n.startswith(up + ".conv.") for n in self._names):
                # sd.cpp UpSampleBlock: nearest upscale FIRST, then 3x3 conv (conv at 2x resolution).
                # Doing conv first and then repeating pixels loses the fine detail the CPU decoder produces.
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = self._conv(h, up + ".conv")
        h = F.silu(self._gn(h, "decoder.norm_out"))
        return self._conv(h, "decoder.conv_out")


m = ZImageDecoder().eval()
torch.manual_seed(0)
z = torch.randn(1, 16, T, T)
if not os.environ.get("NOREF"):
    with torch.no_grad():
        ref = m(z)
    print("out", tuple(ref.shape), float(ref.abs().max()))
if not os.environ.get("ONNXONLY"):
    torch.onnx.export(m, (z,), out, input_names=["z"], output_names=["img"], opset_version=17, dynamo=False)
    import onnx

    mo = onnx.load(out)
    mo.ir_version = 9
    onnx.save(mo, out)
    print("wrote", out, os.path.getsize(out), "bytes, ir_version 9, opset", [o.version for o in mo.opset_import])
else:
    with torch.no_grad():
        y = m(z)
    y.numpy().tofile(out + ".torch_out.bin")
    print("torch-only out", tuple(y.shape))
z.numpy().tofile(out + ".z.bin")
if not os.environ.get("NOREF"):
    ref.numpy().tofile(out + ".ref.bin")
# Calibration samples for qairt-quantizer when CALIB_DIR is set: the decoder's REAL input is not the
# exporter's N(0,1) probe z but the sampler's diffusion latent l (std ~1) decoded as z = l / 0.3611 + 0.1159
# (FLUX-VAE scaling). Calibrating on N(0,1) under-ranged the activations and clipped real latents (the whole
# picture came out at ~0.58 contrast of the CPU decode). 16 draws at the true scale/shift.
if os.environ.get("CALIB_DIR"):
    import numpy as _np
    _d = os.environ["CALIB_DIR"]
    _rng = _np.random.default_rng(0)
    _lines = []
    for _i in range(16):
        _lat = _rng.standard_normal((1, 16, T, T), dtype=_np.float32)
        _z = (_lat / _np.float32(0.3611) + _np.float32(0.1159)).astype(_np.float32)
        _p = os.path.join(_d, "calib_z_%d.bin" % _i)
        _z.tofile(_p)
        _lines.append(_p)
    with open(os.path.join(_d, "calib.txt"), "w") as _f:
        _f.write("\n".join(_lines) + "\n")
    print("calib: 16 x", (1, 16, T, T), "std", float(_z.std()), "mean", float(_z.mean()))
