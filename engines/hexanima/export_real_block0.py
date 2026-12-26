#!/usr/bin/env python3
"""Real-weight Z-Image block0 QNN W8A8 probe (L1a-shaped, Attention isolated).

Reads ONLY layer-0 tensors from the 6.17 GB I8-ConvRot safetensors through HTTP
Range requests (header + ~30 MB of layer-0 weights), unrotates with H256 exactly
as export_int8convrot.py, and builds the L1a-shaped chain on REAL weights and
REAL seed-8848 activations (x_00.bin converted from x32 to row-major):

  x[1,S,3840] -> RMSNorm(attention_norm1)+modulate -> QKV[3840,11520]
              -> (attn placeholder: first 3840 rows) -> O[3840,3840]
              -> RMSNorm(attention_norm2) + gated residual
              -> RMSNorm(ffn_norm1)+modulate -> UG[3840,20480] (interleaved W1/W3)
              -> SiLU gate -> DN[10240,3840] -> RMSNorm(ffn_norm2) + gated residual

Output naming: probe_real0_<S>.bin -> input_real0_<S>.bin / golden_real0_<S>.bin
"""
import json, os, sys, math, urllib.request
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

S = int(sys.argv[1])
OUT = sys.argv[2]
DATA = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
URL = ("https://huggingface.co/martin-rizzo/Z-Image-Turbo-INT8-ConvRot-ComfyUI/"
       "resolve/main/z_image_turbo_int8_convrot_bf16emixed.safetensors")
DIM, FFN, GROUP = 3840, 10240, 256
EPS = 1e-5
H4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], np.float32) / 2.0
R = np.array([[1.0]], np.float32)
for _ in range(4):
    R = np.kron(R, H4)

def range_get(start, end):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        b = r.read()
    if len(b) != end - start + 1:
        raise IOError(f"short range {start}-{end}: got {len(b)}")
    return b

hlen = struct_len = int.from_bytes(range_get(0, 7), "little")
hdr = json.loads(range_get(8, 8 + hlen - 1))
BASE = 8 + hlen

def st(name):
    m = hdr[name]
    a, b = m["data_offsets"]
    raw = range_get(BASE + a, BASE + b - 1)
    dt = {"I8": np.int8, "F32": np.float32, "BF16": np.uint16}[m["dtype"]]
    x = np.frombuffer(raw, dtype=dt).reshape(m["shape"])
    if m["dtype"] == "BF16":
        x = (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32)

def unrotate(q, s):
    """q [out,in] int8 + s [out] -> [out,in] original domain (H256 self-inverse)."""
    W = q * s.reshape(-1, 1)
    out = np.empty_like(W)
    for off in range(0, W.shape[1], GROUP):
        out[:, off:off + GROUP] = W[:, off:off + GROUP] @ R
    return out

P = "layers.0."
Wqkv = unrotate(st(P + "attention.qkv.weight"), st(P + "attention.qkv.weight_scale").reshape(-1))
Wq, Wk, Wv = Wqkv[0:3840], Wqkv[3840:7680], Wqkv[7680:11520]
Wo = unrotate(st(P + "attention.out.weight"), st(P + "attention.out.weight_scale").reshape(-1))
W1 = unrotate(st(P + "feed_forward.w1.weight"), st(P + "feed_forward.w1.weight_scale").reshape(-1))
W3 = unrotate(st(P + "feed_forward.w3.weight"), st(P + "feed_forward.w3.weight_scale").reshape(-1))
W2 = unrotate(st(P + "feed_forward.w2.weight"), st(P + "feed_forward.w2.weight_scale").reshape(-1))
n1a = st(P + "attention_norm1.weight").reshape(-1)
n2a = st(P + "attention_norm2.weight").reshape(-1)
n1f = st(P + "ffn_norm1.weight").reshape(-1)
n2f = st(P + "ffn_norm2.weight").reshape(-1)
print("real weights loaded: Wqkv", Wqkv.shape, "Wo", Wo.shape, "W1", W1.shape, "W2", W2.shape, flush=True)

# interleave_ug: 32-row n-blocks of (up, gate), matching blk.c mode6 SiLU gate
nb = W1.shape[0] // 32
Wug = np.stack([W1.reshape(nb, 32, -1), W3.reshape(nb, 32, -1)], 1).reshape(2 * nb * 32, -1)
WqkvT = np.ascontiguousarray(Wqkv.T)   # [3840,11520]
WoT   = np.ascontiguousarray(Wo.T)     # [3840,3840]
WugT  = np.ascontiguousarray(Wug.T)    # [3840,20480]
WdnT  = np.ascontiguousarray(W2.T)     # [10240,3840]

x0 = np.fromfile(os.path.join(DATA, f"probe_data_x_{S}.bin"), dtype=np.float32).reshape(1, S, DIM)
mod = np.fromfile(os.path.join(DATA, f"probe_data_mod_{S}.bin"), dtype=np.float32).reshape(6, DIM)
sh_a, sc_a, gt_a, sh_f, sc_f, gt_f = [m[None, None, :] for m in mod]

def rms(x, w):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)) * w

def chain(x):
    h = rms(x, n1a) * (1.0 + sc_a) + sh_a
    qkv = h @ WqkvT
    attn_in = qkv[:, :, :DIM]
    o = attn_in @ WoT
    x2 = x + gt_a * rms(o, n2a)
    h2 = rms(x2, n1f) * (1.0 + sc_f) + sh_f
    ug = h2 @ WugT
    u, g = ug[:, :, :FFN], ug[:, :, FFN:]
    uc = np.clip(u, -80.0, 80.0)
    mid = (u / (1.0 + np.exp(-uc))) * g
    dn = mid @ WdnT
    y = x2 + gt_f * rms(dn, n2f)
    return y

golden = chain(x0).astype(np.float32)

# ---- ONNX graph ----
inits = {"Wqkv": WqkvT, "Wo": WoT, "Wug": WugT, "Wdn": WdnT,
         "n1a": n1a, "n2a": n2a, "n1f": n1f, "n2f": n2f,
         "sc_a": sc_a.ravel(), "sh_a": sh_a.ravel(), "gt_a": gt_a.ravel(),
         "sc_f": sc_f.ravel(), "sh_f": sh_f.ravel(), "gt_f": gt_f.ravel(),
         "eps": np.array(EPS, np.float32), "one": np.array(1.0, np.float32),
         "starts0": np.array([0, 0, 0], np.int64), "axes012": np.array([0, 1, 2], np.int64),
         "ends3840": np.array([1, S, DIM], np.int64),
         "ends10240": np.array([1, S, FFN], np.int64),
         "ends20480": np.array([1, S, 2 * FFN], np.int64),
         "gstart": np.array([0, 0, FFN], np.int64)}
nodes = []
def add(op, ins, outs, **kw):
    nodes.append(helper.make_node(op, ins, outs, **kw))
def rms_mod(name, xin, sc, sh, hout):
    add("Mul", [xin, xin], [name + "_sq"])
    add("ReduceMean", [name + "_sq"], [name + "_ms"], axes=[-1], keepdims=1)
    add("Add", [name + "_ms", "eps"], [name + "_mse"])
    add("Sqrt", [name + "_mse"], [name + "_rms"])
    add("Div", [xin, name + "_rms"], [name + "_nr"])
    add("Mul", [name + "_nr", "n1a"], [name + "_n"])
    add("Add", ["one", sc], [name + "_1psc"])
    add("Mul", [name + "_n", name + "_1psc"], [name + "_m"])
    add("Add", [name + "_m", sh], [hout])
def rms_norm(name, xin, w, out):
    add("Mul", [xin, xin], [name + "_sq"])
    add("ReduceMean", [name + "_sq"], [name + "_ms"], axes=[-1], keepdims=1)
    add("Add", [name + "_ms", "eps"], [name + "_mse"])
    add("Sqrt", [name + "_mse"], [name + "_rms"])
    add("Div", [xin, name + "_rms"], [name + "_nr"])
    add("Mul", [name + "_nr", w], [out])

rms_mod("a", "x", "sc_a", "sh_a", "ha")
add("MatMul", ["ha", "Wqkv"], ["qkv"])
add("Slice", ["qkv", "starts0", "ends3840", "axes012"], ["attn_in"])
add("MatMul", ["attn_in", "Wo"], ["o"])
rms_norm("on", "o", "n2a", "onorm")
add("Mul", ["gt_a", "onorm"], ["agated"])
add("Add", ["x", "agated"], ["x2"])
rms_mod("f", "x2", "sc_f", "sh_f", "hf")
add("MatMul", ["hf", "Wug"], ["ug"])
add("Slice", ["ug", "starts0", "ends10240", "axes012"], ["u"])
add("Slice", ["ug", "gstart", "ends20480", "axes012"], ["g"])
add("Sigmoid", ["u"], ["sig"])
add("Mul", ["u", "sig"], ["silu"])
add("Mul", ["silu", "g"], ["mid"])
add("MatMul", ["mid", "Wdn"], ["dn"])
rms_norm("dnrm", "dn", "n2f", "dnnorm")
add("Mul", ["gt_f", "dnnorm"], ["fgated"])
add("Add", ["x2", "fgated"], ["y"])

name = f"probe_real0_{S}"
g = helper.make_graph(
    nodes, name,
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, DIM])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, DIM])],
    [numpy_helper.from_array(v.astype(np.float32), k) for k, v in inits.items()],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
m.producer_name = "qnn-probe-real-block0"
onnx.checker.check_model(m)
onnx.save(m, os.path.join(OUT, name + ".onnx"))
golden.tofile(os.path.join(OUT, f"golden_real0_{S}.bin"))
x0.tofile(os.path.join(OUT, f"input_real0_{S}.bin"))
# Calibration draws from real activation slices (4 disjoint token ranges)
calib = []
for i in range(4):
    a = x0[:, (i * S) // 4:((i + 1) * S) // 4, :]
    if a.shape[1] < 8:
        a = x0
    p = os.path.join(OUT, f"calib_real0_{S}_{i}.raw")
    np.ascontiguousarray(a).tofile(p)
    calib.append(p)
with open(os.path.join(OUT, f"calib_real0_{S}.txt"), "w") as f:
    f.write("\n".join(calib) + "\n")
print(f"{name}: nodes={len(nodes)} x_std={x0.std():.3f} golden_std={golden.std():.3f}", flush=True)
