#!/usr/bin/env python3
"""Level-1a QNN W8A8 DiT probe: multi-MatMul + AdaLN/RMSNorm/SwiGLU/residual chain.

Follows Z-Image block0's real operator order (blk.c:376-400) and real convrot-domain
weight shapes from dit-convrot.safetensors, with Attention/RoPE isolated out:
  x[1,S,1920] -> RMSNorm+modulate -> QKV[1920,11520] -> (attn placeholder: first 3840)
              -> O[3840,1920] -> RMSNorm + gated residual
              -> RMSNorm+modulate -> UG[1920,20480] -> SwiGLU -> DN[10240,1920]
              -> RMSNorm + gated residual -> y[1,S,1920]
Weights are synthetic but match the measured dequant std of each real layer
(2.617 / 1.953 / 2.827 / 2.459), activations match the seed-8848 x_00.bin stats.
Pure fp32 IO, fixed shapes, no dynamic dims, no 5D layout, no mask.
"""
import os, sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

S = int(sys.argv[1])
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
D = 1920
EPS = 1e-6
rng = np.random.default_rng(884801 + S)

ACT = {
    384:  [(0.0090, 1.0681), (0.0058, 0.9194), (0.0036, 0.8053), (0.0024, 0.7553)],
    1152: [(0.0075, 0.5529), (0.0070, 0.5566), (0.0062, 0.5993), (0.0058, 0.7198)],
}[S]

def f16(a):
    return a.astype(np.float16).astype(np.float32)

def wmat(k, std):
    return f16(rng.normal(0.0, std, (k, D)).T.astype(np.float32))  # [D, k]

Wqkv = wmat(11520, 2.617)   # [1920, 11520]
Wo   = f16(rng.normal(0.0, 1.953, (3840, D)).astype(np.float32))  # [3840, 1920]
Wug  = wmat(20480, 2.830)   # [1920, 20480]
Wdn  = f16(rng.normal(0.0, 2.459, (10240, D)).astype(np.float32)) # [10240, 1920]

n1w = np.ones((1, D), np.float32)
n2w = np.ones((1, D), np.float32)
sc_a = f16(rng.normal(0.0, 0.3, (1, D)).astype(np.float32))
sh_a = f16(rng.normal(0.0, 0.05, (1, D)).astype(np.float32))
gt_a = f16(rng.uniform(-0.3, 0.3, (1, D)).astype(np.float32))
sc_f = f16(rng.normal(0.0, 0.3, (1, D)).astype(np.float32))
sh_f = f16(rng.normal(0.0, 0.05, (1, D)).astype(np.float32))
gt_f = f16(rng.uniform(-0.3, 0.3, (1, D)).astype(np.float32))

def rms(x, w):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)) * w

def chain(x):
    h = rms(x, n1w) * (1.0 + sc_a) + sh_a
    qkv = h @ Wqkv
    attn_in = qkv[:, :, :3840]                 # placeholder for RoPE + Attention
    o = attn_in @ Wo
    x2 = x + gt_a * rms(o, n2w)
    h2 = rms(x2, n1w) * (1.0 + sc_f) + sh_f
    ug = h2 @ Wug
    u, g = ug[:, :, :10240], ug[:, :, 10240:]
    uc = np.clip(u, -80.0, 80.0)
    mid = (u / (1.0 + np.exp(-uc))) * g        # SiLU gate
    dn = mid @ Wdn
    y = x2 + gt_f * rms(dn, n2w)
    return y

x0 = rng.normal(ACT[0][0], ACT[0][1], (1, S, D)).astype(np.float32)
outl = rng.choice(x0.size, size=max(1, x0.size // 1000), replace=False)
x0.ravel()[outl] = rng.choice([-85.0, 85.0], size=outl.size)
golden = chain(x0).astype(np.float32)

# ---- ONNX graph (opset 13) ----
inits = {
    "Wqkv": Wqkv, "Wo": Wo, "Wug": Wug, "Wdn": Wdn,
    "n1w": n1w, "n2w": n2w,
    "sc_a": sc_a, "sh_a": sh_a, "gt_a": gt_a,
    "sc_f": sc_f, "sh_f": sh_f, "gt_f": gt_f,
}
nodes = []
def add(op, ins, outs, **kw):
    nodes.append(helper.make_node(op, ins, outs, **kw))

def rms_mod(name, xin, sc, sh, hout):
    add("Mul", [xin, xin], [name + "_sq"])
    add("ReduceMean", [name + "_sq"], [name + "_ms"], axes=[-1], keepdims=1)
    add("Add", [name + "_ms", "eps"], [name + "_mse"])
    add("Sqrt", [name + "_mse"], [name + "_rms"])
    add("Div", [xin, name + "_rms"], [name + "_nr"])
    add("Mul", [name + "_nr", "n1w"], [name + "_n"])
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

inits["eps"] = np.array(EPS, np.float32)
inits["one"] = np.array(1.0, np.float32)
inits["starts0"]   = np.array([0, 0, 0], np.int64)
inits["axes012"]   = np.array([0, 1, 2], np.int64)
inits["ends3840"]  = np.array([1, S, 3840], np.int64)
inits["ends10240"] = np.array([1, S, 10240], np.int64)
inits["ends20480"] = np.array([1, S, 20480], np.int64)
inits["gstart"]    = np.array([0, 0, 10240], np.int64)

rms_mod("a", "x", "sc_a", "sh_a", "ha")
add("MatMul", ["ha", "Wqkv"], ["qkv"])
add("Slice", ["qkv", "starts0", "ends3840", "axes012"], ["attn_in"])
add("MatMul", ["attn_in", "Wo"], ["o"])
rms_norm("on", "o", "n2w", "onorm")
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
rms_norm("dnrm", "dn", "n2w", "dnnorm")
add("Mul", ["gt_f", "dnnorm"], ["fgated"])
add("Add", ["x2", "fgated"], ["y"])

g = helper.make_graph(
    nodes, f"probe_l1a_{S}",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, D])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, D])],
    [numpy_helper.from_array(v.astype(np.float32), k) for k, v in inits.items()],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
m.producer_name = "qnn-probe-l1a"
onnx.checker.check_model(m)
name = f"probe_l1a_{S}"
onnx.save(m, os.path.join(OUT, name + ".onnx"))
golden.tofile(os.path.join(OUT, f"golden_{S}.bin"))
x0.tofile(os.path.join(OUT, f"input_{S}.bin"))
calib = []
for i, (mu, sd) in enumerate(ACT):
    a = rng.normal(mu, sd, (1, S, D)).astype(np.float32)
    o = rng.choice(a.size, size=max(1, a.size // 1000), replace=False)
    a.ravel()[o] = rng.choice([-85.0, 85.0], size=o.size)
    p = os.path.join(OUT, f"calib_{S}_{i}.raw")
    a.tofile(p)
    calib.append(p)
with open(os.path.join(OUT, f"calib_{S}.txt"), "w") as f:
    f.write("\n".join(calib) + "\n")
print(f"{name}: nodes={len(nodes)} golden_std={golden.std():.3f} calib={len(calib)}")
