#!/usr/bin/env python3
"""Full QNN DiT block0 (incl. RoPE + Attention), real layer0 weights.

Unlike 026's hybrid split (which interleaved QNN with the HMX mega skel and hit
v69's QNN/HMX mutual exclusion), this graph runs the ENTIRE Z-Image block on
QNN HTP W8A8: norm+AdaLN -> QKV -> QK-norm -> RoPE -> Attn -> O -> FFN -> residual.
cos/sin/mod/gain are baked as constants for the fixed-shape probe; in the final
runner they become graph inputs.
"""
import json, os, sys, urllib.request
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

S = int(sys.argv[1])
OUT = sys.argv[2]
DATA = sys.argv[3]
DYNAMIC = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # 1: mod/cos/sin as graph inputs
BLK = int(sys.argv[5]) if len(sys.argv) > 5 else 0
TAG = "full0" if (BLK == 0 and DYNAMIC == 0) else f"b{BLK:02d}"
os.makedirs(OUT, exist_ok=True)
URL = ("https://huggingface.co/martin-rizzo/Z-Image-Turbo-INT8-ConvRot-ComfyUI/"
       "resolve/main/z_image_turbo_int8_convrot_bf16emixed.safetensors")
DIM, FFN, GROUP, EPS = 3840, 10240, 256, 1e-5
NHEAD, HD = 30, 128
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

hlen = int.from_bytes(range_get(0, 7), "little")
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
    W = q * s.reshape(-1, 1)
    out = np.empty_like(W)
    for off in range(0, W.shape[1], GROUP):
        out[:, off:off + GROUP] = W[:, off:off + GROUP] @ R
    return out

P = f"layers.{BLK}."
Wqkv = unrotate(st(P + "attention.qkv.weight"), st(P + "attention.qkv.weight_scale").reshape(-1))
Wo = unrotate(st(P + "attention.out.weight"), st(P + "attention.out.weight_scale").reshape(-1))
W1 = unrotate(st(P + "feed_forward.w1.weight"), st(P + "feed_forward.w1.weight_scale").reshape(-1))
W3 = unrotate(st(P + "feed_forward.w3.weight"), st(P + "feed_forward.w3.weight_scale").reshape(-1))
W2 = unrotate(st(P + "feed_forward.w2.weight"), st(P + "feed_forward.w2.weight_scale").reshape(-1))
n1a = st(P + "attention_norm1.weight").reshape(-1)
n2a = st(P + "attention_norm2.weight").reshape(-1)
n1f = st(P + "ffn_norm1.weight").reshape(-1)
n2f = st(P + "ffn_norm2.weight").reshape(-1)
gain = np.fromfile(os.path.join(DATA, f"probe_data_gain_{BLK:02d}.bin"), dtype=np.float32)
qg, kg = gain[0:128], gain[128:256]
assert np.allclose(gain[256:256 + DIM], n1a) or n1a.size == 1, "gain/n1a mismatch"

nb = W1.shape[0] // 32
Wug = np.stack([W1.reshape(nb, 32, -1), W3.reshape(nb, 32, -1)], 1).reshape(2 * nb * 32, -1)
xp = os.path.join(DATA, f"probe_data_x_{S}.bin")
if not os.path.isfile(xp) and S == 4224:
    x1152 = np.fromfile(os.path.join(DATA, "probe_data_x_1152.bin"), dtype=np.float32).reshape(1152, DIM)
    np.concatenate([x1152, x1152, x1152, x1152], 0)[:S].tofile(xp)
x0 = np.fromfile(xp, dtype=np.float32).reshape(1, S, DIM)
mp = os.path.join(DATA, f"probe_data_mod_{S}.bin")
if not os.path.isfile(mp) and S == 4224:
    np.fromfile(os.path.join(DATA, "probe_data_mod_1152.bin"), dtype=np.float32).tofile(mp)
mod = np.fromfile(mp, dtype=np.float32).reshape(6, DIM)
cos = np.fromfile(os.path.join(DATA, f"probe_data_cos_{S}.bin"), dtype=np.float32).reshape(S, 64)
sin = np.fromfile(os.path.join(DATA, f"probe_data_sin_{S}.bin"), dtype=np.float32).reshape(S, 64)
sh_a, sc_a, gt_a, sh_f, sc_f, gt_f = [m[None, None, :] for m in mod]

# ---- CPU golden (exact same graph) ----
def rms(x, w):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)) * w

def golden(x):
    h = rms(x, n1a) * (1.0 + sc_a) + sh_a
    qkv = h @ Wqkv.T
    q = qkv[:, :, :DIM].reshape(1, S, NHEAD, HD)
    k = qkv[:, :, DIM:2 * DIM].reshape(1, S, NHEAD, HD)
    v = qkv[:, :, 2 * DIM:].reshape(1, S, NHEAD, HD)
    q = q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + EPS) * qg.reshape(1, 1, 1, HD)
    k = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + EPS) * kg.reshape(1, 1, 1, HD)
    c = cos[:, None, :]; s = sin[:, None, :]
    q = np.concatenate([q[:, :, :, :64] * c - q[:, :, :, 64:] * s,
                        q[:, :, :, :64] * s + q[:, :, :, 64:] * c], axis=-1)
    k = np.concatenate([k[:, :, :, :64] * c - k[:, :, :, 64:] * s,
                        k[:, :, :, :64] * s + k[:, :, :, 64:] * c], axis=-1)
    qt = q.transpose(0, 2, 1, 3); kt = k.transpose(0, 2, 3, 1); vt = v.transpose(0, 2, 1, 3)
    sc = (qt @ kt) / np.sqrt(HD)
    sc = sc - sc.max(axis=-1, keepdims=True)
    p = np.exp(sc); p = p / p.sum(axis=-1, keepdims=True)
    attn = (p @ vt).transpose(0, 2, 1, 3).reshape(1, S, DIM)
    o = attn @ Wo.T
    x2 = x + gt_a * rms(o, n2a)
    h2 = rms(x2, n1f) * (1.0 + sc_f) + sh_f
    ug = h2 @ Wug.T
    u, g = ug[:, :, :FFN], ug[:, :, FFN:]
    mid = (u / (1.0 + np.exp(-np.clip(u, -80.0, 80.0)))) * g
    dn = mid @ W2.T
    return x2 + gt_f * rms(dn, n2f)

gld = golden(x0).astype(np.float32)
gld.tofile(os.path.join(OUT, f"golden_{TAG}_{S}.bin"))
x0.tofile(os.path.join(OUT, f"input_{TAG}_{S}.bin"))
print(f"golden_{TAG}_{S}: std={gld.std():.4f} max={np.abs(gld).max():.2f}", flush=True)

# ---- ONNX graph ----
inits = {
    "Wqkv": np.ascontiguousarray(Wqkv.T), "Wo": np.ascontiguousarray(Wo.T),
    "Wug": np.ascontiguousarray(Wug.T), "Wdn": np.ascontiguousarray(W2.T),
    "n1a": n1a, "n2a": n2a, "n1f": n1f, "n2f": n2f, "qg": qg, "kg": kg,
    "eps": np.array(EPS, np.float32), "one": np.array(1.0, np.float32),
    "scale": np.array(1.0 / np.sqrt(HD), np.float32),
    "shp_bhsd": np.array([1, S, NHEAD, HD], np.int64),
    "shp_bhdn": np.array([1, NHEAD, S, HD], np.int64),
    "shp_bsd": np.array([1, S, DIM], np.int64),
    "starts0": np.array([0, 0, 0], np.int64), "axes012": np.array([0, 1, 2], np.int64),
    "ends3840": np.array([1, S, DIM], np.int64),
    "ends11520": np.array([1, S, 3 * DIM], np.int64),
    "ends10240": np.array([1, S, FFN], np.int64),
    "ends20480": np.array([1, S, 2 * FFN], np.int64),
    "gstart": np.array([0, 0, FFN], np.int64),
    "starts_c0": np.array([0, 0, 0, 0], np.int64), "axes0123": np.array([0, 1, 2, 3], np.int64),
    "ends_c64": np.array([1, S, NHEAD, 64], np.int64),
    "starts_c64": np.array([0, 0, 0, 64], np.int64),
    "ends_c128": np.array([1, S, NHEAD, 128], np.int64),
}
nodes = []
def add(op, ins, outs, **kw):
    nodes.append(helper.make_node(op, ins, outs, **kw))

def slice3(src, st, en, out):
    # QAIRT converter dislikes sharing the same starts/axes initializer across
    # multiple Slice nodes; emit unique constants for each.
    inits["st_" + out] = np.array(st, np.int64)
    inits["en_" + out] = np.array(en, np.int64)
    inits["ax_" + out] = np.array([0, 1, 2], np.int64)
    add("Slice", [src, "st_" + out, "en_" + out, "ax_" + out], [out])

def slice4(src, st, en, out):
    inits["st_" + out] = np.array(st, np.int64)
    inits["en_" + out] = np.array(en, np.int64)
    inits["ax_" + out] = np.array([0, 1, 2, 3], np.int64)
    add("Slice", [src, "st_" + out, "en_" + out, "ax_" + out], [out])

def rms_nodes(name, xin, w, out):
    add("Mul", [xin, xin], [name + "_sq"])
    add("ReduceMean", [name + "_sq"], [name + "_ms"], axes=[-1], keepdims=1)
    add("Add", [name + "_ms", "eps"], [name + "_mse"])
    add("Sqrt", [name + "_mse"], [name + "_rms"])
    add("Div", [xin, name + "_rms"], [name + "_nr"])
    add("Mul", [name + "_nr", w], [out])

def rms_mod_nodes(name, xin, w, sc, sh, out):
    rms_nodes(name, xin, w, name + "_n")
    add("Add", ["one", sc], [name + "_1psc"])
    add("Mul", [name + "_n", name + "_1psc"], [name + "_m"])
    add("Add", [name + "_m", sh], [out])

if DYNAMIC:
    # cos/sin/mod are graph inputs; putting them in `inits` too makes ONNX/QNN
    # treat them as baked constants and drop the 3 dynamic inputs.
    # split the 6-slot modulation vector into named scalars
    for nm, sl in [("sh_a", 0), ("sc_a", 1), ("gt_a", 2), ("sh_f", 3), ("sc_f", 4), ("gt_f", 5)]:
        add("Slice", ["mod", "ms_" + nm, "me_" + nm, "ma_" + nm], [nm])
        inits["ms_" + nm] = np.array([sl * DIM], np.int64)
        inits["me_" + nm] = np.array([(sl + 1) * DIM], np.int64)
        inits["ma_" + nm] = np.array([0], np.int64)
else:
    inits["cos"] = np.broadcast_to(cos[:, None, :], (S, NHEAD, 64)).copy()
    inits["sin"] = np.broadcast_to(sin[:, None, :], (S, NHEAD, 64)).copy()
    inits["sc_a"] = sc_a.ravel(); inits["sh_a"] = sh_a.ravel(); inits["gt_a"] = gt_a.ravel()
    inits["sc_f"] = sc_f.ravel(); inits["sh_f"] = sh_f.ravel(); inits["gt_f"] = gt_f.ravel()

# input norm + QKV
rms_mod_nodes("a", "x", "n1a", "sc_a", "sh_a", "ha")
add("MatMul", ["ha", "Wqkv"], ["qkv"])
slice3("qkv", [0,0,0], [1,S,DIM], "qf")
slice3("qkv", [0,0,DIM], [1,S,2*DIM], "kf")
slice3("qkv", [0,0,2*DIM], [1,S,3*DIM], "vf")
add("Reshape", ["qf", "shp_bhsd"], ["q4"])
add("Reshape", ["kf", "shp_bhsd"], ["k4"])
add("Reshape", ["vf", "shp_bhsd"], ["v4"])
# per-head QK norm
rms_nodes("qn", "q4", "qg", "qn4")
rms_nodes("kn", "k4", "kg", "kn4")
# RoPE (split-half)
slice4("qn4", [0,0,0,0], [1,S,NHEAD,64], "qa")
slice4("qn4", [0,0,0,64], [1,S,NHEAD,128], "qb")
add("Mul", ["qa", "cos"], ["qa_c"]); add("Mul", ["qb", "sin"], ["qb_s"])
add("Mul", ["qa", "sin"], ["qa_s"]); add("Mul", ["qb", "cos"], ["qb_c"])
add("Sub", ["qa_c", "qb_s"], ["ro_qa"]); add("Add", ["qa_s", "qb_c"], ["ro_qb"])
add("Concat", ["ro_qa", "ro_qb"], ["qr"], axis=3)
slice4("kn4", [0,0,0,0], [1,S,NHEAD,64], "ka")
slice4("kn4", [0,0,0,64], [1,S,NHEAD,128], "kb")
add("Mul", ["ka", "cos"], ["ka_c"]); add("Mul", ["kb", "sin"], ["kb_s"])
add("Mul", ["ka", "sin"], ["ka_s"]); add("Mul", ["kb", "cos"], ["kb_c"])
add("Sub", ["ka_c", "kb_s"], ["ro_ka"]); add("Add", ["ka_s", "kb_c"], ["ro_kb"])
add("Concat", ["ro_ka", "ro_kb"], ["kr"], axis=3)
# Attention [1,30,S,128]
add("Transpose", ["qr"], ["qh"], perm=[0, 2, 1, 3])
add("Transpose", ["kr"], ["kh"], perm=[0, 2, 1, 3])
add("Transpose", ["v4"], ["vh"], perm=[0, 2, 1, 3])
add("Transpose", ["kh"], ["kht"], perm=[0, 1, 3, 2])
add("MatMul", ["qh", "kht"], ["scores"])
add("Mul", ["scores", "scale"], ["scores_s"])
add("Softmax", ["scores_s"], ["probs"], axis=-1)
add("MatMul", ["probs", "vh"], ["attnh"])
add("Transpose", ["attnh"], ["attns"], perm=[0, 2, 1, 3])
add("Reshape", ["attns", "shp_bsd"], ["attn_in"])
# O + residual + FFN
add("MatMul", ["attn_in", "Wo"], ["o"])
rms_nodes("on", "o", "n2a", "onorm")
add("Mul", ["gt_a", "onorm"], ["agated"])
add("Add", ["x", "agated"], ["x2"])
rms_mod_nodes("f", "x2", "n1f", "sc_f", "sh_f", "hf")
add("MatMul", ["hf", "Wug"], ["ug"])
slice3("ug", [0,0,0], [1,S,FFN], "u")
slice3("ug", [0,0,FFN], [1,S,2*FFN], "g")
add("Sigmoid", ["u"], ["sig"])
add("Mul", ["u", "sig"], ["silu"])
add("Mul", ["silu", "g"], ["mid"])
add("MatMul", ["mid", "Wdn"], ["dn"])
rms_nodes("dnrm", "dn", "n2f", "dnnorm")
add("Mul", ["gt_f", "dnnorm"], ["fgated"])
add("Add", ["x2", "fgated"], ["y"])

inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, DIM])]
if DYNAMIC:
    inputs += [helper.make_tensor_value_info("mod", TensorProto.FLOAT, [6 * DIM]),
               helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, S, NHEAD, 64]),
               helper.make_tensor_value_info("sin", TensorProto.FLOAT, [1, S, NHEAD, 64])]
g = helper.make_graph(
    nodes, f"{TAG}_{S}",
    inputs,
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, DIM])],
    [numpy_helper.from_array(v, k) for k, v in inits.items()])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
m.producer_name = "qnn-probe-real-block0-full"
onnx.checker.check_model(m)
name = f"{TAG}_{S}"
onnx.save(m, os.path.join(OUT, name + ".onnx"))
with open(os.path.join(OUT, f"calib_{name}.txt"), "w") as f:
    for i in range(4):
        a = x0[:, (i * S) // 4:((i + 1) * S) // 4, :]
        if a.shape[1] < 8: a = x0
        p = os.path.join(OUT, f"calib_{name}_{i}.raw")
        np.ascontiguousarray(a).tofile(p)
        if DYNAMIC:
            # QAIRT --input_list: one line per calibration draw, one path per graph input
            # (space-separated, in graph input order: x mod cos sin).
            s = a.shape[1]
            pm = os.path.join(OUT, f"calib_{name}_{i}_mod.raw")
            pc = os.path.join(OUT, f"calib_{name}_{i}_cos.raw")
            ps = os.path.join(OUT, f"calib_{name}_{i}_sin.raw")
            np.ascontiguousarray(mod.reshape(6 * DIM)).tofile(pm)
            np.ascontiguousarray(np.broadcast_to(cos[:s, None, :], (s, NHEAD, 64))).tofile(pc)
            np.ascontiguousarray(np.broadcast_to(sin[:s, None, :], (s, NHEAD, 64))).tofile(ps)
            # Use explicit name:=path form: QAIRT may reorder DLC inputs (mod became input 0).
            f.write(" ".join(["x:=" + p, "mod:=" + pm, "cos:=" + pc, "sin:=" + ps]) + "\n")
        else:
            f.write(p + "\n")
print(f"{name}: nodes={len(nodes)}", flush=True)
