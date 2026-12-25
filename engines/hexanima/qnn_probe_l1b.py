#!/usr/bin/env python3
"""Level-1b isolated DiT RoPE / QKV-split / Attention subgraphs on v69 QNN W8A8.

Three separate fixed-shape 1-input/1-output graphs so finalize rejections pinpoint
the exact op family (no RoPE+Attention mixed in one ONNX):
  rope:      x[1,S,3840]    -> 30 heads x 128 -> precomputed cos/sin pair rotation -> y[1,S,3840]
  qkv_split: qkv[1,S,11520] -> Q/K/V split -> head reshape -> RoPE on Q,K -> concat -> y[1,S,11520]
  attn:      qkv[1,S,11520] -> Q/K/V split -> head-batched Q@K^T -> scale -> Softmax -> P@V -> y[1,S,3840]

No dynamic shape, no 5D layout, no mask, no trig ops (cos/sin precomputed as const).
Naming: probe_l1b_<part>_<S>.bin -> input_l1b_<part>_<S>.bin / golden_l1b_<part>_<S>.bin
"""
import os, sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

PART = sys.argv[1]
S = int(sys.argv[2])
OUT = sys.argv[3]
NH, HD = 30, 128
D = NH * HD
TAG = f"l1b_{PART}_{S}"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(884802 + S + {"rope": 0, "qkv_split": 1, "attn": 2}[PART])

name = f"probe_{TAG}"
inits, nodes = {}, []
def add(op, ins, outs, **kw):
    nodes.append(helper.make_node(op, ins, outs, **kw))
def ini(k, v):
    inits[k] = np.asarray(v)
    return k

def slice_last(src, st, en, out):
    ini("s_" + out, np.array([0, 0, st], np.int64))
    ini("e_" + out, np.array([1, S, en], np.int64))
    ini("ax_" + out, np.array([0, 1, 2], np.int64))
    add("Slice", [src, "s_" + out, "e_" + out, "ax_" + out], [out])

def slice4_last(src4, st, en, out):
    ini("s4_" + out, np.array([0, 0, 0, st], np.int64))
    ini("e4_" + out, np.array([1, S, NH, en], np.int64))
    ini("ax4_" + out, np.array([0, 1, 2, 3], np.int64))
    add("Slice", [src4, "s4_" + out, "e4_" + out, "ax4_" + out], [out])

# Precomputed cos/sin table matching Z-Image's 3D (t+1,0,0) axis-0 RoPE ids.
cos_t = np.cos(np.linspace(0, 4 * np.pi, S, dtype=np.float32))
sin_t = np.sin(np.linspace(0, 4 * np.pi, S, dtype=np.float32))
COS = np.broadcast_to(cos_t[:, None, None], (S, NH, HD // 2)).copy()[None, ...].astype(np.float32)
SIN = np.broadcast_to(sin_t[:, None, None], (S, NH, HD // 2)).copy()[None, ...].astype(np.float32)

def rope_on_4d(src4, prefix):
    """Rotate [1,S,NH,HD] with precomputed cos/sin -> [1,S,NH,HD] as prefix_out."""
    slice4_last(src4, 0, HD // 2, prefix + "_a")
    slice4_last(src4, HD // 2, HD, prefix + "_b")
    add("Mul", [prefix + "_a", "cos"], [prefix + "_ac"])
    add("Mul", [prefix + "_b", "sin"], [prefix + "_bs"])
    add("Sub", [prefix + "_ac", prefix + "_bs"], [prefix + "_r0"])
    add("Mul", [prefix + "_b", "cos"], [prefix + "_bc"])
    add("Mul", [prefix + "_a", "sin"], [prefix + "_as"])
    add("Add", [prefix + "_bc", prefix + "_as"], [prefix + "_r1"])
    add("Concat", [prefix + "_r0", prefix + "_r1"], [prefix + "_rot"], axis=-1)

def np_rope(a4):
    a, b = a4[..., :HD // 2], a4[..., HD // 2:]
    return np.concatenate([a * COS - b * SIN, b * COS + a * SIN], axis=-1)

ini("shape4", np.array([1, S, NH, HD], np.int64))
ini("cos", COS)
ini("sin", SIN)

if PART == "rope":
    x0 = rng.normal(0.0, 2.6, (1, S, D)).astype(np.float32)
    golden = np_rope(x0.reshape(1, S, NH, HD)).reshape(1, S, D).astype(np.float32)
    ini("shapef", np.array([1, S, D], np.int64))
    add("Reshape", ["x", "shape4"], ["x4"])
    rope_on_4d("x4", "r")
    add("Reshape", ["r_rot", "shapef"], ["y"])
    in_shape, out_shape = [1, S, D], [1, S, D]

elif PART == "qkv_split":
    qkv = rng.normal(0.0, 2.6, (1, S, 3 * D)).astype(np.float32)
    q4, k4, v4 = [qkv[:, :, i * D:(i + 1) * D].reshape(1, S, NH, HD) for i in range(3)]
    qr, kr = np_rope(q4), np_rope(k4)
    golden = np.concatenate([qr, kr, v4], axis=-1).reshape(1, S, 3 * D).astype(np.float32)
    ini("shape3d", np.array([1, S, 3 * D], np.int64))
    for st, en, tag in [(0, D, "q"), (D, 2 * D, "k"), (2 * D, 3 * D, "v")]:
        slice_last("x", st, en, tag + "_f")
        add("Reshape", [tag + "_f", "shape4"], [tag + "_4"])
    rope_on_4d("q_4", "q")
    rope_on_4d("k_4", "k")
    add("Concat", ["q_rot", "k_rot", "v_4"], ["y4"], axis=-1)
    add("Reshape", ["y4", "shape3d"], ["y"])
    in_shape, out_shape = [1, S, 3 * D], [1, S, 3 * D]

elif PART == "attn":
    qkv = rng.normal(0.0, 2.6, (1, S, 3 * D)).astype(np.float32)
    q, k, v = [qkv[:, :, i * D:(i + 1) * D].reshape(1, S, NH, HD).transpose(0, 2, 1, 3)
               for i in range(3)]
    sc = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(HD)
    sc = sc - sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc); pr /= pr.sum(axis=-1, keepdims=True)
    np.save(os.path.join(OUT, f"probs_{TAG}.npy"), pr)  # CPU golden attention distribution
    golden = np.matmul(pr, v).transpose(0, 2, 1, 3).reshape(1, S, D).astype(np.float32)

    ini("shape3", np.array([NH, S, HD], np.int64))
    ini("shape4h", np.array([1, NH, S, HD], np.int64))
    ini("shapef", np.array([1, S, D], np.int64))
    ini("scale", np.array(1.0 / np.sqrt(HD), np.float32))
    for st, en, tag in [(0, D, "q"), (D, 2 * D, "k"), (2 * D, 3 * D, "v")]:
        slice_last("x", st, en, tag + "_f")
        add("Reshape", [tag + "_f", "shape4"], [tag + "_4"])
        add("Transpose", [tag + "_4"], [tag + "_h"], perm=[0, 2, 1, 3])
        add("Reshape", [tag + "_h", "shape3"], [tag + "_3"])
    add("Transpose", ["k_3"], ["kt_3"], perm=[0, 2, 1])
    add("MatMul", ["q_3", "kt_3"], ["sc"])
    add("Mul", ["sc", "scale"], ["scaled"])
    add("Softmax", ["scaled"], ["probs"], axis=-1)
    add("MatMul", ["probs", "v_3"], ["ctx3"])
    add("Reshape", ["ctx3", "shape4h"], ["ctx4h"])
    add("Transpose", ["ctx4h"], ["ctx4"], perm=[0, 2, 1, 3])
    add("Reshape", ["ctx4", "shapef"], ["y"])
    in_shape, out_shape = [1, S, 3 * D], [1, S, D]
else:
    raise SystemExit("part must be rope, qkv_split or attn")

g = helper.make_graph(
    nodes, name,
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)],
    [numpy_helper.from_array(v, k) for k, v in inits.items()],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
m.producer_name = f"qnn-probe-l1b-{PART}"
onnx.checker.check_model(m)
onnx.save(m, os.path.join(OUT, name + ".onnx"))
golden.tofile(os.path.join(OUT, f"golden_{TAG}.bin"))
if PART != "rope":
    x0 = qkv
x0.tofile(os.path.join(OUT, f"input_{TAG}.bin"))
calib = []
for i in range(4):
    a = rng.normal(0.0, 2.6, in_shape).astype(np.float32)
    p = os.path.join(OUT, f"calib_{TAG}_{i}.raw")
    a.tofile(p)
    calib.append(p)
with open(os.path.join(OUT, f"calib_{TAG}.txt"), "w") as f:
    f.write("\n".join(calib) + "\n")
print(f"{name}: nodes={len(nodes)} golden_std={golden.std():.3f} in={in_shape} out={out_shape}")
