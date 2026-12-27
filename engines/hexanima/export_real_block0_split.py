#!/usr/bin/env python3
"""Real-weight block0 split export: QNN pre(x->qkv) and QNN post(attn_in,x->y).

Matches our runner's hybrid path (026-zimage-qnn-mix.patch):
  host x32 -> qnn_pre_<S>.bin -> M_Q/M_K/M_V crouton -> blk.c M_MODE=31 (RoPE+Attn)
  -> M_O crouton -> qnn_post_<S>.bin -> x32 result
Weights are layer0 of martin-rizzo/Z-Image-Turbo-INT8-ConvRot-ComfyUI fetched by
HTTP Range (same H256 dequant_unrotate as export_int8convrot.py); activations are
the real seed-8848 x_00.bin + mod_00.bin uploaded as probe_data_*.bin.
"""
import json, os, sys, urllib.request
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

S = int(sys.argv[1])
OUT = sys.argv[2]
DATA = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
URL = ("https://huggingface.co/martin-rizzo/Z-Image-Turbo-INT8-ConvRot-ComfyUI/"
       "resolve/main/z_image_turbo_int8_convrot_bf16emixed.safetensors")
DIM, FFN, GROUP, EPS = 3840, 10240, 256, 1e-5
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

P = "layers.0."
Wqkv = unrotate(st(P + "attention.qkv.weight"), st(P + "attention.qkv.weight_scale").reshape(-1))
Wo = unrotate(st(P + "attention.out.weight"), st(P + "attention.out.weight_scale").reshape(-1))
W1 = unrotate(st(P + "feed_forward.w1.weight"), st(P + "feed_forward.w1.weight_scale").reshape(-1))
W3 = unrotate(st(P + "feed_forward.w3.weight"), st(P + "feed_forward.w3.weight_scale").reshape(-1))
W2 = unrotate(st(P + "feed_forward.w2.weight"), st(P + "feed_forward.w2.weight_scale").reshape(-1))
n1a = st(P + "attention_norm1.weight").reshape(-1)
n2a = st(P + "attention_norm2.weight").reshape(-1)
n1f = st(P + "ffn_norm1.weight").reshape(-1)
n2f = st(P + "ffn_norm2.weight").reshape(-1)
nb = W1.shape[0] // 32
Wug = np.stack([W1.reshape(nb, 32, -1), W3.reshape(nb, 32, -1)], 1).reshape(2 * nb * 32, -1)
WqkvT = np.ascontiguousarray(Wqkv.T)
WoT = np.ascontiguousarray(Wo.T)
WugT = np.ascontiguousarray(Wug.T)
WdnT = np.ascontiguousarray(W2.T)
print("real layer0 weights loaded", flush=True)

xp = os.path.join(DATA, f"probe_data_x_{S}.bin")
mp = os.path.join(DATA, f"probe_data_mod_{S}.bin")
if not os.path.isfile(xp) and S == 4224:
    # 1024² full-res calibration distribution: tile the real seed-8848 1152-token
    # trajectory (Web upload limit is 25 MB/file, so generate it in CI).
    x1152 = np.fromfile(os.path.join(DATA, "probe_data_x_1152.bin"), dtype=np.float32).reshape(1152, DIM)
    np.concatenate([x1152, x1152, x1152, x1152], 0)[:S].tofile(xp)
if not os.path.isfile(mp) and S == 4224:
    np.fromfile(os.path.join(DATA, "probe_data_mod_1152.bin"), dtype=np.float32).tofile(mp)
x0 = np.fromfile(xp, dtype=np.float32).reshape(1, S, DIM)
mod = np.fromfile(mp, dtype=np.float32).reshape(6, DIM)
sh_a, sc_a, gt_a, sh_f, sc_f, gt_f = [m[None, None, :] for m in mod]

def rms_nodes(name, xin, w, out):
    return [helper.make_node("Mul", [xin, xin], [name + "_sq"]),
            helper.make_node("ReduceMean", [name + "_sq"], [name + "_ms"], axes=[-1], keepdims=1),
            helper.make_node("Add", [name + "_ms", "eps"], [name + "_mse"]),
            helper.make_node("Sqrt", [name + "_mse"], [name + "_rms"]),
            helper.make_node("Div", [xin, name + "_rms"], [name + "_nr"]),
            helper.make_node("Mul", [name + "_nr", w], [out])]

def rms_mod_nodes(name, xin, w, sc, sh, out):
    return rms_nodes(name, xin, w, name + "_n") + [
        helper.make_node("Add", ["one", sc], [name + "_1psc"]),
        helper.make_node("Mul", [name + "_n", name + "_1psc"], [name + "_m"]),
        helper.make_node("Add", [name + "_m", sh], [out])]

def write_model(nodes, name, ins, outs, inits, calib_x, ninputs=1):
    g = helper.make_graph(nodes, name, ins, outs,
                          [numpy_helper.from_array(v, k) for k, v in inits.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    m.producer_name = "qnn-probe-real-block0-split"
    onnx.checker.check_model(m)
    onnx.save(m, os.path.join(OUT, name + ".onnx"))
    calib = []
    for i in range(4):
        a = calib_x[:, (i * S) // 4:((i + 1) * S) // 4, :]
        if a.shape[1] < 8: a = calib_x
        p = os.path.join(OUT, f"calib_{name}_{i}.raw")
        np.ascontiguousarray(a).tofile(p)
        # QAIRT --input_list: one line per calibration draw, one path per graph input.
        calib.append(" ".join([p] * ninputs))
    with open(os.path.join(OUT, f"calib_{name}.txt"), "w") as f:
        f.write("\n".join(calib) + "\n")
    print(f"{name}: nodes={len(nodes)} ninputs={ninputs}", flush=True)

base_inits = {"eps": np.array(EPS, np.float32), "one": np.array(1.0, np.float32),
              "starts0": np.array([0, 0, 0], np.int64), "axes012": np.array([0, 1, 2], np.int64),
              "ends3840": np.array([1, S, DIM], np.int64),
              "ends10240": np.array([1, S, FFN], np.int64),
              "ends20480": np.array([1, S, 2 * FFN], np.int64),
              "gstart": np.array([0, 0, FFN], np.int64)}

# --- qnn_pre: x -> qkv ---
pre_inits = dict(base_inits, Wqkv=WqkvT, n1a=n1a,
                 sc_a=sc_a.ravel(), sh_a=sh_a.ravel())
pre_nodes = rms_mod_nodes("a", "x", "n1a", "sc_a", "sh_a", "ha")
pre_nodes.append(helper.make_node("MatMul", ["ha", "Wqkv"], ["qkv"]))
write_model(pre_nodes, f"qnn_pre_{S}",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, DIM])],
            [helper.make_tensor_value_info("qkv", TensorProto.FLOAT, [1, S, 3 * DIM])],
            pre_inits, x0)

# --- qnn_post: attn_in + x -> y ---
post_inits = dict(base_inits, Wo=WoT, Wug=WugT, Wdn=WdnT,
                  n2a=n2a, n1f=n1f, n2f=n2f,
                  gt_a=gt_a.ravel(), sc_f=sc_f.ravel(), sh_f=sh_f.ravel(), gt_f=gt_f.ravel())
post_nodes = [helper.make_node("MatMul", ["attn_in", "Wo"], ["o"])]
post_nodes += rms_nodes("on", "o", "n2a", "onorm")
post_nodes += [helper.make_node("Mul", ["gt_a", "onorm"], ["agated"]),
               helper.make_node("Add", ["x", "agated"], ["x2"])]
post_nodes += rms_mod_nodes("f", "x2", "n1f", "sc_f", "sh_f", "hf")
post_nodes += [helper.make_node("MatMul", ["hf", "Wug"], ["ug"]),
               helper.make_node("Slice", ["ug", "starts0", "ends10240", "axes012"], ["u"]),
               helper.make_node("Slice", ["ug", "gstart", "ends20480", "axes012"], ["g"]),
               helper.make_node("Sigmoid", ["u"], ["sig"]),
               helper.make_node("Mul", ["u", "sig"], ["silu"]),
               helper.make_node("Mul", ["silu", "g"], ["mid"]),
               helper.make_node("MatMul", ["mid", "Wdn"], ["dn"])]
post_nodes += rms_nodes("dnrm", "dn", "n2f", "dnnorm")
post_nodes += [helper.make_node("Mul", ["gt_f", "dnnorm"], ["fgated"]),
               helper.make_node("Add", ["x2", "fgated"], ["y"])]
write_model(post_nodes, f"qnn_post_{S}",
            [helper.make_tensor_value_info("attn_in", TensorProto.FLOAT, [1, S, DIM]),
             helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, DIM])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, DIM])],
            post_inits, x0, ninputs=2)
