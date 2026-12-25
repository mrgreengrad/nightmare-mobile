#!/usr/bin/env python3
"""Level-0 QNN W8A8 DiT probe: ONE MatMul from a Z-Image-Turbo FFN-up projection.

Shape [1, S, 1920] x [1920, 10240] -> [1, S, 10240], fixed S in {384, 1152}.
  * 384  = first 4 (LOWRES) steps of the seed-8848 8-step trajectory
  * 1152 = last 4 (full-res) steps, which carry ~71% of main30 runtime
Weight std and activation mean/std/outlier tail match the real DiT layer-0
(layers.0.feed_forward.w1.weight_scale mean 0.0916, q8 absmean 24.78 -> dequant
std 2.81; x_00.bin from tc_study -> mean 0.006, std 0.55..1.07, max ~85).
No dynamic shape, no 5D layout, no mask: pure MatMul so finalize rejections
point straight at v69 HTP's W8A8 MatMul support.
"""
import os, sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

S = int(sys.argv[1])
OUT = sys.argv[2]
K, N = 1920, 10240
os.makedirs(OUT, exist_ok=True)

# Activation stats measured from step{0..7}/x_00.bin (first 1920 dims), seed 8848.
ACT = {
    384:  [(0.0090, 1.0681), (0.0058, 0.9194), (0.0036, 0.8053), (0.0024, 0.7553)],
    1152: [(0.0075, 0.5529), (0.0070, 0.5566), (0.0062, 0.5993), (0.0058, 0.7198)],
}[S]

rng = np.random.default_rng(8848)
W = (rng.normal(0.0, 2.8105, (K, N)).astype(np.float16)).astype(np.float32)
x0 = (rng.normal(ACT[0][0], ACT[0][1], (1, S, K)).astype(np.float32))
# Inject a 0.1% outlier tail matching real x_00.bin (max ~85)
outliers = rng.choice(x0.size, size=max(1, x0.size // 1000), replace=False)
x0.ravel()[outliers] = rng.choice([-85.0, 85.0], size=outliers.size)
golden = (x0.astype(np.float32) @ W).astype(np.float32)

name = f"probe_{S}"
g = helper.make_graph(
    [helper.make_node("MatMul", ["x", "W"], ["y"])],
    name,
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, S, K])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, S, N])],
    [numpy_helper.from_array(W, "W")],
)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
m.producer_name = "qnn-probe-level0"
onnx.checker.check_model(m)
onnx.save(m, os.path.join(OUT, name + ".onnx"))
golden.tofile(os.path.join(OUT, f"golden_{S}.bin"))
x0.tofile(os.path.join(OUT, f"input_{S}.bin"))

calib = []
for i, (mu, sd) in enumerate(ACT):
    a = rng.normal(mu, sd, (1, S, K)).astype(np.float32)
    o = rng.choice(a.size, size=max(1, a.size // 1000), replace=False)
    a.ravel()[o] = rng.choice([-85.0, 85.0], size=o.size)
    p = os.path.join(OUT, f"calib_{S}_{i}.raw")
    a.tofile(p)
    calib.append(p)
with open(os.path.join(OUT, f"calib_{S}.txt"), "w") as f:
    f.write("\n".join(calib) + "\n")
print(f"{name}: K={K} N={N} W std={W.std():.4f} golden std={golden.std():.2f} calib={len(calib)}")
