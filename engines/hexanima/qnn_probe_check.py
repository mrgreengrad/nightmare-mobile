#!/usr/bin/env python3
"""Compare qnnprobe output against CPU fp32 golden (L0/L1a/L1b)."""
import sys
import numpy as np

golden = np.fromfile(sys.argv[1], dtype=np.float32)
out = np.fromfile(sys.argv[2], dtype=np.float32)
assert golden.size == out.size, (golden.size, out.size)
d = np.abs(out - golden)
rel_l1 = float(d.mean() / (np.abs(golden).mean() + 1e-8))
rel_l2 = float(np.linalg.norm(out - golden) / (np.linalg.norm(golden) + 1e-8))
cos = float(np.dot(out, golden) / (np.linalg.norm(out) * np.linalg.norm(golden) + 1e-8))
sat = float((np.abs(out) >= 65504).mean() * 100)
# Row-wise top-1 channel agreement over every 3840-wide (DIM) slice: attention-collapse proxy.
a2 = golden.reshape(-1, 3840)
b2 = out.reshape(-1, 3840)
top1 = float((np.argmax(a2, axis=-1) == np.argmax(b2, axis=-1)).mean() * 100)
print(f"n={golden.size} golden_std={golden.std():.3f} out_std={out.std():.3f} "
      f"rel_L1={rel_l1:.5f} rel_L2={rel_l2:.5f} cos={cos:.6f} maxdiff={d.max():.3f} "
      f"top1_agree={top1:.2f}% sat%={sat:.4f}")
