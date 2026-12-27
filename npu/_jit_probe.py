#!/usr/bin/env python3
"""Probe whether torch.npu.set_compile_mode(jit_compile=False) removes the
per-op GE single-op graph compilation (CompileOp) path.

Usage: python3 _jit_probe.py [jit0|jit1]
Each run uses a fresh ACL cache dir so CompileOp counts are comparable.
"""
import os
import sys
import time

import torch
import torch_npu

mode = sys.argv[1] if len(sys.argv) > 1 else "jit0"
torch.npu.set_device(0)
if mode == "jit0":
    torch.npu.set_compile_mode(jit_compile=False)
print("mode=", mode, "is_jit_compile_false=", torch.npu.is_jit_compile_false(), flush=True)

torch.manual_seed(0)
t0 = time.time()
ok = 0
for i in range(1, 13):
    n = 1 << i
    x = torch.randn(n, 64, device="npu", dtype=torch.float16)
    w = torch.randn(64, 64, device="npu", dtype=torch.float16)
    y = torch.matmul(x, w)
    z = (y * 2.0).as_strided(y.shape, y.stride())
    v = torch.relu(z) + 1.0
    torch.npu.synchronize()
    ok += 1
print("ops=", ok, "wall=%.3fs" % (time.time() - t0), flush=True)
