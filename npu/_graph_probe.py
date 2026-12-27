#!/usr/bin/env python3
"""Feasibility probe: does torch.npu.NPUGraph capture remove per-op GE
single-op compilation (CompileOp) from the steady-state sampling path?

Usage: python3 _graph_probe.py [eager|graph|dist]
"""
import os
import sys
import time

import torch
import torch_npu

mode = sys.argv[1] if len(sys.argv) > 1 else "graph"
torch.npu.set_device(0)
DEV = "npu:0"
torch.manual_seed(0)

x = torch.randn(4096, 3072, device=DEV, dtype=torch.float16)
w = torch.randn(3072, 3072, device=DEV, dtype=torch.float16)
b = torch.randn(3072, device=DEV, dtype=torch.float16)
out = torch.empty(4096, 3072, device=DEV, dtype=torch.float16)


def step():
    y = torch.matmul(x, w)
    z = torch.relu(y + b)
    out.copy_(z * 1.1)


if mode == "dist":
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29611")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group("hccl", init_method="env://")


def step_dist():
    y = torch.matmul(x, w)
    dist.all_reduce(y)
    z = torch.relu(y + b)
    out.copy_(z * 1.1)


fn = step_dist if mode == "dist" else step

# warm-up on a side stream (NPUGraph capture requirement)
s = torch.npu.Stream()
s.wait_stream(torch.npu.current_stream())
with torch.npu.stream(s):
    for _ in range(3):
        fn()
torch.npu.current_stream().wait_stream(s)
torch.npu.synchronize()
t_warm = time.time()

if mode == "eager":
    t0 = time.time()
    for _ in range(20):
        fn()
    torch.npu.synchronize()
    print("mode=eager 20steps=%.3fs" % (time.time() - t0), flush=True)
else:
    t0 = time.time()
    g = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(g):
            fn()
        print("capture=%.3fs" % (time.time() - t0), flush=True)
    except Exception as e:
        print("CAPTURE_FAILED %r" % (e,), flush=True)
        sys.exit(2)
    torch.npu.synchronize()
    t1 = time.time()
    for _ in range(20):
        g.replay()
    torch.npu.synchronize()
    print("mode=%s replay20=%.3fs total_after_warm=%.3fs"
          % (mode, time.time() - t1, time.time() - t_warm), flush=True)
