# -*- coding: utf-8 -*-
"""Benchmark TP2 daemon: per-case timing + CANN op-compile counts.

Runs a fixed set of plans (text-only / reference / inpaint) and reports the
server-side stage timings, plus how many new ACL ops were compiled in the
daemon's plog during each case. Used to quantify the JIT-compile bottleneck.
"""
import json, os, sys, time, urllib.request, glob, re

BASE = "http://127.0.0.1:8192"
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"


def req(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def compile_count():
    """Number of 'CompileOp: To compile op' lines in the active daemon plogs."""
    n = 0
    for f in glob.glob("/root/ascend/log/run/plog/plog-*.log"):
        try:
            with open(f, "r", errors="ignore") as fh:
                for line in fh:
                    if "CompileOp: To compile op:" in line:
                        n += 1
        except OSError:
            pass
    return n


def run(case, plan, profile):
    tid = f"bench_{profile}_{case}_{int(time.time()*1000)}"
    plan.setdefault("negative_prompt", NEG)
    plan.setdefault("sigmas", SIGMAS)
    plan.setdefault("steps", len(plan["sigmas"]) - 1)
    c0 = compile_count()
    t0 = time.time()
    req("/tp2/generate", {"task_id": tid, "plan": plan})
    while True:
        res = req(f"/tp2/result/{tid}")
        st = res.get("status")
        if st in ("done", "error"):
            break
        time.sleep(1.0)
    wall = time.time() - t0
    c1 = compile_count()
    meta = res.get("meta", {}) or {}
    rec = {"case": case, "status": st, "wall": round(wall, 2),
           "newCompiles": c1 - c0, "compileTotal": c1,
           "te": meta.get("teSec"), "preprocess": meta.get("preprocessSec"),
           "sampling": meta.get("samplingSec"), "decode": meta.get("decodeSec"),
           "stepTimes": meta.get("stepTimes"), "filename": meta.get("filename"),
           "error": (res.get("error") or "")[-400:]}
    print("[BENCH]", json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def cases():
    common = {"resolution": 1024, "width": 1024, "height": 1024,
              "lora": None, "use_tiled_vae": False}
    p_short = "一只橘猫坐在窗台上"
    p_mid = "一只毛色鲜亮的橘猫安静地坐在洒满午后阳光的木质窗台上，窗外是绿色植物，高清摄影，细节丰富"
    p_long = ("超高清写实摄影作品，一只毛色鲜亮、胡须清晰可数的橘色长毛猫安静地坐在"
              "洒满午后金色阳光的老旧木质窗台上，窗台上摆着几本旧书和一只陶瓷杯，"
              "窗外是虚化的绿色藤蔓植物与远处的红瓦屋顶，浅景深，柔和逆光，皮肤与毛发纹理纤毫毕现，8K 细节")
    return [
        ("t2i_short", dict(common, mode="txt2img", prompt=p_short, seed=12345, refs=[])),
        ("t2i_long", dict(common, mode="txt2img", prompt=p_long, seed=12345, refs=[])),
        ("t2i_mid", dict(common, mode="txt2img", prompt=p_mid, seed=12345, refs=[])),
        ("ref_short", dict(common, mode="ref", prompt="把照片变成日系动漫风格", seed=67890,
                           refs=["ref_test.png"])),
        ("ref_long", dict(common, mode="ref", prompt="把这张照片精细地重绘成日系治愈系动漫风格，"
                          "保留人物五官与姿态、背景层次和光线方向，线条干净，色彩柔和通透", seed=67890,
                          refs=["ref_test.png"])),
        ("inpaint", dict(common, mode="inpaint", prompt="a cute cat sitting on the book",
                         resolution=1024, seed=13579, refs=[],
                         inpaint={"image": "inpaint_base.png", "mask": "inpaint_mask.png",
                                  "grow": 2, "extra_refs": []})),
    ]


def main():
    profile = sys.argv[1] if len(sys.argv) > 1 else "base"
    only = sys.argv[2:] if len(sys.argv) > 2 else []
    out = []
    for case, plan in cases():
        if only and case not in only:
            continue
        out.append(run(case, plan, profile))
    path = f"/tmp/bench_{profile}.json"
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[BENCH] report", path, flush=True)


if __name__ == "__main__":
    main()
