# -*- coding: utf-8 -*-
"""Test client for TP2 daemon: submit a plan and poll result."""
import json, sys, time, urllib.request, os

BASE = "http://127.0.0.1:8192"
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"


def req(path, body=None, timeout=20):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def run(case, plan):
    tid = f"T_test_{case}_{int(time.time())}"
    plan.setdefault("negative_prompt", NEG)
    plan.setdefault("sigmas", SIGMAS)
    plan.setdefault("steps", len(plan["sigmas"]) - 1)
    print(f"[test] submit {case} {tid} plan_keys={sorted(plan.keys())}", flush=True)
    r = req("/tp2/generate", {"task_id": tid, "plan": plan})
    t0 = time.time()
    last = None
    while True:
        res = req(f"/tp2/result/{tid}")
        st = res.get("status")
        if st != last:
            print(f"[test] {tid} status={st} elapsed={time.time()-t0:.1f}s", flush=True)
            last = st
        if st in ("done", "error"):
            if st == "done":
                meta = res.get("meta", {})
                print("[test] META", json.dumps(meta, ensure_ascii=False), flush=True)
                fn = meta.get("filename")
                if fn:
                    out = f"/data/cxh/test/tp2d_{case}.png"
                    with urllib.request.urlopen(f"{BASE}/view?filename={fn}&type=output", timeout=30) as resp:
                        open(out, "wb").write(resp.read())
                    print(f"[test] saved {out} ({os.path.getsize(out)} bytes)", flush=True)
                    # rename output to keep test artifacts separate
                    src = os.path.join("/data/cxh/ComfyUI/output", fn)
                    dstp = f"/data/cxh/test/tp2d_{case}_{fn}"
                    try:
                        import shutil
                        shutil.copyfile(src, dstp)
                        os.remove(src)
                    except Exception as e:
                        print("[test] copy/remove err", e)
            else:
                print("[test] ERROR", res.get("error", "")[-2000:], flush=True)
            return st == "done"
        time.sleep(1.5)


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "t2i"
    if case == "t2i":
        plan = {
            "mode": "txt2img", "prompt": "一只橘猫坐在窗台上，阳光温暖，高清摄影",
            "resolution": 1024, "width": 1024, "height": 1024, "seed": 12345,
            "refs": [], "lora": None, "use_tiled_vae": False,
        }
    elif case == "ref":
        plan = {
            "mode": "ref", "prompt": "把照片变成日系动漫风格", "resolution": 1024,
            "width": 1024, "height": 1024, "seed": 67890,
            "refs": [sys.argv[2] if len(sys.argv) > 2 else "ref_test.png"],
            "lora": None, "use_tiled_vae": False,
        }
    elif case == "img2img":
        plan = {
            "mode": "img2img", "prompt": "3D rendered product shot, studio lighting",
            "resolution": 1024, "width": 1024, "height": 1024, "seed": 24680,
            "img2img": {"image": sys.argv[2] if len(sys.argv) > 2 else "ref_test.png", "width": 1024, "height": 1024},
            "refs": [], "lora": {"file": "Qwen-Image-2.1-3D-lora_c2-st3000.safetensors", "strength": 0.4},
            "use_tiled_vae": False,
        }
    elif case == "inpaint":
        plan = {
            "mode": "inpaint", "prompt": "a cute cat sitting on the book",
            "resolution": 0, "width": 1024, "height": 1024, "seed": 13579,
            "inpaint": {"image": sys.argv[2] if len(sys.argv) > 2 else "inpaint_base.png",
                        "mask": sys.argv[3] if len(sys.argv) > 3 else "inpaint_mask.png",
                        "grow": 2, "extra_refs": []},
            "refs": [], "lora": None, "use_tiled_vae": False,
        }
    elif case == "lora":
        plan = {
            "mode": "txt2img", "prompt": "国漫风格 少年站在山顶眺望日出",
            "resolution": 1024, "width": 1024, "height": 1024, "seed": 54321,
            "refs": [], "lora": {"file": "gmcj_c1-st6000.safetensors", "strength": 0.85},
            "use_tiled_vae": False,
        }
    else:
        print("unknown case", case)
        sys.exit(2)
    ok = run(case, plan)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
