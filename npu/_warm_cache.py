# -*- coding: utf-8 -*-
"""一次性把生产会用到的全部算子形状编译进持久缓存（加速 daemon 冷启动）。

命中缓存时单算子 ~0.2s，未命中 1~17s（CPU 串行编译 TBE kernel）。
部署/更换 CANN 版本/清空 ACL_OP_COMPILER_CACHE_DIR 后跑一次即可：
    python3 _warm_cache.py            # 全部代表形状
    python3 _warm_cache.py base       # 仅 1024² 文生图
缓存目录由 daemon 启动脚本的 ACL_OP_COMPILER_CACHE_DIR 指定。
"""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8192"
NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"
TURBO = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
OFFICIAL = [(1024, 1024), (2048, 2048), (2400, 1792), (1792, 2400),
            (2528, 1696), (1696, 2528), (2752, 1536), (1536, 2752)]


def req(path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def submit(name, plan):
    plan.setdefault("negative_prompt", NEG)
    tid = f"cachewarm_{name}_{int(time.time()*1000)}"
    t0 = time.time()
    req("/tp2/generate", {"task_id": tid, "plan": plan})
    while True:
        res = req(f"/tp2/result/{tid}")
        if res.get("status") in ("done", "error"):
            break
        time.sleep(1.5)
    m = res.get("meta", {}) or {}
    print(f"[WARM] {name:24s} status={res.get('status')} wall={time.time()-t0:7.1f}s "
          f"te={m.get('teSec')} sampling={m.get('samplingSec')} decode={m.get('decodeSec')}", flush=True)
    return res.get("status") == "done"


def base(w=1024, h=1024, sigmas=None):
    return {"mode": "txt2img", "prompt": "细节丰富的高清摄影作品，一只橘猫坐在洒满阳光的窗台上",
            "resolution": 1024, "width": w, "height": h, "seed": 12345,
            "sigmas": sigmas or TURBO, "refs": [], "lora": None,
            "use_tiled_vae": max(w, h) >= 2048}


def jobs():
    yield ("t2i_1024", base())
    yield ("ref_1", dict(base(), mode="ref", seed=67890, prompt="把照片变成日系动漫风格", refs=["ref_test.png"]))
    yield ("ref_3", dict(base(), mode="ref", seed=67891,
                         refs=["ref_test.png", "inpaint_base.png", "lib25_base.png"]))
    yield ("inpaint_native", dict(base(), mode="inpaint", seed=13579, resolution=0,
                                  width=0, height=0, prompt="a cute cat sitting on the book",
                                  inpaint={"image": "inpaint_base.png", "mask": "inpaint_mask.png",
                                           "grow": 2, "extra_refs": [], "strategy": "native", "vision": True}))
    yield ("inpaint_noisemask", dict(base(), mode="inpaint", seed=13580,
                                     prompt="a book lying flat on the ground",
                                     inpaint={"image": "inpaint_base.png", "mask": "inpaint_mask.png",
                                              "grow": 2, "extra_refs": [], "strategy": "noisemask",
                                              "vision": False, "pad": 32, "feather": 12}))
    yield ("lora_3d", dict(base(), seed=24680,
                           lora={"file": "Qwen-Image-2.1-3D-lora_c2-st3000.safetensors", "strength": 0.4}))
    # 2026-12-27 补：E2E 的 img2img（3D 风格 + 参考图）与 comic LoRA 之前未被预热，
    # 实测各在首单触发 ~60-80s 的 sampling 重编译。
    yield ("img2img_render3d", dict(base(), mode="img2img", seed=24680, prompt="3D rendered product shot, studio lighting",
                                    img2img={"image": "ref_test.png", "width": 1024, "height": 1024},
                                    lora={"file": "Qwen-Image-2.1-3D-lora_c2-st3000.safetensors", "strength": 0.8}))
    yield ("lora_comic", dict(base(), seed=54321, prompt="国漫风格 少年站在山顶眺望日出",
                              lora={"file": "gmcj_c1-st6000.safetensors", "strength": 0.85}))
    for w, h in OFFICIAL[1:]:
        yield (f"size_{w}x{h}", base(w, h))


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    ok = True
    for name, plan in jobs():
        if only and only not in name:
            continue
        ok = submit(name, plan) and ok
    print("[WARM] DONE ok=", ok, flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
