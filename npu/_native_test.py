# -*- coding: utf-8 -*-
"""Native inpaint (12.25 scheme) verification on TP2 daemon."""
import json
import sys
import time
import urllib.request

DAEMON = "http://127.0.0.1:8192"
SUFFIX = "，白色标记区内按描述重绘为与 <image1> 中同类物体一致的样式，保留原有大小、位置与朝向，匹配画面光照、透视和阴影，自然融入周围；only modify the region indicated by <image2>, keep everything outside unchanged"
NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"
SIGMAS = [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run(tag, *, image, mask, prompt, seed, grow=2, steps=8):
    plan = {
        "mode": "inpaint", "prompt": prompt, "negative_prompt": NEG,
        "resolution": 0, "steps": steps, "seed": seed,
        "inpaint": {"image": image, "mask": mask, "grow": grow, "extra_refs": [],
                    "strategy": "native", "vision": True},
        "refs": [], "lora": None, "use_tiled_vae": False, "sigmas": SIGMAS,
    }
    tid = f"_nat_{tag}_{int(time.time())}"
    http_json(DAEMON + "/tp2/generate", {"task_id": tid, "plan": plan}, timeout=60)
    t0 = time.time()
    while time.time() - t0 < 2400:
        try:
            r = http_json(DAEMON + "/tp2/result/" + tid)
        except Exception:
            time.sleep(2)
            continue
        st = r.get("status")
        if st == "done":
            m = r.get("meta", {})
            fn = m.get("filename")
            print(f"[nat] {tag} DONE wall={time.time()-t0:.1f}s file={fn} te={m.get('teSec')} pre={m.get('preprocessSec')} sampling={m.get('samplingSec')} decode={m.get('decodeSec')} steps={m.get('stepTimes')}", flush=True)
            data = urllib.request.urlopen(DAEMON + "/view?filename=" + fn + "&type=output", timeout=60).read()
            open(f"/data/cxh/test/nat_{tag}.png", "wb").write(data)
            return fn
        if st == "error":
            print(f"[nat] {tag} ERROR {r.get('error')}", flush=True)
            return None
        time.sleep(2)
    print(f"[nat] {tag} TIMEOUT", flush=True)
    return None


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cases = {
        # 12.25 书本重绘复现：同一底图/遮罩/seed/提示词
        "books25": dict(image="lib25_base.png", mask="lib25_mask.png",
                        prompt="这些地方的书本不太清晰，需要重新绘制" + SUFFIX, seed=20261225),
        "apple690": dict(image="tp2_690.png", mask="inp690_sill_mask.png",
                         prompt="a red apple sitting on the windowsill" + SUFFIX, seed=24680),
        "book690": dict(image="tp2_690.png", mask="inpaint_mask.png",
                        prompt="a cute cat sitting on the book" + SUFFIX, seed=13579),
    }
    order = ["books25", "apple690", "book690"]
    for tag in order:
        if which in ("all", tag):
            run(tag, **cases[tag])
    print("[nat] ALL_DONE", flush=True)
