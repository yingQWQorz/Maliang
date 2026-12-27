# -*- coding: utf-8 -*-
"""Quality A/B for detail enhancement on the TP2 daemon.

Submits the same seed/prompt with different sigma schedules / decode options,
saves PNGs and reports sharpness metrics (Laplacian variance, gradient energy,
high-frequency FFT energy).
"""
import json, sys, time, urllib.request, os
import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8192"
NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"
TURBO = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
PROMPT = ("超高清微距摄影，一只橘色长毛猫的面部特写，每一根胡须与绒毛都清晰可数，"
          "琥珀色眼睛里有细腻的虹膜纹理与窗格反光，鼻头湿润有微小颗粒，"
          "身后木桌上摊开一本旧书，书页上的细小文字锐利可辨，"
          "柔和侧逆光，浅景深，8K，极致细节，纹理丰富")


def req(path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def interp(n):
    arr = []
    for i in range(n + 1):
        t = (i / n) * (len(TURBO) - 1)
        lo = int(t)
        hi = min(len(TURBO) - 1, lo + 1)
        arr.append(TURBO[lo] + (TURBO[hi] - TURBO[lo]) * (t - lo))
    arr[0], arr[n] = 1.0, 0.0
    return [round(v, 6) for v in arr]


def metrics(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    g = a.mean(axis=2)
    # Laplacian variance (sharpness)
    lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
           - g[1:-1, :-2] - g[1:-1, 2:])
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    # high-frequency energy ratio (radial > 0.25 Nyquist)
    f = np.fft.fftshift(np.fft.fft2(g))
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    hf = (np.abs(f) ** 2 * (r > 0.25)).sum() / max(1e-9, (np.abs(f) ** 2).sum())
    return {"lapVar": round(float(lap.var()) * 1e4, 3),
            "grad": round(float((gx + gy) / 2) * 1e3, 3),
            "hfRatio": round(float(hf), 5)}


def run(name, sigmas, extra=None):
    plan = {"mode": "txt2img", "prompt": PROMPT, "negative_prompt": NEG,
            "resolution": 1024, "width": 1024, "height": 1024, "seed": 8675309,
            "sigmas": sigmas, "steps": len(sigmas) - 1, "refs": [], "lora": None,
            "use_tiled_vae": False}
    if extra:
        plan.update(extra)
    tid = f"detail_{name}_{int(time.time()*1000)}"
    t0 = time.time()
    req("/tp2/generate", {"task_id": tid, "plan": plan})
    while True:
        res = req(f"/tp2/result/{tid}")
        if res.get("status") in ("done", "error"):
            break
        time.sleep(1.0)
    wall = time.time() - t0
    meta = res.get("meta", {}) or {}
    rec = {"name": name, "steps": len(sigmas) - 1, "wall": round(wall, 2),
           "sampling": meta.get("samplingSec"), "decode": meta.get("decodeSec"),
           "stepTimes": meta.get("stepTimes"), "status": res.get("status")}
    fn = meta.get("filename")
    if fn:
        out = f"/data/cxh/test/detail_{name}.png"
        with urllib.request.urlopen(f"{BASE}/view?filename={fn}&type=output", timeout=60) as r:
            open(out, "wb").write(r.read())
        rec.update(metrics(out))
        rec["file"] = out
        rec["size"] = os.path.getsize(out)
    else:
        rec["error"] = (res.get("error") or "")[-500:]
    print("[AB]", json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main():
    names = sys.argv[1:] or ["base", "s12", "s16", "tail3"]
    variants = {
        "base": TURBO,
        "s12": interp(12),
        "s16": interp(16),
        "tail3": TURBO[:-1] + [0.30, 0.20, 0.10, 0.0],
        "tail5": TURBO[:-1] + [0.34, 0.26, 0.18, 0.11, 0.05, 0.0],
    }
    out = [run(n, variants[n]) for n in names]
    with open("/tmp/detail_ab.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
