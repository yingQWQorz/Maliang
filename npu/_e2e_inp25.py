# -*- coding: utf-8 -*-
"""E2E (through 8188) test of the 12.25 native inpaint scheme."""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8188"


def get_json(path, timeout=15):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_raw(path, timeout=60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read()


def post_json(path, body, timeout=30):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_case(case, params, timeout=2400):
    r = post_json("/api/generate", params)
    tid = r["prompt_id"]
    print(f"[e2e] {case} submit ticket={tid}", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h = get_json("/api/history/" + tid)
            e = h.get(tid)
            if e:
                st = (e.get("status") or {}).get("status_str")
                imgs = [im["filename"] for out in (e.get("outputs") or {}).values()
                        for im in (out.get("images") or [])]
                tp2 = e.get("tp2") or {}
                print(f"[e2e] {case} DONE wall={time.time()-t0:.1f}s status={st} imgs={imgs} "
                      f"tp2={json.dumps(tp2, ensure_ascii=False)}", flush=True)
                if imgs:
                    data = get_raw("/api/view?filename=" + str(imgs[0]) + "&type=output")
                    out = f"/data/cxh/test/e2e_{case}.png"
                    open(out, "wb").write(data)
                    print(f"[e2e] {case} view_ok bytes={len(data)} saved={out}", flush=True)
                    return st == "success"
                return False
        except Exception as ex:
            print(f"[e2e] {case} poll err {ex!r}", flush=True)
        time.sleep(2)
    print(f"[e2e] {case} TIMEOUT", flush=True)
    return False


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "p25"
    CASES = {
        # 12.25 书本重绘（底图/遮罩/提示词/seed 完全同 12.25 实验）
        "p25": {"text": "这些地方的书本不太清晰，需要重新绘制", "steps": 8,
                "width": 1024, "height": 1024, "seed": 20261225, "style": "none",
                "inpaint_image": "lib25_base.png", "inpaint_mask": "lib25_mask.png",
                "inpaint_grow": 2},
        # 690 猫图：窗台苹果（native）
        "p690apple": {"text": "a red apple sitting on the windowsill", "steps": 8,
                      "width": 1024, "height": 1024, "seed": 24680, "style": "none",
                      "inpaint_image": "tp2_690.png", "inpaint_mask": "inp690_sill_mask.png",
                      "inpaint_grow": 2},
        # 690 猫图：胸前补猫+书（native）
        "p690book": {"text": "a cute cat sitting on the book", "steps": 8,
                     "width": 1024, "height": 1024, "seed": 13579, "style": "none",
                     "inpaint_image": "tp2_690.png", "inpaint_mask": "inpaint_mask.png",
                     "inpaint_grow": 2},
    }
    ok = True
    for case, params in CASES.items():
        if want in ("all", case):
            ok = run_case(case, params) and ok
    print("[e2e] RESULT", "PASS" if ok else "FAIL", flush=True)
