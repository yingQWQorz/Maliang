# -*- coding: utf-8 -*-
"""E2E tests through 8188 (scheduler.js TP2 mode -> daemon /tp2/generate)."""
import json
import os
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
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


CASES = [
    ("t2i", {"text": "一只橘猫坐在窗台上，阳光温暖，高清摄影", "steps": 8,
             "width": 1024, "height": 1024, "seed": 12345, "style": "none"}),
    ("ref", {"text": "把照片变成日系动漫风格", "steps": 8,
             "width": 1024, "height": 1024, "seed": 67890, "style": "none",
             "image_1": "ref_test.png"}),
    ("img2img", {"text": "3D rendered product shot, studio lighting", "steps": 8,
                 "width": 1024, "height": 1024, "seed": 24680, "style": "render3d",
                 "image_1": "ref_test.png"}),
    ("lora", {"text": "国漫风格 少年站在山顶眺望日出", "steps": 8,
              "width": 1024, "height": 1024, "seed": 54321, "style": "comic"}),
    ("inpaint", {"text": "a cute cat sitting on the book", "steps": 8,
                 "width": 1024, "height": 1024, "seed": 13579, "style": "none",
                 "inpaint_image": "inpaint_base.png", "inpaint_mask": "inpaint_mask.png",
                 "inpaint_grow": 2}),
]


def run_case(case, params, timeout=2400):
    r = post_json("/api/generate", params)
    tid = r["prompt_id"]
    qs = get_json("/api/queue/status?ticket=" + tid)
    print(f"[e2e] {case} submit ticket={tid} queue_status={json.dumps(qs, ensure_ascii=False)}", flush=True)
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            h = get_json("/api/history/" + tid)
            e = h.get(tid)
            if e:
                st = (e.get("status") or {}).get("status_str")
                imgs = [im["filename"] for out in (e.get("outputs") or {}).values()
                        for im in (out.get("images") or [])]
                tp2 = e.get("tp2") or {}
                timing = e.get("timing")
                print(f"[e2e] {case} DONE wall={time.time()-t0:.1f}s status={st} imgs={imgs} "
                      f"timing={json.dumps(timing, ensure_ascii=False)} "
                      f"tp2={json.dumps(tp2, ensure_ascii=False)}", flush=True)
                if imgs:
                    data = get_raw("/api/view?filename=" + str(imgs[0]) + "&type=output")
                    out = f"/data/cxh/test/e2e_{case}.png"
                    open(out, "wb").write(data)
                    print(f"[e2e] {case} view_ok bytes={len(data)} saved={out}", flush=True)
                    return st == "success"
                return False
            qs = get_json("/api/queue/status?ticket=" + tid)
            st_now = (qs.get("job") or {}).get("status") if isinstance(qs.get("job"), dict) else None
            sig = (st_now, qs.get("ahead"), qs.get("etaSec"))
            if sig != last:
                print(f"[e2e] {case} t={time.time()-t0:.1f}s queue={json.dumps(qs, ensure_ascii=False)}", flush=True)
                last = sig
        except Exception as ex:
            print(f"[e2e] {case} poll err {ex!r}", flush=True)
        time.sleep(2)
    print(f"[e2e] {case} TIMEOUT", flush=True)
    return False


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else "all"
    ok = True
    for case, params in CASES:
        if want != "all" and case != want:
            continue
        try:
            ok = run_case(case, params) and ok
        except Exception as ex:
            print(f"[e2e] {case} EXCEPTION {ex!r}", flush=True)
            ok = False
    print("[e2e] RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
