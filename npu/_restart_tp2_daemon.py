#!/usr/bin/env python3
"""Restart the TP2 daemon safely (no pkill -f self-match issues)."""
import glob
import json
import os
import signal
import subprocess
import time
import urllib.request

ME = os.getpid()
PPID = os.getppid()


def find_victims():
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(os.path.basename(d))
        except ValueError:
            continue
        if pid in (ME, PPID):
            continue
        try:
            cmd = open(os.path.join(d, "cmdline"), "rb").read().decode("utf-8", "replace")
        except Exception:
            continue
        if "_restart_" in cmd:
            continue
        if "_tp2_daemon.py" in cmd:
            out.append((pid, cmd.replace("\x00", " ")[:80]))
    return out


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    vict = find_victims()
    print("killing", [p for p, _ in vict], flush=True)
    for pid, _ in vict:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 8
    while time.time() < deadline and any(alive(p) for p, _ in vict):
        time.sleep(0.3)
    for pid, _ in vict:
        if alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    time.sleep(3)

    env = dict(os.environ)
    # TP2_WARM 不设时由 _start_tp2_daemon.sh 默认 1；实验时可显式传 TP2_WARM=0
    log = open("/tmp/tp2_daemon.log", "wb")
    p = subprocess.Popen(["bash", "/data/cxh/test/_start_tp2_daemon.sh"], cwd="/data/cxh/test",
                         env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, close_fds=True)
    print("launched pid", p.pid, flush=True)
    for _ in range(90):
        time.sleep(1)
        try:
            st = json.load(urllib.request.urlopen("http://127.0.0.1:8192/tp2/status", timeout=3))
            if st.get("teResident") and st.get("vaeResident"):
                print("ready", {k: st.get(k) for k in ("stage", "busy", "warmPending")}, flush=True)
                return
        except Exception:
            pass
    print("TIMEOUT waiting for daemon ready", flush=True)


if __name__ == "__main__":
    main()
