"""Create a real Fireworks session through the driver's own launch path.

Runs on a GitHub runner (see .github/workflows/handoff-probe.yml) where torch
and fireworks-ai are installed, because the point is to exercise the real
session-create, not to mock it.

    python -u poc/handoff_launch_probe.py <account> [probe|probe-free]

probe       leave the account's live session alone: try to create the next
            job's session beside it. A capacity-409 is recorded, not retried
            forever.
probe-free  delete the account's live session first (freeing its concurrent-run
            slot), create the next job's session through the same launch(),
            hold it briefly, delete it, then watch the driver's own relaunch of
            the interrupted job and report the measured gap.

Either way the probe session is deleted immediately; nothing is trained to
completion and no adapter is promoted.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ACCT = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "probe"
if ACCT == "dj49mc6k":
    os.environ.setdefault("FOREMAN_STATE", "poc/runs/foreman_state3.json")
os.environ["ACCOUNTS"] = ACCT
os.environ.setdefault("PY", sys.executable)

import poc.runs.foreman as f  # noqa: E402
import poc.wave_data as wd  # noqa: E402

TOK = f.TOKENS[ACCT]
BASE = "https://api.fireworks.ai"


def api(path: str, method: str = "GET"):
    req = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {TOK}"},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
            return json.loads(body) if body else {}
    except Exception as e:  # noqa: BLE001 - the probe reports, never crashes on API errors
        return {"_error": str(e)}


def sessions() -> list[dict]:
    return api(f"/v1/accounts/{ACCT}/trainingSessions?pageSize=30").get("trainingSessions") or []


def step_of(ck: dict) -> int:
    m = re.search(r"-step-(\d+)", ck.get("checkpointName") or ck.get("name", ""))
    return int(m.group(1)) if m else -1


def newest(sid: str):
    d = api(f"/v1/accounts/{ACCT}/trainingSessions/{sid}/checkpoints?pageSize=1")
    cks = d.get("trainingSessionCheckpoints") or []
    return (step_of(cks[0]), cks[0].get("createTime")) if cks else (-1, None)


def describe(s: dict) -> str:
    return (f"{s.get('name','').split('/')[-1]} state={s.get('state')} "
            f"base={s.get('baseModel','').split('/')[-1]} created={s.get('createTime')} "
            f"by={s.get('createdBy')}")


state = f.load_state()[ACCT]
q = f.QUEUES[ACCT]
cur, nxt = q[state["idx"]], q[state["idx"] + 1]
print(f"[probe] account={ACCT} current={cur['name']} next={nxt['name']} "
      f"mode={MODE} dataset={nxt['data']} model={nxt['model']}", flush=True)

print(f"[probe] building next corpus {nxt['data']}", flush=True)
t_build = time.time()
if not f.ensure_data(nxt):
    print("[probe] FATAL: next corpus did not build")
    sys.exit(2)
print(f"[probe] corpus ready in {time.time() - t_build:.0f}s "
      f"({Path(nxt['data']).stat().st_size / 1e6:.0f} MB)", flush=True)

before = sessions()
live = [s for s in before if s.get("state") in ("READY", "RUNNING", "PENDING", "CREATING")]
print(f"[probe] live sessions before: {[describe(s) for s in live]}", flush=True)
live_id = live[0]["name"].split("/")[-1] if live else None
live_step_before = newest(live_id) if live_id else (-1, None)
if live_id:
    print(f"[probe] live step before: {live_step_before}", flush=True)

if MODE == "probe-free" and live_id:
    print(f"[probe] deleting live session {live_id} to free the slot", flush=True)
    f.delete_session(ACCT, TOK, live_id)
    for _ in range(30):
        if not [s for s in sessions() if s.get("name", "").endswith(live_id)]:
            break
        time.sleep(1)
    print(f"[probe] slot free at {time.strftime('%H:%M:%S', time.gmtime())}", flush=True)

ids_before = {s.get("name", "").split("/")[-1] for s in before}
t0 = time.time()
proc = f.launch(ACCT, nxt, None)
print(f"[probe] launch() spawned pid={proc.pid} at {time.strftime('%H:%M:%S', time.gmtime())}",
      flush=True)

new = None
deadline = time.time() + 150
while time.time() < deadline:
    if proc.poll() is not None:
        print(f"[probe] launcher exited early rc={proc.returncode}", flush=True)
        break
    for s in sessions():
        sid = s.get("name", "").split("/")[-1]
        if sid not in ids_before and s.get("state") not in ("EXPIRED",):
            new = s
            if s.get("state") in ("READY", "RUNNING"):
                break
    if new and new.get("state") in ("READY", "RUNNING"):
        break
    time.sleep(2)

if new:
    sid = new["name"].split("/")[-1]
    ready = new.get("state") in ("READY", "RUNNING") and new.get("baseModel", "").endswith("muse-glimmer-30b")
    label = "CREATED+READY" if ready else "reserved session only (create_model rejected)"
    print(f"[probe] {label}: {describe(new)} after {time.time() - t0:.0f}s", flush=True)
    print(f"[probe] account in resource path: {'accounts/' + ACCT in new.get('name','')}", flush=True)
    print(f"[probe] base model is muse-glimmer-30b: {new.get('baseModel','').endswith('muse-glimmer-30b')}", flush=True)
    st, at = newest(sid)
    print(f"[probe] probe session newest checkpoint: step={st} at={at}", flush=True)
    f.delete_session(ACCT, TOK, sid)
    print(f"[probe] deleted probe session {sid}", flush=True)
else:
    print("[probe] NO SESSION CREATED", flush=True)

log = f.log_path(nxt)
tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:]) if log.exists() else ""
print("[probe] launcher log tail:", flush=True)
print(tail, flush=True)

try:
    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
except Exception:
    pass
time.sleep(3)
try:
    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
except Exception:
    pass

if live_id:
    st, at = newest(live_id)
    print(f"[probe] live step after launch attempt: {(st, at)} (before {live_step_before})", flush=True)

# Steps/min from the live session's own last two checkpoints, for attributing
# the gap between the last saved step and the first step after the restart.
def rate_per_min(sid: str) -> float:
    d = api(f"/v1/accounts/{ACCT}/trainingSessions/{sid}/checkpoints?pageSize=2")
    cks = sorted(d.get("trainingSessionCheckpoints") or [],
                 key=lambda c: c.get("createTime", ""))
    if len(cks) < 2 or cks[1].get("createTime") == cks[0].get("createTime"):
        return 0.0
    from datetime import datetime
    t0 = datetime.fromisoformat(cks[0]["createTime"].replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(cks[1]["createTime"].replace("Z", "+00:00"))
    return (step_of(cks[1]) - step_of(cks[0])) / max((t1 - t0).total_seconds() / 60, 1e-6)

rate = rate_per_min(live_id) if live_id else 0.0
print(f"[probe] live rate: {rate:.2f} steps/min", flush=True)

if MODE == "probe-free":
    print(f"[probe] waiting for the driver to relaunch {cur['name']} "
          f"at {time.strftime('%H:%M:%S', time.gmtime())}", flush=True)
    waited = 0
    while waited < 900:
        ls = [s for s in sessions() if s.get("state") in ("READY", "RUNNING", "PENDING", "CREATING")
              and s.get("name", "").split("/")[-1] != live_id]
        if ls:
            s = sorted(ls, key=lambda x: x.get("createTime", ""))[-1]
            sid = s["name"].split("/")[-1]
            st, at = newest(sid)
            print(f"[probe] driver session {describe(s)}", flush=True)
            if st > 0:
                print(f"[probe] first checkpoint of driver session: step={st} at={at}", flush=True)
                if live_step_before[1] and at and rate:
                    from datetime import datetime
                    t_old = datetime.fromisoformat(live_step_before[1].replace("Z", "+00:00"))
                    t_new = datetime.fromisoformat(at.replace("Z", "+00:00"))
                    gap = (t_new - t_old).total_seconds() / 60
                    rewind = live_step_before[0] - (st - 8)
                    # The new session needs 8 fresh steps to write its first
                    # checkpoint, so subtract that before calling the rest idle.
                    idle = gap - (st - live_step_before[0]) / rate
                    print(f"[probe] MEASURED gap last-saved-step→first-new-step {gap:.2f} min; "
                          f"rewind {rewind} steps ≈ {rewind / rate:.2f} min; "
                          f"idle (gap minus those 8 steps) {idle:.2f} min", flush=True)
                break
        time.sleep(10)
        waited += 10
    print(f"[probe] relaunch wait finished after {waited}s", flush=True)

print("[probe] done", flush=True)
