"""Keep the forks training across the serverless session cap, two accounts in parallel.

Each Fireworks account allows exactly one serverless run, so the unit of
parallelism is the account. Every account has a *queue* of forks: when one
finishes, the next starts in the freed slot.

Sessions expire after ~35-55 min and take the run with them, so a run only
survives if (a) it checkpoints often enough to have something to resume from
(`--dcp-save-interval 8`) and (b) something relaunches it afterwards.

Relaunch policy (never silently restarts from zero):
  - newest checkpoint of this account's sessions, via the API
  - cross-run ref grammar is '<account>/run-<32hex>/step-N'
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PY = ".venv/bin/python"
ROOT = Path(__file__).resolve().parents[2]
SAVE_EVERY = 8
MAX_ATTEMPTS = 40

ACCOUNTS = [
    {
        "acct": "genlabs", "token": os.environ["FIREWORKS_TOKEN"],
        "queue": [
            {"name": "fork_a", "data": "poc/data/traces/clean/fork_a_8k.jsonl",
             "batch": 16, "seq": 8192, "total_steps": 105, "model": "trace-fork-a"},
            {"name": "fork_d", "data": "poc/data/traces/clean/fork_d_16k.jsonl",
             "batch": 8, "seq": 16384, "total_steps": 422 * 2 // 8, "model": "trace-fork-d"},
        ],
    },
    {
        "acct": "caeso-malik-cgyu96ql", "token": os.environ["FIREWORKS_TOKEN2"],
        "queue": [
            {"name": "fork_b", "data": "poc/data/traces/clean/fork_b_16k.jsonl",
             "batch": 8, "seq": 16384, "total_steps": 126, "model": "trace-fork-b"},
            {"name": "fork_c", "data": "poc/data/traces/clean/fork_c_16k.jsonl",
             "batch": 8, "seq": 16384, "total_steps": 1288 * 2 // 8, "model": "trace-fork-c"},
        ],
    },
]

DONE_MARKERS = ("training complete", "Promoting", "saved model", "run finished")


def api(path: str, token: str, timeout: int = 30):
    req = urllib.request.Request("https://api.fireworks.ai" + path,
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"_http": e.code, "_body": e.read()[:300].decode(errors="replace")}
    except Exception as e:
        return {"_err": repr(e)[:200]}


def newest_checkpoint(acct: str, token: str) -> str | None:
    sess = api(f"/v1/accounts/{acct}/trainingSessions?pageSize=8", token)
    best, best_time = None, ""
    for s in (sess.get("trainingSessions") or [])[:4]:
        sid = s.get("name", "").split("/")[-1]
        if not sid:
            continue
        cks = api(f"/v1/accounts/{acct}/trainingSessions/{sid}/checkpoints?pageSize=50",
                  token).get("trainingSessionCheckpoints") or []
        for c in cks:
            cname = c.get("checkpointName") or c.get("name", "").split("/")[-1]
            if "-step-" not in cname:
                continue
            run_id, step = cname.split("-step-", 1)
            if not run_id.startswith("run-") or not step.isdigit():
                continue
            if c.get("createTime", "") > best_time:
                best_time, best = c.get("createTime", ""), f"{acct}/{run_id}/step-{step}"
    return best


def log_path(run) -> Path:
    return ROOT / f"poc/runs/{run['name']}.log"


def progress(run) -> tuple[int, bool]:
    p = log_path(run)
    if not p.exists():
        return 0, False
    steps, done = 0, False
    for line in p.read_text(errors="replace").splitlines():
        if '"step"' in line and '"ce_loss"' in line:
            try:
                steps = max(steps, json.loads(line)["step"])
            except Exception:
                pass
        if any(m in line for m in DONE_MARKERS):
            done = True
    return steps, done


ADOPTED = -1  # marker for a child an earlier supervisor started; never signal it


def running(run, pid) -> bool:
    """pid > 0: our own child. ADOPTED: found by name. None: nothing to check."""
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    if pid == ADOPTED:
        out = subprocess.run(["pgrep", "-f", f"[-]-output-model-id {run['model']}"],
                             capture_output=True, text=True).stdout
        return bool(out.strip())
    return False


def launch(acct: dict, run, ref: str | None) -> int:
    cmd = [PY, "-u", "-m", "poc.sft_launch", "--launch",
           "--dataset", run["data"], "--eval-dataset", "/tmp/eval2.jsonl",
           "--epochs", "2", "--batch-size", str(run["batch"]),
           "--max-seq-len", str(run["seq"]), "--lora-rank", "128",
           "--log-path", f"poc/sft_logs/{run['name']}", "--max-eval-seqs", "2",
           "--dcp-save-interval", str(SAVE_EVERY),
           "--output-model-id", run["model"]]
    if ref:
        cmd += ["--init-from-checkpoint", ref]
    f = open(log_path(run), "a", buffering=1)
    f.write(f"\n=== supervisor relaunch {time.strftime('%H:%M:%S')} ref={ref} ===\n")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, cwd=ROOT,
                         env={**os.environ, "FIREWORKS_API_KEY": acct["token"]},
                         start_new_session=True)
    return p.pid


def main() -> None:
    state = {a["acct"]: {"idx": 0, "pid": None, "attempts": 0, "done": False} for a in ACCOUNTS}
    print("supervisor up", flush=True)
    while True:
        for acct in ACCOUNTS:
            st = state[acct["acct"]]
            if st["done"]:
                continue
            run = acct["queue"][st["idx"]]
            step, done = progress(run)

            if st["pid"] is not None and not running(run, st["pid"]):
                st["pid"] = None  # child exited / expired
            if st["pid"] is None and step > 0 and running(run, ADOPTED):
                print(f"{run['name']}: adopting live process (step {step})", flush=True)
                st["pid"] = ADOPTED
            if st["pid"] is not None:
                continue

            if done or step >= run["total_steps"] - 1:
                print(f"{run['name']}: complete at step {step} → next in queue", flush=True)
                st["idx"] += 1
                st["attempts"] = 0
                if st["idx"] >= len(acct["queue"]):
                    st["done"] = True
                    print(f"{acct['acct']}: queue finished", flush=True)
                continue

            if st["attempts"] >= MAX_ATTEMPTS:
                print(f"{run['name']}: out of attempts at step {step}", flush=True)
                st["done"] = True
                continue

            ref = newest_checkpoint(acct["acct"], acct["token"])
            if ref is None and st["attempts"] > 2:
                print(f"{run['name']}: no checkpoint after 3 cold starts — stopping", flush=True)
                st["done"] = True
                continue
            st["pid"] = launch(acct, run, ref)
            st["attempts"] += 1
            print(f"{run['name']}: launch #{st['attempts']} pid={st['pid']} step={step} ref={ref}",
                  flush=True)
        if all(s["done"] for s in state.values()):
            print("all queues finished", flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
