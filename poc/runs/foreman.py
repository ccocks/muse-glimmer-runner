"""Durable queue runner: one serverless training job at a time per account.

A Fireworks serverless run dies when its session ends (~6 h), and a dead run
leaves the account's only slot idle. This loop owns every account in QUEUES,
runs each account's queue in order, relaunches a job that dies before its last
step, and never restarts something already finished.

ACCOUNTS=genlabs,caeso-malik-cgyu96ql restricts the loop to those accounts and
FOREMAN_STATE=poc/runs/foreman_state3.json gives it its own state file, so the
third account can run in a second workflow without both drivers deleting each
other's sessions.

It never exits. New work is appended by writing `poc/runs/queue_more.json`:

    {"genlabs": [{"name": "...", "data": "...", "batch": 8, "seq": 16384,
                  "epochs": 2, "rank": 128, "model": "trace-..."}],
     "caeso-malik-cgyu96ql": [...]}

The file is consumed on the next idle poll, so the queue can be extended
without touching a running job.

    setsid --fork nohup .venv/bin/python -u poc/runs/foreman.py >> poc/runs/foreman.log 2>&1 &
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Set PY=python on a runner without a local virtualenv (e.g. GitHub Actions).
PY = os.environ.get("PY", ".venv/bin/python")
DRY = "--dry-run" in sys.argv
ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "poc/runs"
STATE = Path(os.environ.get("FOREMAN_STATE") or str(RUNS / "foreman_state.json"))
MORE = RUNS / "queue_more.json"
SAVE_EVERY = 8
MAX_ATTEMPTS = 60
POLL = 10
EVAL = "poc/data/eval_small.jsonl"
DONE_MARKERS = ("Promoting", "saved model", "training complete")
TOKENS = {"genlabs": os.environ.get("FIREWORKS_TOKEN", ""),
          "caeso-malik-cgyu96ql": os.environ.get("FIREWORKS_TOKEN2", ""),
          "dj49mc6k": os.environ.get("FIREWORKS_TOKEN3", "")}

C = "poc/data/traces/clean"
E = f"{C}/fork_e_union_16k.jsonl"
O = f"{C}/real_orchard_22k.jsonl"


def job(name, src, batch, seq, epochs, rank):
    return {"name": name, "data": f"{C}/{src}" if not src.startswith("poc/") else src,
            "batch": batch, "seq": seq, "epochs": epochs, "rank": rank,
            "model": f"trace-{name.replace('_', '-')}"}


# Sized to fill a session, not to finish in half an hour.
#
# Naming: <corpus>[_<variant>]_<account>. The corpus is the data, not a codename:
#   fable   = 739 Fable-5.1-Max reasoning traces        (fork_f_32k.jsonl)
#   union   = 2,737 deduped public Claude-Code sessions  (fork_e_union_16k.jsonl)
#   orchard = 1,600 test-verified Orchard SWE runs       (real_orchard_22k.jsonl)
# and <account> is a=genlabs, b=caeso-malik-cgyu96ql, c=dj49mc6k.
# Variants: _1ep = one epoch instead of the default, _r64 = LoRA rank 64, not 128.
#
# Names must be unique across all accounts. progress() reads poc/runs/<name>.log,
# so two jobs sharing a name read each other's step counts, and the resume logic
# then finds no matching checkpoint and restarts the run from zero. Every queued
# job therefore carries its account tag; the three already-running jobs predate
# the convention and are unique on their own.
QUEUES = {
    "genlabs": [
        dict(job("fable", "fork_f_32k.jsonl", 4, 30720, 3, 128), ref="genlabs/run-d0cf92ae3177472b8c07519252328eb4/step-88"),
        job("union_a", E, 8, 16384, 2, 128),
        job("fable_1ep_a", "fork_f_32k.jsonl", 4, 30720, 1, 128),
    ],
    "caeso-malik-cgyu96ql": [
        dict(job("union", E, 8, 16384, 2, 128), ref="caeso-malik-cgyu96ql/run-fbd740913ad243799e9814479237f9b9/step-56"),
        job("fable_b", "fork_f_32k.jsonl", 4, 30720, 3, 128),
        job("union_r64_b", E, 8, 16384, 1, 64),
        job("orchard_r64_b", O, 4, 24576, 2, 64),
    ],
    # Third account: its own workflow (train3.yml), so it starts while the other
    # two are mid-session. Job names must be unique across accounts — progress()
    # reads poc/runs/<name>.log, so reusing "fable" would read the other run's steps.
    "dj49mc6k": [
        job("orchard_c", O, 4, 24576, 2, 128),
        job("fable_c", "fork_f_32k.jsonl", 4, 30720, 3, 128),
    ],
}

# A driver only ever owns the accounts it was started with, and only those whose
# token is present: two drivers on one account would delete each other's sessions.
_only = os.environ.get("ACCOUNTS", "").strip()
if _only:
    QUEUES = {a: q for a, q in QUEUES.items() if a in set(_only.split(","))}
QUEUES = {a: q for a, q in QUEUES.items() if TOKENS.get(a)}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def api(path: str, token: str, timeout: int = 30):
    req = urllib.request.Request("https://api.fireworks.ai" + path,
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except Exception:
        return {}


def delete_session(acct: str, token: str, sid: str) -> None:
    req = urllib.request.Request(
        f"https://api.fireworks.ai/v1/accounts/{acct}/trainingSessions/{sid}",
        headers={"Authorization": f"Bearer {token}"}, method="DELETE")
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass


def free_slot(acct: str, token: str) -> None:
    """Close sessions a dead client left holding the account's only slot."""
    sess = api(f"/v1/accounts/{acct}/trainingSessions?pageSize=6", token)
    for s in sess.get("trainingSessions") or []:
        state, sid = s.get("state", ""), s.get("name", "").split("/")[-1]
        if sid and state in ("READY", "RUNNING", "PENDING", "CREATING"):
            delete_session(acct, token, sid)
            log(f"{acct}: closed stale session {sid} ({state})")


def newest_checkpoint(acct: str, token: str) -> str | None:
    sess = api(f"/v1/accounts/{acct}/trainingSessions?pageSize=6", token)
    best, best_time = None, ""
    for s in (sess.get("trainingSessions") or [])[:3]:
        sid = s.get("name", "").split("/")[-1]
        if not sid:
            continue
        for c in (api(f"/v1/accounts/{acct}/trainingSessions/{sid}/checkpoints?pageSize=50",
                      token).get("trainingSessionCheckpoints") or []):
            cname = c.get("checkpointName") or c.get("name", "").split("/")[-1]
            if "-step-" not in cname:
                continue
            run_id, step = cname.split("-step-", 1)
            if run_id.startswith("run-") and step.isdigit() and c.get("createTime", "") > best_time:
                best_time, best = c.get("createTime", ""), f"{acct}/{run_id}/step-{step}"
    return best


def job_checkpoint(acct: str, token: str, j) -> str | None:
    """Newest checkpoint that belongs to this job, matched by its log step.

    newest_checkpoint() alone can return another job's checkpoint on the same
    account, which restarts a job at the wrong place. A checkpoint sits at or
    just below the last step this job logged, so only near matches count.
    """
    steps, _ = progress(j)
    if steps <= 0:
        return None
    best, best_step = None, -1
    sess = api(f"/v1/accounts/{acct}/trainingSessions?pageSize=6", token)
    for s in (sess.get("trainingSessions") or [])[:4]:
        sid = s.get("name", "").split("/")[-1]
        if not sid:
            continue
        for c in (api(f"/v1/accounts/{acct}/trainingSessions/{sid}/checkpoints?pageSize=200",
                      token).get("trainingSessionCheckpoints") or []):
            cname = c.get("checkpointName") or c.get("name", "").split("/")[-1]
            if "-step-" not in cname:
                continue
            run_id, step = cname.split("-step-", 1)
            if not (run_id.startswith("run-") and step.isdigit()):
                continue
            n = int(step)
            if n <= steps and steps - n <= 40 and n > best_step:
                best, best_step = f"{acct}/{run_id}/step-{n}", n
    return best


def log_path(j) -> Path:
    return RUNS / f"{j['name']}.log"


def progress(j) -> tuple[int, bool]:
    p = log_path(j)
    if not p.exists():
        return 0, False
    steps, done = 0, False
    with p.open(errors="replace") as f:
        for line in f:
            if '"step"' in line and '"ce_loss"' in line:
                try:
                    steps = max(steps, json.loads(line)["step"])
                except Exception:
                    pass
            if any(m in line for m in DONE_MARKERS):
                done = True
    return steps, done


def tail(j, n: int = 8) -> str:
    p = log_path(j)
    return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else ""


def launch(acct: str, j, ref: str | None) -> subprocess.Popen:
    cmd = [PY, "-u", "-m", "poc.sft_launch", "--launch",
           "--dataset", j["data"], "--eval-dataset", EVAL,
           "--epochs", str(j["epochs"]), "--batch-size", str(j["batch"]),
           "--max-seq-len", str(j["seq"]), "--lora-rank", str(j["rank"]),
           "--log-path", f"poc/sft_logs/{j['name']}", "--max-eval-seqs", "11",
           "--dcp-save-interval", str(SAVE_EVERY), "--output-model-id", j["model"]]
    if ref:
        cmd += ["--init-from-checkpoint", ref]
    with log_path(j).open("a", buffering=1) as f:
        f.write(f"\n=== foreman {time.strftime('%H:%M:%S')} {j['name']} "
                f"epochs={j['epochs']} rank={j['rank']} ref={ref} ===\n")
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=ROOT,
                                env={**os.environ, "FIREWORKS_API_KEY": TOKENS[acct]},
                                start_new_session=True)


def save_state(state) -> None:
    STATE.write_text(json.dumps({a: {"idx": s["idx"]} for a, s in state.items()}))


def load_state() -> dict:
    saved = {}
    if STATE.exists():
        try:
            saved = json.loads(STATE.read_text())
        except Exception:
            saved = {}
    return {a: {"idx": int(saved.get(a, {}).get("idx", 0)), "proc": None, "attempts": 0,
                "started": 0.0, "bad_ref": False, "done": False, "last_steps": 0} for a in QUEUES}


def absorb_more(state) -> None:
    """Pick up jobs appended at runtime, so the queue never runs dry mid-session."""
    if not MORE.exists():
        return
    try:
        extra = json.loads(MORE.read_text())
    except Exception as e:
        log(f"queue_more.json unreadable ({e}); ignoring")
        MORE.unlink(missing_ok=True)
        return
    for acct, jobs in extra.items():
        if acct not in QUEUES or not jobs:
            continue
        QUEUES[acct].extend(jobs)
        state[acct]["done"] = False
        log(f"{acct}: appended {len(jobs)} job(s) → queue depth {len(QUEUES[acct])}")
    MORE.unlink(missing_ok=True)


def main() -> None:
    (RUNS / "foreman.pid").write_text(str(os.getpid()))
    state = load_state()
    log("foreman up", json.dumps({a: len(q) for a, q in QUEUES.items()}),
        "resume_idx", json.dumps({a: s["idx"] for a, s in state.items()}))
    while True:
        absorb_more(state)
        for acct, q in QUEUES.items():
            st = state[acct]
            if st["done"] or st["idx"] >= len(q):
                continue
            if st["proc"] is not None and st["proc"].poll() is None:
                continue

            if st["proc"] is not None:
                j = q[st["idx"]]
                steps, done = progress(j)
                alive_for, t = time.time() - st["started"], tail(j)
                log(f"{acct}/{j['name']} exited after {alive_for:.0f}s at step {steps}")
                st["proc"] = None
                if steps > st.get("last_steps", 0):
                    log(f"{j['name']}: progress {st.get('last_steps', 0)}→{steps}, attempt budget reset")
                    st["attempts"] = 0
                if done:
                    log(f"{j['name']}: DONE ({j['model']}) → next")
                    st["idx"] += 1
                    st["attempts"], st["bad_ref"] = 0, False
                    save_state(state)
                    if st["idx"] >= len(q):
                        st["done"] = True
                        log(f"{acct}: queue finished")
                    continue
                if alive_for < 150 and ("no committed client recovery state" in t
                                        or "NOT_FOUND" in t or "not accessible" in t):
                    st["bad_ref"] = True
                    log(f"{j['name']}: checkpoint ref unusable → next launch goes fresh")
                if "429" in t or "RATE_LIMIT" in t:
                    log(f"{j['name']}: slot busy, backing off 60s")
                    time.sleep(60)

            j = q[st["idx"]]
            if st["attempts"] >= MAX_ATTEMPTS:
                log(f"{j['name']}: {MAX_ATTEMPTS} failed launches → skipping")
                st["idx"] += 1
                st["attempts"], st["bad_ref"] = 0, False
                save_state(state)
                continue

            ref = None
            if not st["bad_ref"]:
                ref = job_checkpoint(acct, TOKENS[acct], j) or j.get("ref")
            if DRY:
                log(f"DRY would launch {acct}/{j['name']} ref={ref} "
                    f"batch={j['batch']} seq={j['seq']} epochs={j['epochs']} rank={j['rank']}")
                st["idx"] = len(q)
                continue
            free_slot(acct, TOKENS[acct])
            st["proc"] = launch(acct, j, ref)
            st["started"], st["attempts"] = time.time(), st["attempts"] + 1
            log(f"{acct}/{j['name']}: launch #{st['attempts']} pid={st['proc'].pid} ref={ref}")
            st["last_steps"] = progress(j)[0]
            save_state(state)

        if DRY:
            return
        if all(s["done"] or s["idx"] >= len(QUEUES[a]) for a, s in state.items()):
            log("queues finished — waiting for queue_more.json (never exits)")
        time.sleep(POLL)


if __name__ == "__main__":
    main()
