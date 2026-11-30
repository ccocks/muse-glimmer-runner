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
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# Set PY=python on a runner without a local virtualenv (e.g. GitHub Actions).
PY = os.environ.get("PY", ".venv/bin/python")
DRY = "--dry-run" in sys.argv
ROOT = Path(__file__).resolve().parents[2]
# `python poc/runs/foreman.py` puts poc/runs on sys.path, not the repo root, so
# `import poc.wave_data` raised ModuleNotFoundError and every shard job was
# skipped as "data missing" — dj49 idled from 22:55 with its whole queue marked
# done and nothing trained. Works identically under `python -m poc.runs.foreman`.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUNS = ROOT / "poc/runs"
STATE = Path(os.environ.get("FOREMAN_STATE") or str(RUNS / "foreman_state.json"))
MORE = RUNS / "queue_more.json"
SAVE_EVERY = 8
MAX_ATTEMPTS = 12  # 60 relaunches of a wedged job is 90+ minutes of nothing
MAX_STALL = 2      # back-to-back launches that end on the same step: it cannot finish
POLL = 10
# 300 held-out greghavens 'val' rows: a split training never touches. The old
# 11-row eval could not distinguish two adapters; every run now scores on this.
EVAL = "poc/data/eval_agent_300.jsonl"
DONE_MARKERS = ("Promoting", "saved model", "training complete")
TOKENS = {"genlabs": os.environ.get("FIREWORKS_TOKEN", ""),
          "caeso-malik-cgyu96ql": os.environ.get("FIREWORKS_TOKEN2", ""),
          "dj49mc6k": os.environ.get("FIREWORKS_TOKEN3", "")}

C = "poc/data/traces/clean"
E = f"{C}/fork_e_union_16k.jsonl"
O = f"{C}/real_orchard_22k.jsonl"
# 1 epoch over ~34M tokens, built by poc/build_mixes.py. The _b file is a
# different sample of the same recipe, so wave 2 adds unseen rows instead of
# running the same rows twice (that is what produced fable's CE 0.0073).
MIX_T = f"{C}/mix_teacher.jsonl"
MIX_T_B = f"{C}/mix_teacher_b.jsonl"
MIX_U = f"{C}/mix_ultra.jsonl"
MIX_U_B = f"{C}/mix_ultra_b.jsonl"
MIX_V = f"{C}/mix_verified.jsonl"
MIX_V_B = f"{C}/mix_verified_b.jsonl"


def job(name, src, batch, seq, epochs, rank):
    return {"name": name, "data": f"{C}/{src}" if not src.startswith("poc/") else src,
            "batch": batch, "seq": seq, "epochs": epochs, "rank": rank,
            "model": f"trace-{name.replace('_', '-')}"}


# Sized to fill a session, not to finish in half an hour.
#
# Queue, 2026-11-28 evening. Wave 1+2: every job trains ONE epoch over ~34M
# tokens of a mixed corpus, so no row repeats inside a run. Names are the data,
# not codenames:
#   mix_teacher  = greghavens 30% / orchard 30% / UltraData 30% / fable 10%
#   mix_ultra    = UltraData 55% / greghavens 20% / orchard 15% / union 10%
#   mix_verified = orchard 40% / greghavens 25% / UltraData 25% / union 10%
# `_b` is a second, disjoint sample of the same recipe: wave 2 sees new rows.
#
# Wave 3+4 (added 23:45): Open-SWE-Traces per-turn rows, one 100 MB shard per
# job (~175M tokens, ~6 h) and one WebArena-Pro coding-agent arm. Shards are
# fetched and exploded at run time by poc/wave_data.py, so the repo carries no
# shard data; offsets differ per account so no two accounts see the same rows.
#
# The completed runs (fable, union, orchard_c and the earlier forks) keep their
# logs and checkpoints in poc/runs/ and poc/sft_logs/; they are history, not part
# of the queue. Names must stay unique across accounts because progress() reads
# poc/runs/<name>.log.
QUEUES = {
    "genlabs": [
        job("mix_teacher", MIX_T, 8, 24576, 1, 128),
        job("mix_teacher_b", MIX_T_B, 8, 24576, 1, 128),
        job("oswe_cc", "oswe_cc.jsonl", 8, 24576, 1, 128),
        job("oswe_swe", "oswe_swe.jsonl", 8, 24576, 1, 128),
        job("oswe_oh", "oswe_oh.jsonl", 8, 24576, 1, 128),
        job("oswe_cc2", "oswe_cc2.jsonl", 8, 24576, 1, 128),
        # Per-model WebArena arms are denser than the cohort repo: Codex GPT-6.2
        # produced 3,613 rows (41.5M tokens) from its 192 successes.
        job("wa_codex", "wa_codex.jsonl", 8, 24576, 1, 128),
        # Full-throttle tail: without these genlabs idles ~7 h before the promo
        # expires. Fresh claudecode/opencode shards, never trained here.
        job("oswe_cc4", "oswe_cc4.jsonl", 8, 24576, 1, 128),
        job("oswe_oc3", "oswe_oc3.jsonl", 8, 24576, 1, 128),
    ],
    "caeso-malik-cgyu96ql": [
        job("mix_ultra", MIX_U, 8, 24576, 1, 128),
        job("mix_ultra_b", MIX_U_B, 8, 24576, 1, 128),
        job("oswe_oc", "oswe_oc.jsonl", 8, 24576, 1, 128),
        job("oswe_ms", "oswe_ms.jsonl", 8, 24576, 1, 128),
        # Replaces one Open-SWE shard: advanced-only OpenCode rows (the hard,
        # multi-step ones) instead of another samey sweagent shard.
        job("oc_adv", "oc_adv.jsonl", 8, 24576, 1, 128),
        job("oswe_oc2", "oswe_oc2.jsonl", 8, 24576, 1, 128),
        job("wa_gemini", "wa_gemini.jsonl", 8, 24576, 1, 128),
        # Full-throttle tail (see genlabs): caeso otherwise idles ~13 h.
        job("oswe_oc4", "oswe_oc4.jsonl", 8, 24576, 1, 128),
        job("oswe_cc5", "oswe_cc5.jsonl", 8, 24576, 1, 128),
    ],
    "dj49mc6k": [
        job("mix_verified", MIX_V, 8, 24576, 1, 128),
        job("mix_verified_b", MIX_V_B, 8, 24576, 1, 128),
        job("wa_pro", "wa_pro.jsonl", 8, 24576, 1, 128),
        job("oswe_ms2", "oswe_ms2.jsonl", 8, 24576, 1, 128),
        job("oswe_oh2", "oswe_oh2.jsonl", 8, 24576, 1, 128),
        job("oswe_cc3", "oswe_cc3.jsonl", 8, 24576, 1, 128),
        # Full-throttle tail (see genlabs): dj49 otherwise idles ~14 h.
        job("oswe_cc6", "oswe_cc6.jsonl", 8, 24576, 1, 128),
        job("oswe_oc5", "oswe_oc5.jsonl", 8, 24576, 1, 128),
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


def ensure_data(j) -> bool:
    """Materialise a wave-3/4 corpus from its HF shard, just before launch.

    Only the shard this job needs is fetched (~100 MB, ~30 s), never the whole
    queue: twelve corpora unpacked at once would be ~10 GB on a 14 GB runner.
    """
    p = Path(j["data"])
    if p.exists():
        return True
    stem = p.stem
    try:
        from poc.wave_data import CORPORA, build
    except Exception as e:
        log(f"wave builder unavailable ({e})")
        return False
    if stem not in CORPORA:
        return False
    try:
        build(stem)
    # wave_data raises SystemExit when a harness has too few shards left; that
    # escaped this handler and killed the whole driver on the way to a launch.
    except (Exception, SystemExit) as e:
        log(f"{j['name']}: wave build failed: {e}")
    return p.exists()


def prefetch_next(acct: str, q, st) -> None:
    """Build the next job's corpus while the current one is still training.

    A build at launch costs 2–5 minutes of an idle GPU slot per handoff, and a
    build that fails at launch used to skip the job outright. Starting it in the
    background as soon as its predecessor is running turns the handoff into a
    session launch instead of a download.
    """
    nxt = st["idx"] + 1
    if nxt >= len(q):
        return
    j = q[nxt]
    try:
        if Path(j["data"]).exists():
            return
    except OSError:
        return
    if time.time() - PREFETCH.get(j["name"], 0.0) < 900:
        return
    PREFETCH[j["name"]] = time.time()

    def run() -> None:
        try:
            ok = ensure_data(j)
            log(f"{j['name']}: prefetch {'ready' if ok else 'failed'}")
        except (Exception, SystemExit) as e:  # a prefetch must never kill the loop
            log(f"{j['name']}: prefetch failed: {str(e)[:200]}")

    log(f"{acct}: prefetching next corpus {j['name']}")
    threading.Thread(target=run, daemon=True).start()


def cleanup_data(j) -> None:
    """Delete a finished job's generated corpus to keep the runner disk free.

    Each Open-SWE corpus is 1–2 GB. With six more jobs queued, leaving every
    finished corpus on the 14 GB runner fills the disk and later builds (and so
    later launches) fail. Corpora are deterministic and rebuilt on demand, so a
    finished job's copy is disposable; committed data/ files are never touched.
    """
    p = Path(j["data"])
    try:
        from poc.wave_data import CORPORA
    except Exception:
        return
    if p.stem not in CORPORA or not p.exists():
        return
    try:
        mb = p.stat().st_size / 1e6
        p.unlink()
        log(f"{j['name']}: freed {mb:.0f} MB corpus")
    except OSError as e:
        log(f"{j['name']}: corpus not deleted ({e})")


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
            # A save lands as its step finishes, so the newest checkpoint can be
            # up to one save interval ahead of the last line in the log. Using
            # it loses nothing; the old ``n <= steps`` rule stepped back to the
            # previous save and recomputed up to 8 steps (~2 min) on every
            # restart.
            if n <= steps + SAVE_EVERY and steps - n <= 40 and n > best_step:
                best, best_step = f"{acct}/{run_id}/step-{n}", n
    return best


PENDING = RUNS / "pending_models.json"
# Corpus name → when its background build was last started, so a failed prefetch
# is not restarted on every 10-second poll.
PREFETCH: dict[str, float] = {}
BASE_MODEL = "accounts/fireworks/models/muse-glimmer-30b"


def checkpoint_step(ck) -> int:
    """Step from a checkpoint name. Promotable ones end in `-step-717-00f2cfb9`,
    so the old `split('-step-')[-1].isdigit()` test silently ignored every one."""
    m = re.search(r"-step-(\d+)(?:-[0-9a-f]+)?$",
                  ck.get("checkpointName") or ck.get("name", ""))
    return int(m.group(1)) if m else -1


def model_exists(acct: str, token: str, model_id: str) -> bool | None:
    """Is the adapter actually published? The step count only says the job ran.

    None = could not tell (API blip), which callers treat as not-yet: tracking a
    model that already exists is harmless, forgetting one is not.
    """
    d = api(f"/v1/accounts/{acct}/models?pageSize=200", token)
    if not d:
        return None
    return any((m.get("name") or "").split("/")[-1] == model_id
               for m in d.get("models") or [])


def promotable_checkpoint(acct: str, token: str, j) -> str | None:
    """Newest promotable checkpoint from this job's own run.

    The trainer writes a promotable (inference) checkpoint at finalisation, so
    one existing means the weights were exportable even if the promote call
    itself never landed. Training-only checkpoints cannot be promoted.
    """
    steps, _ = progress(j)
    best, best_step = None, -1
    sess = api(f"/v1/accounts/{acct}/trainingSessions?pageSize=6", token)
    for s in (sess.get("trainingSessions") or [])[:4]:
        sid = (s.get("name") or "").split("/")[-1]
        if not sid:
            continue
        for c in (api(f"/v1/accounts/{acct}/trainingSessions/{sid}/checkpoints?pageSize=200",
                      token).get("trainingSessionCheckpoints") or []):
            if not c.get("promotable"):
                continue
            n = checkpoint_step(c)
            if n < 0 or (steps and not (n <= steps and steps - n <= 40)):
                continue
            if n > best_step:
                best, best_step = c.get("name", ""), n
    return best


def promote_checkpoint(acct: str, token: str, checkpoint: str, model_id: str) -> bool:
    """Publish an existing checkpoint under the job's model name.

    Same call the recipe makes at the end of a run, so the weights are the ones
    already trained; this only avoids retraining a finished job to get them.
    """
    try:
        from fireworks.training.sdk import FireworksClient
        fw = FireworksClient(api_key=token, base_url="https://api.fireworks.ai")
        fw.promote_session_checkpoint(name=checkpoint, output_model_id=model_id,
                                      base_model=BASE_MODEL)
        return True
    except Exception as e:  # noqa: BLE001 - a failed salvage must not kill the queue
        msg = str(e)
        if "already exists" in msg:
            return True  # an earlier or concurrent promotion owns the name
        log(f"promote {model_id} failed: {msg[:200]}")
        return False


def load_pending() -> list[dict]:
    try:
        return json.loads(PENDING.read_text())
    except Exception:
        return []


def save_pending(items: list[dict]) -> None:
    try:
        PENDING.write_text(json.dumps(items, indent=1))
    except Exception as e:
        log(f"pending_models.json unwritable: {e}")


def remember_missing(pending: list[dict], acct: str, j, checkpoint: str | None) -> None:
    """Record an adapter that finished training but did not publish."""
    if any(p["acct"] == acct and p["model"] == j["model"] for p in pending):
        return
    pending.append({"acct": acct, "model": j["model"], "job": j["name"],
                    "checkpoint": checkpoint, "first": time.time(),
                    "tries": 1, "last_try": time.time()})
    save_pending(pending)


def recheck_pending(pending: list[dict]) -> None:
    """Promotions land minutes to hours after a run ends.

    Nothing else ever looks again, so a late adapter was silently lost. Keeps
    asking, re-promotes from the checkpoint when it can, and gives up loudly.
    """
    keep = []
    changed = False
    for p in pending:
        tok = TOKENS.get(p["acct"], "")
        if not tok:
            continue
        if model_exists(p["acct"], tok, p["model"]) is True:
            log(f"{p['model']}: late promotion landed → adapter present")
            changed = True
            continue
        age = time.time() - p.get("first", time.time())
        tries = p.get("tries", 0)
        if age > 3 * 3600 or tries >= 8:
            log(f"{p['model']}: ADAPTER MISSING after {age / 3600:.1f}h, {tries} attempts")
            changed = True
            continue
        if time.time() - p.get("last_try", 0) > 600:
            cp = p.get("checkpoint")
            if not cp:
                cp = promotable_checkpoint(p["acct"], tok,
                                           {"name": p["job"], "model": p["model"]})
                p["checkpoint"] = cp
            if cp:
                log(f"{p['model']}: retry promote from {cp.split('/')[-1]}")
                promote_checkpoint(p["acct"], tok, cp, p["model"])
            p["tries"], p["last_try"] = tries + 1, time.time()
            changed = True
        keep.append(p)
    if changed:
        pending[:] = keep
        save_pending(pending)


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


def planned_steps(j) -> int:
    """Planned optimizer steps, taken from this job's own preflight banner.

    The trainer's exit code is not a completion signal: a failed promotion used
    to return non-zero *after* the last step and before "training complete" was
    logged, so a finished epoch looked like a crash and restarted from scratch.
    Reaching the planned step count is the reliable signal.
    """
    p = log_path(j)
    if not p.exists():
        return 0
    n = 0
    for line in p.read_text(errors="replace").splitlines():
        if "steps ≈" in line:
            try:
                n = int(line.split("steps ≈")[1].split()[0].replace(",", ""))
            except Exception:
                pass
    return n


def tail(j, n: int = 8) -> str:
    p = log_path(j)
    return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else ""


def record_cursor(j, ref: str) -> None:
    """Make dataloader.json carry the step of the checkpoint we resume from.

    A serverless cross-run resume restores the weights but takes the recipe
    step from ``poc/sft_logs/<job>/dataloader.json``. On 30 Nov the progress
    commit that held that file was rejected, so the next run passed the right
    checkpoint ref, loaded its weights, and then started at step 0: both jobs
    retrained 1,152 and 1,192 steps they had already done. Recording the ref's
    step here makes the resume keep its place even when the manifest is gone.
    """
    if not ref or "/step-" not in ref:
        return
    try:
        step = int(ref.rsplit("/step-", 1)[1])
    except ValueError:
        return
    p = Path("poc/sft_logs") / j["name"] / "dataloader.json"
    try:
        data = json.loads(p.read_text())
    except Exception:
        data = {"schema_version": 1, "checkpoints": {}}
    cks = data.setdefault("checkpoints", {})
    key = f"step-{step}"
    if key in cks:
        return
    cks[key] = {"step": step, "data_consumed": step * j["batch"] + 16}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, separators=(",", ":")))
        log(f"{j['name']}: recorded {key} in dataloader.json so the resume keeps its step")
    except OSError as e:
        log(f"{j['name']}: could not record {key}: {e}")


def launch(acct: str, j, ref: str | None) -> subprocess.Popen:
    cmd = [PY, "-u", "-m", "poc.sft_launch", "--launch",
           "--dataset", j["data"], "--eval-dataset", EVAL,
           "--epochs", str(j["epochs"]), "--batch-size", str(j["batch"]),
           "--max-seq-len", str(j["seq"]), "--lora-rank", str(j["rank"]),
           "--log-path", f"poc/sft_logs/{j['name']}", "--max-eval-seqs", "200",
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
                "started": 0.0, "bad_ref": False, "done": False, "last_steps": 0,
                "stall": 0, "data_next": 0.0, "build_tries": 0} for a in QUEUES}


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
    pending = load_pending()
    log("foreman up", json.dumps({a: len(q) for a, q in QUEUES.items()}),
        "resume_idx", json.dumps({a: s["idx"] for a, s in state.items()}),
        "pending_models", len(pending))
    while True:
        absorb_more(state)
        recheck_pending(pending)
        for acct, q in QUEUES.items():
            st = state[acct]
            if st["done"] or st["idx"] >= len(q):
                continue
            if st["proc"] is not None and st["proc"].poll() is None:
                prefetch_next(acct, q, st)
                continue
            if st.get("data_next", 0.0) > time.time():
                continue

            if st["proc"] is not None:
                j = q[st["idx"]]
                steps, done = progress(j)
                alive_for, t = time.time() - st["started"], tail(j)
                log(f"{acct}/{j['name']} exited after {alive_for:.0f}s at step {steps}")
                planned = planned_steps(j)
                # 95%, not exact: the last partial batch is dropped, so a
                # finished epoch lands a few steps below the banner estimate.
                if planned and steps >= max(1, int(planned * 0.95)):
                    # 95% of the steps is a proxy; the model is the fact. A run
                    # killed after its last step but before promotion leaves
                    # nothing behind, and the old code advanced anyway. Check,
                    # re-promote from the checkpoint, and never forget it.
                    if model_exists(acct, TOKENS[acct], j["model"]) is True:
                        log(f"{j['name']}: reached {steps}/{planned}, "
                            f"{j['model']} present → done")
                    else:
                        cp = promotable_checkpoint(acct, TOKENS[acct], j)
                        if cp:
                            promote_checkpoint(acct, TOKENS[acct], cp, j["model"])
                        remember_missing(pending, acct, j, cp)
                        log(f"{j['name']}: reached {steps}/{planned} but "
                            f"{j['model']} is absent — "
                            f"{'re-promoted from ' + cp.split('/')[-1] if cp else 'no promotable checkpoint'}; "
                            f"tracked in pending_models.json")
                    done = True
                if "already exists" in t:
                    log(f"{j['name']}: output model already promoted → done")
                    done = True
                st["proc"] = None
                if steps > st.get("last_steps", 0):
                    log(f"{j['name']}: progress {st.get('last_steps', 0)}→{steps}, attempt budget reset")
                    st["attempts"], st["stall"] = 0, 0
                elif not done:
                    # A job that dies on the same step every launch will never
                    # finish, yet it got the full 12-attempt budget: dj49 spent
                    # 21:31→22:50 re-launching one and never trained.
                    st["stall"] = st.get("stall", 0) + 1
                    if st["stall"] >= MAX_STALL:
                        log(f"{j['name']}: no progress past step {steps} on {st['stall']} "
                            f"launches → giving up on it")
                        st["attempts"] = MAX_ATTEMPTS
                if done:
                    log(f"{j['name']}: DONE ({j['model']}) → next")
                    cleanup_data(j)
                    st["idx"] += 1
                    st["attempts"], st["bad_ref"], st["stall"] = 0, False, 0
                    save_state(state)
                    if st["idx"] >= len(q):
                        st["done"] = True
                        log(f"{acct}: queue finished")
                    continue
                # A corpus the preflight rejects can never train: one bad row
                # used to crash every launch, and because a dead session takes
                # its checkpoint with it, the job restarted from step 0 forever.
                if "DATASET_INVALID" in t:
                    log(f"{j['name']}: corpus rejected by preflight → skipping")
                    st["idx"] += 1
                    st["attempts"], st["bad_ref"] = 0, False
                    save_state(state)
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
                st["attempts"], st["bad_ref"], st["stall"] = 0, False, 0
                save_state(state)
                continue
            # A restart can land on a job whose adapter already published (the
            # state file is only as fresh as the last commit). Launching it again
            # retrains an epoch that already exists, so check before burning a slot.
            if model_exists(acct, TOKENS[acct], j["model"]) is True:
                log(f"{j['name']}: {j['model']} already exists → skipping, no retrain")
                st["idx"] += 1
                st["attempts"], st["bad_ref"], st["stall"] = 0, False, 0
                save_state(state)
                continue

            # Wave 3+ data is built at run time from HF shards. If that build
            # failed the file is absent: skip the job instead of wedging the
            # queue behind a launch that can never read its corpus.
            if not ensure_data(j):
                # A flaky HF fetch used to skip the job for the whole promo. Retry
                # with a gap, and only give up after the same budget a failing
                # launch gets. Counted separately: a slow download must not eat
                # the launch budget and make one later crash skip the job.
                st["build_tries"] = st.get("build_tries", 0) + 1
                if st["build_tries"] >= MAX_ATTEMPTS:
                    log(f"{j['name']}: data missing ({j['data']}) after "
                        f"{st['build_tries']} builds → skipped")
                    st["idx"] += 1
                    st["attempts"], st["bad_ref"], st["build_tries"] = 0, False, 0
                    save_state(state)
                else:
                    st["data_next"] = time.time() + 120
                    log(f"{j['name']}: build failed, retry "
                        f"{st['build_tries']}/{MAX_ATTEMPTS} in 120s")
                continue

            st["build_tries"] = 0
            ref = None
            if not st["bad_ref"]:
                ref = job_checkpoint(acct, TOKENS[acct], j) or j.get("ref")
            if DRY:
                log(f"DRY would launch {acct}/{j['name']} ref={ref} "
                    f"batch={j['batch']} seq={j['seq']} epochs={j['epochs']} rank={j['rank']}")
                st["idx"] = len(q)
                continue
            free_slot(acct, TOKENS[acct])
            if ref:
                record_cursor(j, ref)
            st["proc"] = launch(acct, j, ref)
            st["started"], st["attempts"] = time.time(), st["attempts"] + 1
            log(f"{acct}/{j['name']}: launch #{st['attempts']} pid={st['proc'].pid} ref={ref}")
            st["last_steps"] = progress(j)[0]
            save_state(state)

        if DRY:
            return
        if all(s["done"] or s["idx"] >= len(QUEUES[a]) for a, s in state.items()):
            log(f"queues finished — {len(pending)} adapter(s) still unverified "
                f"in pending_models.json; waiting for queue_more.json")
        elif pending:
            log(f"{len(pending)} adapter(s) pending verification: "
                f"{', '.join(p['model'] for p in pending)}")
        time.sleep(POLL)


if __name__ == "__main__":
    main()
