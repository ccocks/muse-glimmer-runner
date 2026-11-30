"""Build wave-3/4 corpora at run time from Open-SWE-Traces shards.

The repo cannot hold an 18-hour queue: each 2-shard corpus is ~120M tokens and
the queue needs ~1.5B. Shards are ~100 MB each, so a run downloads only the two
it needs, explodes them into per-turn rows (poc.build_wave3) and keeps the
result in `poc/data/traces/clean/`, where the foreman already looks.

Deterministic: shards are picked by a stable sort of the HF file list, so the
same corpus name yields the same rows on every run — that matters because a
job resumes from a checkpoint and its data must not shift underneath it.

    python -m poc.wave_data --needed     # build every listed corpus not on disk
    python -m poc.wave_data --one oswe_cc

Shards are staged in /tmp and deleted; only the finished .jsonl is kept.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import threading
import urllib.request
from pathlib import Path

from poc.build_wave3 import oswe

REPO = "nvidia/Open-SWE-Traces"
API = f"https://huggingface.co/api/datasets/{REPO}?blobs=true"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
DEST = Path("poc/data/traces/clean")
TMP = Path("/tmp/wave_shards")

# name -> (harness, offset into that harness's shard list, how many shards).
# Offsets differ per account so no two accounts ever train the same rows.
#
# ONE shard per job: ~100 MB of parquet explodes to ~175M tokens of per-turn
# rows, which is ~6 h at the measured 8k tok/s — a full driver run, and a size
# that still resumes cleanly from an 8-step checkpoint.
CORPORA = {
    # account 1 (genlabs)
    "oswe_cc": ("claudecode", 0, 1),
    "oswe_swe": ("sweagent", 0, 1),
    "oswe_oh": ("openhands", 0, 1),
    "oswe_cc2": ("claudecode", 1, 1),
    # account 2 (caeso)
    "oswe_oc": ("opencode", 0, 1),
    "oc_adv": ("opencode_adv", 0, 1),
    "oswe_ms": ("minisweagent", 0, 1),
    "oswe_swe2": ("sweagent", 1, 1),
    "oswe_oc2": ("opencode", 1, 1),
    # account 3 (dj49mc6k)
    "oswe_ms2": ("minisweagent", 1, 1),
    "oswe_oh2": ("openhands", 1, 1),
    "oswe_cc3": ("claudecode", 2, 1),
    "oswe_oc3": ("opencode", 2, 1),
    # Full-throttle tail: shards 3–5 of the two harnesses the user rates highest,
    # so every account keeps training until the promo expires.
    "oswe_cc4": ("claudecode", 3, 1),
    "oswe_cc5": ("claudecode", 4, 1),
    "oswe_cc6": ("claudecode", 5, 1),
    "oswe_oc4": ("opencode", 3, 1),
    "oswe_oc5": ("opencode", 4, 1),
}
# Committed corpora are unzipped by the workflow; nothing to build here.
PRESENT = {"wa_pro"}


def _list(harness: str) -> list[str]:
    req = urllib.request.Request(API, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=90) as r:
        sib = json.load(r).get("siblings", [])
    # ~100 MB shards: small enough to fetch in seconds, large enough to be real.
    got = [(s.get("size") or 0, s["rfilename"]) for s in sib
           if s["rfilename"].startswith(f"data/{harness}/")
           and s["rfilename"].endswith(".parquet")
           and 60e6 <= (s.get("size") or 0) <= 250e6]
    return [n for _, n in sorted(got)]


_BUILD_LOCKS: dict[str, threading.RLock] = {}
_BUILD_GUARD = threading.Lock()


def _lock(name: str) -> threading.RLock:
    with _BUILD_GUARD:
        return _BUILD_LOCKS.setdefault(name, threading.RLock())


def build(name: str) -> Path:
    harness, off, n = CORPORA[name]
    out = DEST / f"{name}.jsonl"
    # One build per corpus at a time: the prefetch thread and a launch can ask
    # for the same file at handoff, and two writers sharing a temp name would
    # corrupt it. The second caller waits, then finds the finished file.
    with _lock(name):
        if out.exists():
            return out
        if harness == "opencode_adv":
            # Advanced-only rows from Nemotron-SFT-OpenCode-v1, streamed by
            # poc/opencode_adv.py; not an Open-SWE harness.
            from poc.opencode_adv import build as build_advanced
            return build_advanced(name)
        files = _list(harness)[off:off + n]
        if len(files) < n:
            raise SystemExit(f"{name}: only {len(files)} shards left for {harness} at offset {off}")
        TMP.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in files:
            p = TMP / Path(f).name
            if not p.exists():
                urllib.request.urlretrieve(RAW + f, p)
            rs, _ = oswe(p)
            rows.extend(rs)
            p.unlink(missing_ok=True)
        rows.sort(key=lambda r: (str(r["messages"][1].get("content"))[:120],
                                 json.dumps(r["messages"][-1])[:200]))
        DEST.mkdir(parents=True, exist_ok=True)
        # Write then rename: a prefetch can be interrupted (runner killed, HF
        # stall) without leaving a truncated corpus that a launch would accept.
        tmp = out.with_name(f"{name}.jsonl.tmp{os.getpid()}")
        with tmp.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, out)
    from poc.build_new import est_tokens
    toks = sum(est_tokens(r["messages"]) for r in rows)
    print(f"{name}: {len(rows)} rows from {len(files)} {harness} shards, ~{toks/1e6:.0f}M tokens")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--one", default="")
    ap.add_argument("--needed", action="store_true")
    a = ap.parse_args()
    names = [a.one] if a.one else (list(CORPORA) if a.needed else [])
    if a.needed:
        names = [n for n in names if not (DEST / f"{n}.jsonl").exists()]
    for n in names:
        if n in PRESENT:
            continue
        build(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
