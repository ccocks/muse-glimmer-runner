"""Build the three mixed corpora that the new queue trains on.

Each mix is one epoch over ~40M tokens, assembled to a token budget rather than
a row count (rows differ 2k-24k tokens, so counting rows would silently weight
the short ones). Sources are capped so no single corpus takes over, and every
mix is deduped by content hash and shuffled with a fixed seed.

    python -m poc.build_mixes --gh /tmp/build/gh_24k.jsonl --ud /tmp/build/ud_24k.jsonl \
        --orchard data/real_orchard_22k.jsonl.gz --fable data/fork_f_32k.jsonl.gz \
        --union data/fork_e_union_16k.jsonl.gz --out data

Every mix is trained for exactly one epoch, so no row is repeated inside a run:
the fable run memorised its 739 rows at 3 epochs (CE 0.0073), and this is how
that is prevented rather than merely wished away.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

TOK = 4


def est_tokens(r) -> int:
    msgs = r.get("messages") or []
    chars = sum(len(str(m.get("content") or "")) for m in msgs)
    chars += sum(len(json.dumps(c)) for m in msgs for c in (m.get("tool_calls") or []))
    return chars // TOK


def open_maybe_gz(p: Path):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else p.open(errors="replace")


def load(p: Path, limit: int | None = None, stride: int = 1) -> list[dict]:
    """Load rows; stride>1 spreads the sample across the file (it is ordered by
    session, so taking the first N rows would sample only a few repos)."""
    rows, i = [], 0
    with open_maybe_gz(p) as f:
        for line in f:
            i += 1
            if stride > 1 and i % stride:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("messages"):
                continue
            r.pop("session_id", None)
            r.pop("uuid", None)
            rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


def take(rows: list[dict], target_toks: int, rng: random.Random) -> list[dict]:
    """Sample rows until the token target is met (at least one row)."""
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    out, toks = [], 0
    for i in idx:
        r = rows[i]
        t = est_tokens(r)
        if t <= 0 or t > 24_576:
            continue
        out.append(r)
        toks += t
        if toks >= target_toks:
            break
    return out


MIXES = {
    # teacher-heavy: greghavens is Fable-5's own per-turn behaviour
    "mix_teacher": {"gh": 0.30, "orchard": 0.30, "ud": 0.30, "fable": 0.10},
    # UltraData-heavy: long Codex sessions, the long-horizon arm
    "mix_ultra": {"ud": 0.55, "gh": 0.20, "orchard": 0.15, "union": 0.10},
    # verified-heavy: every Orchard row passed its tests
    "mix_verified": {"orchard": 0.40, "gh": 0.25, "ud": 0.25, "union": 0.10},
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gh", required=True)
    ap.add_argument("--ud", required=True)
    ap.add_argument("--orchard", default="data/real_orchard_22k.jsonl.gz")
    ap.add_argument("--fable", default="data/fork_f_32k.jsonl.gz")
    ap.add_argument("--union", default="data/fork_e_union_16k.jsonl.gz")
    ap.add_argument("--out", default="data")
    ap.add_argument("--tokens", type=int, default=40_000_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    pool = {
        "gh": load(Path(args.gh)),
        "ud": load(Path(args.ud), limit=15_000, stride=5),
        "orchard": load(Path(args.orchard)),
        "fable": load(Path(args.fable)),
        "union": load(Path(args.union)),
    }
    avail = {k: sum(est_tokens(r) for r in v) for k, v in pool.items()}
    print("available tokens:", {k: f"{v/1e6:.1f}M" for k, v in avail.items()})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, weights in MIXES.items():
        rng = random.Random(args.seed + sum(weights.values()))
        parts, seen, total = [], set(), 0
        for src, w in weights.items():
            rows = take(pool[src], int(args.tokens * w), rng)
            kept = []
            for r in rows:
                h = hashlib.sha1((str(r["messages"][1].get("content"))[:200]
                                  + str(r["messages"][-1].get("content"))[:200]
                                  + str(r["messages"][-1].get("tool_calls"))[:200]).encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                kept.append(r)
            parts.extend(kept)
            total += sum(est_tokens(r) for r in kept)
            print(f"  {name}: {src} {len(kept)} rows, {sum(est_tokens(r) for r in kept)/1e6:.1f}M tokens")
        rng.shuffle(parts)
        p = out_dir / f"{name}.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for r in parts:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: TOTAL {len(parts)} rows, {total/1e6:.1f}M tokens, {p.stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
