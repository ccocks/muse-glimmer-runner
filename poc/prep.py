"""Dataset intake for the free-training window: stats, normalize, dedupe, leakcheck, split.

You are going to be handed datasets in shapes nobody documented. This tool answers
the only four questions that matter before a row is allowed near the GPU:

  1. How many usable rows, and how long are they in tokens? (against a 4096 budget)
  2. How much of it is duplicate? (exact repeats and near-repeats)
  3. Does any of it overlap the eval holdout? (a single leaked row invalidates the number)
  4. Can it be rendered as chat JSONL with a task tag and a strict output contract?

Stdlib only on purpose: it has to run in a bare environment, before torch exists.

    python -m poc.prep stats     --file data/x.jsonl
    python -m poc.prep normalize --in data/raw.jsonl --out data/x.jsonl --task extract
    python -m poc.prep dedupe    --in data/x.jsonl --out data/x.dedup.jsonl
    python -m poc.prep leakcheck --train data/x.jsonl --eval data/holdout.jsonl
    python -m poc.prep split     --in data/x.jsonl --n-eval 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

# Field names that different datasets use for the same two things.
PROMPT_KEYS = ("instruction", "prompt", "question", "query", "input", "problem", "text")
RESPONSE_KEYS = ("response", "output", "answer", "completion", "solution", "target", "code")

WORD = re.compile(r"[a-z0-9_]+")
FENCE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.S)

DEFAULT_SYSTEM = (
    "You are a precise structured-output engine. TASK={task}. "
    "Reply with a single JSON object matching the contract. "
    "No prose, no markdown fences, no explanation."
)


# ----------------------------------------------------------------------------- io


def read_rows(path: str | Path) -> list[dict]:
    """Accept JSONL, a JSON array, or a JSONL file with a top-level list."""
    p = Path(path)
    text = p.read_text(errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("["):
        data = json.loads(text)
        return [r for r in data if isinstance(r, dict)]
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def write_rows(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_present(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def strip_fences(text: str) -> str:
    blocks = FENCE.findall(text or "")
    return max(blocks, key=len).strip("\n") if blocks else (text or "").strip()


# ------------------------------------------------------------------------- measure


def est_tokens(text: str) -> int:
    """~chars/4. An estimate, good to about ±20% across code and prose."""
    return max(1, round(len(text) / 4))


def row_text(row: dict) -> str:
    """Everything a renderer would see for this row."""
    if isinstance(row.get("messages"), list):
        return "\n".join(str(m.get("content", "")) for m in row["messages"])
    return first_present(row, PROMPT_KEYS) + "\n" + first_present(row, RESPONSE_KEYS)


def pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def row_key(row: dict) -> str:
    """Identity for dedupe: the prompt, lowercased and whitespace-collapsed."""
    text = first_present(row, PROMPT_KEYS) or row_text(row)
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()


def shingles(text: str, n: int = 8) -> set[str]:
    words = WORD.findall((text or "").lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


# ------------------------------------------------------------------------ commands


def cmd_stats(args: argparse.Namespace) -> int:
    rows = read_rows(args.file)
    if not rows:
        print(f"no rows parsed from {args.file}", file=sys.stderr)
        return 1

    lengths = [est_tokens(row_text(r)) for r in rows]
    keys = sorted({k for r in rows for k in r})
    dup_keys = [row_key(r) for r in rows]
    repeats = len(dup_keys) - len(set(dup_keys))
    over = sum(1 for n in lengths if n > args.max_seq_len)

    print(f"file      {args.file}")
    print(f"rows      {len(rows):,}")
    print(f"keys      {', '.join(keys[:12])}{' …' if len(keys) > 12 else ''}")
    print(f"tokens/row  mean {sum(lengths)//len(lengths):,}   "
          f"p50 {pct(lengths,0.5):,}   p90 {pct(lengths,0.9):,}   max {max(lengths):,}")
    print(f"> {args.max_seq_len} tok  {over:,} rows ({100*over/len(rows):.1f}%) — these truncate or get dropped")
    print(f"exact dup prompts  {repeats:,} ({100*repeats/len(rows):.1f}%)")
    total = sum(lengths)
    print(f"one epoch of tokens ≈ {total:,}  ({'%.1fM' % (total/1e6)})")

    if isinstance(rows[0].get("messages"), list):
        tasks: dict[str, int] = {}
        for r in rows:
            sys_msg = next((m.get("content", "") for m in r["messages"] if m.get("role") == "system"), "")
            m = re.search(r"TASK=([A-Za-z0-9_-]+)", sys_msg)
            tasks[m.group(1) if m else "untagged"] = tasks.get(m.group(1) if m else "untagged", 0) + 1
        print("task mix  " + "  ".join(f"{k}:{v:,}" for k, v in sorted(tasks.items())))
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    rows = read_rows(args.input)
    system = DEFAULT_SYSTEM.format(task=args.task)
    if args.system:
        system = Path(args.system).read_text().strip()
    if args.contract:
        system += "\nCONTRACT:\n" + Path(args.contract).read_text().strip()

    out, skipped = [], {"empty": 0, "bad_json": 0}
    for row in rows:
        prompt = first_present(row, PROMPT_KEYS)
        response = first_present(row, RESPONSE_KEYS)
        if not prompt or not response:
            skipped["empty"] += 1
            continue
        response = strip_fences(response)
        if args.json_targets:
            try:
                response = json.dumps(json.loads(response), ensure_ascii=False, sort_keys=False)
            except json.JSONDecodeError:
                skipped["bad_json"] += 1
                continue
        out.append({"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt.strip()},
            {"role": "assistant", "content": response.strip()},
        ], "task": args.task})

    write_rows(args.out, out)
    print(f"wrote {len(out):,} rows → {args.out}")
    print(f"skipped: {skipped}")
    return 0 if out else 1


def cmd_dedupe(args: argparse.Namespace) -> int:
    rows = read_rows(args.input)
    seen: set[str] = set()
    kept: list[dict] = []
    exact = near = 0
    kept_shingles: list[set[str]] = []

    for row in rows:
        key = row_key(row)
        if key in seen:
            exact += 1
            continue
        sh = shingles(row_text(row), args.n)
        if args.near and kept_shingles:
            hit = False
            for other in kept_shingles[-args.near_window:]:
                if sh and other:
                    inter = len(sh & other)
                    if inter / max(1, len(sh | other)) >= args.threshold:
                        hit = True
                        break
            if hit:
                near += 1
                continue
        seen.add(key)
        kept.append(row)
        kept_shingles.append(sh)

    write_rows(args.out, kept)
    print(f"in {len(rows):,}  kept {len(kept):,}  exact-dup {exact:,}  near-dup {near:,} → {args.out}")
    return 0


def cmd_leakcheck(args: argparse.Namespace) -> int:
    train = read_rows(args.train)
    evals = read_rows(args.eval)
    train_sets = [shingles(row_text(r), args.n) for r in train]

    leaky, worst = [], (0, None)
    for e in evals:
        sh = shingles(row_text(e), args.n)
        best = 0
        for ts in train_sets:
            if not sh or not ts:
                continue
            overlap = len(sh & ts)
            if overlap > best:
                best = overlap
        if best > worst[0]:
            worst = (best, first_present(e, PROMPT_KEYS)[:60])
        if best >= args.min_overlap:
            leaky.append(best)

    n = len(evals)
    print(f"eval rows {n:,}   train rows {len(train):,}   {args.n}-grams")
    print(f"leaky (≥{args.min_overlap} shared): {len(leaky):,}/{n} = {100*len(leaky)/max(1,n):.2f}%")
    print(f"worst overlap: {worst[0]} shared {args.n}-grams on {worst[1]!r}")
    verdict = "CLEAN" if not leaky else "INVESTIGATE before quoting any number"
    print(f"verdict: {verdict}")
    return 0 if not leaky else 2


def iter_rows_streaming(path: str | Path):
    """Yield rows one at a time so a 400 MB dataset never lands in memory at once."""
    with Path(path).open(errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def cmd_leakscan(args: argparse.Namespace) -> int:
    """Streaming leakcheck: memory is O(eval rows), not O(train corpus).

    `leakcheck` builds a shingle set per training row, which is fine for a few
    thousand short rows and fatal for 4,000 agent sessions (it OOMs). Here the
    eval side is small, so index only its shingles and stream the train side,
    counting overlaps as they go.
    """
    evals = read_rows(args.eval)
    index: dict[str, set[int]] = {}
    for i, row in enumerate(evals):
        for sh in shingles(row_text(row), args.n):
            index.setdefault(sh, set()).add(i)
    if not index:
        print("eval rows produced no shingles", file=sys.stderr)
        return 1

    overlap = [0] * len(evals)
    train_rows = 0
    for row in iter_rows_streaming(args.train):
        train_rows += 1
        hit: set[int] = set()
        for sh in shingles(row_text(row), args.n):
            ids = index.get(sh)
            if ids:
                hit.update(ids)
        for i in hit:
            overlap[i] += 1
        if train_rows % 500 == 0:
            print(f"  scanned {train_rows:,} train rows…", file=sys.stderr)

    leaky = [i for i, n in enumerate(overlap) if n >= args.min_overlap]
    print(f"eval rows {len(evals):,}   train rows scanned {train_rows:,}   {args.n}-grams")
    print(f"leaky (≥{args.min_overlap} shared): {len(leaky):,}/{len(evals)} = {100*len(leaky)/max(1,len(evals)):.2f}%")
    if leaky:
        worst = sorted(leaky, key=lambda i: -overlap[i])[:5]
        for i in worst:
            print(f"  {overlap[i]:>4} shared n-grams | {str(evals[i].get('id') or '')[:40]}")
    print("verdict: " + ("CLEAN" if not leaky else "INVESTIGATE before quoting any number"))
    return 0 if not leaky else 2


def cmd_split(args: argparse.Namespace) -> int:
    rows = read_rows(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_eval = min(args.n_eval, len(rows) // 2)
    evals, train = rows[:n_eval], rows[n_eval:]
    write_rows(args.out_eval, evals)
    write_rows(args.out_train, train)
    print(f"train {len(train):,} → {args.out_train}")
    print(f"eval  {len(evals):,} → {args.out_eval}")
    # A split is only trustworthy if the two sides share nothing.
    train_sets = [shingles(row_text(r), 8) for r in train]
    overlap = 0
    for e in evals:
        sh = shingles(row_text(e), 8)
        if any(len(sh & ts) >= 5 for ts in train_sets if sh and ts):
            overlap += 1
    print(f"post-split near-overlap: {overlap}/{len(evals)} eval rows — must be 0")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stats", help="rows, token percentiles, dup rate, task mix")
    s.add_argument("--file", required=True)
    s.add_argument("--max-seq-len", type=int, default=4096)
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("normalize", help="raw rows → chat JSONL with a task tag")
    s.add_argument("--in", dest="input", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--task", required=True, choices=["extract", "classify", "sql", "toolcall"])
    s.add_argument("--system", help="file with a custom system prompt")
    s.add_argument("--contract", help="file with the output contract, appended to the system prompt")
    s.add_argument("--json-targets", action="store_true", help="drop rows whose target is not valid JSON")
    s.set_defaults(func=cmd_normalize)

    s = sub.add_parser("dedupe", help="exact + near-duplicate removal")
    s.add_argument("--in", dest="input", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=8, help="shingle size in words")
    s.add_argument("--threshold", type=float, default=0.8, help="Jaccard at which rows are near-duplicates")
    s.add_argument("--near", action="store_true", help="also drop near-duplicates")
    s.add_argument("--near-window", type=int, default=400, help="compare against this many recent rows")
    s.set_defaults(func=cmd_dedupe)

    s = sub.add_parser("leakcheck", help="does the holdout overlap the training set?")
    s.add_argument("--train", required=True)
    s.add_argument("--eval", required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--min-overlap", type=int, default=5)
    s.set_defaults(func=cmd_leakcheck)

    s = sub.add_parser("leakscan", help="streaming leakcheck for large corpora (low memory)")
    s.add_argument("--train", required=True)
    s.add_argument("--eval", required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--min-overlap", type=int, default=5)
    s.set_defaults(func=cmd_leakscan)

    s = sub.add_parser("split", help="shuffle into train/eval and prove they do not overlap")
    s.add_argument("--in", dest="input", required=True)
    s.add_argument("--out-train", default="data/train.jsonl")
    s.add_argument("--out-eval", default="data/eval.jsonl")
    s.add_argument("--n-eval", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_split)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
