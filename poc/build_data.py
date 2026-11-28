"""Turn a raw code-instruction corpus into chat JSONL the Muse Glimmer renderer accepts.

Filters that matter more than they look:
  * drop rows with an empty instruction or response
  * drop duplicate instructions (the exec-filtered set still repeats concepts)
  * drop rows whose code block is absurdly long (they will not fit --max-seq-len)
  * strip markdown fences from the target so the model learns to answer in raw code

    python -m poc.build_data --raw poc/data/code_train_raw.jsonl --out poc/data/code_train.jsonl --n 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

SYSTEM = (
    "You are a precise Python engineer. Solve the request with working, runnable code. "
    "Answer with code only: no prose, no markdown fences, no explanation. "
    "If the request gives a function signature, implement exactly that signature."
)


def clean_code(text: str) -> str:
    blocks = FENCE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip("\n")
    return (text or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="poc/data/code_train_raw.jsonl")
    ap.add_argument("--out", default="poc/data/code_train.jsonl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-chars", type=int, default=6000, help="per-side character cap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.raw).read_text().splitlines() if line.strip()]
    random.Random(args.seed).shuffle(rows)

    seen: set[str] = set()
    kept: list[dict] = []
    dropped = {"empty": 0, "dup": 0, "too_long": 0, "no_code": 0}

    for row in rows:
        instruction = (row.get("instruction") or "").strip()
        if not instruction:
            instruction = (row.get("prompt") or "").strip()
        response = clean_code(row.get("response") or "")
        if not instruction or not response:
            dropped["empty"] += 1
            continue
        if not any(ch in response for ch in "=():") or len(response) < 24:
            dropped["no_code"] += 1
            continue
        if len(instruction) > args.max_chars or len(response) > args.max_chars:
            dropped["too_long"] += 1
            continue
        key = hashlib.sha1(instruction.lower().encode()).hexdigest()
        if key in seen:
            dropped["dup"] += 1
            continue
        seen.add(key)
        kept.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response},
                ]
            }
        )
        if len(kept) >= args.n:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    chars = sum(len(m["content"]) for r in kept for m in r["messages"])
    stats = {
        "raw_rows": len(rows),
        "kept": len(kept),
        "dropped": dropped,
        "approx_tokens": chars // 4,
        "out": str(out),
    }
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
