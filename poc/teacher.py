"""Teacher-score samples with Muse Spark Open (816B) — the quality verifier for tasks with no tests.

Agent traces have no unit tests. But Spark shares Muse Glimmer's exact 202,048-token
vocabulary, so a teacher score on a Glimmer sample is token-aligned: no retokenisation,
no fuzzy alignment. That turns "which of these 8 traces is good?" into a measurable
quantity — the teacher's mean logprob over the sample's own tokens.

Verified API semantics (probed on accounts/fireworks/models/muse-spark-open):
  * `echo: true, max_tokens: 1, logprobs: k` returns
        logprobs = {tokens, token_ids, token_logprobs, text_offset, top_logprobs}
  * `tokens` starts with a BOS entry ('') and `token_logprobs[0]` is 0.0
  * `text_offset` is the CHARACTER offset of each token in the echoed text, so the
    completion's tokens are exactly those with `text_offset[i] >= len(context)`.

Cost is input-only (~$1.25/M tokens at list price). Defaults to dry-run; a real run
requires `--yes` and refuses to exceed `--budget-usd`.

    python -m poc.teacher dry-run  --file data/traces.jsonl --limit 200
    python -m poc.teacher score    --file data/traces.jsonl --out data/scored.jsonl \\
                                   --budget-usd 2 --yes
    python -m poc.teacher score    --file data/traces.jsonl --out data/top.jsonl \\
                                   --keep-top-frac 0.4 --budget-usd 2 --yes
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "accounts/fireworks/models/muse-spark-open"
ENDPOINT = "https://api.fireworks.ai/inference/v1/completions"
USD_PER_M_INPUT = 1.25
USD_PER_M_OUTPUT = 4.25


# ------------------------------------------------------------------------ helpers


def read_rows(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def split_chat(row: dict) -> tuple[str, str] | None:
    """Last assistant message is the target; everything before it is the context."""
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    idx = next((i for i in range(len(msgs) - 1, -1, -1)
                if msgs[i].get("role") == "assistant"), None)
    if idx is None:
        return None
    ctx = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in msgs[:idx])
    return ctx + "\nassistant: ", str(msgs[idx].get("content", ""))


def split_fields(row: dict, ctx_field: str, tgt_field: str) -> tuple[str, str] | None:
    ctx, tgt = row.get(ctx_field), row.get(tgt_field)
    if isinstance(ctx, str) and isinstance(tgt, str) and tgt.strip():
        return ctx, tgt
    return None


def est_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


# --------------------------------------------------------------------- teacher call


def score_one(context: str, target: str, key: str, top_k: int = 3, timeout: float = 90) -> dict:
    """Return teacher stats for one sample, scored on the target's tokens only."""
    prompt = context + target
    body = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 1,
        "echo": True,
        "logprobs": top_k,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        ENDPOINT, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)

    lp = payload["choices"][0]["logprobs"]
    offsets = lp.get("text_offset") or []
    logprobs = lp.get("token_logprobs") or []
    cut = len(context)
    vals = [v for off, v in zip(offsets, logprobs) if off is not None and off >= cut and v is not None]
    if not vals:
        return {"ok": False, "reason": "no completion tokens aligned", "usage": payload.get("usage", {})}
    total = float(sum(vals))
    return {
        "ok": True,
        "teacher_mean_lp": total / len(vals),
        "teacher_sum_lp": total,
        "teacher_n_tokens": len(vals),
        "teacher_ppl": math.exp(-total / len(vals)),
        "usage": payload.get("usage", {}),
    }


# -------------------------------------------------------------------------- commands


def cmd_dry_run(args: argparse.Namespace) -> int:
    rows = read_rows(args.file)
    if not rows:
        print(f"no rows in {args.file}", file=sys.stderr)
        return 1
    if args.limit:
        rows = rows[: args.limit]

    pairs, skipped = [], 0
    for row in rows:
        pair = split_chat(row) or split_fields(row, args.context_field, args.target_field)
        if pair is None:
            skipped += 1
            continue
        pairs.append(pair)

    tok = sum(est_tokens(c) + est_tokens(t) for c, t in pairs)
    cost = tok / 1e6 * USD_PER_M_INPUT
    lens = sorted(est_tokens(t) for _, t in pairs) or [0]
    print(f"rows usable {len(pairs):,} / {len(rows):,}   skipped {skipped}")
    print(f"target tokens/row  p50 {lens[len(lens)//2]:,}   p90 {lens[int(len(lens)*0.9)]:,}   max {lens[-1]:,}")
    print(f"estimated input tokens ≈ {tok:,}  ({tok/1e6:.3f}M)")
    print(f"estimated cost ≈ ${cost:.4f} at ${USD_PER_M_INPUT}/M input")
    if args.budget_usd and cost > args.budget_usd:
        print(f"REFUSED: estimate ${cost:.4f} exceeds --budget-usd ${args.budget_usd:.2f}")
        return 2
    print("dry run only — rerun with `score --yes` to spend")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    key = os.environ.get("FIREWORKS_TOKEN") or os.environ.get("FIREWORKS_API_KEY") or ""
    if not key:
        print("no FIREWORKS_TOKEN in the environment", file=sys.stderr)
        return 1
    rows = read_rows(args.file)
    if args.limit:
        rows = rows[: args.limit]

    pairs = []
    for i, row in enumerate(rows):
        pair = split_chat(row) or split_fields(row, args.context_field, args.target_field)
        pairs.append((i, pair))

    est = sum(est_tokens(c) + est_tokens(t) for _, p in pairs if p for c, t in [p])
    est_cost = est / 1e6 * USD_PER_M_INPUT
    print(f"about to score {sum(1 for _, p in pairs if p):,} rows ≈ ${est_cost:.4f} est. (cap ${args.budget_usd:.2f})")
    if est_cost > args.budget_usd:
        print("REFUSED: estimate exceeds the budget cap", file=sys.stderr)
        return 2

    scored, errors, spent_tokens = [], 0, 0
    for n, (i, pair) in enumerate(pairs, 1):
        if pair is None:
            continue
        ctx, tgt = pair
        try:
            res = score_one(ctx, tgt, key, top_k=args.top_k)
        except urllib.error.HTTPError as e:
            errors += 1
            print(f"  row {i}: HTTP {e.code} {e.read()[:120].decode(errors='replace')}", file=sys.stderr)
            continue
        except Exception as e:  # noqa: BLE001 - report and keep going, never lose a batch
            errors += 1
            print(f"  row {i}: {type(e).__name__} {str(e)[:120]}", file=sys.stderr)
            continue
        spent_tokens += int((res.get("usage") or {}).get("prompt_tokens", 0))
        if not res.get("ok"):
            errors += 1
            continue
        row = dict(rows[i])
        row.update({k: v for k, v in res.items() if k != "usage"})
        row["teacher_model"] = MODEL
        scored.append(row)
        if n % 25 == 0:
            print(f"  {n}/{len(pairs)} scored, real input tokens {spent_tokens:,} (${spent_tokens/1e6*USD_PER_M_INPUT:.4f})")

    if not scored:
        print(f"nothing scored ({errors} errors)", file=sys.stderr)
        return 1

    scored.sort(key=lambda r: -r["teacher_mean_lp"])
    keep = scored
    if args.keep_top_frac and 0 < args.keep_top_frac < 1:
        keep = scored[: max(1, int(len(scored) * args.keep_top_frac))]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n")

    lps = [r["teacher_mean_lp"] for r in scored]
    print(f"\nscored {len(scored):,}   errors {errors}   real input tokens {spent_tokens:,} "
          f"(≈ ${spent_tokens/1e6*USD_PER_M_INPUT:.4f})")
    print(f"teacher mean logprob: min {min(lps):.3f}  p50 {sorted(lps)[len(lps)//2]:.3f}  max {max(lps):.3f}")
    print(f"kept {len(keep):,} → {out}")
    print("use the kept file as SFT data; the ordering is the teacher's ranking, not a guarantee")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, func in (("dry-run", cmd_dry_run), ("score", cmd_score)):
        s = sub.add_parser(name)
        s.add_argument("--file", required=True)
        s.add_argument("--out", default="data/teacher_scored.jsonl")
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--context-field", default="prompt")
        s.add_argument("--target-field", default="output")
        s.add_argument("--top-k", type=int, default=3)
        s.add_argument("--budget-usd", type=float, default=5.0)
        s.add_argument("--keep-top-frac", type=float, default=0.0, help="score: keep the top fraction by teacher logprob")
        s.add_argument("--yes", action="store_true", help="actually spend (score only)")
        s.set_defaults(func=func)

    args = ap.parse_args()
    if args.cmd == "score" and not args.yes:
        print("refusing to spend without --yes", file=sys.stderr)
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
