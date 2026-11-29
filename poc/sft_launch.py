"""Launch `recipes/sft_loop.py` with the safe defaults for this model, after a preflight.

The recipe has no CLI of its own: you edit a `Config(...)` inside its `__main__`. That is
fine for a demo and a footgun for a 4-day window, because three defaults are wrong for us:

  * `lora_alpha` defaults to 32 → at rank 256 the scaling is 16× too small and you would
    wrongly conclude "higher rank doesn't help".
  * `close_session_on_exit=False` → the dead session holds the account's **only** slot for
    this model, and every later launch 429s.
  * no checkpoint cadence → a session that expires at ~54 min takes the run with it.

This module prints the preflight (including the throughput trap: rows too short to amortise
a step) and then either a ready-to-paste Config or launches it.

    # today, no torch needed: preflight + the exact Config to paste
    python -m poc.sft_launch --dry-run \\
        --dataset poc/data/code_train.jsonl --eval-dataset poc/data/humaneval.jsonl

    # when the environment has torch + fireworks-ai installed
    python -m poc.sft_launch --launch --dataset data/train.jsonl --eval-dataset data/eval.jsonl \\
        --epochs 16 --lora-rank 256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from poc.prep import est_tokens, read_rows, row_text

TOKENIZER = "meta-models/Muse-Glimmer-30B"
BASE_MODEL = "accounts/fireworks/models/muse-glimmer-30b"
TRAINING_SHAPE = "accounts/fireworks/trainingShapes/muse-glimmer-30b-131k-lora"

# Below this, a step costs more in fixed latency than in compute — the measured 120–200 tok/s.
LONG_ROW_TOKENS = 800


def preflight(args: argparse.Namespace) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    data = Path(args.dataset)
    if not data.exists():
        warnings.append(f"dataset missing: {data} — nothing to train on")
        rows = []
    else:
        rows = read_rows(data)

    # The trainer dies on the first row whose tool-call arguments are not valid
    # JSON, and a dead session takes its checkpoint with it, so one bad row can
    # wedge a job in a crash/restart loop forever. Refuse to launch instead.
    bad = []
    for i, r in enumerate(rows):
        for m in r.get("messages") or []:
            for tc in (m.get("tool_calls") or []):
                a = (tc.get("function") or {}).get("arguments")
                if isinstance(a, str):
                    try:
                        json.loads(a)
                    except Exception:
                        bad.append(i)
                        break
            if bad and bad[-1] == i:
                break
        if len(bad) >= 5:
            break
    if bad:
        raise SystemExit(
            f"DATASET_INVALID: {data} has rows with unparseable tool-call arguments "
            f"(first: {bad[:5]} of {len(rows)}). Strip them before training."
        )

    lengths = [est_tokens(row_text(r)) for r in rows] or [0]
    mean_tok = sum(lengths) // max(1, len(lengths))
    steps = max(1, (len(rows) * args.epochs) // max(1, args.batch_size))
    tok_per_step = mean_tok * args.batch_size
    total_tokens = sum(lengths) * args.epochs

    if rows and mean_tok < LONG_ROW_TOKENS:
        warnings.append(
            f"throughput trap: mean {mean_tok} tok/row → ~{tok_per_step} tok/step against a "
            f"{args.max_seq_len} budget. Step latency is fixed, so this is how we measured "
            f"120–200 tok/s. Use 2k+ token rows or pack before committing the window."
        )
    if args.lora_alpha != 2 * args.lora_rank:
        warnings.append(
            f"lora_alpha={args.lora_alpha} with rank={args.lora_rank} gives scaling "
            f"{args.lora_alpha / max(1, args.lora_rank):.3f}; the literature default is α=2r "
            f"({2 * args.lora_rank}). The starter's hardcoded 32 is the bug."
        )
    if not args.eval_dataset:
        warnings.append("no --eval-dataset: generation_eval will hold out 20% of rows instead")
    elif not Path(args.eval_dataset).exists():
        warnings.append(f"eval dataset missing: {args.eval_dataset}")
    if not args.close_session and not args.init_from_checkpoint:
        warnings.append(
            "close_session_on_exit=False and no checkpoint resume: a dead session will hold "
            "the only slot and block every later launch"
        )

    plan = {
        "log_path": args.log_path,
        "dataset": str(data),
        "evaluation_dataset": str(args.eval_dataset or ""),
        "base_model": args.base_model,
        "tokenizer_model": TOKENIZER,
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "train_on_what": args.train_on_what,
        "group_by_length": True,
        "pipeline_depth": 4,
        "close_session_on_exit": args.close_session,
        "dcp_save_interval": args.dcp_save_interval,
        "generation_eval": True,
        "max_eval_seqs": args.max_eval_seqs,
        "serverless": True,
        "lr_scheduler": f'WSDSchedule(warmup_ratio={args.warmup_ratio}, '
                        f'decay_ratio={args.decay_ratio}, decay_type="sqrt")',
        "trainer": f'TrainerConfig(training_shape_id="{args.shape}")',
    }

    print(f"rows {len(rows):,}   mean {mean_tok} tok/row   epochs {args.epochs}   "
          f"batch {args.batch_size}")
    print(f"steps ≈ {steps:,}   tokens/step ≈ {tok_per_step:,}   "
          f"train tokens ≈ {total_tokens:,} ({total_tokens/1e6:.2f}M)")
    if args.init_from_checkpoint:
        print(f"resume from {args.init_from_checkpoint}")
    print()
    if warnings:
        print("PREFLIGHT WARNINGS")
        for w in warnings:
            print(f"  ! {w}")
        print()
    else:
        print("preflight clean\n")
    return plan, warnings


CONFIG_TEMPLATE = """from recipes.sft_loop import Config, main
from training.utils import TrainerConfig
from fireworks.training.sdk.training_spec import WSDSchedule

cfg = Config(
{body}
)
main(cfg)
"""


def render(plan: dict) -> str:
    lines = []
    for key, value in plan.items():
        if value in ("", None):
            continue
        if isinstance(value, str) and not value.startswith(("'", '"')) and not value.startswith(("WSD", "Trainer")):
            lines.append(f'    {key}="{value}",')
        else:
            lines.append(f"    {key}={value},")
    return CONFIG_TEMPLATE.format(body="\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--launch", action="store_true", help="actually import the recipe and train")
    ap.add_argument("--dry-run", action="store_true", help="preflight + print the Config (default)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--eval-dataset", default="")
    ap.add_argument("--log-path", default="poc/sft_logs")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=int, default=None, help="defaults to 2×rank")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--decay-ratio", type=float, default=0.15, help="cooldown fraction (WSD)")
    ap.add_argument("--max-eval-seqs", type=int, default=200)
    ap.add_argument("--max-examples", type=int, default=0, help="cap rows (smoke tests)")
    ap.add_argument("--train-on-what", default="all_assistant_messages",
                    help="all_assistant_messages is essential for multi-turn agent traces")
    ap.add_argument("--dcp-save-interval", type=int, default=100, help="steps between resumable saves")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--output-model-id", default="")
    ap.add_argument("--shape", default=TRAINING_SHAPE)
    ap.add_argument("--init-from-checkpoint", default="")
    ap.add_argument("--close-session", action="store_true", default=True)
    ap.add_argument("--keep-session", dest="close_session", action="store_false",
                    help="leave the session alive (it will hold the only slot)")
    args = ap.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.lora_rank

    plan, warnings = preflight(args)
    if args.init_from_checkpoint:
        plan["init_from_checkpoint"] = args.init_from_checkpoint
    if args.max_examples:
        plan["max_examples"] = args.max_examples
    if args.output_model_id:
        plan["output_model_id"] = args.output_model_id
    code = render(plan)

    if not args.launch or args.dry_run:
        print("--- paste into a script, or rerun with --launch ---")
        print(code)
        return 0

    if warnings and any("missing" in w for w in warnings):
        print("refusing to launch: fix the missing paths above", file=sys.stderr)
        return 1
    print("launching…")
    exec(compile(code, "<sft_launch>", "exec"), {"__name__": "__main__"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
