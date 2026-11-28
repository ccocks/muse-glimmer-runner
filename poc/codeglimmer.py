"""CodeGlimmer: train a coding LoRA on Muse Glimmer 30B and score it on HumanEval
*inside the same training session*.

Why in-session: a promoted LoRA cannot be queried on serverless inference, and an
on-demand deployment costs GPU-hours. The training session's sampler is the only
free place to measure the tuned adapter, so training and evaluation live in one
process or the measurement is impossible.

    python -m poc.codeglimmer --file poc/data/code_train.jsonl --run-id cg-v1 \
        --lora-rank 32 --epochs 1 --n-train 1500 --he-limit 40
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from examples.sft.muse_glimmer_starter import (
    BASE_MODEL,
    LORA_ALPHA,
    LORA_TARGETS,
    RENDERER_NAME,
    TOKENIZER_MODEL,
    _connect,
    _promote_tuned,
)
from poc import harness

SYSTEM = (
    "You are a precise Python engineer. Solve the request with working, runnable code. "
    "Answer with code only: no prose, no markdown fences, no explanation. "
    "If the request gives a function signature, implement exactly that signature.\n/no_think"
)

# A second variant, for the failure mode observed in the first run: given a prompt
# that stops inside the function body, the model restarted the whole definition and
# left the prompt's docstring unterminated (10/30 HumanEval failures). This asks it
# to continue instead. Kept opt-in so runs stay comparable.
SYSTEM_CONTINUE = (
    "You are a precise Python engineer. The user message is the beginning of a Python "
    "function and stops partway. Continue it from exactly that point: do not repeat the "
    "signature or the docstring, and do not restart the definition. "
    "Output code only, at the indentation the function body requires.\n/no_think"
)


def build_datums(rows: list[dict], renderer, max_seq_len: int):
    """Render chat rows into trainer datums, dropping rows that cannot be trained on."""
    from fireworks.training import sdk
    from training.renderer import TrainOnWhat

    datums, oversized, skipped = [], 0, 0
    for ex in rows:
        model_input, weights = renderer.build_supervised_example(
            ex["messages"], train_on_what=TrainOnWhat.LAST_ASSISTANT_TURN
        )
        tokens = [int(t) for t in model_input.to_ints()]
        w = [float(x) for x in weights.tolist()]
        if len(tokens) > max_seq_len:
            oversized += 1
            continue
        if len(tokens) < 2 or not any(x > 0 for x in w[1:]):
            skipped += 1
            continue
        datums.append(
            sdk.Datum(
                model_input=sdk.ModelInput.from_ints(tokens[:-1]),
                loss_fn_inputs={"target_tokens": tokens[1:], "weights": w[1:]},
            )
        )
    return datums, {"oversized": oversized, "skipped": skipped}


def train(training_client, datums, args, log) -> int:
    from fireworks.training import sdk

    adam = sdk.AdamParams(
        learning_rate=args.learning_rate,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        grad_clip_norm=1.0,
    )
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            step += 1
            batch = [datums[i] for i in order[start : start + args.batch_size]]
            fb = training_client.forward_backward(batch, "cross_entropy").result()
            opt = training_client.optim_step(adam, emit_grad_norm_metrics=True).result()
            metrics = dict(getattr(fb, "metrics", None) or {})
            tokens = metrics.get("response_tokens") or metrics.get("num_loss_tokens") or 1.0
            loss = metrics.get("loss:sum", 0.0) / max(float(tokens), 1.0)
            grad = {
                k: round(float(v), 4)
                for k, v in (getattr(opt, "metrics", None) or {}).items()
                if k.startswith("grad_norm") and "post_clip" not in k
            }
            row = {"step": step, "epoch": epoch + 1, "loss": round(loss, 4), **grad}
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    return step


def evaluate_humaneval(
    label: str,
    sampler_factory,
    service,
    tokenizer,
    renderer,
    problems: list[dict],
    run_dir: Path,
    max_tokens: int,
    system_prompt: str = SYSTEM,
) -> dict:
    """Sample one completion per problem and execute it against the problem's tests."""
    from training.renderer import get_text_content

    sampler = sampler_factory()
    preds_path = run_dir / f"predictions_{label}.jsonl"
    results: list[dict] = []
    started = time.time()

    from fireworks.training import sdk

    params = sdk.SamplingParams(
        max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
    )
    prompts = [
        renderer.build_generation_prompt(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p["prompt"]},
            ]
        )
        for p in problems
    ]
    futures = [sampler.sample(prompt=pr, num_samples=1, sampling_params=params) for pr in prompts]

    prompt_tokens = sampled_tokens = 0
    with preds_path.open("w") as preds:
        for i, (problem, prompt, fut) in enumerate(zip(problems, prompts, futures)):
            res = fut.result() if hasattr(fut, "result") else fut
            out_tokens = list(res.sequences[0].tokens)
            prompt_tokens += len(prompt.to_ints())
            sampled_tokens += len(out_tokens)
            msg, _termination = renderer.parse_response(out_tokens)
            text = get_text_content(msg)
            if not text.strip():
                # The renderer drops thinking channels; if the model spent every token
                # thinking, fall back to the raw token stream so the failure is visible
                # as a failing program rather than a silent empty string.
                text = tokenizer.decode(out_tokens)
            ok, err = harness.score_completion(problem, text)
            results.append({"task_id": problem["task_id"], "passed": ok, "error": err})
            preds.write(
                json.dumps(
                    {"task_id": problem["task_id"], "completion": text, "passed": ok, "error": err}
                )
                + "\n"
            )
            if (i + 1) % 10 == 0 or i + 1 == len(problems):
                print(f"{label}: scored {i + 1}/{len(problems)}", flush=True)

    close = getattr(sampler, "close", None)
    if close:
        close()

    summary = harness.summarize(label, results)
    summary.update(
        {
            "prompt_tokens": prompt_tokens,
            "sampled_tokens": sampled_tokens,
            "seconds": round(time.time() - started, 1),
        }
    )
    print(json.dumps(summary), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", default="poc/data/code_train.jsonl")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--human-eval", default="poc/data/humaneval.jsonl")
    ap.add_argument("--he-limit", type=int, default=40)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument(
        "--prompt-variant", choices=("plain", "continue"), default="plain", help="eval system prompt"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--keep-session", action="store_true")
    args = ap.parse_args()

    from fireworks.training import sdk
    from training.renderer import get_renderer
    from training.renderer.tokenizer import get_tokenizer
    from training.utils.serverless import (
        enable_serverless_supervised_409_retry,
        serverless_base_url,
    )
    from fireworks.training.sdk import FiretitanServiceClient

    run_dir = Path("poc/runs") / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "metrics.jsonl").open("a")

    rows = [json.loads(line) for line in Path(args.file).read_text().splitlines() if line.strip()]
    if args.n_train:
        rows = rows[: args.n_train]

    tokenizer = get_tokenizer(TOKENIZER_MODEL)
    renderer = get_renderer(RENDERER_NAME, tokenizer)
    datums, drops = build_datums(rows, renderer, args.max_seq_len)
    steps = args.epochs * (len(datums) // args.batch_size)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "datums": len(datums),
                "drops": drops,
                "planned_steps": steps,
                "lora_rank": args.lora_rank,
            }
        ),
        flush=True,
    )
    if not datums:
        sys.exit("no trainable datums")

    system_prompt = SYSTEM_CONTINUE if args.prompt_variant == "continue" else SYSTEM

    problems = harness.load_jsonl(args.human_eval)[: args.he_limit]

    _, account = _connect()
    service = FiretitanServiceClient(
        api_key=os.environ["FIREWORKS_API_KEY"],
        base_url=serverless_base_url(os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai")),
    )
    enable_serverless_supervised_409_retry(service)

    result: dict = {"run_id": args.run_id, "config": vars(args), "drops": drops, "steps": steps}
    try:
        training_client = service.create_lora_training_client(
            base_model=BASE_MODEL, rank=args.lora_rank, alpha=LORA_ALPHA, **LORA_TARGETS
        )
        session = getattr(service, "training_session_id", None)
        print(f"session={session}", flush=True)

        base_snapshot = training_client.save_weights_for_sampler("starter-base").result().path
        result["base"] = evaluate_humaneval(
            "base",
            lambda: service.create_sampling_client(model_path=base_snapshot, tokenizer=tokenizer),
            service,
            tokenizer,
            renderer,
            problems,
            run_dir,
            args.max_tokens,
            system_prompt,
        )

        done = train(training_client, datums, args, log)

        result["tuned"] = evaluate_humaneval(
            "tuned",
            lambda: service.create_sampling_client(
                model_path=training_client.save_weights_for_sampler("starter-tuned").result().path,
                tokenizer=tokenizer,
            ),
            service,
            tokenizer,
            renderer,
            problems,
            run_dir,
            args.max_tokens,
            system_prompt,
        )

        result["delta_pass_at_1"] = round(
            result["tuned"]["pass@1"] - result["base"]["pass@1"], 4
        )
        result["trained_steps"] = done
        result["promoted_model"] = (
            None if args.no_promote else _promote_tuned(service, account, args.run_id)
        )
        result["session"] = session
    finally:
        log.close()
        if not args.keep_session:
            delete = getattr(service, "delete_training_session", None)
            if delete:
                try:
                    delete()
                    print("session deleted; slot freed", flush=True)
                except Exception as exc:  # noqa: BLE001 - cleanup must not mask results
                    print(f"session delete failed: {exc}", file=sys.stderr, flush=True)
        service.close()
        (run_dir / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
