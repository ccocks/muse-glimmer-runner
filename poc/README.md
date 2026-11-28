# CodeGlimmer — a measured coding fine-tune on Muse Glimmer 30B

A proof of concept built in one sitting, on the free LoRA SFT window that ends
`2026-12-01T00:00:00-08:00`.

The point is not "we fine-tuned a model". The point is **the number is real**: every
score below comes from executing generated Python against HumanEval's own unit
tests, not from comparing strings or asking a judge model how it feels.

## Architecture

```
 data/build_data.py            harness.py                codeglimmer.py
 ┌──────────────────┐        ┌─────────────────┐       ┌──────────────────────────────┐
 │ self-oss-instruct│        │ prompt+completion│      │ open session (LoRA rank N)   │
 │ 50k (exec-filter)│        │ + unit tests      │      │   ├─ score BASE  ────────────┼─┐
 │  ↓ dedupe        │        │ in a subprocess   │      │   ├─ train K steps           │ │
 │  ↓ strip fences  │        │ → pass@1          │      │   ├─ score TUNED ────────────┼─┤
 │ chat JSONL       │        └─────────────────┘       │   ├─ promote sampler → model  │ │
 └──────────────────┘                 ▲                │   └─ delete session (free slot)│ │
                                      └────────────────┴──────────────────────────────┘ │
                                                                                         │
 merge.py — TIES / DARE / soup over LoRA deltas ◄── blocked: adapter download needs     ─┘
                                                    `firectl signin`, not an API key
```

### Why evaluation happens inside the training session

A promoted LoRA **cannot be served on serverless inference**; it needs an on-demand
deployment billed per GPU-hour. The training session's sampler is the only place the
tuned adapter can be measured for free. So training and evaluation are one process,
and both the base and the tuned adapter are scored with the *same* prompts, decoding
settings and harness. Anything else is a comparison of two different experiments.

## Files

| File | What it does |
|---|---|
| `harness.py` | HumanEval execution harness. `--verify` scores the canonical solutions; a self-check that must return 100% before any model number is trusted. |
| `build_data.py` | Raw code corpus → chat JSONL: dedupe, drop rows that don't validate, strip markdown fences from targets. |
| `codeglimmer.py` | In-session train + base/tuned HumanEval evaluation + promotion + slot cleanup. |
| `merge.py` | LoRA task-vector merging: linear, model soup, TIES (trim + sign election), DARE (drop + rescale). |
| `test_merge.py` | 14 unit tests over synthetic deltas — no network, no weights, no API key. |
| `prep.py` | Dataset intake: stats (tokens/row vs the 4096 budget, dup rate), normalize to chat JSONL with a task tag, dedupe, **leakcheck** against the holdout, split. Stdlib only. |
| `jsonbench.py` | Contract scorer for JSON-out tasks: schema validity, field accuracy, exact match, paired McNemar. `selftest` proves the scorer before any number is quoted. Stdlib only. |
| `sft_launch.py` | Preflight + ready-to-paste `Config` for `recipes/sft_loop.py`: α=2r, WSD cooldown, resumable saves, `close_session_on_exit=True`, and a warning when rows are too short to amortise a step. |
| `teacher.py` | Scores samples with **Muse Spark Open (816B)** via `echo + logprobs`. Same 202,048 vocabulary as Glimmer, so scores are token-aligned. Dry-run prices the job; `score` needs `--yes` and refuses to exceed `--budget-usd`. Use it to filter agent traces that have no unit tests. |

## Result (run `cg-real-900`)

LoRA rank 32, 900 training rows, 57 optimizer steps, 30 HumanEval problems, greedy decoding,
scored by executing each generation against the problem's unit tests.

| | base | tuned | delta |
|---|---|---|---|
| pass@1 | **18/30 (60.0%)** | **27/30 (90.0%)** | **+30 points** |
| sampled tokens | 14,973 | 3,277 | 4.6× more concise |
| IndentationError | 10 | 0 | — |
| AssertionError (wrong answer) | 1 | 3 | — |

Paired McNemar on the same 30 problems: 10 problems solved only by the tuned model, 1 only by
base, exact **p = 0.0117**. That is a real effect at this sample size, not a 1–2 problem wobble.

Promoted adapter: `accounts/genlabs/models/muse-starter-sl-cg-real-900`.

Read it as: this is what SFT does best — it converted a model that *could* solve the problems but
wrote them badly (dedented bodies, thinking out loud, no clean continuation) into one that emits
well-formed solutions. The 3 remaining failures are genuine wrong answers. It does **not** prove
the model got smarter; it proves it got better at the output contract, which on HumanEval is worth
30 points.

## Verified so far

- **Harness self-check: 164/164 canonical solutions pass** in 5.8 s. The scorer is sound.
- **Merge math: 14/14 tests pass.** Sign election, trimming, DARE's `1/(1-p)` rescale, shape and key mismatch rejection, order invariance.
- **End-to-end path works**: session → base eval → training → tuned eval → promotion → session deletion. Two promoted models exist on the account (`cg-smoke`, `cg-real-900`); every session ends EXPIRED, so no training slot is held.
- **A real bug found and fixed**: Muse Glimmer spent all 400 sampled tokens thinking and returned an *empty* assistant message, so the base model scored 0/3 on a silent empty string rather than on bad code. Adding `/no_think` to the system prompt and a raw-decode fallback fixed it. This is exactly the class of bug that makes fine-tuning benchmarks lie.

## Honest limits

1. **The merge toolkit cannot be validated on real adapters yet.** Fireworks refuses to hand weights to an API key (`403: model downloads require signing in with firectl signin or the Fireworks console`). The math is unit-tested; the claim "merging helps" is untested here and should be treated as a hypothesis — the 2026 Souper-Model paper reports TIES/DARE can *collapse* exact-instruction behaviour.
2. **Small n.** 30 HumanEval problems at temperature 0. A 10-point swing on 30 problems is not statistically meaningful; treat deltas as directional until n ≥ 100.
3. **One concurrent run per base model.** The pool caps this model at 1, so ablations are strictly serial (~10 min each), and an abandoned session blocks everything until deleted.
4. **SFT teaches behaviour, not knowledge.** Expect format and verbosity control to move a lot, real problem-solving to move a little.

## Run it

```bash
cd cookbook/training && source .venv/bin/activate
export FIREWORKS_API_KEY="$FIREWORKS_TOKEN"

python -m poc.harness --verify poc/data/humaneval.jsonl        # must be 164/164
python -m poc.build_data --raw poc/data/code_train_raw.jsonl --n 2000
python -m poc.codeglimmer --run-id cg-v1 --n-train 900 --he-limit 30 --lora-rank 32
python -m pytest poc/test_merge.py -q                          # 14 passed
```
