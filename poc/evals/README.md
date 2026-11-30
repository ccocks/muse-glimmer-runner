# Agent next-action eval — `trace-mix-verified` vs its base

**Result: on 200 held-out coding-agent tasks, the adapter passes 155 (77.5%) and the base
passes 33 (16.5%). Paired difference +61.0 points, bootstrap 95% CI [+53.5, +68.0],
exact McNemar p = 2.1e-33.**

This is a *next-action* score, not an end-to-end task-success score. What that means,
and what is still ungraded, is spelled out below.

## What was graded

The training job's own paired generation eval (`poc/sft_logs/mix_verified/generation_eval.json`,
step 741, status `completed`). For each of 200 held-out rows it stores the **same prompt**
answered by the base model and by the adapter with the **same decoding**:

```
temperature 0.0, seed 0, max_tokens 1024, stop = the renderer's turn stops
base:    accounts/fireworks/models/muse-glimmer-30b
adapter: dj49mc6k/run-3c52942e39654b12944723dc2753c471/eval-step-741-a4638eb0
          published as trace-mix-verified
sha256(generation_eval.json) = 67f06fc999067e58be3a6b4b83bbbf54700fb7a403805df56ae8963e428857f2
```

The 200 tasks are held-out rows from greghavens' `val` split (the 300-row
`data/eval_agent_300.jsonl` exam set). 150 references are a tool action; 50 are a final
answer. Tools available per task: Bash 57, Read 53, Edit 17, Write 16, ToolSearch 2,
WebFetch 2, WebSearch 2, TaskUpdate 1.

No paid inference was used. The base is a 30B model; this runner has no GPU, 7 GB of RAM
and no weights, so it cannot host a local 30B sampler. The pairs above were produced by
the trainer's samplers on the training host with identical prompts and decoding, which is
exactly the apples-to-apples input this grader needs. Grading is local, deterministic and
free. The harness grades whatever `--eval-json` it is given, so the number can be
re-derived from the committed file.

## The four checks (declared before the run, not tuned per arm)

A task passes only if all four hold:

| check | rule |
|---|---|
| `turn_ok` | the answer addresses `user` or a tool declared for that task. `to=self` is the **user's** turn, so it fails. |
| `no_echo` | the body does not contain a 60-character verbatim run of the last user message. |
| `call_ok` | a tool answer has a well-formed `<atem:function_calls>` block naming a declared tool and carrying its core argument (`command` for Bash, `file_path` for Read/Edit/Write, `query` for search, ...). A text answer passes. |
| `gold_ok` | same next action as the held-out reference: same tool + compatible target (file basename, command paths / first two words, query, url, taskId); or, for a gold text answer, a `user` answer naming a file the reference names. |

All four are mechanical string/structure rules. There is no LLM judge and no human opinion.

## Results

Per reference action (pass = all four checks):

| reference action | tasks | base | adapter |
|---|---:|---:|---:|
| final answer | 50 | 15 | **50** |
| Bash | 57 | 7 | **31** |
| Read | 53 | 8 | **45** |
| Edit | 17 | 1 | **15** |
| Write | 16 | 0 | **10** |
| ToolSearch | 2 | 0 | **2** |
| WebFetch | 2 | 2 | 2 |
| WebSearch | 2 | 0 | 0 |
| TaskUpdate | 1 | 0 | 0 |
| **all** | **200** | **33 (16.5%)** | **155 (77.5%)** |

Per-check counts:

| check | base | adapter |
|---|---:|---:|
| `turn_ok` | 60/200 | 200/200 |
| `no_echo` | 159/200 | 200/200 |
| `call_ok` | 60/200 | 194/200 |
| `gold_ok` | 33/200 | 155/200 |

Paired outcome: both pass 30, base-only 3, adapter-only 125, neither 42.
Wilson 95% intervals: base [12.0%, 22.3%], adapter [71.2%, 82.7%].

**Secondary, protocol-matched subset.** On the 59 tasks where *both* arms produced a valid
turn and a well-formed call, the base matched the gold action on 32 and the adapter on 51
(54.2% vs 86.4%; adapter-only 21, base-only 2). This isolates action choice from the base's
turn-role failure; it is a secondary analysis, not the headline endpoint.

**Replication of the recipe.** `trace-mix-verified-b` is a different adapter trained on a
disjoint sample of the same mixed recipe. On its own 200 held-out rows it scores 148/200
(74.0%) vs base 32/200 (16.0%), difference +58.0 points [+50.5, +65.0], p = 6.0e-30.
Same direction and similar size, so the result is not one checkpoint's luck. The headline
number remains the requested `trace-mix-verified`.

## What this does **not** measure

- **End-to-end task success. 0 of 200 tasks has an executable check in the record.** The
  reference is a single next assistant turn (often a tool call), not a patch plus tests.
  None of the test-pass claims in the reference summaries were executed here.
- **Correctness beyond the recorded gold action.** The gold action is one valid
  continuation. A different but sensible action counts as a miss. Examples from the
  failures: gold `mvn -q test ...` vs adapter `mvn test 2>&1 | tail -30`; gold `npm ci` vs
  adapter `ls -la . && cat package.json`; gold `Read` vs adapter `ls .`. So 77.5% is a
  lower bound on "took a reasonable next action", and 100% is not claimed.
- **General coding ability.** The prompts are greghavens `val`; greghavens rows are 25% of
  the mix. These are held-out rows, but the same family, so this is transfer within that
  family, not a broad coding benchmark.
- **The base's ceiling.** 140/200 base answers address `self` (the user's turn) instead of
  replying, which is a protocol failure. The adapter fixes that. The advantage is therefore
  largely protocol compliance plus better gold-action agreement, not proof of better
  reasoning.
- **Six adapter outputs were cut at the 1024-token cap** (5 `Write`, 1 long Bash heredoc)
  and fail `call_ok` because the closing tags never arrived. 26 base outputs also stopped
  at the cap. A larger generation budget could complete some of these; that was not spent.

## Cheapest way to close the executable gap

Run a small SWE-bench-style set (tasks that ship their own tests) against the adapter and
the base once each:

- 50–100 tasks, one sample per task, run the tests in a local sandbox after each episode.
- Cost: one paid deployment for 1–2 GPU-hours (the provider's hourly rate is not quoted
  in this repo, so it needs a quote) plus sampling. At the repo's $4.88/M output-token
  rate, 100 tasks × ~4 turns × 1k tokens ≈ 400k tokens ≈ **$1.95**. The GPU-hour is the
  dominant cost.
- Not spent here. Until it is, "does it solve more tasks end to end" is ungraded.

## Reproduce

```bash
cd muse-runner
python -m poc.grade_agent_eval --selftest

python -m poc.grade_agent_eval \
  --eval-json poc/sft_logs/mix_verified/generation_eval.json \
  --out-dir poc/evals/mix_verified --adapter trace-mix-verified

python -m poc.grade_agent_eval \
  --eval-json poc/sft_logs/mix_verified_b/generation_eval.json \
  --out-dir poc/evals/mix_verified_b --adapter trace-mix-verified-b
```

Outputs per run:

- `tasks.jsonl` — one row per task: prompt hash, reference, reference action, both arms'
  four checks, pass/fail and failure reasons. This is the per-task table.
- `summary.json` — counts, Wilson intervals, paired 2×2, exact McNemar p, bootstrap CI,
  and the sha256 of the source eval file.

The harness is `poc/grade_agent_eval.py` (stdlib only, ~470 lines). The task prompts and
tools live in the committed `generation_eval.json`; the compact table does not duplicate
them.
