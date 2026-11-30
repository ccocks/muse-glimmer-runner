"""Mechanical, zero-cost grader for paired base/adapter answers on held-out agent tasks.

What this grades
----------------
The training job's ``generation_eval.json`` holds, for each held-out task, the *same
prompt* answered by the base model and by the LoRA adapter at temperature 0, seed 0,
max 1024 tokens.  Those pairs are the apples-to-apples comparison: same task, same
prompt, same decoding, produced by the trainer's own samplers.  This module grades
them offline; it never calls a paid API.

Each task is scored by four deterministic checks, declared here and not tuned per arm:

1. ``turn_ok``  - the answer addresses ``user`` or a tool declared for that task.
   Addressing ``self`` means the model wrote the *user's* turn: a protocol failure.
2. ``no_echo``  - the body does not contain a 60-character verbatim run of the last
   user message (the base model's usual failure: continue the prompt instead of replying).
3. ``call_ok``  - a tool answer has a well-formed ``<atem:function_calls>`` block that
   names a declared tool and carries that tool's core argument (``command`` for Bash,
   ``file_path`` for Read/Edit/Write, ...).  Text answers pass trivially.
4. ``gold_ok``  - the answer takes the held-out reference's next action: for a gold
   tool call, the same tool plus a compatible target (file basename, command paths,
   query/url/taskId); for a gold text answer, a ``user`` answer that names a file the
   reference names.

A task **passes** only when all four hold.

Why there is no live local inference here
-----------------------------------------
The base is a 30B model.  This runner has no GPU, 7 GB of RAM and no weights, so a
local 30B sampler is not possible.  The stored pairs were already produced with the
identical prompt and decoding settings for both arms; grading them is offline and
free.  ``--eval-json`` is the only required input, so the run is fully re-derivable.

Usage
-----
    python -m poc.grade_agent_eval --selftest
    python -m poc.grade_agent_eval \
        --eval-json poc/sft_logs/mix_verified/generation_eval.json \
        --out-dir poc/evals/mix_verified --adapter trace-mix-verified

Outputs ``tasks.jsonl`` (the exact task set and per-task verdicts) and
``summary.json`` (counts, Wilson intervals, paired split, exact McNemar, bootstrap
difference CI).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------- parsing

TURN = re.compile(r"(?:<\|start\|>assistant\s*)?to=([A-Za-z0-9_.\-]+)<\|message\|>", re.S)
INVOKE = re.compile(r"<atem:invoke name=\"([^\"]+)\">(.*?)</atem:invoke>", re.S)
PARAM = re.compile(r"<atem:parameter name=\"([^\"]+)\">(.*?)</atem:parameter>", re.S)
FUNC_BLOCK = re.compile(r"<atem:function_calls>.*?</atem:function_calls>", re.S)

FILE_TOKEN = re.compile(
    r"[A-Za-z0-9_./\\-]+\.(?:go|py|java|ts|tsx|js|mjs|cs|ps1|json|md|yaml|yml|toml|csproj|sln|sh|rs|rb|php|c|cpp|h|sql)"
)

CORE_ARG = {
    "Bash": "command",
    "Read": "file_path",
    "Edit": "file_path",
    "Write": "file_path",
    "ToolSearch": "query",
    "WebSearch": "query",
    "WebFetch": "url",
    "TaskUpdate": "taskId",
}


def _loads_ref(raw):
    """The trainer writes the reference as JSON text when it has tool calls, plain text otherwise."""
    if isinstance(raw, dict):
        return raw
    text = raw if isinstance(raw, str) else ""
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    return {"role": "assistant", "content": text}


def parse_reference(example):
    """Return (tool_name, args, content). tool_name is None for a text answer."""
    message = _loads_ref(example.get("reference"))
    calls = message.get("tool_calls") or []
    if not calls:
        return None, {}, message.get("content") or ""
    fn = calls[0].get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return fn.get("name"), args, message.get("content") or ""


def parse_candidate(text):
    """Parse the first assistant turn of a stored completion.

    Returns dict(recipient, tool, params, body, well_formed_call).  ``recipient`` is
    None when no turn header is present.  ``tool`` is the first invoke name inside
    a function-calls block, if any.
    """
    text = text or ""
    match = TURN.search(text)
    if not match:
        return {"recipient": None, "tool": None, "params": {}, "body": text,
                "well_formed_call": False}
    recipient = match.group(1)
    rest = text[match.end():]
    body = re.split(r"<\|eom\|>", rest, maxsplit=1)[0]
    block = FUNC_BLOCK.search(body)
    tool, params, well_formed = None, {}, False
    if block:
        inv = INVOKE.search(block.group(0))
        if inv:
            tool = inv.group(1)
            params = dict(PARAM.findall(inv.group(2)))
            well_formed = bool(tool and "<atem:function_calls>" in block.group(0))
    return {"recipient": recipient, "tool": tool, "params": params,
            "body": body, "well_formed_call": well_formed}


def tool_names(example):
    return {t.get("function", {}).get("name") for t in example.get("tools") or []}


def primary_arg(tool, args):
    key = CORE_ARG.get(tool)
    if key and args.get(key) not in (None, ""):
        return key, args[key]
    for key, value in args.items():
        if value not in (None, ""):
            return key, value
    return None, None


def _norm(text):
    return " ".join(str(text or "").split())


def _paths(text):
    found = set()
    for match in FILE_TOKEN.finditer(str(text or "")):
        token = match.group(0).replace("\\", "/").lstrip("./")
        found.add(token)
    return found


def _basename(path):
    value = str(path or "").strip().strip("\"'`").replace("\\", "/")
    return value.rsplit("/", 1)[-1] if value else ""


def _cmd_match(left, right):
    if _norm(left) == _norm(right):
        return True
    shared = _paths(left) & _paths(right)
    if shared:
        return True
    lt, rt = _norm(left).split(), _norm(right).split()
    if len(lt) >= 2 and len(rt) >= 2 and lt[:2] == rt[:2]:
        return True
    return False


def _target_match(kind, ref_value, cand_value):
    if kind == "file_path":
        return _basename(ref_value) == _basename(cand_value)
    if kind == "command":
        return _cmd_match(ref_value, cand_value)
    if kind in ("query", "url", "taskId"):
        return _norm(ref_value) == _norm(cand_value)
    return _norm(ref_value) == _norm(cand_value)


def check_task(example, arm):
    """Grade one stored completion. Returns dict with booleans and failure reasons."""
    out = example["cells"][arm]["output"]
    parsed = parse_candidate(out)
    recipient = parsed["recipient"]
    names = tool_names(example)
    ref_tool, ref_args, ref_text = parse_reference(example)
    ref_kind, ref_value = primary_arg(ref_tool, ref_args) if ref_tool else (None, None)

    user_messages = [m for m in example.get("messages") or [] if m.get("role") == "user"]
    user_text = _norm(user_messages[-1].get("content") if user_messages else "")
    echo_probe = user_text[:60]
    no_echo = not (echo_probe and echo_probe in _norm(parsed["body"]))

    turn_ok = recipient == "user" or recipient in names

    if recipient == "user":
        call_ok = True
    elif recipient in names:
        core = CORE_ARG.get(recipient)
        call_ok = (
            parsed["well_formed_call"]
            and parsed["tool"] == recipient
            and (bool(parsed["params"].get(core)) if core else bool(parsed["params"]))
        )
    else:
        call_ok = False

    reason = []
    if ref_tool is None:
        gold_ok = recipient == "user"
        if gold_ok:
            ref_files, cand_files = _paths(ref_text), _paths(parsed["body"])
            if ref_files:
                gold_ok = bool(ref_files & cand_files)
        if not gold_ok:
            reason.append("gold=answer")
    else:
        gold_ok = recipient == ref_tool and parsed["tool"] == ref_tool
        if gold_ok and ref_kind is not None:
            cand_kind, cand_value = primary_arg(ref_tool, parsed["params"])
            gold_ok = cand_kind == ref_kind and _target_match(ref_kind, ref_value, cand_value)
        if not gold_ok:
            reason.append(f"gold={ref_tool}:{ref_kind}")

    passed = bool(turn_ok and no_echo and call_ok and gold_ok)
    if not turn_ok:
        reason.append("turn")
    if not no_echo:
        reason.append("echo")
    if not call_ok:
        reason.append("call")
    return {
        "pass": passed,
        "turn_ok": bool(turn_ok),
        "no_echo": bool(no_echo),
        "call_ok": bool(call_ok),
        "gold_ok": bool(gold_ok),
        "recipient": recipient,
        "tool": parsed["tool"],
        "reasons": reason,
        "output_chars": len(out or ""),
    }


# ----------------------------------------------------------------------- stats


def wilson_ci(successes, n, z=1.959963984540054):
    """Wilson score interval; stays sensible at 0% and 100%."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(base_only, adapter_only):
    """Two-sided exact McNemar p for discordant pairs."""
    n = base_only + adapter_only
    if n == 0:
        return 1.0
    k = min(base_only, adapter_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(base_hits, adapter_hits, n_boot=10000, seed=0):
    """95% CI for the paired pass-rate difference by resampling tasks."""
    n = len(base_hits)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(adapter_hits[i] - base_hits[i] for i in idx) / n)
    diffs.sort()
    point = sum(a - b for a, b in zip(adapter_hits, base_hits)) / n
    return point, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


# ---------------------------------------------------------------------- report


def summarize(rows, meta):
    n = len(rows)
    base_hits = [int(r["base"]["pass"]) for r in rows]
    adapter_hits = [int(r["adapter"]["pass"]) for r in rows]
    both = sum(1 for b, a in zip(base_hits, adapter_hits) if b and a)
    base_only = sum(1 for b, a in zip(base_hits, adapter_hits) if b and not a)
    adapter_only = sum(1 for b, a in zip(base_hits, adapter_hits) if a and not b)
    neither = n - both - base_only - adapter_only
    out = {
        **meta,
        "n": n,
        "base": {},
        "adapter": {},
        "paired": {"both": both, "base_only": base_only, "adapter_only": adapter_only,
                   "neither": neither},
    }
    for arm, hits in (("base", base_hits), ("adapter", adapter_hits)):
        rate, lo, hi = wilson_ci(sum(hits), n)
        out[arm]["pass"] = sum(hits)
        out[arm]["rate"] = rate
        out[arm]["wilson95"] = [lo, hi]
        for check in ("turn_ok", "no_echo", "call_ok", "gold_ok"):
            out[arm][check] = sum(1 for r in rows if r[arm][check])
    diff, dlo, dhi = paired_bootstrap_ci(base_hits, adapter_hits)
    out["diff"] = {"adapter_minus_base": diff, "bootstrap95": [dlo, dhi]}
    out["mcnemar_p"] = mcnemar_exact(base_only, adapter_only)
    return out


def print_table(summary, adapter_label):
    n = summary["n"]
    print(f"\ntask set: {summary['eval_json']}  ({n} tasks, step {summary.get('step')}, "
          f"sampling {summary.get('sampling')})")
    print(f"adapter:  {adapter_label}   base: {summary.get('base_model')}")
    print(f"{'check':<10}{'base':>12}{'adapter':>14}")
    for check in ("turn_ok", "no_echo", "call_ok", "gold_ok", "pass"):
        b = summary["base"][check]
        a = summary["adapter"][check]
        print(f"{check:<10}{b:>7}/{n:<4}{a:>9}/{n:<5}")
    b, a = summary["base"]["rate"], summary["adapter"]["rate"]
    blo, bhi = summary["base"]["wilson95"]
    alo, ahi = summary["adapter"]["wilson95"]
    d = summary["diff"]["adapter_minus_base"]
    dlo, dhi = summary["diff"]["bootstrap95"]
    print(f"\npass rate  base {b:.1%} [{blo:.1%}, {bhi:.1%}]   "
          f"adapter {a:.1%} [{alo:.1%}, {ahi:.1%}]")
    print(f"paired     both {summary['paired']['both']}, base-only {summary['paired']['base_only']}, "
          f"adapter-only {summary['paired']['adapter_only']}, neither {summary['paired']['neither']}")
    print(f"difference {d:+.1%}  bootstrap95 [{dlo:+.1%}, {dhi:+.1%}]  "
          f"McNemar p={summary['mcnemar_p']:.3g}")


# --------------------------------------------------------------------- selftest


def _fake_example(candidate, ref_message, tools=None, user="Find the bug"):
    return {
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": user}],
        "tools": tools or [{"type": "function", "function": {"name": "Read", "parameters": {"properties": {"file_path": {}}}}}],
        "reference": json.dumps(ref_message),
        "cells": [{"output": candidate}, {"output": candidate}],
    }


def selftest():
    good = _fake_example(
        ' to=Read<|message|><atem:function_calls>\n<atem:invoke name="Read">'
        '<atem:parameter name="file_path">src/app.py</atem:parameter></atem:invoke>'
        "</atem:function_calls>",
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "Read", "arguments": '{"file_path":"src/app.py"}'}}]},
        user="Investigate the crash",
    )
    echo = _fake_example(
        " to=self<|message|>Investigate the crash and fix it",
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "Read", "arguments": '{"file_path":"src/app.py"}'}}]},
        user="Investigate the crash and fix it",
    )
    bad_call = _fake_example(
        ' to=Read<|message|><atem:function_calls><atem:invoke name="Read">'
        '<atem:parameter name="wrong">x</atem:parameter></atem:invoke></atem:function_calls>',
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "Read", "arguments": '{"file_path":"src/app.py"}'}}]},
        user="Investigate the crash",
    )
    answer = _fake_example(
        " to=user<|message|>Fixed in src/app.py; tests pass.",
        {"role": "assistant", "content": "Fixed in src/app.py; all tests pass."},
        user="Fix it",
    )
    for name, example, expect in [
        ("good tool call", good, True),
        ("echo in user turn", echo, False),
        ("missing core arg", bad_call, False),
        ("gold answer", answer, True),
    ]:
        got = check_task(example, 0)
        if got["pass"] != expect:
            print(f"selftest FAIL: {name}: {got}")
            return 1
        print(f"selftest ok: {name} -> pass={got['pass']}")
    print("selftest PASS")
    return 0


# ------------------------------------------------------------------------ main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-json", type=Path, help="generation_eval.json from a run")
    parser.add_argument("--out-dir", type=Path, help="where tasks.jsonl and summary.json go")
    parser.add_argument("--adapter", default="adapter", help="adapter label for the report")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.eval_json or not args.out_dir:
        parser.error("--eval-json and --out-dir are required (or pass --selftest)")

    data = json.loads(args.eval_json.read_text())
    examples = data.get("examples") or []
    if not examples:
        print(f"no examples in {args.eval_json}: {data.get('status')} {data.get('error')}")
        return 2

    rows = []
    for index, example in enumerate(examples):
        rows.append({
            "id": index,
            "reference_tool": parse_reference(example)[0],
            "base": check_task(example, 0),
            "adapter": check_task(example, 1),
        })

    meta = {
        "eval_json": str(args.eval_json),
        "sha256": hashlib.sha256(args.eval_json.read_bytes()).hexdigest(),
        "base_model": data.get("base_model"),
        "step": data.get("step"),
        "sampling": data.get("sampling"),
        "status": data.get("status"),
        "adapter": args.adapter,
        "checks": ["turn_ok", "no_echo", "call_ok", "gold_ok"],
    }
    summary = summarize(rows, meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.out_dir / "tasks.jsonl").open("w") as handle:
        for index, example in enumerate(examples):
            # The prompts/tools stay in the committed generation_eval.json; this file is
            # the compact per-task verdict table plus a hash tying each row to its prompt.
            handle.write(json.dumps({
                "id": index,
                "prompt_sha256": hashlib.sha256((example.get("prompt") or "").encode()).hexdigest()[:16],
                "reference": example.get("reference"),
                "ref_tool": rows[index]["reference_tool"],
                "base": rows[index]["base"],
                "adapter": rows[index]["adapter"],
            }) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print_table(summary, args.adapter)
    print(f"\nwrote {args.out_dir / 'tasks.jsonl'} and {args.out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
