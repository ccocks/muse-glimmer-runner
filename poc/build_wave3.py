"""Build wave 3: Open-SWE-Traces subsets and WebArena-Pro coding-agent traces.

Two sources, one shape. Everything becomes per-turn rows (context <= 24k) with
OpenAI `messages` + `tools`, because the trainer supervises the last assistant
turn only and rejects anything else.

Open-SWE-Traces (CC-BY-4.0)
  Parquet shards, one harness per file. `resolved` is the gate: only solved
  trajectories go in. `tools` arrives as a list of JSON *strings* in two
  dialects — Anthropic (`name` + `input_schema`) for claudecode, OpenAI
  (`type:function`) for opencode — both normalised here.

WebArena-Pro coding agents (no licence field; benchmark itself MIT)
  ATIF v1.7 `trajectory.json`: `steps[]` with `source`, `message`, `tool_calls`
  (`function_name` + `arguments`) and `observation.results[].content`. Only
  grader-confirmed successes are kept, matched by task_id against the cohort's
  `metadata/selected.jsonl`.

    python -m poc.build_wave3 --oswe cc=/tmp/oswe/cc.parquet oc=/tmp/oswe/oc.parquet \
        --wa /tmp/wa --wa-meta /tmp/wa/selected.jsonl --out /tmp/build3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from poc.build_new import complete, est_tokens, fix_ids, text_only

MAX_TOK = 24_576


def norm_tools(raw) -> list[dict]:
    out = []
    for t in raw or []:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except Exception:
                continue
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
        elif t.get("name"):
            out.append({"type": "function", "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or t.get("parameters")
                or {"type": "object", "additionalProperties": True}}})
    return out


def balance(msgs) -> list[dict]:
    """Drop trailing tool calls that never got an observation.

    sweagent shards end on an unanswered call (the harness stopped at the turn
    limit), and fix_ids rightly refuses a trajectory with a dangling call. That
    is the last turn only, so trimming it keeps the rest of the run usable.
    """
    msgs = [dict(m) for m in msgs]
    for _ in range(64):
        calls = sum(len(m.get("tool_calls") or []) for m in msgs)
        answers = sum(1 for m in msgs if m.get("role") == "tool")
        if answers >= calls:
            return msgs
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if m.get("role") == "assistant" and m.get("tool_calls"):
                rest = m["tool_calls"][:-1]
                if rest:
                    msgs[i] = {**m, "tool_calls": rest}
                elif str(m.get("content") or "").strip():
                    msgs[i] = {k: v for k, v in m.items() if k != "tool_calls"}
                else:
                    msgs.pop(i)
                break
        else:
            return msgs
    return msgs


def explode(msgs, tools, seen, rows) -> None:
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        ctx = msgs[:i + 1]
        if i < 3 or not text_only(ctx) or not complete(ctx) or est_tokens(ctx) > MAX_TOK:
            continue
        h = hashlib.sha1((str(ctx[1].get("content"))[:200]
                          + str(ctx[-1].get("content"))[:300]
                          + str(ctx[-1].get("tool_calls"))[:300]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rows.append({"messages": ctx, "tools": tools})


def oswe(path: Path) -> tuple[list[dict], Counter]:
    rows, seen = [], set()
    stats = Counter()
    t = pq.read_table(path, columns=["messages", "tools", "resolved"])
    for r in t.to_pylist():
        stats["total"] += 1
        if not r.get("resolved"):
            stats["unresolved"] += 1
            continue
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 4:
            stats["short"] += 1
            continue
        # Tool results carry no tool_call_id at all here; fix_ids binds them to
        # the calls positionally (and keeps the existing ids where present).
        msgs = fix_ids(balance(msgs))
        if msgs is None:
            stats["ids"] += 1
            continue
        before = len(rows)
        explode(msgs, norm_tools(r.get("tools")), seen, rows)
        stats["rows"] += len(rows) - before
    return rows, stats


def wa_trace(path: Path) -> tuple[list[dict], int]:
    """ATIF trajectory.json -> (per-turn rows, n steps)."""
    d = json.loads(path.read_text(errors="replace"))
    steps = d.get("steps") or []
    msgs, tool_names = [], []
    for s in steps:
        src, msg = s.get("source"), s.get("message") or ""
        if src == "user":
            msgs.append({"role": "user", "content": msg})
            continue
        if src != "agent":
            continue
        calls = []
        for j, c in enumerate(s.get("tool_calls") or []):
            name = c.get("function_name") or ""
            tool_names.append(name)
            args = c.get("arguments")
            calls.append({"id": c.get("tool_call_id") or f"call_{s.get('step_id', len(msgs))}_{j}",
                          "type": "function",
                          "function": {"name": name,
                                       "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
        m = {"role": "assistant", "content": msg}
        if calls:
            m["tool_calls"] = calls
        msgs.append(m)
        for res in (s.get("observation") or {}).get("results") or []:
            msgs.append({"role": "tool", "tool_call_id": res.get("source_call_id") or calls[0]["id"],
                         "content": str(res.get("content") or "")})
    tools = [{"type": "function", "function": {
        "name": n, "description": "WebArena-Pro browser/UI tool",
        "parameters": {"type": "object", "additionalProperties": True}}}
        for n in dict.fromkeys(tool_names)]
    rows, seen = [], set()
    if msgs:
        explode(msgs, tools, seen, rows)
    return rows, len(steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oswe", nargs="*", default=[], help="label=path pairs")
    ap.add_argument("--wa", default="")
    ap.add_argument("--wa-meta", default="")
    ap.add_argument("--out", default="/tmp/build3")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for spec in args.oswe:
        label, _, path = spec.partition("=")
        rows, stats = oswe(Path(path))
        toks = sum(est_tokens(r["messages"]) for r in rows)
        p = out / f"oswe_{label}.jsonl"
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"oswe_{label}: {len(rows)} rows, {toks/1e6:.1f}M tokens {dict(stats)}")

    if args.wa:
        ok = set()
        if args.wa_meta and Path(args.wa_meta).exists():
            for line in Path(args.wa_meta).read_text(errors="replace").splitlines():
                if line.strip():
                    m = json.loads(line)
                    if m.get("success"):
                        # task_id is 1 in the cohort repo but "001" in the
                        # per-model repos; compare as ints.
                        ok.add(int(str(m.get("task_id")).lstrip("0") or 0))
        rows, n_tr = [], 0
        for p in sorted(Path(args.wa).rglob("trajectory.json")):
            task = None
            for part in p.parts:
                if part.startswith("task-"):
                    task = int(part.split("-")[1])
            if ok and task not in ok:
                continue
            r, _ = wa_trace(p)
            rows.extend(r)
            n_tr += 1
        toks = sum(est_tokens(x["messages"]) for x in rows)
        with (out / "wa_pro.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wa_pro: {n_tr} successful traces, {len(rows)} rows, {toks/1e6:.1f}M tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
