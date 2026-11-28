"""Build fork F from MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x.

The raw file is 10k agentic coding traces averaging ~24k tokens, so the useful
context here is 32k, not 16k. Filters, in order of what actually protects the
run:

  * schema: messages + tools, OpenAI-style, no AI-SDK content parts (the trainer
    rejects those outright)
  * completeness: every tool_call answered, and the trace ends on assistant text
    (a dangling call teaches the model to stop mid-act)
  * length: estimated tokens under 30k, so nothing is silently truncated
  * dedupe by content hash

Nothing is sampled: every row that passes all four is kept.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SRC = Path("/tmp/fable/train5k.jsonl")  # only the 5k split ships tool schemas
DST = Path("poc/data/traces/clean/fork_f_32k.jsonl")
MAX_TOK = 30_000
TOK = 3.8


def bad_parts(msgs) -> bool:
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if not isinstance(p, dict) or p.get("type") not in ("text", "thinking"):
                    return True
    return False


def main() -> None:
    kept = dropped = 0
    reasons = {"schema": 0, "parts": 0, "incomplete": 0, "long": 0, "dupe": 0}
    seen: set[str] = set()
    DST.parent.mkdir(parents=True, exist_ok=True)
    with SRC.open() as src, DST.open("w") as out:
        for line in src:
            if not line.strip():
                continue
            r = json.loads(line)
            msgs, tools = r.get("messages"), r.get("tools")
            if not isinstance(msgs, list) or not msgs or not tools:
                reasons["schema"] += 1
                dropped += 1
                continue
            if bad_parts(msgs):
                reasons["parts"] += 1
                dropped += 1
                continue

            # 59% of these traces are cut on a tool result. Trim back to the last
            # completed assistant turn instead of throwing the whole trace away:
            # a row that ends on a tool result teaches "stop after using a tool".
            last_ok = None
            for i, m in enumerate(msgs):
                if (m.get("role") == "assistant" and not m.get("tool_calls")
                        and str(m.get("content") or "").strip()):
                    last_ok = i
            if last_ok is None or last_ok < 2:
                reasons["incomplete"] += 1
                dropped += 1
                continue
            msgs = msgs[:last_ok + 1]

            calls = [c.get("id") for m in msgs for c in (m.get("tool_calls") or [])]
            answered = {m.get("tool_call_id") for m in msgs if m.get("role") == "tool"}
            if calls and not set(calls) <= answered:
                reasons["incomplete"] += 1
                dropped += 1
                continue

            chars = sum(len(str(m.get("content") or "")) for m in msgs)
            chars += sum(len(json.dumps(c)) for m in msgs for c in (m.get("tool_calls") or []))
            if chars / TOK > MAX_TOK:
                reasons["long"] += 1
                dropped += 1
                continue

            h = hashlib.sha256(json.dumps([msgs, tools], sort_keys=True).encode()).hexdigest()
            if h in seen:
                reasons["dupe"] += 1
                dropped += 1
                continue
            seen.add(h)
            out.write(json.dumps({"messages": msgs, "tools": tools}) + "\n")
            kept += 1

    size = DST.stat().st_size
    print(f"kept {kept} dropped {dropped} → {DST} ({size/1e6:.1f} MB)")
    print("  reasons:", reasons)


if __name__ == "__main__":
    main()
