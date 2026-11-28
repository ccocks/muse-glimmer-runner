"""Build the new training corpora and a leakage-free eval from two 2026 datasets.

Sources
  * greghavens/fable-5-coding-and-debugging-traces (CC-BY-4.0, 956 MB)
    Already per-turn: each row is "context up to assistant turn N", with a
    train/val split of its own. No tool schemas ship with it, so we synthesise
    a permissive schema for each tool name the row actually uses.
  * openbmb/UltraData-SFT-Agent-2609 / Code_Agent (Apache-2.0, ~2 GB/part)
    Full Codex sessions, median ~35k tokens, six tools. Two defects the trainer
    rejects: tool messages carry no tool_call_id, and assistant tool calls have
    no ids. Both are repaired here by walking the message list in order.
    Sessions are exploded into per-turn rows (context <= MAX_TOK) because the
    trainer supervises only the last assistant turn; a 35k-token session as one
    row would be truncated and teach nothing.

Why this exists: the old corpora were small enough to memorise (fable hit
CE 0.0073 on 739 rows) and every run was scored on an 11-row eval. Here every
row is seen once per epoch, and the eval is a separate split of a dataset that
training never touches.

    python -m poc.build_new --gh /tmp/gh/traces.jsonl --ud /tmp/ud/*.jsonl --out /tmp/build
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

MAX_TOK = 24_576
TOK = 4  # chars per token, the same estimate the existing builders use

# Claude Code tool names seen in the greghavens traces. Permissive schemas: we
# need the model to know the tool exists and its argument shape, not to enforce
# a contract it cannot see anyway.
_CLAUDE_TOOLS = {
    "Read": ("Read a file from disk", {"file_path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}),
    "Write": ("Write a file to disk", {"file_path": {"type": "string"}, "content": {"type": "string"}}),
    "Edit": ("Replace a string in a file", {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}),
    "MultiEdit": ("Apply several edits to one file", {"file_path": {"type": "string"}, "edits": {"type": "array"}}),
    "Bash": ("Run a shell command", {"command": {"type": "string"}, "timeout": {"type": "integer"}}),
    "BashOutput": ("Read output of a background shell", {"bash_id": {"type": "string"}}),
    "KillBash": ("Stop a background shell", {"shell_id": {"type": "string"}}),
    "Grep": ("Search file contents", {"pattern": {"type": "string"}, "path": {"type": "string"}}),
    "Glob": ("List files matching a glob", {"pattern": {"type": "string"}, "path": {"type": "string"}}),
    "LS": ("List a directory", {"path": {"type": "string"}}),
    "WebSearch": ("Search the web", {"query": {"type": "string"}}),
    "WebFetch": ("Fetch a URL", {"url": {"type": "string"}, "prompt": {"type": "string"}}),
    "ToolSearch": ("Find an available tool", {"query": {"type": "string"}}),
    "Task": ("Delegate a subtask to an agent", {"description": {"type": "string"}, "prompt": {"type": "string"}}),
    "TodoWrite": ("Update the task list", {"todos": {"type": "array"}}),
}


def est_tokens(msgs) -> int:
    chars = sum(len(str(m.get("content") or "")) for m in msgs)
    chars += sum(len(json.dumps(c)) for m in msgs for c in (m.get("tool_calls") or []))
    return chars // TOK


def text_only(msgs) -> bool:
    """The trainer crashes on non-text content parts (image/tool_result blocks)."""
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if not isinstance(p, dict) or p.get("type") not in ("text", "input_text", "output_text"):
                    return False
        elif c is not None and not isinstance(c, str):
            return False
    return True


def complete(msgs) -> bool:
    """Every *earlier* tool call must be answered; the last turn is the target.

    A per-turn row deliberately ends on the assistant message being supervised,
    which may itself be a tool call that the trajectory answers in the next turn.
    Requiring that last call to be answered rejects exactly the rows we want —
    it dropped 9,931 of greghavens' 12,207 train rows on the first pass.
    """
    last = msgs[-1] if msgs else {}
    if last.get("role") != "assistant":
        return False
    if not (str(last.get("content") or "").strip() or last.get("tool_calls")):
        return False
    target_ids = {c.get("id") for c in (last.get("tool_calls") or [])}
    calls = [c.get("id") for m in msgs[:-1] for c in (m.get("tool_calls") or [])]
    answers = {m.get("tool_call_id") for m in msgs if m.get("role") == "tool"}
    return all(c in answers for c in calls if c not in target_ids)


def schema_for(name: str) -> dict:
    desc, props = _CLAUDE_TOOLS.get(name, ("Tool used by the agent", {}))
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "additionalProperties": True}}}


def fix_ids(msgs) -> list[dict] | None:
    """Give every assistant tool call an id and bind the tool results to it.

    UltraData writes results as plain `tool` messages with no id, in the same
    order as the calls that produced them. Anything that does not line up is
    dropped rather than guessed at.
    """
    out, pending, k = [], [], 0
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                fixed = []
                for c in calls:
                    k += 1
                    cid = c.get("id") or f"call_{k}"
                    fn = c.get("function") or {}
                    fixed.append({"id": cid, "type": "function",
                                  "function": {"name": fn.get("name", ""),
                                               "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str)
                                               else json.dumps(fn.get("arguments") or {})}})
                    pending.append(cid)
                m = {**m, "tool_calls": fixed}
            out.append(m)
        elif role == "tool":
            if not pending:
                return None
            m = {**m, "tool_call_id": m.get("tool_call_id") or pending[0]}
            if m["tool_call_id"] not in pending:
                return None
            pending.remove(m["tool_call_id"])
            out.append(m)
        else:
            out.append(m)
    if pending:
        return None
    return out


def gh_rows(path: Path, keep_splits: set[str], want_eval: int):
    train, ev = [], []
    seen = set()
    with path.open(errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            split = r.get("split")
            if split not in keep_splits:
                continue
            msgs = r.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                continue
            if not text_only(msgs) or not complete(msgs):
                continue
            if est_tokens(msgs) > MAX_TOK:
                continue
            used = [t for t in (r.get("tools_used") or []) if isinstance(t, str)]
            tools = [schema_for(t) for t in dict.fromkeys(used)]
            row = {"messages": msgs, "tools": tools}
            h = hashlib.sha1((str(msgs[1].get("content"))[:400] + str(msgs[-1].get("content"))[:400]).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            (ev if split == "val" else train).append(row)
            if split == "val" and len(ev) >= want_eval:
                keep_splits = keep_splits - {"val"} if split == "val" else keep_splits
    return train, ev


def ud_rows(paths, want_rows_under=MAX_TOK):
    """Explode UltraData sessions into per-turn rows whose context fits MAX_TOK."""
    rows, seen = [], set()
    stats = Counter()
    for p in paths:
        with open(p, errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                msgs = r.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 4 or not text_only(msgs):
                    stats["bad_schema"] += 1
                    continue
                msgs = fix_ids(msgs)
                if msgs is None:
                    stats["ids_unfixable"] += 1
                    continue
                tools = r.get("tools") or []
                tools = [{"type": "function", "function": {
                    "name": (t.get("function") or {}).get("name", ""),
                    "description": (t.get("function") or {}).get("description", ""),
                    "parameters": (t.get("function") or {}).get("parameters") or {"type": "object", "additionalProperties": True}}}
                    for t in tools if isinstance(t, dict)]
                # every assistant turn becomes one training row, including the
                # ones that emit tool calls — those are the behaviour we want.
                for i, m in enumerate(msgs):
                    if m.get("role") != "assistant":
                        continue
                    ctx = msgs[:i + 1]
                    if i < 3 or not complete(ctx) or est_tokens(ctx) > MAX_TOK:
                        continue
                    h = hashlib.sha1((str(ctx[1].get("content"))[:200]
                                      + str(ctx[-1].get("content"))[:300]
                                      + str(ctx[-1].get("tool_calls"))[:300]).encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    rows.append({"messages": ctx, "tools": tools})
                stats["sessions"] += 1
    return rows, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gh", required=True)
    ap.add_argument("--ud", nargs="+", required=True)
    ap.add_argument("--out", default="/tmp/build")
    ap.add_argument("--eval", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gh_train, gh_eval = gh_rows(Path(args.gh), {"train", "val"}, args.eval)
    print(f"greghavens: train={len(gh_train)} eval(val)={len(gh_eval)}")
    ud, ustats = ud_rows(args.ud)
    print(f"ultradata: rows={len(ud)} {dict(ustats)}")

    for name, rows in [("gh_24k", gh_train), ("ud_24k", ud), ("eval_agent_200", gh_eval)]:
        p = out / f"{name}.jsonl"
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        toks = sum(est_tokens(r["messages"]) for r in rows)
        print(f"{name}: {len(rows)} rows, {toks/1e6:.1f}M tokens, {p.stat().st_size/1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
