"""Build a clean SFT corpus from test-verified agent trajectories.

Sources:
  * microsoft/Orchard  swe/train  (MIT; metadata.verify_status == "resolved")

Each row is normalized to OpenAI chat shape (role/content/tool_calls/tool_call_id)
because the trainer rejects anything else: it crashes on non-text content parts,
and a tool_call_id with no matching assistant tool call teaches nothing.

Usage:
    python -m poc.build_real --parquet /tmp/real/Orchard/swe/train/*.parquet \
        --out poc/data/traces/clean/real_orchard_32k.jsonl --max-tokens 30000
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def text_of(content) -> str | None:
    """Flatten message content to plain text; None if it holds non-text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                out.append(part.get("text") or "")
            elif isinstance(part, dict) and part.get("type") in ("image", "image_url", "input_image"):
                return None
            else:
                return None
        return "\n".join(p for p in out if p)
    return None


def norm_calls(raw) -> list:
    calls = []
    for c in raw or []:
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        name = fn.get("name")
        args = fn.get("arguments", fn.get("parameters", ""))
        if isinstance(args, (dict, list)):
            args = json.dumps(args)
        if not name or not isinstance(args, str):
            continue
        calls.append({"id": c.get("id") or f"call_{len(calls)}_{abs(hash(name + args)) % 10**8}",
                      "type": "function",
                      "function": {"name": name, "arguments": args}})
    return calls


def clean_row(row: dict, max_tokens: int, stats: Counter) -> list | None:
    meta = row.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    meta = meta or {}
    if meta.get("verify_status") not in (None, "resolved"):
        stats["drop_unresolved"] += 1
        return None

    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            tools = []
    tools = tools or []

    msgs = []
    open_calls: list[str] = []
    for m in row.get("messages") or []:
        role = m.get("role")
        content = text_of(m.get("content"))
        if content is None:
            stats["drop_nontext"] += 1
            return None
        if role == "assistant":
            calls = norm_calls(m.get("tool_calls"))
            if not content and not calls:
                continue
            out = {"role": "assistant", "content": content}
            if calls:
                out["tool_calls"] = calls
                open_calls.extend(c["id"] for c in calls)
            msgs.append(out)
        elif role in ("tool", "function"):
            if not open_calls:
                stats["drop_orphan_tool"] += 1
                return None
            tid = m.get("tool_call_id") or open_calls[0]
            if tid not in open_calls:
                tid = open_calls[0]
            msgs.append({"role": "tool", "tool_call_id": tid, "content": content})
            open_calls.remove(tid)
        elif role in ("system", "user"):
            msgs.append({"role": role, "content": content})
        else:
            stats["drop_role"] += 1
            return None

    # Supervise only completed assistant turns: drop a trailing unanswered tool result.
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if not msgs or len(msgs) < 3:
        stats["drop_short"] += 1
        return None

    est = meta.get("est_tokens")
    est = int(est) if isinstance(est, (int, float)) and est > 0 else sum(
        len(json.dumps(m).encode()) for m in msgs) // 4
    if est > max_tokens:
        stats["drop_long"] += 1
        return None

    traj = {"messages": msgs}
    if tools:
        traj["tools"] = tools
    traj["_instance"] = meta.get("instance_id") or row.get("instance_id") or ""
    return traj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="glob of parquet files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=30000)
    args = ap.parse_args()

    stats = Counter()
    seen: set[str] = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = tokens = 0
    with out_path.open("w") as out:
        for path in sorted(glob.glob(args.parquet)):
            table = pq.read_table(path)
            for row in table.to_pylist():
                stats["rows"] += 1
                traj = clean_row(row, args.max_tokens, stats)
                if traj is None:
                    continue
                key = traj.pop("_instance")
                digest = hashlib.sha1((key + traj["messages"][0]["content"][:200]).encode()).hexdigest()
                if digest in seen:
                    stats["drop_dupe"] += 1
                    continue
                seen.add(digest)
                n = sum(len(json.dumps(m).encode()) for m in traj["messages"]) // 4
                out.write(json.dumps(traj) + "\n")
                kept += 1
                tokens += n
    print(f"rows read      {stats['rows']:,}")
    for k, v in sorted(stats.items()):
        if k != "rows" and v:
            print(f"  {k:18s} {v:,}")
    print(f"kept           {kept:,}   ~{tokens/1e6:.2f}M tokens   → {out_path}")


if __name__ == "__main__":
    main()
