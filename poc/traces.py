"""Ingest agent-trace datasets, dedupe across sources, and emit one training-ready JSONL.

The six datasets share teich's schema (`harness`, `session_id`, `prompt`, `messages`,
`tools`, `metadata`, `num_tool_calls`, `trace`, ...). `messages` is already OpenAI-style,
so the training signal is there; `trace` is the raw session log and is what makes the
dump 3.9 GB. We keep the conversation and the tool schemas, drop the raw log.

Deduping is the point: the same session shows up in more than one dataset (same
`sent_at`, same `num_tool_calls`, same prompt), so an un-deduped union silently
over-weights whichever session someone re-uploaded.

    python -m poc.traces ingest --raw poc/data/traces/raw --out poc/data/traces/all.jsonl
    python -m poc.traces peek   --file poc/data/traces/all.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

KEEP = ("harness", "session_id", "prompt", "messages", "tools", "metadata",
        "sent_at", "num_user_messages", "num_tool_calls")
TASK = re.compile(r"TASK=([A-Za-z0-9_-]+)")


def est_tokens(text: str) -> int:
    return max(1, round(len(text or "") / 4))


def as_json(value, default=None):
    """Parquet gives strings for nested JSON columns; normalise to Python objects."""
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def parse_messages(raw) -> list[dict]:
    """Normalise the column into dicts.

    In these datasets `messages` is a list of JSON *strings*, one per message
    (`'{"role":"user","content":"..."}'`), not a list of structs. Skipping the
    strings silently collapses every row to the same empty text, which makes
    every fingerprint identical — the dedupe then throws away the whole corpus.
    """
    raw = as_json(raw, [])
    if isinstance(raw, str):
        raw = as_json(raw, [])
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            item = as_json(item, None)
        if isinstance(item, dict):
            out.append(item)
    return out


def message_text(messages: list) -> str:
    parts = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c)
                               for c in content)
        parts.append(f"{m.get('role','?')}: {content or ''}")
        for call in m.get("tool_calls") or []:
            parts.append("tool_call: " + json.dumps(call)[:400])
    return "\n".join(parts)


def fingerprint(messages: list) -> str:
    """Content identity: roles + text, whitespace-collapsed. Survives id churn."""
    return hashlib.sha1(message_text(messages).encode()).hexdigest()


def shape_of(messages: list) -> dict:
    roles: dict[str, int] = {}
    tool_calls = tool_results = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "?")
        roles[role] = roles.get(role, 0) + 1
        tool_calls += len(m.get("tool_calls") or [])
        if role == "tool":
            tool_results += 1
    return {"roles": roles, "tool_calls": tool_calls, "tool_results": tool_results}


def ingest(raw_dir: Path, out_path: Path) -> None:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet in {raw_dir}")

    seen_sessions: dict[str, str] = {}
    seen_fp: dict[str, str] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, dict] = {}
    kept = written = 0
    with out_path.open("w") as out:
        for path in files:
            source = path.name.split("__")[0]
            s = stats.setdefault(source, {"rows": 0, "kept": 0, "dup_session": 0,
                                          "dup_fingerprint": 0, "empty": 0,
                                          "tokens": 0, "tool_calls": 0})
            pf = pq.ParquetFile(path)
            available = set(pf.schema_arrow.names)
            cols = [c for c in KEEP if c in available]
            for batch in pf.iter_batches(batch_size=64, columns=cols):
                for row in batch.to_pylist():
                    s["rows"] += 1
                    msgs = parse_messages(row.get("messages"))
                    if len(msgs) < 2:
                        s["empty"] += 1
                        continue
                    sid = str(row.get("session_id") or "")
                    fp = fingerprint(msgs)
                    if sid and sid in seen_sessions:
                        s["dup_session"] += 1
                        continue
                    if fp in seen_fp:
                        s["dup_fingerprint"] += 1
                        continue
                    seen_sessions[sid] = source
                    seen_fp[fp] = source

                    rec = {
                        "source": source,
                        "harness": row.get("harness"),
                        "session_id": sid,
                        "sent_at": str(row.get("sent_at") or ""),
                        "num_user_messages": row.get("num_user_messages"),
                        "num_tool_calls": row.get("num_tool_calls"),
                        "tools": as_json(row.get("tools"), []),
                        "metadata": as_json(row.get("metadata"), {}),
                        "messages": msgs,
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    s["kept"] += 1
                    kept += 1
                    text = message_text(msgs)
                    s["tokens"] += est_tokens(text)
                    sh = shape_of(msgs)
                    s["tool_calls"] += sh["tool_calls"]
            written += 1
            print(f"  {path.name}: rows so far {s['rows']:,} kept {s['kept']:,}")

    print("\n=== per source ===")
    print(f"{'source':<34}{'rows':>8}{'kept':>8}{'dup_sess':>10}{'dup_fp':>8}{'empty':>7}{'est_tok':>10}")
    for name, s in sorted(stats.items()):
        print(f"{name:<34}{s['rows']:>8,}{s['kept']:>8,}{s['dup_session']:>10,}"
              f"{s['dup_fingerprint']:>8,}{s['empty']:>7,}{s['tokens']:>10,}")
    total_tok = sum(s["tokens"] for s in stats.values())
    print(f"\nwrote {kept:,} rows → {out_path}  ({out_path.stat().st_size/1e6:.0f} MB, "
          f"{total_tok/1e6:.2f}M est. tokens, {written} files)")


def peek(path: Path, n: int = 3) -> None:
    with path.open() as fh:
        for i, line in enumerate(fh):
            if i >= n:
                break
            r = json.loads(line)
            r["messages"] = parse_messages(r["messages"])
            sh = shape_of(r["messages"])
            tools = r.get("tools") or []
            names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict)]
            print(f"[{r['source']}] {r['session_id']} harness={r['harness']} "
                  f"msgs={len(r['messages'])} roles={sh['roles']} tool_calls={sh['tool_calls']}")
            print(f"   tools({len(tools)}): {names[:8]}")
            meta = r.get("metadata") or {}
            print(f"   model: {meta.get('model')} provider: {meta.get('model_provider')}")
            print(f"   first user: {str(r['messages'][0].get('content'))[:140]!r}")
            print()


def canonicalize(messages: list, tools: list) -> tuple[list, list[str]]:
    """Return OpenAI-canonical messages plus a list of problems found.

    Fixes what the dumps actually get wrong:
      * `function.arguments` is a dict here, a JSON string in the spec
      * tool results carry `name: "unknown_tool"`; map them back by tool_call_id
      * tool results that answer no call, and calls that never got a result
    """
    problems: list[str] = []
    id_to_name: dict[str, str] = {}
    out: list[dict] = []

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        rec = {"role": role}
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(str(c.get("text", "")) if isinstance(c, dict) else str(c)
                               for c in content)
        rec["content"] = content if isinstance(content, str) else ("" if content is None else str(content))

        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args if args is not None else {}, ensure_ascii=False)
                cid = str(call.get("id") or fn.get("name") or "call")
                name = str(fn.get("name") or "unknown_tool")
                id_to_name[cid] = name
                calls.append({"id": cid, "type": "function",
                              "function": {"name": name, "arguments": args}})
            rec["tool_calls"] = calls
            if not calls:
                problems.append("empty_tool_calls")
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "")
            name = m.get("name")
            if not name or name == "unknown_tool":
                name = id_to_name.get(cid) or "unknown_tool"
                if name == "unknown_tool":
                    problems.append("orphan_tool_result")
            rec["tool_call_id"] = cid
            rec["name"] = name
        out.append(rec)

    # every call should have a result; missing ones teach the model to stall
    answered = {m.get("tool_call_id") for m in out if m.get("role") == "tool"}
    called = {c["id"] for m in out if m.get("tool_calls") for c in m["tool_calls"]}
    missing = called - answered
    if missing:
        problems.append(f"unanswered_calls:{len(missing)}")
    return out, problems


def normalize(raw_path: Path, out_dir: Path, min_tool_calls: int = 3,
              min_tokens: int = 800, max_tokens: int = 60000,
              holdout_frac: float = 0.02) -> None:
    """Select usable sessions, canonicalise them, and write a split training set."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[tuple[dict, int]] = []
    rejected = {"too_short": 0, "too_long": 0, "few_tool_calls": 0,
                "broken": 0, "no_assistant": 0}
    per_source: dict[str, dict] = {}

    with raw_path.open() as fh:
        for line in fh:
            rec = json.loads(line)
            src = rec.get("source", "?")
            ps = per_source.setdefault(src, {"in": 0, "kept": 0, "tokens": 0})
            ps["in"] += 1

            msgs = parse_messages(rec.get("messages"))
            tools = [as_json(t, t) for t in (rec.get("tools") or [])]
            tools = [t for t in tools if isinstance(t, dict)]
            if not any(m.get("role") == "assistant" for m in msgs):
                rejected["no_assistant"] += 1
                continue

            canon, problems = canonicalize(msgs, tools)
            calls = sum(len(m.get("tool_calls") or []) for m in canon)
            if calls < min_tool_calls:
                rejected["few_tool_calls"] += 1
                continue
            if any(p.startswith("unanswered_calls") for p in problems) and calls < 10:
                rejected["broken"] += 1
                continue

            text = message_text(canon)
            tok = est_tokens(text)
            if tok < min_tokens:
                rejected["too_short"] += 1
                continue
            if tok > max_tokens:
                rejected["too_long"] += 1
                continue

            row = {
                "id": rec.get("session_id") or fingerprint(canon)[:16],
                "source": src,
                "harness": rec.get("harness"),
                "tools": tools,
                "messages": canon,
                "meta": {"sent_at": rec.get("sent_at", ""), "tool_calls": calls,
                         "eval_tokens": tok},
            }
            kept.append((row, tok))
            ps["kept"] += 1
            ps["tokens"] += tok

    kept.sort(key=lambda kv: kv[0]["id"])
    n_hold = max(50, int(len(kept) * holdout_frac))
    holdout, train = kept[:n_hold], kept[n_hold:]

    def dump(path: Path, rows: list[tuple[dict, int]]) -> int:
        with path.open("w") as fh:
            for row, _ in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return sum(t for _, t in rows)

    t_train = dump(out_dir / "train.jsonl", train)
    t_hold = dump(out_dir / "holdout.jsonl", holdout)

    print(f"{'source':<34}{'in':>8}{'kept':>8}{'tokens':>12}")
    for src, s in sorted(per_source.items()):
        print(f"{src:<34}{s['in']:>8,}{s['kept']:>8,}{s['tokens']:>12,}")
    print(f"\nrejected: {rejected}")
    print(f"train   {len(train):,} sessions  {t_train:,} tokens ({t_train/1e6:.1f}M) → {out_dir/'train.jsonl'}")
    print(f"holdout {len(holdout):,} sessions  {t_hold:,} tokens → {out_dir/'holdout.jsonl'}")
    if t_train:
        print(f"epochs to spend a 300M-token budget: {300e6 / t_train:.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest")
    s.add_argument("--raw", default="poc/data/traces/raw")
    s.add_argument("--out", default="poc/data/traces/all.jsonl")
    s.set_defaults(func=lambda a: (ingest(Path(a.raw), Path(a.out)), 0)[1])
    s = sub.add_parser("peek")
    s.add_argument("--file", default="poc/data/traces/all.jsonl")
    s.add_argument("-n", type=int, default=3)
    s.set_defaults(func=lambda a: (peek(Path(a.file), a.n), 0)[1])

    s = sub.add_parser("normalize", help="canonicalise + select + split into train/holdout")
    s.add_argument("--file", default="poc/data/traces/all.jsonl")
    s.add_argument("--out-dir", default="poc/data/traces/clean")
    s.add_argument("--min-tool-calls", type=int, default=3)
    s.add_argument("--min-tokens", type=int, default=800)
    s.add_argument("--max-tokens", type=int, default=60000)
    s.add_argument("--holdout-frac", type=float, default=0.02)
    s.set_defaults(func=lambda a: (normalize(Path(a.file), Path(a.out_dir), a.min_tool_calls,
                                             a.min_tokens, a.max_tokens, a.holdout_frac), 0)[1])
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
