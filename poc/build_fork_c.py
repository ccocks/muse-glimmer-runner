"""Build fork C: ToolMind graph-synth + Nemotron OpenCode bash_only, in our SFT schema.

Our schema per row: {"messages": [...], "tools": [{type:function, function:{name,description,parameters}}]}
- assistant tool calls become {"role":"assistant","content":..., "tool_calls":[{"id","type":"function","function":{"name","arguments": "<json string>"}}]}
- tool results become {"role":"tool","tool_call_id": ..., "content": ...}
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

RAW = Path("poc/data/raw")
OUT = Path("poc/data/traces/clean")
TOKEN_BUDGET = int(os.environ.get("FORK_C_TOKENS", "4200000"))
MAX_TOK = 16384
MAX_MSGS = 80


def ensure_tools(tools):
    out, seen = [], set()
    for t in tools or []:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except Exception:
                continue
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name or name in seen:
            continue
        seen.add(name)
        out.append({"type": "function", "function": {
            "name": name,
            "description": fn.get("description") or f"Call the {name} tool.",
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }})
    return out


def norm_args(a):
    if isinstance(a, str):
        try:
            json.loads(a)
            return a
        except Exception:
            return json.dumps({})
    if isinstance(a, dict):
        return json.dumps(a, ensure_ascii=False)
    return json.dumps({})


def convert_toolmind(rec):
    """ToolMind: {"conversations": [...], "tools": [...]}, arguments as dict."""
    conv = rec.get("conversations") or []
    tools = ensure_tools(rec.get("tools"))
    msgs, pending = [], {}
    calls = results = 0
    for m in conv:
        role, content = m.get("role"), m.get("content") or ""
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for i, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function", tc)
                cid = tc.get("id") or f"call_{len(msgs)}_{i}"
                pending[cid] = fn.get("name")
                tcs.append({"id": cid, "type": "function",
                            "function": {"name": fn.get("name"), "arguments": norm_args(fn.get("arguments"))}})
            calls += len(tcs)
            msgs.append({"role": "assistant", "content": content, "tool_calls": tcs})
        elif role == "tool":
            calls_id = m.get("tool_call_id") or (list(pending)[0] if pending else None)
            if not calls_id:
                continue
            pending.pop(calls_id, None)
            results += 1
            msgs.append({"role": "tool", "tool_call_id": calls_id, "content": content})
        elif role in ("system", "user", "assistant"):
            msgs.append({"role": role, "content": content})
    if calls == 0 or results == 0 or pending:
        return None
    return {"messages": msgs, "tools": tools}


def convert_opencode(rec):
    """Nemotron OpenCode: already messages+tools, just sanitize."""
    msgs = rec.get("messages") or []
    tools = ensure_tools(rec.get("tools"))
    calls = 0
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.setdefault("function", {})
            fn["arguments"] = norm_args(fn.get("arguments"))
            tc.setdefault("id", f"call_{calls}")
            tc["type"] = "function"
            calls += 1
    if calls == 0:
        return None
    return {"messages": msgs, "tools": tools}


def est_tokens(row):
    return sum(len(json.dumps(m)) for m in row["messages"]) // 4


def dedupe_key(row):
    first_user = next((m["content"] for m in row["messages"] if m.get("role") == "user"), "")
    return hashlib.sha256(str(first_user).encode()).hexdigest()[:16]


def main():
    budget = TOKEN_BUDGET
    seen, rows = set(), []
    stats = {"toolmind": 76, "opencode": 24}

    # 1) ToolMind graph synth (76% of tokens)
    tm_path = RAW / "ToolMind/graph_syn_datasets/graphsyn.jsonl"
    tm_budget = int(budget * 0.76)
    tm_tok = 0
    with tm_path.open() as f:
        for line in f:
            if tm_tok >= tm_budget:
                break
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            row = convert_toolmind(rec)
            if not row or len(row["messages"]) > MAX_MSGS:
                continue
            t = est_tokens(row)
            if t > MAX_TOK or t < 200:
                continue
            k = dedupe_key(row)
            if k in seen:
                continue
            seen.add(k)
            rows.append(row)
            tm_tok += t
    print(f"toolmind rows={sum(1 for r in rows)} tok={tm_tok}", flush=True)

    # 2) OpenCode bash_only via range reads (don't need the whole 6.9 GB)
    oc_budget = budget - tm_tok
    oc_tok = 0
    url = "https://huggingface.co/datasets/nvidia/Nemotron-SFT-OpenCode-v1/resolve/main/bash_only_tool/data.jsonl"
    key = os.environ.get("HF_TOKEN", "")
    chunk = 96 * 1024 * 1024
    for start in range(0, 6_900_000_000, chunk):
        if oc_tok >= oc_budget:
            break
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}",
                                                  "Range": f"bytes={start}-{start + chunk - 1}"})
        try:
            blob = urllib.request.urlopen(req, timeout=180).read()
        except Exception as e:
            print("range ERR", start, type(e).__name__, flush=True)
            break
        lines = blob.decode("utf-8", "replace").split("\n")[1 if start else 0:-1]
        for line in lines:
            if oc_tok >= oc_budget:
                break
            try:
                rec = json.loads(line)
            except Exception:
                continue
            row = convert_opencode(rec)
            if not row or len(row["messages"]) > MAX_MSGS:
                continue
            t = est_tokens(row)
            if t > MAX_TOK or t < 200:
                continue
            k = dedupe_key(row)
            if k in seen:
                continue
            seen.add(k)
            rows.append(row)
            oc_tok += t
        print(f"  opencode at {start/1e9:.1f}GB rows={len(rows)} tok={tm_tok+oc_tok}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "fork_c_16k.jsonl"
    with dest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = tm_tok + oc_tok
    print(f"\nwrote {dest} rows={len(rows)} est_tokens={total:,} ({total/1e6:.2f}M)")


if __name__ == "__main__":
    main()
