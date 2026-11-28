"""Build fork D: the execution-verified arm.

Sources (all 2026, all verifier-backed rather than "model said so"):
  * SII-Enigma/Davinci-ToolData  — tool trajectories checked against executable
    environment state; the 30B tool-use result in the Davinci paper came from this.
  * TIGER-Lab/SWE-Next-SFT-Trajectories — SWE tasks built from merged PRs with a
    strict test-improvement / no-regression gate.
  * ai-and/termgrade-trajectories — per-test pytest verdicts; keep reward == 1.0.

Output is our SFT schema, 16k-capped:
  {"messages": [...], "tools": [{type:function, function:{name,description,parameters}}]}
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

RAW = Path("poc/data/raw")
OUT = Path("poc/data/traces/clean")
MAX_TOK = 16384
MAX_MSGS = 120
BUDGET = int(os.environ.get("FORK_D_TOKENS", "4200000"))

# termgrade is deliberately not trained on: its trajectories speak a bespoke
# terminal-JSON protocol that a tool-calling model cannot reproduce at inference.
# It stays as an eval set.
MIX = {"davinci": 0.55, "swenext": 0.45}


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
        params = fn.get("parameters")
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except Exception:
                params = None
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        out.append({"type": "function", "function": {
            "name": name,
            "description": fn.get("description") or f"Call the {name} tool.",
            "parameters": params,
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


def est_tokens(row):
    return sum(len(json.dumps(m)) for m in row["messages"]) // 4 + \
        sum(len(json.dumps(t)) for t in row.get("tools") or []) // 4


def dedupe_key(row):
    first_user = next((m.get("content") or "" for m in row["messages"] if m.get("role") == "user"), "")
    return hashlib.sha256(str(first_user)[:2000].encode()).hexdigest()[:16]


def convert_davinci(rec):
    """Davinci has no call ids: tool results bind to calls positionally."""
    msgs, pending, calls = [], [], 0
    for m in rec.get("messages") or []:
        role, content = m.get("role"), m.get("content") or ""
        tcs = m.get("tool_calls") or []
        if role == "assistant" and tcs:
            out = []
            for i, tc in enumerate(tcs):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                name = fn.get("name")
                if not name:
                    continue
                cid = tc.get("id") or f"call_{len(msgs)}_{i}"
                pending.append(cid)
                out.append({"id": cid, "type": "function",
                            "function": {"name": name, "arguments": norm_args(fn.get("arguments"))}})
            if not out:
                continue
            calls += len(out)
            msgs.append({"role": "assistant", "content": content, "tool_calls": out})
        elif role == "tool":
            cid = m.get("tool_call_id")
            if cid in pending:
                pending.remove(cid)
            elif pending:
                cid = pending.pop(0)
            else:
                continue  # result with no call: would break the renderer
            msgs.append({"role": "tool", "tool_call_id": cid, "content": content})
        elif role in ("system", "user", "assistant"):
            msgs.append({"role": role, "content": content})
    if calls == 0:
        return None
    if pending:  # trailing unanswered calls (usually a truncated tail)
        last = msgs[-1]
        if last.get("tool_calls"):
            msgs.pop()
    if not any(m["role"] == "assistant" and not m.get("tool_calls") for m in msgs[-6:]):
        return None  # never produced a final answer
    return {"messages": msgs, "tools": ensure_tools(rec.get("tools"))}


FUNC_RE = __import__("re").compile(r"<function=(\w+)>(.*?)</function>", __import__("re").S)
PARAM_RE = __import__("re").compile(r"<parameter=(\w+)>(.*?)</parameter>", __import__("re").S)


def parse_tool_calls(content: str):
    """SWE-Next stores calls as '<function=name><parameter=k>v</parameter></function>'.

    Rewriting them as real tool_calls is the whole point: a model trained on the
    XML text could never invoke a tool through the OpenAI tool-call interface.
    """
    calls = []
    for name, body in FUNC_RE.findall(content or ""):
        args = {k: v.strip() for k, v in PARAM_RE.findall(body)}
        calls.append((name, args))
    return calls


def tool_schema(seen_params: dict) -> list:
    out = []
    for name, params in seen_params.items():
        out.append({"type": "function", "function": {
            "name": name,
            "description": f"Run the {name} action in the repository sandbox.",
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in sorted(params)},
                "required": sorted(params),
            },
        }})
    return out


def convert_swe_next(rec, seen_params: dict):
    msgs, pending = [], []
    for m in rec.get("messages") or []:
        role, content = m.get("role"), m.get("content") or ""
        if role == "assistant":
            calls = parse_tool_calls(content)
            prose = FUNC_RE.sub("", content).strip()
            if not calls:
                msgs.append({"role": "assistant", "content": content})
                continue
            tcs = []
            pending = []
            for i, (name, args) in enumerate(calls):
                seen_params.setdefault(name, set()).update(args)
                cid = f"call_{len(msgs)}_{i}"
                pending.append(cid)
                tcs.append({"id": cid, "type": "function",
                            "function": {"name": name,
                                         "arguments": json.dumps(args, ensure_ascii=False)}})
            msgs.append({"role": "assistant", "content": prose, "tool_calls": tcs})
        elif role == "tool":
            if not pending:
                continue
            cid = pending.pop(0)
            body = content
            # strip the harness's own echo of the call, keep the observation
            for prefix in ("Execution output of [",):
                if body.startswith(prefix) and "]:" in body:
                    body = body.split("]:", 1)[1].lstrip("\n")
            msgs.append({"role": "tool", "tool_call_id": cid, "content": body})
        elif role in ("system", "user"):
            if role == "system" and msgs and msgs[0]["role"] == "system":
                continue
            msgs.append({"role": role, "content": content})
    if pending:  # the trajectory ended on a call with no reply (e.g. `finish`)
        if msgs and msgs[-1].get("tool_calls"):
            msgs.pop()
        pending.clear()
        while msgs and msgs[-1]["role"] == "tool":
            msgs.pop()
    if not any(m.get("tool_calls") for m in msgs):
        return None
    return {"messages": msgs}


def take(path, conv, budget, seen, rows, min_tok=150, **kw):
    tok = 0
    if Path(path).suffix == ".parquet":
        import pyarrow.parquet as pq
        recs = (r for batch in pq.ParquetFile(path).iter_batches(batch_size=64)
                for r in batch.to_pylist())
    else:
        def _gen():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        try:
                            yield json.loads(line)
                        except Exception:
                            continue
        recs = _gen()
    for rec in recs:
        if tok >= budget:
            break
        row = conv(rec, **kw)
        if isinstance(row, dict) and "tools" not in row:
            row = {**row, "tools": []}  # filled in by the caller once schemas are known
        if not row or len(row["messages"]) > MAX_MSGS:
            continue
        t = est_tokens(row)
        if t > MAX_TOK or t < min_tok:
            continue
        k = dedupe_key(row)
        if k in seen:
            continue
        seen.add(k)
        rows.append(row)
        tok += t
    return tok


def main():
    rows, seen, got = [], set(), {}
    got["davinci"] = take(RAW / "davinci/open.jsonl", convert_davinci,
                          int(BUDGET * MIX["davinci"]), seen, rows)
    print(f"davinci   rows={len(rows)} tok={got['davinci']:,}", flush=True)
    swe_rows = []
    params: dict = {}
    got["swenext"] = take(RAW / "swenext/swe_next.jsonl", convert_swe_next,
                          int(BUDGET * MIX["swenext"]), seen, swe_rows,
                          min_tok=600, seen_params=params)
    schemas = tool_schema(params)
    for r in swe_rows:
        r["tools"] = schemas
    rows.extend(swe_rows)
    print(f"swenext   rows={len(rows)} tok={got['swenext']:,} tools={[s['function']['name'] for s in schemas]}",
          flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "fork_d_16k.jsonl"
    with dest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(got.values())
    print(f"\nwrote {dest} rows={len(rows)} est_tokens={total:,} ({total/1e6:.2f}M)")
    for k, v in got.items():
        print(f"  {k:14s} {v:>10,}")


if __name__ == "__main__":
    main()
