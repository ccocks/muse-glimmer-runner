"""Advanced-only corpus from `nvidia/Nemotron-SFT-OpenCode-v1`.

The dataset grades every conversation `beginner` / `intermediate` / `advanced`
and puts the grade on the row. This builder keeps **only the advanced rows**:
the long, multi-step ones, so a slot spends its hours on difficulty rather than
volume. (The full corpus is 459K conversations / ~30 GB, so streaming all of it
would cost more than the training itself.)

Six JSONL subsets, read as an HTTP byte-range prefix of each. A prefix is
deterministic — the same bytes give the same corpus on every run — and ~90 MB
per subset (~540 MB total) is enough for a full ~110M-token job. Reading stops
as soon as the token cap is hit.

Shape: rows are OpenCode chats. Tool results are lists of `tool-result` blocks
and tool schemas use `inputSchema.jsonSchema`, so both are normalised to the
OpenAI `messages` + `tools` shape this trainer consumes. Tool output is clipped
to 6k chars so one giant `bash` dump cannot eat a whole 20k-token context, and
each trajectory is exploded into per-turn rows (context <= 20k, leaving room
for twelve tool schemas inside the 24,576 sequence).

    python -m poc.opencode_adv            # build `oc_adv` (usually via wave_data)
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

from poc.build_new import complete, est_tokens, fix_ids, text_only
from poc.build_wave3 import balance

REPO = "nvidia/Nemotron-SFT-OpenCode-v1"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
SPLITS = (
    "general",
    "bash_only_tool",
    "bash_only_tool_skills",
    "question_tool",
    "agent_skills",
    "agent_skills_question_tool",
)
DEST = Path("poc/data/traces/clean")

PER_SPLIT_MB = 90          # ~540 MB read; the token cap normally stops sooner
TOKEN_CAP = 110_000_000    # ~6 h at the measured ~5k tok/s, ~1,400 steps
MAX_TOK = 20_000           # 24,576 seq minus ~4.5k for the 12 tool schemas
TOOL_CHARS = 6_000

# Per-subset rows kept, for the build log.
_KEPT: dict[str, int] = {}


def _clip(s: str, n: int = TOOL_CHARS) -> str:
    if len(s) <= n:
        return s
    return s[: n - 800] + "\n…[truncated]…\n" + s[-800:]


def _block_text(content) -> str:
    """Flatten OpenCode tool-result blocks into plain text."""
    parts = []
    for b in content if isinstance(content, list) else [content]:
        if isinstance(b, dict):
            out = b.get("output")
            value = out.get("value") if isinstance(out, dict) else out
            if value is None:
                value = b.get("content") or b.get("text") or ""
            parts.append(str(value))
        else:
            parts.append(str(b))
    return "\n".join(parts)


def _tools(raw) -> list[dict]:
    out = []
    for t in raw or []:
        if not isinstance(t, dict):
            continue
        name = t.get("id") or (t.get("function") or {}).get("name")
        schema = ((t.get("inputSchema") or {}).get("jsonSchema")
                  or (t.get("function") or {}).get("parameters"))
        if not name or not isinstance(schema, dict):
            continue
        out.append({"type": "function", "function": {
            "name": name,
            "description": t.get("description") or "",
            "parameters": schema}})
    return out


def _messages(raw) -> list[dict]:
    out = []
    for m in raw or []:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = _block_text(content)
        content = "" if content is None else str(content)
        if role == "tool":
            out.append({"role": "tool",
                        "tool_call_id": m.get("tool_call_id") or "",
                        "content": _clip(content)})
            continue
        mm = {"role": role, "content": content}
        calls = m.get("tool_calls") or []
        if role == "assistant" and calls:
            mm["tool_calls"] = [{
                "id": c.get("id") or f"call_{i}",
                "type": "function",
                "function": {
                    "name": (c.get("function") or {}).get("name", ""),
                    "arguments": ((c.get("function") or {}).get("arguments")
                                  if isinstance((c.get("function") or {}).get("arguments"), str)
                                  else json.dumps((c.get("function") or {}).get("arguments") or {})),
                }} for i, c in enumerate(calls)]
        out.append(mm)
    return out


def _args_ok(msgs: list[dict]) -> bool:
    """The trainer (and preflight) rejects a corpus where any arguments are not JSON.

    A handful of model-generated calls carry truncated arguments. Dropping the
    conversation is cheaper than teaching a tool call the trainer cannot parse.
    """
    for m in msgs:
        for c in m.get("tool_calls") or []:
            a = (c.get("function") or {}).get("arguments")
            if isinstance(a, str):
                try:
                    json.loads(a)
                except Exception:
                    return False
    return True


def _stream(split: str, nbytes: int):
    """Yield rows from the prefix of one subset's JSONL, skipping a partial tail."""
    url = f"{BASE}{split}/data.jsonl"
    req = urllib.request.Request(url, headers={
        "Range": f"bytes=0-{nbytes - 1}", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=180) as r:
        for line in r:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _explode(msgs: list[dict], tools: list[dict], seen: set, out: list[dict]) -> None:
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        ctx = msgs[: i + 1]
        if i < 3 or not text_only(ctx) or not complete(ctx) or est_tokens(ctx) > MAX_TOK:
            continue
        h = hashlib.sha1((str(ctx[1].get("content"))[:200]
                          + str(ctx[-1].get("content"))[:300]
                          + str(ctx[-1].get("tool_calls"))[:300]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"messages": ctx, "tools": tools})


def build(name: str = "oc_adv") -> Path:
    out_path = DEST / f"{name}.jsonl"
    tmp = out_path.with_suffix(".jsonl.tmp")
    DEST.mkdir(parents=True, exist_ok=True)

    per_split = int(os.environ.get("OC_ADV_MB", PER_SPLIT_MB)) * 1024 * 1024
    cap = int(os.environ.get("OC_ADV_TOK", TOKEN_CAP))

    seen: set = set()
    toks = rows = convs = 0
    skipped = 0
    with tmp.open("w") as fh:
        for split in SPLITS:
            if toks >= cap:
                break
            kept = 0
            # Every subset gets a share, so the skills and question variants are
            # not crowded out by whichever subset happens to stream first.
            limit = min(cap, toks + max(1, cap // len(SPLITS)))
            try:
                stream = _stream(split, per_split)
                for rec in stream:
                    if rec.get("complexity_level") != "advanced":
                        continue
                    convs += 1
                    msgs = fix_ids(balance(_messages(rec.get("messages"))))
                    if msgs is None or not _args_ok(msgs):
                        skipped += 1
                        continue
                    batch: list[dict] = []
                    _explode(msgs, _tools(rec.get("tools")), seen, batch)
                    for row in batch:
                        t = est_tokens(row["messages"])
                        if toks + t > limit:
                            break
                        fh.write(json.dumps(row) + "\n")
                        toks += t
                        rows += 1
                        kept += 1
                    if toks >= limit:
                        break
            except Exception as e:  # noqa: BLE001 - one dead subset must not lose the corpus
                print(f"  {split}: skipped ({e})", flush=True)
                continue
            _KEPT[split] = kept
            print(f"  {split}: +{kept} rows (advanced so far: {convs})", flush=True)

    if rows == 0:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"{name}: no advanced rows found")
    tmp.replace(out_path)
    print(f"{name}: {rows} rows from {convs} advanced conversations "
          f"({skipped} rejected by id balance), ~{toks / 1e6:.0f}M tokens", flush=True)
    return out_path


def main() -> int:
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
