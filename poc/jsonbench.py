"""Contract scorer for the JSON-out tasks: schema validity, field accuracy, exact match, McNemar.

Why this exists: the free meter is train tokens, and the only way to spend them well is
to be able to *score* what came out. Every number in the plan ("schema-validity ≥ 98%",
"beats base on the weakest task") has to come from here, not from eyeballing outputs.

Contracts are data, not code. `init-contracts` writes a template you edit:

    {"extract": {"required": {"vendor": "str", "total": "number", "date": "str"},
                 "allow_extra": false, "abstain": false},
     "classify": {"required": {"label": "enum:invoice|receipt|ticket", "confidence": "number"},
                  "allow_extra": true, "abstain": false}}

Types: str | int | number | bool | list | obj | any | enum:a|b|c

    python -m poc.jsonbench selftest
    python -m poc.jsonbench init-contracts --out data/contracts.json
    python -m poc.jsonbench score --preds runs/base/preds.jsonl --gold data/holdout.jsonl \\
                                  --contracts data/contracts.json
    python -m poc.jsonbench compare --a runs/base/preds.jsonl --b runs/tuned/preds.jsonl \\
                                    --gold data/holdout.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)

SIMPLE_TYPES = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "obj": lambda v: isinstance(v, dict),
    "any": lambda v: True,
}


# ----------------------------------------------------------------------- parsing


def extract_json(text: str) -> tuple[object | None, str]:
    """Pull the first JSON value out of a model reply. Returns (value, how)."""
    if not text or not text.strip():
        return None, "empty"
    body = text.strip()
    blocks = FENCE.findall(body)
    if blocks:
        body, how = max(blocks, key=len).strip(), "fence"
    else:
        how = "raw"
    try:
        return json.loads(body), how
    except json.JSONDecodeError:
        pass
    # Prose around the object is the most common failure: scan for the first value.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", body):
        try:
            value, _ = decoder.raw_decode(body[match.start():])
            return value, f"{how}+prose"
        except json.JSONDecodeError:
            continue
    return None, "unparseable"


def type_ok(value: object, spec: str) -> bool:
    if spec.startswith("enum:"):
        return isinstance(value, str) and value in spec[5:].split("|")
    return SIMPLE_TYPES.get(spec, lambda v: True)(value)


# --------------------------------------------------------------------- validation


def validate(obj: object, contract: dict) -> list[str]:
    """Return a list of violations; empty means the object honours the contract."""
    if not isinstance(obj, dict):
        return [f"top-level is {type(obj).__name__}, expected object"]

    violations: list[str] = []
    required = contract.get("required", {})
    optional = contract.get("optional", {})

    if contract.get("abstain") and set(obj) == {"error"} and isinstance(obj["error"], str):
        return []

    for key, spec in required.items():
        if key not in obj:
            violations.append(f"missing:{key}")
        elif not type_ok(obj[key], spec):
            violations.append(f"type:{key} expected {spec}")
    for key, spec in optional.items():
        if key in obj and not type_ok(obj[key], spec):
            violations.append(f"type:{key} expected {spec}")
    if not contract.get("allow_extra", False):
        allowed = set(required) | set(optional)
        for key in obj:
            if key not in allowed:
                violations.append(f"extra:{key}")
    return violations


def field_score(pred: object, gold: object) -> tuple[int, int]:
    """Matched leaf fields over expected leaf fields, recursive."""
    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return 0, max(1, _leaves(gold))
        ok = total = 0
        for key, value in gold.items():
            got = pred.get(key, _MISSING)
            o, t = field_score(got, value)
            ok += o
            total += t
        return ok, total
    if isinstance(gold, list):
        if not isinstance(pred, list) or len(pred) != len(gold):
            return 0, max(1, sum(_leaves(g) for g in gold))
        ok = total = 0
        for a, b in zip(pred, gold):
            o, t = field_score(a, b)
            ok += o
            total += t
        return ok, total
    return (1, 1) if pred == gold else (0, 1)


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def _leaves(value: object) -> int:
    if isinstance(value, dict):
        return sum(_leaves(v) for v in value.values()) or 1
    if isinstance(value, list):
        return sum(_leaves(v) for v in value) or 1
    return 1


# ------------------------------------------------------------------------ scoring


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def index_by_id(rows: list[dict]) -> dict[str, dict]:
    return {str(r.get("id", i)): r for i, r in enumerate(rows)}


def pred_text(row: dict) -> str:
    for key in ("output", "prediction", "response", "completion", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def gold_value(row: dict) -> object:
    value = row.get("gold", row.get("answer", row.get("target")))
    if isinstance(value, str):
        parsed, _ = extract_json(value)
        return parsed if parsed is not None else value
    return value


def score_rows(preds: list[dict], golds: list[dict], contracts: dict[str, dict]) -> dict:
    preds_by_id = index_by_id(preds)
    per_task: dict[str, dict] = {}

    for g in golds:
        gid = str(g.get("id", ""))
        task = str(g.get("task", "untagged"))
        contract = contracts.get(task, {"required": {}, "allow_extra": True})
        pred_row = preds_by_id.get(gid)
        raw = pred_text(pred_row) if pred_row else ""
        parsed, how = extract_json(raw)
        violations = validate(parsed, contract)
        gold = gold_value(g)

        if pred_row is None:
            violations = ["no_prediction"]
        ok_fields, total_fields = field_score(parsed, gold)

        bucket = per_task.setdefault(task, {
            "n": 0, "schema_ok": 0, "exact": 0, "fields_ok": 0, "fields_total": 0,
            "unparseable": 0, "prose": 0, "violations": {},
        })
        bucket["n"] += 1
        bucket["schema_ok"] += not violations
        bucket["exact"] += (parsed is not None and not violations and parsed == gold)
        bucket["fields_ok"] += ok_fields
        bucket["fields_total"] += total_fields
        bucket["unparseable"] += how in ("unparseable", "empty")
        bucket["prose"] += "prose" in how
        for v in violations:
            head = v.split(":")[0]
            bucket["violations"][head] = bucket["violations"].get(head, 0) + 1
    return per_task


def report(per_task: dict) -> int:
    print(f"{'task':<12}{'n':>6}{'schema':>9}{'exact':>8}{'fields':>9}{'unparse':>9}{'prose':>7}")
    total = {"n": 0, "schema_ok": 0, "exact": 0, "fields_ok": 0, "fields_total": 0}
    for task, b in sorted(per_task.items()):
        n = b["n"]
        print(f"{task:<12}{n:>6}{100*b['schema_ok']/n:>8.1f}%{100*b['exact']/n:>7.1f}%"
              f"{100*b['fields_ok']/max(1,b['fields_total']):>8.1f}%{b['unparseable']:>9}{b['prose']:>7}")
        for k in total:
            total[k] += b[k]
    if len(per_task) > 1:
        n = total["n"]
        print(f"{'ALL':<12}{n:>6}{100*total['schema_ok']/n:>8.1f}%{100*total['exact']/n:>7.1f}%"
              f"{100*total['fields_ok']/max(1,total['fields_total']):>8.1f}%")

    print()
    for task, b in sorted(per_task.items()):
        if b["violations"]:
            top = sorted(b["violations"].items(), key=lambda kv: -kv[1])[:4]
            print(f"  {task}: " + ", ".join(f"{k}×{v}" for k, v in top))
    worst = min((100*b["schema_ok"]/b["n"], t) for t, b in per_task.items())
    print(f"\ngate (schema ≥ 98% on every task): {'PASS' if worst[0] >= 98 else 'FAIL'}"
          f" — worst is {worst[1]} at {worst[0]:.1f}%")
    return 0 if worst[0] >= 98 else 2


# ------------------------------------------------------------------------ mcnemar


def mcnemar(a_correct: list[bool], b_correct: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on paired outcomes. Returns (b_only, a_only, p)."""
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if b and not a)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n = b_only + a_only
    if n == 0:
        return b_only, a_only, 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b_only, a_only, min(1.0, 2 * tail)


def correctness(preds: list[dict], golds: list[dict], contracts: dict) -> dict[str, bool]:
    preds_by_id = index_by_id(preds)
    out = {}
    for g in golds:
        gid = str(g.get("id", ""))
        row = preds_by_id.get(gid)
        parsed, _ = extract_json(pred_text(row) if row else "")
        task = str(g.get("task", "untagged"))
        contract = contracts.get(task, {"required": {}, "allow_extra": True})
        ok = parsed is not None and not validate(parsed, contract) and parsed == gold_value(g)
        out[gid] = ok
    return out


# ---------------------------------------------------------------------- selftest


def selftest() -> int:
    contract = {"required": {"vendor": "str", "total": "number"}, "allow_extra": False, "abstain": True}
    cases = [
        ('{"vendor": "Acme", "total": 12.5}', True, "clean object"),
        ('```json\n{"vendor": "Acme", "total": 12.5}\n```', True, "fenced"),
        ('Sure! Here you go: {"vendor": "Acme", "total": 12.5} — hope that helps.', True, "prose around it"),
        ('{"vendor": "Acme", "total": "12.5"}', False, "string instead of number"),
        ('{"vendor": "Acme"}', False, "missing field"),
        ('{"vendor": "Acme", "total": 12.5, "note": "hi"}', False, "extra field"),
        ('{"error": "unreadable document"}', True, "abstention"),
        ("no json here at all", False, "garbage"),
        ("", False, "empty"),
    ]
    failures = 0
    for text, should_pass, label in cases:
        parsed, how = extract_json(text)
        ok = parsed is not None and not validate(parsed, contract)
        status = "ok " if ok == should_pass else "FAIL"
        failures += ok != should_pass
        print(f"  {status} {label:<28} parse={how:<12} schema_valid={ok}")
        del how

    ok_fields, total = field_score({"a": 1, "b": {"c": 2, "d": 3}}, {"a": 1, "b": {"c": 9, "d": 3}})
    good = (ok_fields, total) == (2, 3)
    failures += not good
    print(f"  {'ok ' if good else 'FAIL'} field_score nested           {ok_fields}/{total} (expect 2/3)")

    # Independently checkable values: exact two-sided binomial on discordant pairs.
    # 10 only-B vs 1 only-A (n=11, k=1) → 2*(1+11)/2048 = 0.0117 (our real run's numbers).
    # 7 vs 3 (n=10, k=3) → 2*(1+10+45+120)/1024 = 0.3438.
    checks = [
        (mcnemar([False]*10 + [True], [True]*10 + [False])[2], 0.0117, "10 vs 1"),
        (mcnemar([False]*7 + [True]*3, [True]*7 + [False]*3)[2], 0.3438, "7 vs 3"),
        (mcnemar([True]*5, [True]*5)[2], 1.0, "no discordance"),
    ]
    for p, expect, label in checks:
        good_p = abs(p - expect) < 0.001
        failures += not good_p
        print(f"  {'ok ' if good_p else 'FAIL'} mcnemar {label:<20} p={p:.4f} (expect {expect:.4f})")

    print(f"\nselftest: {'PASS' if failures == 0 else f'{failures} FAILURES'}")
    return 0 if failures == 0 else 1


# --------------------------------------------------------------------------- cli


TEMPLATE = {
    "extract": {"required": {"vendor": "str", "total": "number", "date": "str"},
                "allow_extra": False, "abstain": True},
    "classify": {"required": {"label": "enum:invoice|receipt|ticket|other", "confidence": "number"},
                 "allow_extra": True, "abstain": True},
    "sql": {"required": {"sql": "str"}, "allow_extra": False, "abstain": True},
    "toolcall": {"required": {"name": "str", "arguments": "obj"}, "allow_extra": False, "abstain": True},
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="prove the scorer works before trusting a number").set_defaults(func=lambda a: selftest())

    s = sub.add_parser("init-contracts", help="write an editable contracts template")
    s.add_argument("--out", default="poc/data/contracts.json")
    def _init(a):
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(TEMPLATE, indent=2) + "\n")
        print(f"wrote {a.out} — edit the field names and enums to match your tasks")
        return 0
    s.set_defaults(func=_init)

    s = sub.add_parser("score", help="per-task schema validity, exact match, field accuracy")
    s.add_argument("--preds", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--contracts", required=True)
    def _score(a):
        contracts = json.loads(Path(a.contracts).read_text())
        return report(score_rows(load_jsonl(a.preds), load_jsonl(a.gold), contracts))
    s.set_defaults(func=_score)

    s = sub.add_parser("compare", help="paired McNemar between two runs on the same holdout")
    s.add_argument("--a", required=True, help="baseline predictions (e.g. base model)")
    s.add_argument("--b", required=True, help="candidate predictions (e.g. tuned model)")
    s.add_argument("--gold", required=True)
    s.add_argument("--contracts", required=True)
    def _compare(a):
        contracts = json.loads(Path(a.contracts).read_text())
        golds = load_jsonl(a.gold)
        ca = correctness(load_jsonl(a.a), golds, contracts)
        cb = correctness(load_jsonl(a.b), golds, contracts)
        ids = [i for i in ca if i in cb]
        a_only, b_only, p = mcnemar([ca[i] for i in ids], [cb[i] for i in ids])[1], mcnemar([ca[i] for i in ids], [cb[i] for i in ids])[0], mcnemar([ca[i] for i in ids], [cb[i] for i in ids])[2]
        base = sum(ca[i] for i in ids)
        cand = sum(cb[i] for i in ids)
        print(f"n={len(ids)}  baseline {base}/{len(ids)} ({100*base/len(ids):.1f}%)  "
              f"candidate {cand}/{len(ids)} ({100*cand/len(ids):.1f}%)")
        print(f"discordant: candidate-only {b_only}, baseline-only {a_only}  exact McNemar p={p:.4f}")
        print("verdict: " + ("real effect" if p < 0.05 else "not distinguishable from noise at this n"))
        return 0
    s.set_defaults(func=_compare)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
