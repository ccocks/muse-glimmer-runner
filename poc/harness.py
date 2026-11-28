"""Execution-based pass@1 harness for HumanEval-style problems.

Nothing here trusts text similarity: a completion counts as correct only if the
generated program, run in a fresh subprocess against the problem's own unit
tests, exits 0.

Self-check the harness before trusting any score:

    python -m poc.harness --verify poc/data/humaneval.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
# Chat-template residue that leaks into parsed completions, e.g. ` to=self<|message|>`.
SPECIAL = re.compile(r"to=[A-Za-z_]+<\|message\|>|<\|[^|<>]{0,40}\|>")


def clean_text(text: str) -> str:
    """Remove chat-template special tokens before the text is evaluated as code."""
    return SPECIAL.sub("", text or "")


def strip_fences(text: str) -> str:
    """Return the code a model wrapped in markdown fences, or the text unchanged."""
    text = clean_text(text)
    blocks = FENCE.findall(text)
    if blocks:
        return max(blocks, key=len).strip("\n")
    stripped = text.strip()
    if stripped.startswith("```"):
        body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        return body.replace("```", "").rstrip()
    return text


def normalize_indent(prompt: str, completion: str) -> str:
    """Re-indent a dedented function body so it fits the prompt's block.

    HumanEval prompts end inside the function body, so a completion that arrives
    at column 0 is an IndentationError rather than a wrong answer. This repairs
    that mechanically, and is applied identically to every model being compared.
    A completion that defines its own top-level function is left alone.
    """
    code = strip_fences(completion)
    if not code.strip():
        return code
    first = next((line for line in code.splitlines() if line.strip()), "")
    if first.startswith((" ", "\t")):
        return code
    if first.lstrip().startswith(("def ", "class ", "@", "import ", "from ", "#")):
        return code
    tail = prompt.rstrip("\n").splitlines()
    if tail and tail[-1].startswith(("    ", "\t")):
        return "\n".join(("    " + line) if line.strip() else line for line in code.splitlines())
    return code


def build_program(problem: dict, completion: str) -> str:
    """Prompt + completion + the problem's tests + the check(...) call."""
    body = strip_fences(completion)
    return (
        problem["prompt"]
        + body
        + "\n\n"
        + problem["test"]
        + f"\n\ncheck({problem['entry_point']})\n"
    )


def run_program(program: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Run one generated program; pass only on a clean exit."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "solution.py"
        path.write_text(program)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=d,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode != 0:
            lines = [line for line in (proc.stderr or "").strip().splitlines() if line.strip()]
            return False, (lines[-1] if lines else f"exit {proc.returncode}")[:200]
        return True, ""


def score_completion(
    problem: dict, completion: str, timeout: float = 10.0, normalize_indent_flag: bool = False
) -> tuple[bool, str]:
    body = normalize_indent(problem["prompt"], completion) if normalize_indent_flag else completion
    return run_program(build_program(problem, body), timeout)


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize(label: str, results: list[dict]) -> dict:
    n = len(results)
    passed = sum(1 for r in results if r["passed"])
    reasons: dict[str, int] = {}
    for r in results:
        if not r["passed"]:
            key = (r.get("error") or "unknown").split(":")[0][:60]
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "label": label,
        "n": n,
        "passed": passed,
        "pass@1": round(passed / n, 4) if n else 0.0,
        "top_failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:5]),
    }


def cmd_verify(args: argparse.Namespace) -> int:
    """Run the canonical solutions: the harness must score them 100%."""
    problems = load_jsonl(args.verify)
    if args.limit:
        problems = problems[: args.limit]
    results = []
    for p in problems:
        ok, err = score_completion(p, p["canonical_solution"])
        results.append({"task_id": p["task_id"], "passed": ok, "error": err})
        if not ok:
            print(f"FAIL {p['task_id']}: {err}", flush=True)
    print(json.dumps(summarize("canonical", results), indent=2))
    return 0 if all(r["passed"] for r in results) else 1


def cmd_score(args: argparse.Namespace) -> int:
    problems = {p["task_id"]: p for p in load_jsonl(args.problems)}
    preds = load_jsonl(args.score)
    results = []
    for pred in preds:
        problem = problems[pred["task_id"]]
        ok, err = score_completion(
            problem, pred["completion"], timeout=args.timeout, normalize_indent_flag=args.normalize_indent
        )
        results.append({"task_id": pred["task_id"], "passed": ok, "error": err})
    summary = summarize(args.label, results)
    print(json.dumps(summary, indent=2))
    if args.save:
        Path(args.save).write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", help="HumanEval jsonl: score canonical solutions (expect 100%%)")
    ap.add_argument("--score", help="predictions jsonl with task_id + completion")
    ap.add_argument("--problems", default="poc/data/humaneval.jsonl")
    ap.add_argument("--label", default="model")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--normalize-indent", action="store_true", help="repair dedented bodies before scoring")
    ap.add_argument("--save")
    args = ap.parse_args()
    if args.verify:
        return cmd_verify(args)
    if args.score:
        return cmd_score(args)
    ap.error("pass --verify or --score")


if __name__ == "__main__":
    raise SystemExit(main())
