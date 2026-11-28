"""Merge LoRA adapters (task vectors) with linear soup, TIES, or DARE.

The frankenmerge family assumes you hold the weights. Fireworks will not hand
out an adapter to an API key (403: `firectl signin` or the console only), so
this module is the merge half of the pipeline, ready to run the moment the
download gate is cleared:

    firectl signin && firectl model download <model> ./ckpt_a/
    python -m poc.merge --method ties --out merged/ ./ckpt_a/ ./ckpt_b/

Math notes, because the marketing around merging is looser than the papers:
  * LoRA deltas are already low-rank task vectors; merging them is roughly the
    "task arithmetic" regime, not the "average whole models" regime.
  * TIES (Yadav et al. 2023): trim the smallest-magnitude deltas, elect one sign
    per parameter, average only the agreeing entries.
  * DARE (Yu et al. 2024): randomly drop deltas and rescale by 1/(1-p) so the
    expectation is preserved.
  * Souper-Model (2026) reports TIES/DARE can *collapse* exact-instruction
    behaviour (tool use, long context). Treat any merge as a hypothesis to be
    measured, never as a free win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METHODS = ("soup", "linear", "ties", "dare")


def _as_arrays(shard: dict) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in shard.items()}


def check_compatible(shards: list[dict[str, np.ndarray]]) -> None:
    """Every adapter must carry the same keys with the same shapes."""
    if not shards:
        raise ValueError("no shards to merge")
    keys = set(shards[0])
    for i, shard in enumerate(shards[1:], 1):
        if set(shard) != keys:
            missing = sorted(keys ^ set(shard))[:5]
            raise ValueError(f"shard {i} key mismatch (e.g. {missing})")
        for k in keys:
            if shard[k].shape != shards[0][k].shape:
                raise ValueError(f"shard {i} shape mismatch at {k}: {shard[k].shape} vs {shards[0][k].shape}")


def linear_merge(shards: list[dict[str, np.ndarray]], weights: list[float] | None = None) -> dict[str, np.ndarray]:
    """Weighted elementwise average of every shard."""
    check_compatible(shards)
    w = np.asarray(weights if weights is not None else [1.0] * len(shards), dtype=np.float64)
    if len(w) != len(shards):
        raise ValueError("weights must match the number of shards")
    if np.allclose(w.sum(), 0):
        raise ValueError("weights sum to zero")
    w = w / w.sum()
    return {
        k: sum(float(wi) * shard[k] for wi, shard in zip(w, shards)).astype(np.float32)
        for k in shards[0]
    }


def ties_merge(
    shards: list[dict[str, np.ndarray]],
    weights: list[float] | None = None,
    trim: float = 0.2,
) -> dict[str, np.ndarray]:
    """Trim small deltas, elect one sign per element, average the agreeing entries."""
    check_compatible(shards)
    if not 0.0 <= trim < 1.0:
        raise ValueError("trim must be in [0, 1)")
    w = np.asarray(weights if weights is not None else [1.0] * len(shards), dtype=np.float64)
    w = w / w.sum()

    out: dict[str, np.ndarray] = {}
    for k, ref in shards[0].items():
        stack = np.stack([s[k] for s in shards], axis=0)
        if trim > 0:
            flat = np.abs(stack).ravel()
            keep_n = max(1, int(np.ceil((1.0 - trim) * flat.size)))
            thresh = np.partition(flat, -keep_n)[-keep_n] if keep_n < flat.size else 0.0
            trimmed = np.where(np.abs(stack) >= thresh, stack, 0.0)
        else:
            trimmed = stack
        elected = np.sign(np.tensordot(w, trimmed, axes=(0, 0)))
        agree = (np.sign(trimmed) == elected[None, ...]) & (trimmed != 0)
        denom = np.maximum(agree.sum(axis=0), 1)
        merged = (trimmed * agree).sum(axis=0) / denom
        out[k] = merged.astype(np.float32)
    return out


def dare_merge(
    shards: list[dict[str, np.ndarray]],
    weights: list[float] | None = None,
    drop: float = 0.9,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Randomly drop delta entries with probability ``drop`` and rescale by 1/(1-drop)."""
    check_compatible(shards)
    if not 0.0 <= drop < 1.0:
        raise ValueError("drop must be in [0, 1)")
    rng = np.random.default_rng(seed)
    scale = 1.0 / (1.0 - drop)
    sparsified = []
    for shard in shards:
        masked = {}
        for k, arr in shard.items():
            keep = rng.random(arr.shape) >= drop
            masked[k] = np.where(keep, arr * scale, 0.0)
        sparsified.append(masked)
    return linear_merge(sparsified, weights)


def merge(shards: list[dict[str, np.ndarray]], method: str = "ties", **kwargs) -> dict[str, np.ndarray]:
    if method == "soup":
        return linear_merge(shards)
    if method == "linear":
        return linear_merge(shards, kwargs.get("weights"))
    if method == "ties":
        return ties_merge(shards, kwargs.get("weights"), trim=kwargs.get("trim", 0.2))
    if method == "dare":
        return dare_merge(
            shards,
            kwargs.get("weights"),
            drop=kwargs.get("drop", 0.9),
            seed=kwargs.get("seed", 0),
        )
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def load_adapter_dir(path: str | Path) -> dict[str, np.ndarray]:
    """Load every *.safetensors in a downloaded adapter directory."""
    from safetensors.numpy import load_file

    shard: dict[str, np.ndarray] = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        shard.update({k: v for k, v in load_file(str(f)).items()})
    if not shard:
        raise ValueError(f"no .safetensors files in {path}")
    return shard


def save_adapter_dir(shard: dict[str, np.ndarray], path: str | Path) -> Path:
    from safetensors.numpy import save_file

    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    save_file(shard, str(out / "adapter_model.safetensors"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapters", nargs="+", help="downloaded adapter directories")
    ap.add_argument("--method", choices=METHODS, default="ties")
    ap.add_argument("--trim", type=float, default=0.2)
    ap.add_argument("--drop", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", help="comma-separated per-adapter weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    shards = [_as_arrays(load_adapter_dir(p)) for p in args.adapters]
    weights = [float(x) for x in args.weights.split(",")] if args.weights else None
    merged = merge(shards, args.method, weights=weights, trim=args.trim, drop=args.drop, seed=args.seed)
    out = save_adapter_dir(merged, args.out)

    report = {
        "method": args.method,
        "adapters": args.adapters,
        "weights": weights,
        "tensors": len(merged),
        "params": int(sum(a.size for a in merged.values())),
        "out": str(out),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
