"""Robustness / ablation analyses.

Given predicted probabilities from any model and the val-split parquet, this
script produces three diagnostics:

1. Per-language log-loss and accuracy.
2. Log-loss / accuracy bucketed by combined response length.
3. Position-bias sensitivity: compare predictions on `val_split.parquet` against
   `val_split_swap.parquet` (responses A/B swapped). A position-invariant model
   should give p_a(swap) ~= p_b(original) and vice versa.

Usage:
    python eval/ablations.py --artifacts ./artifacts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.metrics import summary  # noqa: E402


LENGTH_BINS = [0, 500, 1500, 3500, 8000, 1_000_000]
LENGTH_LABELS = ["<500", "500-1500", "1500-3500", "3500-8000", ">8000"]


def per_language(val: pd.DataFrame, probs: np.ndarray, top_k: int = 8) -> dict:
    if "language" not in val.columns:
        return {}
    df = val[["language", "label"]].copy()
    df["p_b"] = probs[:, 1]
    out = {}
    langs = df["language"].value_counts().head(top_k).index.tolist()
    for lang in langs:
        sub = df[df["language"] == lang]
        p = np.stack([1 - sub["p_b"].values, sub["p_b"].values], axis=1)
        m = summary(sub["label"].to_numpy(), p)
        out[str(lang)] = m
    return out


def per_length(val: pd.DataFrame, probs: np.ndarray) -> dict:
    total_len = (
        val["response_a"].fillna("").str.len().to_numpy()
        + val["response_b"].fillna("").str.len().to_numpy()
    )
    buckets = pd.cut(total_len, bins=LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True)
    out = {}
    for b in LENGTH_LABELS:
        mask = np.asarray(buckets == b)
        if mask.sum() < 10:
            continue
        m = summary(val.loc[mask, "label"].to_numpy(), probs[mask])
        out[str(b)] = m
    return out


def position_bias(probs_orig: np.ndarray, probs_swap: np.ndarray) -> dict:
    """Lower disagreement on (p_a_orig, p_b_swap) pairs means less position bias."""
    # If swap-augmentation is faithful: p_b(swap_row) should equal p_a(orig_row)
    # up to noise, because swapping A<->B inverts the label.
    n = min(len(probs_orig), len(probs_swap))
    p_a_orig = probs_orig[:n, 0]
    p_a_swap = probs_swap[:n, 0]  # after swap, original A is now B, so p_a_swap ~= 1 - p_a_orig
    expected = 1 - p_a_orig
    mad = float(np.mean(np.abs(p_a_swap - expected)))  # mean absolute deviation
    # Agreement: does argmax agree after swap?
    argmax_orig = probs_orig[:n].argmax(axis=1)
    argmax_swap = probs_swap[:n].argmax(axis=1)
    # Consistent if argmax flips when we swap the inputs.
    consistent = float(np.mean(argmax_orig != argmax_swap))
    return {"swap_MAD": mad, "argmax_flip_rate": consistent, "n": int(n)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--models", nargs="+", default=["baseline", "teacher", "student"])
    args = parser.parse_args()

    val = pd.read_parquet(args.artifacts / "data" / "val_split.parquet").reset_index(drop=True)
    swap_path = args.artifacts / "data" / "val_split_swap.parquet"
    val_swap = pd.read_parquet(swap_path) if swap_path.exists() else None

    all_results = {}
    for name in args.models:
        prob_path = args.artifacts / name / "prob_val.npy"
        if not prob_path.exists():
            print(f"[ablation] missing {prob_path}, skip.")
            continue
        probs = np.load(prob_path)
        entry = {
            "per_language": per_language(val, probs),
            "per_length": per_length(val, probs),
        }
        swap_prob_path = args.artifacts / name / "prob_val_swap.npy"
        if swap_prob_path.exists() and val_swap is not None:
            probs_swap = np.load(swap_prob_path)
            entry["position_bias"] = position_bias(probs, probs_swap)
        all_results[name] = entry
        print(f"[ablation] {name}:")
        print(json.dumps(entry, indent=2))

    out = args.artifacts / "ablations.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[ablation] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
