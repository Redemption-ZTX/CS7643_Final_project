"""Aggregate final metrics across baseline / teacher / student.

Expects this layout after running the full pipeline:

    artifacts/
        data/val_split.parquet           (contains 'label')
        baseline/prob_val.npy
        teacher/prob_val.npy
        student/prob_val.npy

Usage:
    python eval/evaluate.py --artifacts ./artifacts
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args()

    val = pd.read_parquet(args.artifacts / "data" / "val_split.parquet")
    y = val["label"].to_numpy()

    results = {}
    for name in ("baseline", "teacher", "student"):
        p_path = args.artifacts / name / "prob_val.npy"
        if not p_path.exists():
            print(f"[eval] missing {p_path}; skipping.")
            continue
        probs = np.load(p_path)
        if len(probs) != len(y):
            print(f"[eval] {name}: shape mismatch ({len(probs)} vs {len(y)}); truncating.")
            n = min(len(probs), len(y))
            probs = probs[:n]
            y_use = y[:n]
        else:
            y_use = y
        m = summary(y_use, probs)
        results[name] = m
        print(f"[eval] {name:>8s}  log_loss={m['log_loss']:.4f}  acc={m['accuracy']:.4f}  n={m['n']}")

    out = args.artifacts / "summary.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
