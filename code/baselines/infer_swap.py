"""Run the saved LightGBM baseline on val_split_swap.parquet to get
position-bias ablation numbers for the baseline.

Reuses the same feature pipeline as `tfidf_lgbm.py` by re-fitting the TF-IDF
vectorizers on the training split, then predicting with the persisted model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.append(str(Path(__file__).resolve().parents[1]))
from baselines.tfidf_lgbm import _featurize, _fit_tfidf  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max_features_word", type=int, default=40_000)
    parser.add_argument("--max_features_char", type=int, default=60_000)
    args = parser.parse_args()

    train = pd.read_parquet(args.data_dir / "train_split.parquet")
    val_swap = pd.read_parquet(args.data_dir / "val_split_swap.parquet")

    vectorizers = {}
    for col in ("prompt", "response_a", "response_b"):
        texts = train[col].fillna("").astype(str).tolist()
        vectorizers[f"{col}__word"] = _fit_tfidf(texts, "word", (1, 2), args.max_features_word)
        vectorizers[f"{col}__char"] = _fit_tfidf(texts, "char_wb", (3, 5), args.max_features_char)

    X_swap = _featurize(val_swap, vectorizers)
    booster = lgb.Booster(model_file=str(args.model))
    preds = booster.predict(X_swap, num_iteration=booster.best_iteration)
    probs = np.stack([1 - preds, preds], axis=1).astype(np.float32)
    np.save(args.out, probs)
    print(f"[baseline-swap] saved {probs.shape} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
