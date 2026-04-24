"""Prepare the WSDM parquet into train / val / test splits with swap-augmentation.

- Deterministic split by `id % n_splits == val_fold` (matches midterm baseline).
- Binary label: model_a -> 0, model_b -> 1.
- Optional swap-augmented copy: duplicates each row with response_a <-> response_b
  and inverts the label. This doubles the effective training set and mitigates
  position bias (the "A is always first" shortcut).

Usage:
    # Read official Kaggle train.parquet from the repo's data/ folder; write splits under code/artifacts/data/
    python data/prepare.py --data_dir ../data --out_dir ./artifacts/data
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _id_to_int(x) -> int:
    """Map either an integer id or a hex hash id to a deterministic int bucket."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    s = str(x)
    # Hash strings through md5 and take last 8 hex chars -> int.
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[-8:], 16)


def load_raw(data_dir: Path) -> pd.DataFrame:
    train = pd.read_parquet(data_dir / "train.parquet").fillna("")
    train["label"] = train["winner"].map({"model_a": 0, "model_b": 1}).astype(np.int64)
    train["_bucket"] = train["id"].apply(_id_to_int).mod(5)
    return train


def split_train_val(df: pd.DataFrame, val_fold: int, n_splits: int):
    val = df[df["_bucket"] == val_fold].reset_index(drop=True)
    train = df[df["_bucket"] != val_fold].reset_index(drop=True)
    return train, val


def swap_augment(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with response_a <-> response_b swapped and label flipped."""
    s = df.copy()
    s["response_a"], s["response_b"] = df["response_b"].copy(), df["response_a"].copy()
    s["model_a"], s["model_b"] = df["model_b"].copy(), df["model_a"].copy()
    s["label"] = 1 - s["label"]
    s["winner"] = s["label"].map({0: "model_a", 1: "model_b"})
    s["id"] = s["id"].astype(str) + "_swap"
    # Make sure both dataframes we concat share the same id dtype.
    return s


def _to_string_id(df: pd.DataFrame) -> pd.DataFrame:
    if "id" in df.columns and df["id"].dtype != object:
        df = df.copy()
        df["id"] = df["id"].astype(str)
    return df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--no_swap", action="store_true", help="Skip swap augmentation on train.")
    parser.add_argument("--subset", type=int, default=None,
                        help="Use only the first N rows of the raw data (smoke test).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[prepare] loading {args.data_dir/'train.parquet'}")
    df = load_raw(args.data_dir)
    if args.subset is not None:
        df = df.head(args.subset).copy()
    print(f"[prepare] total rows: {len(df):,}")
    print(f"[prepare] class balance: A={ (df['label']==0).mean():.3f}  B={ (df['label']==1).mean():.3f}")
    if "language" in df.columns:
        lang_counts = df["language"].value_counts().head(10)
        print(f"[prepare] top-10 languages:\n{lang_counts}")

    train_df, val_df = split_train_val(df, val_fold=args.val_fold, n_splits=args.n_splits)
    print(f"[prepare] train={len(train_df):,}  val={len(val_df):,}")

    if not args.no_swap:
        train_df = _to_string_id(train_df)
        val_df = _to_string_id(val_df)
        train_swap = swap_augment(train_df)
        train_df = pd.concat([train_df, train_swap], ignore_index=True)
        # Val is kept as-is; a separate swap copy is produced for bias-analysis.
        val_swap = swap_augment(val_df)
        val_swap.to_parquet(args.out_dir / "val_split_swap.parquet", index=False)

    train_df.to_parquet(args.out_dir / "train_split.parquet", index=False)
    val_df.to_parquet(args.out_dir / "val_split.parquet", index=False)
    print(f"[prepare] wrote: train_split.parquet ({len(train_df):,}) / val_split.parquet ({len(val_df):,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
