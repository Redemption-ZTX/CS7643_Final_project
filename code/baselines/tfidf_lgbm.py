"""H1 baseline: TF-IDF + structural features + LightGBM classifier.

This directly re-implements the feature set described in the midterm report:
- char- and word-level TF-IDF (sublinear tf) on prompt, response_a, response_b
- response length, punctuation density, newline counts, format indicators
- cosine similarity between prompt and each response

The target (log-loss ~0.65, accuracy ~61%) reproduces the midterm baseline.

Usage:
    python baselines/tfidf_lgbm.py --data_dir ./artifacts/data --out_dir ./artifacts/baseline
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import lightgbm as lgb

# Make utils importable whether we run as module or script.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.metrics import binary_log_loss, accuracy  # noqa: E402


PUNC = set(".,!?:;-()[]{}\"'")
CODE_BLOCK = re.compile(r"```")
BULLET = re.compile(r"(?m)^\s*[-*+] ")
NUM_LIST = re.compile(r"(?m)^\s*\d+[\).] ")


def _text_features(text: str) -> list[float]:
    text = text or ""
    n_chars = len(text)
    n_words = len(text.split())
    n_newlines = text.count("\n")
    n_punc = sum(1 for c in text if c in PUNC)
    n_code = len(CODE_BLOCK.findall(text))
    n_bullet = len(BULLET.findall(text))
    n_numlist = len(NUM_LIST.findall(text))
    n_upper = sum(1 for c in text if c.isupper())
    avg_word_len = (n_chars / n_words) if n_words else 0.0
    return [
        n_chars, n_words, n_newlines, n_punc, n_code,
        n_bullet, n_numlist, n_upper, avg_word_len,
    ]


def _structural(df: pd.DataFrame) -> np.ndarray:
    feats = []
    for col in ("prompt", "response_a", "response_b"):
        vals = df[col].fillna("").astype(str).tolist()
        feats.append(np.array([_text_features(v) for v in vals], dtype=np.float32))
    # diffs between response A and response B
    diff = feats[1] - feats[2]
    return np.hstack(feats + [diff])


def _fit_tfidf(train_texts, analyzer: str, ngram_range, max_features: int):
    vect = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        sublinear_tf=True,
        max_features=max_features,
        lowercase=True,
        min_df=2,
    )
    vect.fit(train_texts)
    return vect


def _featurize(df: pd.DataFrame, vectorizers: dict) -> sp.csr_matrix:
    parts = []
    for name, vect in vectorizers.items():
        col = name.split("__")[0]  # e.g. 'prompt__char' -> 'prompt'
        parts.append(vect.transform(df[col].fillna("").astype(str)))

    # prompt-response cosine similarities
    cos_a = _pairwise_cos(vectorizers["prompt__word"], df["prompt"], df["response_a"])
    cos_b = _pairwise_cos(vectorizers["prompt__word"], df["prompt"], df["response_b"])
    sims = np.vstack([cos_a, cos_b, cos_a - cos_b]).T  # (N, 3)

    structural = _structural(df)
    return sp.hstack(parts + [sp.csr_matrix(sims), sp.csr_matrix(structural)]).tocsr()


def _pairwise_cos(vect, a, b) -> np.ndarray:
    A = vect.transform(a.fillna("").astype(str))
    B = vect.transform(b.fillna("").astype(str))
    # row-wise cosine similarity without materializing full matrix
    num = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    na = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    nb = np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel())
    denom = np.clip(na * nb, 1e-9, None)
    return num / denom


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--max_features_word", type=int, default=200_000)
    parser.add_argument("--max_features_char", type=int, default=200_000)
    parser.add_argument("--num_leaves", type=int, default=127)
    parser.add_argument("--n_estimators", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(args.data_dir / "train_split.parquet")
    val = pd.read_parquet(args.data_dir / "val_split.parquet")
    if args.subset is not None:
        train = train.head(args.subset).copy()
        val = val.head(max(50, args.subset // 5)).copy()
    print(f"[baseline] train={len(train):,}  val={len(val):,}")

    # ---------- Build TF-IDF vectorizers on the train half only ----------
    vectorizers = {}
    for col in ("prompt", "response_a", "response_b"):
        texts = train[col].fillna("").astype(str).tolist()
        vectorizers[f"{col}__word"] = _fit_tfidf(texts, "word", (1, 2), args.max_features_word)
        vectorizers[f"{col}__char"] = _fit_tfidf(texts, "char_wb", (3, 5), args.max_features_char)
    print(f"[baseline] fitted {len(vectorizers)} vectorizers")

    X_train = _featurize(train, vectorizers)
    X_val = _featurize(val, vectorizers)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    print(f"[baseline] X_train={X_train.shape}  X_val={X_val.shape}")

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_data_in_leaf=100,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=5,
        random_state=42,
        verbose=-1,
    )
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50)],
    )

    prob_val = clf.predict_proba(X_val)
    metrics = {
        "log_loss": binary_log_loss(y_val, prob_val),
        "accuracy": accuracy(y_val, prob_val),
        "n_val": int(len(y_val)),
        "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
    }
    print(f"[baseline] val log_loss={metrics['log_loss']:.4f}  acc={metrics['accuracy']:.4f}")

    np.save(args.out_dir / "prob_val.npy", prob_val.astype(np.float32))
    np.save(args.out_dir / "y_val.npy", y_val.astype(np.int64))
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Persist the trained model for re-use in ablations.
    clf.booster_.save_model(str(args.out_dir / "lgbm.txt"))
    print(f"[baseline] artifacts written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
