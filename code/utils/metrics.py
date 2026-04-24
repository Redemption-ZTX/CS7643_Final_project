"""Metrics shared by baseline, teacher, student."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, log_loss


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Log loss for the 'model_a wins' / 'model_b wins' binary task.

    y_prob: (N, 2) probabilities; column 0 = P(model_a wins), column 1 = P(model_b wins).
    """
    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)
    return float(log_loss(y_true, y_prob[:, 1], labels=[0, 1]))


def accuracy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    preds = y_prob.argmax(axis=1)
    return float(accuracy_score(y_true, preds))


def summary(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "log_loss": binary_log_loss(y_true, y_prob),
        "accuracy": accuracy(y_true, y_prob),
        "n": int(len(y_true)),
    }
