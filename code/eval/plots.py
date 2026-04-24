"""Generate every figure referenced in the final report.

Figures produced (in --out_dir):

  - teaser.png                 Preference-prediction pipeline diagram.
  - loss_curves.png            Teacher + student training/eval loss vs. steps.
  - model_compare.png          Log-loss + accuracy bar chart: baseline/teacher/student.
  - confusion_teacher.png      Confusion matrix for teacher on the val split.
  - confusion_student.png      Confusion matrix for student on the val split.
  - per_language.png           Per-language log-loss (top-8 languages).
  - per_length.png             Log-loss bucketed by combined response length.

Usage:
    python eval/plots.py --artifacts ./artifacts --out_dir ../report/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")


def _load_trainer_log(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        log = json.load(f)
    df = pd.DataFrame(log)
    return df


def plot_loss_curves(artifacts: Path, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharex=False)
    for i, name in enumerate(("teacher", "student")):
        log = _load_trainer_log(artifacts / name / "trainer_log.json")
        if log is None:
            ax[i].text(0.5, 0.5, f"{name} log not found", ha="center")
            ax[i].set_axis_off()
            continue
        tr = log.dropna(subset=["loss"]) if "loss" in log.columns else pd.DataFrame()
        ev = log.dropna(subset=["eval_log_loss"]) if "eval_log_loss" in log.columns else pd.DataFrame()
        if not tr.empty:
            ax[i].plot(tr["step"], tr["loss"], label="train loss", color="#4c72b0")
        if not ev.empty:
            ax[i].plot(ev["step"], ev["eval_log_loss"], marker="o", label="val log-loss",
                       color="#dd8452")
        ax[i].set_title(f"{name.capitalize()} training")
        ax[i].set_xlabel("steps")
        ax[i].set_ylabel("loss")
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_compare(artifacts: Path, out: Path):
    summary_path = artifacts / "summary.json"
    if not summary_path.exists():
        return
    with open(summary_path) as f:
        data = json.load(f)
    names = [n for n in ("baseline", "teacher", "student") if n in data]
    logs = [data[n]["log_loss"] for n in names]
    accs = [data[n]["accuracy"] for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    sns.barplot(x=names, y=logs, ax=ax[0], palette="Blues_d")
    ax[0].set_title("Validation log-loss (lower is better)")
    for i, v in enumerate(logs):
        ax[0].text(i, v, f"{v:.3f}", ha="center", va="bottom")

    sns.barplot(x=names, y=accs, ax=ax[1], palette="Greens_d")
    ax[1].set_title("Validation accuracy (higher is better)")
    for i, v in enumerate(accs):
        ax[1].text(i, v, f"{v:.3f}", ha="center", va="bottom")
    ax[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(artifacts: Path, name: str, out: Path):
    val_path = artifacts / "data" / "val_split.parquet"
    prob_path = artifacts / name / "prob_val.npy"
    if not prob_path.exists():
        return
    y = pd.read_parquet(val_path)["label"].to_numpy()
    probs = np.load(prob_path)
    pred = probs.argmax(axis=1)
    cm = np.zeros((2, 2), dtype=np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["pred A", "pred B"],
                yticklabels=["true A", "true B"], ax=ax)
    ax.set_title(f"{name.capitalize()} confusion matrix")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_language(artifacts: Path, out: Path):
    ab_path = artifacts / "ablations.json"
    if not ab_path.exists():
        return
    with open(ab_path) as f:
        ab = json.load(f)
    # Collect languages common to all models we have.
    models = list(ab.keys())
    rows = []
    for m in models:
        for lang, metrics in ab[m].get("per_language", {}).items():
            rows.append({"model": m, "language": lang,
                         "log_loss": metrics["log_loss"], "acc": metrics["accuracy"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.barplot(data=df, x="language", y="log_loss", hue="model", ax=ax)
    ax.set_title("Per-language validation log-loss")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_length(artifacts: Path, out: Path):
    ab_path = artifacts / "ablations.json"
    if not ab_path.exists():
        return
    with open(ab_path) as f:
        ab = json.load(f)
    rows = []
    for m, entry in ab.items():
        for bucket, metrics in entry.get("per_length", {}).items():
            rows.append({"model": m, "length_bucket": bucket,
                         "log_loss": metrics["log_loss"], "acc": metrics["accuracy"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    order = ["<500", "500-1500", "1500-3500", "3500-8000", ">8000"]
    df["length_bucket"] = pd.Categorical(df["length_bucket"], categories=order, ordered=True)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.barplot(data=df, x="length_bucket", y="log_loss", hue="model", ax=ax)
    ax.set_title("Validation log-loss by combined response length (chars)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_teaser(out: Path):
    """A lightweight schematic of the preference-prediction pipeline."""
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.axis("off")

    boxes = [
        (0.02, 0.35, 0.18, 0.35, "User prompt P\n+ response A\n+ response B"),
        (0.28, 0.35, 0.22, 0.35, "Gemma-2 backbone\n(frozen 4-bit weights)\n+ LoRA adapters"),
        (0.58, 0.55, 0.16, 0.25, "Linear head\n(2-way)"),
        (0.58, 0.10, 0.16, 0.25, "CE + KL\n(student only)"),
        (0.80, 0.35, 0.18, 0.35, "P(model A wins)\nP(model B wins)"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, facecolor="#e3e9f5",
                                   edgecolor="#3b6ea6", linewidth=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    # arrows
    arrow = dict(arrowstyle="->", color="#333", lw=1.4)
    ax.annotate("", xy=(0.28, 0.525), xytext=(0.20, 0.525), arrowprops=arrow)
    ax.annotate("", xy=(0.58, 0.675), xytext=(0.50, 0.60), arrowprops=arrow)
    ax.annotate("", xy=(0.58, 0.225), xytext=(0.50, 0.45), arrowprops=arrow)
    ax.annotate("", xy=(0.80, 0.525), xytext=(0.74, 0.675), arrowprops=arrow)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_teaser(args.out_dir / "teaser.png")
    plot_loss_curves(args.artifacts, args.out_dir / "loss_curves.png")
    plot_model_compare(args.artifacts, args.out_dir / "model_compare.png")
    plot_confusion(args.artifacts, "teacher", args.out_dir / "confusion_teacher.png")
    plot_confusion(args.artifacts, "student", args.out_dir / "confusion_student.png")
    plot_per_language(args.artifacts, args.out_dir / "per_language.png")
    plot_per_length(args.artifacts, args.out_dir / "per_length.png")
    print(f"[plots] figures written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
