# Aligning Multilingual LLM Responses with Human Preferences — Code

CS 4644/7643 Deep Learning — Final Project
Teammates: Yuchen Sun, Ziqi Zheng, Ziji Li, Tianxiang Zhao

This repository implements the full pipeline proposed in our midterm report:
1. **H1 (Representation).** TF-IDF + structural features + LightGBM classical baseline.
2. **H2 (Parameter efficiency).** QLoRA fine-tuning of a 4-bit `gemma-2-9b-it` teacher for pairwise preference classification.
3. **H3 (Compression via distillation).** A `gemma-2-2b-it` student trained from the teacher's soft predictions with a weighted CE + KL objective.

Plus: swap-augmentation, language-wise / length-wise / position-bias ablations, and all plots used in the report.

## Layout

```
code/
├── data/
│   ├── download.py        # Check (or copy) official train/test parquets into data/
│   └── prepare.py         # Load, clean, split, apply swap augmentation
├── baselines/
│   └── tfidf_lgbm.py      # H1 baseline
├── training/
│   ├── train_teacher.py      # H2: Gemma-2-9B + QLoRA
│   ├── generate_soft_labels.py  # Teacher inference -> cached soft logits
│   └── train_student.py      # H3: Gemma-2-2B + CE + KL distillation
├── eval/
│   ├── evaluate.py        # log-loss, accuracy
│   ├── ablations.py       # language / length / position-bias analyses
│   └── plots.py           # training curves, confusion matrix, bar charts
├── utils/
│   ├── config.py
│   └── metrics.py
├── requirements.txt
└── README.md
```

## Dataset

**Task:** WSDM Cup — Multilingual Chatbot Arena (pairwise human preference prediction).

**Source of truth:** place `train.parquet` and `test.parquet` in [`../data`](../data/) (not generated in-repo). Verify or copy from a local path with:

```bash
python data/download.py --out ../data
# optional: python data/download.py --out ../data --source /path/to/folder
```

Prepared splits (train/val + swap-augmentation) are **derived only** from that `train.parquet` and written to `./artifacts/data/`.

## End-to-end training on PACE (GPU interactive `salloc`)

See **[`slurm/README_PIPELINE.md`](slurm/README_PIPELINE.md)** and run **`slurm/run_full_pipeline_h200.sh`** on the **compute node** (after `salloc`), not with a nested `srun --gres` on top of the same allocation.

## Reproducing our numbers

```bash
# 0. Setup
pip install -r requirements.txt

# 1. Prep data (creates train_split.parquet, val_split.parquet, swap-augmented copies)
python data/prepare.py --data_dir ../data --out_dir ./artifacts/data

# 2. H1 baseline
python baselines/tfidf_lgbm.py \
    --data_dir ./artifacts/data --out_dir ./artifacts/baseline

# 3. H2 teacher
python training/train_teacher.py \
    --data_dir ./artifacts/data --out_dir ./artifacts/teacher

# 4. Cache teacher soft labels on train split for distillation
python training/generate_soft_labels.py \
    --teacher_dir ./artifacts/teacher/final \
    --data_parquet ./artifacts/data/train_split.parquet \
    --out ./artifacts/teacher/soft_labels_train.npy

# 5. H3 student with KD
python training/train_student.py \
    --data_dir ./artifacts/data \
    --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
    --out_dir ./artifacts/student --lambda_ce 0.3 --temperature 2.0

# 6. Evaluation + ablations + plots
python eval/evaluate.py --artifacts ./artifacts
python eval/ablations.py --artifacts ./artifacts
python eval/plots.py --artifacts ./artifacts --out_dir ../report/figures
```

## Hardware

- Teacher (Gemma-2-9B + 4-bit QLoRA): 1× NVIDIA L4 / A100 40GB (or 2× T4) with gradient checkpointing.
- Student (Gemma-2-2B + 4-bit QLoRA): 1× T4 / L4 is enough.
- Baseline: CPU only.

Every script takes `--subset N` to run a quick smoke test on fewer samples.

## Notes on hosted notebooks

If your environment mounts the dataset under a read-only path, point `data_dir` / `prepare.py` inputs at that path instead of `./artifacts/data` for the raw parquets; prepared splits should still land under `./artifacts/data` on writable storage.

Pre-quantized Gemma-2-9B 4-bit is at `unsloth/gemma-2-9b-it-bnb-4bit`
and pre-quantized Gemma-2-2B 4-bit is at `unsloth/gemma-2-2b-it-bnb-4bit`.
