#!/bin/bash
# Generate teacher soft labels on the 30k train subset used during QLoRA training.
# Produces ./artifacts/teacher/soft_labels_train.npy (N x 2).
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

LOG=/home/hice1/tzhao353/scratch/artifacts/teacher/infer_train.log
echo "[soft-labels] start $(date)" > "$LOG"

python3 training/generate_soft_labels.py \
    --teacher_dir ./artifacts/teacher/final \
    --data_parquet ./artifacts/data/train_split.parquet \
    --out ./artifacts/teacher/soft_labels_train.npy \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 \
    --subset 30000 >> "$LOG" 2>&1

echo "[soft-labels] DONE $(date)" >> "$LOG"
