#!/bin/bash
# Generate teacher predictions on val_split.parquet and val_split_swap.parquet.
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

LOG=/home/hice1/tzhao353/scratch/artifacts/teacher/infer_val.log
echo "[teacher-val] start $(date)" > "$LOG"

python3 training/generate_soft_labels.py \
    --teacher_dir ./artifacts/teacher/final \
    --data_parquet ./artifacts/data/val_split.parquet \
    --out ./artifacts/teacher/prob_val.npy \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 >> "$LOG" 2>&1

python3 training/generate_soft_labels.py \
    --teacher_dir ./artifacts/teacher/final \
    --data_parquet ./artifacts/data/val_split_swap.parquet \
    --out ./artifacts/teacher/prob_val_swap.npy \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 >> "$LOG" 2>&1

echo "[teacher-val] DONE $(date)" >> "$LOG"
