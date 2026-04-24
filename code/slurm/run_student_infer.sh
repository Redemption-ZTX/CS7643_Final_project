#!/bin/bash
# Student inference on the val + val_swap splits.
# Reuses generate_soft_labels.py with the student's base checkpoint + adapter.
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

ADAPTER=./artifacts/student/final
OUT=./artifacts/student
LOG=/home/hice1/tzhao353/scratch/artifacts/student/infer.log
echo "student inference start $(date)" > "$LOG"

BASE=unsloth/gemma-2-2b-it-bnb-4bit

echo "--- val (full 9594) ---" >> "$LOG"
python3 training/generate_soft_labels.py \
    --teacher_dir "$ADAPTER" \
    --base_checkpoint "$BASE" \
    --data_parquet ./artifacts/data/val_split.parquet \
    --out "$OUT/prob_val.npy" \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 >> "$LOG" 2>&1

echo "--- val_swap (for position-bias ablation) ---" >> "$LOG"
python3 training/generate_soft_labels.py \
    --teacher_dir "$ADAPTER" \
    --base_checkpoint "$BASE" \
    --data_parquet ./artifacts/data/val_split_swap.parquet \
    --out "$OUT/prob_val_swap.npy" \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 >> "$LOG" 2>&1

echo "=== student inference DONE at $(date) ===" >> "$LOG"
