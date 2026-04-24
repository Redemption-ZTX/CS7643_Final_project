#!/bin/bash
# Run teacher inference on train (30k subset, same as training), val, and val_swap.
# Produces:
#   artifacts/teacher/soft_labels_train.npy   (30k rows of teacher probabilities)
#   artifacts/teacher/prob_val.npy            (9594 rows)
#   artifacts/teacher/prob_val_swap.npy       (9594 rows, A/B swapped)
#   artifacts/teacher/prob_val.metrics.json   (log-loss / acc on val)
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

TEACHER_DIR=./artifacts/teacher/final
OUT=./artifacts/teacher
LOG=/home/hice1/tzhao353/scratch/artifacts/teacher/infer.log
echo "teacher inference start $(date)" > "$LOG"

echo "--- soft labels for the 30k train subset used during teacher QLoRA ---" >> "$LOG"
python3 training/generate_soft_labels.py \
    --teacher_dir "$TEACHER_DIR" \
    --data_parquet ./artifacts/data/train_split.parquet \
    --out "$OUT/soft_labels_train.npy" \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 4 \
    --subset 30000 >> "$LOG" 2>&1

echo "--- val (full 9594) ---" >> "$LOG"
python3 training/generate_soft_labels.py \
    --teacher_dir "$TEACHER_DIR" \
    --data_parquet ./artifacts/data/val_split.parquet \
    --out "$OUT/prob_val.npy" \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 4 >> "$LOG" 2>&1

echo "--- val_swap (for position-bias ablation) ---" >> "$LOG"
python3 training/generate_soft_labels.py \
    --teacher_dir "$TEACHER_DIR" \
    --data_parquet ./artifacts/data/val_split_swap.parquet \
    --out "$OUT/prob_val_swap.npy" \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 4 >> "$LOG" 2>&1

echo "=== teacher inference DONE at $(date) ===" >> "$LOG"
