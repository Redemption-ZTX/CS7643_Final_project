#!/bin/bash
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

mkdir -p /home/hice1/tzhao353/scratch/artifacts/teacher

LOG=/home/hice1/tzhao353/scratch/artifacts/teacher/train.log
echo "starting at $(date)" > "$LOG"

python3 training/train_teacher.py \
    --data_dir ./artifacts/data \
    --out_dir ./artifacts/teacher \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 4 --grad_accum 2 \
    --epochs 1 \
    --save_steps 600 --eval_steps 600 \
    --subset 30000 \
    >> "$LOG" 2>&1

echo "=== DONE at $(date) ===" >> "$LOG"
