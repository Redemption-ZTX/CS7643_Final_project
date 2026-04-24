#!/bin/bash
# H3: Gemma-2-2B student with QLoRA + knowledge distillation from the teacher.
# Uses the same 30k train rows as the teacher so KD is well-defined.
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

mkdir -p /home/hice1/tzhao353/scratch/artifacts/student
LOG=/home/hice1/tzhao353/scratch/artifacts/student/train.log
echo "student start $(date)" > "$LOG"

python3 training/train_student.py \
    --data_dir ./artifacts/data \
    --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
    --out_dir ./artifacts/student \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 --grad_accum 2 \
    --epochs 1 \
    --lambda_ce 0.3 --temperature 2.0 \
    --save_steps 400 --eval_steps 400 \
    --subset 30000 \
    >> "$LOG" 2>&1

echo "=== student DONE at $(date) ===" >> "$LOG"
