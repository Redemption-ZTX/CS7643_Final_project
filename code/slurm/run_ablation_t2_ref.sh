#!/bin/bash
# A5 reference point: lambda=0.3, T=2.0, subset=10000 to be directly comparable
# with the other A5 rows. Also doubles as the A4 lambda=0.3 reference.
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

LOG=/home/hice1/tzhao353/scratch/artifacts/ablation/t2_ref.log
echo "[T2-REF] start $(date)" > "$LOG"

python3 training/train_student.py \
    --data_dir ./artifacts/data \
    --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
    --out_dir ./artifacts/ablation/temp_2p0 \
    --max_length 1024 --max_prompt_length 384 \
    --batch_size 8 --grad_accum 2 \
    --epochs 1 \
    --lambda_ce 0.3 --temperature 2.0 \
    --save_steps 10000 --eval_steps 10000 \
    --subset 10000 >> "$LOG" 2>&1

echo "[T2-REF] DONE $(date)" >> "$LOG"
