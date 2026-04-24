#!/bin/bash
# Run student training at T in {1.0, 3.0} for the A5 ablation (lambda=0.3 fixed).
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

LOG=/home/hice1/tzhao353/scratch/artifacts/ablation/temp.log
mkdir -p "$(dirname "$LOG")"
echo "[A5] start $(date)" > "$LOG"

for T in 1.0 3.0; do
    TAG="temp_${T//./p}"
    OUT=./artifacts/ablation/$TAG
    echo ">>> A5 T=$T  (OUT=$OUT)" >> "$LOG"
    python3 training/train_student.py \
        --data_dir ./artifacts/data \
        --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
        --out_dir "$OUT" \
        --max_length 1024 --max_prompt_length 384 \
        --batch_size 8 --grad_accum 2 \
        --epochs 1 \
        --lambda_ce 0.3 --temperature "$T" \
        --save_steps 10000 --eval_steps 10000 \
        --subset 10000 >> "$LOG" 2>&1
    echo ">>> A5 T=$T DONE $(date)" >> "$LOG"
done

echo "[A5] ALL DONE $(date)" >> "$LOG"
