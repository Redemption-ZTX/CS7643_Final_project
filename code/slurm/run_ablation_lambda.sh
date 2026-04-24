#!/bin/bash
# Run student training at lambda in {0.0, 0.5, 1.0} for the A4 ablation.
# Uses a 10k subset so each run finishes in ~15 min.
set -eu
module load pytorch/25.10
export HF_HOME=/home/hice1/tzhao353/scratch/hf
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
cd /home/hice1/tzhao353/final_project/code

LOG=/home/hice1/tzhao353/scratch/artifacts/ablation/lambda.log
mkdir -p "$(dirname "$LOG")"
echo "[A4] start $(date)" > "$LOG"

for L in 0.0 0.5 1.0; do
    TAG="lambda_${L//./p}"
    OUT=./artifacts/ablation/$TAG
    echo ">>> A4 lambda=$L  (OUT=$OUT)" >> "$LOG"
    python3 training/train_student.py \
        --data_dir ./artifacts/data \
        --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
        --out_dir "$OUT" \
        --max_length 1024 --max_prompt_length 384 \
        --batch_size 8 --grad_accum 2 \
        --epochs 1 \
        --lambda_ce "$L" --temperature 2.0 \
        --save_steps 10000 --eval_steps 10000 \
        --subset 10000 >> "$LOG" 2>&1
    echo ">>> A4 lambda=$L DONE $(date)" >> "$LOG"
done

echo "[A4] ALL DONE $(date)" >> "$LOG"
