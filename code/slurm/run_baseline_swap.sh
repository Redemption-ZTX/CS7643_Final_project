#!/bin/bash
# Baseline inference on val_swap for position-bias analysis.
set -eu
module load pytorch/25.10
cd /home/hice1/tzhao353/final_project/code
python3 baselines/infer_swap.py \
    --data_dir ./artifacts/data \
    --model ./artifacts/baseline/lgbm.txt \
    --out ./artifacts/baseline/prob_val_swap.npy \
    --max_features_word 40000 \
    --max_features_char 60000
