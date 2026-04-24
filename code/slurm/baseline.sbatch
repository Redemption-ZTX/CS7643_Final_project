#!/bin/bash
#SBATCH --job-name=h1_baseline
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=/home/hice1/tzhao353/final_project/code/slurm_logs/baseline_%j.out
#SBATCH --error=/home/hice1/tzhao353/final_project/code/slurm_logs/baseline_%j.err

set -euo pipefail

module load pytorch/25.10

cd /home/hice1/tzhao353/final_project/code

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

python3 baselines/tfidf_lgbm.py \
    --data_dir ./artifacts/data \
    --out_dir ./artifacts/baseline \
    --max_features_word 40000 \
    --max_features_char 60000 \
    --n_estimators 800 \
    --num_leaves 63 \
    --learning_rate 0.1

echo "=== DONE ==="
