#!/usr/bin/env bash
# Run the end-to-end pipeline on a GPU allocation (e.g. H200 via salloc).
#
# Preferred (on the compute node — the prompt after salloc, e.g. [user@atl1-...]$):
#   cd /home/hice1/tzhao353/final_project/code
#   TRAIN_SUBSET=30000 bash slurm/run_full_pipeline_h200.sh
#
# From the login node, attach a step to an EXISTING allocation (do not add a second
# --gres; that can hang). Use --overlap and no extra GPU request:
#   srun --jobid=5061585 --overlap --ntasks=1 --cpus-per-task=16 \
#     bash -lc 'cd /home/hice1/tzhao353/final_project/code && TRAIN_SUBSET=30000 bash slurm/run_full_pipeline_h200.sh'
#
# Optional environment (defaults are safe for an 8h window on 1x large GPU):
#   TRAIN_SUBSET=30000     # teacher + student + soft-label train use first N rows (omit for full data; long)
#   FULL_RUN=1            # if set, TRAIN_SUBSET is ignored (full train/val/soft — very slow)
#   SKIP_BASELINE=1       # skip H1 (if already have artifacts/baseline)
#   SKIP_ABLATION_SWEEP=1 # default: do not re-run full lambda/temp sweeps (only main student)

set -euo pipefail

CODE_ROOT="/home/hice1/tzhao353/final_project/code"
DATA_DIR="/home/hice1/tzhao353/final_project/data"
ART="${CODE_ROOT}/artifacts"
LOG_DIR="/home/hice1/tzhao353/scratch/final_project_pipeline_logs"
PIPE_LOG="${LOG_DIR}/pipeline_$(date +%Y%m%d_%H%M%S).log"

module purge 2>/dev/null || true
module load pytorch/25.10

export HF_HOME="${HF_HOME:-/home/hice1/tzhao353/scratch/hf}"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"

mkdir -p "$LOG_DIR" "$HF_HOME" "${ART}/data" "${ART}/baseline" "${ART}/teacher" "${ART}/student" "${ART}/ablation" "${CODE_ROOT}/../report/figures"
# Create log file early so monitoring from another shell works:  tail -f path
: > "$PIPE_LOG"

log() { echo "[$(date -Is)] $*"; }

# Interactive: show on terminal and save to log (tee)
exec > >(tee -a "$PIPE_LOG") 2>&1

log "=== full pipeline start (log: $PIPE_LOG) ==="
log "hostname=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

cd "$CODE_ROOT"

# --- Python deps (module torch is provided; add the rest) ---
python3 -m pip install --user -q "numpy>=1.26" "pandas>=2.2" "scikit-learn>=1.4" "scipy>=1.11" \
  "lightgbm>=4.3" "pyarrow>=15.0" "tqdm" "peft>=0.14" "bitsandbytes>=0.43" "accelerate>=0.34" \
  "datasets>=2.20" "sentencepiece" "safetensors" "transformers>=4.44" 2>/dev/null || {
  log "pip install had warnings; continuing if imports work"
}
python3 -c "import torch; import peft, bitsandbytes, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())" || {
  log "ERROR: missing GPU torch stack"; exit 1
}

# --- Token length / batch (tuned to fit H200 + 9B QLoRA; must match across train, KD, and inference) ---
MAX_LEN=1024
MAX_PROMPT=384
BATCH_T=4
BATCH_S=8
EPOCHS_T="${EPOCHS_T:-1}"
EPOCHS_S="${EPOCHS_S:-1}"
SAVE_T="${SAVE_T:-600}"
EVAL_T="${EVAL_T:-600}"
SAVE_S="${SAVE_S:-400}"
EVAL_S="${EVAL_S:-400}"

SUBSET_ARG=()
if [[ -n "${FULL_RUN:-}" && "$FULL_RUN" == "1" ]]; then
  log "FULL_RUN=1: using full training splits (very long run)."
else
  N="${TRAIN_SUBSET:-30000}"
  SUBSET_ARG=( --subset "$N" )
  log "Using TRAIN_SUBSET=$N for teacher, student, and teacher soft-labels on train (set FULL_RUN=1 for all rows)."
fi

# 1) Data prep from official Kaggle parquets only
log "Step 1/7: data/prepare.py"
python3 data/prepare.py --data_dir "$DATA_DIR" --out_dir "${ART}/data"

# 2) H1 baseline (CPU-heavy; use reduced feature budget to avoid OOM — same spirit as baseline.sbatch)
if [[ -z "${SKIP_BASELINE:-}" ]]; then
  log "Step 2/7: H1 TF-IDF + LightGBM"
  export LGBM_NUM_THREADS="${LGBM_NUM_THREADS:-12}"
  python3 baselines/tfidf_lgbm.py \
    --data_dir "${ART}/data" \
    --out_dir "${ART}/baseline" \
    --max_features_word 40000 \
    --max_features_char 60000 \
    --n_estimators 800 \
    --num_leaves 63 \
    --learning_rate 0.1
else
  log "Step 2/7: SKIP_BASELINE=1"
fi

# 3) H2 teacher QLoRA
log "Step 3/7: H2 train_teacher.py"
python3 training/train_teacher.py \
  --data_dir "${ART}/data" \
  --out_dir "${ART}/teacher" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" \
  --batch_size 4 --grad_accum 2 \
  --epochs "$EPOCHS_T" \
  --save_steps "$SAVE_T" --eval_steps "$EVAL_T" \
  "${SUBSET_ARG[@]}"

# 4) Teacher soft labels + val predictions (for KD + ablations)
log "Step 4/7: teacher generate_soft_labels (train soft + val + val_swap)"
TEACHER_DIR="${ART}/teacher/final"
if [[ -n "${FULL_RUN:-}" && "$FULL_RUN" == "1" ]]; then
  python3 training/generate_soft_labels.py \
    --teacher_dir "$TEACHER_DIR" \
    --data_parquet "${ART}/data/train_split.parquet" \
    --out "${ART}/teacher/soft_labels_train.npy" \
    --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_T"
else
  python3 training/generate_soft_labels.py \
    --teacher_dir "$TEACHER_DIR" \
    --data_parquet "${ART}/data/train_split.parquet" \
    --out "${ART}/teacher/soft_labels_train.npy" \
    --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_T" \
    --subset "$N"
fi

python3 training/generate_soft_labels.py \
  --teacher_dir "$TEACHER_DIR" \
  --data_parquet "${ART}/data/val_split.parquet" \
  --out "${ART}/teacher/prob_val.npy" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_T"

python3 training/generate_soft_labels.py \
  --teacher_dir "$TEACHER_DIR" \
  --data_parquet "${ART}/data/val_split_swap.parquet" \
  --out "${ART}/teacher/prob_val_swap.npy" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_T"

# 5) H3 student
log "Step 5/7: H3 train_student.py (CE + KL)"
python3 training/train_student.py \
  --data_dir "${ART}/data" \
  --soft_labels_train "${ART}/teacher/soft_labels_train.npy" \
  --out_dir "${ART}/student" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" \
  --batch_size "$BATCH_S" --grad_accum 2 \
  --epochs "$EPOCHS_S" \
  --lambda_ce 0.3 --temperature 2.0 \
  --save_steps "$SAVE_S" --eval_steps "$EVAL_S" \
  "${SUBSET_ARG[@]}"

# 6) Student inference on val / val_swap
log "Step 6/7: student inference (val + val_swap)"
STU_BASE="unsloth/gemma-2-2b-it-bnb-4bit"
python3 training/generate_soft_labels.py \
  --teacher_dir "${ART}/student/final" \
  --base_checkpoint "$STU_BASE" \
  --data_parquet "${ART}/data/val_split.parquet" \
  --out "${ART}/student/prob_val.npy" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_S"

python3 training/generate_soft_labels.py \
  --teacher_dir "${ART}/student/final" \
  --base_checkpoint "$STU_BASE" \
  --data_parquet "${ART}/data/val_split_swap.parquet" \
  --out "${ART}/student/prob_val_swap.npy" \
  --max_length "$MAX_LEN" --max_prompt_length "$MAX_PROMPT" --batch_size "$BATCH_S"

# 7) Eval + figures
log "Step 7/7: eval + ablations + plots"
python3 eval/evaluate.py --artifacts "$ART"
python3 eval/ablations.py --artifacts "$ART"
python3 eval/plots.py --artifacts "$ART" --out_dir "${CODE_ROOT}/../report/figures"

log "=== PIPELINE COMPLETE ==="
log "Artifacts: $ART  |  Figures: ${CODE_ROOT}/../report/figures  |  log: $PIPE_LOG"
