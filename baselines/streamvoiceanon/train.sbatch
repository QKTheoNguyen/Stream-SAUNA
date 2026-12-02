#!/usr/bin/env bash
# One StreamVoiceAnon training stage on one node (all its GPUs, DDP via accelerate).
# Usage (normally through launch.sh):
#   sbatch [opts] baselines/streamvoiceanon/train.sbatch <asr|arvc> <run dir> [run.py args...]
# Resubmitting the same command resumes from <run dir>/last.pt (written at every validation).
#SBATCH --job-name=sva-train
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=5-00:00:00
set -euo pipefail
export HF_HOME="${HF_HOME:-/scratch/work/nguyent166/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
: "${STARVC_DATA:?}"
STAGE=$1
RUN_DIR=$2
shift 2
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/node_tmp.sh
NGPU=$(nvidia-smi -L | wc -l)
echo "host $(hostname) | ${NGPU}x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
P="$STARVC_DATA/packs"
baselines/streamvoiceanon/.venv/bin/accelerate launch --multi_gpu --num_processes "$NGPU" \
    --mixed_precision bf16 --main_process_port $((20000 + SLURM_JOB_ID % 20000)) \
    -m sva_baseline.training.run --stage "$STAGE" --run-dir "$RUN_DIR" \
    --train-packs "$P/train_clean_100" "$P/train_clean_360" --val-pack "$P/dev_clean" "$@"
