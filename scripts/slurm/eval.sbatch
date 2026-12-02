#!/usr/bin/env bash
# One evaluation step (generate or score) on one GPU, with any venv.
# Usage: sbatch [opts] scripts/slurm/eval.sbatch <python> -m <module> [args...]
#   sbatch scripts/slurm/eval.sbatch .venv/bin/python -m starvc.eval.generate --export ... --trials ... --out ...
#   sbatch scripts/slurm/eval.sbatch baselines/streamvoiceanon/.venv/bin/python -m sva_baseline.generate ...
# Pin the partition (e.g. --partition=gpu-h100-80g) for runs whose RTF you compare.
#SBATCH --job-name=eval
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
set -euo pipefail
export HF_HOME="${HF_HOME:-/scratch/work/nguyent166/.cache/huggingface}"
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/node_tmp.sh
echo "host $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
PY=$1
shift
"$PY" "$@"
