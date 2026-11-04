#!/usr/bin/env bash
# Cache codec codes + speaker embeddings for every pack, for the modules in CONFIG.
# Usage: scripts/submit.sh extract [-- configs/starvc.yaml]
#SBATCH --job-name=starvc-extract
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
set -euo pipefail
: "${STARVC_DATA:?}"
CONFIG=${1:-configs/starvc.yaml}
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -m starvc.data.extract --config "$CONFIG" \
    --packs "$STARVC_DATA"/packs/{train_clean_100,train_clean_360,dev_clean,test_clean}
