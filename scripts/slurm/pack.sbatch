#!/usr/bin/env bash
# Pack LibriTTS-R archives into PackedCorpus dirs, one array task per subset (CPU only).
# Usage: scripts/submit.sh pack
#SBATCH --job-name=starvc-pack
#SBATCH --array=0-3
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
set -euo pipefail
: "${STARVC_DATA:?}" "${STARVC_RAW:?}"
SUBSETS=(train_clean_100 train_clean_360 dev_clean test_clean)
S=${SUBSETS[$SLURM_ARRAY_TASK_ID]}
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -m anonbench.data.pack --tar "$STARVC_RAW/$S.tar.gz" --out "$STARVC_DATA/packs/$S"
