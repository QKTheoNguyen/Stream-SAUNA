#!/usr/bin/env bash
# Synthetic parallel data with OpenVoice V2 (starvc.data.parallel), one array task per shard.
# Usage: scripts/submit.sh parallel
# Output: $STARVC_DATA/packs/parallel_openvoice/<subset>/shard-SS-of-NN (finished shards are skipped).
#SBATCH --job-name=starvc-parallel
#SBATCH --array=0-10
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
set -euo pipefail
export HF_HOME="${HF_HOME:-/scratch/work/nguyent166/.cache/huggingface}"
: "${STARVC_DATA:?}"
# subset:num_shards; array tasks are assigned in this order.
PLAN=(train_clean_360:8 train_clean_100:2 dev_clean:1)
TASKS=()
for p in "${PLAN[@]}"; do
    for ((s = 0; s < ${p#*:}; s++)); do TASKS+=("${p%:*} $s ${p#*:}"); done
done
read -r SUBSET SHARD NUM <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -m starvc.data.parallel --pack "$STARVC_DATA/packs/$SUBSET" \
    --out "$STARVC_DATA/packs/parallel_openvoice/$SUBSET" --shard "$SHARD" --num-shards "$NUM"
