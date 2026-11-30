#!/usr/bin/env bash
# Train one stage. Requeues itself on timeout and resumes from last.ckpt.
# Usage: scripts/submit.sh train [--gres=gpu:2 --ntasks-per-node=2] -- configs/train/stage1_asr.yaml [KEY=VALUE ...]
#SBATCH --job-name=starvc-train
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --signal=SIGUSR1@120
#SBATCH --requeue
set -euo pipefail
export HF_HOME="${HF_HOME:-/scratch/work/nguyent166/.cache/huggingface}"
: "${STARVC_DATA:?}"
CONFIG=$1; shift
cd "$SLURM_SUBMIT_DIR"
export TOKENIZERS_PARALLELISM=false
# One task per GPU; Lightning reads the SLURM env for DDP and handles SIGUSR1 requeue.
srun .venv/bin/python -m starvc.training.train --config "$CONFIG" \
    --set trainer.devices=$SLURM_NTASKS_PER_NODE trainer.num_nodes=$SLURM_JOB_NUM_NODES "$@"
