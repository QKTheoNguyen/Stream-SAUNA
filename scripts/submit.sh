#!/usr/bin/env bash
# Submit a SLURM job with the site settings from local.env.
# Usage: scripts/submit.sh pack|extract|parallel|train [sbatch options...] [-- script args...]
#   scripts/submit.sh train --dependency=afterok:123 -- baselines/starvc/configs/train/stage1_asr.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f local.env ] || { echo "Missing local.env (cp local.env.example local.env)" >&2; exit 1; }
source local.env
: "${STARVC_DATA:?set STARVC_DATA in local.env}"
kind=$1; shift
case $kind in
    # shared (anonbench)
    pack) site=$STARVC_SBATCH_PACK; log=%x_%A_%a.log; dir=scripts/slurm ;;  # array job
    parallel) site=$STARVC_SBATCH_EXTRACT; log=%x_%A_%a.log; dir=scripts/slurm ;;  # GPU array job
    # StarVC
    extract) site=$STARVC_SBATCH_EXTRACT; log=%x_%j.log; dir=baselines/starvc/scripts/slurm ;;
    train) site=$STARVC_SBATCH_TRAIN; log=%x_%j.log; dir=baselines/starvc/scripts/slurm ;;
    *) echo "Unknown job type: $kind" >&2; exit 1 ;;
esac
opts=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do opts+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
mkdir -p "$STARVC_DATA/logs"
# shellcheck disable=SC2086  # $site holds several options
sbatch --output="$STARVC_DATA/logs/$log" $site "${opts[@]}" "$dir/$kind.sbatch" "$@"
