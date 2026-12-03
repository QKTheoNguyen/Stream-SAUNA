#!/usr/bin/env bash
# Submit the LibriTTS-R StreamVoiceAnon training rows.
#
#   baselines/streamvoiceanon/launch.sh b1 [run.py args...]   # AR model only, pinned (upstream) content encoder
#   baselines/streamvoiceanon/launch.sh b2 [run.py args...]   # content encoder from scratch, then AR model on it
#
# Runs: $STARVC_DATA/runs/baselines/sva-b1/arvc, sva-b2/{asr,arvc}. Logs: $STARVC_DATA/logs.
# Extra args go to sva_baseline.training.run (e.g. --max-steps 50000). Relaunching resumes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ -f local.env ] && source local.env
: "${STARVC_DATA:?}"
ROW=${1:?usage: launch.sh b1|b2 [run.py args...]}
shift
R="$STARVC_DATA/runs/baselines"
L="$STARVC_DATA/logs"
SB=(sbatch --parsable ${STARVC_SBATCH_TRAIN:-})

case "$ROW" in
  b1)
    J=$("${SB[@]}" --job-name=sva-b1.arvc --output="$L/sva-b1.arvc_%j.log" \
        baselines/streamvoiceanon/train.sbatch arvc "$R/sva-b1/arvc" "$@")
    echo "sva-b1 arvc: job $J"
    ;;
  b2)
    J1=$("${SB[@]}" --job-name=sva-b2.asr --output="$L/sva-b2.asr_%j.log" \
        baselines/streamvoiceanon/train.sbatch asr "$R/sva-b2/asr" "$@")
    J2=$("${SB[@]}" --dependency=afterok:"$J1" --job-name=sva-b2.arvc --output="$L/sva-b2.arvc_%j.log" \
        baselines/streamvoiceanon/train.sbatch arvc "$R/sva-b2/arvc" \
        --content-encoder "$R/sva-b2/asr/export/content_encoder.safetensors" "$@")
    echo "sva-b2 asr: job $J1 | arvc: job $J2 (after $J1)"
    ;;
  *) echo "unknown row $ROW (b1|b2)" >&2; exit 2 ;;
esac
