#!/usr/bin/env bash
# Launch or inspect versioned experiments (see starvc/experiments.py).
#   scripts/experiment.sh launch configs/experiments/exp003-x.yaml [--dry-run] [--fresh]
#   scripts/experiment.sh list
#   scripts/experiment.sh next
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f local.env ] || { echo "Missing local.env (cp local.env.example local.env)" >&2; exit 1; }
source local.env
exec .venv/bin/python -m starvc.experiments "$@"
