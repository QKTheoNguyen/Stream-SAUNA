#!/usr/bin/env bash
# Launch or inspect versioned experiments (see starvc/experiments.py).
#   baselines/starvc/scripts/experiment.sh launch baselines/starvc/configs/experiments/exp003-x.yaml [--dry-run] [--fresh]
#   baselines/starvc/scripts/experiment.sh list
#   baselines/starvc/scripts/experiment.sh next
set -euo pipefail
cd "$(dirname "$0")/../../.."  # repo root: local.env, .venv
[ -f local.env ] || { echo "Missing local.env (cp local.env.example local.env)" >&2; exit 1; }
source local.env
exec .venv/bin/python -m starvc.experiments "$@"
