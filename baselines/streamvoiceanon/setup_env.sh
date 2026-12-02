#!/usr/bin/env bash
# Build the StreamVoiceAnon venv: Python 3.11, torch/torchaudio 2.4 (CUDA 12.4),
# upstream's pinned inference requirements, upstream at the pinned commit, the
# starvc core (packs + evaluation protocol only, no extras) and this adapter.
#
#   baselines/streamvoiceanon/setup_env.sh            # -> baselines/streamvoiceanon/.venv
#   SVA_VENV=/scratch/.../sva-venv baselines/streamvoiceanon/setup_env.sh
#
# The starvc venv is never touched: SVA needs torch 2.4 + Hydra, starvc does not.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
VENV=${SVA_VENV:-$HERE/.venv}
PIN="$HERE/sva_baseline/upstream.json"
COMMIT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['commit'])" "$PIN")
REPO_URL=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['repository'])" "$PIN")
PY="$VENV/bin/python"

echo "StreamVoiceAnon @ $COMMIT -> $VENV"
[ -x "$PY" ] || uv venv "$VENV" --python 3.11

uv pip install --python "$PY" torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124

REQ=$(mktemp)
trap 'rm -f "$REQ"' EXIT
curl -fsSL "https://raw.githubusercontent.com/Plachtaa/StreamVoiceAnon/$COMMIT/environment/requirements-inference.txt" -o "$REQ"
uv pip install --python "$PY" -r "$REQ"

# Training extras pinned by upstream's training/streamvoiceanon/requirements.txt; pyarrow is pinned to
# a release that still supports the numpy 1.26 pin above.
uv pip install --python "$PY" accelerate==1.6.0 datasets==3.5.0 tensorboard==2.18.0 "pyarrow==19.0.1"

# Upstream declares no dependencies (they come from the requirements file above).
uv pip install --python "$PY" --no-deps "git+$REPO_URL@$COMMIT"
# starvc core deps (numpy, pyyaml, safetensors, soundfile) are already installed;
# --no-deps keeps its torch range from replacing torch 2.4.
uv pip install --python "$PY" --no-deps -e "$REPO" -e "$HERE"

"$PY" - <<'EOF'
import torch, streamvoiceanonplus, starvc.eval.protocol, sva_baseline
print("torch", torch.__version__, "| streamvoiceanonplus", streamvoiceanonplus.__version__, "| cuda", torch.cuda.is_available())
EOF
echo "Done. Activate with: source $VENV/bin/activate"
