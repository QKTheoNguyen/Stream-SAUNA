#!/usr/bin/env bash
# Download LibriTTS-R archives (kept compressed: the packer reads .tar.gz directly).
# Usage: scripts/download_libritts_r.sh [OUT_DIR] [SUBSETS...]   (OUT_DIR defaults to $STARVC_RAW)
set -euo pipefail
[ -f "$(dirname "$0")/../local.env" ] && source "$(dirname "$0")/../local.env"
OUT=${1:-${STARVC_RAW:?set STARVC_RAW in local.env or pass OUT_DIR}}
shift || true
SUBSETS=${@:-train_clean_100 train_clean_360 dev_clean test_clean}
mkdir -p "$OUT"
for s in $SUBSETS; do
    wget -c -q --show-progress -O "$OUT/$s.tar.gz" "https://www.openslr.org/resources/141/$s.tar.gz"
done
ls -la "$OUT"
