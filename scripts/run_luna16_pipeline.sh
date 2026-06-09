#!/usr/bin/env bash
# LUNA16 data pipeline for 3DGR-Network
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/opt/workspace/pyct/3DGR-CT/.conda/bin/python}"
CONFIG="$ROOT/configs/predictor_luna16.yaml"

echo "[1/3] Prepare LUNA16 mhd -> npz (center 100 slices, 128x128)"
"$PYTHON" "$ROOT/scripts/prepare_luna16.py" "$@"

echo "[2/3] Precompute sinogram / FBP / GT (.pt)"
"$PYTHON" "$ROOT/scripts/precompute_projections.py" --config "$CONFIG"

echo "[3/3] Train predictor"
"$PYTHON" "$ROOT/train_predictor.py" --config "$CONFIG"

echo "Done."
