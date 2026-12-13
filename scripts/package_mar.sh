#!/usr/bin/env bash
# Variante locale (pip install -r requirements-dev.txt). Même usage que package_mar_docker.sh.
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION="${1:-dev}"
if [ "$VERSION" = "dev" ]; then WEIGHTS="$ROOT_DIR/models/weights/best.pt"; else WEIGHTS="$ROOT_DIR/models/releases/$VERSION/best.pt"; fi
OUT="$ROOT_DIR/serving/torchserve/archives/$VERSION"
[ -f "$WEIGHTS" ] || { echo "ERREUR : poids introuvables : $WEIGHTS" >&2; exit 1; }
mkdir -p "$OUT"
torch-model-archiver --model-name yolo --version "$VERSION" \
  --handler "$ROOT_DIR/serving/torchserve/yolo_handler.py" \
  --extra-files "$WEIGHTS" --export-path "$OUT" --force
echo "OK : $OUT/yolo.mar"
