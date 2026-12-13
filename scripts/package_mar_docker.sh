#!/usr/bin/env bash
# Package une version du modèle en archive TorchServe, via Docker (aucune installation locale).
#   bash scripts/package_mar_docker.sh v1   -> serving/torchserve/archives/v1/yolo.mar  (poids models/releases/v1/best.pt)
#   bash scripts/package_mar_docker.sh      -> poids models/weights/best.pt, version "dev"
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION="${1:-dev}"
if [ "$VERSION" = "dev" ]; then WEIGHTS_REL="models/weights/best.pt"; else WEIGHTS_REL="models/releases/$VERSION/best.pt"; fi
OUT_REL="serving/torchserve/archives/$VERSION"

if [ ! -f "$ROOT_DIR/$WEIGHTS_REL" ]; then
  echo "ERREUR : poids introuvables : $WEIGHTS_REL" >&2; exit 1
fi
mkdir -p "$ROOT_DIR/$OUT_REL"

echo "Packaging yolo.mar version $VERSION ($WEIGHTS_REL)..."
docker run --rm -v "$ROOT_DIR":/workspace -w /workspace --user "$(id -u):$(id -g)" \
  --entrypoint torch-model-archiver pytorch/torchserve:0.12.0-cpu \
    --model-name yolo \
    --version "$VERSION" \
    --handler serving/torchserve/yolo_handler.py \
    --extra-files "$WEIGHTS_REL" \
    --export-path "$OUT_REL" \
    --force
# Pas de --requirements-file : les dépendances sont dans l'image de serving (serving/torchserve/Dockerfile).

# Contrôle d'intégrité : le handler et les poids archivés doivent être identiques aux sources
# (un montage Docker peut servir une version périmée d'un fichier juste modifié).
unzip -p "$ROOT_DIR/$OUT_REL/yolo.mar" yolo_handler.py | cmp -s - "$ROOT_DIR/serving/torchserve/yolo_handler.py" \
  || { echo "ERREUR : handler archivé différent de la source, relancez le packaging" >&2; exit 1; }
unzip -p "$ROOT_DIR/$OUT_REL/yolo.mar" best.pt | cmp -s - "$ROOT_DIR/$WEIGHTS_REL" \
  || { echo "ERREUR : poids archivés différents de $WEIGHTS_REL" >&2; exit 1; }
echo "OK : $OUT_REL/yolo.mar ($(du -h "$ROOT_DIR/$OUT_REL/yolo.mar" | cut -f1))"
