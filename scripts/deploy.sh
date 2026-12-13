#!/usr/bin/env bash
# Déploie (ou rollback) une version déjà packagée :
#   bash scripts/deploy.sh v2   # redéploiement v1 -> v2
#   bash scripts/deploy.sh v1   # rollback
# 1) copie archives/<v>/yolo.mar -> model-store/yolo.mar (+ poids -> models/weights/best.pt)
# 2) redémarre TorchServe, 3) attend qu'il soit sain, 4) vérifie la version servie via la gateway.
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION="${1:?usage: deploy.sh <version>}"
MAR="$ROOT_DIR/serving/torchserve/archives/$VERSION/yolo.mar"
[ -f "$MAR" ] || { echo "ERREUR : $MAR absent, lancez d'abord scripts/package_mar_docker.sh $VERSION" >&2; exit 1; }

PREVIOUS=$(curl -s http://localhost:8000/model | python3 -c "import sys,json;print(json.load(sys.stdin).get('model_version','?'))" 2>/dev/null || echo "?")
echo "Version servie actuellement : $PREVIOUS -> déploiement de $VERSION"

mkdir -p "$ROOT_DIR/serving/torchserve/model-store"
cp "$MAR" "$ROOT_DIR/serving/torchserve/model-store/yolo.mar"
[ -f "$ROOT_DIR/models/releases/$VERSION/best.pt" ] && cp "$ROOT_DIR/models/releases/$VERSION/best.pt" "$ROOT_DIR/models/weights/best.pt"
echo "$VERSION" > "$ROOT_DIR/serving/torchserve/model-store/DEPLOYED_VERSION"

cd "$ROOT_DIR"
T0=$(date +%s)
docker compose restart torchserve
# /ping répond "Healthy" même si le modèle n'a pas pu se charger : on attend un worker READY.
READY=""
for i in $(seq 1 90); do
  READY=$(curl -s http://localhost:8086/models/yolo 2>/dev/null | python3 -c "import sys,json;print(any(w['status']=='READY' for w in json.load(sys.stdin)[0]['workers']))" 2>/dev/null || true)
  [ "$READY" = "True" ] && break
  sleep 1
done
[ "$READY" = "True" ] || { echo "ÉCHEC : aucun worker READY. Rollback : bash scripts/deploy.sh <version précédente>" >&2; exit 1; }
SERVED=$(curl -s http://localhost:8000/model | python3 -c "import sys,json;print(json.load(sys.stdin)['model_version'])")
echo "Version servie : $SERVED (indisponibilité ~$(( $(date +%s) - T0 )) s)"
[ "$SERVED" = "$VERSION" ] || { echo "ÉCHEC : la version servie n'est pas $VERSION" >&2; exit 1; }
echo "OK"
