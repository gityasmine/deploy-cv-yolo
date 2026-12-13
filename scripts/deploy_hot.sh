#!/usr/bin/env bash
# Bascule de version À CHAUD, sans redémarrage (API de management TorchServe) :
#   bash scripts/deploy_hot.sh v2   # enregistre v2 à côté de v1, attend un worker READY, puis en fait la version par défaut
#   bash scripts/deploy_hot.sh v1   # rollback : v1 est toujours chargée -> bascule immédiate
# La version par défaut est aussi recopiée dans model-store/yolo.mar : elle est conservée si TorchServe redémarre.
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION="${1:?usage: deploy_hot.sh <version>}"
MGMT="${TORCHSERVE_MGMT:-http://localhost:8086}"
STORE="$ROOT_DIR/serving/torchserve/model-store"
MAR="$ROOT_DIR/serving/torchserve/archives/$VERSION/yolo.mar"
[ -f "$MAR" ] || { echo "ERREUR : $MAR absent (scripts/package_mar_docker.sh $VERSION)" >&2; exit 1; }

versions() { curl -s "$MGMT/models/yolo/all" | python3 -c "import sys,json;print(' '.join(m['modelVersion'] for m in json.load(sys.stdin)))"; }
ready()    { curl -s "$MGMT/models/yolo/$1" | python3 -c "import sys,json;print(any(w['status']=='READY' for w in json.load(sys.stdin)[0]['workers']))" 2>/dev/null || echo False; }

echo "Versions chargées : $(versions)"
if ! versions | tr ' ' '\n' | grep -qx "$VERSION"; then
  cp "$MAR" "$STORE/yolo_$VERSION.mar"
  echo "Enregistrement de $VERSION..."
  curl -sf -X POST "$MGMT/models?url=yolo_$VERSION.mar&initial_workers=1&synchronous=true" >/dev/null
fi
for i in $(seq 1 90); do [ "$(ready "$VERSION")" = "True" ] && break; sleep 1; done
[ "$(ready "$VERSION")" = "True" ] || { echo "ÉCHEC : $VERSION n'a pas de worker READY, la version par défaut est inchangée" >&2; exit 1; }

curl -sf -X PUT "$MGMT/models/yolo/$VERSION/set-default" >/dev/null
cp "$MAR" "$STORE/yolo.mar"; echo "$VERSION" > "$STORE/DEPLOYED_VERSION"
[ -f "$ROOT_DIR/models/releases/$VERSION/best.pt" ] && cp "$ROOT_DIR/models/releases/$VERSION/best.pt" "$ROOT_DIR/models/weights/best.pt"

SERVED=$(curl -s http://localhost:8000/model | python3 -c "import sys,json;print(json.load(sys.stdin)['model_version'])")
echo "Version par défaut : $SERVED (versions chargées : $(versions))"
[ "$SERVED" = "$VERSION" ] || { echo "ÉCHEC : la gateway sert $SERVED" >&2; exit 1; }
echo "OK"
