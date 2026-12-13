#!/usr/bin/env bash
# Teste l'inférence directement sur TorchServe puis via la gateway.
set -euo pipefail
IMG="${1:-samples/street.jpg}"
echo "== TorchServe (http://localhost:8085/predictions/yolo)"
curl -sf -X POST http://localhost:8085/predictions/yolo -T "$IMG"
echo
echo "== API Gateway (http://localhost:8000/predict)"
curl -sf -X POST http://localhost:8000/predict -F "file=@$IMG"
echo
echo "OK"
