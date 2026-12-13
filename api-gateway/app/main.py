"""API Gateway : contrat d'inférence stable, indépendant du backend de serving.

Le client n'appelle QUE la gateway (POST /predict, GET /health, GET /model).
La gateway traduit vers le backend (ici TorchServe) et normalise la réponse :
changer de backend (ONNX Runtime, KServe, TF Serving...) ne change que la classe
`TorchServeBackend`, pas le contrat vu par les clients.
"""
import logging
import os
import time
from typing import List

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

TORCHSERVE_URL = os.getenv("TORCHSERVE_URL", "http://localhost:8085")
TORCHSERVE_MGMT_URL = os.getenv("TORCHSERVE_MGMT_URL", "http://localhost:8086")
MODEL_NAME = os.getenv("MODEL_NAME", "yolo")
TIMEOUT_S = float(os.getenv("BACKEND_TIMEOUT_S", "30"))
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}


# ---------- Contrat public (stable) ----------
class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    label: str
    confidence: float
    box: Box


class PredictResponse(BaseModel):
    model: str
    model_version: str
    backend: str
    latency_ms: float
    detections: List[Detection]


# ---------- Adaptateur backend ----------
class TorchServeBackend:
    name = "torchserve"

    def predict(self, image: bytes) -> tuple[str, List[Detection]]:
        r = requests.post(f"{TORCHSERVE_URL}/predictions/{MODEL_NAME}", data=image,
                          headers={"Content-Type": "application/octet-stream"}, timeout=TIMEOUT_S)
        if r.status_code == 400:
            raise HTTPException(status_code=400, detail="image illisible (JPEG, PNG ou WebP attendu)")
        if r.status_code != 200:
            # on ne relaie pas l'erreur interne du backend au client
            raise HTTPException(status_code=502, detail=f"erreur du backend d'inférence (HTTP {r.status_code})")
        out = r.json()
        dets = [Detection(label=b["name"], confidence=b["conf"],
                          box=Box(x1=b["xyxy"][0], y1=b["xyxy"][1], x2=b["xyxy"][2], y2=b["xyxy"][3]))
                for b in out.get("boxes", [])]
        return out.get("model_version", "unknown"), dets

    def health(self) -> bool:
        try:
            return requests.get(f"{TORCHSERVE_URL}/ping", timeout=3).json().get("status") == "Healthy"
        except requests.RequestException:
            return False

    def model_info(self) -> dict:
        r = requests.get(f"{TORCHSERVE_MGMT_URL}/models/{MODEL_NAME}", timeout=5)
        r.raise_for_status()
        info = r.json()[0]
        return {"model": info["modelName"], "model_version": info["modelVersion"],
                "workers": len(info.get("workers", [])), "backend": self.name}


log = logging.getLogger("uvicorn.error")
backend = TorchServeBackend()
app = FastAPI(title="YOLO Gateway", version="2.0",
              description="Détection de personnes (YOLOv8n). Contrat stable, backend interchangeable.")


@app.get("/health")
def health():
    ok = backend.health()
    if not ok:
        raise HTTPException(status_code=503, detail={"status": "degraded", "backend": backend.name})
    return {"status": "ok", "backend": backend.name}


@app.get("/model")
def model():
    try:
        return backend.model_info()
    except requests.RequestException as e:
        log.warning("backend injoignable (/model) : %s", e)
        raise HTTPException(status_code=503, detail="backend d'inférence indisponible")


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"type non supporté : {file.content_type}")
    image = file.file.read(MAX_IMAGE_BYTES + 1)
    if not image:
        raise HTTPException(status_code=400, detail="fichier vide")
    if len(image) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image > 10 Mo")
    t0 = time.perf_counter()
    try:
        version, dets = backend.predict(image)
    except requests.RequestException as e:
        log.warning("backend injoignable (/predict) : %s", e)  # détail dans les logs, pas chez le client
        raise HTTPException(status_code=503, detail="backend d'inférence indisponible")
    return PredictResponse(model=MODEL_NAME, model_version=version, backend=backend.name,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1), detections=dets)
