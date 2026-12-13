"""Handler TorchServe pour un modèle YOLOv8 (Ultralytics).

Le poids `best.pt` est embarqué dans l'archive .mar (--extra-files) ; la version
de l'archive (--version v1 / v2) est renvoyée dans chaque réponse, ce qui permet de
vérifier QUEL modèle a répondu après un redéploiement ou un rollback.
"""
import io
import os

from PIL import Image
from ts.torch_handler.base_handler import BaseHandler
from ts.utils.util import PredictionException
from ultralytics import YOLO

CONF_THRESHOLD = float(os.environ.get("YOLO_CONF", "0.25"))


class YoloHandler(BaseHandler):
    def initialize(self, ctx):
        self.manifest = ctx.manifest
        model_dir = ctx.system_properties.get("model_dir")
        weights = os.path.join(model_dir, "best.pt")
        if not os.path.exists(weights):  # repli : premier .pt de l'archive
            weights = next(os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".pt"))
        self.model = YOLO(weights)
        self.imgsz = int(self.model.overrides.get("imgsz", 640))  # taille d'entraînement
        self.model_version = self.manifest.get("model", {}).get("modelVersion", "unknown")
        self.initialized = True

    def preprocess(self, data):
        images = []
        for req in data:  # un élément par requête du batch
            image_bytes = req.get("body") or req.get("data")
            if not image_bytes:
                raise PredictionException("Aucune image dans la requête", 400)
            try:
                images.append(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
            except Exception:  # Ultralytics patche Image.open (repli HEIF) : l'erreur n'est pas toujours un OSError
                # erreur du client -> 400 (et non 503 : le serveur va bien)
                raise PredictionException("Image illisible (JPEG, PNG ou WebP attendu)", 400)
        return images

    def inference(self, inputs):
        return self.model(inputs, imgsz=self.imgsz, conf=CONF_THRESHOLD, verbose=False)

    def postprocess(self, inference_output):
        outputs = []
        for r in inference_output:
            boxes = [{
                "xyxy": [round(float(x), 1) for x in b.xyxy[0].tolist()],
                "conf": round(float(b.conf[0]), 4),
                "cls": int(b.cls[0]),
                "name": r.names[int(b.cls[0])],
            } for b in r.boxes]
            outputs.append({
                "model_version": self.model_version,
                "image_size": list(r.orig_shape[::-1]),  # [largeur, hauteur]
                "inference_ms": round(r.speed.get("inference", 0.0), 1),
                "boxes": boxes,
            })
        return outputs
