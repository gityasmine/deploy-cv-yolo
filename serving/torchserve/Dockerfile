# Image TorchServe officielle (CPU, multi-arch : amd64 ET arm64) + dépendances du handler.
# Les dépendances sont installées dans l'image plutôt qu'au chargement du modèle
# (install_py_dep_per_model) : redémarrage et rollback en quelques secondes, sans
# accès réseau, et versions identiques à celles utilisées pour entraîner les poids.
FROM pytorch/torchserve:0.12.0-cpu

USER root
COPY requirements.txt /tmp/requirements.txt
# ultralytics tire opencv-python (besoin de libGL) : on le remplace par la variante headless.
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
 && pip uninstall -y opencv-python \
 && pip install --no-cache-dir "opencv-python-headless==4.10.0.84" \
 && rm /tmp/requirements.txt
USER model-server

# Ultralytics : pas de vérification de mise à jour ni de télémétrie.
ENV YOLO_OFFLINE=1 \
    YOLO_CONFIG_DIR=/home/model-server/.config/Ultralytics
RUN mkdir -p $YOLO_CONFIG_DIR && python -c "from ultralytics import settings; settings.update({'sync': False})"
