# TP7 - Rapport : déploiement d'un modèle CV YOLO avec TorchServe

**Yasmine JAOU** - FIA5 - année universitaire 2026-2027 - MLOps (Ing. Mohamed Hedi DJEMAA)

## 1) Modèle utilisé

Deux versions, issues des TPs précédents, sont versionnées dans `models/releases/` avec une fiche `model_card.json` chacune.

| | **v1** (version initiale) | **v2** (mise à jour) |
|---|---|---|
| Source des poids | TP4 : modèle promu en Staging dans le Model Registry MLflow (`yolo-tiny-person` v1, alias `@staging`) | TP6 : meilleur trial Optuna, retenu pour Staging |
| Run MLflow | `yolov8n_e3_sz416_lr0.005_s1` (`00ba7a6b…`) | `optuna_yolo_trial5_e5_img416_lr0.0040` (`6aba45e9…`) |
| Hyperparamètres | YOLOv8n, 3 epochs, 416 px, lr0 0.005 | YOLOv8n, 5 epochs, 416 px, lr0 0.004 |
| Test mAP50 / mAP50-95 | 0.706 / 0.434 | **0.747 / 0.483** |
| Test précision / rappel | 0.755 / 0.591 | **0.833 / 0.702** |
| md5 de `best.pt` | `c804960f…` | `a7a4a96f…` |

- **Les métriques de test sont comparables.** Les deux modèles ont été évalués sur **le même** split de test (10 images, 47 personnes, dataset du TP6).
- **Fichier servi** : `models/weights/best.pt`, qui contient toujours la copie de la version déployée (v1 à la fin du TP, après le rollback).
- **Poids du dépôt de départ remplacés.** Le `best.pt` d'origine était un YOLO11s de 57 Mo, entraîné sur coco128 (80 classes), et non un poids issu de nos runs : le sujet demande d'utiliser nos propres poids.

## 2) Packaging

- **Option utilisée : Docker**, avec l'image officielle `pytorch/torchserve:0.12.0-cpu`. Aucune installation locale n'est nécessaire.
- **Commandes :**
  ```bash
  bash scripts/package_mar_docker.sh v1   # -> serving/torchserve/archives/v1/yolo.mar
  bash scripts/package_mar_docker.sh v2   # -> serving/torchserve/archives/v2/yolo.mar
  ```
- **Résultat : `yolo.mar` généré, oui** (environ 6 Mo par version). Le numéro de version (`--version v1`/`v2`) est inscrit dans le manifeste de l'archive. Le handler le renvoie dans chaque réponse, ce qui permet de vérifier **quel modèle a répondu**.
- **Différences avec le dépôt de départ :**
  - **Image d'origine inutilisable sur Mac.** Le compose utilisait `salahgo/torchserve:latest-cpu`, une image non officielle publiée **uniquement pour amd64**, donc émulée sur un Mac Apple Silicon. Je suis passée à l'image officielle, multi-architecture, épinglée en `0.12.0-cpu` plutôt que `latest`, pour la reproductibilité.
  - **Dépendances installées dans l'image.** `ultralytics==8.4.236` (même version qu'à l'entraînement) et `opencv-python-headless` sont installés dans une image dérivée (`serving/torchserve/Dockerfile`), et non au chargement du modèle (`--requirements-file`). Le chargement prend ainsi 1 s au lieu d'un `pip install` à chaque démarrage, sans réseau, et les versions sont figées.
  - **Le script Docker restait bloqué.** L'entrypoint de l'image se termine par `tail -f /dev/null` : le conteneur de packaging ne se terminait jamais. Corrigé avec `--entrypoint torch-model-archiver`.
  - **Contrôle d'intégrité ajouté.** Le script vérifie maintenant que le handler et les poids archivés sont identiques aux sources (voir les limites, §6).

## 3) Déploiement

```bash
docker compose up -d --build
docker compose ps        # torchserve (healthy), yolo-gateway (healthy)
```

| Service | Port | Rôle |
|---|---|---|
| `torchserve` | 8085 (inférence), 127.0.0.1:8086 (management) | Sert `yolo.mar` ; healthcheck sur `/ping` |
| `yolo-gateway` | 8000 | FastAPI : `POST /predict`, `GET /health`, `GET /model`, docs Swagger sur `/docs`. Démarre une fois TorchServe sain. |

## 4) Tests

- **Test TorchServe : succès.** Voir `docs/captures/01_inference_torchserve.txt`.
- **Test Gateway : succès.** Voir `docs/captures/02_inference_gateway.txt` et la capture Swagger `docs/captures/gateway_swagger_predict.jpg`.
- **Sur `samples/street.jpg`**, la v1 détecte 21 personnes, dont 10 avec une confiance d'au moins 0.5. Visualisation : `docs/captures/detections_v1_v2.png`.

Extrait de la réponse de la **gateway** (contrat stable) :

```json
{
  "model": "yolo",
  "model_version": "v1",
  "backend": "torchserve",
  "latency_ms": 216.0,
  "detections": [
    {"label": "person", "confidence": 0.8425, "box": {"x1": 155.4, "y1": 220.8, "x2": 169.6, "y2": 274.8}},
    "... (20 autres)"
  ]
}
```

Extrait de la réponse **TorchServe** brute, au format propre au handler :

```json
{"model_version": "v1", "image_size": [320, 320], "inference_ms": 456.8,
 "boxes": [{"xyxy": [155.4, 220.8, 169.6, 274.8], "conf": 0.8425, "cls": 0, "name": "person"}, "..."]}
```

**Cas d'erreur** : la gateway répond avec un code clair et ne relaie jamais l'erreur interne du backend.

| Requête | Code HTTP |
|---|---|
| Fichier non-image | 415 |
| Fichier vide | 400 |
| Image corrompue | 400 |
| Backend injoignable | 503 |
| Autre erreur du backend | 502 |

À l'origine, une image corrompue renvoyait **503**, comme si le serveur était en panne, avec la trace TorchServe. Le handler lève maintenant `PredictionException(..., 400)`.

## 5) Redéploiement

- **Nouvelle version de poids : v2** (trial Optuna #5 du TP6), meilleure sur le test sur les 4 métriques.

### a) Procédure du sujet : repackaging, puis redémarrage

```bash
bash scripts/package_mar_docker.sh v2
bash scripts/deploy.sh v2      # copie archives/v2/yolo.mar -> model-store/yolo.mar, puis docker compose restart torchserve
bash scripts/deploy.sh v1      # rollback
```

- **Ce que fait `deploy.sh`** (détail dans `docs/captures/03_redeploiement_rollback.txt`) :
  - il attend qu'un worker soit **READY**, et non le simple `/ping` ;
  - il vérifie via la gateway que la version servie est bien celle demandée ;
  - il restaure aussi `models/weights/best.pt`. Après le rollback, son md5 est de nouveau celui de la v1.
- **Résultat : ça marche, mais avec environ 12 s d'indisponibilité** à chaque bascule. Un client qui interrogeait la gateway en parallèle a reçu des **503** pendant le redémarrage.

### b) Amélioration : bascule à chaud, sans redémarrage

TorchServe sait servir **plusieurs versions d'un même modèle**. `scripts/deploy_hot.sh` utilise l'API de management :

1. il enregistre la v2 **à côté** de la v1 (`POST /models?url=yolo_v2.mar`) ;
2. il attend que son worker soit READY ;
3. il en fait la version par défaut (`PUT /models/yolo/v2/set-default`).

Détail dans `docs/captures/04_bascule_a_chaud.txt` :

| | Restart (procédure du sujet) | Bascule à chaud |
|---|---|---|
| Indisponibilité | environ 12 s, des 503 côté client | **0 requête en échec** |
| Durée du rollback | environ 12 s | **0.3 s** : la v1 est restée chargée |
| Coût | une seule version en mémoire | deux versions en mémoire pendant la transition |

Les deux versions restent appelables explicitement (`/predictions/yolo/v1`, `/predictions/yolo/v2`). C'est la base d'un **canary** ou d'un **test A/B**.

- **À noter : une image ne suffit pas à évaluer un modèle.** Sur `street.jpg`, la v2 détecte 20 personnes, dont 7 au-dessus de 0.5, contre 21 et 10 pour la v1. Elle est pourtant meilleure sur l'ensemble du jeu de test. C'est le rôle du jeu de test, et non d'un smoke test, de décider d'une promotion.

## 6) Discussion

### Pourquoi une gateway rend l'architecture plus agnostique

- **Le client ne connaît que le contrat de la gateway.** Il appelle `POST /predict` avec un fichier et reçoit `{model_version, detections: [{label, confidence, box}]}`. Il ignore tout de TorchServe : son URL `/predictions/yolo`, son format `xyxy`/`cls`, ses ports, ses codes d'erreur.
- **Changer de backend ne touche que l'adaptateur.** Pour passer à ONNX Runtime, KServe ou Triton, il suffit de remplacer la classe `TorchServeBackend` (`api-gateway/app/main.py`). Aucun client n'est modifié.
- **La gateway est l'endroit naturel des fonctions transverses :**
  - validation des entrées : type, taille de 10 Mo maximum, fichier vide ;
  - normalisation des erreurs ;
  - plus tard : authentification, quotas, logs et métriques métier, routage canary entre versions.
- **Le schéma est documenté et typé**, avec Pydantic et OpenAPI sur `/docs`. Un changement non rétro-compatible du contrat se voit donc tout de suite.

### Limites rencontrées

1. **Archive tronquée, sans erreur visible.** Après une modification du handler, le packaging via un volume Docker (OrbStack) a lu une **version périmée et tronquée** du fichier. L'archive était créée sans erreur, mais le worker plantait au chargement (`SyntaxError`). Pire : **`/ping` répondait toujours « Healthy »** et `docker compose` affichait le conteneur comme sain. Deux corrections :
   - **contrôle d'intégrité dans le packaging** : le handler et les poids archivés sont comparés aux sources ;
   - **contrôle de readiness dans le déploiement** : le script exige un worker **READY**, et ne se contente pas de `/ping`.
   Le premier `yolo.mar` de la v2 (5,6 Mo au lieu de 6,0 Mo) était probablement lui aussi tronqué.
2. **Healthcheck sans `curl`.** L'image TorchServe ne contient pas `curl` : le healthcheck est écrit en Python.
3. **Exception inattendue d'Ultralytics.** Ultralytics remplace `PIL.Image.open` par sa propre version, avec un repli HEIF. Une image illisible lève alors `ModuleNotFoundError: pi_heif` au lieu de `UnidentifiedImageError` : le handler intercepte donc toutes les exceptions à cet endroit.
4. **API de management fermée par défaut.** Depuis TorchServe 0.12, l'enregistrement de modèles par API est désactivé (`enable_model_api=false`). Je l'ai activé pour la bascule à chaud, et le port de management n'est publié que sur `127.0.0.1`. En production, ce port doit rester sur un réseau d'administration.
5. **Contraintes de l'environnement :**
   - **CPU uniquement** : environ 200 à 450 ms par image de 320 px, avec 1 worker ;
   - **pas de batching** configuré ;
   - les versions chargées à chaud sont **perdues au redémarrage** (option `--ncs`). Seule la version par défaut est recopiée dans `model-store/yolo.mar`.

### Améliorations possibles

- **Canary ou A/B.** La gateway enverrait par exemple 10 % du trafic vers `/predictions/yolo/v2`. On comparerait la latence, le taux d'erreur et la distribution des confiances, avant un `set-default`. Les deux versions coexistent déjà dans TorchServe.
- **Rollback automatique.** Après un déploiement, un smoke test (nombre de détections ou latence sur des images de référence) déclencherait `deploy_hot.sh <version précédente>` en cas de dégradation.
- **Monitoring.** Brancher les métriques Prometheus de TorchServe (port 8082, déjà actif) et de la gateway sur Grafana. Surveiller la dérive des données : distribution des confiances et nombre de détections par image.
- **Lien avec le Model Registry.** Le déploiement devrait partir de l'alias MLflow `@production` plutôt que d'un fichier copié à la main. La CI packagerait alors l'archive à partir de l'URI `models:/yolo-tiny-person@production`.
- **CI/CD (bonus du sujet).** Un job qui package le `.mar`, construit l'image TorchServe et la publie dans un registre. L'image contiendrait alors le modèle, et un rollback reviendrait à redéployer le tag précédent.
- **Passage à l'échelle et performance :**
  - KServe, ou un `Deployment` Kubernetes en rolling update, avec des sondes de readiness basées sur l'état des workers ;
  - export ONNX ou OpenVINO pour accélérer l'inférence CPU ;
  - plusieurs workers et du batching.
