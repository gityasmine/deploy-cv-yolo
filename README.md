# TP7 - Déploiement d'un modèle CV YOLO avec TorchServe

**Yasmine JAOU** - FIA5 - année universitaire 2026-2027 - MLOps (Ing. Mohamed Hedi DJEMAA)

Ce TP sert un modèle YOLOv8n de détection de personnes, entraîné aux TP4 et TP6, avec **TorchServe**. Le modèle est exposé derrière une **API Gateway FastAPI** au contrat stable. Le TP simule aussi un **redéploiement v1 → v2** et un **rollback**, de deux façons : par redémarrage, et à chaud.

- **Compte-rendu** : [`reports/tp7_report.md`](reports/tp7_report.md)
- **Captures** : [`docs/captures/`](docs/captures/)

```
client ──HTTP──▶ yolo-gateway :8000  (FastAPI, contrat stable : POST /predict, GET /health, GET /model, /docs)
                      │  adaptateur TorchServeBackend (seule partie liée au backend)
                      ▼
                 torchserve :8085 inférence  /predictions/yolo[/v1|/v2]
                            127.0.0.1:8086 management (versions, set-default)
                      ▲
           model-store/yolo.mar  ◀── archives/v1|v2/yolo.mar ◀── models/releases/v1|v2/best.pt
```

## Versions du modèle

| Version | Origine | Test mAP50-95 | Test rappel |
|---|---|---|---|
| `v1` | TP4, modèle en Staging dans le Model Registry MLflow (3 epochs, 416 px) | 0.434 | 0.591 |
| `v2` | TP6, meilleur trial Optuna (5 epochs, 416 px, lr0 0.004) | **0.483** | **0.702** |

Chaque version a ses poids et une fiche `model_card.json` dans `models/releases/<v>/`. `models/weights/best.pt` contient la copie de la version déployée.

## Démarrage rapide

Pré-requis : Docker. Avec OrbStack, ajouter `export PATH="$HOME/.orbstack/bin:$PATH"`.

```bash
# 1) Packager les archives TorchServe (via Docker, image officielle pytorch/torchserve:0.12.0-cpu)
bash scripts/package_mar_docker.sh v1
bash scripts/package_mar_docker.sh v2

# 2) Déployer la v1 et lancer la stack
mkdir -p serving/torchserve/model-store
cp serving/torchserve/archives/v1/yolo.mar serving/torchserve/model-store/yolo.mar
docker compose up -d --build
docker compose ps                     # torchserve et yolo-gateway : healthy

# 3) Tester
curl -X POST http://localhost:8085/predictions/yolo -T samples/street.jpg     # TorchServe direct
curl -X POST http://localhost:8000/predict -F "file=@samples/street.jpg"      # via la gateway
bash scripts/smoke_test.sh                                                    # les deux
```

Le premier `docker compose up --build` construit l'image TorchServe avec Ultralytics, ce qui prend quelques minutes. Les démarrages suivants prennent environ 15 s. La documentation interactive de la gateway est sur http://localhost:8000/docs.

## Redéploiement et rollback

**a) Procédure du sujet** : remplacer l'archive, puis redémarrer TorchServe. Indisponibilité d'environ 12 s.

```bash
bash scripts/deploy.sh v2      # v1 -> v2
bash scripts/deploy.sh v1      # rollback
```

**b) Bascule à chaud** : l'API de management charge la nouvelle version à côté de l'ancienne, puis en fait la version par défaut. Aucune requête en échec, et le rollback prend 0,3 s.

```bash
bash scripts/deploy_hot.sh v2
bash scripts/deploy_hot.sh v1  # rollback : v1 est toujours chargée
curl -X POST http://localhost:8085/predictions/yolo/v2 -T samples/street.jpg   # appel explicite d'une version
```

Les deux scripts vérifient trois choses :
- un worker est **READY** (`/ping` reste « Healthy » même si le modèle a échoué à se charger) ;
- la gateway sert bien la version demandée ;
- `models/weights/best.pt` contient les poids de la version déployée.

## Contrat de l'API Gateway

| Route | Réponse |
|---|---|
| `POST /predict` (multipart `file`) | `{model, model_version, backend, latency_ms, detections: [{label, confidence, box: {x1, y1, x2, y2}}]}` |
| `GET /health` | `{"status": "ok", "backend": "torchserve"}`, ou 503 si le backend est indisponible |
| `GET /model` | Version servie et nombre de workers |

| Erreur | Code HTTP |
|---|---|
| Type de fichier non supporté | 415 |
| Fichier vide ou image illisible | 400 |
| Image de plus de 10 Mo | 413 |
| Backend indisponible | 503 |
| Autre erreur du backend | 502 |

Les erreurs internes de TorchServe ne sont jamais relayées au client.

## Changements par rapport au dépôt de départ

- **Image TorchServe officielle.** `salahgo/torchserve:latest-cpu`, image non officielle et amd64 seulement, est remplacée par `pytorch/torchserve:0.12.0-cpu`, multi-architecture et épinglée. Ultralytics 8.4.236 est installé **dans l'image** (`serving/torchserve/Dockerfile`), et non à chaque chargement du modèle.
- **Packaging :**
  - correction du script Docker, qui ne se terminait jamais (entrypoint en `tail -f`) ;
  - versions `v1`/`v2` inscrites dans l'archive ;
  - contrôle d'intégrité de l'archive.
- **Handler :**
  - renvoie la version du modèle ;
  - utilise l'`imgsz` d'entraînement ;
  - gère des batchs de plusieurs requêtes ;
  - répond 400 pour une image illisible.
- **Gateway :**
  - contrat typé (Pydantic, OpenAPI) et adaptateur de backend isolé ;
  - routes `/model` et `/health` reliées à l'état réel du backend ;
  - validation des entrées et erreurs normalisées ;
  - conteneur non-root, healthcheck, dépendances épinglées.
- **Compose :**
  - healthchecks ;
  - la gateway démarre une fois TorchServe sain ;
  - port de management restreint à `127.0.0.1` ;
  - `restart: unless-stopped`.
- **Poids :** le `best.pt` fourni (YOLO11s coco128, 57 Mo) est remplacé par nos propres modèles v1 et v2.

## Arborescence

```
api-gateway/            FastAPI (contrat stable + adaptateur TorchServe)
serving/torchserve/     Dockerfile, handler, config.properties, archives/<v>/yolo.mar (générés), model-store/ (déployé)
models/releases/<v>/    best.pt + model_card.json par version ; models/weights/best.pt = version déployée
scripts/                package_mar_docker.sh, package_mar.sh/.ps1, deploy.sh, deploy_hot.sh, smoke_test.sh
tools/                  draw_detections.py (visualisation v1/v2)
docs/captures/          sorties des tests, redéploiement, bascule à chaud, captures Swagger et détections
reports/tp7_report.md   compte-rendu
```
