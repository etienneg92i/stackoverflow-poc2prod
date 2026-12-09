---
title: StackOverflow Tagger API
emoji: 🏷️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: API FastAPI qui prédit le tag d'une question
---

# StackOverflow Tagger — API

API FastAPI qui prédit le tag principal d'une question StackOverflow à partir de son titre,
parmi les 20 tags les plus fréquents. Deux modèles :

- `baseline` : TF-IDF (mots + caractères) + régression logistique ;
- `bert` : `bert-base-uncased` fine-tuné, poids sur
  [etienneg92i/stackoverflow-tagger-bert](https://huggingface.co/etienneg92i/stackoverflow-tagger-bert).

| Endpoint | Rôle |
|---|---|
| `GET /docs` | documentation interactive (Swagger) |
| `GET /health` | état du service et modèles chargés |
| `GET /models` | modèles et métriques de test |
| `GET /tags` | les 20 tags reconnus |
| `POST /predict` | `{"title": "...", "model": "bert", "top_k": 3}` |
| `POST /predict/batch` | `{"titles": ["...", "..."], "model": "baseline"}` (≤ 100 titres) |

Interface : [etienneg92i/stackoverflow-tagger](https://huggingface.co/spaces/etienneg92i/stackoverflow-tagger).
Code : [github.com/etienneg92i/stackoverflow-poc2prod](https://github.com/etienneg92i/stackoverflow-poc2prod).
