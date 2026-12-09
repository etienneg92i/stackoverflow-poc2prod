# StackOverflow tag prediction — From PoC to Prod

Prédit automatiquement le tag principal d'une question StackOverflow à partir de son titre.

Données : `stackoverflow_posts.csv` (titre + tags). On garde le tag principal (`tag_position == 0`)
et les 20 tags les plus fréquents (~3 300 posts, 71 % du dataset), split train/test 80/20 stratifié.

## Modèles

| Modèle | Accuracy | F1 macro |
|---|---|---|
| TF-IDF (mots + caractères) + régression logistique | 0.60 | 0.54 |
| BERT v1 (`bert-base-uncased`, 4 epochs) | 0.57 | 0.46 |
| BERT v2 (`bert-base-uncased`, 6 epochs + poids par classe) | 0.57 | 0.53 |

## Modèles livrés

| Modèle | Fichier | Où |
|---|---|---|
| Machine learning (TF-IDF + régression logistique) | `models/girard_etienne_baseline.joblib` | dans le repo |
| Deep learning (BERT v2 fine-tuné) | `girard_etienne_bert.zip` (~400 Mo) | [Release v1.0](https://github.com/etienneg92i/stackoverflow-poc2prod/releases/tag/v1.0) — trop lourd pour git |

Pour utiliser BERT sans le ré-entraîner : télécharger `girard_etienne_bert.zip` depuis la release
et le dézipper dans `models/` (on doit obtenir `models/girard_etienne_bert/model.safetensors`).

## Utilisation

```bash
pip install -r requirements.txt

python -m src.train_baseline   # modèle 1 -> models/girard_etienne_baseline.joblib
python -m src.train_bert       # modèle 2 -> models/girard_etienne_bert/  (~40 min sur CPU)

python -m src.predict "How to parse JSON in Python?"
python -m src.predict --model bert "How to parse JSON in Python?"
python -m src.predict          # mode interactif
```

En Python :

```python
from src.predict import predict_tags
predict_tags("jQuery click event fires twice", model="baseline", top_k=3)
# [('jquery', 0.72), ('javascript', 0.24), ...]
```

## Déploiement

Le modèle est servi par une API FastAPI ([src/api.py](src/api.py)) avec une page de démo.

| Endpoint | Rôle |
|---|---|
| `GET /` | page web : on tape un titre, on obtient le tag et les probabilités |
| `GET /health` | état du service et modèles chargeables |
| `GET /models` | modèles connus, disponibilité et métriques de test |
| `GET /tags` | les 20 tags que l'API sait prédire |
| `POST /predict` | `{"title": "...", "model": "baseline", "top_k": 3}` → tag + top-k |
| `POST /predict/batch` | `{"titles": ["...", "..."], "model": "baseline", "top_k": 3}` (≤ 100 titres) |
| `GET /docs` | documentation Swagger générée automatiquement |

### En local

```bash
pip install -r requirements-dev.txt
pytest -q                          # tests de l'API et de l'app Streamlit
uvicorn src.api:app --reload       # http://127.0.0.1:8000
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How to parse JSON in Python?"}'
# {"title": "...", "model": "baseline", "tag": "python", "predictions": [{"tag": "python", "probability": 0.99}, ...]}
```

BERT est proposé automatiquement si `models/girard_etienne_bert/` et `torch` sont présents.

### Interface Streamlit

[streamlit_app.py](streamlit_app.py) : prédiction d'un titre (avec exemples, top-k en graphe
et comparaison baseline / BERT côte à côte), classement d'un lot de titres (collés ou CSV)
avec export CSV, et onglet présentant les métriques des modèles.

```bash
pip install -r requirements-app.txt
streamlit run streamlit_app.py                                  # modèles chargés dans l'app
API_URL=http://127.0.0.1:8000 streamlit run streamlit_app.py    # passe par l'API FastAPI
```

Si `API_URL` est défini mais que l'API ne répond pas, l'app bascule sur les modèles locaux
et l'indique dans la barre latérale.

### Avec Docker

```bash
docker build -t so-tagger .
docker run -p 8000:8000 so-tagger
```

L'image ne contient que le modèle baseline et ses dépendances (`requirements-api.txt`, sans torch) :
elle reste légère et démarre en quelques secondes. `scikit-learn` y est épinglé sur la version
qui a produit le `.joblib`, sinon le chargement du modèle peut échouer.

### Intégration continue

[.github/workflows/ci.yml](.github/workflows/ci.yml) lance à chaque push / PR :
1. les tests `pytest` ;
2. la construction de l'image Docker, puis un test de fumée (`/health` et une prédiction).

### Mise en ligne (Render)

[render.yaml](render.yaml) décrit le service. Sur [render.com](https://render.com) :
*New → Blueprint*, choisir ce repo. Render construit le Dockerfile, vérifie `/health`
et redéploie à chaque push sur `main`. Le plan gratuit met le service en veille après
15 min d'inactivité : la première requête suivante prend ~30 s.
