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
| BERT v2 en ONNX int8 (servi en ligne) | `girard_etienne_bert.int8.onnx` (~195 Mo) | [Release v1.0](https://github.com/etienneg92i/stackoverflow-poc2prod/releases/tag/v1.0) ; tokenizer et labels dans `models/girard_etienne_bert_onnx/` |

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

L'image sert les deux modèles sans torch ni scikit-learn (voir « Mise en ligne » ci-dessous) ;
les poids BERT ONNX sont téléchargés depuis la release GitHub pendant le build.
[Dockerfile.app](Dockerfile.app) construit l'interface Streamlit.

### Intégration continue

[.github/workflows/ci.yml](.github/workflows/ci.yml) lance à chaque push / PR :
1. les tests `pytest` ;
2. la construction de l'image Docker, puis un test de fumée (`/health`, une prédiction par modèle).

### Mise en ligne (Render)

**App : https://stackoverflow-tagger-app.onrender.com**
— API : https://stackoverflow-tagger.onrender.com (doc : [/docs](https://stackoverflow-tagger.onrender.com/docs))

[render.yaml](render.yaml) décrit deux services (plan gratuit, 512 Mo de RAM chacun) :

- `stackoverflow-tagger` : l'API FastAPI avec les deux modèles ([Dockerfile](Dockerfile)),
  health check `/health` ;
- `stackoverflow-tagger-app` : l'interface Streamlit
  ([Dockerfile.app](Dockerfile.app)), qui appelle l'API via `API_URL`.

Sur [render.com](https://render.com) : *New → Blueprint*, choisir ce repo. Render construit
les images et redéploie à chaque push sur `main`. Si l'URL attribuée à l'API n'est pas
`https://stackoverflow-tagger.onrender.com`, corriger `API_URL` du service app.
Le plan gratuit met les services en veille après 15 min d'inactivité : la première requête
suivante prend ~30-60 s (l'app utilise alors son modèle embarqué si l'API dort encore).

Pour tenir dans 512 Mo, l'image de l'API n'installe ni torch ni scikit-learn
([requirements-serve.txt](requirements-serve.txt)) : ~380 Mo au repos, ~430 Mo en pointe.

- **Baseline** : version numpy pur du pipeline ([src/portable.py](src/portable.py)), prédictions
  identiques au `.joblib`.
- **BERT** : exporté en ONNX et quantifié en int8 par
  [src/export_onnx.py](src/export_onnx.py), puis servi par `onnxruntime` + `tokenizers`.
  Les projections de sortie des FFN restent en fp32 : 195 Mo au lieu de 438, même tag que le
  modèle d'origine sur 95 % du jeu de test, accuracy 0.56 (contre 0.57), F1 macro 0.52 (contre 0.53).
  Tout quantifier donnerait 110 Mo mais seulement 83 % d'accord.

```bash
pip install onnx                    # en plus de requirements.txt, pour l'export
python -m src.export_onnx           # -> models/girard_etienne_bert_onnx/ + bert_onnx_metrics.json
cp models/girard_etienne_bert_onnx/model.int8.onnx girard_etienne_bert.int8.onnx
gh release upload v1.0 girard_etienne_bert.int8.onnx --clobber   # fichier lu par le Dockerfile
```

En local, si les poids d'origine et torch sont présents, l'API sert BERT avec torch ; sinon
elle utilise la version ONNX.
