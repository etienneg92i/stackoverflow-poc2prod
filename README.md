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
| BERT v2 en ONNX int8 (servi en ligne) | `onnx/model.int8.onnx` (~195 Mo) | [Hub](https://huggingface.co/etienneg92i/stackoverflow-tagger-bert/tree/main/onnx) ; tokenizer et labels dans `models/girard_etienne_bert_onnx/` |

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

### Mise en ligne (Hugging Face)

**App : https://huggingface.co/spaces/etienneg92i/stackoverflow-tagger**

| Dépôt | Rôle |
|---|---|
| [Space `stackoverflow-tagger`](https://huggingface.co/spaces/etienneg92i/stackoverflow-tagger) | l'app Streamlit, exécutée dans le navigateur |
| [Modèle `stackoverflow-tagger-bert`](https://huggingface.co/etienneg92i/stackoverflow-tagger-bert) | poids du BERT fine-tuné |

Sur le plan gratuit, Hugging Face n'héberge plus que des Spaces *statiques* (les Spaces
Docker et Gradio demandent un abonnement PRO). L'app est donc servie comme un site statique et
exécutée par [stlite](https://github.com/whitphx/stlite) : Python (Pyodide/WebAssembly) et
Streamlit tournent dans le navigateur du visiteur, sans serveur.

- Le modèle baseline y tourne en **numpy pur** ([src/portable.py](src/portable.py)) : vocabulaire,
  IDF et coefficients exportés du pipeline scikit-learn, prédictions identiques (écart max
  ~1e-15, vérifié par `python -m src.portable` et [tests/test_portable.py](tests/test_portable.py)).
  Pas besoin de télécharger scikit-learn/scipy dans le navigateur.
- BERT ne tourne pas dans le navigateur : il est servi par l'API (en local, ou en ONNX sur
  Render) et publié sur le Hub.
- Premier chargement ~15-20 s (Python + Streamlit), puis prédictions instantanées.

```bash
python -c "from huggingface_hub import login; login()"   # token avec droit d'écriture
python -m src.portable             # après un ré-entraînement du baseline
python deploy/deploy_hf.py         # construit dist/space/ et publie modèle + Space
python deploy/build_static.py      # construire seulement ; tester avec :
python -m http.server -d dist/space 8600
```

[deploy/api/](deploy/api/) et [deploy/app/](deploy/app/) contiennent la variante serveur (deux
Spaces Docker : API FastAPI avec BERT + Streamlit qui l'appelle), publiable avec
`python deploy/deploy_hf.py --only api app` sur un compte PRO.

### Mise en ligne (Render)

**App : https://stackoverflow-tagger-app.onrender.com**
— API : https://stackoverflow-tagger.onrender.com (doc : [/docs](https://stackoverflow-tagger.onrender.com/docs))

[render.yaml](render.yaml) décrit deux services (plan gratuit, 512 Mo de RAM chacun) :

- `stackoverflow-tagger` : l'API FastAPI avec les deux modèles ([Dockerfile](Dockerfile)),
  health check `/health` ;
- `stackoverflow-tagger-app` : l'interface Streamlit
  ([deploy/render/Dockerfile.app](deploy/render/Dockerfile.app)), qui appelle l'API via `API_URL`.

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
python deploy/deploy_hf.py --only model   # publie onnx/model.int8.onnx sur le Hub (lu au build)
```

En local, si les poids d'origine et torch sont présents, l'API sert BERT avec torch ; sinon
elle utilise la version ONNX.
