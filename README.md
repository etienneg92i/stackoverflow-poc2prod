# StackOverflow tag prediction — From PoC to Prod

Prédit automatiquement le tag principal d'une question StackOverflow à partir de son titre.

Données : les CSV de [data/raw/](data/raw/) (titre + tags). On garde le tag principal de chaque
question parmi les 20 tags suivis ([data/tags.json](data/tags.json)), split train/test 80/20
stratifié par fichier source. Voir « Données et réentraînement » plus bas.

## Modèles

Accuracy / F1 macro sur le jeu de test actuel : 1063 titres, dont 654 de 2009 et 409 de 2026.

| Modèle | Données d'entraînement | Global | 2009 | 2026 |
|---|---|---|---|---|
| TF-IDF (mots + caractères) + régression logistique | 2009 + 2026 | **0.58** / **0.53** | **0.59** / **0.55** | **0.56** / **0.31** |
| BERT v1 (`bert-base-uncased`, 4 epochs) | 2009 | 0.49 / 0.39 | 0.58 / 0.46 | 0.36 / 0.21 |
| BERT v2 (`bert-base-uncased`, 6 epochs + poids par classe) | 2009 | 0.50 / 0.47 | 0.57 / 0.53 | 0.38 / 0.22 |
| BERT v2 en ONNX int8 (servi en ligne) | 2009 | 0.49 / 0.46 | 0.56 / 0.52 | 0.37 / 0.21 |

Le baseline est réentraîné automatiquement quand des données sont ajoutées (voir « Données et
réentraînement »). BERT ne l'est pas : il n'a vu que les données 2009, d'où son retard sur les
questions 2026. Sur les seules données 2009, les deux approches sont proches. Avant l'ajout des
données 2026, le baseline faisait 0.60 / 0.54 sur 2009, mais seulement 0.35 / 0.21 sur 2026.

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

### Données et réentraînement

Ajouter des données = déposer un CSV dans [data/raw/](data/raw/) et ouvrir une PR.

| Fichier | Format | Tag principal |
|---|---|---|
| `stackoverflow_posts.csv` (2009) | `post_id,tag_name,tag_id,tag_position,title`, une ligne par tag | `tag_position == 0` |
| `stackoverflow_questions_2026.csv` | `question;tag1;…;tag5` | `tag1` |

Le format et le séparateur sont détectés à partir de l'en-tête ([src/data.py](src/data.py)).

- **Tags figés** : les 20 tags prédits sont listés dans [data/tags.json](data/tags.json). C'est
  le contrat de l'API et de la tête de BERT, donc les lignes dont le tag principal n'en fait
  pas partie sont ignorées. Changer cette liste est une décision volontaire, qui impose de
  réentraîner BERT.
- **Split stable** : le split 80/20 est fait fichier par fichier, avec une graine fixe. Ajouter
  un fichier ne change donc jamais le jeu de test des fichiers existants : les métriques
  restent comparables, et le split de `stackoverflow_posts.csv` est identique à celui
  d'origine.
- **Pas de fuite** : un titre déjà présent dans un fichier précédent est ignoré, pour qu'une
  même question ne se retrouve pas à la fois en train et en test.

```bash
python -m src.validate_data                         # contrôle des CSV (format, vides, doublons, tags)
python -m src.train_baseline --out candidate        # entraîne un candidat sans toucher à models/
python -m src.evaluate --candidate candidate --production models   # compare sur le même jeu de test
```

Le cycle complet est orchestré par **Airflow** ([airflow/README.md](airflow/README.md)) :

1. **`stackoverflow_ingest`** (chaque semaine) récupère les nouvelles questions des 20 tags
   via l'API Stack Exchange et ouvre une PR de données. Ajouter un CSV à la main dans une PR
   marche aussi.
2. **PR qui modifie `data/`** : [retrain.yml](.github/workflows/retrain.yml) valide les
   données, entraîne un candidat, le compare au modèle en production et poste le rapport
   (scores globaux et par source) en commentaire de la PR.
3. **Après la fusion**, **`stackoverflow_retrain`** (chaque jour, ne fait rien si les données
   n'ont pas changé) réentraîne le baseline et BERT, compare chaque candidat au modèle en
   production, puis ouvre une PR avec ceux qui ne régressent pas. Pour BERT, les poids ONNX
   sont publiés dans une nouvelle release et la PR met à jour le Dockerfile.
4. **Fusion de cette PR** : la CI tourne, puis Render redéploie une fois les vérifications
   passées. **`stackoverflow_monitor`** vérifie chaque matin que l'API en ligne répond
   correctement et sert bien les modèles de `main`.

```bash
docker compose -f airflow/docker-compose.yml up --build -d   # interface : http://localhost:8080
```

Critère de promotion : le candidat est rejeté s'il perd plus de 0,01 d'accuracy ou de F1
macro au global, ou plus de 0,03 d'accuracy sur une source d'au moins 100 exemples de test.
Le second critère empêche les nouvelles données de faire oublier les anciennes.

Sans Airflow, le lancement manuel de [retrain.yml](.github/workflows/retrain.yml)
(*Run workflow*) entraîne le baseline et ouvre la PR du nouveau modèle. Il lance aussi la CI
sur sa branche : une PR ouverte avec `GITHUB_TOKEN` ne la déclenche pas d'elle-même, et
GitHub affiche seulement un run vide en échec (« workflow file issue »), qu'on peut ignorer.
BERT à la main : `python -m src.train_bert`, `python -m src.export_onnx`, puis publier le
`.onnx` dans une release et mettre à jour `ARG BERT_ONNX_URL` du Dockerfile.

### Intégration continue

[.github/workflows/ci.yml](.github/workflows/ci.yml) lance à chaque push / PR :
1. les tests `pytest` et la validation des données ;
2. la construction de l'image Docker, puis un test de fumée (`/health`, une prédiction par modèle).

[.github/workflows/airflow.yml](.github/workflows/airflow.yml), quand l'orchestration ou le
code change : chargement des DAG, run réel de `stackoverflow_retrain` (baseline, sans
publication) et construction de l'image Airflow.

### Mise en ligne (Render)

**App : https://stackoverflow-tagger-app.onrender.com**
— API : https://stackoverflow-tagger.onrender.com (doc : [/docs](https://stackoverflow-tagger.onrender.com/docs))

[render.yaml](render.yaml) décrit deux services (plan gratuit, 512 Mo de RAM chacun) :

- `stackoverflow-tagger` : l'API FastAPI avec les deux modèles ([Dockerfile](Dockerfile)),
  health check `/health` ;
- `stackoverflow-tagger-app` : l'interface Streamlit
  ([Dockerfile.app](Dockerfile.app)), qui appelle l'API via `API_URL`.

Sur [render.com](https://render.com) : *New → Blueprint*, choisir ce repo. Render construit
les images et redéploie à chaque push sur `main`, une fois la CI GitHub passée
(`autoDeployTrigger: checksPass`). Si l'URL attribuée à l'API n'est pas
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
  modèle d'origine sur 95 % du jeu de test 2009, accuracy 0.56 (contre 0.57), F1 macro 0.52 (contre 0.53).
  Tout quantifier donnerait 110 Mo mais seulement 83 % d'accord.

```bash
pip install onnx                    # en plus de requirements.txt, pour l'export
python -m src.export_onnx           # -> models/girard_etienne_bert_onnx/ + bert_onnx_metrics.json
cp models/girard_etienne_bert_onnx/model.int8.onnx girard_etienne_bert.int8.onnx
gh release upload v1.0 girard_etienne_bert.int8.onnx --clobber   # fichier lu par le Dockerfile
```

En local, si les poids d'origine et torch sont présents, l'API sert BERT avec torch ; sinon
elle utilise la version ONNX.
