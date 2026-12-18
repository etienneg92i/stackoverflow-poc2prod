# Orchestration avec Airflow

Variante Airflow 3 de la chaîne qui tourne sur GitHub Actions (ingest.yml, retrain.yml,
monitor.yml) : mêmes étapes, même code (`src/pipeline/`), plus le réentraînement de BERT,
trop long pour un runner GitHub. Elle demande Docker. La CI
([airflow.yml](../.github/workflows/airflow.yml)) charge les DAG et exécute le DAG de
réentraînement à chaque changement, ce qui la garde opérationnelle.

```
            stackoverflow_ingest (hebdo)            stackoverflow_retrain (quotidien)
API Stack Exchange ──► CSV ──► PR de données ──► main ──► baseline + BERT ──► PR de modèle ──► main ──► Render
                                    │                        candidats                │
                              CI + retrain.yml           comparés à la prod      CI (tests, Docker)
                             (rapport en commentaire)                                  │
                                                     stackoverflow_monitor (quotidien) ◄┘ contrôle la prod
```

Rien n'arrive en production sans PR : Airflow propose, la fusion (après la CI) décide.

| DAG | Planning | Rôle |
|---|---|---|
| `stackoverflow_ingest` | chaque semaine | Récupère les nouvelles questions des 20 tags via l'API Stack Exchange depuis le dernier fichier ingéré, garde celles dont le tag principal est suivi et dont le titre est nouveau, valide les données, puis ouvre une PR `data/ingest-…` avec le CSV. En dessous de `min_rows` (200) questions, rien n'est publié et la fenêtre s'élargit au run suivant. |
| `stackoverflow_retrain` | chaque jour | Ne fait rien si les données n'ont pas changé : l'empreinte de `data/` est comparée à celle enregistrée dans les métriques de chaque modèle. Sinon, entraîne un candidat baseline et un candidat BERT, les compare aux modèles en production sur le même jeu de test (`src.evaluate`, mêmes critères que la CI), puis ouvre une PR avec les candidats promus. |
| `stackoverflow_monitor` | chaque jour à 7 h | Vérifie que l'API Render répond, que les deux modèles prédisent correctement et que les métriques servies sont celles de `main`. Sinon, le dernier modèle fusionné n'est pas en ligne. |

Paramètres de `stackoverflow_retrain` (bouton *Trigger* avec configuration) : `force`
(réentraîner même sans nouvelles données), `train_bert` (BERT prend ~1 h sur CPU),
`bert_epochs`, `publish`.

**BERT** : l'image de l'API télécharge les poids ONNX depuis une release GitHub, trop lourds
pour git. Un BERT promu est publié dans une nouvelle release `bert-AAAAMMJJ-HHMM`, avec le
modèle torch en zip. La PR fait pointer `ARG BERT_ONNX_URL` du [Dockerfile](../Dockerfile)
sur cette release : la production ne change qu'à la fusion.

## Lancer

Il faut Docker, avec ~6 Go de RAM pour entraîner BERT.

```bash
cp airflow/.env.example airflow/.env        # puis renseigner GITHUB_TOKEN (voir ci-dessous)
docker compose -f airflow/docker-compose.yml up --build -d
```

L'interface est sur http://localhost:8080. Elle n'est accessible que depuis cette machine,
sans mot de passe. Les DAG sont en pause au départ : les activer dans l'interface, ou lancer
un run à la main avec *Trigger*.

**Jeton GitHub** : créer un jeton *fine-grained* limité à ce dépôt, avec les permissions
*Contents* et *Pull requests* en lecture et écriture. Sans jeton, tout tourne quand même,
mais les candidats et les CSV restent dans le volume (`/opt/airflow/work/runs/`) au lieu
d'être publiés. Avec un jeton personnel, contrairement au `GITHUB_TOKEN` d'Actions, les PR
ouvertes par Airflow déclenchent normalement la CI.

## Organisation

- [dags/](dags/) : les trois DAG. Ils sont courts : chaque tâche appelle une fonction de
  [src/pipeline/](../src/pipeline/), testée sans Airflow (`tests/test_pipeline.py`).
- **Copie de travail** : chaque DAG travaille sur sa propre copie du dépôt, remise sur `main`
  au début de chaque run. Les étapes ML s'exécutent donc sur le code et les données
  fusionnés, jamais sur des fichiers modifiés localement. Le dépôt local est monté en lecture
  seule, seulement pour les DAG et `src/pipeline`.
- **Deux environnements Python** dans l'image : celui d'Airflow, et `/opt/ml` pour les
  étapes ML (`SO_PYTHON`, [requirements-ml.lock](../requirements-ml.lock)). Airflow impose
  une version de scikit-learn différente de celle qui a produit le modèle.
- **Résultats d'un run** dans le volume, sous `work/runs/<dag>/<run>/` : modèles candidats,
  verdicts JSON (`verdict_baseline.json`, `verdict_bert.json`), CSV ingéré.

La CI ([airflow.yml](../.github/workflows/airflow.yml)) charge les DAG, exécute
`stackoverflow_retrain` pour de vrai (baseline seul, sans publication) et construit l'image.

## Avec GitHub Actions

Si Airflow tourne en plus des workflows GitHub, désactiver ingest.yml et monitor.yml, qui
font le même travail. Côté baseline, retrain.yml et `stackoverflow_retrain` proposeraient
chacun une PR : garder celle d'Airflow, qui inclut BERT.
