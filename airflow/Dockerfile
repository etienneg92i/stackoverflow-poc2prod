# Airflow 3 + environnement des étapes ML, pour docker-compose.yml (construit depuis la racine).
#
# Deux environnements Python :
# - celui d'Airflow (image officielle) exécute les DAG et src/pipeline (httpx, pandas) ;
# - /opt/ml exécute les étapes ML (python -m src.train_baseline, train_bert, export_onnx,
#   evaluate) : scikit-learn y reste à la version qui a produit le modèle (Airflow en impose
#   une autre), torch en version CPU. Les tâches le trouvent par SO_PYTHON.
FROM apache/airflow:3.4.1-python3.13

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && python -m venv /opt/ml \
 && chown -R airflow: /opt/ml
USER airflow

# Environnement d'Airflow : pandas pour src/pipeline (lecture des CSV pendant l'ingestion),
# aux versions des contraintes officielles d'Airflow (requirements-airflow.txt).
# Environnement ML : torch CPU depuis l'index PyTorch (le lock ne fixe pas d'index, sinon
# pip ignorerait --extra-index-url).
COPY requirements-airflow.lock requirements-ml.lock /tmp/
RUN pip install --no-cache-dir --require-hashes --only-binary :all: -r /tmp/requirements-airflow.lock \
 && /opt/ml/bin/pip install --no-cache-dir --require-hashes --only-binary :all: \
    --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements-ml.lock

ENV SO_PYTHON=/opt/ml/bin/python \
    SO_WORKDIR=/opt/airflow/work \
    PYTHONPATH=/opt/project \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/project/airflow/dags \
    AIRFLOW__CORE__LOAD_EXAMPLES=False
