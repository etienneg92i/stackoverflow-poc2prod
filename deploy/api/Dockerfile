# Space Hugging Face « API » : FastAPI + baseline + BERT (CPU).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/tmp/hf

# Les Spaces Docker exécutent le conteneur avec l'utilisateur d'uid 1000.
RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY requirements-api.txt requirements-bert.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-bert.txt

COPY src/ src/
COPY models/ models/

# Poids BERT (~400 Mo) récupérés depuis le dépôt de modèle du Hub au moment du build.
ARG BERT_REPO=etienneg92i/stackoverflow-tagger-bert
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('${BERT_REPO}', local_dir='models/girard_etienne_bert', \
allow_patterns=['*.json', '*.safetensors'])" \
 && rm -rf /tmp/hf && chown -R user /app

USER user
EXPOSE 7860
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
