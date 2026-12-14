# Image de service (Render, CI) : API FastAPI + les deux modèles, sans scikit-learn ni torch.
# - baseline : version numpy pur du pipeline TF-IDF (models/baseline_portable.npz) ;
# - BERT : export ONNX int8 (src/export_onnx.py), poids (~195 Mo) récupérés sur le Hub au build.
# ~400 Mo de RAM en pointe : tient dans les 512 Mo du plan gratuit Render.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

ARG BERT_ONNX_URL=https://huggingface.co/etienneg92i/stackoverflow-tagger-bert/resolve/main/onnx/model.int8.onnx
RUN mkdir -p models/girard_etienne_bert_onnx \
 && python -c "import urllib.request; urllib.request.urlretrieve('${BERT_ONNX_URL}', 'models/girard_etienne_bert_onnx/model.int8.onnx')"

COPY src/ src/
COPY models/baseline_portable.npz models/*_metrics.json models/
COPY models/girard_etienne_bert_onnx/*.json models/girard_etienne_bert_onnx/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# PORT est fourni par la plupart des hébergeurs (Render, Cloud Run, ...).
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
