# Service Render « app » : interface Streamlit qui appelle l'API Render.
# Le modèle baseline est embarqué : si l'API dort ou ne répond pas, l'app bascule dessus.
# Contexte de build : racine du repo (le .dockerignore racine s'applique).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

COPY requirements-api.txt requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY models/ models/
COPY assets/ assets/
COPY .streamlit/ .streamlit/
COPY streamlit_app.py .

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
# Render fournit PORT ; Streamlit expose /_stcore/health pour le health check.
CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
