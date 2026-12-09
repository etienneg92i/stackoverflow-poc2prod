# Space Hugging Face « app » : interface Streamlit qui appelle le Space de l'API.
# Le modèle baseline est embarqué : si l'API ne répond pas, l'app bascule dessus.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY requirements-api.txt requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY models/ models/
COPY assets/ assets/
COPY .streamlit/ .streamlit/
COPY streamlit_app.py .
RUN chown -R user /app

ARG API_URL=https://etienneg92i-stackoverflow-tagger-api.hf.space
ENV API_URL=${API_URL}

USER user
EXPOSE 8501
# Les Spaces servent l'app dans une iframe : la protection XSRF de Streamlit
# y bloque l'import de fichiers, on la désactive.
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
