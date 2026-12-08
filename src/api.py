"""API web de prédiction de tags.

    uvicorn src.api:app --reload          # http://127.0.0.1:8000  (docs : /docs)

Endpoints :
    GET  /          page web de démo
    GET  /health    état du service et modèles disponibles
    POST /predict   {"title": "...", "model": "baseline", "top_k": 3}
"""
import importlib.util
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.data import MODELS_DIR
from src.predict import _baseline, predict_tags

STATIC_DIR = Path(__file__).resolve().parent / "static"


def available_models():
    """Le baseline est toujours livré ; BERT seulement si ses poids et torch sont présents."""
    models = []
    if (MODELS_DIR / "girard_etienne_baseline.joblib").exists():
        models.append("baseline")
    bert_ok = (MODELS_DIR / "girard_etienne_bert" / "model.safetensors").exists()
    if bert_ok and all(importlib.util.find_spec(m) for m in ("torch", "transformers")):
        models.append("bert")
    return models


@asynccontextmanager
async def lifespan(app):
    # Charge le baseline au démarrage pour que la 1re requête ne soit pas lente.
    if "baseline" in available_models():
        _baseline()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="StackOverflow tag predictor",
    description="Prédit le tag principal d'une question StackOverflow à partir de son titre.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=300, examples=["How to parse JSON in Python?"])
    model: Literal["baseline", "bert"] = "baseline"
    top_k: int = Field(3, ge=1, le=20)


class TagScore(BaseModel):
    tag: str
    probability: float


class PredictResponse(BaseModel):
    title: str
    model: str
    tag: str
    predictions: list[TagScore]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": available_models()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    title = req.title.strip()
    if not title:
        raise HTTPException(422, "Le titre est vide.")
    if req.model not in available_models():
        raise HTTPException(503, f"Le modèle '{req.model}' n'est pas disponible sur ce serveur.")
    preds = predict_tags(title, req.model, req.top_k)
    return PredictResponse(
        title=title,
        model=req.model,
        tag=preds[0][0],
        predictions=[TagScore(tag=t, probability=p) for t, p in preds],
    )
