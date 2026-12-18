"""API web de prédiction de tags.

    uvicorn src.api:app --reload          # http://127.0.0.1:8000  (docs : /docs)

Endpoints :
    GET  /               page web de démo
    GET  /health         état du service et modèles disponibles
    GET  /models         modèles connus, disponibilité et métriques de test
    GET  /tags           tags que l'API sait prédire
    POST /predict        {"title": "...", "model": "baseline", "top_k": 3}
    POST /predict/batch  {"titles": ["...", "..."], "model": "baseline", "top_k": 3}
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from src.predict import all_tags, predict_tags_batch, warm_up
from src.registry import available_models, models_info

STATIC_DIR = Path(__file__).resolve().parent / "static"
VERSION = "1.1.0"
MAX_BATCH = 100

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
ModelId = Literal["baseline", "bert"]
TopK = Annotated[int, Field(ge=1, le=20)]


@asynccontextmanager
async def lifespan(app):
    # Charge les modèles au démarrage pour que la 1re requête ne soit pas lente.
    for model in available_models():
        warm_up(model)
    yield


app = FastAPI(
    lifespan=lifespan,
    title="StackOverflow tag predictor",
    description="Prédit le tag principal d'une question StackOverflow à partir de son titre.",
    version=VERSION,
)
# L'API est publique et en lecture seule : n'importe quel front (Streamlit, page web) peut l'appeler.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


class PredictRequest(BaseModel):
    title: Title = Field(examples=["How to parse JSON in Python?"])
    model: ModelId = "baseline"
    top_k: TopK = 3


class BatchRequest(BaseModel):
    titles: list[Title] = Field(min_length=1, max_length=MAX_BATCH,
                                examples=[["How to parse JSON in Python?",
                                           "jQuery click event fires twice"]])
    model: ModelId = "baseline"
    top_k: TopK = 3


class TagScore(BaseModel):
    tag: str
    probability: float


class PredictResponse(BaseModel):
    title: str
    model: str
    tag: str
    predictions: list[TagScore]


class BatchResponse(BaseModel):
    model: str
    results: list[PredictResponse]


class ModelInfo(BaseModel):
    id: str
    name: str
    kind: str
    available: bool
    accuracy: float | None
    f1_macro: float | None
    f1_weighted: float | None
    by_source: dict[str, dict] | None = None
    data: dict | None = None


def _check_model(model: str):
    if model not in available_models():
        raise HTTPException(503, f"Le modèle '{model}' n'est pas disponible sur ce serveur.")


def _predict(titles: list[str], model: str, top_k: int) -> list[PredictResponse]:
    _check_model(model)
    return [
        PredictResponse(title=t, model=model, tag=preds[0][0],
                        predictions=[TagScore(tag=tag, probability=p) for tag, p in preds])
        for t, preds in zip(titles, predict_tags_batch(titles, model, top_k))
    ]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "models": available_models()}


@app.get("/models", response_model=list[ModelInfo])
def models():
    return models_info()


@app.get("/tags", response_model=list[str])
def tags():
    return all_tags()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return _predict([req.title], req.model, req.top_k)[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return BatchResponse(model=req.model, results=_predict(req.titles, req.model, req.top_k))
