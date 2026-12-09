"""Quels modèles sont servis, avec leurs métriques de test. Partagé par l'API et l'app Streamlit."""
import importlib.util
import json
from functools import lru_cache

from src.paths import MODELS_DIR

MODELS = {
    "baseline": {
        "name": "TF-IDF + régression logistique",
        "kind": "Machine learning",
        "file": MODELS_DIR / "girard_etienne_baseline.joblib",
        "metrics": MODELS_DIR / "baseline_metrics.json",
    },
    "bert": {
        "name": "BERT fine-tuné (bert-base-uncased)",
        "kind": "Deep learning",
        "file": MODELS_DIR / "girard_etienne_bert" / "model.safetensors",
        "metrics": MODELS_DIR / "bert_metrics.json",
    },
}


def is_available(model_id: str) -> bool:
    """Le baseline est livré dans le repo ; BERT seulement si ses poids et torch sont présents."""
    info = MODELS.get(model_id)
    if info is None:
        return False
    if model_id == "baseline":   # le .joblib, ou sa version numpy dans le navigateur
        return info["file"].exists() or (MODELS_DIR / "baseline_portable.npz").exists()
    if not info["file"].exists():
        return False
    if model_id == "bert":
        return all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
    return True


def available_models() -> list[str]:
    return [m for m in MODELS if is_available(m)]


@lru_cache
def _metrics(model_id: str) -> dict:
    path = MODELS[model_id]["metrics"]
    return json.loads(path.read_text()) if path.exists() else {}


def models_info() -> list[dict]:
    out = []
    for model_id, info in MODELS.items():
        m = _metrics(model_id)
        out.append({
            "id": model_id,
            "name": info["name"],
            "kind": info["kind"],
            "available": is_available(model_id),
            "accuracy": m.get("accuracy"),
            "f1_macro": m.get("f1_macro"),
            "f1_weighted": m.get("f1_weighted"),
        })
    return out
