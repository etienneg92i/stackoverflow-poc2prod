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


BERT_ONNX = MODELS_DIR / "girard_etienne_bert_onnx" / "model.int8.onnx"


def _has(*modules) -> bool:
    return all(importlib.util.find_spec(m) for m in modules)


def bert_backend() -> str | None:
    """'torch' (poids d'origine), sinon 'onnx' (export int8, sans torch), sinon None."""
    if MODELS["bert"]["file"].exists() and _has("torch", "transformers"):
        return "torch"
    if BERT_ONNX.exists() and _has("onnxruntime", "tokenizers"):
        return "onnx"
    return None


def _info(model_id: str) -> dict:
    """Pour BERT servi en ONNX, le nom et les métriques de la version quantifiée."""
    info = MODELS[model_id]
    if model_id == "bert" and bert_backend() == "onnx":
        return {**info, "name": "BERT fine-tuné (ONNX int8)",
                "metrics": MODELS_DIR / "bert_onnx_metrics.json"}
    return info


def is_available(model_id: str) -> bool:
    """Le baseline est livré dans le repo ; BERT si ses poids (d'origine ou ONNX) sont présents."""
    info = MODELS.get(model_id)
    if info is None:
        return False
    if model_id == "baseline":   # le .joblib, ou sa version numpy (image API)
        return info["file"].exists() or (MODELS_DIR / "baseline_portable.npz").exists()
    if model_id == "bert":
        return bert_backend() is not None
    return info["file"].exists()


def available_models() -> list[str]:
    return [m for m in MODELS if is_available(m)]


@lru_cache
def _metrics(model_id: str) -> dict:
    path = _info(model_id)["metrics"]
    return json.loads(path.read_text()) if path.exists() else {}


def models_info() -> list[dict]:
    out = []
    for model_id in MODELS:
        info, m = _info(model_id), _metrics(model_id)
        out.append({
            "id": model_id,
            "name": info["name"],
            "kind": info["kind"],
            "available": is_available(model_id),
            "accuracy": m.get("accuracy"),
            "f1_macro": m.get("f1_macro"),
            "f1_weighted": m.get("f1_weighted"),
            "by_source": m.get("by_source"),   # scores par fichier source du jeu de test
            "data": m.get("data"),             # données d'entraînement (sources, tags…)
        })
    return out
