"""Prédire le tag d'un titre avec l'un ou l'autre modèle.

    python -m src.predict "How to parse JSON in Python?"
    python -m src.predict --model bert "How to parse JSON in Python?"
    python -m src.predict            # mode interactif
"""
import argparse
import importlib.util
from functools import lru_cache

import numpy as np

from src.paths import MODELS_DIR


@lru_cache
def _baseline():
    """Le pipeline scikit-learn si possible, sinon sa version numpy (navigateur, sans sklearn)."""
    path = MODELS_DIR / "girard_etienne_baseline.joblib"
    if path.exists() and importlib.util.find_spec("sklearn"):
        import joblib
        return joblib.load(path)
    from src.portable import PortableBaseline
    return PortableBaseline()


@lru_cache
def _bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODELS_DIR / "girard_etienne_bert"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return tok, model


def _probas(titles: list[str], model: str):
    """Matrice (n_titres, n_tags) de probabilités et la liste des tags correspondants."""
    if model == "baseline":
        clf = _baseline()
        return clf.predict_proba(titles), [str(c) for c in clf.classes_]
    if model == "bert":
        import torch
        tok, m = _bert()
        probs = []
        with torch.no_grad():
            for i in range(0, len(titles), 32):
                enc = tok(titles[i:i + 32], return_tensors="pt", padding=True,
                          truncation=True, max_length=48)
                probs.append(torch.softmax(m(**enc).logits, -1).numpy())
        return np.vstack(probs), [m.config.id2label[i] for i in range(m.config.num_labels)]
    raise ValueError("model doit être 'baseline' ou 'bert'")


def predict_tags_batch(titles: list[str], model: str = "baseline", top_k: int = 3):
    """Une liste [(tag, probabilité), ...] triée par titre."""
    probs, classes = _probas(list(titles), model)
    out = []
    for row in probs:
        idx = np.argsort(row)[::-1][:top_k]
        out.append([(classes[i], float(row[i])) for i in idx])
    return out


def predict_tags(title: str, model: str = "baseline", top_k: int = 3):
    """Renvoie [(tag, probabilité), ...] du plus probable au moins probable."""
    return predict_tags_batch([title], model, top_k)[0]


def all_tags() -> list[str]:
    """Les tags que le modèle baseline sait prédire."""
    return sorted(str(c) for c in _baseline().classes_)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("title", nargs="?", help="titre à classer (sinon mode interactif)")
    p.add_argument("--model", choices=["baseline", "bert"], default="baseline")
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()

    if args.title:
        titles = [args.title]
    else:
        titles = iter(lambda: input("Titre > ").strip(), "")
    for t in titles:
        preds = predict_tags(t, args.model, args.top_k)
        details = ", ".join(f"{tag} {prob:.0%}" for tag, prob in preds)
        print(f"-> {preds[0][0]}   ({details})")


if __name__ == "__main__":
    main()
