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
from src.registry import bert_backend


@lru_cache
def _baseline():
    """Le pipeline scikit-learn si possible, sinon sa version numpy (image API, sans sklearn)."""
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


@lru_cache
def _bert_onnx():
    """BERT exporté en ONNX int8 (src/export_onnx.py) : onnxruntime + tokenizers, sans torch."""
    return load_onnx(MODELS_DIR / "girard_etienne_bert_onnx")


def load_onnx(path, threads: int = 1):
    """(tokenizer, session, labels) d'un dossier produit par src/export_onnx.py.

    `threads=1` pour le service (petites instances), 0 = tous les cœurs (évaluation hors ligne).
    """
    import json

    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_truncation(max_length=48)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 1 : petites instances (1 vCPU partagé)
    opts.enable_cpu_mem_arena = False  # libère la mémoire après chaque requête (512 Mo sur Render)
    sess = ort.InferenceSession(str(path / "model.int8.onnx"), opts,
                                providers=["CPUExecutionProvider"])
    labels = json.loads((path / "labels.json").read_text())
    return tok, sess, labels


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _bert_probas(titles: list[str]):
    if bert_backend() == "torch":
        import torch
        tok, m = _bert()
        probs = []
        with torch.no_grad():
            for i in range(0, len(titles), 32):
                enc = tok(titles[i:i + 32], return_tensors="pt", padding=True,
                          truncation=True, max_length=48)
                probs.append(torch.softmax(m(**enc).logits, -1).numpy())
        return np.vstack(probs), [m.config.id2label[i] for i in range(m.config.num_labels)]
    return _bert_onnx_probas(titles)


def _bert_onnx_probas(titles: list[str], model=None):
    """Probabilités du BERT ONNX servi, ou de `model` = load_onnx(dossier) s'il est donné."""
    tok, sess, labels = model or _bert_onnx()
    probs = []
    for i in range(0, len(titles), 32):
        enc = tok.encode_batch(titles[i:i + 32])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        probs.append(_softmax(sess.run(["logits"], feed)[0]))
    return np.vstack(probs), labels


def _probas(titles: list[str], model: str):
    """Matrice (n_titres, n_tags) de probabilités et la liste des tags correspondants."""
    if model == "baseline":
        clf = _baseline()
        return clf.predict_proba(titles), [str(c) for c in clf.classes_]
    if model == "bert":
        return _bert_probas(titles)
    raise ValueError("model doit être 'baseline' ou 'bert'")


def warm_up(model: str):
    """Charge un modèle en mémoire (au démarrage de l'API)."""
    if model == "baseline":
        _baseline()
    elif model == "bert":
        _bert() if bert_backend() == "torch" else _bert_onnx()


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
