"""BERT servi en ONNX int8 (src/export_onnx.py) : mêmes tags et même format que la version torch."""
import importlib.util

import numpy as np
import pytest

from src.registry import BERT_ONNX

pytestmark = pytest.mark.skipif(
    not BERT_ONNX.exists() or importlib.util.find_spec("onnxruntime") is None,
    reason="poids ONNX absents (python -m src.export_onnx ou téléchargement depuis le Hub)",
)

TITLES = ["How to parse JSON in Python?", "jQuery click event fires twice",
          "Java NullPointerException when calling method", "Center a div horizontally with CSS"]


def test_onnx_probas_are_valid():
    from src.predict import _bert_onnx_probas
    probs, labels = _bert_onnx_probas(TITLES)
    assert probs.shape == (len(TITLES), len(labels)) == (4, 20)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    assert [labels[i] for i in probs.argmax(axis=1)] == ["python", "jquery", "java", "html"]


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch absent")
def test_onnx_matches_torch():
    from src.predict import _bert, _bert_onnx_probas
    from src.registry import MODELS
    if not MODELS["bert"]["file"].exists():
        pytest.skip("poids BERT d'origine absents")
    import torch
    tok, model = _bert()
    with torch.no_grad():
        enc = tok(TITLES, return_tensors="pt", padding=True, truncation=True, max_length=48)
        ref = torch.softmax(model(**enc).logits, -1).numpy()
    probs, labels = _bert_onnx_probas(TITLES)
    assert labels == [model.config.id2label[i] for i in range(model.config.num_labels)]
    assert (probs.argmax(axis=1) == ref.argmax(axis=1)).all()
    assert np.abs(probs - ref).max() < 0.2
