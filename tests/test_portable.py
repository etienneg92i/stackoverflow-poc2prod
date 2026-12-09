import joblib
import numpy as np
import pytest

from src.paths import MODELS_DIR
from src.portable import PORTABLE_PATH, PortableBaseline

TRICKY = [
    "How to parse JSON in Python?",
    "C# vs c++   generics\twith  Tabs",
    "Écrire un fichier UTF-8 en Java — accents éàü",
    "a",
    "   ",
    "ASP.NET MVC 3 Razor: @Html.ActionLink not working!!!",
    "node.js / jQuery $.ajax() returns [object Object]",
]


@pytest.fixture(scope="module")
def models():
    if not PORTABLE_PATH.exists():
        pytest.skip("exporter d'abord : python -m src.portable")
    return joblib.load(MODELS_DIR / "girard_etienne_baseline.joblib"), PortableBaseline()


def test_same_classes(models):
    sk, portable = models
    assert list(sk.classes_) == list(portable.classes_)


def test_same_probabilities_on_tricky_titles(models):
    sk, portable = models
    np.testing.assert_allclose(portable.predict_proba(TRICKY), sk.predict_proba(TRICKY), atol=1e-9)
