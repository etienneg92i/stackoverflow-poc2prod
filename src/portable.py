"""Modèle baseline « portable » : la même prédiction que le pipeline scikit-learn,
en numpy pur, pour servir l'API sans scikit-learn ni scipy (image Render plus légère).

    python -m src.portable        # exporte models/baseline_portable.npz et vérifie l'équivalence

Le pipeline exporté est : FeatureUnion(TF-IDF mots 1-2, TF-IDF caractères char_wb 2-5)
-> LogisticRegression multinomiale. On reproduit exactement les analyseurs de scikit-learn,
TF sous-linéaire (1 + log tf), IDF, normalisation L2 par bloc, puis softmax.
"""
import math
import re
from collections import Counter

import numpy as np

from src.paths import MODELS_DIR

PORTABLE_PATH = MODELS_DIR / "baseline_portable.npz"
_WHITESPACES = re.compile(r"\s\s+")


def _word_ngrams(text, token_re, ngram_range):
    tokens = token_re.findall(text.lower())
    lo, hi = ngram_range
    out = list(tokens) if lo == 1 else []
    for n in range(max(lo, 2), min(hi, len(tokens)) + 1):
        out += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return out


def _char_wb_ngrams(text, ngram_range):
    """Copie de TfidfVectorizer(analyzer='char_wb')._char_wb_ngrams."""
    text = _WHITESPACES.sub(" ", text.lower())
    lo, hi = ngram_range
    out = []
    for w in text.split():
        w = f" {w} "
        for n in range(lo, hi + 1):
            offset = 0
            out.append(w[offset:offset + n])
            while offset + n < len(w):
                offset += 1
                out.append(w[offset:offset + n])
            if offset == 0:   # mot plus court que n : compté une seule fois
                break
    return out


class _Tfidf:
    def __init__(self, vocab, idf, analyze):
        self.index = {term: i for i, term in enumerate(vocab)}
        self.idf = idf
        self.analyze = analyze

    def transform(self, titles):
        X = np.zeros((len(titles), len(self.idf)))
        for row, title in enumerate(titles):
            counts = Counter(t for t in self.analyze(title) if t in self.index)
            for term, tf in counts.items():
                j = self.index[term]
                X[row, j] = (1 + math.log(tf)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms == 0, 1, norms)


class PortableBaseline:
    """Même interface que le pipeline scikit-learn : classes_ et predict_proba()."""

    def __init__(self, path=PORTABLE_PATH):
        d = np.load(path, allow_pickle=False)
        word_re = re.compile(str(d["word_token_pattern"]))
        word_range = tuple(int(x) for x in d["word_ngram_range"])
        char_range = tuple(int(x) for x in d["char_ngram_range"])
        self.word = _Tfidf(d["word_vocab"].tolist(), d["word_idf"],
                           lambda t: _word_ngrams(t, word_re, word_range))
        self.char = _Tfidf(d["char_vocab"].tolist(), d["char_idf"],
                           lambda t: _char_wb_ngrams(t, char_range))
        self.coef = d["coef"]
        self.intercept = d["intercept"]
        self.classes_ = np.array(d["classes"].tolist(), dtype=object)

    def predict_proba(self, titles):
        X = np.hstack([self.word.transform(titles), self.char.transform(titles)])
        z = X @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def export(pipeline, path=PORTABLE_PATH):
    """Écrit les paramètres du pipeline scikit-learn dans un .npz (sans pickle)."""
    (_, word), (_, char) = pipeline.named_steps["features"].transformer_list
    clf = pipeline.named_steps["clf"]
    assert word.analyzer == "word" and char.analyzer == "char_wb"
    assert word.lowercase and char.lowercase and word.strip_accents is None
    assert word.sublinear_tf and char.sublinear_tf and word.norm == char.norm == "l2"

    def vocab(vec):
        terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
        return np.array(terms, dtype=str)

    np.savez_compressed(
        path,
        word_vocab=vocab(word), word_idf=word.idf_,
        word_token_pattern=np.array(word.token_pattern),
        word_ngram_range=np.array(word.ngram_range),
        char_vocab=vocab(char), char_idf=char.idf_,
        char_ngram_range=np.array(char.ngram_range),
        coef=clf.coef_, intercept=clf.intercept_,
        classes=np.array([str(c) for c in clf.classes_], dtype=str),
    )
    return path


def main():
    import joblib

    from src.data import load_dataset

    pipeline = joblib.load(MODELS_DIR / "girard_etienne_baseline.joblib")
    path = export(pipeline)
    titles = load_dataset()["title"].tolist()
    ref = pipeline.predict_proba(titles)
    got = PortableBaseline(path).predict_proba(titles)
    same_tag = (ref.argmax(1) == got.argmax(1)).mean()
    print(f"{path.name} : {path.stat().st_size / 1e6:.1f} Mo, {len(titles)} titres vérifiés, "
          f"écart max {np.abs(ref - got).max():.2e}, même tag {same_tag:.2%}")
    assert np.allclose(ref, got, atol=1e-9), "le modèle portable diverge de scikit-learn"


if __name__ == "__main__":
    main()
