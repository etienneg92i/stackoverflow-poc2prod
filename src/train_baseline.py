"""Modèle 1 : TF-IDF (mots + caractères) + régression logistique.

    python -m src.train_baseline                  # -> models/
    python -m src.train_baseline --out candidate  # entraîne un candidat sans toucher à models/
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data import MODELS_DIR, SEED, fingerprint, load_dataset, split
from src.evaluate import evaluate
from src.portable import export as export_portable


def build_pipeline():
    # Les n-grammes de caractères captent bien les tokens techniques
    # ("c#", "asp.net", "jquery", "UITableView"...).
    features = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                                 token_pattern=r"(?u)[\w#+.]+")),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb",
                                 ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=MODELS_DIR, help="dossier de sortie")
    args = p.parse_args()

    df = load_dataset()
    train, test = split(df)
    print(f"{len(df)} questions, {df.tag.nunique()} tags | train={len(train)} test={len(test)}")
    print(df.groupby("source").size().to_string())

    search = GridSearchCV(build_pipeline(), {"clf__C": [1, 5, 10, 30]},
                          cv=5, scoring="f1_macro", n_jobs=-1)
    search.fit(train["title"].tolist(), train["tag"].tolist())
    print("Meilleurs paramètres :", search.best_params_)

    model = search.best_estimator_
    print(classification_report(test["tag"], model.predict(test["title"].tolist()), zero_division=0))
    metrics = evaluate(model.predict, test)
    metrics["best_params"] = search.best_params_
    metrics["data"] = {"n_train": len(train), "n_test": len(test),
                       "sources": df.groupby("source").size().to_dict(),
                       "by_tag": train["tag"].value_counts().to_dict(),
                       "fingerprint": fingerprint()}
    print(json.dumps({k: metrics[k] for k in ("accuracy", "f1_macro", "f1_weighted")}))

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / "girard_etienne_baseline.joblib")
    export_portable(model, args.out / "baseline_portable.npz")   # version servie par l'API
    (args.out / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Modèle sauvegardé dans", args.out)


if __name__ == "__main__":
    main()
