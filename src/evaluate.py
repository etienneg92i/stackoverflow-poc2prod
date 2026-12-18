"""Compare un modèle candidat au modèle en production, sur le même jeu de test.

    python -m src.evaluate --candidate candidate/ --production models/ > report.md
    python -m src.evaluate --model bert --candidate run/ --production prod/ --json verdict.json

`--model baseline` (défaut) lit girard_etienne_baseline.joblib, `--model bert` le BERT servi
(girard_etienne_bert_onnx/model.int8.onnx) dans chacun des deux dossiers. `--json` écrit aussi
le verdict et les scores dans un fichier (utilisé par l'orchestrateur Airflow).

Les deux modèles sont évalués sur le jeu de test actuel (toutes sources, voir src/data.py) :
c'est la seule comparaison honnête quand les données changent. Le script échoue (code 1) si
le candidat régresse de plus de `--tolerance` en accuracy ou en F1 macro global, ou de plus
de `--source-tolerance` en accuracy sur une source d'au moins MIN_SOURCE_N exemples de test
(les nouvelles données ne doivent pas faire oublier les anciennes).
"""
import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.data import load_dataset, split

MODEL_FILE = "girard_etienne_baseline.joblib"
ONNX_SUBDIR = "girard_etienne_bert_onnx"
TITLES = {"baseline": "modèle baseline", "bert": "modèle BERT (ONNX int8)"}
MIN_SOURCE_N = 100


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": len(y_true),
    }


def evaluate(predict, test) -> dict:
    """Scores globaux, plus le détail par source dans `by_source`."""
    pred = list(predict(test["title"].tolist()))
    test = test.assign(pred=pred)
    out = scores(test["tag"], test["pred"])
    out["by_source"] = {src: scores(part["tag"], part["pred"])
                        for src, part in test.groupby("source")}
    return out


def _load(model_dir: Path, model: str = "baseline"):
    """Fonction titres -> tags du modèle rangé dans `model_dir`, ou None s'il est absent."""
    if model == "bert":
        if not (model_dir / ONNX_SUBDIR / "model.int8.onnx").exists():
            return None
        from src.predict import _bert_onnx_probas, load_onnx
        onnx = load_onnx(model_dir / ONNX_SUBDIR, threads=0)

        def predict(titles):
            probs, labels = _bert_onnx_probas(titles, onnx)
            return [labels[i] for i in probs.argmax(axis=1)]
        return predict
    import joblib
    path = model_dir / MODEL_FILE
    return joblib.load(path).predict if path.exists() else None


def report(cand: dict, prod: dict | None, tolerance: float,
           source_tolerance: float = 0.03, model: str = "baseline") -> tuple[str, bool]:
    """Tableau markdown et verdict (True = le candidat peut être promu)."""
    lines = [f"## Réentraînement du {TITLES[model]}", ""]
    if prod is None:
        lines += ["Aucun modèle en production : le candidat est promu d'office.", ""]
    rows = [("Global", cand, prod)] + [
        (f"`{src}`", m, (prod or {}).get("by_source", {}).get(src))
        for src, m in cand["by_source"].items()]
    lines += ["| Jeu de test | n | Accuracy prod → candidat | F1 macro prod → candidat |",
              "|---|---:|---|---|"]

    def cell(key, c, p):
        if p is None:
            return f"{c[key]:.3f}"
        d = c[key] - p[key]
        return f"{p[key]:.3f} → **{c[key]:.3f}** ({d:+.3f})"

    for name, c, p in rows:
        lines.append(f"| {name} | {c['n']} | {cell('accuracy', c, p)} | {cell('f1_macro', c, p)} |")

    failures = []
    if prod is not None:
        failures += [f"{k} global" for k in ("accuracy", "f1_macro")
                     if cand[k] < prod[k] - tolerance]
        for src, c in cand["by_source"].items():
            p = prod["by_source"].get(src)
            if p and c["n"] >= MIN_SOURCE_N and c["accuracy"] < p["accuracy"] - source_tolerance:
                failures.append(f"accuracy sur `{src}`")
    ok = not failures
    lines += ["", f"Critère : baisse ≤ {tolerance:.3f} en accuracy et F1 macro global, "
              f"≤ {source_tolerance:.3f} en accuracy par source (n ≥ {MIN_SOURCE_N})."]
    lines += [f"- ❌ régression : {f}" for f in failures]
    lines.append("**✅ Candidat promu.**" if ok else "**❌ Régression : candidat rejeté.**")
    return "\n".join(lines) + "\n", ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--production", type=Path, required=True)
    p.add_argument("--model", choices=sorted(TITLES), default="baseline")
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--source-tolerance", type=float, default=0.03)
    p.add_argument("--json", type=Path, help="écrit aussi le verdict et les scores dans ce fichier")
    args = p.parse_args()

    _, test = split(load_dataset())
    cand_predict = _load(args.candidate, args.model)
    if cand_predict is None:
        print(f"pas de modèle {args.model} candidat dans {args.candidate}", file=sys.stderr)
        sys.exit(2)  # 1 = candidat rejeté ; 2 = erreur
    cand = evaluate(cand_predict, test)
    prod_predict = _load(args.production, args.model)
    prod = evaluate(prod_predict, test) if prod_predict else None
    text, ok = report(cand, prod, args.tolerance, args.source_tolerance, args.model)
    print(text)  # rapport markdown sur stdout (la CI le copie avec tee)
    if args.json:
        args.json.write_text(json.dumps({"model": args.model, "promote": ok, "report": text,
                                         "candidate": cand, "production": prod}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
