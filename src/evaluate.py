"""Compare un modèle baseline candidat au modèle en production, sur le même jeu de test.

    python -m src.evaluate --candidate candidate/ --production models/ --report report.md

Les deux modèles sont évalués sur le jeu de test actuel (toutes sources, voir src/data.py) :
c'est la seule comparaison honnête quand les données changent. Le script échoue (code 1) si
le candidat régresse de plus de `--tolerance` en accuracy ou en F1 macro global, ou de plus
de `--source-tolerance` en accuracy sur une source d'au moins MIN_SOURCE_N exemples de test
(les nouvelles données ne doivent pas faire oublier les anciennes).
"""
import argparse
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.data import load_dataset, split

MODEL_FILE = "girard_etienne_baseline.joblib"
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


def _load(model_dir: Path):
    import joblib
    path = model_dir / MODEL_FILE
    return joblib.load(path).predict if path.exists() else None


def report(cand: dict, prod: dict | None, tolerance: float,
           source_tolerance: float = 0.03) -> tuple[str, bool]:
    """Tableau markdown et verdict (True = le candidat peut être promu)."""
    lines = ["## Réentraînement du modèle baseline", ""]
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
    p.add_argument("--report", type=Path, help="écrit le rapport markdown dans ce fichier")
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--source-tolerance", type=float, default=0.03)
    args = p.parse_args()

    _, test = split(load_dataset())
    cand = evaluate(_load(args.candidate), test)
    prod_predict = _load(args.production)
    prod = evaluate(prod_predict, test) if prod_predict else None
    text, ok = report(cand, prod, args.tolerance, args.source_tolerance)
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
