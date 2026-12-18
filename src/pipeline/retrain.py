"""Réentraînement : quoi réentraîner, modèle en production à battre, contenu de la PR.

Un modèle est réentraîné quand l'empreinte des données (src.data.fingerprint) diffère de
celle enregistrée dans ses métriques, ou sur demande (`force`). Le candidat est comparé au
modèle en production sur le même jeu de test (python -m src.evaluate) ; seuls les candidats
qui ne régressent pas sont proposés, dans une seule PR.

BERT : l'image Docker télécharge le modèle ONNX depuis une release GitHub (trop lourd pour
git). Un BERT promu est donc publié dans une nouvelle release, et la PR fait pointer le
Dockerfile dessus : tant qu'elle n'est pas fusionnée, la production ne change pas.
"""
import hashlib
import json
import logging
import re
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from src.pipeline.workspace import PipelineError, run_module

log = logging.getLogger(__name__)
ONNX_DIR = "girard_etienne_bert_onnx"
ONNX_FILE = "model.int8.onnx"
RELEASE_ONNX = "girard_etienne_bert.int8.onnx"
RELEASE_ZIP = "girard_etienne_bert.zip"
BASELINE_FILES = ["girard_etienne_baseline.joblib", "baseline_portable.npz", "baseline_metrics.json"]
BERT_FILES = ["bert_metrics.json", "bert_onnx_metrics.json",
              f"{ONNX_DIR}/labels.json", f"{ONNX_DIR}/tokenizer.json"]
DOCKERFILE_ARG = re.compile(r"^(ARG BERT_ONNX_URL=)(\S+)$", re.M)


def _recorded_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("data", {}).get("fingerprint")


def plan(ws: Path, force: bool = False, train_bert: bool = True) -> dict:
    """{"fingerprint", "baseline": bool, "bert": bool, "reasons": {...}} pour la copie `ws`."""
    _, out = run_module(ws, "src.pipeline.fingerprint")
    current = out.strip().splitlines()[-1]
    decision, reasons = {}, {}
    for model, metrics in (("baseline", "baseline_metrics.json"), ("bert", "bert_metrics.json")):
        recorded = _recorded_fingerprint(ws / "models" / metrics)
        if model == "bert" and not train_bert:
            decision[model], reasons[model] = False, "désactivé (paramètre train_bert)"
        elif force:
            decision[model], reasons[model] = True, "forcé"
        elif recorded != current:
            decision[model], reasons[model] = True, f"données modifiées ({recorded} → {current})"
        else:
            decision[model], reasons[model] = False, "données inchangées"
    log.info("empreinte %s : %s", current, reasons)
    return {"fingerprint": current, **decision, "reasons": reasons}


def evaluate(ws: Path, model: str, candidate: Path, production: Path, out: Path) -> dict:
    """Lance src.evaluate et renvoie le verdict ({"promote", "report", ...})."""
    run_module(ws, "src.evaluate", "--model", model, "--candidate", candidate,
               "--production", production, "--json", out, ok_codes=(0, 1))
    if not out.exists():
        raise PipelineError(f"src.evaluate n'a pas écrit {out}")
    return json.loads(out.read_text(encoding="utf-8"))


def bert_onnx_url(ws: Path) -> str:
    m = DOCKERFILE_ARG.search((ws / "Dockerfile").read_text(encoding="utf-8"))
    if not m:
        raise PipelineError("ARG BERT_ONNX_URL introuvable dans le Dockerfile")
    return m.group(2)


def production_bert(ws: Path, dest: Path, cache: Path) -> Path:
    """Dossier `dest` avec le BERT servi en production : poids ONNX de la release indiquée
    par le Dockerfile (mis en cache), tokenizer et labels de la copie de travail."""
    url = bert_onnx_url(ws)
    cached = cache / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.onnx"
    if not cached.exists():
        cache.mkdir(parents=True, exist_ok=True)
        log.info("téléchargement du BERT en production : %s", url)
        tmp = cached.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(cached)
    onnx = dest / ONNX_DIR
    onnx.mkdir(parents=True, exist_ok=True)
    for name in ("labels.json", "tokenizer.json"):
        shutil.copyfile(ws / "models" / ONNX_DIR / name, onnx / name)
    shutil.copyfile(cached, onnx / ONNX_FILE)
    return dest


def zip_bert(candidate: Path, out: Path) -> Path:
    """Archive du BERT d'origine (torch), publiée avec la release pour un usage local."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in sorted((candidate / "girard_etienne_bert").iterdir()):
            z.write(f, f"girard_etienne_bert/{f.name}")
    return out


def release_tag(now: datetime | None = None) -> str:
    return f"bert-{(now or datetime.now(timezone.utc)):%Y%m%d-%H%M}"


def changes(ws: Path, candidate: Path, promoted: list[str], onnx_url: str | None = None) -> dict:
    """Fichiers de la PR : {chemin dans le dépôt: fichier ou contenu}."""
    out: dict[str, Path | bytes] = {}
    if "baseline" in promoted:
        out.update({f"models/{f}": candidate / f for f in BASELINE_FILES})
    if "bert" in promoted:
        if not onnx_url:
            raise PipelineError("BERT promu sans URL de release")
        out.update({f"models/{f}": candidate / f for f in BERT_FILES})
        dockerfile = (ws / "Dockerfile").read_text(encoding="utf-8")
        out["Dockerfile"] = DOCKERFILE_ARG.sub(lambda m: m.group(1) + onnx_url, dockerfile).encode()
    return out


def pr_body(verdicts: dict[str, dict], plan_: dict, run_url: str, release_url: str | None) -> str:
    lines = ["Proposé par le DAG Airflow `stackoverflow_retrain`.", ""]
    for model, v in verdicts.items():
        lines += [v["report"].strip(), ""]
    skipped = {m: r for m, r in plan_["reasons"].items() if m not in verdicts}
    if skipped:
        lines += ["Non réentraînés : " + ", ".join(f"{m} ({r})" for m, r in skipped.items()), ""]
    if release_url:
        lines += [f"Poids BERT publiés dans la release {release_url} : le Dockerfile pointe "
                  "dessus, la production ne change qu'à la fusion.", ""]
    lines += [f"Empreinte des données : `{plan_['fingerprint']}`. Run : {run_url}"]
    return "\n".join(lines) + "\n"
