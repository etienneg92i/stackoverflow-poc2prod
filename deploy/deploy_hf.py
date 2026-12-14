"""Publie le projet sur Hugging Face.

    python -c "from huggingface_hub import login; login()"   # une fois, token « Write »
    python deploy/deploy_hf.py                     # par défaut : modèle BERT + Space statique
    python deploy/deploy_hf.py --only space        # seulement l'app

Dépôts (USER = compte connecté) :
    USER/stackoverflow-tagger-bert   modèle    poids BERT (+ onnx/ : version int8)
    USER/stackoverflow-tagger        Space     app Streamlit dans le navigateur (static, gratuit)

Variante serveur (Spaces Docker : abonnement PRO requis sur le CPU gratuit) :
    USER/stackoverflow-tagger-api    Space     FastAPI + baseline + BERT  (--only api)
    USER/stackoverflow-tagger        Space     Streamlit qui appelle l'API (--only app)
    (app et space visent le même dépôt : choisir l'une ou l'autre.)

Chaque publication est un commit unique ; les Spaces se reconstruisent automatiquement.
"""
import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from build_static import build as build_static

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"
MODELS = ROOT / "models"
BERT_DIR = MODELS / "girard_etienne_bert"
ONNX_DIR = MODELS / "girard_etienne_bert_onnx"

MODEL_REPO = "stackoverflow-tagger-bert"
API_SPACE = "stackoverflow-tagger-api"
APP_SPACE = "stackoverflow-tagger"

# Fichiers communs aux deux Spaces : code et modèle baseline (servi par l'API, secours de l'app).
SHARED = {
    **{f"src/{p.name}": p for p in (ROOT / "src").glob("*.py")},
    "models/girard_etienne_baseline.joblib": MODELS / "girard_etienne_baseline.joblib",
    "models/baseline_metrics.json": MODELS / "baseline_metrics.json",
    "models/bert_metrics.json": MODELS / "bert_metrics.json",
    "requirements-api.txt": ROOT / "requirements-api.txt",
}


def targets(user: str):
    static_dir = ROOT / "dist" / "space"
    return {
        "space": dict(repo_id=f"{user}/{APP_SPACE}", repo_type="space", sdk="static", files={
            p.relative_to(static_dir).as_posix(): p
            for p in static_dir.rglob("*") if p.is_file()} if static_dir.exists() else {}),
        "model": dict(repo_id=f"{user}/{MODEL_REPO}", repo_type="model", files={
            "README.md": DEPLOY / "model" / "README.md",
            **{p.name: p for p in BERT_DIR.iterdir() if p.suffix in (".json", ".safetensors")},
            # Version ONNX int8 (python -m src.export_onnx), servie sans torch sur Render.
            **{f"onnx/{p.name}": p for p in ONNX_DIR.glob("*") if p.is_file()},
        }),
        "api": dict(repo_id=f"{user}/{API_SPACE}", repo_type="space", files={
            **SHARED,
            "Dockerfile": DEPLOY / "api" / "Dockerfile",
            "README.md": DEPLOY / "api" / "README.md",
            "requirements-bert.txt": ROOT / "requirements-bert.txt",
            "src/static/index.html": ROOT / "src" / "static" / "index.html",
        }),
        "app": dict(repo_id=f"{user}/{APP_SPACE}", repo_type="space", files={
            **SHARED,
            "Dockerfile": DEPLOY / "app" / "Dockerfile",
            "README.md": DEPLOY / "app" / "README.md",
            "requirements-app.txt": ROOT / "requirements-app.txt",
            "streamlit_app.py": ROOT / "streamlit_app.py",
            "assets/style.css": ROOT / "assets" / "style.css",
            ".streamlit/config.toml": ROOT / ".streamlit" / "config.toml",
        }),
    }


def publish(api: HfApi, name: str, repo_id: str, repo_type: str, files: dict, message: str,
            sdk: str = "docker"):
    missing = [str(src) for src in files.values() if not src.exists()]
    if missing:
        raise SystemExit(f"[{name}] fichiers manquants : {missing}")
    api.create_repo(repo_id, repo_type=repo_type, exist_ok=True,
                    **({"space_sdk": sdk} if repo_type == "space" else {}))
    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src))
           for dst, src in sorted(files.items())]
    info = api.create_commit(repo_id, operations=ops, repo_type=repo_type, commit_message=message)
    prefix = "spaces/" if repo_type == "space" else ""
    print(f"[{name}] {len(ops)} fichiers -> https://huggingface.co/{prefix}{repo_id}  ({info.oid[:7]})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=["model", "space", "api", "app"],
                        default=["model", "space"])
    parser.add_argument("-m", "--message", default="Déploiement depuis deploy/deploy_hf.py")
    args = parser.parse_args()

    if "space" in args.only and "app" in args.only:
        parser.error("space et app publient le même Space : choisir l'un des deux")
    if "space" in args.only:
        build_static()
    api = HfApi()
    user = api.whoami()["name"]
    print(f"Connecté en tant que {user}")
    all_targets = targets(user)
    for name in ("model", "space", "api", "app"):   # le modèle d'abord : l'API le télécharge
        if name in args.only:
            publish(api, name, message=args.message, **all_targets[name])


if __name__ == "__main__":
    main()
