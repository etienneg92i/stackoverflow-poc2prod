"""Copie de travail du dépôt, exécution des scripts du projet et publication sur GitHub.

Chaque DAG a sa propre copie (`<workdir>/repos/<nom>`), remise à l'état de la branche suivie
au début de chaque run : les étapes ML (python -m src....) tournent donc sur le code et les
données de `main`, jamais sur une copie locale modifiée à la main. Les sorties d'un run
(modèles candidats, rapports) vont dans `<workdir>/runs/<dag>/<run>/`, hors de la copie.

La publication (branche + PR, release) passe par l'API GitHub avec GITHUB_TOKEN. Avec un
jeton personnel (et non le GITHUB_TOKEN d'Actions), la PR déclenche normalement la CI.
"""
import base64
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import httpx

from src.pipeline.config import Settings, settings

log = logging.getLogger(__name__)
API = "https://api.github.com"
BOT = ["-c", "user.name=stackoverflow-pipeline",
       "-c", "user.email=stackoverflow-pipeline@users.noreply.github.com"]


class PipelineError(RuntimeError):
    pass


def git(ws: Path | None, *args: str, extra: list[str] | None = None) -> str:
    """Lance git et renvoie sa sortie. `extra` : options -c placées avant la commande
    (jamais journalisées : elles peuvent contenir le jeton)."""
    cmd = ["git", *(extra or []), *args]
    r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise PipelineError(f"git {' '.join(args)} : {r.stderr.strip()[-2000:]}")
    return r.stdout.strip()


def sync(name: str, s: Settings | None = None) -> Path:
    """Copie de travail `name`, alignée sur la branche suivie (fichiers ignorés supprimés)."""
    s = s or settings()
    ws = s.workdir / "repos" / name
    if not (ws / ".git").exists():
        ws.parent.mkdir(parents=True, exist_ok=True)
        git(None, "clone", "--branch", s.repo_ref, s.repo_url, str(ws))
    else:
        git(ws, "remote", "set-url", "origin", s.repo_url)
        git(ws, "fetch", "--prune", "origin", s.repo_ref)
        git(ws, "checkout", "-q", "-f", "-B", s.repo_ref, f"origin/{s.repo_ref}")
        git(ws, "clean", "-q", "-fdx")
    log.info("copie de travail %s sur %s@%s", ws, s.repo_ref, head(ws)[:7])
    return ws


def head(ws: Path) -> str:
    return git(ws, "rev-parse", "HEAD")


def run_dir(dag_id: str, run_id: str, s: Settings | None = None) -> Path:
    """Dossier des sorties d'un run (créé s'il n'existe pas)."""
    s = s or settings()
    path = s.workdir / "runs" / dag_id / re.sub(r"[^\w.-]+", "_", run_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_module(ws: Path, module: str, *args: str, ok_codes=(0,)) -> tuple[int, str]:
    """`python -m module args` dans la copie de travail ; sortie recopiée dans le journal.

    L'interpréteur est SO_PYTHON (environnement ML séparé d'Airflow : scikit-learn y reste à
    la version qui a produit le modèle). Renvoie (code, sortie) ; lève PipelineError si le
    code n'est pas dans `ok_codes`.
    """
    env = {**os.environ, "PYTHONPATH": str(ws), "PYTHONIOENCODING": "utf-8",
           "PYTHONUNBUFFERED": "1"}
    cmd = [settings().python, "-m", module, *map(str, args)]
    log.info("$ python -m %s %s", module, " ".join(map(str, args)))
    lines = []
    with subprocess.Popen(cmd, cwd=ws, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            log.info("%s", line.rstrip())
            lines.append(line)
    out = "".join(lines)
    if proc.returncode not in ok_codes:
        raise PipelineError(f"python -m {module} a échoué (code {proc.returncode}) :\n{out[-3000:]}")
    return proc.returncode, out


# --- GitHub -------------------------------------------------------------------------------

def _require_token(s: Settings):
    if not s.can_publish:
        raise PipelineError("GITHUB_TOKEN absent : impossible de publier (voir airflow/README.md)")


def _api(s: Settings, method: str, url: str, **kw) -> dict:
    headers = {"Authorization": f"Bearer {s.github_token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", **kw.pop("headers", {})}
    r = httpx.request(method, url if url.startswith("http") else f"{API}{url}",
                      headers=headers, timeout=kw.pop("timeout", 30), **kw)
    if r.status_code >= 400:
        raise PipelineError(f"GitHub {method} {url} : {r.status_code} {r.text[:500]}")
    return r.json()


def publish_pr(ws: Path, base_sha: str, branch: str, changes: dict[str, Path | bytes],
               title: str, body: str, s: Settings | None = None) -> str:
    """Crée `branch` depuis `base_sha` avec `changes` (chemin dans le dépôt -> fichier ou
    contenu), la pousse et ouvre une PR vers la branche suivie. Renvoie l'URL de la PR."""
    s = s or settings()
    _require_token(s)
    git(ws, "checkout", "-q", "-B", branch, base_sha)
    for rel, src in changes.items():
        dest = ws / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(src, bytes):
            dest.write_bytes(src)
        else:
            shutil.copyfile(src, dest)
    git(ws, "add", "-f", "--", *changes)   # -f : models/ est en partie ignoré par .gitignore
    git(ws, "commit", "-q", "-m", title, extra=BOT)
    auth = base64.b64encode(f"x-access-token:{s.github_token}".encode()).decode()
    git(ws, "push", f"https://github.com/{s.github_repo}.git", f"HEAD:refs/heads/{branch}",
        extra=["-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {auth}"])
    pr = _api(s, "POST", f"/repos/{s.github_repo}/pulls",
              json={"title": title, "head": branch, "base": s.repo_ref, "body": body})
    log.info("PR ouverte : %s", pr["html_url"])
    return pr["html_url"]


def _chunks(path: Path, size: int = 1 << 20):
    """Lecture par blocs : les poids (jusqu'à ~400 Mo) ne sont pas chargés en mémoire."""
    with open(path, "rb") as f:
        while block := f.read(size):
            yield block


def create_release(tag: str, title: str, body: str, target_sha: str, assets: list[Path],
                   s: Settings | None = None) -> dict[str, str]:
    """Crée une release GitHub avec `assets`. Renvoie {nom du fichier: URL de téléchargement}."""
    s = s or settings()
    _require_token(s)
    rel = _api(s, "POST", f"/repos/{s.github_repo}/releases",
               json={"tag_name": tag, "target_commitish": target_sha, "name": title, "body": body})
    urls = {}
    for path in assets:
        upload = rel["upload_url"].split("{")[0]
        asset = _api(s, "POST", upload, params={"name": path.name}, content=_chunks(path),
                     headers={"Content-Type": "application/octet-stream",
                              "Content-Length": str(path.stat().st_size)}, timeout=1800)
        urls[path.name] = asset["browser_download_url"]
        log.info("release %s : %s envoyé (%.0f Mo)", tag, path.name, path.stat().st_size / 1e6)
    return urls
