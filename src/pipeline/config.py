"""Réglages du pipeline, lus dans l'environnement (fichier airflow/.env avec Docker Compose)."""
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = "https://github.com/etienneg92i/stackoverflow-poc2prod.git"
DEFAULT_API = "https://stackoverflow-tagger.onrender.com"


@dataclass(frozen=True)
class Settings:
    repo_url: str      # dépôt cloné dans les copies de travail (URL ou chemin local)
    repo_ref: str      # branche suivie
    workdir: Path      # copies de travail, dossiers des runs, cache
    github_token: str  # jeton GitHub (contents + pull requests) : vide = pas de publication
    github_repo: str   # owner/name, pour l'API GitHub
    api_url: str       # API en production, contrôlée par le DAG de surveillance
    stackexchange_key: str  # clé d'application Stack Exchange (facultative : quota 300 → 10 000/jour)
    python: str        # interpréteur des étapes ML (environnement séparé d'Airflow, voir airflow/)

    @property
    def can_publish(self) -> bool:
        return bool(self.github_token and self.github_repo)


def _repo_slug(url: str) -> str:
    m = re.search(r"github\.com[/:]([^/]+/[^/]+?)(?:\.git)?/?$", url)
    return m.group(1) if m else ""


def settings() -> Settings:
    env = os.environ.get
    repo_url = env("SO_REPO_URL", DEFAULT_REPO)
    return Settings(
        repo_url=repo_url,
        repo_ref=env("SO_REPO_REF", "main"),
        workdir=Path(env("SO_WORKDIR", Path.home() / ".so-pipeline")),
        github_token=env("GITHUB_TOKEN", ""),
        github_repo=env("GITHUB_REPOSITORY", "") or _repo_slug(repo_url) or _repo_slug(DEFAULT_REPO),
        api_url=env("SO_API_URL", DEFAULT_API).rstrip("/"),
        stackexchange_key=env("STACKEXCHANGE_KEY", ""),
        python=env("SO_PYTHON", sys.executable),
    )
