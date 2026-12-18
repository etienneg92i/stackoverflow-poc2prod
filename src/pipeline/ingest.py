"""Nouvelles questions StackOverflow via l'API Stack Exchange (https://api.stackexchange.com).

Pour chaque tag suivi, on récupère les questions créées dans la fenêtre [début, fin), puis on
garde celles dont le tag principal (le premier) est suivi et dont le titre n'est pas déjà
dans les données. Le résultat est un CSV au format « questions » de src/data.py :
`question;tag1;…;tag5`, déposé dans data/raw/ par une PR.

La fenêtre commence à la fin de la précédente (date dans le nom du dernier fichier) : tant
qu'il n'y a pas assez de questions pour un fichier utile, rien n'est publié et la fenêtre
s'élargit au run suivant. Sans clé, l'API accorde 300 requêtes par jour et par IP : une
requête par tag et par page (20 tags, 3 pages de 100 au plus par défaut) reste dedans.
"""
import html
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

log = logging.getLogger(__name__)
API = "https://api.stackexchange.com/2.3/questions"
PREFIX = "stackoverflow_questions_"


def file_name(end: datetime) -> str:
    """Nom du CSV d'une fenêtre se terminant à `end`.

    Il doit être trié après les fichiers existants (src/data.py déduplique dans l'ordre
    alphabétique et le split de chaque fichier doit rester stable) :
    « stackoverflow_questions_2026.csv » < « stackoverflow_questions_2026_12_21.csv ».
    """
    return f"{PREFIX}{end:%Y_%m_%d}.csv"


def last_ingested(files: list[Path]) -> datetime | None:
    """Fin de la fenêtre du dernier fichier ingéré (d'après son nom), ou None."""
    dates = [datetime.strptime(m.group(1), "%Y_%m_%d").replace(tzinfo=timezone.utc)
             for f in files if (m := re.fullmatch(rf"{PREFIX}(\d{{4}}_\d{{2}}_\d{{2}})\.csv", f.name))]
    return max(dates, default=None)


def _page(client: httpx.Client, tag: str, page: int, start: datetime, end: datetime,
          key: str) -> dict:
    """Une page de résultats de l'API pour `tag` (erreur explicite si l'API refuse)."""
    params = {"site": "stackoverflow", "tagged": tag, "sort": "creation", "order": "desc",
              "fromdate": int(start.timestamp()), "todate": int(end.timestamp()) - 1,
              "pagesize": 100, "page": page}
    if key:
        params["key"] = key
    r = client.get(API, params=params)
    data = r.json()
    if r.status_code != 200 or "error_id" in data:
        raise RuntimeError(f"API Stack Exchange : {data.get('error_message', r.text[:300])}")
    return data


def fetch_questions(tags: list[str], start: datetime, end: datetime, key: str = "",
                    max_pages: int = 1, client: httpx.Client | None = None,
                    sleep=time.sleep) -> list[dict]:
    """Questions créées dans [start, end) portant l'un des `tags` (dédupliquées)."""
    client = client or httpx.Client(timeout=30)
    found: dict[int, dict] = {}
    for i, tag in enumerate(tags, 1):
        for page in range(1, max_pages + 1):
            data = _page(client, tag, page, start, end, key)
            for q in data.get("items", []):
                found.setdefault(q["question_id"], {"question_id": q["question_id"],
                                                    "title": html.unescape(q["title"]),
                                                    "tags": q.get("tags", [])})
            log.info("tag %d/%d, page %d : %d questions (quota restant %s)", i, len(tags), page,
                     len(data.get("items", [])), data.get("quota_remaining"))
            if data.get("backoff"):          # demandé par l'API avant la requête suivante
                sleep(int(data["backoff"]))
            if not data.get("has_more"):
                break
    return list(found.values())


def to_frame(questions: list[dict], tracked: list[str], known_titles: set[str]) -> pd.DataFrame:
    """Lignes au format « questions » : tag principal suivi, titre nouveau (normalisé)."""
    from src.data import normalize_title
    tracked = set(tracked)
    rows = []
    for q in questions:
        tags = [t.lower() for t in q["tags"]][:5]
        if tags and tags[0] in tracked and q["title"].strip():
            rows.append([q["title"].strip(), *tags, *[""] * (5 - len(tags))])
    df = pd.DataFrame(rows, columns=["question", "tag1", "tag2", "tag3", "tag4", "tag5"])
    key = normalize_title(df["question"])
    return df[~key.isin(known_titles) & ~key.duplicated()].reset_index(drop=True)


def write_csv(df: pd.DataFrame, path) -> None:
    df.to_csv(path, sep=";", index=False, encoding="utf-8")
