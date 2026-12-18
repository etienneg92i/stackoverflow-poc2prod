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
PAUSE = 0.25   # s entre deux requêtes : l'API bannit ~1 jour une IP trop rapide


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
            sleep(max(PAUSE, int(data.get("backoff") or 0)))   # backoff : imposé par l'API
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


def _output(**values):
    """Sorties d'étape GitHub Actions (si on tourne dans Actions)."""
    import os
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in values.items())


def main(argv=None) -> None:
    """python -m src.pipeline.ingest : ajoute un CSV de nouvelles questions à data/raw/.

    Utilisé par le workflow GitHub ingest.yml (et équivalent au DAG stackoverflow_ingest).
    Rien n'est écrit s'il y a moins de --min-rows nouvelles questions.
    """
    import argparse
    import os
    from datetime import timedelta

    from src.data import SOURCES_DIR, TAGS_PATH, load_tags, normalize_title, read_source, source_files
    p = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    p.add_argument("--min-rows", type=int, default=200)
    p.add_argument("--max-pages", type=int, default=3)
    p.add_argument("--sources-dir", type=Path, default=SOURCES_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    files = source_files(args.sources_dir)
    end = datetime.now(timezone.utc)
    start = last_ingested(files) or end - timedelta(days=28)
    tags = load_tags(TAGS_PATH)
    questions = fetch_questions(tags, start, end, key=os.environ.get("STACKEXCHANGE_KEY", ""),
                                max_pages=args.max_pages)
    known = set()
    for f in files:
        known.update(normalize_title(read_source(f)["title"]))
    df = to_frame(questions, tags, known)

    print(f"## Ingestion du {start:%d/%m/%Y} au {end:%d/%m/%Y}\n")
    print(f"{len(questions)} questions récupérées via l'API Stack Exchange, "
          f"**{len(df)}** retenues (tag principal suivi, titre nouveau).\n")
    if len(df) < args.min_rows:
        print(f"Moins de {args.min_rows} : rien n'est ajouté, la fenêtre s'élargira au prochain run.")
        _output(csv="", kept=len(df))
        return
    path = args.sources_dir / file_name(end)
    write_csv(df, path)
    print("| Tag | Questions |\n|---|---:|")
    print("\n".join(f"| `{t}` | {n} |" for t, n in df["tag1"].value_counts().items()))
    print(f"\nFichier ajouté : `{path.name}`")
    _output(csv=path.as_posix(), kept=len(df), start=f"{start:%Y-%m-%d}", end=f"{end:%Y-%m-%d}")


if __name__ == "__main__":
    main()
