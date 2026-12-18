"""Chargement des données StackOverflow (titre -> tag principal).

Toutes les sources sont des CSV posés dans `data/raw/`. Deux formats sont reconnus
(séparateur détecté automatiquement) :

- « posts »     : post_id, tag_name, tag_id, tag_position, title  (une ligne par tag ;
                  le tag principal est celui de tag_position == 0) ;
- « questions » : question, tag1, tag2, ...                        (tag principal = tag1).

Ajouter des données = déposer un nouveau CSV dans `data/raw/`.

- **Tags** : les tags prédits sont figés dans `data/tags.json` (c'est le contrat de l'API
  et de la tête de BERT) ; les lignes dont le tag principal n'y figure pas sont ignorées.
- **Split** : il est fait source par source (80/20 stratifié, graine fixe), donc ajouter
  un fichier ne modifie jamais le jeu de test des fichiers déjà présents. Les métriques
  restent comparables d'un entraînement à l'autre.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.paths import MODELS_DIR, ROOT  # noqa: F401  (réexporté)

DATA_DIR = ROOT / "data"
SOURCES_DIR = DATA_DIR / "raw"
TAGS_PATH = DATA_DIR / "tags.json"
TEST_SIZE = 0.2
SEED = 42

FORMATS = {
    "posts": {"post_id", "tag_name", "tag_position", "title"},
    "questions": {"question", "tag1"},
}


class DataFormatError(ValueError):
    pass


def load_tags(path=TAGS_PATH) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def detect_format(path) -> tuple[str, str]:
    """(nom du format, séparateur) d'après la ligne d'en-tête."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline().strip()
    for sep in (",", ";", "\t"):
        cols = {c.strip().strip('"').lower() for c in header.split(sep)}
        for name, required in FORMATS.items():
            if required <= cols:
                return name, sep
    raise DataFormatError(
        f"{Path(path).name} : format inconnu (en-tête : {header[:120]!r}). Colonnes attendues : "
        + " ou ".join(", ".join(sorted(r)) for r in FORMATS.values()))


def read_source(path) -> pd.DataFrame:
    """Toutes les lignes exploitables d'un fichier : colonnes `title` et `tag` (non filtrées)."""
    fmt, sep = detect_format(path)
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    if fmt == "posts":
        df = df[df["tag_position"].str.strip() == "0"].drop_duplicates("post_id")
        df = df.rename(columns={"tag_name": "tag"})
    else:
        df = df.rename(columns={"question": "title", "tag1": "tag"})
        df = df.drop_duplicates("title")
    df = df[["title", "tag"]].apply(lambda s: s.str.strip())
    df["tag"] = df["tag"].str.lower()
    return df[(df["title"] != "") & (df["tag"] != "")].reset_index(drop=True)


def source_files(sources_dir=SOURCES_DIR) -> list[Path]:
    """Les CSV sources, triés par nom (ordre stable : les plus anciens d'abord)."""
    return sorted(Path(sources_dir).glob("*.csv"))


def fingerprint(sources_dir=SOURCES_DIR, tags_path=TAGS_PATH) -> str:
    """Empreinte des données d'entraînement (CSV sources + tags suivis).

    Enregistrée dans les métriques de chaque modèle entraîné : l'orchestrateur ne réentraîne
    que si elle a changé. Les fins de ligne sont normalisées (même empreinte sous Windows).
    """
    h = hashlib.sha256()
    for path in [*source_files(sources_dir), Path(tags_path)]:
        h.update(path.name.encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def source_label(source: str) -> str:
    """Nom lisible d'une source (nom de fichier sans extension) pour l'app et les rapports.

    Les fichiers d'ingestion hebdomadaire (src/pipeline/ingest.py) sont datés.
    """
    import re
    if m := re.fullmatch(r"stackoverflow_questions_(\d{4})_(\d{2})_(\d{2})", source):
        return f"Ingestion du {m[3]}/{m[2]}/{m[1]}"
    if m := re.fullmatch(r"stackoverflow_questions_(\d{4})", source):
        return f"Questions {m[1]}"
    if source == "stackoverflow_posts":
        return "Posts 2009"
    return source


def normalize_title(s: pd.Series) -> pd.Series:
    return s.str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()


def load_dataset(sources_dir=SOURCES_DIR, tags_path=TAGS_PATH) -> pd.DataFrame:
    """Une ligne par question : `title`, `tag` (parmi data/tags.json), `source` (nom du fichier).

    Un titre déjà présent dans un fichier précédent (ordre alphabétique) est ignoré, pour
    qu'une même question ne puisse pas se retrouver à la fois en train et en test.
    """
    tags = set(load_tags(tags_path))
    frames, seen = [], set()
    for path in source_files(sources_dir):
        df = read_source(path)
        df = df[df["tag"].isin(tags)]
        key = normalize_title(df["title"])
        df = df[~key.isin(seen)].assign(source=path.stem)
        seen.update(key)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"aucun CSV dans {sources_dir}")
    return pd.concat(frames, ignore_index=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) : split 80/20 stratifié fait indépendamment pour chaque source.

    Les tags trop rares dans une source (moins de 2 exemples) vont entièrement en train. Une
    source trop petite pour un split stratifié (moins d'exemples de test que de tags) est
    découpée sans stratification.
    """
    import math

    from sklearn.model_selection import train_test_split

    trains, tests = [], []
    for _, part in df.groupby("source", sort=True):
        counts = part["tag"].value_counts()
        rare = part["tag"].isin(counts[counts < 2].index)
        kept = part[~rare]
        n_test, n_tags = math.ceil(len(kept) * TEST_SIZE), kept["tag"].nunique()
        stratify = kept["tag"] if min(n_test, len(kept) - n_test) >= n_tags else None
        train, test = train_test_split(kept, test_size=TEST_SIZE, random_state=SEED,
                                       stratify=stratify)
        trains += [train, part[rare]]
        tests.append(test)
    return pd.concat(trains), pd.concat(tests)
