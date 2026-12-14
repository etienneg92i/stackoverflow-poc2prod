"""Contrôle les CSV de data/raw/ avant l'entraînement.

    python -m src.validate_data                    # rapport dans le terminal
    python -m src.validate_data >> "$GITHUB_STEP_SUMMARY"   # le rapport est en markdown

Bloquant (code 1) : format inconnu, fichier sans aucune ligne exploitable, trop de lignes
sans titre ou sans tag, data/tags.json invalide, tag sans aucun exemple d'entraînement.
Avertissements : tags rares, part élevée de lignes hors des tags suivis, doublons.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data import (DataFormatError, detect_format, load_dataset, load_tags,
                      normalize_title, read_source, source_files, split)

MAX_EMPTY_RATE = 0.05     # lignes sans titre ou sans tag tolérées dans un fichier
MIN_KEPT_RATE = 0.30      # en dessous : avertissement (fichier peu lié aux tags suivis)
MIN_TRAIN_PER_TAG = 10    # en dessous : avertissement (tag mal appris)


def _check_tags(tags_path, errors: list[str]) -> list[str]:
    try:
        tags = load_tags(*([tags_path] if tags_path else []))
    except (OSError, ValueError) as e:
        errors.append(f"data/tags.json illisible : {e}")
        return []
    if not tags or len(set(tags)) != len(tags) or not all(isinstance(t, str) for t in tags):
        errors.append("data/tags.json doit être une liste de tags distincts")
    return tags


def _check_file(path: Path, tags: list[str], seen: set, errors: list[str],
                warnings: list[str]) -> list[str]:
    """Contrôle un CSV et renvoie ses lignes du tableau markdown."""
    try:
        fmt, sep = detect_format(path)
    except DataFormatError as e:
        errors.append(str(e))
        return [f"| `{path.name}` | ❌ inconnu | | | | |"]
    if fmt == "posts":   # une ligne par tag : on compte les posts
        raw_rows = len(pd.read_csv(path, dtype=str, usecols=["post_id"])["post_id"].unique())
    else:
        raw_rows = len(pd.read_csv(path, sep=sep, dtype=str, usecols=[0], encoding="utf-8-sig"))
    df = read_source(path)
    empty = raw_rows - len(df)
    kept = df[df["tag"].isin(tags)]
    kept_rate = len(kept) / max(raw_rows, 1)
    key = normalize_title(kept["title"])
    dup = int(key.isin(seen).sum())
    seen.update(key)

    if raw_rows and empty / raw_rows > MAX_EMPTY_RATE:
        errors.append(f"{path.name} : {empty / raw_rows:.0%} de lignes sans titre ou sans tag")
    if kept.empty:
        errors.append(f"{path.name} : aucune ligne avec un tag de data/tags.json")
    elif kept_rate < MIN_KEPT_RATE:
        warnings.append(f"{path.name} : seulement {kept_rate:.0%} des lignes ont un tag suivi")
    if dup:
        warnings.append(f"{path.name} : {dup} titres déjà présents dans un fichier "
                        "précédent (ignorés)")

    rows = [f"| `{path.name}` | {fmt} (`{sep}`) | {raw_rows} | {empty} | "
            f"{len(kept)} ({kept_rate:.0%}) | {dup} |"]
    top_other = df.loc[~df["tag"].isin(tags), "tag"].value_counts().head(5)
    if len(top_other):
        rows.append("|  ↳ tags principaux ignorés : "
                    + ", ".join(f"`{t}` ({n})" for t, n in top_other.items()) + " |||||")
    return rows


def _check_dataset(kw: dict, tags: list[str], errors: list[str],
                   warnings: list[str]) -> list[str]:
    """Contrôle le jeu fusionné (exemples par tag) et renvoie la synthèse markdown."""
    train, test = split(load_dataset(**kw))
    both = pd.concat([train, test])
    counts = pd.crosstab(both["tag"], both["source"]).reindex(tags, fill_value=0)
    train_counts = train["tag"].value_counts().reindex(tags, fill_value=0)
    lines = ["", f"Total : **{len(train)}** exemples d'entraînement, **{len(test)}** de test.",
             "", "<details><summary>Exemples par tag et par source</summary>", "",
             "| Tag | " + " | ".join(f"`{s}`" for s in counts.columns) + " | Train |",
             "|---|" + "---:|" * (len(counts.columns) + 1)]
    lines += [f"| `{tag}` | " + " | ".join(str(v) for v in row) + f" | {train_counts[tag]} |"
              for tag, row in counts.iterrows()]
    lines += ["", "</details>"]
    errors += [f"tag `{t}` : aucun exemple d'entraînement" for t, n in train_counts.items() if n == 0]
    warnings += [f"tag `{t}` : seulement {n} exemples d'entraînement"
                 for t, n in train_counts.items() if 0 < n < MIN_TRAIN_PER_TAG]
    return lines


def check(sources_dir=None, tags_path=None) -> tuple[list[str], list[str], str]:
    """(erreurs, avertissements, rapport markdown)."""
    kw = {k: v for k, v in (("sources_dir", sources_dir), ("tags_path", tags_path)) if v}
    errors, warnings = [], []
    lines = ["## Validation des données", "",
             "| Fichier | Format | Lignes | Sans titre/tag | Tag suivi | Déjà vues |",
             "|---|---|---:|---:|---:|---:|"]
    tags = _check_tags(tags_path, errors)
    files = source_files(*([sources_dir] if sources_dir else []))
    if not files:
        errors.append("aucun CSV dans data/raw/")
    seen = set()
    for path in files:
        lines += _check_file(path, tags, seen, errors, warnings)
    if not errors:
        lines += _check_dataset(kw, tags, errors, warnings)

    lines.append("")
    lines += [f"- ❌ {e}" for e in errors] + [f"- ⚠️ {w}" for w in warnings]
    lines.append("**❌ Données invalides.**" if errors else "**✅ Données valides.**")
    return errors, warnings, "\n".join(lines) + "\n"


def main():
    # Le rapport markdown part sur stdout : la CI le redirige vers $GITHUB_STEP_SUMMARY.
    argparse.ArgumentParser(description="Valide les CSV de data/raw/.").parse_args()
    errors, _, text = check()
    print(text)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
