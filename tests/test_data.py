"""Couche données (src/data.py), validation (src/validate_data.py) et critère de promotion."""
import json

import pandas as pd
import pytest

from src.data import (DataFormatError, detect_format, load_dataset, read_source, source_label,
                      split)
from src.evaluate import report
from src.validate_data import check

TAGS = ["python", "java", "c#"]


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def tags_path(tmp_path):
    return write(tmp_path / "tags.json", json.dumps(TAGS))


def posts_csv(path, n=30):
    rows = ["post_id,tag_name,tag_id,tag_position,title"]
    for i in range(n):
        tag = TAGS[i % 3]
        rows += [f"{i},{tag},1,0,{tag} question number {i}", f"{i},other,2,1,{tag} question number {i}"]
    return write(path, "\n".join(rows) + "\n")


def questions_csv(path, n=30, offset=1000):
    rows = ["question;tag1;tag2;tag3;tag4;tag5"]
    rows += [f"{TAGS[i % 3]} new question {offset + i};{TAGS[i % 3]};misc;;;" for i in range(n)]
    return write(path, "\n".join(rows) + "\n")


def test_detects_both_formats(tmp_path):
    assert detect_format(posts_csv(tmp_path / "a.csv")) == ("posts", ",")
    assert detect_format(questions_csv(tmp_path / "b.csv")) == ("questions", ";")
    unknown = write(tmp_path / "c.csv", "foo,bar\n1,2\n")
    with pytest.raises(DataFormatError):
        detect_format(unknown)


def test_read_source_keeps_main_tag_only(tmp_path):
    df = read_source(posts_csv(tmp_path / "a.csv", n=6))
    assert len(df) == 6
    assert "other" not in set(df["tag"])
    q = read_source(write(tmp_path / "q.csv", "question;tag1;tag2\n  Hello  ;Python;x\n;java;\n"))
    assert q.to_dict("records") == [{"title": "Hello", "tag": "python"}]


def test_load_dataset_filters_tags_and_dedups_across_sources(tmp_path, tags_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    posts_csv(raw / "a_posts.csv", n=9)
    write(raw / "b_new.csv", "question;tag1\nPYTHON question number 0;python\nRust stuff;rust\n"
                             "Brand new;java\n")
    df = load_dataset(raw, tags_path)
    assert df.groupby("source").size().to_dict() == {"a_posts": 9, "b_new": 1}
    assert df.loc[df.source == "b_new", "title"].tolist() == ["Brand new"]


def test_adding_a_source_keeps_existing_test_split(tmp_path, tags_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    posts_csv(raw / "a_posts.csv", n=60)
    _, test_before = split(load_dataset(raw, tags_path))
    questions_csv(raw / "b_questions.csv", n=60)
    train, test_after = split(load_dataset(raw, tags_path))
    pd.testing.assert_frame_equal(test_before, test_after[test_after.source == "a_posts"])
    assert set(test_after.source) == {"a_posts", "b_questions"}
    assert not set(train.title) & set(test_after.title)


def test_validation_passes_on_good_data(tmp_path, tags_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    posts_csv(raw / "a.csv", n=60)
    questions_csv(raw / "b.csv", n=60)
    errors, _, text = check(raw, tags_path)
    assert not errors
    assert "Données valides" in text


def test_validation_rejects_unknown_format_and_unrelated_file(tmp_path, tags_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    posts_csv(raw / "a.csv", n=60)
    write(raw / "b.csv", "text,label\nhello,python\n")
    write(raw / "c.csv", "question;tag1\nSomething;rust\n")
    errors, _, _ = check(raw, tags_path)
    assert any("format inconnu" in e for e in errors)
    assert any("c.csv" in e and "aucune ligne" in e for e in errors)


def _m(acc, f1, by_source):
    return {"accuracy": acc, "f1_macro": f1, "n": 300,
            "by_source": {s: {"accuracy": a, "f1_macro": a, "n": n}
                          for s, (a, n) in by_source.items()}}


def test_promotion_gate():
    prod = _m(0.60, 0.50, {"old": (0.60, 200), "new": (0.30, 100)})
    better = _m(0.65, 0.55, {"old": (0.59, 200), "new": (0.55, 100)})
    assert report(better, prod, 0.01)[1]
    worse = _m(0.58, 0.55, {"old": (0.60, 200), "new": (0.55, 100)})
    assert not report(worse, prod, 0.01)[1]
    forgets_old = _m(0.65, 0.55, {"old": (0.55, 200), "new": (0.80, 100)})
    text, ok = report(forgets_old, prod, 0.01)
    assert not ok
    assert "`old`" in text
    assert report(better, None, 0.01)[1]


def test_split_handles_sources_too_small_to_stratify(tmp_path, tags_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    posts_csv(raw / "a.csv", n=60)
    # 6 questions sur 3 tags (2 chacun) : 2 exemples de test < 3 tags, pas de stratification.
    rows = "".join(f"Small question {i};{TAGS[i % 3]}\n" for i in range(6))
    write(raw / "b_small.csv", "question;tag1\n" + rows)
    train, test = split(load_dataset(raw, tags_path))
    assert (test["source"] == "b_small").sum() == 2
    assert (train["source"] == "b_small").sum() == 4


def test_source_labels_are_readable_and_dated():
    assert source_label("stackoverflow_posts") == "Posts 2009"
    assert source_label("stackoverflow_questions_2026") == "Questions 2026"
    assert source_label("stackoverflow_questions_2027_01_04") == "Ingestion du 04/01/2027"
    assert source_label("my_custom_file") == "my_custom_file"
