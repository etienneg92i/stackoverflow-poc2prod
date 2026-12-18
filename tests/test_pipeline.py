"""Étapes du pipeline Airflow (src/pipeline/), sans réseau : les API sont simulées."""
import json
import subprocess
from datetime import datetime, timezone

import httpx
import pytest

from src.data import detect_format, fingerprint, read_source
from src.pipeline import ingest, monitor, retrain, workspace

START = datetime(2026, 12, 7, tzinfo=timezone.utc)
END = datetime(2026, 12, 14, tzinfo=timezone.utc)


# --- ingestion --------------------------------------------------------------------------

def test_new_files_sort_after_existing_ones():
    # src/data.py déduplique dans l'ordre alphabétique : un nouveau fichier ne doit pas
    # passer devant les anciens (leur split changerait).
    existing = ["stackoverflow_posts.csv", "stackoverflow_questions_2026.csv"]
    new = ingest.file_name(END)
    assert sorted([*existing, new]) == [*existing, new]


def test_last_ingested_reads_the_window_end_from_file_names(tmp_path):
    from pathlib import Path
    files = [Path("stackoverflow_posts.csv"), Path("stackoverflow_questions_2026.csv"),
             Path(ingest.file_name(START)), Path(ingest.file_name(END))]
    assert ingest.last_ingested(files) == END
    assert ingest.last_ingested(files[:2]) is None


def _se_api(pages: dict, calls: list):
    def handler(request: httpx.Request):
        calls.append(dict(request.url.params))
        tag = request.url.params["tagged"]
        return httpx.Response(200, json=pages[tag])
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_questions_dedups_and_unescapes():
    calls, slept = [], []
    pages = {
        "python": {"items": [{"question_id": 1, "title": "Can&#39;t parse &quot;JSON&quot;",
                              "tags": ["python", "json"]},
                             {"question_id": 2, "title": "Pandas merge", "tags": ["pandas", "python"]}],
                   "has_more": False, "quota_remaining": 290, "backoff": 3},
        "java": {"items": [{"question_id": 1, "title": "Can&#39;t parse &quot;JSON&quot;",
                            "tags": ["python", "json"]}], "has_more": False},
    }
    out = ingest.fetch_questions(["python", "java"], START, END, client=_se_api(pages, calls),
                                 sleep=slept.append)
    assert [q["question_id"] for q in out] == [1, 2]
    assert out[0]["title"] == 'Can\'t parse "JSON"'
    assert slept == [3, ingest.PAUSE]        # backoff de l'API respecté, sinon une pause
    assert calls[0]["fromdate"] == str(int(START.timestamp()))
    assert calls[0]["todate"] == str(int(END.timestamp()) - 1)   # fenêtre [début, fin)
    assert "key" not in calls[0]


def test_fetch_questions_reports_api_errors():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(
        400, json={"error_id": 502, "error_message": "too many requests"})))
    with pytest.raises(RuntimeError, match="too many requests"):
        ingest.fetch_questions(["python"], START, END, client=client)


def test_to_frame_keeps_tracked_new_titles_and_roundtrips(tmp_path):
    questions = [
        {"title": "How to sort a dict?", "tags": ["python", "dictionary"]},
        {"title": "Already known title", "tags": ["java"]},
        {"title": "Untracked main tag", "tags": ["rust", "python"]},
        {"title": "how to  SORT a dict?", "tags": ["python"]},           # doublon normalisé
        {"title": "A; title with separator", "tags": ["c#", "linq", "a", "b", "c", "d"]},
    ]
    df = ingest.to_frame(questions, ["python", "java", "c#"], {"already known title"})
    assert df["question"].tolist() == ["How to sort a dict?", "A; title with separator"]
    assert df.iloc[1].tolist()[1:] == ["c#", "linq", "a", "b", "c"]   # 5 tags au plus

    path = tmp_path / ingest.file_name(END)
    ingest.write_csv(df, path)
    assert detect_format(path) == ("questions", ";")
    back = read_source(path)
    assert back["title"].tolist() == df["question"].tolist()
    assert back["tag"].tolist() == ["python", "c#"]


# --- empreinte des données et plan de réentraînement ------------------------------------

def test_fingerprint_ignores_line_endings_but_not_content(tmp_path):
    raw, tags = tmp_path / "raw", tmp_path / "tags.json"
    raw.mkdir()
    tags.write_text('["python"]')
    (raw / "a.csv").write_bytes(b"question;tag1\nx;python\n")
    fp = fingerprint(raw, tags)
    (raw / "a.csv").write_bytes(b"question;tag1\r\nx;python\r\n")
    assert fingerprint(raw, tags) == fp
    (raw / "b.csv").write_bytes(b"question;tag1\ny;python\n")
    assert fingerprint(raw, tags) != fp


def _workspace(tmp_path, baseline_fp, bert_fp):
    ws = tmp_path / "ws"
    (ws / "models").mkdir(parents=True)
    for name, fp in (("baseline_metrics.json", baseline_fp), ("bert_metrics.json", bert_fp)):
        (ws / "models" / name).write_text(json.dumps({"accuracy": 0.5, "data": {"fingerprint": fp}}))
    return ws


@pytest.fixture
def current_fp(monkeypatch):
    monkeypatch.setattr(retrain, "run_module", lambda ws, module: (0, "log\nabc123\n"))
    return "abc123"


def test_plan_retrains_only_models_with_stale_data(tmp_path, current_fp):
    p = retrain.plan(_workspace(tmp_path, current_fp, "old"))
    assert (p["fingerprint"], p["baseline"], p["bert"]) == (current_fp, False, True)
    assert retrain.plan(_workspace(tmp_path / "2", current_fp, current_fp))["bert"] is False


def test_plan_force_and_bert_switch(tmp_path, current_fp):
    ws = _workspace(tmp_path, current_fp, "old")
    p = retrain.plan(ws, force=True, train_bert=False)
    assert (p["baseline"], p["bert"]) == (True, False)
    assert "désactivé" in p["reasons"]["bert"]


def test_changes_point_dockerfile_to_the_new_release(tmp_path):
    ws, cand = tmp_path / "ws", tmp_path / "cand"
    ws.mkdir()
    (ws / "Dockerfile").write_text("FROM python\nARG BERT_ONNX_URL=https://old/v1.0/m.onnx\nRUN x\n")
    out = retrain.changes(ws, cand, ["baseline", "bert"], "https://new/bert-1/m.onnx")
    assert out["models/baseline_metrics.json"] == cand / "baseline_metrics.json"
    assert out["models/girard_etienne_bert_onnx/labels.json"] == cand / "girard_etienne_bert_onnx/labels.json"
    assert b"ARG BERT_ONNX_URL=https://new/bert-1/m.onnx\nRUN x" in out["Dockerfile"]
    assert "Dockerfile" not in retrain.changes(ws, cand, ["baseline"])
    with pytest.raises(workspace.PipelineError):
        retrain.changes(ws, cand, ["bert"])


def test_dockerfile_of_the_repo_names_the_served_bert():
    from src.paths import ROOT
    assert retrain.bert_onnx_url(ROOT).endswith(".onnx")


def test_pr_body_lists_reports_and_skipped_models():
    plan = {"fingerprint": "abc", "reasons": {"baseline": "données modifiées", "bert": "désactivé"}}
    body = retrain.pr_body({"baseline": {"report": "## Rapport baseline"}}, plan, "run 1", None)
    assert "## Rapport baseline" in body
    assert "bert (désactivé)" in body
    assert "`abc`" in body


# --- copie de travail -------------------------------------------------------------------

def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                   check=True, capture_output=True)


def test_sync_clones_then_resets_to_the_branch(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "f.txt").write_text("v1")
    _git(origin, "add", ".")
    _git(origin, "commit", "-q", "-m", "v1")
    monkeypatch.setenv("SO_REPO_URL", str(origin))
    monkeypatch.setenv("SO_WORKDIR", str(tmp_path / "work"))

    ws = workspace.sync("t")
    assert (ws / "f.txt").read_text() == "v1"
    (ws / "f.txt").write_text("modifié à la main")
    (ws / "junk.txt").write_text("x")
    (origin / "f.txt").write_text("v2")
    _git(origin, "commit", "-q", "-am", "v2")

    ws = workspace.sync("t")
    assert (ws / "f.txt").read_text() == "v2"
    assert not (ws / "junk.txt").exists()
    assert workspace.run_dir("dag", "manual__2026-12-18T10:00:00+00:00").name == "manual__2026-12-18T10_00_00_00_00"


def test_run_module_checks_exit_codes(tmp_path):
    (tmp_path / "ok_mod.py").write_text("print('bonjour')", encoding="utf-8")
    (tmp_path / "ko_mod.py").write_text("import sys; print('raté'); sys.exit(1)", encoding="utf-8")
    assert workspace.run_module(tmp_path, "ok_mod") == (0, "bonjour\n")
    assert workspace.run_module(tmp_path, "ko_mod", ok_codes=(0, 1))[0] == 1
    with pytest.raises(workspace.PipelineError, match="raté"):
        workspace.run_module(tmp_path, "ko_mod")


def test_publishing_requires_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(workspace.PipelineError, match="GITHUB_TOKEN"):
        workspace.publish_pr(tmp_path, "sha", "b", {}, "t", "b")


# --- surveillance -----------------------------------------------------------------------

API = "https://api.test"


def _prod(health=None, wrong_tag=None, deployed_acc=0.5, main_acc=0.5):
    def handler(request: httpx.Request):
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json=health or {"status": "ok", "models": ["baseline", "bert"]})
        if path == "/predict/batch":
            body = json.loads(request.content)
            tags = [wrong_tag or monitor.CASES[t] for t in body["titles"]]
            return httpx.Response(200, json={"results": [{"tag": t} for t in tags]})
        if path == "/models":
            return httpx.Response(200, json=[{"id": m, "accuracy": deployed_acc} for m in monitor.MODELS])
        if request.url.host == "raw.githubusercontent.com":
            return httpx.Response(200, json={"accuracy": main_acc})
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_monitor_checks_pass_on_a_healthy_api():
    assert monitor.check_health(API, _prod())["seconds"] >= 0
    assert set(monitor.check_predictions(API, _prod())) == set(monitor.MODELS)
    assert monitor.check_deployed_metrics(API, "o/r", client=_prod()) == {"baseline": 0.5, "bert": 0.5}


def test_monitor_health_fails_when_a_model_is_missing():
    client = _prod(health={"status": "ok", "models": ["baseline"]})
    with pytest.raises(monitor.CheckFailed, match="bert"):
        monitor.check_health(API, client)


def test_monitor_predictions_fail_on_a_wrong_tag():
    client = _prod(wrong_tag="php")
    with pytest.raises(monitor.CheckFailed, match="attendu python"):
        monitor.check_predictions(API, client)


def test_monitor_detects_a_stale_deployment():
    client = _prod(deployed_acc=0.4)
    with pytest.raises(monitor.CheckFailed, match="pas celui de main"):
        monitor.check_deployed_metrics(API, "o/r", client=client)
