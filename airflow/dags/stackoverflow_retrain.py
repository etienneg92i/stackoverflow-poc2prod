"""Réentraîne le baseline et BERT quand les données de main changent, puis propose une PR.

    prepare ─ anything_to_train ─ validate_data ┬ baseline_needed ─ train_baseline ─ evaluate_baseline ┬ publish
                                                └ bert_needed ─ train_bert ─ export_bert_onnx ─ evaluate_bert ┘

- prepare : copie de travail propre de main, empreinte des données comparée à celle des
  modèles en production (src/pipeline/retrain.py) ; rien à faire → le run s'arrête là.
- chaque branche entraîne un candidat dans le dossier du run, puis le compare au modèle en
  production sur le même jeu de test (python -m src.evaluate) ;
- publish : une PR avec les candidats promus (BERT : poids dans une nouvelle release GitHub),
  même si l'autre branche a échoué.
  Sans GITHUB_TOKEN ou avec publish=false, les candidats restent dans le dossier du run.

BERT prend ~1 h sur CPU : train_bert=false pour ne réentraîner que le baseline.
"""
from datetime import datetime, timedelta

from airflow.sdk import Param, chain, dag, get_current_context, task

DAG_ID = "stackoverflow_retrain"


def _paths(plan: dict):
    from pathlib import Path
    run = Path(plan["run_dir"])
    return Path(plan["workspace"]), run, run / "candidate"


@dag(
    dag_id=DAG_ID,
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={
        "force": Param(False, type="boolean", description="réentraîner même si les données n'ont pas changé"),
        "train_bert": Param(True, type="boolean", description="réentraîner aussi BERT (~1 h de CPU)"),
        "bert_epochs": Param(6, type="integer", minimum=1, maximum=20),
        "publish": Param(True, type="boolean", description="ouvrir une PR si un candidat est promu"),
    },
    tags=["stackoverflow", "ml"],
    doc_md=__doc__,
)
def stackoverflow_retrain():

    @task
    def prepare() -> dict:
        from src.pipeline import retrain, workspace
        ctx = get_current_context()
        ws = workspace.sync("retrain")
        p = retrain.plan(ws, force=ctx["params"]["force"], train_bert=ctx["params"]["train_bert"])
        return {**p, "workspace": str(ws), "base_sha": workspace.head(ws),
                "run_dir": str(workspace.run_dir(DAG_ID, ctx["run_id"]))}

    @task.short_circuit
    def anything_to_train(plan: dict) -> bool:
        return plan["baseline"] or plan["bert"]

    @task
    def validate_data(plan: dict) -> str:
        from src.pipeline.workspace import run_module
        return run_module(_paths(plan)[0], "src.validate_data")[1]

    @task.short_circuit(ignore_downstream_trigger_rules=False)
    def baseline_needed(plan: dict) -> bool:
        return plan["baseline"]

    @task(execution_timeout=timedelta(minutes=30))
    def train_baseline(plan: dict) -> str:
        from src.pipeline.workspace import run_module
        ws, _, cand = _paths(plan)
        run_module(ws, "src.train_baseline", "--out", cand)
        return str(cand / "baseline_metrics.json")

    @task
    def evaluate_baseline(plan: dict) -> bool:
        from src.pipeline import retrain
        ws, run, cand = _paths(plan)
        return retrain.evaluate(ws, "baseline", cand, ws / "models", run / "verdict_baseline.json")["promote"]

    @task.short_circuit(ignore_downstream_trigger_rules=False)
    def bert_needed(plan: dict) -> bool:
        return plan["bert"]

    @task(execution_timeout=timedelta(hours=4))
    def train_bert(plan: dict) -> str:
        from src.pipeline.workspace import run_module
        ws, _, cand = _paths(plan)
        epochs = get_current_context()["params"]["bert_epochs"]
        run_module(ws, "src.train_bert", "--out", cand, "--epochs", epochs)
        return str(cand / "bert_metrics.json")

    @task(execution_timeout=timedelta(minutes=30))
    def export_bert_onnx(plan: dict) -> str:
        from src.pipeline.workspace import run_module
        ws, _, cand = _paths(plan)
        run_module(ws, "src.export_onnx", "--models-dir", cand)
        return str(cand / "bert_onnx_metrics.json")

    @task(execution_timeout=timedelta(minutes=30))
    def evaluate_bert(plan: dict) -> bool:
        from src.pipeline import retrain
        from src.pipeline.config import settings
        ws, run, cand = _paths(plan)
        prod = retrain.production_bert(ws, run / "production", settings().workdir / "cache")
        return retrain.evaluate(ws, "bert", cand, prod, run / "verdict_bert.json")["promote"]

    # all_done : un candidat baseline promu est publié même si la branche BERT a échoué.
    @task(trigger_rule="all_done")
    def publish(plan: dict) -> str | None:
        import json
        import logging

        from src.pipeline import retrain, workspace
        from src.pipeline.config import settings
        log = logging.getLogger(__name__)
        ctx = get_current_context()
        ws, run, cand = _paths(plan)
        verdicts = {m: json.loads(f.read_text(encoding="utf-8"))
                    for m in ("baseline", "bert") if (f := run / f"verdict_{m}.json").exists()}
        promoted = [m for m, v in verdicts.items() if v["promote"]]
        if not promoted:
            log.info("aucun candidat promu : pas de PR")
            return None
        s = settings()
        if not ctx["params"]["publish"] or not s.can_publish:
            log.warning("candidats promus (%s) gardés dans %s : publication désactivée ou "
                        "GITHUB_TOKEN absent", ", ".join(promoted), cand)
            return None

        onnx_url = release_url = None
        if "bert" in promoted:
            tag = retrain.release_tag()
            onnx = run / retrain.RELEASE_ONNX
            onnx.write_bytes((cand / retrain.ONNX_DIR / retrain.ONNX_FILE).read_bytes())
            urls = workspace.create_release(
                tag, f"BERT {tag}", verdicts["bert"]["report"], plan["base_sha"],
                [onnx, retrain.zip_bert(cand, run / retrain.RELEASE_ZIP)], s)
            onnx_url = urls[retrain.RELEASE_ONNX]
            release_url = f"https://github.com/{s.github_repo}/releases/tag/{tag}"

        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        title = "Nouveau modèle " + " et ".join(promoted) + f" (Airflow {stamp})"
        promoted_verdicts = {m: verdicts[m] for m in promoted}
        body = retrain.pr_body(promoted_verdicts, plan, f"`{DAG_ID}` / `{ctx['run_id']}`", release_url)
        return workspace.publish_pr(ws, plan["base_sha"], f"model/airflow-{stamp}",
                                    retrain.changes(ws, cand, promoted, onnx_url), title, body, s)

    plan = prepare()
    valid = validate_data(plan)
    b_eval, m_eval = evaluate_baseline(plan), evaluate_bert(plan)
    chain(anything_to_train(plan), valid)
    chain(valid, baseline_needed(plan), train_baseline(plan), b_eval)
    chain(valid, bert_needed(plan), train_bert(plan), export_bert_onnx(plan), m_eval)
    chain([b_eval, m_eval], publish(plan))


stackoverflow_retrain()
