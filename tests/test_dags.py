"""Les DAG Airflow se chargent et ont la structure attendue (ignoré si Airflow est absent)."""
import pytest

# airflow.sdk et non airflow : sans Airflow installé, le dossier airflow/ du dépôt se
# ferait passer pour le paquet.
pytest.importorskip("airflow.sdk")

from src.paths import ROOT  # noqa: E402

DAGS_DIR = ROOT / "airflow" / "dags"


@pytest.fixture(scope="module")
def dagbag():
    try:
        from airflow.dag_processing.dagbag import DagBag
    except ImportError:                       # Airflow < 3.1
        from airflow.models.dagbag import DagBag
    return DagBag(dag_folder=str(DAGS_DIR))  # exemples désactivés par AIRFLOW__CORE__LOAD_EXAMPLES


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}
    assert set(dagbag.dag_ids) == {"stackoverflow_ingest", "stackoverflow_retrain",
                                   "stackoverflow_monitor"}


def _downstream(dag, task_id):
    return set(dag.get_task(task_id).downstream_task_ids)


def test_retrain_structure(dagbag):
    dag = dagbag.get_dag("stackoverflow_retrain")
    assert _downstream(dag, "validate_data") == {"baseline_needed", "bert_needed"}
    assert _downstream(dag, "train_bert") == {"export_bert_onnx"}
    publish = dag.get_task("publish")
    assert {"evaluate_baseline", "evaluate_bert"} <= publish.upstream_task_ids
    assert publish.trigger_rule == "all_done"
    assert dag.max_active_runs == 1


def test_ingest_and_monitor_structure(dagbag):
    ingest = dagbag.get_dag("stackoverflow_ingest")
    assert _downstream(ingest, "has_new_questions") == {"validate_data"}
    monitor = dagbag.get_dag("stackoverflow_monitor")
    assert _downstream(monitor, "health") == {"predictions", "deployed_metrics"}
