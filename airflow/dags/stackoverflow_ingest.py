"""Chaque semaine, ajoute les nouvelles questions StackOverflow aux données, par une PR.

    prepare ─ fetch_questions ─ has_new_questions ─ validate_data ─ publish

- fetch_questions : questions des 20 tags suivis créées depuis la fin du dernier fichier
  ingéré (date dans son nom ; à défaut, les 28 derniers jours), via l'API Stack Exchange.
  On garde celles dont le tag principal est suivi et dont le titre est nouveau ;
- has_new_questions : moins de `min_rows` questions → rien n'est publié, la fenêtre
  s'élargira au run suivant (un fichier trop petit n'apporte rien et son jeu de test
  ne serait pas représentatif) ;
- validate_data : le CSV est ajouté à une copie propre de main et validé
  (python -m src.validate_data) ;
- publish : PR « data/ingest-… » avec le CSV. La CI GitHub (retrain.yml) y commente la
  comparaison candidat / production ; une fois fusionnée, stackoverflow_retrain réentraîne.
"""
from datetime import datetime, timedelta

from airflow.sdk import Param, chain, dag, get_current_context, task

DAG_ID = "stackoverflow_ingest"


@dag(
    dag_id=DAG_ID,
    schedule="@weekly",
    start_date=datetime(2026, 12, 7),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    params={
        "max_pages": Param(3, type="integer", minimum=1, maximum=10,
                           description="pages de 100 questions par tag (quota sans clé : 300 requêtes/jour)"),
        "min_rows": Param(200, type="integer", minimum=1,
                          description="nombre de nouvelles questions à partir duquel on publie"),
        "publish": Param(True, type="boolean", description="ouvrir une PR avec les nouvelles données"),
    },
    tags=["stackoverflow", "data"],
    doc_md=__doc__,
)
def stackoverflow_ingest():

    @task
    def prepare() -> dict:
        from datetime import timezone

        from src.data import source_files
        from src.pipeline import ingest, workspace
        ctx = get_current_context()
        ws = workspace.sync("ingest")
        end = datetime.now(timezone.utc)
        start = ingest.last_ingested(source_files(ws / "data" / "raw")) or end - timedelta(days=28)
        return {"workspace": str(ws), "base_sha": workspace.head(ws),
                "run_dir": str(workspace.run_dir(DAG_ID, ctx["run_id"])),
                "start": start.isoformat(), "end": end.isoformat()}

    @task
    def fetch_questions(plan: dict) -> dict:
        from pathlib import Path

        from src.data import load_tags, normalize_title, read_source, source_files
        from src.pipeline import ingest
        from src.pipeline.config import settings
        ws, run = Path(plan["workspace"]), Path(plan["run_dir"])
        start, end = datetime.fromisoformat(plan["start"]), datetime.fromisoformat(plan["end"])
        tags = load_tags(ws / "data" / "tags.json")
        questions = ingest.fetch_questions(tags, start, end, key=settings().stackexchange_key,
                                           max_pages=get_current_context()["params"]["max_pages"])
        known = set()
        for f in source_files(ws / "data" / "raw"):
            known.update(normalize_title(read_source(f)["title"]))
        df = ingest.to_frame(questions, tags, known)
        path = run / ingest.file_name(end)
        ingest.write_csv(df, path)
        counts = df["tag1"].value_counts().to_dict()
        print(f"{len(questions)} questions récupérées, {len(df)} retenues : {counts}")
        return {"csv": str(path), "fetched": len(questions), "kept": len(df), "by_tag": counts}

    @task.short_circuit
    def has_new_questions(result: dict) -> bool:
        min_rows = get_current_context()["params"]["min_rows"]
        if result["kept"] < min_rows:
            print(f"{result['kept']} nouvelles questions < {min_rows} : rien à publier cette fois")
        return result["kept"] >= min_rows

    @task
    def validate_data(plan: dict, result: dict) -> str:
        import shutil
        from pathlib import Path

        from src.pipeline.workspace import run_module
        ws = Path(plan["workspace"])
        shutil.copy(result["csv"], ws / "data" / "raw")
        _, report = run_module(ws, "src.validate_data")
        return report

    @task
    def publish(plan: dict, result: dict, report: str) -> str | None:
        import logging
        from pathlib import Path

        from src.pipeline import workspace
        from src.pipeline.config import settings
        s = settings()
        if not get_current_context()["params"]["publish"] or not s.can_publish:
            logging.getLogger(__name__).warning(
                "CSV gardé dans %s : publication désactivée ou GITHUB_TOKEN absent", result["csv"])
            return None
        csv = Path(result["csv"])
        start, end = plan["start"][:10], plan["end"][:10]
        title = f"Ajout des questions StackOverflow du {start} au {end}"
        body = (f"Proposé par le DAG Airflow `{DAG_ID}` : {result['fetched']} questions "
                f"récupérées via l'API Stack Exchange, **{result['kept']}** retenues (tag "
                f"principal suivi, titre nouveau).\n\n{report}")
        return workspace.publish_pr(Path(plan["workspace"]), plan["base_sha"],
                                    f"data/ingest-{end}", {f"data/raw/{csv.name}": csv},
                                    title, body, s)

    plan = prepare()
    result = fetch_questions(plan)
    report = validate_data(plan, result)
    chain(has_new_questions(result), report)
    publish(plan, result, report)


stackoverflow_ingest()
