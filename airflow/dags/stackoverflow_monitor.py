"""Chaque matin, vérifie l'API en production (Render).

    health ┬ predictions
           └ deployed_metrics

- health : /health répond et les deux modèles sont chargés (retries : le plan gratuit de
  Render met ~1 min à sortir de veille) ;
- predictions : les deux modèles trouvent le bon tag sur des titres évidents ;
- deployed_metrics : les métriques servies sont celles de main, sinon le dernier modèle
  fusionné n'est pas en ligne (build ou déploiement Render en échec).
"""
from datetime import datetime, timedelta

from airflow.sdk import chain, dag, task


@dag(
    dag_id="stackoverflow_monitor",
    schedule="0 7 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
    tags=["stackoverflow", "monitoring"],
    doc_md=__doc__,
)
def stackoverflow_monitor():

    @task
    def health() -> dict:
        from src.pipeline import monitor
        from src.pipeline.config import settings
        return monitor.check_health(settings().api_url)

    @task
    def predictions() -> dict:
        from src.pipeline import monitor
        from src.pipeline.config import settings
        return monitor.check_predictions(settings().api_url)

    @task
    def deployed_metrics() -> dict:
        from src.pipeline import monitor
        from src.pipeline.config import settings
        s = settings()
        return monitor.check_deployed_metrics(s.api_url, s.github_repo, s.repo_ref)

    chain(health(), [predictions(), deployed_metrics()])


stackoverflow_monitor()
