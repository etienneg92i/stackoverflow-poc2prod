"""Contrôles de l'API en production (DAG stackoverflow_monitor).

Chaque contrôle lève CheckFailed avec un message clair si quelque chose ne va pas : la tâche
Airflow échoue et le run apparaît en rouge. Sur le plan gratuit de Render, le service dort
après 15 min sans requête : le premier appel peut prendre ~1 min (d'où le long délai).
"""
import logging
import time

import httpx

log = logging.getLogger(__name__)
TIMEOUT = httpx.Timeout(120, connect=30)
MODELS = ("baseline", "bert")

# Titres sans ambiguïté : les deux modèles doivent trouver ce tag.
CASES = {
    "How to parse JSON in Python?": "python",
    "jQuery click event fires twice": "jquery",
    "Java NullPointerException when calling method": "java",
}
# Fichier de métriques de main correspondant à ce que sert l'image Docker.
METRICS_FILES = {"baseline": "models/baseline_metrics.json", "bert": "models/bert_onnx_metrics.json"}


class CheckFailed(AssertionError):
    pass


def _client(client):
    return client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)


def check_health(api_url: str, client: httpx.Client | None = None) -> dict:
    """/health répond « ok » et les deux modèles sont chargeables."""
    c = _client(client)
    t0 = time.monotonic()
    r = c.get(f"{api_url}/health")
    elapsed = time.monotonic() - t0
    if r.status_code != 200:
        raise CheckFailed(f"/health : HTTP {r.status_code}")
    body = r.json()
    missing = [m for m in MODELS if m not in body.get("models", [])]
    if body.get("status") != "ok" or missing:
        raise CheckFailed(f"/health : {body} (modèles manquants : {missing})")
    log.info("/health ok en %.1f s : %s", elapsed, body)
    return {"version": body.get("version"), "seconds": round(elapsed, 2)}


def check_predictions(api_url: str, client: httpx.Client | None = None) -> dict:
    """Chaque modèle trouve le bon tag sur des titres évidents (lot de /predict/batch)."""
    c = _client(client)
    errors, latency = [], {}
    for model in MODELS:
        t0 = time.monotonic()
        r = c.post(f"{api_url}/predict/batch",
                   json={"titles": list(CASES), "model": model, "top_k": 1})
        latency[model] = round(time.monotonic() - t0, 2)
        if r.status_code != 200:
            errors.append(f"{model} : HTTP {r.status_code} {r.text[:200]}")
            continue
        for title, res in zip(CASES, r.json()["results"]):
            if res["tag"] != CASES[title]:
                errors.append(f"{model} : « {title} » → {res['tag']} (attendu {CASES[title]})")
    if errors:
        raise CheckFailed("prédictions incorrectes :\n" + "\n".join(errors))
    log.info("prédictions correctes, latence par lot : %s", latency)
    return latency


def check_deployed_metrics(api_url: str, github_repo: str, ref: str = "main",
                           client: httpx.Client | None = None) -> dict:
    """Les métriques servies par /models sont celles des fichiers de `ref` : sinon, le
    dernier modèle fusionné n'est pas déployé (build Render en échec, déploiement en attente…)."""
    c = _client(client)
    deployed = {m["id"]: m for m in c.get(f"{api_url}/models").json()}
    raw = f"https://raw.githubusercontent.com/{github_repo}/{ref}"
    stale = []
    for model, path in METRICS_FILES.items():
        expected = c.get(f"{raw}/{path}").json()
        got = deployed.get(model, {})
        if got.get("accuracy") is None or abs(got["accuracy"] - expected["accuracy"]) > 1e-9:
            stale.append(f"{model} : déployé {got.get('accuracy')}, {ref} {expected['accuracy']}")
    if stale:
        raise CheckFailed("le modèle déployé n'est pas celui de main :\n" + "\n".join(stale))
    log.info("modèles déployés à jour avec %s", ref)
    return {m: deployed[m]["accuracy"] for m in METRICS_FILES}
