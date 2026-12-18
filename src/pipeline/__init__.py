"""Étapes du pipeline orchestré par Airflow (airflow/dags/), sans dépendance à Airflow.

- `workspace` : copie de travail propre du dépôt, exécution des scripts src.*, publication (PR) ;
- `ingest`    : nouvelles questions StackOverflow via l'API Stack Exchange ;
- `retrain`   : décider quoi réentraîner, comparer au modèle en production, préparer la PR ;
- `monitor`   : contrôles de l'API en production.

Réglages par variables d'environnement : voir `config`.
"""
