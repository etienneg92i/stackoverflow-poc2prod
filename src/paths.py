"""Chemins du projet. Module sans dépendance : importable aussi dans le navigateur (Pyodide)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "stackoverflow_posts.csv"
MODELS_DIR = ROOT / "models"
