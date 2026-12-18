"""Affiche l'empreinte des données de la copie courante : python -m src.pipeline.fingerprint"""
from src.data import fingerprint

if __name__ == "__main__":
    print(fingerprint())
