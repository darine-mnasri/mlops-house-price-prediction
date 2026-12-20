"""Exporter le modele "champion" dans api/model/ pour que l'API le charge sans MLflow Registry.

    python registry/exporter_modele.py
"""
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

URI = "models:/house-price-model@champion"
DESTINATION = ROOT / "api" / "model"

modele = mlflow.sklearn.load_model(URI)
if DESTINATION.exists():
    shutil.rmtree(DESTINATION)                      # save_model refuse d'ecraser un dossier existant
mlflow.sklearn.save_model(modele, str(DESTINATION), serialization_format="cloudpickle")

print("Modele exporte dans :", DESTINATION)
for f in sorted(DESTINATION.iterdir()):
    print("  ", f.name)