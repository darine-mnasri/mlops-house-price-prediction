"""Lister les versions du modele et deplacer l'alias "champion" vers une version.

    python registry/deplacer_alias.py          -> liste seulement
    python registry/deplacer_alias.py 2        -> champion = version 2
"""
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

MODEL_NAME = "house-price-model"
ALIAS = "champion"
client = MlflowClient()

if len(sys.argv) > 1:
    client.set_registered_model_alias(MODEL_NAME, ALIAS, sys.argv[1])
    print(f"Alias '{ALIAS}' deplace vers la version {sys.argv[1]}\n")

try:
    version_champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS).version
except Exception:
    version_champion = None                          # aucun alias pour le moment

print(f"Versions de '{MODEL_NAME}' :")
for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
    run = client.get_run(v.run_id)
    marque = f"<-- {ALIAS}" if v.version == version_champion else ""
    print(f"  version {v.version} | run {run.data.tags.get('mlflow.runName')} | "
          f"RMSE_log_val = {run.data.metrics['RMSE_log_val']:.4f} {marque}")