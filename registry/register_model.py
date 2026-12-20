"""Enregistrer un modele dans le Model Registry MLflow.

Sans argument : enregistre le MEILLEUR run (tag meilleur_modele=oui) et lui donne l'alias "champion".
Avec un nom de run : enregistre ce run comme nouvelle version, SANS alias (candidat).

A lancer depuis la RACINE du projet :
    python registry/register_model.py
    python registry/register_model.py essai-4-xgboost-regularise
"""
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

EXPERIMENT = "house-price-prediction"
MODEL_NAME = "house-price-model"
ALIAS = "champion"

client = MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT)
if experiment is None:
    sys.exit("Experience introuvable : lancez d'abord python training/train_mlflow.py")

if len(sys.argv) > 1:                                   # un run choisi par son nom
    nom_run = sys.argv[1]
    filtre = f"tags.mlflow.runName = '{nom_run}'"
    donner_alias = False
else:                                                   # le meilleur run
    filtre = "tags.meilleur_modele = 'oui'"
    donner_alias = True

runs = client.search_runs([experiment.experiment_id], filter_string=filtre,
                          order_by=["attributes.start_time DESC"], max_results=1)
if not runs:
    sys.exit(f"Aucun run trouve pour le filtre : {filtre}")

run = runs[0]
print("Run retenu :", run.data.tags.get("mlflow.runName"), "| RMSE_log_val =",
      round(run.data.metrics["RMSE_log_val"], 4))

version = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
print(f"Modele '{MODEL_NAME}' : version {version.version} creee")

if donner_alias:
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    print(f"Alias '{ALIAS}' -> version {version.version}")
else:
    print("Aucun alias donne : cette version est un candidat (voir deplacer_alias.py).")