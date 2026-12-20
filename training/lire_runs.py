"""Lire et comparer les runs MLflow, puis recharger le meilleur modele depuis son run.

A lancer depuis la RACINE du projet :
    python training/lire_runs.py
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

runs = mlflow.search_runs(
    experiment_names=["house-price-prediction"],
    order_by=["metrics.RMSE_log_val ASC"],          # meilleur (erreur la plus faible) en premier
)

colonnes = ["tags.mlflow.runName", "metrics.RMSE_log_train", "metrics.RMSE_log_val",
            "metrics.R2_log_val", "metrics.MAE_usd_val", "metrics.RMSE_log_test"]
tableau = runs[colonnes].rename(columns=lambda c: c.split(".", 1)[1])
pd.set_option("display.width", 200)
print(tableau.round(4).to_string(index=False))

# Le meilleur modele = celui qui porte le tag meilleur_modele
meilleur = runs[runs["tags.meilleur_modele"] == "oui"].iloc[0]
run_id = meilleur["run_id"]
print("\nMeilleur modele :", meilleur["tags.mlflow.runName"], "| run_id :", run_id[:8], "...")

# Recharger le modele depuis le run et predire sur des donnees BRUTES
modele = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
exemples = pd.read_csv(ROOT / "data" / "train.csv").drop(columns=["Id", "SalePrice"]).head(3)
exemples["MSSubClass"] = exemples["MSSubClass"].astype(str)
print("Prix predits ($) :", np.expm1(modele.predict(exemples)).round(0))