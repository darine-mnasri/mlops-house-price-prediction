"""Recharger un modele depuis un RUN MLflow (sans passer par le Registry).

Sans argument : recharge le meilleur run (tag meilleur_modele=oui).
Avec un run_id : recharge ce run.

    python registry/charger_modele.py
    python registry/charger_modele.py <run_id>
"""
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

if len(sys.argv) > 1:
    run_id = sys.argv[1]
else:
    runs = mlflow.search_runs(experiment_names=["house-price-prediction"],
                              filter_string="tags.meilleur_modele = 'oui'", max_results=1)
    if runs.empty:
        sys.exit("Aucun run trouve : lancez d'abord python training/train_mlflow.py")
    run_id = runs.iloc[0]["run_id"]

modele = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
print("Modele recharge depuis le run :", run_id[:8], "...")

exemples = pd.read_csv(ROOT / "data" / "train.csv").drop(columns=["Id", "SalePrice"]).head(3)
exemples["MSSubClass"] = exemples["MSSubClass"].astype(str)
print("Prix predits ($) :", np.expm1(modele.predict(exemples)).round(0))
print("(ces 3 maisons ont servi a l'entrainement : ce n'est pas une mesure de performance)")