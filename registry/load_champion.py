"""Charger le modele "champion" par son ALIAS (sans connaitre le numero de version ni le run).

    python registry/load_champion.py
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

URI = "models:/house-price-model@champion"
modele = mlflow.sklearn.load_model(URI)
print("Modele charge depuis :", URI)

exemples = pd.read_csv(ROOT / "data" / "train.csv").drop(columns=["Id", "SalePrice"]).head(3)
exemples["MSSubClass"] = exemples["MSSubClass"].astype(str)
print("Prix predits ($) :", np.expm1(modele.predict(exemples)).round(0))
print("(ces 3 maisons ont servi a l'entrainement : ce n'est pas une mesure de performance)")