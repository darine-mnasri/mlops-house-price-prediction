"""Bonus : enregistrement AUTOMATIQUE avec mlflow.sklearn.autolog().

Le script ne contient aucun log_param ni log_metric : MLflow note tout seul les reglages du modele,
des metriques sur l'entrainement (prefixe training_) et le modele.
Les runs vont dans une experience a part ("house-price-autolog") pour ne pas melanger avec les essais manuels.

A lancer depuis la RACINE du projet :
    python training/train_autolog.py
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# --- memes donnees et meme decoupage que train_mlflow.py ---
df = pd.read_csv(ROOT / "data" / "train.csv")
df["MSSubClass"] = df["MSSubClass"].astype(str)
df = df.drop(columns=["Id"])
y = np.log1p(df["SalePrice"])
X = df.drop(columns=["SalePrice"])

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)
atypiques = (X_train["GrLivArea"] > 4000) & (np.expm1(y_train) < 300000)
X_train, y_train = X_train.loc[~atypiques], y_train.loc[~atypiques]

colonnes_num = X_train.select_dtypes(include="number").columns.tolist()
colonnes_cat = X_train.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("imputation", SimpleImputer(strategy="median"))]), colonnes_num),
    ("cat", Pipeline([("imputation", SimpleImputer(strategy="constant", fill_value="None")),
                      ("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), colonnes_cat),
])

# --- MLflow ---
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIENCE = "house-price-autolog"
if mlflow.get_experiment_by_name(EXPERIENCE) is None:
    mlflow.create_experiment(EXPERIENCE, artifact_location=(ROOT / "mlruns").as_uri())
mlflow.set_experiment(EXPERIENCE)

# Active l'enregistrement automatique pour scikit-learn
mlflow.sklearn.autolog(serialization_format="cloudpickle")

with mlflow.start_run(run_name="essai-auto"):
    modele = Pipeline([("prep", prep),
                       ("modele", RandomForestRegressor(n_estimators=200, max_depth=12,
                                                        random_state=SEED, n_jobs=-1))])
    modele.fit(X_train, y_train)        # l'enregistrement se declenche au fit()
    # score() = R2 ; calcule sur la VALIDATION (le test reste intact)
    print("R2 validation :", round(modele.score(X_val, y_val), 4))