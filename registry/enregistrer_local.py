"""Entrainer le modele retenu (LightGBM, essai 3) et l'enregistrer DIRECTEMENT dans le Registry local.

Utile quand on vient de cloner le depot : mlflow.db n'existe pas (il n'est pas dans Git).
Une seule commande suffit pour avoir un champion, sans relancer les 5 essais :

    python registry/enregistrer_local.py
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
MODEL_NAME = "house-price-model"
EXPERIENCE = "house-price-local"

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
if mlflow.get_experiment_by_name(EXPERIENCE) is None:
    mlflow.create_experiment(EXPERIENCE, artifact_location=(ROOT / "mlruns").as_uri())
mlflow.set_experiment(EXPERIENCE)

# --- memes donnees et meme decoupage que train_mlflow.py ---
df = pd.read_csv(ROOT / "data" / "train.csv")
df["MSSubClass"] = df["MSSubClass"].astype(str)
df = df.drop(columns=["Id"])
y = np.log1p(df["SalePrice"])
X = df.drop(columns=["SalePrice"])
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=SEED)
atypiques = (X_train["GrLivArea"] > 4000) & (np.expm1(y_train) < 300000)
X_train, y_train = X_train.loc[~atypiques], y_train.loc[~atypiques]

colonnes_num = X_train.select_dtypes(include="number").columns.tolist()
colonnes_cat = X_train.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("imputation", SimpleImputer(strategy="median"))]), colonnes_num),
    ("cat", Pipeline([("imputation", SimpleImputer(strategy="constant", fill_value="None")),
                      ("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), colonnes_cat),
])
modele = Pipeline([("prep", prep), ("modele", LGBMRegressor(
    n_estimators=1000, learning_rate=0.03, num_leaves=31, subsample=0.7, subsample_freq=1,
    colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1))])
modele.fit(X_train, y_train)

# --- enregistrement : registered_model_name cree le modele et une nouvelle version ---
with mlflow.start_run(run_name="enregistrement-local"):
    try:
        mlflow.sklearn.log_model(modele, name="model", registered_model_name=MODEL_NAME,
                                 serialization_format="cloudpickle")
    except TypeError:                                   # anciennes versions de MLflow
        mlflow.sklearn.log_model(modele, artifact_path="model", registered_model_name=MODEL_NAME,
                                 serialization_format="cloudpickle")

client = MlflowClient()
version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
client.set_registered_model_alias(MODEL_NAME, "champion", version)
print(f"Version {version} de {MODEL_NAME} enregistree avec l'alias champion")