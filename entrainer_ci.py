
"""Entrainement autonome pour la pipeline CI/CD (sans serveur MLflow)."""

from pathlib import Path
import shutil

import mlflow.sklearn
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# 1. Chemins et paramètres
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "model"
SEED = 42


# 2. Chargement et préparation des données
df = pd.read_csv(DATA_PATH)

df["MSSubClass"] = df["MSSubClass"].astype(str)
df = df.drop(columns=["Id"])

y = np.log1p(df["SalePrice"])
X = df.drop(columns=["SalePrice"])

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=SEED
)

# Suppression des valeurs atypiques du TRAIN uniquement
atypiques = (
    (X_train["GrLivArea"] > 4000)
    & (np.expm1(y_train) < 300000)
)

X_train = X_train.loc[~atypiques]
y_train = y_train.loc[~atypiques]

# Identification des colonnes
colonnes_num = X_train.select_dtypes(include="number").columns.tolist()
colonnes_cat = X_train.select_dtypes(exclude="number").columns.tolist()


# 3. Prétraitement
prep = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputation", SimpleImputer(strategy="median"))
        ]),
        colonnes_num,
    ),
    (
        "cat",
        Pipeline([
            ("imputation", SimpleImputer(strategy="constant", fill_value="None")),
            ("encodage", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )),
        ]),
        colonnes_cat,
    ),
])


# 4. Modèle LightGBM retenu
modele = Pipeline([
    ("prep", prep),
    ("modele", LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )),
])


# 5. Entrainement
print("Debut de l'entrainement LightGBM...")
modele.fit(X_train, y_train)
print("Entrainement termine.")


# 6. Export du modèle sans serveur MLflow
shutil.rmtree(MODEL_PATH, ignore_errors=True)

mlflow.sklearn.save_model(
    modele,
    str(MODEL_PATH),
    serialization_format="cloudpickle",
)

print(f"Modele exporte avec succes dans : {MODEL_PATH}")
print(f"Nombre de lignes utilisees : {len(X_train)}")
print(f"Nombre de variables : {X_train.shape[1]}")
