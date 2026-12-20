"""Partie 3 - Suivi MLflow : on enregistre chaque essai (parametres, metriques, modele).

A lancer depuis la RACINE du projet :
    python training/train_mlflow.py
"""
from pathlib import Path
import platform

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
import lightgbm

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# ===== 1. Chemins (relatifs a la racine du projet, pas a votre ordinateur) =====
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.csv"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"   # base locale de MLflow
EXPERIMENT = "house-price-prediction"
SEED = 42

# ===== 2. Donnees : meme preparation que le notebook =====
df = pd.read_csv(DATA_PATH)
df["MSSubClass"] = df["MSSubClass"].astype(str)      # code de categorie, pas une mesure
df = df.drop(columns=["Id"])

y = np.log1p(df["SalePrice"])
X = df.drop(columns=["SalePrice"])

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)

# Valeurs atypiques retirees du TRAIN uniquement (apres le decoupage)
atypiques = (X_train["GrLivArea"] > 4000) & (np.expm1(y_train) < 300000)
X_train, y_train = X_train.loc[~atypiques], y_train.loc[~atypiques]

colonnes_num = X_train.select_dtypes(include="number").columns.tolist()
colonnes_cat = X_train.select_dtypes(exclude="number").columns.tolist()


def creer_pipeline(modele):
    """Preparation + modele dans UN seul objet (comme dans le notebook)."""
    num = Pipeline([("imputation", SimpleImputer(strategy="median"))])
    cat = Pipeline([
        ("imputation", SimpleImputer(strategy="constant", fill_value="None")),
        ("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([("num", num, colonnes_num), ("cat", cat, colonnes_cat)])
    return Pipeline([("prep", prep), ("modele", modele)])


def evaluer(pipe, X_, y_log_):
    pred_log = pipe.predict(X_)
    pred_usd, reel_usd = np.expm1(pred_log), np.expm1(y_log_)
    return {
        "RMSE_log": float(np.sqrt(mean_squared_error(y_log_, pred_log))),
        "R2_log": float(r2_score(y_log_, pred_log)),
        "MAE_usd": float(mean_absolute_error(reel_usd, pred_usd)),
        "RMSE_usd": float(np.sqrt(mean_squared_error(reel_usd, pred_usd))),
    }


def log_modele(pipe):
    """Sauvegarde le pipeline dans le run. cloudpickle : format qui accepte XGBoost/LightGBM/RandomForest."""
    try:
        mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
    except TypeError:                       # anciennes versions de MLflow
        mlflow.sklearn.log_model(pipe, artifact_path="model", serialization_format="cloudpickle")


# ===== 3. Les essais : un dictionnaire par essai (type de modele + reglages) =====
ESSAIS = {
    "essai-0-reference": {"famille": "DummyRegressor",
                          "modele": DummyRegressor(strategy="median")},
    "essai-1-random-forest": {"famille": "RandomForest",
                              "modele": RandomForestRegressor(
                                  n_estimators=300, max_depth=15, min_samples_split=10,
                                  random_state=SEED, n_jobs=-1)},
    "essai-2-xgboost": {"famille": "XGBoost",
                        "modele": XGBRegressor(
                            n_estimators=1000, learning_rate=0.03, max_depth=5,
                            subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
                            random_state=SEED, n_jobs=-1)},
    "essai-3-lightgbm": {"famille": "LightGBM",
                         "modele": LGBMRegressor(
                             n_estimators=1000, learning_rate=0.03, num_leaves=31,
                             subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                             reg_alpha=0.1, reg_lambda=1.0,
                             random_state=SEED, n_jobs=-1, verbose=-1)},
    "essai-4-xgboost-regularise": {"famille": "XGBoost",
                                   "modele": XGBRegressor(
                                       n_estimators=1000, learning_rate=0.03, max_depth=3,
                                       subsample=0.7, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                                       random_state=SEED, n_jobs=-1)},
}

# ===== 4. MLflow : base locale + experience (dossier des modeles dans le projet) =====
mlflow.set_tracking_uri(TRACKING_URI)
if mlflow.get_experiment_by_name(EXPERIMENT) is None:
    mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
mlflow.set_experiment(EXPERIMENT)

pipelines, run_ids, rmse_val = {}, {}, {}

for nom, essai in ESSAIS.items():
    with mlflow.start_run(run_name=nom) as run:
        pipe = creer_pipeline(essai["modele"])
        pipe.fit(X_train, y_train)                       # apprentissage : TRAIN uniquement

        # --- parametres : tout ce qui decrit l'essai ---
        mlflow.log_param("famille_modele", essai["famille"])
        reglages = {k: v for k, v in essai["modele"].get_params().items()
                    if isinstance(v, (int, float, str, bool)) or v is None}
        mlflow.log_params({f"modele__{k}": v for k, v in reglages.items()})
        mlflow.log_params({
            "graine": SEED, "cible": "log1p(SalePrice)", "split": "60/20/20",
            "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
            "n_variables": X_train.shape[1],
        })

        # --- metriques : train et validation (le test reste intact) ---
        m_train, m_val = evaluer(pipe, X_train, y_train), evaluer(pipe, X_val, y_val)
        mlflow.log_metric("RMSE_log_train", m_train["RMSE_log"])
        for cle, valeur in m_val.items():
            mlflow.log_metric(f"{cle}_val", valeur)
        mlflow.log_metric("ecart_RMSE_log_val_moins_train", m_val["RMSE_log"] - m_train["RMSE_log"])

        # --- versions utilisees (reproductibilite) ---
        mlflow.set_tags({"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__})

        log_modele(pipe)                                 # le modele lui-meme (artefact)

        pipelines[nom], run_ids[nom], rmse_val[nom] = pipe, run.info.run_id, m_val["RMSE_log"]
        print(f"{nom:30s} RMSE_log val = {m_val['RMSE_log']:.4f} | R2 val = {m_val['R2_log']:.4f}")

# ===== 5. Meilleur modele (choisi sur la VALIDATION) puis test, UNE seule fois =====
candidats = {n: v for n, v in rmse_val.items() if n != "essai-0-reference"}
meilleur = min(candidats, key=candidats.get)
m_test = evaluer(pipelines[meilleur], X_test, y_test)

with mlflow.start_run(run_id=run_ids[meilleur]):          # on rouvre le run du meilleur essai
    for cle, valeur in m_test.items():
        mlflow.log_metric(f"{cle}_test", valeur)
    mlflow.set_tag("meilleur_modele", "oui")

print(f"\nMeilleur essai (validation) : {meilleur}")
print(f"Test final : RMSE_log = {m_test['RMSE_log']:.4f} | MAE = {m_test['MAE_usd']:,.0f} $")
print("Interface : mlflow ui --backend-store-uri", TRACKING_URI)