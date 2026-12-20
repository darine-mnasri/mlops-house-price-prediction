
"""API de prediction du prix d'une maison.

Lancer (depuis la RACINE du projet) :
    uvicorn api.app:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Modele local : api/model par defaut
MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parent / "model"))

# Modele distant : MLflow Model Registry (utilise avec Docker Compose)
MODEL_URI = os.getenv("MODEL_URI")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

etat = {}   # contient le modele, charge UNE seule fois au demarrage


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_URI:
        # Chargement depuis le serveur MLflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        etat["modele"] = mlflow.sklearn.load_model(MODEL_URI)
        print(f"Modele charge depuis MLflow : {MODEL_URI}")
    else:
        # Chargement local (fonctionnement sans Docker Compose)
        etat["modele"] = mlflow.sklearn.load_model(str(MODEL_PATH))
        print(f"Modele charge localement depuis : {MODEL_PATH}")

    yield
    etat.clear()


app = FastAPI(title="Prediction du prix des maisons (Ames)", lifespan=lifespan)

QUALITE = Literal["Ex", "Gd", "TA", "Fa", "Po"]
QUARTIERS = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards",
    "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NoRidge", "NPkVill", "NridgHt",
    "NWAmes", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]


class Maison(BaseModel):
    """Les 10 caracteristiques principales. Les autres variables du modele sont imputees (valeur typique)."""
    OverallQual: int = Field(ge=1, le=10, description="Qualite globale (1 a 10)")
    GrLivArea: int = Field(gt=0, le=10000, description="Surface habitable (pieds carres)")
    TotalBsmtSF: int = Field(ge=0, le=10000, description="Surface du sous-sol (pieds carres)")
    GarageCars: int = Field(ge=0, le=5, description="Places de garage")
    YearBuilt: int = Field(ge=1800, le=2026, description="Annee de construction")
    FullBath: int = Field(ge=0, le=5, description="Salles de bain completes")
    LotArea: int = Field(gt=0, le=300000, description="Surface du terrain (pieds carres)")
    Neighborhood: QUARTIERS = Field(description="Quartier d'Ames")
    KitchenQual: QUALITE = Field(description="Qualite de la cuisine")
    ExterQual: QUALITE = Field(description="Qualite des materiaux exterieurs")

    model_config = {"json_schema_extra": {"example": {
        "OverallQual": 7, "GrLivArea": 1800, "TotalBsmtSF": 900, "GarageCars": 2,
        "YearBuilt": 2005, "FullBath": 2, "LotArea": 9000,
        "Neighborhood": "CollgCr", "KitchenQual": "Gd", "ExterQual": "Gd"}}}


def construire_ligne(maison: Maison) -> pd.DataFrame:
    """Construit une ligne avec TOUTES les colonnes attendues par le modele (les absentes = NaN)."""
    modele = etat["modele"]
    colonnes = list(modele.feature_names_in_)
    ligne = {c: np.nan for c in colonnes}
    ligne.update({k: v for k, v in maison.model_dump().items() if k in ligne})
    df = pd.DataFrame([ligne])
    cat_cols = modele.named_steps["prep"].transformers_[1][2]
    df[cat_cols] = df[cat_cols].astype(object)
    return df


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": "modele" in etat}


@app.post("/predict")
def predict(maison: Maison):
    prix = float(np.expm1(etat["modele"].predict(construire_ligne(maison))[0]))
    return {"prix_predit_usd": round(prix, 0)}
