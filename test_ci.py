
import os

# Utiliser le modèle exporté par entrainer_ci.py
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient
from api.app import app


MAISON = {
    "OverallQual": 7,
    "GrLivArea": 1800,
    "TotalBsmtSF": 900,
    "GarageCars": 2,
    "YearBuilt": 2005,
    "FullBath": 2,
    "LotArea": 9000,
    "Neighborhood": "CollgCr",
    "KitchenQual": "Gd",
    "ExterQual": "Gd",
}


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "modele_charge": True
    }


def test_prediction_valide():
    with TestClient(app) as client:
        response = client.post("/predict", json=MAISON)

    assert response.status_code == 200
    prix = response.json()["prix_predit_usd"]
    assert 30_000 < prix < 800_000


def test_qualite_superieure_coute_plus_cher():
    with TestClient(app) as client:
        prix_bas = client.post(
            "/predict",
            json={**MAISON, "OverallQual": 3}
        ).json()["prix_predit_usd"]

        prix_haut = client.post(
            "/predict",
            json={**MAISON, "OverallQual": 9}
        ).json()["prix_predit_usd"]

    assert prix_haut > prix_bas


def test_entree_invalide():
    maison_invalide = {**MAISON, "OverallQual": 20}

    with TestClient(app) as client:
        response = client.post("/predict", json=maison_invalide)

    assert response.status_code == 422
