"""Tests de l'API. Le modele doit avoir ete exporte :  python registry/exporter_modele.py
Lancer :  pytest -v
"""
import pytest
from fastapi.testclient import TestClient

from api.app import MODEL_PATH, app

MAISON = {"OverallQual": 7, "GrLivArea": 1800, "TotalBsmtSF": 900, "GarageCars": 2,
          "YearBuilt": 2005, "FullBath": 2, "LotArea": 9000,
          "Neighborhood": "CollgCr", "KitchenQual": "Gd", "ExterQual": "Gd"}


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        pytest.fail(f"Modele absent : {MODEL_PATH}. Lancez python registry/exporter_modele.py")
    with TestClient(app) as c:          # le 'with' declenche le chargement du modele
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "modele_charge": True}


def test_predict_valide(client):
    r = client.post("/predict", json=MAISON)
    assert r.status_code == 200
    prix = r.json()["prix_predit_usd"]
    assert 30_000 < prix < 800_000


def test_qualite_superieure_coute_plus_cher(client):
    bas = client.post("/predict", json={**MAISON, "OverallQual": 3}).json()["prix_predit_usd"]
    haut = client.post("/predict", json={**MAISON, "OverallQual": 9}).json()["prix_predit_usd"]
    assert haut > bas


@pytest.mark.parametrize("champ,valeur", [
    ("OverallQual", 11),            # hors de 1..10
    ("OverallQual", "beaucoup"),    # mauvais type
    ("GrLivArea", -5),              # negatif
    ("YearBuilt", 1500),            # trop ancien
    ("Neighborhood", "Paris"),      # quartier inconnu
    ("KitchenQual", "Super"),       # valeur non autorisee
])
def test_entrees_invalides(client, champ, valeur):
    r = client.post("/predict", json={**MAISON, champ: valeur})
    assert r.status_code == 422


def test_champ_manquant(client):
    incomplet = {k: v for k, v in MAISON.items() if k != "GrLivArea"}
    assert client.post("/predict", json=incomplet).status_code == 422