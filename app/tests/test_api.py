"""
Tests automatisés de l'API — Jour 4, activité 4.5.

Lancement (depuis app/, après python train_model.py) :
    pytest -q
TestClient appelle l'API sans lancer de serveur.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app, model

client = TestClient(app)
avec_modele = pytest.mark.skipif(model is None, reason="modèle absent : lancez python train_model.py")

EXEMPLE = {"target_date": "2011-12-12", "last_28_days_revenue": [42000, 0, 35000, 51000, 47000, 39000, 60000] * 4}


def test_health():
    """Fourni."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@avec_modele
def test_prediction_valide():
    r = client.post("/predict", json=EXEMPLE)
    assert r.status_code == 200
    corps = r.json()
    for champ in ["target_date", "predicted_revenue", "model_mae_on_test", "model_version", "warnings"]:
        assert champ in corps
    assert corps["predicted_revenue"] >= 0
    assert corps["target_date"] == EXEMPLE["target_date"]


@pytest.mark.parametrize("liste", [[1000.0] * 27, [1000.0] * 29, [-5.0] + [1000.0] * 27])
def test_valeur_hors_bornes(liste):
    r = client.post("/predict", json={**EXEMPLE, "last_28_days_revenue": liste})
    assert r.status_code == 422


def test_champ_manquant():
    r = client.post("/predict", json={"target_date": "2011-12-12"})
    assert r.status_code == 422


def test_champ_en_trop():
    r = client.post("/predict", json={**EXEMPLE, "revenue": 1000})
    assert r.status_code == 422


@avec_modele
def test_samedi_refuse():
    r = client.post("/predict", json={**EXEMPLE, "target_date": "2011-12-10"})
    assert r.status_code == 400


@avec_modele
def test_prevision_jamais_negative():
    r = client.post("/predict", json={**EXEMPLE, "last_28_days_revenue": [0.0] * 28})
    assert r.status_code == 200
    assert r.json()["predicted_revenue"] >= 0
