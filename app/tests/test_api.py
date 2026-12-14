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


# TODO 4.5.a — Test d'une prédiction valide : statut 200, format de la réponse, bornes de la valeur prédite.
# TODO 4.5.b — Test d'une valeur hors bornes -> 422.
# TODO 4.5.c — Test d'un champ manquant -> 422.
# TODO 4.5.d — Test d'un champ en trop -> 422.
# TODO 4.5.e — Test de cohérence métier (voir le document de TP).
