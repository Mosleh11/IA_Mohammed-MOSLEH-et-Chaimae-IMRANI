"""
API REST de prédiction — Jour 4, activités 4.2 et 4.3.

Lancement (depuis le dossier app/, après python train_model.py) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .features import sales_features
from .schemas import PredictionInput, PredictionOutput

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "model.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="API — prévision du chiffre d'affaires journalier (projet C)", version="1.0.0")

# Le modèle est chargé UNE fois au démarrage ; s'il est absent, l'API démarre quand même (/health le signale).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {"model_version": "absent"}


@app.get("/health")
def health() -> dict:
    """Fourni : état du service."""
    return {"status": "ok", "model_loaded": model is not None, "model_version": meta.get("model_version")}


def modele_disponible() -> None:
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé : lancez d'abord python train_model.py")


@app.exception_handler(Exception)
async def erreur_inattendue(request: Request, exc: Exception) -> JSONResponse:
    log.exception("erreur sur %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne"})


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput) -> PredictionOutput:
    modele_disponible()
    if payload.target_date.weekday() == 5:
        raise HTTPException(status_code=400, detail="Aucune vente observée le samedi : prévision refusée")

    X = sales_features([payload.target_date], [payload.last_28_days_revenue])
    prevision = max(0.0, float(model.predict(X)[0]))

    warnings = []
    fin = meta.get("training_period_end")
    if fin and (payload.target_date - date.fromisoformat(fin)).days > 90:
        warnings.append(f"Date à plus de 90 jours de la fin des données d'entraînement ({fin}) : risque de dérive")

    return PredictionOutput(
        target_date=payload.target_date,
        predicted_revenue=round(prevision, 2),
        model_mae_on_test=meta.get("test_metrics", {}).get("mae"),
        model_version=meta.get("model_version", "inconnue"),
        warnings=warnings,
    )
