"""
Contrat d'entrée / sortie de l'API (Pydantic) — Jour 4, activité 4.2.

La validation est faite ICI, avant toute prédiction : types, bornes, valeurs autorisées.
Une requête invalide reçoit une réponse 422 détaillée au lieu d'une prédiction absurde.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# TODO 4.2.a — Déclarer le contrat d'entrée : types, bornes (Field(ge=..., le=...)), valeurs autorisées (Literal),
#              extra="forbid" (champ inconnu refusé) et un exemple (json_schema_extra).


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "target_date": "2011-12-12",
            "last_28_days_revenue": [42000, 0, 35000, 51000, 47000, 39000, 60000] * 4,
        }},
    )
    target_date: date
    last_28_days_revenue: list[float] = Field(min_length=28, max_length=28,
                                              description="CA de J-28 à J-1 en £ (0 pour un jour fermé)")

    @field_validator("last_28_days_revenue")
    @classmethod
    def pas_de_montant_negatif(cls, valeurs: list[float]) -> list[float]:
        if any(v < 0 for v in valeurs):
            raise ValueError("les montants doivent être positifs ou nuls")
        return valeurs


class PredictionOutput(BaseModel):
    """Réponse de POST /predict (fournie)."""
    target_date: date
    predicted_revenue: float
    model_mae_on_test: float | None = None
    model_version: str
    warnings: list[str] = []
