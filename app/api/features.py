"""
Variables calculées — module PARTAGÉ entre l'entraînement (train_model.py) et l'API.

Fichier FOURNI complet : il reprend le code de préparation des cahiers J1 à J3.
Pourquoi un module et pas une fonction dans un notebook ? Un Pipeline sérialisé par joblib
ne contient que le NOM des fonctions qu'il utilise ; au rechargement (dans l'API), Python
doit pouvoir les importer. Une fonction définie dans un notebook est introuvable
(« AttributeError: Can't get attribute ... ») : on la place donc ici, dans un module importable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Mêmes variables qu'aux J2 et J3 : construites uniquement avec les 28 jours calendaires PRÉCÉDANT le jour prévu
FEATS = ["lag_7", "lag_14", "roll_mean_7", "roll_mean_28", "roll_std_7", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6"]


def sales_features(target_dates, last28) -> pd.DataFrame:
    """last28[:, 0] = CA de J-28, ..., last28[:, 27] = CA de J-1 (0 pour un jour fermé)."""
    last28 = np.asarray(last28, dtype=float)
    X = pd.DataFrame({
        "lag_7": last28[:, -7],
        "lag_14": last28[:, -14],
        "roll_mean_7": last28[:, -7:].mean(axis=1),
        "roll_mean_28": last28.mean(axis=1),
        "roll_std_7": last28[:, -7:].std(axis=1, ddof=1),
    })
    dow = pd.to_datetime(pd.Series(list(target_dates))).dt.day_of_week.to_numpy()
    for d in range(1, 7):                      # lundi (0) = modalité de référence, comme get_dummies(drop_first=True)
        X[f"dow_{d}"] = (dow == d).astype(int)
    return X[FEATS]
