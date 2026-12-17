"""
Entraînement et sérialisation du modèle de production (Jour 4, activité 4.1).

Usage (depuis le dossier app/, environnement activé) :
    python train_model.py
Produit :
    models/model.joblib   le Pipeline COMPLET (préparation + modèle) : l'API lui donne des données BRUTES
    models/model.json     la fiche du modèle (version, données, métriques de test, seuil...)
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from api.features import FEATS, sales_features

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
DATA = ROOT / "data" / "processed"
MODELS = HERE / "models"
SEED = 42
MODEL_VERSION = "1.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main() -> None:
    # 4.1.a — données : pour chaque jour ouvert et complet (i >= 28), les 28 CA précédents
    fichier = DATA / "projet_C" / "daily_sales.csv"
    ds = pd.read_csv(fichier, parse_dates=["date"])
    rev = ds["revenue"].to_numpy()
    dates, lignes, y = [], [], []
    for i in range(28, len(ds)):
        if ds.loc[i, "has_sales"] == 1 and ds.loc[i, "is_partial_day"] == 0:
            dates.append(ds.loc[i, "date"])
            lignes.append(rev[i - 28:i])
            y.append(rev[i])
    X = sales_features(dates, np.array(lignes))
    y = np.array(y)

    # 4.1.b — même découpage chronologique qu'au J3 : test = 60 derniers jours
    X_dev, y_dev = X.iloc[:-60], y[:-60]
    X_test, y_test = X.iloc[-60:], y[-60:]

    # 4.1.c — pipeline complet, réglages optimisés du J3 (Ridge, alpha = 34,7)
    modele = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=34.7))])

    # 4.1.d — entraînement sur le développement, évaluation une seule fois sur le test
    modele.fit(X_dev, y_dev)
    pred = modele.predict(X_test)
    metriques = {
        "mae": round(mean_absolute_error(y_test, pred), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
        "r2": round(r2_score(y_test, pred), 4),
        "biais_moyen": round(float(np.mean(pred - y_test)), 4),
        "mae_naif_j7": round(mean_absolute_error(y_test, X_test["lag_7"]), 4),
    }
    print("Métriques de test :", metriques)

    # pour la production : ré-entraînement sur tout l'historique
    modele.fit(X, y)

    # 4.1.e — sérialisation et fiche du modèle
    MODELS.mkdir(exist_ok=True)
    joblib.dump(modele, MODELS / "model.joblib", compress=3)
    fiche = {
        "model_name": "Ridge - prévision du CA journalier (projet C)",
        "model_version": MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "random_state": SEED,
        "alpha": 34.7,
        "training_data": str(fichier.relative_to(ROOT)).replace("\\", "/"),
        "training_data_sha256": sha256(fichier),
        "features": FEATS,
        "test_metrics": metriques,
        "test_period": [str(dates[-60].date()), str(dates[-1].date())],
        "training_period_end": str(dates[-1].date()),
        "limits": "Entraîné sur un seul an (2010-2011) ; aucune donnée de stock ; "
                  "sous-estime la haute saison ; aucune vente le samedi.",
    }
    (MODELS / "model.json").write_text(json.dumps(fiche, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Modèle et fiche écrits dans", MODELS.relative_to(HERE))


if __name__ == "__main__":
    main()
