"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(page_title="Prévision des ventes", page_icon="📈")
st.title("Prévision du chiffre d'affaires d'un jour")


def appeler_api(methode: str, chemin: str, donnees: dict | None = None):
    """Appel HTTP avec messages d'erreur compréhensibles."""
    try:
        r = requests.request(methode, f"{API_URL}{chemin}", json=donnees, timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        st.error(f"API injoignable à l'adresse {API_URL}. Lancez-la avec : uvicorn api.main:app --reload")
        return None
    if r.status_code == 422:
        st.error("Données refusées par l'API :")
        for erreur in r.json().get("detail", []):
            st.write(f"- champ {'.'.join(str(x) for x in erreur['loc'][1:])} : {erreur['msg']}")
        return None
    if r.status_code >= 400:
        st.error(f"Erreur {r.status_code} : {r.json().get('detail')}")
        return None
    return r.json()


with st.sidebar:
    etat = appeler_api("GET", "/health")
    if etat:
        st.success(f"API joignable — modèle chargé : {etat['model_loaded']} (version {etat['model_version']})")

# 4.4.d — limites du modèle, affichées en permanence
st.info("Modèle entraîné sur les ventes de décembre 2010 à décembre 2011 d'un seul distributeur. "
        "Il ne connaît pas les stocks et sous-estime en général la haute saison. Aucune vente n'est observée le samedi.")

# 4.4.a — saisie : le jour à prévoir et le CA des 28 jours précédents
jour = st.date_input("Jour à prévoir", value=date(2011, 12, 12))
historique = pd.DataFrame({
    "date": [jour - timedelta(days=k) for k in range(28, 0, -1)],
})
historique["CA (£)"] = [0.0 if d.weekday() == 5 else 40000.0 for d in historique["date"]]
st.write("Chiffre d'affaires des 28 jours précédents (0 pour un jour fermé) :")
saisie = st.data_editor(historique, disabled=["date"], hide_index=True, key=f"ca_{jour}")
donnees = {"target_date": jour.isoformat(), "last_28_days_revenue": [float(v) for v in saisie["CA (£)"]]}

# 4.4.b — appel de l'API au clic
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    if resultat:
        st.metric("CA prévu", f"{resultat['predicted_revenue']:,.0f} £".replace(",", " "))
        if resultat.get("model_mae_on_test") is not None:
            st.metric("Erreur moyenne du modèle sur le test (MAE)", f"{resultat['model_mae_on_test']:,.0f} £".replace(",", " "))
        for avertissement in resultat["warnings"]:
            st.warning(avertissement)
        st.caption(f"Version du modèle : {resultat['model_version']}")
