# Projet C - Prévision des ventes et segmentation clients (Retail)

Module IA - Machine Learning (IPSSI). Groupe : Chaimae IMRANI et Mohammed MOSLEH.

## Objectif et limites

Prévoir le chiffre d'affaires (CA) journalier d'un distributeur en ligne (données UCI *Online Retail*, 2010-2011) et segmenter ses clients (RFM, K-Means). Le modèle mis en service est une Ridge (α = 34,7) sur 11 variables construites avec les 28 jours précédents.

Limites : un seul an d'historique, aucune donnée de stock (pas de prévision de rupture), aucune vente le samedi, sous-estimation en haute saison. Détails dans `note_methodologique.pdf`.

## Structure du dépôt

```text
notebooks/tp/       cahiers de TP : TP_J1_C, TP_J2_C, TP_J3_C
notebooks/cours/    notebooks de démonstration du cours
app/                API FastAPI, interface Streamlit, tests (Jour 4)
  train_model.py    entraîne et sérialise le modèle
  api/              features.py (variables), schemas.py (contrat), main.py (API)
  webapp/app.py     interface Streamlit
  tests/            tests pytest
  models/           model.joblib et model.json (fiche du modèle)
outputs/            fichiers produits par les cahiers (J1, J2, J3)
models/             modele_optimise.joblib (Jour 3)
preuves_J4/         recette de l'API, tests, interface
note_methodologique.pdf, CONTRIBUTIONS.md, exemple.json
```

Le dossier `data/` n'est pas versionné (volume). Il se trouve dans le kit du projet C : le copier à la racine (`data/processed/projet_C/...`) avant de lancer quoi que ce soit.

## Installation

Python 3.11 :

```bash
py -3.11 -m venv .venv            # Linux/macOS : python3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Commandes (depuis le dossier `app/`, environnement activé)

```bash
cd app
python train_model.py                 # 1. entraîner : écrit models/model.joblib et models/model.json
uvicorn api.main:app --reload         # 2. API (terminal 1) : http://127.0.0.1:8000/docs
streamlit run webapp/app.py           # 3. interface (terminal 2) : http://localhost:8501
pytest -q                             # 4. tests (terminal 3)
```

Si l'API répond 503, le modèle n'est pas chargé : lancer `python train_model.py` puis redémarrer l'API.

## Exemple de requête

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @../exemple.json
```

Réponse obtenue (API lancée avec le modèle 1.0.0) :

```json
{"target_date":"2011-12-12","predicted_revenue":46947.26,"model_mae_on_test":13478.4305,"model_version":"1.0.0","warnings":[]}
```

Cas refusés : liste de 27 valeurs, champ manquant ou en trop : 422 ; samedi : 400 (voir `preuves_J4/recette_api.txt`).

## Performances (test : 60 derniers jours ouverts, du 30/09/2011 au 08/12/2011)

| | MAE | RMSE | R² | Biais |
|---|---|---|---|---|
| Ridge optimisée | 13 478 £ | 18 407 £ | 0,003 | -10 584 £ |
| Naïf J-7 | 13 892 £ | 18 104 £ | 0,035 | -2 424 £ |

Le gain sur le naïf est faible et l'intervalle de confiance (bootstrap) de la MAE est [10 361 ; 16 799] £ : le modèle sous-estime la haute saison. Tests : `pytest -q` donne 10 passed.

## Remarques

- Docker (Dockerfile et docker-compose.yml fournis) n'a pas été testé : le moteur Docker n'était pas démarré sur notre poste.
- Données : UCI Machine Learning Repository, dataset n°352 (licence CC BY 4.0).
