"""Chargement (étape 2) et transformation (étape 4) du dataset UNSW-NB15."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
GRAPHS = RACINE / "results" / "graphs"
METRICS = RACINE / "results" / "metrics"
PREPARED = RACINE / "results" / "prepared"

FICHIERS = {
    "train": "UNSW_NB15_training-set.csv",
    "test": "UNSW_NB15_testing-set.csv",
    "features": "UNSW-NB15_features.csv",
}
LIGNES_ATTENDUES = {"train": 175_341, "test": 82_332}
CIBLE = "label"
EXCLUES = ["id", "label", "attack_cat"]
CATEGORIELLES = ["proto", "service", "state"]


def verifier_fichiers():
    absents = [f for f in FICHIERS.values() if not (DATA / f).is_file()]
    if absents:
        raise FileNotFoundError(f"Fichiers absents de {DATA} : {', '.join(absents)}")


def charger_donnees():
    """Retourne (train, test, description_des_colonnes) après vérifications."""
    verifier_fichiers()
    train = pd.read_csv(DATA / FICHIERS["train"], encoding="utf-8-sig")
    test = pd.read_csv(DATA / FICHIERS["test"], encoding="utf-8-sig")
    # Le fichier de description n'est pas encodé en UTF-8
    features = pd.read_csv(DATA / FICHIERS["features"], encoding="cp1252")

    if (len(train), len(test)) == (LIGNES_ATTENDUES["test"], LIGNES_ATTENDUES["train"]):
        raise ValueError(
            "Les fichiers train et test semblent inversés (82 332 lignes dans le "
            "fichier 'training'). Échangez leurs noms dans data/ puis relancez."
        )
    for nom, df in (("train", train), ("test", test)):
        if len(df) != LIGNES_ATTENDUES[nom]:
            print(f"ATTENTION : {nom} contient {len(df)} lignes "
                  f"au lieu de {LIGNES_ATTENDUES[nom]}.")
        manquantes = set(EXCLUES + CATEGORIELLES) - set(df.columns)
        if manquantes:
            raise ValueError(f"Colonnes absentes du fichier {nom} : {manquantes}")
        if not set(df[CIBLE].dropna().unique()) <= {0, 1} or df[CIBLE].isna().any():
            raise ValueError(f"La cible du fichier {nom} doit valoir uniquement 0 ou 1.")
    if list(train.columns) != list(test.columns):
        raise ValueError("Les colonnes de train et test sont différentes.")
    if len(train) + len(test) > 1_000_000:
        raise ValueError("Plus d'un million de lignes : hors contrainte.")
    return train, test, features


def separer_xy(df):
    """X = variables explicatives (sans id, label, attack_cat) ; y = label."""
    return df.drop(columns=EXCLUES), df[CIBLE].astype(int)


def infini_vers_nan(X):
    """Remplace +inf et -inf par NaN, pour que l'imputation les traite."""
    return X.replace([np.inf, -np.inf], np.nan)


def log_signe(X):
    """log(1 + |x|) en gardant le signe : réduit les valeurs extrêmes."""
    return np.sign(X) * np.log1p(np.abs(X))


def construire_preprocesseur(colonnes, normaliser=True):
    """ColumnTransformer NON ajusté.

    normaliser=True  : pour la régression logistique (log + standardisation).
    normaliser=False : pour les arbres, insensibles à l'échelle.
    """
    categorielles = [c for c in colonnes if c in CATEGORIELLES]
    numeriques = [c for c in colonnes if c not in CATEGORIELLES]

    etapes_num = [
        ("infinis", FunctionTransformer(infini_vers_nan, feature_names_out="one-to-one")),
        ("imputation", SimpleImputer(strategy="median")),
    ]
    if normaliser:
        etapes_num += [
            ("log", FunctionTransformer(log_signe, feature_names_out="one-to-one")),
            ("echelle", StandardScaler()),
        ]
    etapes_cat = [
        ("imputation", SimpleImputer(strategy="most_frequent")),
        # Les modalités rares (< 50 lignes) et inconnues au test sont regroupées
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(etapes_num), numeriques),
        ("cat", Pipeline(etapes_cat), categorielles),
    ])
