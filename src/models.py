"""Modèles, espaces de recherche et expériences (étape 5 : data mining).

"""
import time

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import construire_preprocesseur

GRAINE = 42

CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=GRAINE)
ALGOS = ["Decision Tree", "Random Forest", "Logistic Regression"]
METRIQUES = {"accuracy": accuracy_score, "precision": precision_score,
             "recall": recall_score, "f1": f1_score}
N_ITER = {"Decision Tree": 20, "Random Forest": 8, "Logistic Regression": 8}

_NOUVEAU = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)
_CLE_PENALITE = "clf__l1_ratio" if _NOUVEAU else "clf__penalty"
_L1, _L2 = (1.0, 0.0) if _NOUVEAU else ("l1", "l2")


def construire_pipeline(algo, colonnes):
    if algo == "Decision Tree":
        modele, normaliser = DecisionTreeClassifier(random_state=GRAINE), False
    elif algo == "Random Forest":
        modele, normaliser = RandomForestClassifier(random_state=GRAINE, n_jobs=1), False
    else:
       
        modele, normaliser = LogisticRegression(max_iter=1000, random_state=GRAINE), True
    return Pipeline([("pre", construire_preprocesseur(colonnes, normaliser)), ("clf", modele)])


def grille(algo):
    """Combinaisons testées par Grid Search."""
    if algo == "Decision Tree":
        return {"clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_split": [2, 20],
                "clf__min_samples_leaf": [1, 5, 20]}
    if algo == "Random Forest":
        return {"clf__n_estimators": [100, 200],
                "clf__max_depth": [20, None],
                "clf__min_samples_split": [2, 10],
                "clf__max_features": ["sqrt", 0.2]}
    return [{"clf__solver": ["liblinear"], "clf__C": [0.1, 1, 10], _CLE_PENALITE: [_L1, _L2]},
            {"clf__solver": ["lbfgs"], "clf__C": [0.1, 1, 10], _CLE_PENALITE: [_L2]}]


def distributions(algo):
    """Espace exploré aléatoirement par Randomized Search."""
    from scipy.stats import loguniform, randint
    if algo == "Decision Tree":
        return {"clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [5, 10, 15, 20, 25, 30, None],
                "clf__min_samples_split": randint(2, 50),
                "clf__min_samples_leaf": randint(1, 30)}
    if algo == "Random Forest":
        return {"clf__n_estimators": randint(80, 251),
                "clf__max_depth": [15, 20, 30, None],
                "clf__min_samples_split": randint(2, 20),
                "clf__max_features": ["sqrt", "log2", 0.1, 0.2]}
    C = loguniform(1e-2, 1e2)
    return [{"clf__solver": ["liblinear"], "clf__C": C, _CLE_PENALITE: [_L1, _L2]},
            {"clf__solver": ["lbfgs"], "clf__C": C, _CLE_PENALITE: [_L2]}]


def experience_par_defaut(algo, X, y):
    """Scores en validation croisée + temps d'un entraînement sur tout le train."""
    pipe = construire_pipeline(algo, X.columns)
    pred = cross_val_predict(pipe, X, y, cv=CV, n_jobs=-1)
    plis = [test for _, test in CV.split(X, y)]
    res = {"algorithme": algo, "methode": "Par défaut", "hyperparametres": {}}
    for nom, f in METRIQUES.items():
        res[nom] = float(np.mean([f(y.iloc[i], pred[i]) for i in plis]))
    debut = time.perf_counter()
    clone(pipe).fit(X, y)
    res["temps_entrainement_s"] = time.perf_counter() - debut
    res["temps_optimisation_s"] = 0.0
    res["confusion_cv"] = confusion_matrix(y, pred).tolist()
    return res


def experience_recherche(algo, methode, X, y):
    """methode : 'Grid Search' ou 'Randomized Search'."""
    pipe = construire_pipeline(algo, X.columns)
    commun = dict(cv=CV, scoring=list(METRIQUES), refit="f1", n_jobs=-1,
                  error_score="raise", verbose=1)
    if methode == "Grid Search":
        recherche = GridSearchCV(pipe, grille(algo), **commun)
    else:
        recherche = RandomizedSearchCV(pipe, distributions(algo), n_iter=N_ITER[algo],
                                       random_state=GRAINE, **commun)
    debut = time.perf_counter()
    recherche.fit(X, y)
    total = time.perf_counter() - debut
    i = recherche.best_index_
    params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
              for k, v in recherche.best_params_.items()}
    res = {"algorithme": algo, "methode": methode, "hyperparametres": params}
    for nom in METRIQUES:
        res[nom] = float(recherche.cv_results_[f"mean_test_{nom}"][i])
    res["f1_ecart_type"] = float(recherche.cv_results_["std_test_f1"][i])
    res["temps_entrainement_s"] = float(recherche.refit_time_)
    res["temps_optimisation_s"] = total
    res["nb_configurations"] = len(recherche.cv_results_["params"])
    return res


def pipeline_configure(experience, colonnes):
    pipe = construire_pipeline(experience["algorithme"], colonnes)
    return pipe.set_params(**{f"clf__{k}": v for k, v in experience["hyperparametres"].items()})
