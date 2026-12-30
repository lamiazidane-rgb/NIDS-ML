"""Tableaux, graphiques et évaluation (étapes 6 et 7)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocessing import GRAPHS, METRICS

CLASSES = ["Normal", "Malveillant"]


def enregistrer(experiences, nom):
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / f"{nom}.json").write_text(
        json.dumps(experiences, indent=2, ensure_ascii=False), encoding="utf-8")


def charger(nom):
    return json.loads((METRICS / f"{nom}.json").read_text(encoding="utf-8"))


def tableau(experiences, nom):
    colonnes = ["algorithme", "methode", "hyperparametres", "accuracy", "precision",
                "recall", "f1", "temps_entrainement_s", "temps_optimisation_s"]
    t = pd.DataFrame(experiences)[colonnes]
    t["hyperparametres"] = t["hyperparametres"].map(
        lambda d: ", ".join(f"{k}={v}" for k, v in d.items()) or "défaut")
    t.round(5).to_csv(METRICS / f"{nom}.csv", index=False)
    return t.round(4)


def matrice(cm, titre, fichier):
    GRAPHS.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm)
    pct = cm / cm.sum(axis=1, keepdims=True)
    texte = [[f"{cm[i, j]:,}\n({100 * pct[i, j]:.1f} %)" for j in range(2)] for i in range(2)]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(pct, annot=np.array(texte), fmt="", cmap="Blues", vmin=0, vmax=1,
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set(title=titre, xlabel="Classe prédite", ylabel="Classe réelle")
    fig.tight_layout()
    fig.savefig(GRAPHS / fichier, dpi=150)
    plt.show()
    plt.close(fig)


def graphiques_comparaison(experiences):
    t = pd.DataFrame(experiences)
    for i, (col, titre) in enumerate([("f1", "F1-score (validation croisée)"),
                                      ("recall", "Recall (validation croisée)"),
                                      ("precision", "Precision (validation croisée)"),
                                      ("temps_entrainement_s", "Temps d'entraînement (s)"),
                                      ("temps_optimisation_s", "Temps d'optimisation (s)")]):
        d = t if col != "temps_optimisation_s" else t[t["methode"] != "Par défaut"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.barplot(data=d, x="algorithme", y=col, hue="methode", ax=ax)
        for barres in ax.containers:
            ax.bar_label(barres, fmt="%.4f" if i < 3 else "%.0f", fontsize=8)
        ax.set(title=titre, xlabel="", ylabel="")
        if i < 3: 
            ax.set_ylim(max(0, t[col].min() - 0.03), min(1.005, t[col].max() + 0.015))
            ax.set_title(titre + " - axe tronqué")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(GRAPHS / f"{12 + i}_comparaison_{col}.png", dpi=150)
        plt.show()
        plt.close(fig)


def meilleure(experiences):
    """Sélection sur le F1 de validation croisée (recall en cas d'égalité)."""
    return max(experiences, key=lambda e: (e["f1"], e["recall"]))
