"""Qualité des données et analyse exploratoire (étape 3 : prétraitement et nettoyage).

"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif

from .preprocessing import (CATEGORIELLES, CIBLE, EXCLUES, GRAPHS, METRICS)

sns.set_theme(style="whitegrid")
COULEURS = {0: "#2b6cb0", 1: "#c05621"}
NOMS = {0: "Normal (0)", 1: "Malveillant (1)"}
_notes = []


def _pct(x):
    return f"{100 * x:.2f} %"


def _sauver(fig, nom, interpretation):
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRAPHS / nom, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    _notes.append((nom, interpretation))
    print("Interprétation :", interpretation)


def _numeriques(df):
    return [c for c in df.columns if c not in EXCLUES + CATEGORIELLES]


def qualite(df, nom):
    """Tableau par colonne + résumé des manquants, infinis, doublons, aberrantes."""
    num = _numeriques(df)
    q1, q3 = df[num].quantile(0.25), df[num].quantile(0.75)
    iqr = q3 - q1
    hors = (df[num].lt(q1 - 1.5 * iqr) | df[num].gt(q3 + 1.5 * iqr)).mean()
    table = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "manquants": df.isna().sum(),
        "modalites": df.nunique(),
        "infinis": np.isinf(df[num]).sum().reindex(df.columns, fill_value=0),
        "pct_hors_1.5_IQR": (100 * hors).round(2).reindex(df.columns),
    })
    resume = {
        "jeu": nom,
        "lignes": len(df),
        "colonnes": df.shape[1],
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "valeurs_infinies": int(table["infinis"].sum()),
        "doublons_complets": int(df.duplicated().sum()),
        "doublons_sans_id": int(df.drop(columns="id").duplicated().sum()),
        "tirets_dans_service": int((df["service"] == "-").sum()),
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    table.to_csv(METRICS / f"qualite_{nom}.csv")
    return table, resume


def statistiques(train):
    num = train[_numeriques(train)].replace([np.inf, -np.inf], np.nan)
    stats = num.describe().T
    stats["asymetrie"] = num.skew()
    stats.to_csv(METRICS / "statistiques_descriptives.csv")
    return stats


def distribution_classes(train):
    n = train[CIBLE].value_counts().reindex([0, 1], fill_value=0)
    p = n / n.sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    barres = ax.bar([NOMS[0], NOMS[1]], n.values, color=[COULEURS[0], COULEURS[1]])
    ax.bar_label(barres, labels=[f"{v:,}\n({_pct(q)})" for v, q in zip(n, p)])
    ax.set(title="Répartition des classes (train)", ylabel="Nombre de flux")
    ax.margins(y=0.2)
    majoritaire = NOMS[int(n.idxmax())]
    _sauver(fig, "01_classes.png",
            f"Normal : {n[0]} flux ({_pct(p[0])}) ; malveillant : {n[1]} flux "
            f"({_pct(p[1])}). La classe majoritaire est « {majoritaire} ». Prédire "
            f"toujours cette classe donnerait déjà {_pct(p.max())} d'accuracy : il "
            "faut donc aussi regarder precision, recall et F1-score.")


def categories_attaques(train):
    n = train["attack_cat"].astype(str).str.strip().value_counts()
    attaques = n.drop("Normal", errors="ignore")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=attaques.values, y=attaques.index, color=COULEURS[1], ax=ax)
    ax.set(title="Catégories d'attaques (train)", xlabel="Nombre de flux", ylabel="")
    ax.bar_label(ax.containers[0], padding=3)
    ax.margins(x=0.12)
    part = attaques / attaques.sum()
    _sauver(fig, "02_categories_attaques.png",
            f"{len(attaques)} catégories. La plus fréquente est {part.index[0]} "
            f"({_pct(part.iloc[0])} des attaques), la plus rare {part.index[-1]} "
            f"({_pct(part.iloc[-1])}, soit {attaques.iloc[-1]} flux). Les catégories "
            "rares risquent d'être moins bien détectées. attack_cat sert à décrire "
            "les données, jamais à prédire label.")


def importance(train, taille=20_000):
    """Corrélation avec la cible et information mutuelle (aucun modèle entraîné)."""
    ech = train.sample(min(taille, len(train)), random_state=42)
    X = ech.drop(columns=EXCLUES).replace([np.inf, -np.inf], np.nan)
    discret = [c in CATEGORIELLES for c in X.columns]
    for c in X.columns:
        X[c] = pd.factorize(X[c])[0] if c in CATEGORIELLES else X[c].fillna(X[c].median())
    mi = mutual_info_classif(X, ech[CIBLE], discrete_features=discret, random_state=42)
    num = _numeriques(train)
    table = pd.DataFrame({"information_mutuelle": mi}, index=X.columns)
    table["correlation_label"] = train[num].replace([np.inf, -np.inf], np.nan).corrwith(train[CIBLE])
    table = table.sort_values("information_mutuelle", ascending=False)
    table.to_csv(METRICS / "importance_variables.csv")

    top = table.head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top["information_mutuelle"], y=top.index, color=COULEURS[0], ax=ax)
    ax.set(title="15 variables les plus liées à label (information mutuelle)",
           xlabel="Information mutuelle", ylabel="")
    _sauver(fig, "03_importance.png",
            f"Les 5 variables les plus informatives sont : {', '.join(top.index[:5])}. "
            "L'information mutuelle mesure ce que chaque variable, prise seule, "
            f"apprend sur la classe (calcul sur {len(ech)} lignes du train). C'est un "
            "indice, pas une preuve de causalité ; aucune variable n'est supprimée.")
    return table


def variables_numeriques(train, variables):
    variables = list(variables)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    medianes = train.groupby(CIBLE)[variables].median()
    for ax, v in zip(axes.flat, variables):
        for classe in (0, 1):
            x = train.loc[train[CIBLE] == classe, v].replace([np.inf, -np.inf], np.nan)
            ax.hist(np.log1p(x.dropna().clip(lower=0)), bins=50, density=True,
                    alpha=0.55, color=COULEURS[classe], label=NOMS[classe])
        ax.set(title=v, xlabel="log(1 + valeur)")
    for ax in axes.flat[len(variables):]:
        ax.axis("off")
    axes.flat[0].legend()
    detail = " ; ".join(f"{v} : {medianes.loc[0, v]:.4g} / {medianes.loc[1, v]:.4g}"
                        for v in variables)
    _sauver(fig, "04_distributions_numeriques.png",
            "Plus les deux histogrammes sont séparés, plus la variable aide à "
            f"distinguer les classes. Médianes normal / malveillant — {detail}.")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, v in zip(axes.flat, variables):
        donnees = [np.log1p(train.loc[train[CIBLE] == c, v].clip(lower=0)) for c in (0, 1)]
        ax.boxplot([d[np.isfinite(d)] for d in donnees])
        ax.set_xticks([1, 2], ["Normal", "Malveillant"])
        ax.set(title=v, ylabel="log(1 + valeur)")
    for ax in axes.flat[len(variables):]:
        ax.axis("off")
    asym = train[variables].replace([np.inf, -np.inf], np.nan).skew()
    _sauver(fig, "05_boites_a_moustaches.png",
            "Les points au-delà des moustaches sont des valeurs extrêmes. La variable "
            f"la plus asymétrique ici est {asym.abs().idxmax()} (asymétrie "
            f"{asym[asym.abs().idxmax()]:.1f}). On ne les supprime pas : en sécurité "
            "réseau, une valeur extrême peut justement signaler une attaque.")


def variables_categorielles(train):
    for i, v in enumerate(CATEGORIELLES):
        top = train[v].value_counts().head(10).index
        sous = train[train[v].isin(top)]
        t = pd.crosstab(sous[v], sous[CIBLE]).reindex(columns=[0, 1], fill_value=0).loc[top]
        fig, ax = plt.subplots(figsize=(8, 5))
        t.rename(columns=NOMS).plot.barh(stacked=True, ax=ax,
                                         color=[COULEURS[0], COULEURS[1]])
        ax.invert_yaxis()
        ax.set(title=f"{v} : 10 modalités les plus fréquentes",
               xlabel="Nombre de flux", ylabel="")
        taux = t[1] / t.sum(axis=1)
        _sauver(fig, f"{6 + i:02d}_{v}.png",
                f"{v} compte {train[v].nunique()} modalités. La plus fréquente est "
                f"« {top[0]} » ({_pct((train[v] == top[0]).mean())}). Parmi ces 10, la "
                f"part d'attaques va de {_pct(taux.min())} (« {taux.idxmin()} ») à "
                f"{_pct(taux.max())} (« {taux.idxmax()} »)."
                + (" Le tiret « - » signifie service non renseigné." if v == "service" else ""))


def correlations(train, seuil=0.9):
    num = _numeriques(train)
    corr = train[num + [CIBLE]].replace([np.inf, -np.inf], np.nan).corr()
    corr.to_csv(METRICS / "matrice_correlation.csv")
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7})
    ax.set_title("Matrice de corrélation de Pearson (train)")
    c = corr.loc[num, num]
    paires = c.where(np.triu(np.ones(c.shape, dtype=bool), k=1)).stack().dropna()
    fortes = paires[paires.abs() > seuil].sort_values(key=abs, ascending=False)
    fortes.rename("correlation").to_csv(METRICS / "paires_tres_correlees.csv")
    avec_cible = corr[CIBLE].drop(CIBLE).dropna().sort_values(key=abs, ascending=False)
    exemples = ", ".join(f"{a}/{b} ({v:.2f})" for (a, b), v in fortes.head(5).items())
    liste = ", ".join(f"{k} ({v:.2f})" for k, v in avec_cible.head(5).items())
    _sauver(fig, "09_correlation.png",
            f"{len(fortes)} paires ont |r| > {seuil}"
            + (f", par exemple {exemples}" if exemples else "")
            + f". Variables les plus corrélées à label : {liste}. Des variables très "
            "corrélées sont redondantes, ce qui rend les coefficients d'une régression "
            "logistique moins interprétables. Pearson ne mesure que les liens linéaires.")


def ecrire_interpretations():
    texte = "# Interprétation des graphiques (calculée sur le train)\n\n"
    for nom, note in _notes:
        texte += f"## {nom}\n\n![{nom}](../graphs/{nom})\n\n{note}\n\n"
    (METRICS / "interpretations_eda.md").write_text(texte, encoding="utf-8")


def ecrire_resume(train, test, resumes):
    lignes = ["# Résumé du dataset UNSW-NB15", ""]
    for r in resumes:
        lignes += [f"## Jeu {r['jeu']}", ""]
        lignes += [f"- {k.replace('_', ' ')} : {v}" for k, v in r.items() if k != "jeu"]
        df = train if r["jeu"] == "train" else test
        lignes += [f"- part de trafic malveillant : {_pct(df[CIBLE].mean())}", ""]
    lignes += [f"Variables explicatives : {train.shape[1] - len(EXCLUES)}, dont "
               f"catégorielles : {', '.join(CATEGORIELLES)}."]
    (METRICS / "resume_dataset.md").write_text("\n".join(lignes), encoding="utf-8")
