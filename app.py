"""Student Success Early-Warning: advisor dashboard (DS-311, Group 03).

Pages
0. Overview           what the dashboard does, key findings, how the analysis fits together
1. At-risk students   ranked list from the Random Forest (Areeba's feature set B and preprocessing, notebook 06)
2. What-if            change one student's details and see the predicted risk
3. Cohort profiles    K-means student groups, Ward comparison and seed stability (Qudsia's clustering, notebook 05)
4. Dropout rules      association rules IF ... THEN Dropout (Madeeha's notebook 04)
5. Model results      comparison table from notebook 06
6. About              data, methods, limits, team
"""
import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Student Success Early-Warning", page_icon="🎓", layout="wide", initial_sidebar_state="collapsed")
SEED = 42

# ---- feature sets (same lists as notebook 06, Feature Set B = admission + first semester)
CODE_COLS = ["Marital Status", "Application mode", "Course", "Previous qualification", "Nacionality",
             "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
BINARY_COLS = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
               "Tuition fees up to date", "Gender", "Scholarship holder", "International"]
ADMISSION_NUM = ["Application order", "Previous qualification (grade)", "Admission grade", "Age at enrollment",
                 "Unemployment rate", "Inflation rate", "GDP"]
SEM1_NUM = ["Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
            "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"]
FEATURES_B = CODE_COLS + BINARY_COLS + ADMISSION_NUM + SEM1_NUM

# ---- clustering columns (same as notebook 05)
CL_NUM = ["Application order", "Age at enrollment", "Admission grade", "Previous qualification (grade)",
          "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
          "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
          "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"]
CL_BIN = ["Debtor", "Tuition fees up to date", "Scholarship holder", "Gender", "Displaced",
          "Daytime/evening attendance", "Educational special needs", "International"]


# ================================================================ data and models
DATA_CSV = Path(__file__).parent / "data" / "students.csv"


@st.cache_data(show_spinner="Loading dataset...")
def load_df():
    """Use the copy in data/students.csv when it exists (fast, works offline); otherwise download from UCI."""
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=697)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.columns = df.columns.str.strip()
    return df


# Heavy results are stored as small CSV files in results/cache/, so the deployed app shows them straight away.
# Create them once with:  python app.py --precompute   (delete the folder to refresh after changing data or models)
CACHE_DIR = Path(__file__).parent / "results" / "cache"


def _read_cache(name, **kw):
    try:
        p = CACHE_DIR / name
        return pd.read_csv(p, **kw) if p.exists() else None
    except Exception:
        return None


def _write_cache(df, name, **kw):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE_DIR / name, **kw)
    except Exception:
        pass


RESULTS_DIR = Path(__file__).parent / "results"

# The free Streamlit Community Cloud server is small. There the slow computations must come from the saved files in
# results/cache/ (made once with notebooks/08_precompute_dashboard_cache.ipynb); they are never started on the server.
ON_CLOUD = str(Path(__file__).resolve()).startswith("/mount/src") or os.environ.get("FORCE_CLOUD_MODE") == "1"


class CacheMissing(Exception):
    pass


def need_cache(what):
    st.warning(f"The saved results for **{what}** are not in the repository yet, and this server is too small to compute them. "
               "Run `notebooks/08_precompute_dashboard_cache.ipynb` on Colab and upload the files to `results/cache/` on GitHub, "
               "then reboot the app.")


def _read_results(name):
    """Files written by notebook 07 (tuning). They are optional: the dashboard works without them."""
    try:
        p = RESULTS_DIR / name
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def final_model_info():
    """Final (tuned) model, if tuning results already exist as files. Never starts the slow tuning itself."""
    t = _read_results("tuned_cv_results.csv")
    if t is None:
        t = _read_cache("tuned_cv_results.csv")
    if t is None:
        return None
    try:
        return t[t["Variant"] == "Tuned"].sort_values("CV Macro-F1", ascending=False).iloc[0]
    except Exception:
        return None


def make_pre():
    return ColumnTransformer([
        ("codes", OneHotEncoder(handle_unknown="ignore"), CODE_COLS),
        ("numbers", RobustScaler(), ADMISSION_NUM + SEM1_NUM),
        ("binary", "passthrough", BINARY_COLS)], sparse_threshold=0)


def make_pipeline():
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return Pipeline([("preprocessing", make_pre()), ("classifier", rf)])


LC_MODELS = ["Decision Tree", "Decision Tree (depth 6)", "Naive Bayes", "Random Forest", "Random Forest (depth 8)", "SVM"]


def _tune_everything():
    """Cross-validated tuning of the four models on the training students only, one test evaluation at the end, and
    learning curves for the default and the tuned versions. A compact version of notebook 07 (3-fold, small grids)."""
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, cross_validate, learning_curve, train_test_split)
    df = load_df()
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES_B], df["Target"], test_size=0.2, stratify=df["Target"], random_state=SEED)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def pipe(model):
        return Pipeline([("preprocessing", make_pre()), ("classifier", model)])

    defaults = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=1),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=SEED)}
    grids = {
        "Decision Tree": (GridSearchCV, {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [1, 5, 10, 20, 40]}),
        "Naive Bayes": (GridSearchCV, {"var_smoothing": [float(v) for v in np.logspace(-9, 0, 10)]}),
        "Random Forest": (RandomizedSearchCV, {"max_depth": [6, 8, 10, 12, None], "min_samples_leaf": [1, 3, 5, 10], "max_features": ["sqrt", 0.3]}),
        "SVM": (GridSearchCV, {"C": [1, 3, 10], "gamma": ["scale", 0.003, 0.01]})}

    def test_scores(p):
        p.fit(X_tr, y_tr)
        pred = p.predict(X_te)
        return {"Test Macro-F1": f1_score(y_te, pred, average="macro"), "Test Accuracy": accuracy_score(y_te, pred),
                "Dropout Precision": precision_score(y_te, pred, labels=["Dropout"], average=None, zero_division=0)[0],
                "Dropout Recall": recall_score(y_te, pred, labels=["Dropout"], average=None, zero_division=0)[0]}

    rows, best, tuned_models = [], {}, {}
    for name, model in defaults.items():
        sc = cross_validate(pipe(clone(model)), X_tr, y_tr, cv=cv, scoring="f1_macro", return_train_score=True, n_jobs=-1)
        rows.append({"Model": name, "Variant": "Default", "CV Macro-F1": sc["test_score"].mean(), "CV Std": sc["test_score"].std(),
                     "Train Macro-F1": sc["train_score"].mean(), **test_scores(pipe(clone(model)))})
        Search, grid = grids[name]
        kw = {"n_iter": 6, "random_state": SEED} if Search is RandomizedSearchCV else {}
        search = Search(pipe(clone(model)), {f"classifier__{k}": v for k, v in grid.items()}, cv=cv, scoring="f1_macro",
                        return_train_score=True, n_jobs=-1, refit=True, **kw).fit(X_tr, y_tr)
        k = search.best_index_
        params = {a.replace("classifier__", ""): (None if b is None else (float(b) if isinstance(b, (np.floating,)) else (int(b) if isinstance(b, np.integer) else b)))
                  for a, b in search.best_params_.items()}
        best[name] = params
        tuned_models[name] = params
        rows.append({"Model": name, "Variant": "Tuned", "CV Macro-F1": search.cv_results_["mean_test_score"][k],
                     "CV Std": search.cv_results_["std_test_score"][k], "Train Macro-F1": search.cv_results_["mean_train_score"][k],
                     **test_scores(clone(search.best_estimator_)), "Best params": json.dumps(params, default=str)})
    res = pd.DataFrame(rows)
    res["Gap"] = res["Train Macro-F1"] - res["CV Macro-F1"]
    res = res[["Model", "Variant", "CV Macro-F1", "CV Std", "Train Macro-F1", "Gap", "Test Macro-F1", "Test Accuracy",
               "Dropout Precision", "Dropout Recall", "Best params"]]

    lc_rows = []
    for name, model in defaults.items():
        for label, m in ((name, clone(model)), (f"{name} (tuned)", clone(model).set_params(**tuned_models[name]))):
            if isinstance(m, RandomForestClassifier):
                m.set_params(n_estimators=60, n_jobs=1)
            sizes, tr, va = learning_curve(pipe(m), X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1,
                                           train_sizes=np.linspace(0.15, 1.0, 8), shuffle=True, random_state=SEED)
            for n, a, a_sd, b, b_sd in zip(sizes, tr.mean(axis=1), tr.std(axis=1), va.mean(axis=1), va.std(axis=1)):
                lc_rows.append({"Model": label, "Training students": int(n), "Train": a, "Train std": a_sd, "Validation": b, "Validation std": b_sd})
    final = res[res["Variant"] == "Tuned"].sort_values("CV Macro-F1", ascending=False).iloc[0]["Model"]
    return {"cv": res, "lc": pd.DataFrame(lc_rows), "best": {**best, "_final_model": final}}


@st.cache_data(show_spinner="Tuning the models with cross-validation (first visit only, a few minutes)...")
def get_tuning():
    """Tuned results: from notebook 07 (results/), from the saved cache, or computed here once."""
    for read in (_read_results, _read_cache):
        cv_df, lc_df = read("tuned_cv_results.csv"), read("learning_curves_tuned.csv")
        if cv_df is not None and lc_df is not None:
            return {"cv": cv_df, "lc": lc_df}
    if ON_CLOUD:
        return None
    try:
        out = _tune_everything()
    except Exception:
        return None
    _write_cache(out["cv"], "tuned_cv_results.csv", index=False)
    _write_cache(out["lc"], "learning_curves_tuned.csv", index=False)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / "best_params.json").write_text(json.dumps(out["best"], indent=2, default=str))
    except Exception:
        pass
    return out


@st.cache_data(show_spinner="Preparing learning curves (first visit only)...")
def learning_curves():
    """Train and validation macro-F1 as the number of training students grows (models and preprocessing as in notebook 06)."""
    tuned = get_tuning()                                     # default and tuned models (notebook 07 files, cache, or computed here)
    if tuned is not None:
        return tuned["lc"]
    if ON_CLOUD:
        return None
    cached = _read_cache("learning_curves.csv")
    if cached is not None and set(LC_MODELS) <= set(cached["Model"]):
        return cached
    from sklearn.model_selection import learning_curve, train_test_split
    df = load_df()
    X_tr, _, y_tr, _ = train_test_split(df[FEATURES_B], df["Target"], test_size=0.2, stratify=df["Target"], random_state=SEED)
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "Decision Tree (depth 6)": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=SEED, class_weight="balanced"),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=1),
        "Random Forest (depth 8)": RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=SEED,
                                                          class_weight="balanced", n_jobs=1),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=SEED)}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("preprocessing", make_pre()), ("classifier", model)])
        sizes, tr, va = learning_curve(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1,
                                       train_sizes=np.linspace(0.15, 1.0, 8), shuffle=True, random_state=SEED)
        for n, a, a_sd, b, b_sd in zip(sizes, tr.mean(axis=1), tr.std(axis=1), va.mean(axis=1), va.std(axis=1)):
            rows.append({"Model": name, "Training students": int(n), "Train": a, "Train std": a_sd,
                         "Validation": b, "Validation std": b_sd})
    out = pd.DataFrame(rows)
    _write_cache(out, "learning_curves.csv", index=False)
    return out


@st.cache_data(show_spinner="Scoring students (first run only, about a minute)...")
def scored_students():
    """Out-of-fold dropout probability: every student is scored by a model that never saw that student."""
    cached = _read_cache("scored_students.csv", index_col="student_id")
    if cached is not None and len(cached) == len(load_df()):
        return cached
    if ON_CLOUD:
        raise CacheMissing("student risk scores")
    df = load_df()
    X, y = df[FEATURES_B], df["Target"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(make_pipeline(), X, y, cv=cv, method="predict_proba")
    classes = sorted(y.unique())
    out = X.copy()
    out["risk"] = proba[:, classes.index("Dropout")] * 100
    out["actual"] = y.values
    out.index.name = "student_id"
    _write_cache(out, "scored_students.csv", index=True)
    return out


@st.cache_resource(show_spinner="Training model...")
def final_model():
    df = load_df()
    return make_pipeline().fit(df[FEATURES_B], df["Target"])


@st.cache_data(show_spinner="Building student profiles...")
def cluster_profiles():
    df = load_df()
    Xp, n_comp = cluster_space()
    labels = KMeans(n_clusters=5, n_init=10, random_state=SEED).fit_predict(Xp)

    g = df.groupby(labels)
    stats = pd.DataFrame({
        "Students": g.size(),
        "Dropout %": g["Target"].apply(lambda s: (s == "Dropout").mean() * 100),
        "Enrolled %": g["Target"].apply(lambda s: (s == "Enrolled").mean() * 100),
        "Graduate %": g["Target"].apply(lambda s: (s == "Graduate").mean() * 100),
        "Average age": g["Age at enrollment"].mean(),
        "Approved units (1st sem)": g["Curricular units 1st sem (approved)"].mean(),
        "Grade (1st sem)": g["Curricular units 1st sem (grade)"].mean(),
        "Fees up to date %": g["Tuition fees up to date"].mean() * 100,
        "Scholarship %": g["Scholarship holder"].mean() * 100,
    })
    names = profile_names(stats)
    stats.insert(0, "Profile", [names[c] for c in stats.index])
    stats = stats.sort_values("Dropout %", ascending=False).reset_index(drop=True)
    return stats, n_comp


def profile_names(stats):
    """Profile names come from the cluster averages, so they do not depend on the cluster numbering."""
    names, n = {}, stats["Students"].sum()
    small = list(stats.index[stats["Students"] < 0.03 * n])
    rest = stats.drop(index=small)
    if len(rest):
        low = rest["Approved units (1st sem)"].idxmin(); names[low] = "Passed almost nothing in 1st semester"
        rest = rest.drop(index=low)
    if len(rest):
        heavy = rest["Approved units (1st sem)"].idxmax(); names[heavy] = "Mature students, heavy 1st-semester load"
        rest = rest.drop(index=heavy)
    if len(rest):
        young = rest["Average age"].idxmin(); names[young] = "Young students, on track"
        rest = rest.drop(index=young)
    for c in rest.index: names[c] = "Working-age students, mostly on track"
    for c in small: names[c] = "Very small group (not interpreted)"
    return names


def cluster_space():
    """Same preparation as notebook 05: 18 columns, standardised, PCA keeping 90% of the variance."""
    df = load_df()
    Xs = StandardScaler().fit_transform(df[CL_NUM + CL_BIN])
    cum = np.cumsum(PCA(random_state=SEED).fit(Xs).explained_variance_ratio_)
    n_comp = int(np.argmax(cum >= 0.90) + 1)
    return PCA(n_components=n_comp, random_state=SEED).fit_transform(Xs), n_comp


@st.cache_data(show_spinner="Comparing K-means with Ward clustering and checking stability (about a minute, first time only)...")
def cluster_evaluation():
    """Notebook 05, steps 4 and 5: hierarchical comparison and ten-seed stability."""
    try:
        cached = {k: pd.read_csv(CACHE_DIR / f"ce_{k}.csv") for k in ("sil", "stab", "high")}
        cached["cross"] = pd.read_csv(CACHE_DIR / "ce_cross.csv", index_col=0)
        cached["ari_hc"] = float(json.loads((CACHE_DIR / "ce_meta.json").read_text())["ari_hc"])
        return cached
    except Exception:
        pass
    if ON_CLOUD:
        raise CacheMissing("clustering evaluation")
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    df = load_df()
    Xp, _ = cluster_space()
    appr_col = "Curricular units 1st sem (approved)"
    appr = df[appr_col]
    drop = (df["Target"] == "Dropout").values

    km5 = KMeans(n_clusters=5, n_init=10, random_state=SEED).fit(Xp)
    ref = km5.labels_

    # silhouette by k, both methods
    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Xp)
        hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xp)
        rows.append({"k": k, "K-means": silhouette_score(Xp, km), "Ward": silhouette_score(Xp, hc)})
    sil = pd.DataFrame(rows)

    # K-means (k = 5) against Ward (k = 5)
    hc5 = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(Xp)
    ari_hc = adjusted_rand_score(ref, hc5)
    g = df.groupby(ref)
    small = pd.DataFrame({"Students": g.size(), "Approved units (1st sem)": g[appr_col].mean(),
                          "Average age": g["Age at enrollment"].mean()})
    names = profile_names(small)
    row_labels = {c: f"{names[c]} (n={int(small.loc[c, 'Students']):,})" for c in small.index}
    cross = pd.crosstab(pd.Series(ref).map(row_labels).rename("K-means profile"),
                        pd.Series(hc5 + 1).rename("Ward cluster"))
    cross = cross.loc[[row_labels[c] for c in small.sort_values("Approved units (1st sem)").index]]
    cross.columns = [f"Ward {c}" for c in cross.columns]

    # ten seeds against the reference run
    stab, high = [], []
    for sd in range(10):
        lab = KMeans(n_clusters=5, n_init=10, random_state=sd).fit_predict(Xp)
        stab.append({"Seed": sd, "ARI vs seed 42": adjusted_rand_score(ref, lab), "Silhouette": silhouette_score(Xp, lab)})
        low = appr.groupby(lab).mean().idxmin()
        m = lab == low
        high.append({"Seed": sd, "Students": int(m.sum()), "Avg approved units": appr[m].mean(),
                     "Dropout %": drop[m].mean() * 100})
    out = {"sil": sil, "ari_hc": ari_hc, "cross": cross, "stab": pd.DataFrame(stab), "high": pd.DataFrame(high)}
    try:
        for k in ("sil", "stab", "high"):
            _write_cache(out[k], f"ce_{k}.csv", index=False)
        _write_cache(cross, "ce_cross.csv", index=True)
        (CACHE_DIR / "ce_meta.json").write_text(json.dumps({"ari_hc": float(ari_hc)}))
    except Exception:
        pass
    return out


def build_items(df):
    yn = lambda s: s.map({1: "yes", 0: "no"})
    it = pd.DataFrame(index=df.index)
    it["a"] = "Debtor=" + yn(df["Debtor"])
    it["b"] = "Tuition up to date=" + yn(df["Tuition fees up to date"])
    it["c"] = "Scholarship=" + yn(df["Scholarship holder"])
    it["d"] = "Displaced=" + yn(df["Displaced"])
    it["e"] = "Gender=" + df["Gender"].map({1: "male", 0: "female"})
    it["f"] = "Age=" + pd.cut(df["Age at enrollment"], bins=[0, 19, 24, 200], labels=["<=19", "20-24", "25+"]).astype(str)
    it["g"] = "Admission grade=" + pd.qcut(df["Admission grade"].rank(method="first"), q=3, labels=["low", "mid", "high"]).astype(str)
    it["h"] = "Prev. qualification grade=" + pd.qcut(df["Previous qualification (grade)"].rank(method="first"), q=3, labels=["low", "mid", "high"]).astype(str)
    it["i"] = "1st sem approved=" + pd.cut(df["Curricular units 1st sem (approved)"], bins=[-1, 0, 3, 5, 100], labels=["none", "1-3", "4-5", "6+"]).astype(str)
    it["j"] = "1st sem grade=" + pd.cut(df["Curricular units 1st sem (grade)"], bins=[-1, 0, 11, 13, 100], labels=["none", "low", "mid", "high"]).astype(str)
    it["Target"] = "Target=" + df["Target"]
    return pd.get_dummies(it, prefix="", prefix_sep="", dtype=bool)


@st.cache_data(show_spinner="Mining rules...")
def mine_rules(min_sup, min_conf):
    from mlxtend.frequent_patterns import apriori, association_rules
    onehot = build_items(load_df())
    freq = apriori(onehot, min_support=min_sup, use_colnames=True)
    try:
        rules = association_rules(freq, num_itemsets=len(onehot), metric="confidence", min_threshold=min_conf)
    except TypeError:
        rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
    drop = rules["consequents"].apply(lambda s: s == frozenset({"Target=Dropout"}))
    no_t = rules["antecedents"].apply(lambda s: not any(i.startswith("Target=") for i in s))
    r = rules[drop & no_t & (rules["lift"] >= 1.2)].copy()
    r["IF (antecedent)"] = r["antecedents"].apply(lambda s: " and ".join(sorted(s)))
    r["n"] = r["antecedents"].apply(len)
    r[["support", "confidence", "lift"]] = r[["support", "confidence", "lift"]].round(3)
    # rules with identical numbers describe the same students: keep the shortest wording
    r = r.sort_values(["lift", "confidence", "n"], ascending=[False, False, True])
    r = r.drop_duplicates(subset=["support", "confidence", "lift"])
    return r[["IF (antecedent)", "support", "confidence", "lift"]].reset_index(drop=True), len(freq)


def reasons(row):
    r = []
    if row["Tuition fees up to date"] == 0: r.append("tuition not up to date")
    if row["Debtor"] == 1: r.append("debtor")
    if row["Curricular units 1st sem (approved)"] == 0: r.append("no units approved in 1st sem")
    g = row["Curricular units 1st sem (grade)"]
    if 0 < g < 10: r.append("low 1st sem grade")
    return ", ".join(r) if r else "-"


# ================================================================ look and feel
def _theme_is_dark():
    """True when the viewer's Streamlit theme is dark (the theme follows the computer's light or dark mode)."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return None


THEME_KNOWN = _theme_is_dark()
DARK = bool(THEME_KNOWN)
PALETTES = {
    False: dict(bg="#F6F8FB", card="#FFFFFF", line="#DCE3EE", ink="#0B2545", navy="#0B2545", text2="#3E4A5E", muted="#5B6577",
                soft="#EEF4FB", hover="#F1F5FA", track="#E6EBF2", blue="#1B6CA8", gold="#B08D3C", grid="#EEF1F6", shadow="rgba(11,37,69,.07)"),
    True: dict(bg="#0E1621", card="#162234", line="#2A3B54", ink="#EAF1FB", navy="#2F5D9A", text2="#B9C6D8", muted="#94A5BD",
               soft="#14283F", hover="#1B2C45", track="#2A3B54", blue="#5AA9E6", gold="#D4AE5C", grid="#223149", shadow="rgba(0,0,0,.35)")}
P = PALETTES[DARK]
THEME_VARS = ":root {" + " ".join(f"--{k}: {v};" for k, v in P.items()) + " }"
if THEME_KNOWN is None:   # theme not reported (very old Streamlit): follow the computer's setting with CSS only
    THEME_VARS += " @media (prefers-color-scheme: dark) { :root {" + " ".join(f"--{k}: {v};" for k, v in PALETTES[True].items()) + " } }"

NAVY, BLUE, TEAL, RED = ("#8FB4E3" if DARK else "#0B2545"), P["blue"], ("#4DB6C9" if DARK else "#1B7A99"), "#D9534F" if DARK else "#C0392B"
GREY, LIGHT = ("#9AA6B8" if DARK else "#8A94A6"), ("#3A4C68" if DARK else "#DCE3EE")

CSS_TEXT = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');
/*VARS*/
html, body, [class*="css"], .stMarkdown, .stDataFrame { font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }
.stApp { background: var(--bg); }
/* keep ALL native Streamlit text and the sidebar in step with our palette, whatever theme Streamlit itself reports */
.stApp, .stMarkdown, [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stCaptionContainer"], label, [data-testid="stWidgetLabel"] p { color: var(--text2); }
[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] b { color: var(--ink); }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: var(--card) !important; }
[data-testid="stSidebar"] * { color: var(--text2); }
[data-testid="stSidebar"] button svg { fill: var(--muted); color: var(--muted); }
.block-container { padding-top: 0 !important; padding-bottom: 3rem; max-width: 1240px; }
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], footer, #MainMenu { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 1.2rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif; color: var(--ink); }

/* masthead */
.mast { background: var(--card); border: 1px solid var(--line); border-top: 0; border-radius: 0 0 10px 10px;
        box-shadow: 0 2px 10px var(--shadow); overflow: hidden; margin-bottom: 14px; }
.mast .bar { height: 6px; background: linear-gradient(90deg, #0B2545 0%, #1B6CA8 68%, #B08D3C 100%); }
.mast .row { display: flex; align-items: center; justify-content: space-between; gap: 24px; padding: 20px 30px; flex-wrap: wrap; }
.mast .brand { display: flex; align-items: center; gap: 18px; }
.mast .eyebrow { font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: var(--gold); font-weight: 700; }
.mast .title { font-family: 'Source Serif 4', Georgia, serif; font-size: 30px; font-weight: 700; color: var(--ink); line-height: 1.15; margin: 3px 0 4px 0; }
.mast .sub { font-size: 13.5px; color: var(--muted); max-width: 640px; line-height: 1.5; }
.mast .stats { display: flex; gap: 24px; }
.mast .stat { border-left: 1px solid var(--line); padding-left: 20px; }
.mast .stat b { display: block; font-family: 'Source Serif 4', Georgia, serif; font-size: 27px; color: var(--ink); line-height: 1.1; }
.mast .stat span { font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 600; }

/* navigation (Streamlit segmented control restyled as a tab bar; both old and new Streamlit markup) */
[data-testid="stButtonGroup"] { background: var(--card); border: 1px solid var(--line); border-radius: 8px; gap: 0 !important; padding: 0 6px; flex-wrap: wrap; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"],
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"] {
    border: 0 !important; border-radius: 0 !important; background: transparent !important; box-shadow: none !important; outline: 0 !important;
    font-weight: 600 !important; color: var(--muted) !important; padding: 13px 18px !important; border-bottom: 3px solid transparent !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { font-weight: 600 !important; color: inherit !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover, [data-testid="stBaseButton-segmented_control"]:hover {
    color: var(--ink) !important; background: var(--hover) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"], [data-testid="stBaseButton-segmented_controlActive"] {
    color: var(--ink) !important; border-bottom: 3px solid var(--blue) !important; background: var(--soft) !important; }

/* page headers */
.eyebrow-s { font-size: 11px; letter-spacing: .18em; text-transform: uppercase; color: var(--blue); font-weight: 700; margin-top: 20px; }
.ptitle { font-family: 'Source Serif 4', Georgia, serif; font-size: 29px; font-weight: 700; color: var(--ink); margin: 2px 0 4px 0; line-height: 1.2; }
.psub { font-size: 14px; color: var(--muted); margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--line); }
.section { font-family: 'Source Serif 4', Georgia, serif; font-size: 21px; font-weight: 700; color: var(--ink);
           margin: 32px 0 12px 0; padding-bottom: 7px; border-bottom: 1px solid var(--line); position: relative; }
.section::after { content: ""; position: absolute; left: 0; bottom: -1px; width: 58px; height: 3px; background: var(--gold); }

/* statement band (overview) */
.statement { background: linear-gradient(115deg, #0B2545 0%, #12335E 58%, #1B6CA8 100%); border-radius: 10px; padding: 36px 40px;
             margin: 22px 0 20px 0; position: relative; overflow: hidden; }
.statement::after { content: ""; position: absolute; right: -70px; top: -70px; width: 280px; height: 280px; border-radius: 50%; background: rgba(255,255,255,.06); }
.statement .k { font-size: 11px; letter-spacing: .2em; text-transform: uppercase; color: #E3C98A; font-weight: 700; }
.statement h2 { font-family: 'Source Serif 4', Georgia, serif; color: #fff !important; font-size: 34px; margin: 8px 0 12px 0; line-height: 1.2; max-width: 780px; padding: 0; }
.statement p { color: #D8E2F0; font-size: 15px; max-width: 740px; line-height: 1.65; margin: 0; }

/* cards */
.kpi { background: var(--card); border: 1px solid var(--line); border-top: 3px solid #1B6CA8; border-radius: 6px; min-height: 132px;
       padding: 15px 18px 14px 18px; box-shadow: 0 1px 4px var(--shadow); height: 100%; }
.kpi .l { font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.kpi .v { font-family: 'Source Serif 4', Georgia, serif; font-size: 33px; font-weight: 700; color: var(--ink); line-height: 1.2; margin-top: 2px; }
.kpi .s { font-size: 12px; color: var(--muted); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 16px 18px;
        box-shadow: 0 1px 4px var(--shadow); height: 100%; }
.card .n { font-size: 12px; font-weight: 600; color: var(--ink); min-height: 34px; }
.card .p { font-size: 32px; font-weight: 700; line-height: 1.2; }
.card .d { font-size: 12px; color: var(--muted); margin-top: 4px; }
.band { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; color: #fff; }
.note { font-size: 13px; color: var(--text2); margin-top: 10px; background: var(--soft); border-left: 3px solid var(--blue);
        border-radius: 0 6px 6px 0; padding: 10px 14px; line-height: 1.6; }
.finding { background: var(--card); border: 1px solid var(--line); border-top: 3px solid var(--gold); border-radius: 6px; padding: 16px 18px; min-height: 262px;
           box-shadow: 0 1px 4px var(--shadow); height: 100%; }
.finding .t { font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--gold); font-weight: 700; }
.finding .h { font-family: 'Source Serif 4', Georgia, serif; font-size: 18px; font-weight: 700; color: var(--ink); margin: 5px 0 6px 0; line-height: 1.3; }
.finding .b { font-size: 13px; color: var(--text2); line-height: 1.6; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; height: 100%; box-shadow: 0 1px 4px var(--shadow); }
.step .num { width: 26px; height: 26px; border-radius: 50%; background: var(--navy); color: #fff; font-size: 13px; font-weight: 700;
             display: flex; align-items: center; justify-content: center; margin-bottom: 8px; }
.step .st { font-family: 'Source Serif 4', Georgia, serif; font-weight: 700; color: var(--ink); font-size: 16px; }
.step .sd { font-size: 12.5px; color: var(--muted); margin-top: 3px; line-height: 1.5; min-height: 56px; }

/* footer */
.footer { margin-top: 50px; background: #0B2545; color: #C9D5E6; border-radius: 10px; padding: 32px 36px 20px 36px; font-size: 12.5px; line-height: 1.7; }
.footer .cols { display: grid; grid-template-columns: 1.5fr 1fr 1fr; gap: 36px; }
.footer .h { font-family: 'Source Serif 4', Georgia, serif; color: #fff; font-size: 16px; font-weight: 700; margin-bottom: 8px; }
.footer a { color: #E3C98A; text-decoration: none; }
.footer .base { border-top: 1px solid rgba(255,255,255,.18); margin-top: 22px; padding-top: 12px; font-size: 11.5px; color: #9FB2CC; }
[data-testid="stDownloadButton"] button, .stButton button { border-radius: 6px; font-weight: 600; }
button[data-baseweb="tab"] { font-weight: 600; }
.stButton button {
    background: var(--card) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
}
.stButton button:hover {
    background: var(--soft) !important;
    color: var(--ink) !important;
    border-color: var(--blue) !important;
}
</style>
"""
st.markdown(CSS_TEXT.replace("/*VARS*/", THEME_VARS), unsafe_allow_html=True)


def kpi(label, value, sub="", accent=BLUE):
    return (f'<div class="kpi" style="border-top-color:{accent}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def kpi_row(items):
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(kpi(*it), unsafe_allow_html=True)
    st.write("")


def page_header(title, sub):
    try:
        eyebrow = f"Section {NAV.index(title) + 1:02d}"
    except Exception:
        eyebrow = "Dashboard"
    st.markdown(f'<div class="eyebrow-s">{eyebrow}</div><div class="ptitle">{title}</div><div class="psub">{sub}</div>',
                unsafe_allow_html=True)


def band(risk):
    if risk >= 90: return "Critical", "#7B1E1E"
    if risk >= 75: return "High", RED
    if risk >= 60: return "Elevated", "#D9822B"
    if risk >= 40: return "Moderate", "#C9A227"
    return "Low", "#2E8B57"


def style_chart(ch, height=300):
    return (ch.properties(height=height)
              .configure_axis(labelColor=P["muted"], titleColor=P["muted"], gridColor=P["grid"], domainColor=P["line"])
              .configure_view(strokeWidth=0)
              .configure_legend(labelColor=P["muted"], titleColor=P["muted"])
              .configure(background=P["bg"]))


st.markdown("""
<div class="mast"><div class="bar"></div>
  <div class="row">
    <div class="brand">
      <svg width="60" height="60" viewBox="0 0 64 64" role="img" aria-label="emblem"><circle cx="32" cy="32" r="30" fill="#0B2545"/>
        <circle cx="32" cy="32" r="27" fill="none" stroke="#B08D3C" stroke-width="1.5"/>
        <rect x="18" y="36" width="7" height="12" rx="1.5" fill="#fff"/><rect x="28.5" y="28" width="7" height="20" rx="1.5" fill="#fff"/>
        <rect x="39" y="19" width="7" height="29" rx="1.5" fill="#fff"/>
        <path d="M16 30 L26 22 L34 26 L47 13" fill="none" stroke="#B08D3C" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <div><div class="eyebrow">DS-311 Data Mining &nbsp;\u00b7&nbsp; Group 03 &nbsp;\u00b7&nbsp; Project P10</div>
        <div class="title">Student Success Early-Warning</div>
        <div class="sub">Advisor decision-support platform for identifying students at risk of dropping out early enough to help.</div></div>
    </div>
    <div class="stats"><div class="stat"><b>4,424</b><span>students</span></div><div class="stat"><b>36</b><span>features</span></div>
      <div class="stat"><b>3</b><span>outcomes</span></div></div>
  </div>
</div>
""", unsafe_allow_html=True)


def gauge(risk, colour, label, note=""):
    """Pure CSS donut gauge (no chart library, so it always renders the same)."""
    return (f'<div style="display:flex;align-items:center;gap:18px;margin:6px 0 10px 0">'
            f'<div style="width:132px;height:132px;border-radius:50%;flex:none;'
            f'background:conic-gradient({colour} {risk * 3.6:.1f}deg,var(--track) 0);display:flex;align-items:center;justify-content:center">'
            f'<div style="width:100px;height:100px;border-radius:50%;background:var(--card);display:flex;align-items:center;'
            f'justify-content:center;font-size:30px;font-weight:700;color:{colour}">{risk:.0f}%</div></div>'
            f'<div><span class="band" style="background:{colour}">{label}</span>'
            f'<div class="d" style="margin-top:8px">{note}</div></div></div>')


def support_actions(r):
    acts = []
    if r["Tuition fees up to date"] == 0 or r["Debtor"] == 1:
        acts.append("Financial counselling and a fee-payment plan")
    if r["Curricular units 1st sem (approved)"] == 0 or 0 < r["Curricular units 1st sem (grade)"] < 10:
        acts.append("Academic tutoring and a course-load review")
    if r["Age at enrollment"] >= 25:
        acts.append("Check work and family commitments; offer flexible options")
    acts.append("Advisor check-in within two weeks")
    return acts


def bullet_list(items):
    return "<ul style='margin:6px 0 0 0;padding-left:18px;font-size:13.5px;color:#374151;line-height:1.7'>" + \
           "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ================================================================ pages
def page_risk_list():
    page_header("At-risk students", "Students ranked by predicted dropout risk from admission data and first-semester results.")
    try:
        full = scored_students()
    except CacheMissing as e:
        need_cache(str(e))
        return

    c1, c2 = st.columns([3, 1])
    threshold = c1.slider("Flag students with predicted risk of at least (%)", 10, 90, 60, step=5)
    top_n = c2.number_input("Rows to show", 10, 500, 50, step=10)
    with st.expander("More filters"):
        f1, f2, f3 = st.columns(3)
        fees = f1.selectbox("Tuition fees", ["All", "Up to date", "Not up to date"])
        debt = f2.selectbox("Debtor", ["All", "Yes", "No"])
        age_grp = f3.selectbox("Age at enrollment", ["All", "19 or younger", "20 to 24", "25 or older"])
    df = full
    if fees != "All":
        df = df[df["Tuition fees up to date"] == (1 if fees == "Up to date" else 0)]
    if debt != "All":
        df = df[df["Debtor"] == (1 if debt == "Yes" else 0)]
    if age_grp != "All":
        a = df["Age at enrollment"]
        df = df[{"19 or younger": a <= 19, "20 to 24": (a >= 20) & (a <= 24), "25 or older": a >= 25}[age_grp]]
    if df.empty:
        st.info("No students match these filters.")
        return
    total_drop = int((df["actual"] == "Dropout").sum())
    flagged = df[df["risk"] >= threshold]
    hit = int((flagged["actual"] == "Dropout").sum())

    kpi_row([
        ("Students in view", f"{len(df):,}", "First-year cohort" if len(df) == len(full) else "After filters", NAVY),
        ("Flagged", f"{len(flagged):,}", f"{len(flagged) / len(df) * 100:.0f}% of students", RED),
        ("Flagged who dropped out", f"{hit / len(flagged) * 100:.0f}%" if len(flagged) else "-", "Precision, checked against known outcomes", TEAL),
        ("Dropouts captured", f"{hit / total_drop * 100:.0f}%" if total_drop else "-", f"{hit:,} of {total_drop:,} dropouts", BLUE)])

    left, right = st.columns([3, 2])
    with left:
        hist = df[["risk"]].copy()
        hist["Status"] = np.where(hist["risk"] >= threshold, "Flagged", "Not flagged")
        bars = alt.Chart(hist).mark_bar().encode(
            x=alt.X("risk:Q", bin=alt.Bin(step=5), title="Predicted dropout risk (%)"),
            y=alt.Y("count()", title="Students"),
            color=alt.Color("Status:N", scale=alt.Scale(domain=["Not flagged", "Flagged"], range=[LIGHT, RED]),
                            legend=alt.Legend(orient="top", title=None)))
        st.markdown("**Risk distribution**")
        st.altair_chart(style_chart(bars, 230), width="stretch")
    with right:
        order = ["Low", "Moderate", "Elevated", "High", "Critical"]
        colours = {"Low": "#2E8B57", "Moderate": "#C9A227", "Elevated": "#D9822B", "High": RED, "Critical": "#7B1E1E"}
        counts = df["risk"].apply(lambda r: band(r)[0]).value_counts().reindex(order).fillna(0).reset_index()
        counts.columns = ["Band", "Students"]
        bb = alt.Chart(counts).mark_bar(cornerRadiusEnd=4, size=20).encode(
            x=alt.X("Students:Q"), y=alt.Y("Band:N", sort=order, title=None),
            color=alt.Color("Band:N", legend=None, scale=alt.Scale(domain=order, range=[colours[o] for o in order])),
            tooltip=["Band", "Students"])
        st.markdown("**Students by risk band**")
        st.altair_chart(style_chart(bb, 230), width="stretch")

    ranked = flagged.sort_values("risk", ascending=False)
    view = ranked.head(int(top_n)).copy()
    if view.empty:
        st.info("No students are flagged at this threshold. Lower the slider.")
        return
    yes_no = lambda s: s.map({1: "Yes", 0: "No"})

    def table_for(v):
        return pd.DataFrame({
            "Student ID": v.index,
            "Risk band": v["risk"].apply(lambda r: band(r)[0]).values,
            "Dropout risk (%)": v["risk"].values,
            "Reasons (simple flags)": v.apply(reasons, axis=1).values,
            "Debtor": yes_no(v["Debtor"]).values,
            "Fees up to date": yes_no(v["Tuition fees up to date"]).values,
            "Age": v["Age at enrollment"].values,
            "Units approved": v["Curricular units 1st sem (approved)"].values,
            "Grade": v["Curricular units 1st sem (grade)"].round(1).values})

    show = table_for(view)
    st.markdown("**Flagged students**")
    st.dataframe(show, width="stretch", height=340, hide_index=True, column_config={
        "Dropout risk (%)": st.column_config.ProgressColumn("Dropout risk (%)", min_value=0, max_value=100, format="%.0f"),
        "Reasons (simple flags)": st.column_config.TextColumn(width="large")})
    st.download_button("Download all flagged students (CSV)", table_for(ranked).to_csv(index=False).encode("utf-8"),
                       "flagged_students.csv", "text/csv")

    # ---- student record
    st.markdown('<div class="ptitle" style="font-size:18px;margin-top:18px">Student record</div>', unsafe_allow_html=True)
    sid = st.selectbox("Open a student record", list(view.index),
                       format_func=lambda i: f"Student {i}   |   predicted risk {df.loc[i, 'risk']:.0f}%")
    rec = df.loc[sid]
    label, colour = band(rec["risk"])
    typical = pd.concat([full[CODE_COLS + BINARY_COLS].mode().iloc[0], full[ADMISSION_NUM + SEM1_NUM].median()])
    g1, g2, g3 = st.columns([1.15, 1.35, 1.3], gap="medium")
    with g1:
        with st.container(border=True):
            st.markdown(gauge(rec["risk"], colour, f"{label} risk", f"Student {sid}<br>Known outcome in the dataset: {rec['actual']}"),
                        unsafe_allow_html=True)
    with g2:
        with st.container(border=True):
            st.markdown("**Compared with the typical student**")
            rows = [("Age at enrollment", rec["Age at enrollment"], typical["Age at enrollment"]),
                    ("Units approved (1st sem)", rec["Curricular units 1st sem (approved)"], typical["Curricular units 1st sem (approved)"]),
                    ("Grade (1st sem)", round(rec["Curricular units 1st sem (grade)"], 1), round(typical["Curricular units 1st sem (grade)"], 1)),
                    ("Admission grade", round(rec["Admission grade"], 1), round(typical["Admission grade"], 1))]
            t = pd.DataFrame(rows, columns=["Measure", "This student", "Typical"])
            for c in ["Debtor", "Tuition fees up to date", "Scholarship holder"]:
                t.loc[len(t)] = [c.replace("Tuition fees up to date", "Fees up to date"),
                                 "Yes" if rec[c] == 1 else "No", "Yes" if typical[c] == 1 else "No"]
            st.dataframe(t.astype(str), hide_index=True, width="stretch", height=250)
    with g3:
        with st.container(border=True):
            st.markdown("**Why flagged**")
            st.markdown(bullet_list([x.capitalize() for x in reasons(rec).split(", ")] if reasons(rec) != "-"
                                    else ["No single simple flag; the model combines several factors"]), unsafe_allow_html=True)
            st.markdown("**Suggested support**")
            st.markdown(bullet_list(support_actions(rec)), unsafe_allow_html=True)
    st.markdown('<div class="note">Model: Random Forest on admission and first-semester features, scored out-of-fold '
                '(each student is scored by a model that never saw that student). Reasons and suggested support are '
                'rule-based starting points for the advisor. Decision support, never an automatic decision.</div>',
                unsafe_allow_html=True)


def page_what_if():
    page_header("What-if analysis", "Start from a typical student, change a few details and see how the predicted risk moves.")
    df = load_df()
    model = final_model()
    base = pd.concat([df[CODE_COLS + BINARY_COLS].mode().iloc[0], df[ADMISSION_NUM + SEM1_NUM].median()])

    defaults = {"wi_approved": int(base["Curricular units 1st sem (approved)"]),
                "wi_grade": float(round(base["Curricular units 1st sem (grade)"], 1)),
                "wi_age": int(base["Age at enrollment"]),
                "wi_tuition": bool(base["Tuition fees up to date"]),
                "wi_debtor": bool(base["Debtor"]),
                "wi_scholar": bool(base["Scholarship holder"])}
    scenarios = {
        "Typical student": {},
        "Passed nothing, fees not up to date": {"wi_approved": 0, "wi_grade": 0.0, "wi_tuition": False},
        "Passed nothing, debtor": {"wi_approved": 0, "wi_grade": 0.0, "wi_debtor": True},
        "Strong first semester": {"wi_approved": max(defaults["wi_approved"], 6), "wi_grade": 14.0},
        "Mature student, fees not up to date": {"wi_age": 32, "wi_tuition": False}}

    def apply_scenario():
        for k, v in {**defaults, **scenarios[st.session_state["wi_scenario"]]}.items():
            st.session_state[k] = v

    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.selectbox("Start from a scenario", list(scenarios), key="wi_scenario", on_change=apply_scenario)
            st.markdown("**Student details**")
            approved = st.slider("Units approved in 1st semester", 0, int(df["Curricular units 1st sem (approved)"].max()), key="wi_approved")
            grade = st.slider("Average grade in 1st semester", 0.0, 20.0, step=0.5, key="wi_grade")
            age = st.slider("Age at enrollment", 17, 70, key="wi_age")
            t1, t2, t3 = st.columns(3)
            tuition = t1.toggle("Fees up to date", key="wi_tuition")
            debtor = t2.toggle("Debtor", key="wi_debtor")
            scholar = t3.toggle("Scholarship", key="wi_scholar")

    row = base.copy()
    row["Curricular units 1st sem (approved)"] = approved
    row["Curricular units 1st sem (grade)"] = grade
    row["Age at enrollment"] = age
    row["Tuition fees up to date"] = int(tuition)
    row["Debtor"] = int(debtor)
    row["Scholarship holder"] = int(scholar)
    p = dict(zip(model.classes_, model.predict_proba(pd.DataFrame([row[FEATURES_B]]))[0]))
    risk = p["Dropout"] * 100
    label, colour = band(risk)

    with right:
        with st.container(border=True):
            st.markdown("**Predicted outcome**")
            st.markdown(gauge(risk, colour, f"{label} dropout risk", "Chance of Dropout for this student profile"), unsafe_allow_html=True)
            typ = dict(zip(model.classes_, model.predict_proba(pd.DataFrame([base[FEATURES_B]]))[0]))["Dropout"] * 100
            diff = risk - typ
            arrow = "up" if diff > 0.5 else ("down" if diff < -0.5 else "about the same as")
            st.markdown(f'<div class="d">Typical student: <b>{typ:.0f}%</b>. This profile is '
                        + (f'<b>{abs(diff):.0f} points {arrow}</b>.' if arrow != "about the same as" else '<b>about the same</b>.') + '</div>',
                        unsafe_allow_html=True)
            data = pd.DataFrame({"Outcome": ["Dropout", "Enrolled", "Graduate"],
                                 "Probability (%)": [p["Dropout"] * 100, p["Enrolled"] * 100, p["Graduate"] * 100]})
            ch = alt.Chart(data).mark_bar(cornerRadiusEnd=4, size=26).encode(
                x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Outcome:N", sort=["Dropout", "Enrolled", "Graduate"], title=None),
                color=alt.Color("Outcome:N", legend=None,
                                scale=alt.Scale(domain=["Dropout", "Enrolled", "Graduate"], range=[RED, GREY, TEAL])))
            st.altair_chart(style_chart(ch, 150), width="stretch")
    st.markdown('<div class="note">All other details are held at the typical student (most common category or median).</div>',
                unsafe_allow_html=True)


def page_profiles():
    page_header("Cohort profiles", "Students grouped by similarity (K-means, k = 5). The outcome was not used to build the groups, "
                                   "only to describe them afterwards.")
    stats, n_comp = cluster_profiles()
    overall = (load_df()["Target"] == "Dropout").mean() * 100
    top = stats.iloc[0]
    share_all = top["Students"] * top["Dropout %"] / 100 / (load_df()["Target"] == "Dropout").sum() * 100
    kpi_row([
        ("Highest-risk profile", f"{top['Dropout %']:.0f}%", f"dropout: {top['Profile']}", RED),
        ("Size of that profile", f"{int(top['Students']):,}", f"{top['Students'] / stats['Students'].sum() * 100:.0f}% of students", NAVY),
        ("Share of all dropouts", f"{share_all:.0f}%", "in this one profile", BLUE),
        ("Overall dropout rate", f"{overall:.0f}%", "all students", TEAL)])

    cols = st.columns(len(stats))
    for col, (_, r) in zip(cols, stats.iterrows()):
        small = r["Students"] < 0.03 * stats["Students"].sum()
        colour = GREY if small else (RED if r["Dropout %"] >= 50 else NAVY)
        col.markdown(f'<div class="card" style="opacity:{0.6 if small else 1}"><div class="n">{r["Profile"]}</div>'
                     f'<div class="p" style="color:{colour}">{r["Dropout %"]:.0f}%</div>'
                     f'<div class="d">dropout rate<br>{int(r["Students"]):,} students<br>average age {r["Average age"]:.0f}, '
                     f'{r["Approved units (1st sem)"]:.1f} units approved</div></div>', unsafe_allow_html=True)
    st.write("")

    chart_df = stats.copy()
    chart_df["Highlight"] = np.where(chart_df["Dropout %"] == chart_df["Dropout %"].max(), "Highest risk", "Other")
    bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, size=24).encode(
        x=alt.X("Dropout %:Q", scale=alt.Scale(domain=[0, 100]), title="Dropout rate (%)"),
        y=alt.Y("Profile:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("Highlight:N", legend=None, scale=alt.Scale(domain=["Highest risk", "Other"], range=[RED, BLUE])))
    rule = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(color="#111827", strokeDash=[5, 4]).encode(x="x:Q")
    st.altair_chart(style_chart(bars + rule, 260), width="stretch")
    st.caption("Dashed line: overall dropout rate.")

    st.dataframe(stats.round(1), width="stretch", hide_index=True)
    st.download_button("Download profile table (CSV)", stats.round(2).to_csv(index=False).encode("utf-8"),
                       "cohort_profiles.csv", "text/csv")
    st.markdown(f'<div class="note">Features: 18 columns, standardised, reduced with PCA to {n_comp} components. The silhouette '
                'score is low (about 0.16), so the groups overlap: these are descriptive profiles, not sharply separated groups. '
                'Profile names are derived from each group\'s averages. Associations, not causes.</div>', unsafe_allow_html=True)

    # ---- evaluation (notebook 05, steps 4 and 5)
    st.markdown('<div class="ptitle" style="font-size:18px;margin-top:22px">How reliable are these groups?</div>'
                '<div class="psub">Two checks from notebook 05: do a different method and different random starts find the same groups?</div>',
                unsafe_allow_html=True)
    try:
        ev = cluster_evaluation()
    except CacheMissing as e:
        need_cache(str(e))
        return
    sil, stab, high, cross = ev["sil"], ev["stab"], ev["high"], ev["cross"]
    t1, t2 = st.tabs(["K-means vs Ward hierarchical", "Stability across 10 seeds"])

    with t1:
        s5 = sil[sil["k"] == 5].iloc[0]
        kpi_row([
            ("Silhouette at k = 5", f"{s5['Ward']:.3f}", f"Ward (K-means: {s5['K-means']:.3f})", BLUE),
            ("Agreement (ARI)", f"{ev['ari_hc']:.2f}", "K-means vs Ward, k = 5. 1 = identical", RED),
            ("Best silhouette", f"k = {int(sil.loc[sil['Ward'].idxmax(), 'k'])}", "Ward; K-means peaks at "
             f"k = {int(sil.loc[sil['K-means'].idxmax(), 'k'])}", NAVY)])
        long_s = sil.melt("k", var_name="Method", value_name="Silhouette")
        ch = alt.Chart(long_s).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("k:O", title="Number of clusters (k)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Silhouette:Q", scale=alt.Scale(domain=[0, 0.4])),
            color=alt.Color("Method:N", scale=alt.Scale(domain=["K-means", "Ward"], range=[NAVY, TEAL]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Method", "k", alt.Tooltip("Silhouette:Q", format=".3f")])
        st.altair_chart(style_chart(ch, 260), width="stretch")
        st.markdown("**Where do the K-means profiles go in the Ward clustering?** (number of students)")
        st.dataframe(cross, width="stretch")
        st.markdown('<div class="note">Both methods find the distinctive small groups: the 51 students with special educational '
                    'needs stay together, and most heavy-load students stay together. The large middle groups are split '
                    'differently, which fits the weak overall structure. Ward has the higher silhouette at k = 5, but the groups '
                    'still overlap.</div>', unsafe_allow_html=True)

    with t2:
        close = int((stab["ARI vs seed 42"] >= 0.8).sum())
        kpi_row([
            ("Seeds matching seed 42", f"{close} of {len(stab)}", "ARI of 0.8 or higher", TEAL),
            ("Mean ARI", f"{stab['ARI vs seed 42'].mean():.2f}", f"lowest {stab['ARI vs seed 42'].min():.2f}", BLUE),
            ("High-risk group size", f"{int(high['Students'].min())} to {int(high['Students'].max())}",
             f"dropout {high['Dropout %'].min():.0f}% to {high['Dropout %'].max():.0f}% in every seed", RED)])
        bar = alt.Chart(stab).mark_bar(cornerRadiusEnd=4, size=22).encode(
            x=alt.X("Seed:O", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("ARI vs seed 42:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(alt.datum["ARI vs seed 42"] >= 0.8, alt.value(TEAL), alt.value(GREY)),
            tooltip=["Seed", alt.Tooltip("ARI vs seed 42:Q", format=".3f"), alt.Tooltip("Silhouette:Q", format=".3f")])
        st.altair_chart(style_chart(bar, 240), width="stretch")
        st.caption("Agreement of each rerun with the seed-42 clusters. Teal: almost the same clusters (ARI 0.8 or higher).")
        a, b = st.columns(2)
        with a:
            st.markdown("**All seeds**")
            st.dataframe(stab.round(3), width="stretch", hide_index=True)
        with b:
            st.markdown("**The high-risk group in every seed** (cluster with the fewest approved units)")
            st.dataframe(high.round(2), width="stretch", hide_index=True)
        st.markdown('<div class="note">The boundaries of the large groups can shift from seed to seed, so profiles are tendencies, '
                    'not fixed segments. The group of students who pass almost nothing in the first semester is found in every '
                    'seed with about the same size and the same very high dropout rate.</div>', unsafe_allow_html=True)



def page_rules():
    page_header("Dropout rules", "Association rules of the form IF A and B THEN Dropout, mined with Apriori.")
    c1, c2 = st.columns(2)
    min_sup = c1.slider("Minimum support", 0.03, 0.15, 0.05, step=0.01)
    min_conf = c2.slider("Minimum confidence", 0.40, 0.80, 0.50, step=0.05)
    rules, n_items = mine_rules(min_sup, min_conf)
    if not len(rules):
        st.info("No rules at these settings. Lower the confidence or support.")
        return
    kpi_row([
        ("Distinct rules", f"{len(rules):,}", f"from {n_items:,} frequent itemsets", NAVY),
        ("Strongest lift", f"{rules['lift'].max():.2f}", "times the base dropout rate", RED),
        ("Highest confidence", f"{rules['confidence'].max() * 100:.0f}%", "of matching students dropped out", TEAL),
        ("Rules shown", f"{min(len(rules), 15)}", "top rules by lift", BLUE)])

    left, right = st.columns([3, 2])
    with left:
        show = pd.DataFrame({
            "Rule: if the student has ... then Dropout": rules["IF (antecedent)"],
            "Support (%)": rules["support"] * 100,
            "Confidence (%)": rules["confidence"] * 100,
            "Lift": rules["lift"]}).head(15)
        st.dataframe(show, width="stretch", hide_index=True, height=520, column_config={
            "Support (%)": st.column_config.NumberColumn(format="%.1f"),
            "Confidence (%)": st.column_config.NumberColumn(format="%.1f"),
            "Lift": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download all rules (CSV)", rules.to_csv(index=False).encode("utf-8"), "dropout_rules.csv", "text/csv")
    with right:
        sc = alt.Chart(rules.assign(**{"Support (%)": rules["support"] * 100, "Confidence (%)": rules["confidence"] * 100})).mark_circle(
            size=70, opacity=0.75).encode(
            x=alt.X("Support (%):Q", title="Support (%)"), y=alt.Y("Confidence (%):Q", scale=alt.Scale(zero=False)),
            color=alt.Color("lift:Q", title="Lift", scale=alt.Scale(scheme="blues")),
            tooltip=["IF (antecedent)", "support", "confidence", "lift"])
        st.altair_chart(style_chart(sc, 400), width="stretch")
        st.caption("Each dot is a rule. Further up and to the right is stronger and more common.")
    st.markdown('<div class="note"><b>Support:</b> share of all students who have the conditions and dropped out. '
                '<b>Confidence:</b> among students with the conditions, the share who dropped out. '
                '<b>Lift:</b> confidence divided by the overall dropout rate (about 32%); above 1 means more than chance. '
                'Rules with identical numbers are merged. Rules show association, not cause.</div>', unsafe_allow_html=True)


def page_results():
    page_header("Model results", "Classification models compared on admission data alone and with first-semester results "
                                 "(stratified 5-fold cross-validation, macro-F1).")
    get_tuning()          # tuned results (files, cache, or computed once with a spinner)
    info = final_model_info()
    if info is not None:
        kpi_row([
            ("Final model", info["Model"], "tuned, chosen by cross-validation", NAVY),
            ("Test macro-F1", f"{info['Test Macro-F1']:.2f}", f"accuracy {info['Test Accuracy']:.2f}", BLUE),
            ("Baseline macro-F1", "0.22", "always predict Graduate", GREY),
            ("Dropout precision / recall", f"{info['Dropout Precision']:.2f} / {info['Dropout Recall']:.2f}",
             f"{info['Model']} on the test set", RED)])
    else:
        kpi_row([
            ("Best model", "SVM", "admission + 1st semester", NAVY),
            ("Test macro-F1", "0.68", "accuracy 0.72", BLUE),
            ("Baseline macro-F1", "0.22", "always predict Graduate", GREY),
            ("Dropout precision / recall", "0.83 / 0.63", "SVM on the test set", RED)])

    res = pd.DataFrame({
        "Model": ["Decision Tree", "Naive Bayes", "Random Forest", "SVM"],
        "Admission only": [0.488, 0.212, 0.507, 0.574],
        "Admission + 1st semester": [0.575, 0.215, 0.623, 0.674]})
    long = res.melt("Model", var_name="Feature set", value_name="Macro-F1")
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Model:N", title=None, sort=list(res["Model"]), axis=alt.Axis(labelAngle=0)),
        xOffset="Feature set:N",
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 0.8])),
        color=alt.Color("Feature set:N", legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=["Admission only", "Admission + 1st semester"], range=[LIGHT, NAVY])))
    labels = alt.Chart(long).mark_text(dy=-6, fontSize=11, color=P["text2"]).encode(
        x=alt.X("Model:N", sort=list(res["Model"])), xOffset="Feature set:N",
        y=alt.Y("Macro-F1:Q", title=None), text=alt.Text("Macro-F1:Q", format=".2f"))
    base = alt.Chart(pd.DataFrame({"y": [0.222]})).mark_rule(color=RED, strokeDash=[5, 4]).encode(y=alt.Y("y:Q", title=None))
    st.altair_chart(style_chart(bars + labels + base, 340), width="stretch")
    st.caption("Dashed red line: majority-class baseline (0.222).")

    st.dataframe(res, width="stretch", hide_index=True)
    st.caption("Default settings, as in notebook 06.")

    tuned_out = get_tuning()
    tuned = tuned_out["cv"] if tuned_out is not None else None
    if tuned_out is None:
        st.warning("The tuned results could not be computed on this server (it may be too small). Create them once on Colab with "
                   "`precompute_cache.ipynb` (or notebook 07) and upload the files to `results/cache/` (or `results/`). "
                   "The page below then shows them straight away.")
    if tuned is not None:
        st.markdown('<div class="section">Tuning and overfitting control</div>', unsafe_allow_html=True)
        d, t = tuned[tuned["Variant"] == "Default"].set_index("Model"), tuned[tuned["Variant"] == "Tuned"].set_index("Model")
        ms = [m for m in ["Decision Tree", "Naive Bayes", "Random Forest", "SVM"] if m in d.index and m in t.index]
        tab = pd.DataFrame({"Model": ms,
                            "CV macro-F1, default": d.loc[ms, "CV Macro-F1"].values, "CV macro-F1, tuned": t.loc[ms, "CV Macro-F1"].values,
                            "Train - CV gap, default": d.loc[ms, "Gap"].values, "Train - CV gap, tuned": t.loc[ms, "Gap"].values,
                            "Test macro-F1, default": d.loc[ms, "Test Macro-F1"].values, "Test macro-F1, tuned": t.loc[ms, "Test Macro-F1"].values})
        st.dataframe(tab, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tab.columns if c != "Model"})
        st.markdown('<div class="note"><b>Protocol:</b> every setting was chosen with stratified cross-validation (3-fold in the dashboard run, 5-fold in notebook 07) on the training '
                    'students only. The test set was used once, at the end, and never to choose a setting. The final model is the one with '
                    'the best cross-validated score.</div>', unsafe_allow_html=True)
        if "Best params" in t.columns:
            with st.expander("Settings chosen by cross-validation"):
                st.dataframe(t.reset_index()[["Model", "Best params"]], width="stretch", hide_index=True)

    st.markdown('<div class="ptitle" style="font-size:18px;margin-top:22px">Learning curves</div>'
                '<div class="psub">How each model\'s score changes as it sees more training students. '
                'This is the classical-model version of a loss curve: the gap between the train and validation lines shows overfitting.</div>',
                unsafe_allow_html=True)
    lc = learning_curves()
    if lc is None:
        need_cache("the learning curves and tuned models")
        return
    for col in ("Train std", "Validation std"):
        if col not in lc:
            lc[col] = 0.0
    master = ["Decision Tree", "Decision Tree (depth 6)", "Decision Tree (tuned)", "Naive Bayes", "Naive Bayes (tuned)",
              "Random Forest", "Random Forest (depth 8)", "Random Forest (tuned)", "SVM", "SVM (tuned)"]
    colours = {"Decision Tree": BLUE, "Decision Tree (depth 6)": "#8FC1E8", "Decision Tree (tuned)": "#8FC1E8",
               "Naive Bayes": GREY, "Naive Bayes (tuned)": "#BAC3D1", "Random Forest": TEAL, "Random Forest (depth 8)": "#7CCFC4",
               "Random Forest (tuned)": "#7CCFC4", "SVM": NAVY, "SVM (tuned)": "#5C7FA8"}
    order = [m for m in master if m in set(lc["Model"])]
    palette = [colours[m] for m in order]
    baseline = 0.222

    # did the models learn? one row per model, at the largest and smallest training size
    ordered = lc.sort_values("Training students")
    last = ordered.groupby("Model").tail(1).set_index("Model").loc[order]
    first = ordered.groupby("Model").head(1).set_index("Model").loc[order]

    def reading(r):
        if r["Validation"] < baseline + 0.05:
            return "Stays at the baseline: learns almost nothing"
        if r["Train"] - r["Validation"] > 0.2:
            return "Overfits: memorises the training students"
        return "Balanced: train and validation are close"

    summary = pd.DataFrame({
        "Model": order,
        "Train": last["Train"].values, "Validation": last["Validation"].values,
        "Gap (train - validation)": (last["Train"] - last["Validation"]).values,
        "Gain over baseline": (last["Validation"] - baseline).values,
        "Change from smallest to largest size": (last["Validation"] - first["Validation"]).values,
        "Reading": [reading(r) for _, r in last.iterrows()]})
    st.markdown("**Did the models learn?** (macro-F1 at the largest training size; the baseline of always predicting the biggest class is 0.222). "
                "The *depth* and *tuned* rows use limits chosen to stop the models from memorising the training students.")
    st.dataframe(summary, width="stretch", hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%+.3f" if c.startswith(("Gain", "Change")) else "%.3f")
        for c in summary.columns if c not in ("Model", "Reading")})

    st.markdown("**Validation score by model** (shaded band: one standard deviation across the 3 folds)")
    lc = lc.assign(low=lc["Validation"] - lc["Validation std"], high=lc["Validation"] + lc["Validation std"])
    color = alt.Color("Model:N", sort=order, scale=alt.Scale(domain=order, range=palette), legend=alt.Legend(orient="top", title=None))
    x = alt.X("Training students:Q", title="Number of training students")
    band = alt.Chart(lc).mark_area(opacity=0.14).encode(x=x, y=alt.Y("low:Q", scale=alt.Scale(domain=[0.1, 0.8])), y2="high:Q", color=color)
    line = alt.Chart(lc).mark_line(point=True, strokeWidth=2.5).encode(
        x=x, y=alt.Y("Validation:Q", title="Validation macro-F1", scale=alt.Scale(domain=[0.1, 0.8])), color=color,
        tooltip=["Model", "Training students", alt.Tooltip("Validation:Q", format=".3f"), alt.Tooltip("Validation std:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"y": [baseline]})).mark_rule(color=RED, strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart(style_chart(band + line + rule, 330), width="stretch")
    st.caption("Dashed red line: majority-class baseline (0.222). The y-axis is zoomed to 0.1 to 0.8 so the differences are visible.")

    st.markdown("**Train versus validation, per model**")
    long = lc.melt(["Model", "Training students"], value_vars=["Train", "Validation"], var_name="Score", value_name="Macro-F1")
    f = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("Training students:Q", title="Training students"),
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1.05])),
        color=alt.Color("Score:N", scale=alt.Scale(domain=["Train", "Validation"], range=[RED, NAVY]),
                        legend=alt.Legend(orient="top", title=None))
    ).properties(width=190 if len(order) > 6 else 230, height=190).facet(
        facet=alt.Facet("Model:N", sort=order, title=None), columns=4 if len(order) > 6 else 3)
    f = f.configure_axis(labelColor=P["muted"], titleColor=P["muted"], gridColor=P["grid"], domainColor=P["line"]) \
         .configure_view(strokeWidth=0).configure_legend(labelColor=P["muted"]).configure(background=P["bg"])
    st.altair_chart(f, width="content")
    nb_curve_note = ("With default settings Naive Bayes stays at the baseline, most likely because its tiny default smoothing and its "
                     "assumptions do not suit these mostly categorical features; the tuned version recovers. "
                     if "Naive Bayes (tuned)" in set(lc["Model"]) else
                     "Naive Bayes stays at the baseline, most likely because its assumptions do not fit these mostly categorical features. ")
    st.markdown('<div class="note"><b>How to read it:</b> the models did learn. SVM and Random Forest score about three times the baseline. '
                'An unrestricted Decision Tree or Random Forest reaches 1.0 on the training students because it memorises them, so its '
                'validation score is much lower (overfitting). Limiting the depth, or tuning the settings by cross-validation, takes the train line down towards the validation line and '
                'narrows the gap, which shows overfitting being controlled. The validation score is the honest measure, and all results '
                'reported in this dashboard are validation or test scores. A flat validation line means more students would add little, '
                'so better features are needed. ' + nb_curve_note +
                'SVM has the smallest gap without any limit. '
                'Computed on the 80% training split with 3-fold cross-validation; forests use 100 trees here.</div>',
                unsafe_allow_html=True)
    st.write("")
    nb_extra = "With default settings Naive Bayes stays near the baseline. "
    if tuned is not None and "Naive Bayes" in tuned["Model"].values:
        _nb = tuned[tuned["Model"] == "Naive Bayes"].set_index("Variant")["CV Macro-F1"]
        if {"Default", "Tuned"} <= set(_nb.index):
            nb_extra = (f"With default settings Naive Bayes stays near the baseline ({_nb['Default']:.2f}); tuning its smoothing "
                        f"parameter lifts it to {_nb['Tuned']:.2f}. ")
    st.markdown('<div class="note">With default settings, first-semester results lift the Decision Tree, Random Forest and SVM by about '
                '0.09 to 0.12 macro-F1 (table above). ' + nb_extra +
                'The Enrolled class is the hardest to separate. '
                'The dashboard uses a Random Forest because it gives probabilities directly and has the higher Dropout recall.</div>',
                unsafe_allow_html=True)


def goto(page):
    st.session_state["nav"] = page


def page_overview():
    df = load_df()
    n = len(df)
    drop_n = int((df["Target"] == "Dropout").sum())
    stats, _ = cluster_profiles()
    top = stats.iloc[0]
    share = top["Students"] * top["Dropout %"] / 100 / drop_n * 100
    rules, _ = mine_rules(0.05, 0.50)

    info = final_model_info()
    st.markdown('<div class="statement"><div class="k">Overview</div><h2>Which first-year students need support, and when?</h2>'
                '<p>Many first-year students leave university before they graduate. An advisor can only help if the risk is '
                'visible early. This dashboard combines three analyses of one student dataset (association rules, student '
                'profiles and prediction models) into a single decision-support tool.</p></div>', unsafe_allow_html=True)
    kpi_row([
        ("Students analysed", f"{n:,}", "first-year cohort", NAVY),
        ("Dropout rate", f"{drop_n / n * 100:.0f}%", f"{drop_n:,} students dropped out", RED),
        ("Highest-risk profile", f"{top['Dropout %']:.0f}%", f"dropout. {top['Students'] / n * 100:.0f}% of students, {share:.0f}% of all dropouts", TEAL),
        ("Best model", info["Model"] if info is not None else "SVM",
         f"macro-F1 {info['Test Macro-F1']:.2f} on the held-out test set" if info is not None else "macro-F1 0.68 on the held-out test set", BLUE)])

    st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
    others = stats.iloc[1:]
    if len(rules):
        r0 = rules.iloc[0]
        rule_text = (f"IF {r0['IF (antecedent)']} THEN Dropout. {r0['confidence'] * 100:.0f}% of matching students dropped out "
                     f"(lift {r0['lift']:.2f}).")
    else:
        rule_text = "No rule passes the default thresholds."
    cards = [
        ("Timing", "First-semester results are the biggest signal",
         "Adding first-semester results lifts the best model's macro-F1 from 0.57 to 0.67 in cross-validation. "
         "Admission data alone is not enough to predict dropout well."),
        ("Profiles", "One clearly high-risk group",
         f"{top['Profile']}: {int(top['Students']):,} students with {top['Dropout %']:.0f}% dropout. "
         f"The other groups range from {others['Dropout %'].min():.0f}% to {others['Dropout %'].max():.0f}%."),
        ("Rules", "The strongest dropout rule", rule_text),
        ("Limits", "Decision support, not a verdict",
         "Student groups overlap (silhouette about 0.16), the Enrolled class is the hardest to predict, and rules "
         "describe association, not cause.")]
    for col, (t, h, b) in zip(st.columns(4), cards):
        col.markdown(f'<div class="finding"><div class="t">{t}</div><div class="h">{h}</div><div class="b">{b}</div></div>',
                     unsafe_allow_html=True)

    st.markdown('<div class="section">How the analysis fits together</div>', unsafe_allow_html=True)
    steps = [("Data", "UCI student dropout data: 4,424 students, 36 features, three outcomes.", "About"),
             ("Rules", "Apriori finds IF ... THEN Dropout patterns in simple student facts.", "Dropout rules"),
             ("Profiles", "K-means groups similar students; Ward and ten seeds test the groups.", "Cohort profiles"),
             ("Prediction", "Four classifiers compared; first-semester results tested against admission only.", "Model results"),
             ("Dashboard", "Ranked at-risk list and what-if tool for advisors.", "At-risk students")]
    for k, (col, (name, desc, target)) in enumerate(zip(st.columns(len(steps)), steps), start=1):
        with col:
            st.markdown(f'<div class="step"><div class="num">{k}</div><div class="st">{name}</div><div class="sd">{desc}</div></div>',
                        unsafe_allow_html=True)
            st.button(f"Open {target}", key=f"go_{k}", on_click=goto, args=(target,), width="stretch")

    st.markdown('<div class="section">About the data</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown('Students enrolled in Portuguese higher-education programmes. Each record has admission details, '
                    'family background, first- and second-semester results and the final outcome (Dropout, Enrolled or Graduate). '
                    'Second-semester results are not used for prediction because they arrive too late for an early warning.')
        st.markdown("Source: UCI Machine Learning Repository, *Predict Students' Dropout and Academic Success* (CC BY 4.0). "
                    "Realinho, Machado, Baptista and Martins (2022), *Data* 7(11), 146.")
    with right:
        mix = df["Target"].value_counts().rename_axis("Outcome").reset_index(name="Students")
        ch = alt.Chart(mix).mark_bar(cornerRadiusEnd=4, size=22).encode(
            x=alt.X("Students:Q"), y=alt.Y("Outcome:N", sort=["Graduate", "Dropout", "Enrolled"], title=None),
            color=alt.Color("Outcome:N", legend=None, scale=alt.Scale(domain=["Dropout", "Enrolled", "Graduate"], range=[RED, GREY, TEAL])),
            tooltip=["Outcome", "Students"])
        st.altair_chart(style_chart(ch, 150), width="stretch")


def page_about():
    page_header("About this project", "Data, methods, limits and the team behind the dashboard.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown('<div class="section" style="margin-top:4px">Data</div>', unsafe_allow_html=True)
        st.markdown("UCI *Predict Students' Dropout and Academic Success* (dataset id 697): 4,424 students, 36 features and three "
                    "outcomes. Licence CC BY 4.0. Realinho, V., Machado, J., Baptista, L., Martins, M. V. (2022). *Data*, 7(11), 146. "
                    "https://doi.org/10.3390/data7110146")
        st.markdown('<div class="section">Methods</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Step": ["Loading, quality and exploration", "Transformations", "Association rules", "Clustering", "Classification"],
            "What we did": ["Loaded the data, checked quality, explored distributions",
                            "Prepared features for the later steps",
                            "Apriori rules of the form IF ... THEN Dropout (lift of at least 1.2)",
                            "K-means (k = 5) on PCA components; compared with Ward and tested over ten seeds",
                            "Decision Tree, Naive Bayes, Random Forest, SVM; stratified 5-fold CV, macro-F1, separate test set"],
            "Notebook": ["01, 02", "03", "04", "05", "06"]}), width="stretch", hide_index=True)
    with right:
        st.markdown('<div class="section" style="margin-top:4px">Team</div>', unsafe_allow_html=True)
        st.markdown("**Areeba Zahra**: classification (notebook 06)  \n**Qudsia Batool**: clustering (notebook 05)  \n"
                    "**Madeeha Noor**: association rules (notebook 04) and this dashboard")
        st.markdown('<div class="section">Using it responsibly</div>', unsafe_allow_html=True)
        st.markdown("- Risk scores support an advisor's judgment. They are never an automatic decision.\n"
                    "- Rules and profiles show association, not cause.\n"
                    "- Predictions use first-semester results, so they are available after the first semester, not at admission.\n"
                    "- The Enrolled class is hard to separate, and student groups overlap.\n"
                    "- Flags are based on a model trained on past students and can be wrong for an individual.")
        st.markdown("[Code and notebooks on GitHub](https://github.com/madeeha-noor/Student-Success-Early-Warning)")


def precompute():
    """python app.py --precompute : compute the slow results once and save them in results/cache/ (commit that folder)."""
    import shutil
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    for label, fn in [("model tuning and learning curves", get_tuning), ("student risk scores", scored_students),
                      ("clustering evaluation", cluster_evaluation)]:
        print(f"Computing {label} ...", flush=True)
        fn()
    print("Done. Files in", CACHE_DIR, ":", sorted(p.name for p in CACHE_DIR.glob("*")))


if __name__ == "__main__" and "--precompute" in sys.argv:
    precompute()
    sys.exit(0)


# ================================================================ layout
PAGES = {"Overview": page_overview, "At-risk students": page_risk_list, "What-if analysis": page_what_if, "Cohort profiles": page_profiles,
         "Dropout rules": page_rules, "Model results": page_results, "About": page_about}
NAV = list(PAGES)
st.session_state.setdefault("nav", NAV[0])
choice = st.segmented_control("Navigate", NAV, key="nav", label_visibility="collapsed") or NAV[0]
st.sidebar.markdown('<div style="font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600">'
                    'About</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div style="font-size:13px;color:var(--text2);line-height:1.65;margin-top:6px"><b style="color:var(--ink)">Group 03</b><br>'
                    'Areeba Zahra \u00b7 Madeeha Noor \u00b7 Qudsia Batool<br><br>'
                    'Data: UCI Predict Students\' Dropout and Academic Success (CC BY 4.0).<br><br>'
                    'Decision support for advisors, never an automatic decision.</div>', unsafe_allow_html=True)
PAGES[choice]()
st.markdown(
    '<div class="footer"><div class="cols">'
    '<div><div class="h">Student Success Early-Warning</div>An advisor decision-support platform that combines association rules, '
    'student profiles and prediction models to identify first-year students at risk of dropping out, early enough to help.</div>'
    '<div><div class="h">Data and methods</div>UCI Predict Students\' Dropout and Academic Success (CC BY 4.0).<br>'
    'Apriori rules, K-means profiles, Decision Tree, Naive Bayes, Random Forest, SVM.<br>'
    '<a href="https://github.com/madeeha-noor/Student-Success-Early-Warning" target="_blank">Code and notebooks on GitHub</a></div>'
    '<div><div class="h">Responsible use</div>Risk scores support an advisor\'s judgment and are never an automatic decision. '
    'Rules and profiles show association, not cause.</div></div>'
    '<div class="base">DS-311 Data Mining, Fall 2026 &nbsp;\u00b7&nbsp; Group 03 &nbsp;\u00b7&nbsp; NUST &nbsp;\u00b7&nbsp; '
    'Areeba Zahra, Madeeha Noor, Qudsia Batool</div></div>', unsafe_allow_html=True)
