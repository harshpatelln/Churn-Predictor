"""Generic churn training and segmentation, used by the 'Train on your own data' page."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

MAX_CATEGORIES = 30


def split_columns(df, target, drop_cols):
    """Return (numeric, categorical, ignored_notes) for the usable feature columns."""
    notes = []
    feats = [c for c in df.columns if c != target and c not in drop_cols]
    numeric, categorical = [], []
    binary_cols = [c for c in feats if c in ("HasCrCard", "IsActiveMember", "SeniorCitizen")]
    for c in binary_cols:
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            notes.append(f"Ignored '{c}' (constant or empty).")
        elif pd.api.types.is_numeric_dtype(s) or set(s.dropna().unique()) <= {0, 1}:
            numeric.append(c)
        elif set(s.dropna().unique()) <= {"Yes", "No"}:
            numeric.append(c)  # map to 0/1 below
            df = df.copy()
            df[c] = s.map({"Yes": 1, "No": 0})
        else:
            notes.append(f"Ignored '{c}' (unexpected values: "
                         f"{sorted(set(s.dropna().unique()))[:5]}).")
    for c in feats:
        if c in binary_cols:
            continue
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            notes.append(f"Ignored '{c}' (constant or empty).")
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
        elif s.nunique(dropna=True) <= MAX_CATEGORIES:
            categorical.append(c)
        else:
            notes.append(f"Ignored '{c}' (text with more than {MAX_CATEGORIES} "
                         "distinct values, likely an ID or free text).")
    return numeric, categorical, notes


def make_target(df, target, positive_value):
    return (df[target].astype(str) == str(positive_value)).astype(int)


def build_preprocessor(numeric, categorical):
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    parts = []
    if numeric:
        parts.append(("num", num, numeric))
    if categorical:
        parts.append(("cat", cat, categorical))
    return ColumnTransformer(parts)


def train_models(df, target, positive_value, drop_cols):
    numeric, categorical, notes = split_columns(df, target, drop_cols)
    if not numeric and not categorical:
        raise ValueError("No usable feature columns were found.")
    work = df.dropna(subset=[target]).copy()
    y = make_target(work, target, positive_value)
    if y.nunique() < 2:
        raise ValueError("The chosen churn value does not split the data into two classes.")
    X = work[numeric + categorical]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8,
                                                class_weight="balanced",
                                                random_state=42, n_jobs=-1),
    }
    pipes, rows = {}, []
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(numeric, categorical)),
                         ("clf", model)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)[:, 1]
        rows.append({"Model": name,
                     "Precision": precision_score(y_te, pred, zero_division=0),
                     "Recall": recall_score(y_te, pred, zero_division=0),
                     "F1": f1_score(y_te, pred, zero_division=0),
                     "ROC-AUC": roc_auc_score(y_te, proba)})
        pipes[name] = pipe
    results = pd.DataFrame(rows).round(3).sort_values("ROC-AUC", ascending=False)
    best = results.iloc[0]["Model"]

    rf = pipes["Random Forest"]
    names = [n.split("__", 1)[-1] for n in rf.named_steps["prep"].get_feature_names_out()]
    importance = (pd.DataFrame({"Feature": names,
                                "Importance": rf.named_steps["clf"].feature_importances_})
                  .sort_values("Importance", ascending=False))

    return {"pipes": pipes, "results": results, "best": best,
            "importance": importance, "numeric": numeric,
            "categorical": categorical, "notes": notes,
            "n_train": len(X_tr), "n_test": len(X_te),
            "churn_rate": float(y.mean())}


def score_all(df, out, target, positive_value):
    """Add predicted churn probability for every row (from the best model)."""
    feats = out["numeric"] + out["categorical"]
    scored = df.copy()
    scored["Churn_Prob"] = out["pipes"][out["best"]].predict_proba(df[feats])[:, 1]
    if target in scored.columns:
        scored["Actual_Churn"] = make_target(scored, target, positive_value)
    return scored


def segment(df, seg_cols, k):
    """K-means on chosen numeric columns. Returns df with Segment column."""
    X = SimpleImputer(strategy="median").fit_transform(df[seg_cols])
    X = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    out = df.copy()
    out["Segment"] = km.labels_
    return out


def k_scores(df, seg_cols, k_range=range(2, 9)):
    X = SimpleImputer(strategy="median").fit_transform(df[seg_cols])
    X = StandardScaler().fit_transform(X)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).round(3)
