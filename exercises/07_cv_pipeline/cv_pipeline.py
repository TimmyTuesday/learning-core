"""Übung 07 – Musterlösung."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_07 import FEATURES


def build_pipeline(model: str = "logreg", C: float = 1.0, n_neighbors: int = 5) -> Pipeline:
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "knn":
        clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    else:
        raise ValueError(f"unbekanntes Modell: {model!r}")
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", clf),
    ])


def make_cv(kind: str, k: int = 5, seed: int = 42):
    if kind == "kfold":
        return KFold(n_splits=k, shuffle=True, random_state=seed)
    if kind == "stratified":
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    if kind == "group":
        return GroupKFold(n_splits=k)
    if kind == "stratified_group":
        return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    raise ValueError(f"unbekannter Split: {kind!r}")


def fold_report(df: pd.DataFrame, cv, target: str = "event", group: str = "patient_id") -> pd.DataFrame:
    y, g = df[target].to_numpy(), df[group].to_numpy()
    rows = []
    for train_idx, test_idx in cv.split(df, y, g):
        shared = np.intersect1d(g[train_idx], g[test_idx])
        rows.append({"n_test": len(test_idx),
                     "prevalence": y[test_idx].mean(),
                     "shared_patients": len(shared)})
    out = pd.DataFrame(rows)
    out.index.name = "fold"
    return out


def cv_auc(df: pd.DataFrame, pipeline: Pipeline, cv, features=FEATURES,
           target: str = "event", group: str = "patient_id") -> pd.Series:
    X, y, g = df[list(features)], df[target].to_numpy(), df[group].to_numpy()
    aucs = []
    for train_idx, test_idx in cv.split(X, y, g):
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        score = pipeline.predict_proba(X.iloc[test_idx])[:, 1]
        aucs.append(roc_auc_score(y[test_idx], score))
    a = np.array(aucs)
    return pd.Series({"mean": a.mean(), "sd": a.std(ddof=1), "min": a.min(), "max": a.max()})


def external_auc(pipeline: Pipeline, train: pd.DataFrame, test: pd.DataFrame,
                 features=FEATURES, target: str = "event") -> float:
    X = list(features)
    pipeline.fit(train[X], train[target])
    return float(roc_auc_score(test[target], pipeline.predict_proba(test[X])[:, 1]))
