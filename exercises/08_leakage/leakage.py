"""Übung 08 – Musterlösung."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(k: int = 20) -> Pipeline:
    return Pipeline([
        ("select", SelectKBest(f_classif, k=k)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def selection_cv_auc(X, y, k: int = 20, leaky: bool = False, n_splits: int = 5, seed: int = 42) -> float:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if leaky:
        # FEHLER mit Absicht: Selektion sieht alle Zielwerte, auch die der späteren Test-Folds
        X_sel = SelectKBest(f_classif, k=k).fit_transform(X, y)
        pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
        scores = cross_val_score(pipe, X_sel, y, cv=cv, scoring="roc_auc")
    else:
        scores = cross_val_score(build_pipeline(k), X, y, cv=cv, scoring="roc_auc")
    return float(np.mean(scores))


def univariate_auc(df: pd.DataFrame, features, target: str = "event") -> pd.Series:
    out = {}
    for f in features:
        d = df[[f, target]].dropna()
        a = roc_auc_score(d[target], d[f])
        out[f] = max(a, 1 - a)
    return pd.Series(out, name="auc").sort_values(ascending=False)


def find_proxies(df: pd.DataFrame, features, target: str = "event", threshold: float = 0.9) -> list:
    s = univariate_auc(df, features, target)
    return list(s[s >= threshold].index)


def baseline_join(cohort: pd.DataFrame, labs: pd.DataFrame, direction: str = "backward",
                  tolerance_days: int = 30) -> pd.DataFrame:
    left = cohort.sort_values("index_date")
    right = labs.sort_values("lab_date")
    out = pd.merge_asof(left, right, left_on="index_date", right_on="lab_date", by="patient_id",
                        direction=direction, tolerance=pd.Timedelta(days=tolerance_days))
    return out.set_index(left.index).loc[cohort.index]


def n_future(joined: pd.DataFrame) -> int:
    return int((joined["lab_date"] > joined["index_date"]).sum())
