"""Übung 07 – fülle die fünf Funktionen aus. Tests: pytest exercises/07_cv_pipeline"""
import numpy as np  # noqa: F401
import pandas as pd
from sklearn.pipeline import Pipeline

from data_07 import FEATURES


def build_pipeline(model: str = "logreg", C: float = 1.0, n_neighbors: int = 5) -> Pipeline:
    # TODO: Pipeline mit genau drei Schritten (Namen!): "impute" -> "scale" -> "model"
    #   - impute: fehlende Werte durch den Median ersetzen
    #   - scale:  standardisieren
    #   - model:  "logreg" -> logistische Regression mit C (max_iter=1000), "knn" -> k-Nächste-Nachbarn
    #   - anderes Modell -> ValueError
    raise NotImplementedError


def make_cv(kind: str, k: int = 5, seed: int = 42):
    # TODO: Splitter-Objekt zurückgeben:
    #   "kfold", "stratified", "group", "stratified_group"  (wo möglich: shuffle=True, random_state=seed)
    #   unbekannt -> ValueError
    raise NotImplementedError


def fold_report(df: pd.DataFrame, cv, target: str = "event", group: str = "patient_id") -> pd.DataFrame:
    # TODO: eine Zeile pro Fold mit den Spalten n_test, prevalence, shared_patients
    #   - shared_patients = Anzahl Personen, die im Test-Fold UND im Trainingsteil vorkommen
    #   - Tipp: cv.split(...) liefert (train_idx, test_idx); Gruppen nicht vergessen
    raise NotImplementedError


def cv_auc(df: pd.DataFrame, pipeline: Pipeline, cv, features=FEATURES,
           target: str = "event", group: str = "patient_id") -> pd.Series:
    # TODO: pro Fold die Pipeline auf dem Trainingsteil fitten, auf dem Test-Fold die AUC berechnen
    #   Rückgabe: Series mit genau mean, sd (ddof=1), min, max der Fold-AUCs
    raise NotImplementedError


def external_auc(pipeline: Pipeline, train: pd.DataFrame, test: pd.DataFrame,
                 features=FEATURES, target: str = "event") -> float:
    # TODO: auf train fitten, AUC auf test (neue Personen) als float zurückgeben
    raise NotImplementedError
