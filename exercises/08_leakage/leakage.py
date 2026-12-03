"""Übung 08 – fülle die sechs Funktionen aus. Tests: pytest exercises/08_leakage"""
import numpy as np  # noqa: F401
import pandas as pd
from sklearn.pipeline import Pipeline


# ---------- Aufgabe 1 ----------
def build_pipeline(k: int = 20) -> Pipeline:
    # TODO: Pipeline mit genau drei Schritten (Namen!): "select" -> "scale" -> "model"
    #   - select: die k Merkmale mit dem größten univariaten Zusammenhang zu y (ANOVA-F)
    #   - scale:  standardisieren
    #   - model:  logistische Regression (max_iter=1000)
    raise NotImplementedError


def selection_cv_auc(X, y, k: int = 20, leaky: bool = False, n_splits: int = 5, seed: int = 42) -> float:
    # TODO: mittlere AUC über die Test-Folds einer stratifizierten k-fold CV (shuffle=True, random_state=seed)
    #   - leaky=True:  ERST Merkmale auf ALLEN Daten auswählen, DANN cross-validieren (Scaler + Modell)
    #   - leaky=False: die ganze Pipeline aus build_pipeline(k) cross-validieren
    #   Rückgabe: float
    raise NotImplementedError


# ---------- Aufgabe 2 ----------
def univariate_auc(df: pd.DataFrame, features, target: str = "event") -> pd.Series:
    # TODO: pro Merkmal die AUC „Merkmal allein sagt target vorher“, Richtung egal -> max(AUC, 1 - AUC)
    #   - fehlende Werte: nur die Zeilen dieses Merkmals weglassen (nicht die ganze Tabelle)
    #   - Rückgabe: Series (Index = Merkmal, name="auc"), absteigend sortiert
    raise NotImplementedError


def find_proxies(df: pd.DataFrame, features, target: str = "event", threshold: float = 0.9) -> list:
    # TODO: Liste der Merkmale mit univariater AUC >= threshold, in absteigender Reihenfolge
    raise NotImplementedError


# ---------- Aufgabe 3 ----------
def baseline_join(cohort: pd.DataFrame, labs: pd.DataFrame, direction: str = "backward",
                  tolerance_days: int = 30) -> pd.DataFrame:
    # TODO: an jede Person (Zeile von cohort) EINE Abnahme aus labs hängen (pd.merge_asof)
    #   - gleiche Person, zeitlich nächste Abnahme in Richtung `direction` relativ zum index_date
    #   - höchstens tolerance_days Tage Abstand, sonst NaN/NaT (Zeile bleibt erhalten)
    #   - Ergebnis in der Zeilenreihenfolge von cohort, mit den Spalten lab_date und phosphate_lab
    raise NotImplementedError


def n_future(joined: pd.DataFrame) -> int:
    # TODO: Anzahl Zeilen, deren lab_date NACH dem index_date liegt
    raise NotImplementedError
