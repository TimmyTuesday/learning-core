"""Übung 10 – fülle die sechs Funktionen aus. Tests: pytest exercises/10_intensitaet"""
import numpy as np  # noqa: F401


# ---------- Aufgabe 1: Statistik in der Maske, z-Score, Perzentil-Clipping ----------
def brain_stats(volume, mask) -> dict:
    # TODO: dict mit genau diesen Schlüsseln, berechnet NUR aus den Voxeln mit mask == True
    #   "mean", "std" (Populations-SD, ddof=0), "p1", "p99" (Perzentile) – alle als float
    raise NotImplementedError


def zscore(volume, mask):
    # TODO: (wert − Mittelwert) / SD, Mittelwert und SD nur aus der Maske
    #   - Rückgabe: neues float-Array mit derselben Form wie volume
    #   - außerhalb der Maske: 0
    raise NotImplementedError


def clip_percentiles(volume, mask, low=1, high=99):
    # TODO: Voxel in der Maske auf [Perzentil low, Perzentil high] (aus der Maske) begrenzen
    #   - außerhalb der Maske: unverändert
    #   - volume selbst NICHT verändern (Kopie zurückgeben)
    raise NotImplementedError


# ---------- Aufgabe 2: Landmarken-Normalisierung (vereinfachtes Nyúl-Verfahren) ----------
def fit_landmarks(volumes, masks, q=(1, 10, 25, 50, 75, 90, 99)):
    # TODO: für jedes Bild die Perzentile q in seiner Maske berechnen,
    #   dann pro Perzentil über alle Bilder mitteln -> Array der Länge len(q) („Standard-Landmarken“)
    #   - leere Liste (oder ungleich lange Listen) -> ValueError
    raise NotImplementedError


def apply_landmarks(volume, mask, landmarks, q=(1, 10, 25, 50, 75, 90, 99)):
    # TODO: eigene Perzentile q des Bildes (in der Maske) stückweise linear auf `landmarks` abbilden
    #   - nur Voxel in der Maske; außerhalb: 0
    #   - neues Array, volume nicht verändern
    raise NotImplementedError


# ---------- Aufgabe 3: Normalisierung ohne Leakage ----------
def normalize_split(subjects, train_ids, q=(1, 10, 25, 50, 75, 90, 99)):
    # TODO: subjects = Liste von dicts mit "id", "volume", "mask" (wie make_cohort())
    #   - Landmarken NUR aus den Personen in train_ids lernen
    #   - danach ALLE Personen (Train und Test) mit diesen Landmarken normalisieren
    #   - Rückgabe: (landmarks, {id: normalisiertes Volumen})
    #   - train_ids leer oder mit unbekannter ID -> ValueError
    raise NotImplementedError
