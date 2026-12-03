"""Synthetische Daten für Übung 08 – Data Leakage finden und beheben (keine echten Patientendaten).

make_noise()   – „Omics-artige“ Matrix: 60 Personen × 2000 Merkmale reines Rauschen, 20 Ereignisse.
                 Kein einziges Merkmal hat Signal: jede AUC deutlich über 0,5 ist ein Artefakt.

make_cohort()  – eine Zeile pro Person (n = 240), Ereignis „Nephrokalzinose in 2 Jahren“ (~30 %).
                 index_date      Tag der Vorhersage (Baseline-Visite)
                 age, fgf23_log, phosphate   echte Baseline-Prädiktoren (fgf23_log mit ~10 % fehlend)
                 pth                         ohne Signal
                 citrat_therapie 0/1  Kaliumcitrat-Therapie im Verlauf – wird meist erst NACH der Diagnose begonnen
                 sono_grad_m24   0–3  Echogenität der Markpyramiden im Ultraschall nach 24 Monaten
                 event           0/1
make_labs(cohort) – Phosphat-Abnahmen (long), vor UND nach dem index_date. Nach dem index_date fällt das Phosphat
                 bei Personen mit Ereignis weiter ab → spätere Werte „kennen“ schon den Verlauf.
"""
import numpy as np
import pandas as pd

BASELINE = ["age", "fgf23_log", "phosphate", "pth"]
ALL_COLUMNS = BASELINE + ["citrat_therapie", "sono_grad_m24"]


def make_noise(n: int = 60, p: int = 2000, n_events: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, p))
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_events, replace=False)] = 1
    return X, y


def make_cohort(n: int = 240, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    event = (rng.random(n) < 0.30).astype(int)
    df = pd.DataFrame({
        "patient_id": np.arange(8001, 8001 + n),
        "index_date": pd.Timestamp("2021-01-04")
        + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
        "age": rng.normal(40, 14, n).clip(18, 80).round(0),
        "fgf23_log": (np.log(70) + 0.6 * rng.normal(0, 1, n) + 0.55 * event).round(3),
        "phosphate": (0.85 + 0.15 * rng.normal(0, 1, n) - 0.08 * event).round(2),
        "pth": (55 + 15 * rng.normal(0, 1, n)).round(0),
    })
    df.loc[rng.random(n) < 0.10, "fgf23_log"] = np.nan
    # Zielvariablen-Proxys: entstehen erst NACH dem Vorhersagezeitpunkt
    df["citrat_therapie"] = np.where(event == 1, rng.random(n) < 0.92, rng.random(n) < 0.04).astype(int)
    df["sono_grad_m24"] = np.where(event == 1, rng.choice([1, 2, 3], n, p=[0.2, 0.45, 0.35]),
                                   rng.choice([0, 1], n, p=[0.93, 0.07]))
    df["event"] = event
    return df


def make_labs(cohort: pd.DataFrame, seed: int = 81) -> pd.DataFrame:
    """Phosphat-Abnahmen: je Person 3–8 Werte zwischen −120 und +120 Tagen um das index_date (unsortiert)."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid, idx, ph, ev in cohort[["patient_id", "index_date", "phosphate", "event"]].itertuples(index=False):
        for _ in range(rng.integers(3, 9)):
            off = int(rng.integers(-120, 121))
            val = ph + rng.normal(0, 0.06)
            if off > 0 and ev == 1:          # nach dem index_date: Verlauf bei Ereignis sichtbar (Phosphat fällt weiter)
                val -= 0.25
            rows.append((pid, idx + pd.Timedelta(days=off), round(val, 2)))
    labs = pd.DataFrame(rows, columns=["patient_id", "lab_date", "phosphate_lab"])
    return labs.sample(frac=1, random_state=seed).reset_index(drop=True)
