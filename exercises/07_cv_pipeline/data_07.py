"""Erzeugt eine synthetische Scan-Kohorte (keine echten Patientendaten).

make_scans() – eine Zeile pro **Scan**, mehrere Scans pro Person (Verlaufskontrollen):
- patient_id, visit           Person und Visite (1..scans_per_patient)
- age          [Jahre]        pro Person konstant
- fgf23_log    log(FGF23)     Signal-Feature (Personenwert + Messrauschen)
- phosphate    [mmol/l]       Signal-Feature (niedriger bei Ereignis)
- alp          [U/l]          ohne Signal, ca. 12 % fehlend (häufiger bei Älteren → MAR)
- f1 … f5                     Bildmerkmale ohne Signal (aber personentypisch!)
- event        0/1            Nephrokalzinose in 2 Jahren (rein synthetisch), pro Person konstant, ca. 30 %

`icc` = Anteil der Feature-Varianz, der zwischen Personen liegt. Hoher icc → Scans derselben Person sind
sich sehr ähnlich (genau das macht Scan-weise Splits gefährlich).

make_new_patients() – dieselbe Population, aber andere Personen: die „echte“ Generalisierung.
"""
import numpy as np
import pandas as pd

FEATURES = ["age", "fgf23_log", "phosphate", "alp", "f1", "f2", "f3", "f4", "f5"]


def make_scans(n_patients: int = 120, scans_per_patient: int = 4, icc: float = 0.85,
               seed: int = 7, first_id: int = 7001) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n, s = n_patients, scans_per_patient
    event_p = (rng.random(n) < 0.30).astype(int)
    age_p = rng.normal(45, 15, n).clip(18, 85).round(0)

    # Personen-Mittelwerte (standardisiert): zwei Features tragen Signal, der Rest ist reines „Personenprofil“
    k = 8  # fgf23_log, phosphate, alp, f1..f5
    person = rng.normal(0, 1, (n, k))
    person[:, 0] += 1.6 * event_p          # fgf23 höher bei Ereignis
    person[:, 1] -= 1.1 * event_p          # Phosphat niedriger bei Ereignis

    pid = np.repeat(np.arange(first_id, first_id + n), s)
    rows = np.repeat(np.arange(n), s)
    z = np.sqrt(icc) * person[rows] + np.sqrt(1 - icc) * rng.normal(0, 1, (n * s, k))

    df = pd.DataFrame({
        "patient_id": pid,
        "visit": np.tile(np.arange(1, s + 1), n),
        "age": age_p[rows],
        "fgf23_log": (np.log(60) + 0.75 * z[:, 0]).round(3),
        "phosphate": (0.9 + 0.15 * z[:, 1]).round(2),
        "alp": (180 + 45 * z[:, 2]).round(0),
    })
    for j in range(5):
        df[f"f{j + 1}"] = z[:, 3 + j].round(3)
    # MAR: ALP fehlt häufiger bei Älteren
    p_miss = 1 / (1 + np.exp(-(df["age"].to_numpy() - 60) / 8)) * 0.35
    df.loc[rng.random(n * s) < p_miss, "alp"] = np.nan
    df["event"] = event_p[rows]
    return df


def make_new_patients(n_patients: int = 400, seed: int = 99) -> pd.DataFrame:
    return make_scans(n_patients=n_patients, seed=seed, first_id=90001)
