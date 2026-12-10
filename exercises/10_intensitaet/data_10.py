"""Synthetische Daten für Übung 10 – Intensitätsnormalisierung (keine echten Patientendaten, keine Downloads).

MRT-Intensitäten haben keine physikalische Einheit: Derselbe Kopf liefert an einem anderen Scanner (Gain,
Offset, Sequenz-Parameter, Spulen) andere Grauwerte. Dieses Modul simuliert genau das.

make_subject(site, seed, lesion=False, hotspot=False)
    -> (volume, mask)
       volume  float64 (40, 40, 12), „T1-artiges“ Kopf-Phantom:
               CSF (Ventrikel) ≈ 0,30 · GM (Rinde, äußere Schale) ≈ 0,60 · WM (Kern) ≈ 1,00 (relative Einheiten),
               danach scanner-spezifisch verzerrt: wert = gain · rel^gamma + offset, plus Rauschen.
               Hintergrund außerhalb des Kopfes: kleines positives Rauschen (|N(0, σ)|, wie Rician).
       mask    bool (40, 40, 12), Hirnmaske (True = Hirn).
       lesion=True   hyperintense „Läsion“ (≈ 1,8 × WM) mit zufälliger Größe in der weißen Substanz
       hotspot=True  wenige extrem helle Voxel innerhalb der Maske (Artefakt, z. B. Gefäß/Fett, ≈ 8 × WM)

SITES  – Scanner-Parameter je Standort:
         "A": gain 800,  offset 50,  gamma 1,0   (linear)
         "B": gain 1500, offset 0,   gamma 1,0   (linear, nur doppelt so hell)
         "C": gain 400,  offset 120, gamma 1,6   (NICHT linear – z. B. andere Sequenz)

make_cohort(n_per_site=6, seed=42)
    -> Liste von dicts {"id": "A01", "site": "A", "volume": ..., "mask": ...}
       je Standort n_per_site Personen; jede dritte Person hat eine Läsion, Person 2 jedes Standorts einen Hotspot.

Q_LANDMARKS – Standard-Perzentile für Aufgabe 2/3: (1, 10, 25, 50, 75, 90, 99)
"""
import numpy as np

SHAPE = (40, 40, 12)
Q_LANDMARKS = (1, 10, 25, 50, 75, 90, 99)
SITES = {
    "A": {"gain": 800.0, "offset": 50.0, "gamma": 1.0},
    "B": {"gain": 1500.0, "offset": 0.0, "gamma": 1.0},
    "C": {"gain": 400.0, "offset": 120.0, "gamma": 1.6},
}
TISSUE = {"csf": 0.30, "gm": 0.60, "wm": 1.00}


def _grid():
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing="ij")
    # normierte Koordinaten: x, y in [-1, 1], z gestaucht (wenige dicke Schichten)
    x = (ii - (SHAPE[0] - 1) / 2) / (SHAPE[0] / 2)
    y = (jj - (SHAPE[1] - 1) / 2) / (SHAPE[1] / 2)
    z = (kk - (SHAPE[2] - 1) / 2) / (SHAPE[2] / 2)
    return x, y, z


def make_subject(site: str = "A", seed: int = 0, lesion: bool = False, hotspot: bool = False):
    """Ein synthetischer Kopf an Standort `site`. Gibt (volume, mask) zurück."""
    if site not in SITES:
        raise ValueError(f"unbekannter Standort {site!r}, erlaubt: {sorted(SITES)}")
    rng = np.random.default_rng(seed)
    x, y, z = _grid()
    # leichte Variation der Kopfgröße je Person
    s = rng.uniform(0.92, 1.05)
    r = np.sqrt((x / (0.80 * s)) ** 2 + (y / (0.90 * s)) ** 2 + (z / (1.10 * s)) ** 2)
    mask = r <= 1.0
    rel = np.zeros(SHAPE)
    rel[mask] = TISSUE["gm"]
    rel[r <= rng.uniform(0.62, 0.72)] = TISSUE["wm"]
    vent = ((x / 0.14) ** 2 + ((y - 0.05) / 0.30) ** 2 + (z / 0.7) ** 2) <= 1.0
    rel[vent & mask] = TISSUE["csf"]
    # biologische Streuung + Gewebe-Rauschen (relativ)
    rel[mask] *= rng.uniform(0.95, 1.05)
    rel[mask] += rng.normal(0, 0.04, int(mask.sum()))
    if lesion:
        c = np.array([rng.uniform(0.15, 0.30), rng.uniform(-0.25, 0.25), rng.uniform(-0.3, 0.3)])
        rad = rng.uniform(0.08, 0.16)
        les = ((x - c[0]) ** 2 + (y - c[1]) ** 2 + ((z - c[2]) / 2.5) ** 2) <= rad ** 2
        rel[les & mask] = 1.8 + rng.normal(0, 0.05, int((les & mask).sum()))
    if hotspot:
        idx = np.flatnonzero(mask)
        hot = rng.choice(idx, size=6, replace=False)
        rel.flat[hot] = 8.0
    rel = np.clip(rel, 0, None)
    p = SITES[site]
    vol = np.zeros(SHAPE)
    vol[mask] = p["gain"] * rel[mask] ** p["gamma"] + p["offset"]
    vol[mask] += rng.normal(0, 0.01 * p["gain"], int(mask.sum()))
    vol[~mask] = np.abs(rng.normal(0, 0.02 * p["gain"], int((~mask).sum())))
    return vol, mask


def make_cohort(n_per_site: int = 6, seed: int = 42):
    """Kohorte aus drei Standorten. Liste von dicts mit id, site, volume, mask."""
    cohort = []
    for si, site in enumerate(sorted(SITES)):
        for n in range(1, n_per_site + 1):
            vol, mask = make_subject(site, seed=seed * 1000 + si * 100 + n,
                                     lesion=(n % 3 == 0), hotspot=(n == 2))
            cohort.append({"id": f"{site}{n:02d}", "site": site, "volume": vol, "mask": mask})
    return cohort
