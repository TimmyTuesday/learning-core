"""Synthetische Daten für Übung 16 – Training-Warm-up (keine Patientendaten, keine Downloads).

make_batches(seed=0)   Liste aus 4 Batches (x, y) mit je 8 Fällen: x = Läsionskontrast (z-Score), y = 0/1 als float
VAL_LOSS               Validierungs-Loss je Epoche (Index 0 = erste Epoche) für Aufgabe 3
"""
import numpy as np

VAL_LOSS = [0.69, 0.61, 0.55, 0.57, 0.56, 0.50, 0.48, 0.49, 0.52, 0.55, 0.60, 0.66]


def make_batches(seed=0, n_batches=4, batch_size=8):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(n_batches):
        y = rng.permutation(np.arange(batch_size) % 2).astype(float)
        x = rng.normal(2 * y - 1, 1.0)          # krank: Mittel +1, gesund: Mittel -1
        batches.append((x, y))
    return batches
