"""Synthetische Daten für Übung 13 – Faltung & rezeptives Feld (keine Patientendaten, keine Downloads).

SEED, N                    42, 64 (Bildgröße in Pixeln)
make_slice(row, col, ...)  glattes "Gewebe" (0,5) mit runder heller Läsion (1,0) um (row, col) + Rauschen
make_blob(row, col)        nur die Läsion auf Hintergrund 0, ohne Rauschen (für den Verschiebungstest)
KERNELS                    dict mit 3×3-Kernels: "sobel_x", "mittelwert", "laplace"
NET                        kleines CNN aus Lektion 16 als Liste von Schichten (dicts mit name, k, s, d)
SCANNERS                   DataFrame: dieselbe Untersuchung an vier Geräten
                           fov_mm = Field of View, n_akq = akquirierte Matrix, n_rekon = Matrix im gespeicherten Bild
LESION_MM                  Durchmesser der gesuchten Läsion in mm
"""
import numpy as np
import pandas as pd

SEED = 42
N = 64

KERNELS = {
    "sobel_x": np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]),
    "mittelwert": np.full((3, 3), 1 / 9),
    "laplace": np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]),
}

# k = Kernelgröße, s = Stride, d = Dilation. Für das rezeptive Feld zählt Pooling wie eine Faltung.
NET = [
    {"name": "conv1", "k": 3, "s": 1, "d": 1},
    {"name": "conv2", "k": 3, "s": 1, "d": 1},
    {"name": "pool1", "k": 2, "s": 2, "d": 1},
    {"name": "conv3", "k": 3, "s": 1, "d": 1},
    {"name": "pool2", "k": 2, "s": 2, "d": 1},
    {"name": "conv4", "k": 3, "s": 1, "d": 1},
]

LESION_MM = 8.0

SCANNERS = pd.DataFrame(
    {
        "geraet": ["A", "B", "C", "D"],
        "fov_mm": [230.0, 230.0, 230.0, 240.0],
        "n_akq": [256, 256, 128, 320],
        "n_rekon": [256, 512, 128, 320],      # B: gleiche Messung wie A, aber Zero-Filling auf 512
    }
)


def _disk(row, col, radius, n):
    r, c = np.mgrid[:n, :n]
    return (r - row) ** 2 + (c - col) ** 2 <= radius**2


def make_blob(row=32, col=32, radius=4, n=N):
    return _disk(row, col, radius, n).astype(float)


def make_slice(row=32, col=32, radius=4, noise=0.03, seed=SEED, n=N):
    rng = np.random.default_rng(seed)
    img = np.where(_disk(n // 2, n // 2, 26, n), 0.5, 0.0)
    img[_disk(row, col, radius, n)] = 1.0
    return img + rng.normal(0, noise, (n, n))
