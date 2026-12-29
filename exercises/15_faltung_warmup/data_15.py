"""Synthetische Daten für Übung 15 – Faltung-Warm-up (keine Patientendaten, keine Downloads).

IMAGE        7 × 7 Pixel, von Hand nachrechenbar: links dunkel (0), rechts hell (2), ein heller Punkt (9) bei [5, 1]
KERNELS      dict mit 3×3-Kernels: "kante" (senkrechte Kanten), "mittelwert" (glätten), "punkt" (einzelne helle Pixel)
"""
import numpy as np

IMAGE = np.array(
    [
        [0, 0, 0, 0, 2, 2, 2],
        [0, 0, 0, 0, 2, 2, 2],
        [0, 0, 0, 0, 2, 2, 2],
        [0, 0, 0, 0, 2, 2, 2],
        [0, 0, 0, 0, 2, 2, 2],
        [0, 9, 0, 0, 2, 2, 2],
        [0, 0, 0, 0, 2, 2, 2],
    ],
    dtype=float,
)

KERNELS = {
    "kante": np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]),
    "mittelwert": np.full((3, 3), 1 / 9),
    "punkt": np.array([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]),
}
