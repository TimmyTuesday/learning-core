"""Musterlösung Übung 15 – Faltung-Warm-up."""
import math

import numpy as np


# ---------- Aufgabe 1: ein einziger Ausgabepixel ----------
def response_at(image, kernel, row, col):
    image, kernel = np.asarray(image), np.asarray(kernel)
    hr, hc = kernel.shape[0] // 2, kernel.shape[1] // 2        # halbe Kernelbreite
    # Ohne diese Prüfung würde ein negativer Startindex still vom anderen Bildrand zählen
    if row < hr or col < hc or row + hr >= image.shape[0] or col + hc >= image.shape[1]:
        raise ValueError("Der Kernel ragt an dieser Stelle über den Bildrand hinaus")
    patch = image[row - hr : row + hr + 1, col - hc : col + hc + 1]
    return float((patch * kernel).sum())


# ---------- Aufgabe 2: eine einzige Schicht ----------
def add_layer(rf, jump, k, s=1):
    return rf + (k - 1) * jump, jump * s                       # Feld wächst mit dem ALTEN jump


# ---------- Aufgabe 3: wie viel muss das Netz sehen? ----------
def rf_needed(structure_mm, pixel_mm, factor=2):
    return math.ceil(factor * structure_mm / pixel_mm)
