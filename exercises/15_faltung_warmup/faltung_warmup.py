"""Übung 15 – drei kurze Funktionen. Tests: pytest exercises/15_faltung_warmup"""
import math  # noqa: F401

import numpy as np  # noqa: F401


# ---------- Aufgabe 1: ein einziger Ausgabepixel ----------
def response_at(image, kernel, row, col):
    # TODO: Ausschnitt um (row, col) in der Größe des Kernels * Kernel, alles aufsummiert, als float
    #   - Kernelgröße ist ungerade, (row, col) ist die Mitte des Ausschnitts
    #   - ragt der Ausschnitt über den Bildrand hinaus -> ValueError
    raise NotImplementedError


# ---------- Aufgabe 2: eine einzige Schicht ----------
def add_layer(rf, jump, k, s=1):
    # TODO: (rf, jump) NACH einer Schicht mit Kernelgröße k und Stride s
    #   - rf = rezeptives Feld, jump = Abstand benachbarter Neuronen, beide in Eingabepixeln
    #   - der Kernel verbindet k Nachbarn: Wie viele Abstände liegen dazwischen, und wie groß ist jeder?
    raise NotImplementedError


# ---------- Aufgabe 3: wie viel muss das Netz sehen? ----------
def rf_needed(structure_mm, pixel_mm, factor=2):
    # TODO: kleinstes rezeptives Feld in ganzen Pixeln, das factor * structure_mm überdeckt, als int
    raise NotImplementedError
