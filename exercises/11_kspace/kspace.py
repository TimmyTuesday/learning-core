"""Übung 11 – fülle die sieben Funktionen aus. Tests: pytest exercises/11_kspace"""
import numpy as np  # noqa: F401


# ---------- Aufgabe 1: Bild <-> k-Space ----------
def to_kspace(image):
    # TODO: 2D-Fourier-Transformierte des Bildes, Nullfrequenz in der MITTE des Arrays
    #   - Normierung so, dass der Wert in der Mitte k[ny // 2, nx // 2] = Mittelwert des Bildes ist
    #   - Rückgabe: komplexes Array, gleiche Form wie image
    raise NotImplementedError


def to_image(kspace):
    # TODO: Umkehrung von to_kspace (zentrierter k-Space -> Bild)
    #   - Rückgabe: Betragsbild (float, >= 0), wie es der Scanner anzeigt
    #   - to_image(to_kspace(img)) muss für ein positives Bild wieder img ergeben – auch bei ungerader Größe
    raise NotImplementedError


# ---------- Aufgabe 2: Masken im k-Space ----------
def radial_mask(shape, radius):
    # TODO: bool-Array der Form shape; True, wo der Abstand zur k-Space-Mitte (ny // 2, nx // 2) <= radius ist
    #   (Abstand in Indexschritten, euklidisch)
    raise NotImplementedError


def apply_mask(image, mask):
    # TODO: Bild -> k-Space -> nur die Punkte mit mask == True behalten (Rest 0) -> zurück ins Bild
    #   - Rückgabe: Betragsbild, gleiche Form wie image
    raise NotImplementedError


# ---------- Aufgabe 3: Auflösung vs. Zero-Filling ----------
def crop_kspace(kspace, n):
    # TODO: den zentralen n × n-Ausschnitt des k-Space zurückgeben (= Messung mit kleinerer Matrix, gleiches FOV)
    #   - die Mitte des Ausschnitts (n // 2, n // 2) muss die Mitte des Originals sein
    #   - n größer als der k-Space -> ValueError
    raise NotImplementedError


def zero_fill(kspace, n):
    # TODO: k-Space mittig in ein n × n-Array aus Nullen einsetzen (Gegenstück zu crop_kspace)
    #   - n kleiner als der k-Space -> ValueError
    raise NotImplementedError


def edge_width(profile, pixel_mm):
    # TODO: Breite einer ansteigenden Kante (10 % -> 90 %) in mm
    #   - lo = erster Wert, hi = letzter Wert des Profils
    #   - erste Stelle, an der das Profil lo + 0.1·(hi − lo) erreicht, und erste Stelle für 0.9 – jeweils
    #     linear zwischen den zwei Nachbarpunkten interpoliert (Bruchteile eines Pixels zählen!)
    #   - Ergebnis: Abstand der beiden Stellen in Pixeln × pixel_mm
    raise NotImplementedError
