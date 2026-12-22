"""Übung 13 – fülle die vier Funktionen aus. Tests: pytest exercises/13_faltung

Konventionen wie in PyTorch (nn.Conv2d): "Faltung" = Kreuzkorrelation, der Kernel wird NICHT gespiegelt.
Padding p heißt: p Nullen an allen vier Rändern. Alles nur mit numpy und pandas.
"""
import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401


# ---------- Aufgabe 1: Faltung ----------
def out_size(n, k, stride=1, padding=0, dilation=1):
    # TODO: Ausgabegröße entlang einer Achse, als int
    #   - Überlege zuerst: Wie viele Pixel überspannt ein Kernel der Größe k bei Dilation d?
    #   - An wie viele Startpositionen passt er bei n + 2p Pixeln und Schrittweite s?
    #   - passt der Kernel gar nicht hinein -> ValueError
    raise NotImplementedError


def conv2d(image, kernel, stride=1, padding=0, dilation=1):
    # TODO: 2D-Faltung eines Bildes (H, W) mit einem Kernel (kh, kw), auch wenn beide nicht quadratisch sind
    #   - Ausgabeform = out_size(...) je Achse
    #   - jeder Ausgabepixel = Summe aus Bildausschnitt * Kernel
    #   - zwei for-Schleifen über die Ausgabepixel sind völlig in Ordnung
    #   - Eingabe nicht verändern
    raise NotImplementedError


# ---------- Aufgabe 2: rezeptives Feld ----------
def receptive_field(layers):
    # TODO: (rf, jump) nach der letzten Schicht, beide in Eingabepixeln, als int
    #   - layers = Liste von dicts mit den Schlüsseln k, s, d (siehe data_13.NET)
    #   - Start ohne Schicht: rf = 1, jump = 1
    #   - jump = Abstand zweier benachbarter Neuronen, gemessen in Eingabepixeln
    #   - Reihenfolge beachten: eine Schicht wächst mit dem jump, der VOR ihr gilt
    raise NotImplementedError


# ---------- Aufgabe 3: vom Pixel zum Millimeter ----------
def rf_table(layers, scanners, lesion_mm):
    # TODO: neuer DataFrame, eine Zeile pro Gerät, mit genau diesen Spalten:
    #   geraet
    #   pixel_mm       Pixelgröße im gespeicherten Bild
    #   aufloesung_mm  tatsächlich gemessene Pixelgröße (welche der beiden Matrizen zählt?)
    #   rf_mm          rezeptives Feld in mm – das Netz sieht das gespeicherte Bild
    #   laesion_px     Läsionsdurchmesser in Pixeln des gespeicherten Bildes
    #   kontext        bool: rf_mm mindestens doppelt so groß wie die Läsion
    #   - aufsteigend nach rf_mm sortiert, Index 0, 1, 2, …; scanners nicht verändern
    raise NotImplementedError
