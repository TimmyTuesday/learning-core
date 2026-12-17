"""Übung 12 – fülle die sieben Funktionen aus. Tests: pytest exercises/12_artefakte

Konvention (wie in data_12.py): Achse 0 = Phasenkodierrichtung (eine k-Space-Zeile = ein Phasenschritt),
Achse 1 = Frequenzkodierrichtung. Der k-Space ist zentriert: Mitte = [ny // 2, nx // 2].
Alle Artefakt-Funktionen bekommen einen k-Space und geben einen NEUEN k-Space gleicher Form zurück
(Eingabe nicht verändern!). Ins Bild kommst du mit data_12.to_image.
"""
import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from data_12 import GRADE_BINS, GRADE_LABELS  # noqa: F401


# ---------- Aufgabe 1: Artefakte im k-Space erzeugen ----------
def truncate(kspace, keep):
    # TODO: Gibbs – nur den zentralen keep × keep-Block behalten, alles andere auf 0 setzen
    #   - Block beginnt bei ny // 2 - keep // 2 (bzw. nx // 2 - keep // 2) und ist keep breit
    #   - Form bleibt gleich (anders als crop_kspace in Ü11); keep < 1 oder > Matrix -> ValueError
    raise NotImplementedError


def undersample(kspace, r):
    # TODO: Aliasing – nur jede r-te PHASENzeile behalten, die anderen Zeilen auf 0 setzen
    #   - die Mittelzeile ny // 2 muss erhalten bleiben (Zeilen mit Abstand zur Mitte durch r teilbar)
    #   - r = 1 -> unverändert; r keine ganze Zahl >= 1 -> ValueError
    raise NotImplementedError


def motion(kspace, lines, shift_px):
    # TODO: Bewegung – der Kopf ist während der Phasenzeilen `lines` um shift_px Pixel in Zeilenrichtung verrutscht
    #   - Verschiebung im Bild = linearer Phasenfaktor im k-Space (Fourier-Verschiebungssatz)
    #   - nur die Zeilen in `lines` bekommen den Faktor, alle anderen bleiben unverändert
    #   - Richtung: Wenn ALLE Zeilen betroffen sind, muss to_image(...) gleich np.roll(bild, shift_px, axis=0) sein
    #   - shift_px darf auch eine Kommazahl sein
    raise NotImplementedError


# ---------- Aufgabe 2: Artefakte messen ----------
def overshoot(profile):
    # TODO: Gibbs-Überschwinger einer ansteigenden Kante als Anteil des Sprungs
    #   - lo = erster Wert, hi = letzter Wert; Ergebnis = (Maximum − hi) / (hi − lo); float
    raise NotImplementedError


def ghost_ratio(image, mask):
    # TODO: mittleres Signal AUSSERHALB der Maske geteilt durch mittleres Signal INNERHALB; float
    #   - Formen müssen gleich sein, sonst ValueError
    raise NotImplementedError


def nrmse(image, reference):
    # TODO: Wurzel aus dem mittleren quadratischen Fehler, geteilt durch die Spannweite der Referenz (max − min); float
    #   - Formen müssen gleich sein, sonst ValueError
    raise NotImplementedError


# ---------- Aufgabe 3: Ergebnistabelle ----------
def severity_table(images, reference, mask):
    # TODO: images = dict {Name: Betragsbild} -> DataFrame mit genau den Spalten artefakt, nrmse, ghost, grad
    #   - eine Zeile pro Bild; nrmse gegen reference, ghost mit mask
    #   - grad = Schweregrad aus der nrmse mit GRADE_BINS / GRADE_LABELS, Intervalle LINKS geschlossen ([0; 0,005) = keiner)
    #     als GEORDNETE Kategorie mit allen vier Stufen (auch wenn eine nicht vorkommt)
    #   - sortiert: schwerster Grad zuerst, innerhalb eines Grades größere nrmse zuerst; Index 0, 1, 2, …
    raise NotImplementedError
