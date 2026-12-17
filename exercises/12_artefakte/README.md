# Übung 12 – Artefakte simulieren

**Woche 5 · ca. 30 min · Datei:** `artefakte.py` · **Tests:** `pytest exercises/12_artefakte`

Drei klassische MRT-Artefakte entstehen nicht im Bild, sondern im k-Space – und lassen sich dort mit je einer
Zeile numpy nachbauen: **Abschneiden** der Peripherie → Gibbs-Ringing, **Auslassen von Phasenzeilen** → Aliasing,
**Phasenfehler in einzelnen Zeilen** → Bewegungsgeister. Danach misst du die Artefakte und fasst sie in einer
pandas-Tabelle mit einem geordneten Schweregrad zusammen. Wiederholung: L13 (Δk = 1/FOV, k_max → Voxel, Gibbs ≈ 9 %),
Ü11 (Zentrum = Kontrast, Peripherie = Kanten) und pandas 3 (geordnete `category`). Alles synthetisch, nur numpy + pandas.

```python
import numpy as np
from data_12 import N, GRADE_BINS, GRADE_LABELS, head_mask, make_phantom, make_square, to_image, to_kspace
ph = make_phantom()                 # dasselbe Kopf-Phantom wie in Ü11, (256, 256), Pixel 1 mm
k = to_kspace(ph)                   # zentrierter k-Space; Zeilen (Achse 0) = Phasenschritte
mask = head_mask()                  # True im Kopf, False im Hintergrund
print(np.abs(to_image(k) - ph).max(), mask.mean().round(3), GRADE_LABELS)
```

> `to_kspace`/`to_image` in `data_12.py` sind die Referenz für Ü11 Aufgabe 1. Wer Ü11 noch selbst lösen will,
> öffnet `data_12.py` erst danach – benutzen darfst du die beiden Funktionen hier ohne Weiteres.

## Aufgaben
1. **Artefakte im k-Space erzeugen** (jede Funktion: k-Space rein, neuer k-Space gleicher Form raus)
   - a) **`truncate(kspace, keep)`** – nur den zentralen `keep × keep`-Block behalten, Rest 0.
     Wie weit schießt das Profil des Quadrats (`make_square`) bei `keep=64` über 1 hinaus?
   - b) **`undersample(kspace, r)`** – nur jede r-te Phasenzeile behalten (die Mittelzeile bleibt), Rest 0.
     Bei r = 2 ist Δk doppelt so groß → das FOV in y halbiert sich (128 mm) – der Kopf ist aber 230 mm hoch.
     Was siehst du im Bild, und wo liegt die zweite Kopie?
   - c) **`motion(kspace, lines, shift_px)`** – der Kopf ist während der Phasenzeilen `lines` um `shift_px`
     Pixel in y verrutscht (Tipp: Verschiebungssatz der Fourier-Transformation). Vergleiche
     `lines = np.arange(0, N, 8)` (periodisch, z. B. Atmung/Pulsation) mit einer einmaligen Bewegung
     `np.arange(N // 2 + 60, N)` und `np.arange(N // 2 - 60, N)`. In welche Richtung laufen die Geister – und warum
     ist es so viel schlimmer, wenn die Bewegung die k-Space-Mitte trifft?
2. **Artefakte messen**
   - a) **`overshoot(profile)`** – Gibbs-Überschwinger als Anteil des Sprungs.
   - b) **`ghost_ratio(image, mask)`** – Signal im Hintergrund relativ zum Kopf.
   - c) **`nrmse(image, reference)`** – Fehler gegen das artefaktfreie Bild, normiert auf die Spannweite.
3. **Ergebnistabelle** – **`severity_table(images, reference, mask)`**: ein `DataFrame` mit
   `artefakt`, `nrmse`, `ghost` und `grad` = Schweregrad aus der NRMSE (`GRADE_BINS`/`GRADE_LABELS`,
   links geschlossene Intervalle) als **geordnete** Kategorie, sortiert vom schwersten Grad abwärts.
   Fülle sie mit Referenz, Gibbs (64), Aliasing (R = 2), Bewegung periodisch (alle 8 Zeilen, 3 px) und einmalig
   (ab +60, 5 px). Passt die Rangfolge zu deinem Eindruck beim Anschauen?

## Bonus (ohne Test)
- **Noir-Plot:** `from noir import use_noir; use_noir()`, 2 × 3 Panels: Referenz, Gibbs, Aliasing,
  Bewegung periodisch, Bewegung einmalig (−60), dazu `log|k|` mit den betroffenen Zeilen markiert
  (Akzent #FF4A1C nur für das schlimmste Artefakt).
- **Aliasing echt:** Statt Zeilen zu nullen, `k[::2, :]` behalten (wie im Ü11-Bonus). Vergleiche das 128 × 256-Bild
  mit `undersample(k, 2)` – warum ist das eine die periodische Fortsetzung des anderen?
- **NRMSE ≠ klinischer Schweregrad:** Liegt bei R = 2 ein Geist über der Läsion (35, 45 mm)? Ein Artefakt mit
  kleiner NRMSE kann diagnostisch schlimmer sein als eines mit großer. Welche zweite Kennzahl würdest du für
  eine Qualitätskontrolle in einer multizentrischen Studie zusätzlich berichten?
- **pandas 3:** Was passiert mit `df.groupby("grad").size()`, wenn keine Zeile „leicht“ ist – und was bei
  `observed=False`? Warum ist `df.sort_values("grad")` ohne geordnete Kategorie falsch (alphabetisch)?

## Konzept dahinter
Jedes MRT-Artefakt ist eine Verletzung einer Annahme der Fourier-Rekonstruktion: Gibbs = k-Space endet abrupt bei
k_max, Aliasing = Δk zu groß für das Objekt (FOV < Kopf), Bewegung = das Objekt ist nicht für alle Phasenzeilen
dasselbe. Weil eine Phasenzeile pro TR gemessen wird, landen Bewegungsfehler immer in der **Phasenrichtung** – und
weil die Mitte den Kontrast trägt, zählt, *wann* sich jemand bewegt. Für Data Science heißt das: Artefakte sind
systematisch, nicht zufälliges Rauschen; sie hängen an Sequenz, Gerät und Patient (Kinder, Atemnot, Schmerz) und
können so zum Shortcut oder zum Bias werden, wenn man sie nicht misst und berichtet.
