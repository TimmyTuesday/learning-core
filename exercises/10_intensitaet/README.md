# Übung 10 – Intensitätsnormalisierung

**Woche 4 · ca. 30 min · Datei:** `intensitaet.py` · **Tests:** `pytest exercises/10_intensitaet`

MRT-Grauwerte haben keine Einheit: Derselbe Kopf ist an Scanner B doppelt so hell wie an Scanner A, und
Scanner C verzerrt die Skala sogar nichtlinear. Bevor ein Modell Bilder aus mehreren Zentren vergleicht, müssen
die Intensitäten auf eine gemeinsame Skala. Du baust drei Verfahren – z-Score in der Hirnmaske,
Perzentil-Clipping und eine vereinfachte Landmarken-Normalisierung (Nyúl) – und sorgst dafür, dass
kohortenweite Parameter nur aus den Trainingsdaten gelernt werden (Wiederholung Data Leakage, L08/Ü08).
Alle Daten sind synthetisch (Kopf-Phantome aus drei „Standorten“, kein Download). Bereitet L12 vor.

```python
from data_10 import Q_LANDMARKS, SITES, make_cohort, make_subject
vol, mask = make_subject("A", seed=1)               # (40, 40, 12), Maske = Hirn
print(vol.shape, mask.sum(), vol[mask].mean().round(1), vol[~mask].mean().round(1))
cohort = make_cohort()                               # 18 Personen: A01–A06, B01–B06, C01–C06
print([s["id"] for s in cohort][:4], SITES["C"])     # Standort C: gamma 1,6 (nichtlinear)
print(Q_LANDMARKS)                                   # (1, 10, 25, 50, 75, 90, 99)
```

## Aufgaben
1. **Statistik in der Maske, z-Score, Clipping**
   - a) **`brain_stats(volume, mask)`** – dict mit `mean`, `std` (ddof = 0), `p1`, `p99`, nur aus Voxeln der Maske.
   - b) **`zscore(volume, mask)`** – (Wert − Mittelwert) / SD mit Parametern aus der Maske; außerhalb der Maske 0.
   - c) **`clip_percentiles(volume, mask, low=1, high=99)`** – Maskenvoxel auf [p_low, p_high] begrenzen,
     Hintergrund unverändert, Eingabe nicht verändern.
   Was passiert mit Mittelwert und SD, wenn du den z-Score über das *ganze* Volumen rechnest (60 % Hintergrund)?
   Vergleiche `make_subject("A", 1)` mit `make_subject("A", 1, hotspot=True)`: Wie stark verändern sechs helle
   Voxel die SD – und damit die z-Werte aller anderen?
2. **Landmarken-Normalisierung** (vereinfachtes Nyúl-Verfahren)
   - a) **`fit_landmarks(volumes, masks, q)`** – pro Bild die Perzentile `q` in der Maske, dann pro Perzentil über
     die Bilder mitteln → „Standard-Landmarken“. Leere Liste → `ValueError`.
   - b) **`apply_landmarks(volume, mask, landmarks, q)`** – die eigenen Perzentile des Bildes stückweise linear auf
     die Landmarken abbilden; außerhalb der Maske 0.
   Rechne für Standort C beide Verfahren: Warum bleibt nach dem z-Score ein Standort-Unterschied im
   Kontrast (p90 − p10), nach den Landmarken aber nicht?
3. **Normalisierung ohne Leakage**
   - **`normalize_split(subjects, train_ids, q)`** – Landmarken *nur* aus `train_ids` lernen, dann alle Personen
     damit normalisieren; Rückgabe `(landmarks, {id: Volumen})`. Leere oder unbekannte IDs → `ValueError`.
   Der Test verändert die Testbilder (×10 + 500) und prüft, dass sich an den Trainingsbildern nichts ändert.
   Warum ist der z-Score pro Bild in dieser Hinsicht unkritisch, die Landmarken aber nicht?

## Bonus (ohne Test)
- **Histogramme im Noir-Stil:** `from noir import use_noir; use_noir()`, dann je Standort ein Histogramm der
  Maskenvoxel – roh, nach z-Score, nach Landmarken (drei Panels, Standorte als Linien, ein Akzent für C).
- **Läsionen und Landmarken:** Personen 3 und 6 jedes Standorts haben eine helle Läsion. Verschiebt sie p99?
  Was hieße das für ein Bild mit sehr großer Läsion – und warum lernen manche Verfahren die Landmarken nur aus
  der weißen Substanz?
- **Clipping vor dem Fit:** Ändert `clip_percentiles` vor `fit_landmarks` etwas? Woran liegt das?
- **Normalisierung ≠ Harmonisierung:** Die Landmarken gleichen Histogramme an – auch dann, wenn sich die Standorte
  *biologisch* unterscheiden (z. B. älteres Kollektiv mit mehr Atrophie). Was ginge dabei verloren? (Vorgriff W9:
  ComBat schätzt Standort-Effekte mit Kovariaten, ebenfalls nur im Trainings-Fold.)

## Konzept dahinter
Intensitätsnormalisierung bringt Bilder ohne physikalische Einheit auf eine gemeinsame Skala. Der z-Score pro Bild
entfernt lineare Unterschiede (Gain, Offset), aber nur, wenn Mittelwert und SD aus dem Hirn statt aus Hintergrund
oder Artefakten stammen – deshalb Maske und robustes Clipping. Nichtlineare Unterschiede (andere Sequenz,
Gamma-artige Verzerrung) braucht ein Verfahren, das mehrere Punkte der Verteilung abgleicht, etwa Perzentil-Landmarken.
Sobald Parameter über *mehrere* Bilder gelernt werden – Landmarken, Referenzhistogramm, ComBat – sind sie Teil des
Modells: lernen nur auf Train, anwenden auf Test, genau wie ein `StandardScaler` in der Pipeline.
