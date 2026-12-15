# Übung 11 – FFT & k-Space-Masken

**Woche 5 · ca. 30 min · Datei:** `kspace.py` · **Tests:** `pytest exercises/11_kspace`

Der Scanner misst nicht das Bild, sondern seinen k-Space – die 2D-Fourier-Transformierte. Du baust mit `numpy.fft`
den Weg Bild ↔ k-Space, schneidest mit Masken Zentrum und Peripherie heraus und zeigst mit einer Kantenmessung,
was Lektion 13 behauptet: Die Auflösung legt k_max fest (wie weit nach außen gemessen wurde), Zero-Filling macht
nur das Pixelraster feiner. Wiederholung aus L00/L13: Zentrum = Kontrast, Peripherie = Kanten. Alle Daten sind
synthetisch (Ellipsen-Phantom und Quadrat, FOV 256 mm, kein Download). Nur numpy und matplotlib.

```python
from data_11 import FOV_MM, N, center_profile, make_phantom, make_square
ph = make_phantom()                    # (256, 256), Pixel = FOV_MM / N = 1 mm
sq = make_square()                     # helles Quadrat 128 × 128 mm auf schwarzem Grund
print(ph.shape, ph.mean().round(3), FOV_MM / N)
prof = center_profile(sq)              # linke Hälfte der mittleren Zeile: 0 … Kante bei Index 64 … 1
print(prof[60:68])
```

## Aufgaben
1. **Bild ↔ k-Space**
   - a) **`to_kspace(image)`** – 2D-FFT mit der Nullfrequenz in der Array-Mitte (`[ny // 2, nx // 2]`); normiert so,
     dass dort der Mittelwert des Bildes steht.
   - b) **`to_image(kspace)`** – zurück ins Bild, als Betragsbild (float ≥ 0).
   Wo im k-Space des Phantoms liegt der größte Betrag – und warum gerade dort?
2. **Masken: Zentrum vs. Peripherie**
   - a) **`radial_mask(shape, radius)`** – `True` innerhalb eines Kreises um die k-Space-Mitte (Radius in Indexschritten).
   - b) **`apply_mask(image, mask)`** – Bild → k-Space → maskieren → Betragsbild.
   Rekonstruiere das Phantom einmal nur aus dem Zentrum (`radius=16`) und einmal nur aus der Peripherie
   (`~radial_mask(...)`). Welcher Anteil der Signalenergie (Σ|k|²) steckt in den innersten 16 Schritten –
   rund 0,4 % der Punkte? Was sieht man in welchem Bild?
3. **Auflösung vs. Zero-Filling**
   - a) **`crop_kspace(kspace, n)`** – zentraler n × n-Ausschnitt = Messung mit kleinerer Matrix bei gleichem FOV.
   - b) **`zero_fill(kspace, n)`** – k-Space mittig in ein n × n-Nullarray setzen.
   - c) **`edge_width(profile, pixel_mm)`** – Breite einer Kante von 10 % auf 90 %, linear interpoliert, in mm.
   Miss die Kante des Quadrats für Matrix 256 (Pixel 1 mm), Matrix 64 (Pixel 4 mm) und Matrix 64 zero-filled
   auf 256 bzw. 1024. Warum sieht das zero-gefüllte Bild glatter aus, obwohl `crop_kspace(zero_fill(k64, 256), 64)`
   wieder genau `k64` ergibt?

## Bonus (ohne Test)
- **Noir-Plot:** `from noir import use_noir; use_noir()`, dann 2 × 3 Panels: oben log|k| mit Kreis für den Radius,
  Tiefpass, Hochpass; unten Matrix 64, Matrix 64 zero-filled, Matrix 256 – darunter die Profile durch die Kante
  übereinander (ein Akzent für die echte 256er-Messung).
- **Gibbs:** Wie hoch schießt das Profil von Matrix 64 über 1 hinaus? Ändert Zero-Filling das Überschwingen?
  (Vorgriff Ü12: Abschneiden des k-Space = Gibbs-Artefakt.)
- **Jede zweite Phasenzeile:** `k[::2, :]` behalten und mit `to_image` rekonstruieren. Welche Form hat das Bild,
  wie groß ist das neue FOV in y – und wo landet der Teil des Kopfes, der nicht mehr hineinpasst? (Vorgriff Ü12: Aliasing.)
- **Warum Betrag?** Das Betragsbild verschluckt Phasenfehler. Probiere in `to_image` aus Versehen `fftshift` statt
  `ifftshift` bei ungerader Größe: Warum bemerkt das der Betrag nicht, die komplexen Werte aber schon?
- **Radiomics:** Zwei Zentren speichern NIfTI mit pixdim 0,5 mm – eines hat 512 gemessen, eines 256 und
  zero-filled. Welche DICOM-Felder verraten den Unterschied (L13: AcquisitionMatrix (0018,1310))?

## Konzept dahinter
Jeder k-Space-Punkt ist eine Raumfrequenz; das Bild ist ihre Summe. Die Mitte trägt die groben Muster – mittlere
Helligkeit und Kontrast –, die Peripherie die feinen: Kanten und Details. Die äußerste gemessene Frequenz k_max legt
fest, wie scharf eine Kante werden kann (Δx = FOV/N); Zero-Filling fügt nur Nullen jenseits von k_max hinzu und
interpoliert damit dieselbe Information auf ein feineres Raster. Für Data Science heißt das: pixdim im Header ist
nicht die gemessene Auflösung – wer Bilder aus mehreren Zentren vergleicht, braucht die Akquisitionsmatrix.
