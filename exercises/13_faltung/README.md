# Übung 13 – Faltung & rezeptives Feld

**Woche 6 · ca. 30 min · Datei:** `faltung.py` · **Tests:** `pytest exercises/13_faltung`

Bevor PyTorch die Arbeit übernimmt, baust du `conv2d` einmal selbst: mit Padding, Stride und Dilation. Danach
rechnest du aus, wie viel vom Bild ein einzelnes Neuron überhaupt sieht, erst in Pixeln und dann in Millimetern.
Wiederholung: L16 (Faltung, rezeptives Feld) und L13/Ü11 (Pixelgröße = FOV/Matrix, Zero-Filling ≠ Auflösung).
Alles synthetisch, nur numpy + pandas; PyTorch brauchst du hier noch nicht.

```python
from data_13 import KERNELS, LESION_MM, NET, SCANNERS, make_blob, make_slice
img = make_slice()                  # 64 × 64, Gewebe 0,5 mit heller Läsion bei (32, 32)
print(img.shape, list(KERNELS))
print(NET[2])                       # {'name': 'pool1', 'k': 2, 's': 2, 'd': 1}
print(SCANNERS)                     # vier Geräte mit FOV, akquirierter und rekonstruierter Matrix
```

## Aufgaben
1. **Faltung**
   - a) **`out_size(n, k, stride, padding, dilation)`**: Ausgabegröße entlang einer Achse. Zeichne dir zuerst
     n = 7, k = 3, stride = 2 auf Papier und zähle die Startpositionen.
   - b) **`conv2d(image, kernel, stride, padding, dilation)`**: gleitendes Skalarprodukt wie in `nn.Conv2d`,
     der Kernel wird also nicht gespiegelt. Zwei Schleifen reichen. Wende danach die drei `KERNELS` auf
     `make_slice()` an: Welcher findet den Läsionsrand, welcher unterdrückt das Rauschen, welcher verstärkt es?
2. **Rezeptives Feld** – **`receptive_field(layers)`**: gibt `(rf, jump)` nach der letzten Schicht zurück.
   Schätze vor dem Rechnen: Wie viele Pixel sieht ein Neuron am Ende von `NET`? Ein Test zählt mit deinem
   eigenen `conv2d` nach, ob die Formel stimmt.
3. **Vom Pixel zum Millimeter** – **`rf_table(layers, scanners, lesion_mm)`**: ein `DataFrame` mit
   `geraet`, `pixel_mm`, `aufloesung_mm`, `rf_mm`, `laesion_px` und `kontext` (rezeptives Feld mindestens doppelt
   so groß wie die Läsion), aufsteigend nach `rf_mm`. Vergleiche Gerät A und B: dieselbe Messung, dasselbe Netz.
   Warum bekommt trotzdem nur eines genug Kontext, und was würdest du vor der Inferenz tun?

## Bonus (ohne Test)
- **Noir-Plot:** `from noir import use_noir; use_noir()`, 1 × 4 Panels: Eingabe und die drei Feature-Maps. Zeichne
  das rezeptive Feld des mittleren Neurons von `NET` als Quadrat in die Eingabe (Akzent #FF4A1C).
- **Ohne Schleifen:** `np.lib.stride_tricks.sliding_window_view` + `np.einsum`. Um welchen Faktor wird `conv2d` schneller?
- **Äquivarianz mit Stride:** Verschiebe `make_blob` um 1 Pixel und falte mit `stride=2`. Ist die Ausgabe immer noch
  eine verschobene Kopie? Und bei 2 Pixeln?
- **Netz umbauen:** Mit welcher einen zusätzlichen Schicht kommt auch Gerät B auf mindestens 16 mm?
  Vergleiche eine weitere 3×3-Faltung am Ende mit einer, die Dilation 2 hat.

## Konzept dahinter
Eine Faltung benutzt überall im Bild dieselben Gewichte (**weight sharing**). Deshalb wandert die Antwort mit, wenn die
Läsion wandert (**Translations-Äquivarianz**), sie skaliert aber nicht mit, wenn die Läsion mehr Pixel belegt. Das
rezeptive Feld wächst pro Schicht um (k − 1) · d · jump; Pooling fügt selbst wenig hinzu, vergrößert aber den jump für
alles, was danach kommt. Ein Netz kennt nur Pixel, die Klinik nur Millimeter: Zero-Filling halbiert die Pixelgröße,
ohne Information hinzuzufügen, und halbiert damit das rezeptive Feld in mm. Darum gehört das Resampling auf eine
gemeinsame Pixelgröße in jede multizentrische Pipeline.
