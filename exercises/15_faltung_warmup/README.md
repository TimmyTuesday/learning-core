# Übung 15 – Faltung-Warm-up

**Woche 6 (Festigung) · ca. 10 min · optional · Datei:** `faltung_warmup.py` · **Tests:** `pytest exercises/15_faltung_warmup`

Kein neuer Stoff, sondern ein Einstieg in [Übung 13](../13_faltung/README.md): drei Funktionen mit je zwei bis vier
Zeilen, alles von Hand nachrechenbar. PyTorch brauchst du nicht. Hast du Ü13 schon gelöst, kannst du diese Übung
überspringen.

```python
from data_15 import IMAGE, KERNELS
print(IMAGE)                        # 7 × 7: links 0, rechts 2, ein heller Punkt (9) bei [5, 1]
print(KERNELS["kante"])
```

## Aufgaben
1. **Ein Ausgabepixel** – **`response_at(image, kernel, row, col)`**: Ausschnitt ausstanzen, mit dem Kernel
   multiplizieren, summieren. Rechne `kante` an der Stelle (2, 3) zuerst auf Papier.
2. **Eine Schicht** – **`add_layer(rf, jump, k, s)`**: rezeptives Feld und Pixelabstand nach einer weiteren Schicht.
   Warum bringt dieselbe 3×3-Faltung nach dem Pooling doppelt so viel wie davor?
3. **Wie viel muss das Netz sehen?** – **`rf_needed(structure_mm, pixel_mm, factor)`**: nötiges rezeptives Feld in
   Pixeln, damit eine Struktur samt Umgebung hineinpasst.

## Danach: weiter mit Übung 13
- `conv2d` (Aufgabe 1b) ist dein `response_at` in zwei Schleifen, dazu Padding, Stride und Dilation.
- `receptive_field` (Aufgabe 2) ist dein `add_layer` in einer Schleife über alle Schichten, dazu Dilation.

## Bonus (ohne Test)
Stapele mit `add_layer` so viele 3×3-Faltungen, bis eine 8 mm große Läsion bei 0,5 mm Pixelgröße mit Umgebung
hineinpasst. Wie viele Schichten sind es ohne Pooling, und wie viele, wenn nach jeder zweiten Faltung ein 2×2-Pooling
mit Stride 2 kommt?

## Konzept dahinter
Eine Faltung ist nichts weiter als dieselbe kleine Rechnung an jeder Stelle: ausstanzen, multiplizieren, summieren. Der
Kernel legt fest, wonach gesucht wird. Ein einzelner 3×3-Kernel sieht nur 3 Pixel, erst das Stapeln von Schichten gibt
einem Neuron Überblick, und Pooling beschleunigt dieses Wachstum.
