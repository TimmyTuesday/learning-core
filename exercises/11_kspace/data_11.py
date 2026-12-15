"""Synthetische Daten für Übung 11 – FFT & k-Space-Masken (keine echten Patientendaten, keine Downloads).

Ein MRT-Scanner misst nicht das Bild, sondern dessen 2D-Fourier-Transformierte, den k-Space. Hier erzeugen wir
einfache Bilder, deren k-Space du selbst berechnest.

FOV_MM = 256      Gesichtsfeld (field of view) in mm, für alle Bilder gleich
N      = 256      Standard-Matrix → Pixel = FOV_MM / N = 1 mm

make_phantom(n=N)
    -> float64 (n, n), Kopf-Phantom aus Ellipsen (relative T1-artige Werte):
       Kopfhaut/Fett 1,0 · Hirn 0,45 · weiße Substanz 0,6 · Ventrikel 0,1 · kleine Läsion 0,9 · Hintergrund 0.
       Alle Maße in mm, damit das Phantom bei jedem n dieselbe Anatomie zeigt.

make_square(n=N, size_mm=128)
    -> float64 (n, n), helles Quadrat (1,0) in der Mitte auf schwarzem Grund (0,0).
       Ideal für Kantenmessungen: Die Zeile durch die Mitte springt bei x = −64 mm von 0 auf 1.

center_profile(image)
    -> 1D-Array: linke Hälfte der mittleren Zeile, also image[n // 2, : n // 2]
       (läuft beim Quadrat vom Hintergrund über die Kante bis in die Mitte des Plateaus).
"""
import numpy as np

FOV_MM = 256.0
N = 256

# (Mitte x, Mitte y, Halbachse a, Halbachse b, Winkel in Grad, Wert) – in mm; Werte werden ZUGEWIESEN (später überschreibt früher)
_ELLIPSES = [
    (0, 0, 92, 115, 0, 1.0),      # Kopfhaut / Fett
    (0, -2, 85, 107, 0, 0.45),    # Hirn (graue Substanz)
    (0, -2, 62, 80, 0, 0.6),      # weiße Substanz
    (-14, 0, 9, 28, 18, 0.1),     # Ventrikel links
    (14, 0, 9, 28, -18, 0.1),     # Ventrikel rechts
    (35, 45, 6, 6, 0, 0.9),       # kleine Läsion
]


def _grid(n):
    """Pixelmitten in mm, Ursprung in der Bildmitte (Index n // 2)."""
    px = FOV_MM / n
    c = (np.arange(n) - n // 2) * px
    return np.meshgrid(c, c)  # x (Spalten), y (Zeilen)


def make_phantom(n=N):
    x, y = _grid(n)
    img = np.zeros((n, n))
    for cx, cy, a, b, ang, val in _ELLIPSES:
        t = np.deg2rad(ang)
        xr = (x - cx) * np.cos(t) + (y - cy) * np.sin(t)
        yr = -(x - cx) * np.sin(t) + (y - cy) * np.cos(t)
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1] = val
    return img


def make_square(n=N, size_mm=128):
    x, y = _grid(n)
    half = size_mm / 2
    return ((np.abs(x) < half) & (np.abs(y) < half)).astype(float)


def center_profile(image):
    image = np.asarray(image)
    n = image.shape[0]
    return image[n // 2, : image.shape[1] // 2].copy()
