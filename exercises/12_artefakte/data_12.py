"""Synthetische Daten für Übung 12 – Artefakte simulieren (keine echten Patientendaten, keine Downloads).

Gleiches Kopf-Phantom wie in Übung 11 (FOV 256 mm, Matrix 256, Pixel 1 mm). Konvention wie im Scanner:
    Achse 0 (Zeilen, y)   = Phasenkodierrichtung – eine k-Space-Zeile = ein Phasenkodierschritt (eine TR)
    Achse 1 (Spalten, x)  = Frequenzkodierrichtung – eine ganze Zeile wird in einem Echo ausgelesen

HINWEIS: to_kspace/to_image unten sind die Referenz für Übung 11, Aufgabe 1. Wer Ü11 noch selbst lösen will,
schaut sich die beiden Funktionen erst danach an – benutzen darfst du sie in Ü12 trotzdem.

FOV_MM, N                      256 mm, 256 → Pixel = 1 mm
make_phantom(n=N)              Kopf-Phantom (Fett 1,0 · GM 0,45 · WM 0,6 · Ventrikel 0,1 · Läsion 0,9 · Hintergrund 0)
make_square(n=N, size_mm=128)  helles Quadrat für Kantenmessungen
head_mask(n=N)                 bool-Maske: True im Kopf (Phantom > 0), False im Hintergrund
center_profile(image)          linke Hälfte der mittleren Zeile: image[n // 2, : n // 2]
to_kspace(image)               zentrierter k-Space, Mitte = Mittelwert (norm="forward")
to_image(kspace)               Betragsbild aus zentriertem k-Space
GRADE_BINS, GRADE_LABELS       Schwellen für den Schweregrad (Aufgabe 3), angewandt auf die NRMSE
"""
import numpy as np

FOV_MM = 256.0
N = 256

GRADE_BINS = [0.0, 0.005, 0.04, 0.10, np.inf]          # NRMSE-Grenzen, links geschlossen: [0; 0,005) = keiner
GRADE_LABELS = ["keiner", "leicht", "mittel", "schwer"]

# (Mitte x, Mitte y, Halbachse a, Halbachse b, Winkel in Grad, Wert) – in mm
_ELLIPSES = [
    (0, 0, 92, 115, 0, 1.0),      # Kopfhaut / Fett
    (0, -2, 85, 107, 0, 0.45),    # Hirn (graue Substanz)
    (0, -2, 62, 80, 0, 0.6),      # weiße Substanz
    (-14, 0, 9, 28, 18, 0.1),     # Ventrikel links
    (14, 0, 9, 28, -18, 0.1),     # Ventrikel rechts
    (35, 45, 6, 6, 0, 0.9),       # kleine Läsion
]


def _grid(n):
    px = FOV_MM / n
    c = (np.arange(n) - n // 2) * px
    return np.meshgrid(c, c)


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


def head_mask(n=N):
    return make_phantom(n) > 0


def center_profile(image):
    image = np.asarray(image)
    n = image.shape[0]
    return image[n // 2, : image.shape[1] // 2].copy()


def to_kspace(image):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(image, dtype=float)), norm="forward"))


def to_image(kspace):
    return np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace), norm="forward")))
