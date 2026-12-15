"""Übung 11 – Musterlösung. Tests: pytest exercises/11_kspace"""
import numpy as np


# ---------- Aufgabe 1: Bild <-> k-Space ----------
def to_kspace(image):
    # norm="forward": fft2 teilt durch die Zahl der Punkte -> Mitte = Mittelwert,
    # und Ausschneiden/Auffüllen im k-Space lässt die Helligkeit des Bildes unverändert
    return np.fft.fftshift(np.fft.fft2(np.asarray(image, dtype=float), norm="forward"))


def to_image(kspace):
    # ifftshift (nicht fftshift!) macht die Zentrierung rückgängig – bei ungerader Größe ist das ein Unterschied
    return np.abs(np.fft.ifft2(np.fft.ifftshift(kspace), norm="forward"))


# ---------- Aufgabe 2: Masken im k-Space ----------
def radial_mask(shape, radius):
    ny, nx = shape
    ky, kx = np.ogrid[:ny, :nx]
    return (ky - ny // 2) ** 2 + (kx - nx // 2) ** 2 <= radius ** 2


def apply_mask(image, mask):
    return to_image(to_kspace(image) * mask)


# ---------- Aufgabe 3: Auflösung vs. Zero-Filling ----------
def crop_kspace(kspace, n):
    ny, nx = kspace.shape
    if n > ny or n > nx:
        raise ValueError(f"Ausschnitt {n} größer als k-Space {kspace.shape}")
    y0, x0 = ny // 2 - n // 2, nx // 2 - n // 2
    return kspace[y0:y0 + n, x0:x0 + n].copy()


def zero_fill(kspace, n):
    ny, nx = kspace.shape
    if n < ny or n < nx:
        raise ValueError(f"Zielgröße {n} kleiner als k-Space {kspace.shape}")
    out = np.zeros((n, n), dtype=complex)
    y0, x0 = n // 2 - ny // 2, n // 2 - nx // 2
    out[y0:y0 + ny, x0:x0 + nx] = kspace
    return out


def _crossing(p, level):
    i = int(np.argmax(p >= level))  # erster Index, der die Schwelle erreicht
    if i == 0:
        return 0.0
    return (i - 1) + (level - p[i - 1]) / (p[i] - p[i - 1])


def edge_width(profile, pixel_mm):
    p = np.asarray(profile, dtype=float)
    lo, hi = p[0], p[-1]
    return (_crossing(p, lo + 0.9 * (hi - lo)) - _crossing(p, lo + 0.1 * (hi - lo))) * pixel_mm
