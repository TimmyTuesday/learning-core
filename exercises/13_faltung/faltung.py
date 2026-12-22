"""Musterlösung Übung 13 – Faltung & rezeptives Feld.

Konventionen wie in PyTorch (nn.Conv2d): "Faltung" = Kreuzkorrelation, der Kernel wird NICHT gespiegelt.
Padding p heißt: p Nullen an allen vier Rändern.
"""
import numpy as np
import pandas as pd


# ---------- Aufgabe 1: Faltung ----------
def out_size(n, k, stride=1, padding=0, dilation=1):
    span = dilation * (k - 1) + 1              # so viele Pixel überspannt der Kernel
    free = n + 2 * padding - span              # so weit kann er noch wandern
    if free < 0:
        raise ValueError(f"Kernel überspannt {span} Pixel, das Bild hat mit Padding nur {n + 2 * padding}")
    return int(free // stride + 1)


def conv2d(image, kernel, stride=1, padding=0, dilation=1):
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    kh, kw = kernel.shape
    h = out_size(image.shape[0], kh, stride, padding, dilation)
    w = out_size(image.shape[1], kw, stride, padding, dilation)
    x = np.pad(image, padding)                 # neue Kopie, Eingabe bleibt unverändert
    span_h = dilation * (kh - 1) + 1
    span_w = dilation * (kw - 1) + 1
    out = np.empty((h, w))
    for i in range(h):
        for j in range(w):
            r, c = i * stride, j * stride
            patch = x[r : r + span_h : dilation, c : c + span_w : dilation]
            out[i, j] = (patch * kernel).sum()
    return out


# ---------- Aufgabe 2: rezeptives Feld ----------
def receptive_field(layers):
    rf, jump = 1, 1
    for la in layers:
        rf += (la["k"] - 1) * la["d"] * jump   # wächst mit dem jump VOR der Schicht
        jump *= la["s"]
    return int(rf), int(jump)


# ---------- Aufgabe 3: vom Pixel zum Millimeter ----------
def rf_table(layers, scanners, lesion_mm):
    rf, _ = receptive_field(layers)
    pixel_mm = scanners["fov_mm"] / scanners["n_rekon"]
    df = pd.DataFrame(
        {
            "geraet": scanners["geraet"],
            "pixel_mm": pixel_mm,
            "aufloesung_mm": scanners["fov_mm"] / scanners["n_akq"],   # Zero-Filling ändert daran nichts
            "rf_mm": rf * pixel_mm,
            "laesion_px": lesion_mm / pixel_mm,
        }
    )
    df["kontext"] = df["rf_mm"] >= 2 * lesion_mm
    return df.sort_values("rf_mm").reset_index(drop=True)
