"""Übung 12 – Musterlösung."""
import numpy as np
import pandas as pd

from data_12 import GRADE_BINS, GRADE_LABELS


# ---------- Aufgabe 1: Artefakte im k-Space erzeugen ----------
def truncate(kspace, keep):
    k = np.asarray(kspace)
    ny, nx = k.shape
    if keep < 1 or keep > min(ny, nx):
        raise ValueError("keep muss zwischen 1 und der Matrixgröße liegen")
    out = np.zeros_like(k)
    y0, x0 = ny // 2 - keep // 2, nx // 2 - keep // 2
    out[y0:y0 + keep, x0:x0 + keep] = k[y0:y0 + keep, x0:x0 + keep]
    return out


def undersample(kspace, r):
    k = np.asarray(kspace)
    if int(r) != r or r < 1:
        raise ValueError("r muss eine ganze Zahl >= 1 sein")
    ny = k.shape[0]
    rows = (np.arange(ny) - ny // 2) % r == 0
    out = k.copy()
    out[~rows, :] = 0
    return out


def motion(kspace, lines, shift_px):
    k = np.asarray(kspace).copy()
    ny = k.shape[0]
    ky = np.arange(ny) - ny // 2
    phase = np.exp(-2j * np.pi * ky * shift_px / ny)
    lines = np.asarray(lines)
    k[lines, :] = k[lines, :] * phase[lines, None]
    return k


# ---------- Aufgabe 2: Artefakte messen ----------
def overshoot(profile):
    p = np.asarray(profile, dtype=float)
    lo, hi = p[0], p[-1]
    return float((p.max() - hi) / (hi - lo))


def ghost_ratio(image, mask):
    image, mask = np.asarray(image), np.asarray(mask, dtype=bool)
    if image.shape != mask.shape:
        raise ValueError("image und mask brauchen dieselbe Form")
    return float(image[~mask].mean() / image[mask].mean())


def nrmse(image, reference):
    image, reference = np.asarray(image, dtype=float), np.asarray(reference, dtype=float)
    if image.shape != reference.shape:
        raise ValueError("image und reference brauchen dieselbe Form")
    return float(np.sqrt(np.mean((image - reference) ** 2)) / (reference.max() - reference.min()))


# ---------- Aufgabe 3: Ergebnistabelle ----------
def severity_table(images, reference, mask):
    rows = [{"artefakt": name, "nrmse": nrmse(img, reference), "ghost": ghost_ratio(img, mask)}
            for name, img in images.items()]
    df = pd.DataFrame(rows, columns=["artefakt", "nrmse", "ghost"])
    df["grad"] = pd.cut(df["nrmse"], bins=GRADE_BINS, labels=GRADE_LABELS, right=False, ordered=True)
    return df.sort_values(["grad", "nrmse"], ascending=[False, False]).reset_index(drop=True)
