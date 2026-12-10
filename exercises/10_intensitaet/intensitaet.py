"""Übung 10 – Musterlösung (Intensitätsnormalisierung)."""
import numpy as np


# ---------- Aufgabe 1: Statistik in der Maske, z-Score, Perzentil-Clipping ----------
def brain_stats(volume, mask) -> dict:
    v = np.asarray(volume, float)[np.asarray(mask, bool)]
    p1, p99 = np.percentile(v, [1, 99])
    return {"mean": float(v.mean()), "std": float(v.std()), "p1": float(p1), "p99": float(p99)}


def zscore(volume, mask):
    volume = np.asarray(volume, float)
    mask = np.asarray(mask, bool)
    v = volume[mask]
    out = np.zeros_like(volume)
    out[mask] = (v - v.mean()) / v.std()
    return out


def clip_percentiles(volume, mask, low=1, high=99):
    out = np.array(volume, dtype=float, copy=True)
    mask = np.asarray(mask, bool)
    lo, hi = np.percentile(out[mask], [low, high])
    out[mask] = np.clip(out[mask], lo, hi)
    return out


# ---------- Aufgabe 2: Landmarken-Normalisierung (vereinfachtes Nyúl-Verfahren) ----------
def fit_landmarks(volumes, masks, q=(1, 10, 25, 50, 75, 90, 99)):
    if len(volumes) == 0 or len(volumes) != len(masks):
        raise ValueError("volumes und masks müssen gleich lang und nicht leer sein")
    per_image = [np.percentile(np.asarray(v, float)[np.asarray(m, bool)], q) for v, m in zip(volumes, masks)]
    return np.mean(per_image, axis=0)


def apply_landmarks(volume, mask, landmarks, q=(1, 10, 25, 50, 75, 90, 99)):
    volume = np.asarray(volume, float)
    mask = np.asarray(mask, bool)
    own = np.percentile(volume[mask], q)
    out = np.zeros_like(volume)
    out[mask] = np.interp(volume[mask], own, landmarks)
    return out


# ---------- Aufgabe 3: Normalisierung ohne Leakage ----------
def normalize_split(subjects, train_ids, q=(1, 10, 25, 50, 75, 90, 99)):
    train_ids = set(train_ids)
    if not train_ids:
        raise ValueError("train_ids ist leer")
    known = {s["id"] for s in subjects}
    if not train_ids <= known:
        raise ValueError(f"unbekannte IDs: {sorted(train_ids - known)}")
    train = [s for s in subjects if s["id"] in train_ids]
    landmarks = fit_landmarks([s["volume"] for s in train], [s["mask"] for s in train], q)
    normalized = {s["id"]: apply_landmarks(s["volume"], s["mask"], landmarks, q) for s in subjects}
    return landmarks, normalized
