"""Synthetische Daten für Übung 14 – PyTorch-Trainingsschleife (keine Patientendaten, keine Downloads).

Jede Person hat 4 benachbarte Schichten (24 × 24 Pixel) mit demselben glatten Hintergrundmuster. Bei der Hälfte der
Personen (y = 1) liegt in jeder Schicht eine kleine helle Läsion von etwa 3 Pixeln Breite an wechselnder Stelle.

N_PERSONS, N_SLICES, SIZE    120 Personen, 4 Schichten je Person, 24 Pixel Kantenlänge
make_images(seed=0)          X (480, 1, 24, 24) float32 · y (480,) float32 mit 0/1 · person (480,) int64, alles Tensoren
person_split()               (train_ds, val_ds): TensorDatasets, getrennt nach PERSON (80 / 40 Personen)
slice_split(seed=0)          (train_ds, val_ds): zufällig nach SCHICHT getrennt – nur für den Bonus, bewusst falsch
"""
import numpy as np
import torch
from torch.utils.data import TensorDataset

N_PERSONS = 120
N_SLICES = 4
SIZE = 24


def make_images(seed=0):
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[:SIZE, :SIZE]
    label = np.arange(N_PERSONS) % 2
    x, y, person = [], [], []
    for p in range(N_PERSONS):
        fr, fc = rng.uniform(0.1, 0.35, 2)
        phase = rng.uniform(0, 2 * np.pi, 2)
        background = 0.5 * np.sin(fr * r + phase[0]) * np.cos(fc * c + phase[1])
        for _ in range(N_SLICES):
            img = background + rng.normal(0, 0.5, (SIZE, SIZE))
            if label[p]:
                cr, cc = rng.integers(3, SIZE - 3, 2)
                img += 1.8 * np.exp(-((r - cr) ** 2 + (c - cc) ** 2) / (2 * 1.2**2))
            x.append(img)
            y.append(label[p])
            person.append(p)
    return (
        torch.tensor(np.stack(x)[:, None], dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(person, dtype=torch.int64),
    )


def person_split():
    x, y, person = make_images()
    train = person < 80
    return TensorDataset(x[train], y[train]), TensorDataset(x[~train], y[~train])


def slice_split(seed=0):
    x, y, _ = make_images()
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    return TensorDataset(x[idx[:320]], y[idx[:320]]), TensorDataset(x[idx[320:]], y[idx[320:]])
