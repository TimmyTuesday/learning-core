"""Musterlösung Übung 14 – PyTorch-Trainingsschleife.

Konventionen: Bilder (B, 1, H, W), Labels (B,) als float 0/1. Das Modell gibt LOGITS der Form (B,) aus.
"""
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


# ---------- Aufgabe 1: Modell ----------
def make_model(channels=8):
    return nn.Sequential(
        nn.Conv2d(1, channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveMaxPool2d(1),       # globales Maximum: (B, C, H, W) -> (B, C, 1, 1)
        nn.Flatten(),                  # (B, C)
        nn.Linear(channels, 1),        # (B, 1)
        nn.Flatten(0),                 # (B,) – anders als squeeze() auch bei B = 1 korrekt
    )


# ---------- Aufgabe 2: eine Epoche ----------
def train_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()          # sonst addiert backward() auf die alten Gradienten
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)  # Batch-Mittel zurück in eine Summe, dann durch alle Bilder
        n += len(y)
    return total / n


def evaluate(model, loader, loss_fn):
    model.eval()                       # Verhalten der Schichten (Dropout, BatchNorm)
    logits, labels = [], []
    with torch.no_grad():              # kein Graph, keine Gradienten
        for x, y in loader:
            logits.append(model(x))
            labels.append(y)
    logits, labels = torch.cat(logits), torch.cat(labels)
    # AUC hängt nur an der Rangfolge: Logits und Wahrscheinlichkeiten geben denselben Wert
    return loss_fn(logits, labels).item(), float(roc_auc_score(labels.numpy(), logits.numpy()))


# ---------- Aufgabe 3: über Seeds berichten ----------
def run_seeds(train_ds, val_ds, seeds, epochs=15, lr=0.01, batch_size=32):
    loss_fn = nn.BCEWithLogitsLoss()
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)        # Startgewichte
        model = make_model()
        shuffle_rng = torch.Generator().manual_seed(seed)          # Reihenfolge der Batches
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=shuffle_rng)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            train_loss = train_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_auc = evaluate(model, val_loader, loss_fn)
        rows.append({"seed": seed, "train_loss": train_loss, "val_loss": val_loss, "val_auc": val_auc})
    return pd.DataFrame(rows)
