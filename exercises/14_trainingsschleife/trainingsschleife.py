"""Übung 14 – fülle die vier Funktionen aus. Tests: pytest exercises/14_trainingsschleife

Konventionen: Bilder (B, 1, H, W), Labels (B,) als float 0/1. Das Modell gibt LOGITS der Form (B,) aus,
also keine Wahrscheinlichkeiten. Loss: nn.BCEWithLogitsLoss() (Mittelwert über den Batch).
"""
import pandas as pd  # noqa: F401
import torch  # noqa: F401
from sklearn.metrics import roc_auc_score  # noqa: F401
from torch import nn  # noqa: F401
from torch.utils.data import DataLoader  # noqa: F401


# ---------- Aufgabe 1: Modell ----------
def make_model(channels=8):
    # TODO: kleines CNN als nn.Module, z. B. mit nn.Sequential
    #   - Faltung 3×3 (1 -> channels) mit Padding 1, ReLU
    #   - Faltung 3×3 (channels -> channels) mit Padding 1, ReLU
    #   - globales MAXIMUM je Kanal, danach eine lineare Schicht auf 1 Wert
    #   - Ausgabe (B,) statt (B, 1); kein Sigmoid am Ende
    raise NotImplementedError


# ---------- Aufgabe 2: eine Epoche ----------
def train_epoch(model, loader, loss_fn, optimizer):
    # TODO: Modell in den Trainingsmodus, dann je Batch die vier Schritte aus Lektion 17
    #   - Rückgabe: mittlerer Loss pro BILD als float (der letzte Batch kann kleiner sein!)
    raise NotImplementedError


def evaluate(model, loader, loss_fn):
    # TODO: (loss, auc) auf allen Bildern des Loaders, beide als float
    #   - Modell in den Auswertungsmodus UND keine Gradienten aufzeichnen: das sind zwei verschiedene Dinge
    #   - loss wieder als Mittel pro Bild; auc mit roc_auc_score über alle Bilder zusammen (nicht je Batch)
    #   - Gewichte bleiben unverändert
    raise NotImplementedError


# ---------- Aufgabe 3: über Seeds berichten ----------
def run_seeds(train_ds, val_ds, seeds, epochs=15, lr=0.01, batch_size=32):
    # TODO: für jeden Seed neu trainieren (Adam) und danach auf val_ds auswerten
    #   - Seed setzen, BEVOR das Modell entsteht (Startgewichte sind zufällig)
    #   - Trainingsdaten mischen, Validierungsdaten nicht
    #   - gleicher Seed -> exakt gleiche Zahlen, egal was vorher lief
    #   - DataFrame mit den Spalten seed, train_loss (letzte Epoche), val_loss, val_auc; Reihenfolge wie in seeds
    raise NotImplementedError
