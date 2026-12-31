"""Übung 16 – drei kurze Funktionen, nur numpy. Tests: pytest exercises/16_training_warmup

Das "Netz" hat ein einziges Gewicht: Logit z = w * x, Wahrscheinlichkeit p = 1 / (1 + exp(-z)).
"""
import numpy as np  # noqa: F401


# ---------- Aufgabe 1: forward + backward ----------
def loss_and_grad(w, x, y):
    # TODO: (loss, grad) für einen Batch, beide als float
    #   - loss = mittlere Binary Cross-Entropy: Mittelwert von -(y * log(p) + (1 - y) * log(1 - p))
    #   - grad = Ableitung des Loss nach w: Mittelwert von (p - y) * x
    raise NotImplementedError


# ---------- Aufgabe 2: die Schleife ----------
def train(w, batches, lr, epochs=1, zero_grad=True):
    # TODO: Liste der Gewichte nach JEDEM Schritt (Länge = epochs * Anzahl Batches)
    #   - wie in PyTorch gibt es einen Speicher für den Gradienten, backward() ADDIERT hinein
    #   - je Batch: Speicher leeren (nur wenn zero_grad=True), Gradient addieren, Schritt w - lr * Speicher
    raise NotImplementedError


# ---------- Aufgabe 3: wann aufhören? ----------
def early_stopping(val_loss, patience):
    # TODO: (beste Epoche, letzte trainierte Epoche), beide als Index ab 0
    #   - abbrechen, sobald `patience` Epochen in Folge keinen neuen Bestwert gebracht haben
    #   - wird nie abgebrochen, ist die letzte trainierte Epoche das Ende der Liste
    raise NotImplementedError
