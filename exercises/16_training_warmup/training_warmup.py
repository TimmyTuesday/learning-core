"""Musterlösung Übung 16 – Training-Warm-up.

Das "Netz" hat ein einziges Gewicht: Logit z = w * x, Wahrscheinlichkeit p = 1 / (1 + exp(-z)).
"""
import numpy as np


# ---------- Aufgabe 1: forward + backward ----------
def loss_and_grad(w, x, y):
    p = 1 / (1 + np.exp(-w * x))
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    grad = ((p - y) * x).mean()
    return float(loss), float(grad)


# ---------- Aufgabe 2: die Schleife ----------
def train(w, batches, lr, epochs=1, zero_grad=True):
    grad = 0.0                                  # entspricht w.grad in PyTorch
    history = []
    for _ in range(epochs):
        for x, y in batches:
            if zero_grad:
                grad = 0.0                      # optimizer.zero_grad()
            grad += loss_and_grad(w, x, y)[1]   # loss.backward() addiert
            w = w - lr * grad                   # optimizer.step()
            history.append(w)
    return history


# ---------- Aufgabe 3: wann aufhören? ----------
def early_stopping(val_loss, patience):
    best = 0
    for epoch, loss in enumerate(val_loss):
        if loss < val_loss[best]:
            best = epoch
        elif epoch - best >= patience:
            return best, epoch
    return best, len(val_loss) - 1
