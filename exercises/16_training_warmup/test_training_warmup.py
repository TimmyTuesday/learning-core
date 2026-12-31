import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_16 import VAL_LOSS, make_batches  # noqa: E402
from training_warmup import early_stopping, loss_and_grad, train  # noqa: E402

ONE = [(np.array([2.0]), np.array([1.0]))]          # ein Batch mit einem kranken Fall


# ---------- Aufgabe 1 ----------
def test_loss_and_grad_by_hand():
    loss, grad = loss_and_grad(0.0, *ONE[0])        # w = 0 -> p = 0,5
    assert loss == pytest.approx(np.log(2))
    assert grad == pytest.approx(-1.0)              # (0,5 - 1) * 2
    assert isinstance(loss, float) and isinstance(grad, float)


def test_grad_matches_slope():
    # Steigung numerisch nachmessen: winziger Schritt nach links und rechts
    x, y = make_batches()[0]
    h = 1e-5
    slope = (loss_and_grad(0.7 + h, x, y)[0] - loss_and_grad(0.7 - h, x, y)[0]) / (2 * h)
    assert loss_and_grad(0.7, x, y)[1] == pytest.approx(slope, abs=1e-6)


# ---------- Aufgabe 2 ----------
def test_train_by_hand():
    # Schritt 1: 0 + 0,5 * 1 = 0,5. Schritt 2: p = 0,731, Gradient -0,538
    assert train(0.0, ONE, lr=0.5, epochs=2) == pytest.approx([0.5, 0.7689], abs=1e-4)


def test_train_without_zero_grad():
    # Im zweiten Schritt steckt der alte Gradient noch mit drin: -1 - 0,538
    assert train(0.0, ONE, lr=0.5, epochs=2, zero_grad=False) == pytest.approx([0.5, 1.2689], abs=1e-4)


def test_train_length_and_learning():
    batches = make_batches()
    ws = train(0.0, batches, lr=0.5, epochs=10)
    assert len(ws) == 40
    x, y = (np.concatenate(a) for a in zip(*batches))
    assert loss_and_grad(ws[-1], x, y)[0] < 0.5 < loss_and_grad(0.0, x, y)[0]


# ---------- Aufgabe 3 ----------
def test_early_stopping():
    assert tuple(early_stopping(VAL_LOSS, patience=3)) == (6, 9)
    assert tuple(early_stopping(VAL_LOSS, patience=2)) == (2, 4)      # zu ungeduldig: das Minimum kommt erst später


def test_early_stopping_never_triggered():
    assert tuple(early_stopping([0.7, 0.6, 0.5], patience=2)) == (2, 2)
    assert tuple(early_stopping([0.7, 0.6, 0.65], patience=2)) == (1, 2)
