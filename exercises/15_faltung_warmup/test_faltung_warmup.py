import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_15 import IMAGE, KERNELS  # noqa: E402
from faltung_warmup import add_layer, response_at, rf_needed  # noqa: E402


# ---------- Aufgabe 1 ----------
def test_response_edge():
    assert response_at(IMAGE, KERNELS["kante"], 2, 3) == pytest.approx(6)     # auf der Kante: 3 * 2
    assert response_at(IMAGE, KERNELS["kante"], 2, 5) == pytest.approx(0)     # gleichmäßig hell: nichts


def test_response_point():
    assert response_at(IMAGE, KERNELS["punkt"], 5, 1) == pytest.approx(72)    # 8 * 9
    assert response_at(IMAGE, KERNELS["mittelwert"], 5, 1) == pytest.approx(1)


def test_response_larger_kernel_and_float():
    out = response_at(np.ones((7, 7)), np.ones((5, 5)), 3, 3)
    assert out == pytest.approx(25)
    assert isinstance(out, float)


def test_response_outside_image():
    for row, col in [(0, 3), (3, 0), (6, 3), (3, 6)]:
        with pytest.raises(ValueError):
            response_at(IMAGE, KERNELS["kante"], row, col)


# ---------- Aufgabe 2 ----------
def test_add_layer_first_and_second():
    assert tuple(add_layer(1, 1, k=3)) == (3, 1)
    assert tuple(add_layer(3, 1, k=3)) == (5, 1)


def test_add_layer_pooling():
    assert tuple(add_layer(5, 1, k=2, s=2)) == (6, 2)      # Pooling: kaum mehr Feld, aber doppelter Abstand
    assert tuple(add_layer(6, 2, k=3)) == (10, 2)          # danach bringt dieselbe Faltung doppelt so viel


# ---------- Aufgabe 3 ----------
def test_rf_needed():
    assert rf_needed(8, 0.5) == 32
    assert rf_needed(5, 0.9) == 12                         # 11,1 Pixel reichen nicht -> aufrunden
    assert rf_needed(6, 0.75, factor=1) == 8
    assert isinstance(rf_needed(5, 0.9), int)
