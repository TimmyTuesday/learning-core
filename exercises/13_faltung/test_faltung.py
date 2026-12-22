import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_13 import KERNELS, LESION_MM, NET, SCANNERS, make_blob, make_slice  # noqa: E402
from faltung import conv2d, out_size, receptive_field, rf_table  # noqa: E402


# ---------- Aufgabe 1 ----------
@pytest.mark.parametrize(
    "args, expected",
    [
        ((64, 3), 62),                # valid
        ((64, 3, 1, 1), 64),          # same
        ((256, 3, 2, 1), 128),        # halbieren per Stride
        ((64, 3, 1, 2, 2), 64),       # Dilation 2: Kernel überspannt 5 Pixel
        ((7, 2, 2), 3),               # abrunden
        ((5, 5), 1),
    ],
)
def test_out_size(args, expected):
    assert out_size(*args) == expected


def test_out_size_kernel_too_large():
    with pytest.raises(ValueError):
        out_size(4, 5)
    with pytest.raises(ValueError):
        out_size(4, 3, dilation=2)    # überspannt 5 Pixel


def test_conv2d_by_hand():
    img = np.arange(16).reshape(4, 4)
    kernel = np.array([[1, 0], [0, 2]])      # asymmetrisch: ein gespiegelter Kernel gäbe andere Werte
    expected = np.array([[10, 13, 16], [22, 25, 28], [34, 37, 40]])
    assert np.allclose(conv2d(img, kernel), expected)


def test_conv2d_padding_adds_zeros():
    out = conv2d(np.ones((3, 3)), np.ones((3, 3)), padding=1)
    assert np.allclose(out, [[4, 6, 4], [6, 9, 6], [4, 6, 4]])


def test_conv2d_stride_and_dilation():
    img = np.arange(49).reshape(7, 7)
    ones = np.ones((2, 2))
    full = conv2d(img, ones)
    assert np.allclose(conv2d(img, ones, stride=2), full[::2, ::2])
    # Dilation 2 = Kernel mit Nullen zwischen den Gewichten
    k = np.array([[1.0, 2.0], [3.0, 4.0]])
    spread = np.array([[1.0, 0, 2.0], [0, 0, 0], [3.0, 0, 4.0]])
    assert np.allclose(conv2d(img, k, dilation=2), conv2d(img, spread))


def test_conv2d_non_square():
    img = np.random.default_rng(0).normal(size=(6, 9))
    out = conv2d(img, np.ones((1, 3)), stride=2, padding=1)
    assert out.shape == (4, 5)
    assert out[1, 1] == pytest.approx(img[1, 1:4].sum())


def test_conv2d_does_not_modify_input():
    img = make_slice()
    before = img.copy()
    conv2d(img, KERNELS["laplace"], padding=1)
    assert np.array_equal(img, before)


def test_conv2d_translation_equivariance():
    a = conv2d(make_blob(20, 20), KERNELS["sobel_x"], padding=1)
    b = conv2d(make_blob(27, 31), KERNELS["sobel_x"], padding=1)
    assert np.abs(a).max() > 0
    assert np.allclose(np.roll(a, (7, 11), axis=(0, 1)), b)


# ---------- Aufgabe 2 ----------
@pytest.mark.parametrize(
    "layers, expected",
    [
        ([], (1, 1)),
        ([{"k": 3, "s": 1, "d": 1}] * 4, (9, 1)),
        ([{"k": 3, "s": 2, "d": 1}, {"k": 3, "s": 1, "d": 1}], (7, 2)),
        ([{"k": 3, "s": 1, "d": 1}, {"k": 3, "s": 1, "d": 2}, {"k": 3, "s": 1, "d": 4}], (15, 1)),
        (NET, (20, 4)),
    ],
)
def test_receptive_field(layers, expected):
    assert tuple(receptive_field(layers)) == expected


def test_receptive_field_matches_your_conv2d():
    # Probe aufs Exempel: Welche Eingabepixel verändern EIN Ausgabeneuron? Zählen statt rechnen.
    layers = [{"k": 3, "s": 1, "d": 1}, {"k": 2, "s": 2, "d": 1}, {"k": 3, "s": 1, "d": 2}]
    n = 24

    def forward(x):
        for la in layers:
            x = conv2d(x, np.ones((1, la["k"])), stride=1, dilation=la["d"])[:, :: la["s"]]
        return x[0]

    mid = len(forward(np.zeros((1, n)))) // 2
    hits = [forward(np.eye(n)[[i]])[mid] != 0 for i in range(n)]
    assert sum(hits) == receptive_field(layers)[0]


# ---------- Aufgabe 3 ----------
def test_rf_table_columns_and_order():
    before = SCANNERS.copy()
    df = rf_table(NET, SCANNERS, LESION_MM)
    assert list(df.columns) == ["geraet", "pixel_mm", "aufloesung_mm", "rf_mm", "laesion_px", "kontext"]
    assert list(df["geraet"]) == ["B", "D", "A", "C"]
    assert list(df.index) == [0, 1, 2, 3]
    assert SCANNERS.equals(before)


def test_rf_table_values():
    df = rf_table(NET, SCANNERS, LESION_MM).set_index("geraet")
    assert df.loc["A", "rf_mm"] == pytest.approx(20 * 230 / 256)
    assert df.loc["D", "laesion_px"] == pytest.approx(8 / 0.75)
    assert df["kontext"].dtype == bool
    assert df["kontext"].to_dict() == {"A": True, "B": False, "C": True, "D": False}


def test_rf_table_zero_filling_is_not_resolution():
    df = rf_table(NET, SCANNERS, LESION_MM).set_index("geraet")
    assert df.loc["A", "aufloesung_mm"] == pytest.approx(df.loc["B", "aufloesung_mm"])
    assert df.loc["B", "pixel_mm"] == pytest.approx(df.loc["A", "pixel_mm"] / 2)
    assert df.loc["B", "rf_mm"] == pytest.approx(df.loc["A", "rf_mm"] / 2)


def test_rf_table_context_boundary():
    # Gerät D: rf = 20 px * 0,75 mm = 15 mm; "mindestens doppelt" schließt die Grenze 7,5 mm ein
    df = rf_table(NET, SCANNERS, 7.5).set_index("geraet")
    assert bool(df.loc["D", "kontext"]) is True
