import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_11 import FOV_MM, N, center_profile, make_phantom, make_square  # noqa: E402
from kspace import (apply_mask, crop_kspace, edge_width, radial_mask, to_image,  # noqa: E402
                    to_kspace, zero_fill)

# Fixtures erzeugen nur Daten – keine Gerüstfunktionen (sonst Setup-Errors statt Fehlschlägen auf main)


@pytest.fixture(scope="module")
def phantom():
    return make_phantom()


@pytest.fixture(scope="module")
def square():
    return make_square()


# ---------- Aufgabe 1 ----------
def test_to_kspace_shape_and_complex(phantom):
    k = to_kspace(phantom)
    assert k.shape == phantom.shape
    assert np.iscomplexobj(k)


def test_kspace_center_is_mean(phantom):
    k = to_kspace(phantom)
    assert k[N // 2, N // 2] == pytest.approx(phantom.mean())  # Nullfrequenz = Mittelwert


def test_kspace_center_odd_shape():
    img = np.random.default_rng(1).random((33, 20)) + 0.5
    k = to_kspace(img)
    assert k[33 // 2, 20 // 2] == pytest.approx(img.mean())  # Zentrierung auch bei ungerader Größe


def test_kspace_maximum_in_center(phantom):
    k = to_kspace(phantom)
    assert np.unravel_index(np.abs(k).argmax(), k.shape) == (N // 2, N // 2)


def test_roundtrip(phantom):
    back = to_image(to_kspace(phantom))
    assert back.shape == phantom.shape
    assert not np.iscomplexobj(back)
    assert np.allclose(back, phantom, atol=1e-10)
    img = np.random.default_rng(2).random((33, 20)) + 0.5
    assert np.allclose(to_image(to_kspace(img)), img, atol=1e-10)


# ---------- Aufgabe 2 ----------
def test_radial_mask_basic():
    m = radial_mask((64, 48), 0)
    assert m.shape == (64, 48) and m.dtype == bool
    assert m.sum() == 1 and m[32, 24]
    m20 = radial_mask((256, 256), 20)
    assert m20.sum() == pytest.approx(np.pi * 20 ** 2, rel=0.03)
    assert m20[128, 148] and not m20[128, 149]  # genau 20 Schritte rechts der Mitte: noch drin


def test_lowpass_keeps_contrast_blurs_edges(square):
    lp = apply_mask(square, radial_mask(square.shape, 16))
    assert lp.shape == square.shape
    assert lp[N // 2, N // 2] > 0.9                       # Plateau (Kontrast) bleibt
    assert lp.mean() == pytest.approx(square.mean(), rel=0.1)
    assert edge_width(center_profile(lp), FOV_MM / N) > 4  # Kante verschmiert (Original: < 1 mm)


def test_highpass_keeps_only_edges(square):
    hp = apply_mask(square, ~radial_mask(square.shape, 16))
    assert hp[N // 2, N // 2] < 0.1                        # Fläche ist weg
    assert hp[N // 2, 50:80].max() > 0.3                   # Kante bei Spalte 64 bleibt


# ---------- Aufgabe 3 ----------
def test_crop_kspace(phantom):
    k = to_kspace(phantom)
    c = crop_kspace(k, 64)
    assert c.shape == (64, 64)
    assert c[32, 32] == k[N // 2, N // 2]
    assert c[0, 0] == k[N // 2 - 32, N // 2 - 32]
    with pytest.raises(ValueError):
        crop_kspace(k, 300)


def test_crop_keeps_brightness(square):
    small = to_image(crop_kspace(to_kspace(square), 64))
    assert small.shape == (64, 64)
    assert small.mean() == pytest.approx(square.mean(), rel=0.1)


def test_zero_fill(phantom):
    k64 = crop_kspace(to_kspace(phantom), 64)
    z = zero_fill(k64, 256)
    assert z.shape == (256, 256)
    assert z[N // 2, N // 2] == k64[32, 32]
    assert np.count_nonzero(z) == np.count_nonzero(k64)    # nur Nullen dazugekommen
    assert np.array_equal(crop_kspace(z, 64), k64)         # dieselbe Information wie vorher
    with pytest.raises(ValueError):
        zero_fill(k64, 32)


def test_edge_width_linear_ramp():
    prof = [0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1]
    # 10 % bei Index 2,4 · 90 % bei Index 5,6 -> 3,2 Pixel × 2 mm
    assert edge_width(prof, 2.0) == pytest.approx(6.4)
    assert edge_width([5, 5, 7, 9, 9], 1.0) == pytest.approx(1.6)  # lo/hi aus erstem/letztem Wert


def test_zero_filling_is_not_resolution(square):
    k = to_kspace(square)
    k64 = crop_kspace(k, 64)
    true256 = edge_width(center_profile(to_image(k)), FOV_MM / 256)
    zf256 = edge_width(center_profile(to_image(zero_fill(k64, 256))), FOV_MM / 256)
    zf1024 = edge_width(center_profile(to_image(zero_fill(k64, 1024))), FOV_MM / 1024)
    assert zf256 > 3 * true256                     # 1-mm-Pixel, aber keine 1-mm-Auflösung
    assert zf1024 == pytest.approx(zf256, rel=0.1)  # noch feineres Raster bringt nichts mehr
