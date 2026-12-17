import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_12 import (GRADE_LABELS, N, center_profile, head_mask, make_phantom,  # noqa: E402
                     make_square, to_image, to_kspace)
from artefakte import (ghost_ratio, motion, nrmse, overshoot, severity_table,  # noqa: E402
                       truncate, undersample)

# Fixtures erzeugen nur Daten – keine Gerüstfunktionen (sonst Setup-Errors statt Fehlschlägen auf main)


@pytest.fixture(scope="module")
def phantom():
    return make_phantom()


@pytest.fixture(scope="module")
def k(phantom):
    return to_kspace(phantom)


@pytest.fixture(scope="module")
def mask():
    return head_mask()


# ---------- Aufgabe 1 ----------
def test_truncate_keeps_center_block(k):
    out = truncate(k, 64)
    assert out.shape == k.shape
    assert np.count_nonzero(out) == 64 * 64
    s = slice(N // 2 - 32, N // 2 + 32)
    assert np.array_equal(out[s, s], k[s, s])
    assert np.allclose(truncate(k, N), k)
    with pytest.raises(ValueError):
        truncate(k, N + 1)


def test_truncate_does_not_modify_input(k):
    before = k.copy()
    truncate(k, 32)
    assert np.array_equal(k, before)


def test_truncate_gibbs_overshoot():
    sq = make_square()
    prof = center_profile(to_image(truncate(to_kspace(sq), 64)))
    assert 0.06 < prof.max() - 1 < 0.11          # Gibbs: Maximum ≈ 7 % über dem wahren Plateau 1


def test_undersample_keeps_center_line(k):
    out = undersample(k, 2)
    assert out.shape == k.shape
    assert np.array_equal(out[N // 2], k[N // 2])
    assert np.all(out[N // 2 + 1] == 0)
    assert np.count_nonzero(np.any(out != 0, axis=1)) == N // 2
    assert np.allclose(undersample(k, 1), k)
    with pytest.raises(ValueError):
        undersample(k, 0)


def test_undersample_folds_copies(k, phantom):
    img = to_image(undersample(k, 2))
    expected = 0.5 * (phantom + np.roll(phantom, N // 2, axis=0))   # zwei Kopien im Abstand FOV/2
    assert np.allclose(img, expected, atol=1e-10)


def test_motion_all_lines_is_shift(k, phantom):
    img = to_image(motion(k, np.arange(N), 5))
    assert np.allclose(img, np.roll(phantom, 5, axis=0), atol=1e-10)


def test_motion_no_lines_and_untouched_lines(k):
    assert np.allclose(motion(k, np.array([], dtype=int), 5), k)
    lines = np.arange(0, N, 8)
    out = motion(k, lines, 3)
    others = np.setdiff1d(np.arange(N), lines)
    assert np.array_equal(out[others], k[others])
    assert np.allclose(np.abs(out), np.abs(k))   # nur die Phase ändert sich


def test_motion_periodic_creates_ghosts(k, phantom, mask):
    img = to_image(motion(k, np.arange(0, N, 8), 3))
    assert ghost_ratio(img, mask) > 0.015        # Signal im Hintergrund = Geister
    assert ghost_ratio(phantom, mask) == 0


# ---------- Aufgabe 2 ----------
def test_overshoot_simple():
    assert overshoot(np.array([0, 0, 0.5, 1.1, 1.0, 1.0])) == pytest.approx(0.1)
    assert overshoot(np.array([2.0, 2.0, 3.0, 4.0])) == pytest.approx(0.0)
    assert overshoot(np.array([1.0, 1.0, 3.5, 3.0])) == pytest.approx(0.25)
    assert isinstance(overshoot(np.array([0.0, 1.0])), float)


def test_ghost_ratio_and_shape_check():
    img = np.array([[1.0, 2.0], [4.0, 6.0]])
    m = np.array([[False, False], [True, True]])
    assert ghost_ratio(img, m) == pytest.approx(1.5 / 5.0)
    with pytest.raises(ValueError):
        ghost_ratio(img, np.ones((3, 3), dtype=bool))


def test_nrmse():
    ref = np.array([[0.0, 2.0], [0.0, 2.0]])
    img = ref + np.array([[0.2, -0.2], [0.2, -0.2]])
    assert nrmse(img, ref) == pytest.approx(0.1)
    assert nrmse(ref, ref) == 0
    with pytest.raises(ValueError):
        nrmse(np.zeros((2, 3)), ref)


# ---------- Aufgabe 3 ----------
@pytest.fixture(scope="module")
def images(phantom, k):
    # nutzt nur data_12 + numpy (kein Gerüst), damit main Fehlschläge statt Setup-Errors zeigt
    ky = np.arange(N) - N // 2
    kk = k.copy()
    lines = np.arange(N // 2 + 60, N)
    kk[lines] *= np.exp(-2j * np.pi * ky[lines] * 5 / N)[:, None]
    kt = np.zeros_like(k)
    s = slice(N // 2 - 32, N // 2 + 32)
    kt[s, s] = k[s, s]
    return {
        "Referenz": phantom,
        "Bewegung einmalig": to_image(kk),
        "Aliasing (R = 2)": 0.5 * (phantom + np.roll(phantom, N // 2, axis=0)),
        "Gibbs (Matrix 64)": to_image(kt),
    }


def test_severity_table_columns_and_dtype(images, phantom, mask):
    df = severity_table(images, phantom, mask)
    assert list(df.columns) == ["artefakt", "nrmse", "ghost", "grad"]
    assert len(df) == 4
    assert isinstance(df["grad"].dtype, pd.CategoricalDtype)
    assert df["grad"].cat.ordered
    assert list(df["grad"].cat.categories) == GRADE_LABELS


def test_severity_table_grades_and_order(images, phantom, mask):
    df = severity_table(images, phantom, mask)
    assert list(df["artefakt"]) == ["Aliasing (R = 2)", "Gibbs (Matrix 64)", "Bewegung einmalig", "Referenz"]
    assert list(df["grad"].astype(str)) == ["schwer", "mittel", "leicht", "keiner"]
    assert list(df.index) == [0, 1, 2, 3]
    assert df.loc[0, "nrmse"] == pytest.approx(0.1974, abs=1e-3)
    assert df.loc[3, "ghost"] == 0


def test_severity_table_boundary_left_closed(phantom, mask):
    # nrmse genau 0,04 liegt in [0,04; 0,10) = mittel, nicht leicht
    span = phantom.max() - phantom.min()
    img = phantom + 0.04 * span
    df = severity_table({"offset": img}, phantom, mask)
    assert df.loc[0, "nrmse"] == pytest.approx(0.04)
    assert str(df.loc[0, "grad"]) == "mittel"
