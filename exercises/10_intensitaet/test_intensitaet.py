import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_10 import Q_LANDMARKS, make_cohort, make_subject  # noqa: E402
from intensitaet import (apply_landmarks, brain_stats, clip_percentiles, fit_landmarks,  # noqa: E402
                         normalize_split, zscore)

# Fixtures erzeugen nur Daten – keine Gerüstfunktionen (sonst Setup-Errors statt Fehlschlägen auf main)


@pytest.fixture(scope="module")
def cohort():
    return make_cohort()


@pytest.fixture(scope="module")
def subj():
    return make_subject("A", seed=1)


@pytest.fixture(scope="module")
def hot():
    return make_subject("A", seed=1, hotspot=True)


def _train_ids(cohort):
    return [s["id"] for s in cohort if int(s["id"][1:]) <= 4]


# ---------- Aufgabe 1 ----------
def test_brain_stats_only_mask():
    vol = np.full((4, 4, 2), 1e6)  # Hintergrund absurd hell
    mask = np.zeros_like(vol, dtype=bool)
    mask[1:3, 1:3, :] = True
    vol[mask] = np.arange(8, dtype=float)  # 0 … 7
    st = brain_stats(vol, mask)
    assert set(st) == {"mean", "std", "p1", "p99"}
    assert st["mean"] == pytest.approx(3.5)
    assert st["std"] == pytest.approx(np.std(np.arange(8)))  # ddof=0 wie numpy
    assert st["p1"] == pytest.approx(np.percentile(np.arange(8), 1))
    assert st["p99"] == pytest.approx(np.percentile(np.arange(8), 99))


def test_zscore_mean0_std1_background0(subj):
    vol, mask = subj
    z = zscore(vol, mask)
    assert z.shape == vol.shape
    assert z[mask].mean() == pytest.approx(0, abs=1e-9)
    assert z[mask].std() == pytest.approx(1, abs=1e-9)
    assert np.all(z[~mask] == 0)


def test_zscore_ignores_background(subj):
    vol, mask = subj
    other = vol.copy()
    other[~mask] = 5000.0  # anderer Hintergrund (z. B. andere Rauschschwelle)
    np.testing.assert_allclose(zscore(vol, mask)[mask], zscore(other, mask)[mask])


def test_zscore_removes_gain_and_offset(subj):
    vol, mask = subj
    np.testing.assert_allclose(zscore(vol, mask)[mask], zscore(2.7 * vol + 300, mask)[mask], atol=1e-9)


def test_clip_percentiles(hot):
    vol, mask = hot
    before = vol.copy()
    out = clip_percentiles(vol, mask, 1, 99)
    np.testing.assert_array_equal(vol, before)          # Eingabe unverändert
    np.testing.assert_array_equal(out[~mask], vol[~mask])  # Hintergrund unverändert
    lo, hi = np.percentile(vol[mask], [1, 99])
    assert out[mask].min() == pytest.approx(lo)
    assert out[mask].max() == pytest.approx(hi)
    assert out[mask].max() < 0.2 * vol[mask].max()      # Hotspot ist weg


def test_clip_then_zscore_is_robust_to_hotspot(subj, hot):
    # gleicher Kopf, einmal mit 6 Hotspot-Voxeln: ohne Clipping verschiebt sich die z-Skala deutlich
    (v0, m0), (v1, m1) = subj, hot
    q = 90
    plain = abs(np.percentile(zscore(v1, m1)[m1], q) - np.percentile(zscore(v0, m0)[m0], q))
    clipped = abs(np.percentile(zscore(clip_percentiles(v1, m1), m1)[m1], q)
                  - np.percentile(zscore(clip_percentiles(v0, m0), m0)[m0], q))
    assert plain > 0.3
    assert clipped < 0.05


# ---------- Aufgabe 2 ----------
def test_fit_landmarks_is_mean_of_percentiles(cohort):
    sub = cohort[:4]
    lm = fit_landmarks([s["volume"] for s in sub], [s["mask"] for s in sub], Q_LANDMARKS)
    expected = np.mean([np.percentile(s["volume"][s["mask"]], Q_LANDMARKS) for s in sub], axis=0)
    assert np.asarray(lm).shape == (len(Q_LANDMARKS),)
    np.testing.assert_allclose(lm, expected)
    assert np.all(np.diff(lm) > 0)


def test_fit_landmarks_empty_raises():
    with pytest.raises(ValueError):
        fit_landmarks([], [], Q_LANDMARKS)


def test_apply_landmarks_maps_percentiles(cohort):
    sub = cohort[:4]
    lm = fit_landmarks([s["volume"] for s in sub], [s["mask"] for s in sub], Q_LANDMARKS)
    s = cohort[14]  # Standort C, nicht im Fit
    before = s["volume"].copy()
    out = apply_landmarks(s["volume"], s["mask"], lm, Q_LANDMARKS)
    np.testing.assert_array_equal(s["volume"], before)
    assert np.all(out[~s["mask"]] == 0)
    np.testing.assert_allclose(np.percentile(out[s["mask"]], Q_LANDMARKS), lm, rtol=1e-3)


def test_apply_landmarks_is_monotone(cohort):
    s = cohort[0]
    lm = np.array([0.0, 10, 20, 50, 80, 90, 100])
    out = apply_landmarks(s["volume"], s["mask"], lm, Q_LANDMARKS)
    order = np.argsort(s["volume"][s["mask"]], kind="stable")
    assert np.all(np.diff(out[s["mask"]][order]) >= -1e-9)  # Rangfolge der Voxel bleibt erhalten


def test_landmarks_fix_nonlinear_site(cohort):
    # Standort C ist gamma-verzerrt: z-Score (linear) gleicht das nicht aus, Landmarken schon
    lm = fit_landmarks([s["volume"] for s in cohort[:4]], [s["mask"] for s in cohort[:4]], Q_LANDMARKS)

    def site_spread(f):
        p90 = {site: np.mean([np.percentile(f(s)[s["mask"]], 90) for s in cohort if s["site"] == site])
               for site in "ABC"}
        p10 = {site: np.mean([np.percentile(f(s)[s["mask"]], 10) for s in cohort if s["site"] == site])
               for site in "ABC"}
        contrast = [p90[k] - p10[k] for k in "ABC"]
        return (max(contrast) - min(contrast)) / np.mean(contrast)

    z_spread = site_spread(lambda s: zscore(s["volume"], s["mask"]))
    lm_spread = site_spread(lambda s: apply_landmarks(s["volume"], s["mask"], lm, Q_LANDMARKS))
    assert z_spread > 0.05
    assert lm_spread < 0.01


# ---------- Aufgabe 3 ----------
def test_normalize_split_returns_all(cohort):
    train = _train_ids(cohort)
    lm, norm = normalize_split(cohort, train, Q_LANDMARKS)
    assert set(norm) == {s["id"] for s in cohort}
    tr = [s for s in cohort if s["id"] in train]
    np.testing.assert_allclose(lm, np.mean([np.percentile(s["volume"][s["mask"]], Q_LANDMARKS) for s in tr],
                                           axis=0))


def test_normalize_split_no_leakage(cohort):
    # Werden die Testbilder verändert, darf sich an der Normalisierung der Trainingsbilder NICHTS ändern
    train = set(_train_ids(cohort))
    lm1, n1 = normalize_split(cohort, train, Q_LANDMARKS)
    changed = [dict(s, volume=s["volume"] * 10 + 500) if s["id"] not in train else s for s in cohort]
    lm2, n2 = normalize_split(changed, train, Q_LANDMARKS)
    np.testing.assert_allclose(lm1, lm2)
    for sid in train:
        np.testing.assert_allclose(n1[sid], n2[sid])


def test_normalize_split_bad_ids(cohort):
    with pytest.raises(ValueError):
        normalize_split(cohort, [], Q_LANDMARKS)
    with pytest.raises(ValueError):
        normalize_split(cohort, ["A01", "X99"], Q_LANDMARKS)
