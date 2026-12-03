import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
from data_08 import ALL_COLUMNS, BASELINE, make_cohort, make_labs, make_noise  # noqa: E402
from leakage import (baseline_join, build_pipeline, find_proxies, n_future,  # noqa: E402
                     selection_cv_auc, univariate_auc)


@pytest.fixture(scope="module")
def noise():
    return make_noise()


@pytest.fixture(scope="module")
def cohort():
    return make_cohort()


@pytest.fixture(scope="module")
def labs(cohort):
    return make_labs(cohort)


# ---------- Aufgabe 1: Feature-Selektion vor vs. im Fold ----------
def test_pipeline_steps():
    pipe = build_pipeline(k=7)
    assert isinstance(pipe, Pipeline)
    assert list(pipe.named_steps) == ["select", "scale", "model"]
    assert pipe.named_steps["select"].k == 7
    assert pipe.named_steps["model"].__class__.__name__ == "LogisticRegression"


def test_leaky_cv_is_too_good(noise):
    X, y = noise
    auc = selection_cv_auc(X, y, k=20, leaky=True)
    assert isinstance(auc, float)
    # 2000 Merkmale reines Rauschen – trotzdem „fast perfekt“: das ist der Leak
    assert auc > 0.9


def test_honest_cv_is_chance(noise):
    X, y = noise
    auc = selection_cv_auc(X, y, k=20, leaky=False)
    assert isinstance(auc, float)
    assert auc < 0.7
    # über mehrere Rausch-Datensätze im Mittel um 0,5 (einzelne Werte streuen stark, n = 60!)
    mean = np.mean([selection_cv_auc(*make_noise(seed=s), k=20) for s in range(5)])
    assert 0.3 < mean < 0.7


def test_leak_gap_and_reproducible(noise):
    X, y = noise
    leaky = selection_cv_auc(X, y, k=20, leaky=True)
    honest = selection_cv_auc(X, y, k=20)
    assert leaky - honest > 0.4
    assert selection_cv_auc(X, y, k=20, seed=3) == selection_cv_auc(X, y, k=20, seed=3)


# ---------- Aufgabe 2: Zielvariablen-Proxys ----------
def test_univariate_auc_shape(cohort):
    s = univariate_auc(cohort, ALL_COLUMNS)
    assert isinstance(s, pd.Series)
    assert set(s.index) == set(ALL_COLUMNS)
    assert s.is_monotonic_decreasing                       # absteigend sortiert
    assert ((s >= 0.5) & (s <= 1.0)).all()                 # Richtung egal: max(AUC, 1 − AUC)
    assert np.isfinite(s["fgf23_log"])                     # fgf23_log hat NaN – trotzdem eine Zahl


def test_univariate_auc_direction(cohort):
    # Phosphat ist bei Ereignis NIEDRIGER – die Trennschärfe zählt trotzdem
    s = univariate_auc(cohort, ["phosphate"])
    assert s["phosphate"] > 0.6


def test_find_proxies(cohort):
    assert find_proxies(cohort, ALL_COLUMNS) == ["sono_grad_m24", "citrat_therapie"]
    assert find_proxies(cohort, BASELINE) == []            # echte Baseline-Prädiktoren sind nicht „zu gut“
    assert "fgf23_log" in find_proxies(cohort, ALL_COLUMNS, threshold=0.75)


# ---------- Aufgabe 3: Zukunftswerte beim Join ----------
def test_backward_join_no_future(cohort, labs):
    j = baseline_join(cohort, labs)
    assert len(j) == len(cohort)
    assert (j["patient_id"].to_numpy() == cohort["patient_id"].to_numpy()).all()   # Reihenfolge erhalten
    assert {"lab_date", "phosphate_lab"} <= set(j.columns)
    assert n_future(j) == 0
    gap = (j["index_date"] - j["lab_date"]).dt.days.dropna()
    assert gap.between(0, 30).all()
    assert j["phosphate_lab"].isna().sum() == 115            # außerhalb des Fensters → NaN, Zeile bleibt


def test_nearest_join_leaks(cohort, labs):
    back = baseline_join(cohort, labs, direction="backward")
    near = baseline_join(cohort, labs, direction="nearest")
    assert n_future(near) > 50                               # trotz tolerance: Werte NACH dem index_date
    auc_back = univariate_auc(back, ["phosphate_lab"]).iloc[0]
    auc_near = univariate_auc(near, ["phosphate_lab"]).iloc[0]
    assert auc_near > auc_back + 0.08                        # die Zukunft „verbessert“ den Prädiktor


def test_join_small_example():
    c = pd.DataFrame({"patient_id": [1, 2, 3],
                      "index_date": pd.to_datetime(["2022-03-10", "2022-03-10", "2022-03-10"])})
    l = pd.DataFrame({"patient_id": [1, 1, 2, 2, 3],
                      "lab_date": pd.to_datetime(["2022-03-10", "2022-03-01", "2022-01-01", "2022-03-12",
                                                  "2022-02-08"]),
                      "phosphate_lab": [0.70, 0.80, 0.90, 0.60, 1.00]})
    j = baseline_join(c, l, tolerance_days=30)
    assert j["phosphate_lab"].tolist()[0] == 0.70            # Abnahme am index_date zählt
    assert np.isnan(j["phosphate_lab"].tolist()[1])          # 68 Tage zurück: zu alt; 12.03. liegt in der Zukunft
    assert j["phosphate_lab"].tolist()[2] == 1.00            # genau 30 Tage zurück: noch im Fenster
    assert n_future(baseline_join(c, l, direction="nearest", tolerance_days=30)) == 1
