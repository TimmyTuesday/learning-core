import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
from cv_pipeline import build_pipeline, cv_auc, external_auc, fold_report, make_cv  # noqa: E402
from data_07 import FEATURES, make_new_patients, make_scans  # noqa: E402

# KFold/StratifiedKFold warnen, dass sie `groups` ignorieren – genau das ist der Punkt der Übung.
pytestmark = pytest.mark.filterwarnings("ignore:The groups parameter is ignored")

KINDS = ["kfold", "stratified", "group", "stratified_group"]
NOISE = ["f1", "f2", "f3", "f4", "f5"]


@pytest.fixture(scope="module")
def scans():
    return make_scans()


@pytest.fixture(scope="module")
def new_patients():
    return make_new_patients()


# ---------- Aufgabe 1: build_pipeline ----------
def test_pipeline_steps():
    pipe = build_pipeline()
    assert isinstance(pipe, Pipeline)
    assert list(pipe.named_steps) == ["impute", "scale", "model"]
    assert pipe.named_steps["model"].__class__.__name__ == "LogisticRegression"


def test_pipeline_params():
    assert build_pipeline(C=0.1).named_steps["model"].C == 0.1
    knn = build_pipeline("knn", n_neighbors=7).named_steps["model"]
    assert knn.__class__.__name__ == "KNeighborsClassifier" and knn.n_neighbors == 7
    with pytest.raises(ValueError):
        build_pipeline("random_forest")


def test_pipeline_handles_nan(scans):
    assert scans["alp"].isna().any()
    pipe = build_pipeline().fit(scans[FEATURES], scans["event"])
    p = pipe.predict_proba(scans[FEATURES])[:, 1]
    assert np.isfinite(p).all()
    # Imputer und Scaler lernen ihre Parameter NUR aus den Trainingsdaten (fit) – Median der Trainings-ALP
    med = pipe.named_steps["impute"].statistics_[FEATURES.index("alp")]
    assert med == pytest.approx(scans["alp"].median())


# ---------- Aufgabe 2: make_cv + fold_report ----------
@pytest.mark.parametrize("kind, cls", list(zip(KINDS, [KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold])))
def test_make_cv_types(kind, cls):
    cv = make_cv(kind, k=4)
    assert isinstance(cv, cls)
    assert cv.get_n_splits() == 4


def test_make_cv_unknown():
    with pytest.raises(ValueError):
        make_cv("leave_one_out")


def test_fold_report_shape(scans):
    rep = fold_report(scans, make_cv("stratified", k=5))
    assert list(rep.columns) == ["n_test", "prevalence", "shared_patients"]
    assert len(rep) == 5
    assert rep["n_test"].sum() == len(scans), "jeder Scan genau einmal im Test-Fold"


def test_fold_report_patient_leakage(scans):
    for kind in ["kfold", "stratified"]:
        assert fold_report(scans, make_cv(kind))["shared_patients"].min() > 0, \
            f"{kind}: Scans derselben Person sollten auf Train und Test verteilt sein"
    for kind in ["group", "stratified_group"]:
        assert (fold_report(scans, make_cv(kind))["shared_patients"] == 0).all(), \
            f"{kind}: keine Person darf gleichzeitig in Train und Test sein – groups übergeben?"


def test_fold_report_stratification(scans):
    spread = {k: np.ptp(fold_report(scans, make_cv(k))["prevalence"]) for k in KINDS}
    assert spread["stratified"] < spread["kfold"]
    assert spread["stratified_group"] < spread["group"]


# ---------- Aufgabe 3: cv_auc + external_auc ----------
def test_cv_auc_keys_and_reproducible(scans):
    a = cv_auc(scans, build_pipeline(), make_cv("stratified_group", seed=1))
    b = cv_auc(scans, build_pipeline(), make_cv("stratified_group", seed=1))
    assert list(a.index) == ["mean", "sd", "min", "max"]
    pd.testing.assert_series_equal(a, b)
    assert a["min"] <= a["mean"] <= a["max"] and a["sd"] > 0
    assert 0.8 < a["mean"] < 0.95


def test_cv_auc_scanwise_is_optimistic(scans, new_patients):
    ext = external_auc(build_pipeline("knn"), scans, new_patients)
    scan_cv = cv_auc(scans, build_pipeline("knn"), make_cv("kfold"))["mean"]
    pat_cv = cv_auc(scans, build_pipeline("knn"), make_cv("stratified_group"))["mean"]
    assert 0.7 < ext < 0.9
    assert scan_cv > pat_cv + 0.1, "Scan-weise CV sollte deutlich optimistischer sein"
    assert abs(pat_cv - ext) < 0.06, "Patienten-CV sollte nahe an der AUC für neue Personen liegen"


def test_cv_auc_noise_features(scans):
    # Merkmale OHNE Signal – aber personentypisch. Scan-weise CV „findet“ trotzdem etwas.
    scan_cv = cv_auc(scans, build_pipeline("knn"), make_cv("kfold"), features=NOISE)["mean"]
    pat_cv = cv_auc(scans, build_pipeline("knn"), make_cv("stratified_group"), features=NOISE)["mean"]
    assert scan_cv > 0.7
    assert pat_cv < 0.65


def test_external_auc(scans, new_patients):
    ext = external_auc(build_pipeline(), scans, new_patients)
    assert isinstance(ext, float)
    assert 0.85 < ext < 0.95
