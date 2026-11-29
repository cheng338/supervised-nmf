"""Report and checkpoint behavior when a guarded numerical call rejects overlap."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import ConcurrentOperationError, evaluation, study
from supervised_nmf._concurrency import shared_state_guard
from supervised_nmf.validation import build_cv_folds


def _in_worker(operation, *args):
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(operation, *args).result(timeout=5)
    finally:
        # A broken blocking guard must allow the owning test thread to unwind.
        pool.shutdown(wait=False)


def _nested_evaluation():
    X = np.arange(12.).reshape(6, 2)
    y = np.tile([0, 1], 3)
    model = DummyClassifier(strategy="most_frequent").fit(X, y)
    return _in_worker(evaluation.evaluate_classifier, model, X, y)


class _ContendingClassifier(DummyClassifier):
    def __init__(self, stage, full_size=12):
        super().__init__(strategy="most_frequent")
        self.stage = stage
        self.full_size = full_size

    def fit(self, X, y):
        super().fit(X, y)
        if self.stage == "fold" or (self.stage == "refit" and len(y) == self.full_size):
            _nested_evaluation()
        return self

    def predict(self, X):
        if self.stage == "predict":
            _nested_evaluation()
        return super().predict(X)


@pytest.fixture
def data():
    return np.arange(24.).reshape(12, 2), np.tile([0, 1], 6)


def test_evaluator_rejects_before_constructing_limiter(data, monkeypatch):
    X, y = data
    model = DummyClassifier().fit(X, y)
    with shared_state_guard(), monkeypatch.context() as patch:
        patch.setattr(evaluation, "threadpool_limits",
                      lambda **kwargs: pytest.fail("Constructed a competing numerical limiter"))
        with pytest.raises(ConcurrentOperationError):
            _in_worker(evaluation.evaluate_classifier, model, X, y)
    assert evaluation.evaluate_classifier(model, X, y)["status"] == "valid"


def test_evaluator_propagates_nested_contention(data):
    X, y = data
    model = _ContendingClassifier("predict").fit(X, y)
    with pytest.raises(ConcurrentOperationError):
        evaluation.evaluate_classifier(model, X, y)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Requires process-wide sklearn warning capture")
def test_evaluation_metric_and_cv_splitter_cannot_cross_warning_scopes(data, monkeypatch):
    X, y = data
    model = DummyClassifier().fit(X, y)
    metric = evaluation.precision_recall_fscore_support

    def observed_metric(*args, **kwargs):
        with pytest.raises(ConcurrentOperationError):
            _in_worker(build_cv_folds, X, y)
        return metric(*args, **kwargs)

    monkeypatch.setattr(evaluation, "precision_recall_fscore_support", observed_metric)
    assert evaluation.evaluate_classifier(model, X, y)["status"] == "valid"
    assert len(build_cv_folds(X, y)) == 5


@pytest.mark.parametrize("stage", ["fold", "refit"])
def test_calibration_propagates_contention_without_recording_scientific_failure(data, tmp_path, stage):
    X, y = data
    path = tmp_path / "cv.json"
    with pytest.raises(ConcurrentOperationError):
        evaluation.calibration_search(_ContendingClassifier(stage), {}, X, y, cv=2, checkpoint_path=path)
    report = json.loads(path.read_text())
    assert report["state"] != "completed"
    assert report["final_fit_attempts"] == []
    assert [row["status"] for row in report["candidates"][0]["folds"]] == (
        [] if stage == "fold" else ["valid", "valid"])


def test_shared_knn_study_does_not_publish_contended_fold(data, tmp_path, monkeypatch):
    X, y = data
    monkeypatch.setattr(study, "_validation_representation", lambda *args: _nested_evaluation())
    with pytest.raises(ConcurrentOperationError):
        study.calibration_knn_grid(KNeighborsClassifier(), {"n_neighbors": [1, 2]},
                                   X, y, cv=2, checkpoint_dir=tmp_path)
    assert not list((tmp_path / "folds").glob("*.json"))
    assert not (tmp_path / "report.json").exists()
    (attempt,) = (tmp_path / "attempts").glob("*.json")
    assert study._read_receipt(attempt)["attempt_error_type"] == "ConcurrentOperationError"
