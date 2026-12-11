"""Report and checkpoint behavior when a guarded numerical call rejects overlap."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import warnings

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import ConcurrentOperationError, evaluation, study
from supervised_nmf._concurrency import native_state_guard, shared_state_guard, warning_state_guard
from supervised_nmf.validation import build_cv_folds


def _in_worker(operation, *args, **kwargs):
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(operation, *args, **kwargs).result(timeout=5)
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
                    reason="Requires process-wide warning capture")
def test_provenance_inventory_owns_only_warning_state(monkeypatch):
    calls = []
    sentinel = RuntimeWarning("inventory warning")

    def inventory():
        calls.append(1)
        warnings.warn(sentinel, stacklevel=1)
        return []

    monkeypatch.setattr(evaluation, "threadpool_info", inventory)
    with warning_state_guard(), warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with pytest.raises(ConcurrentOperationError):
            _in_worker(evaluation.provenance)
        assert not calls and not captured
    with native_state_guard(), pytest.warns(RuntimeWarning) as delivered:
        assert _in_worker(evaluation.provenance)["threadpools"] == []
    assert len(calls) == 1 and delivered[0].message is sentinel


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


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Requires process-wide sklearn warning capture")
@pytest.mark.parametrize("splitter_type", [GroupKFold, StratifiedKFold])
@pytest.mark.parametrize("count", [{}, {"cv": 3}], ids=["inferred", "explicit"])
def test_supplied_splitter_can_retry_same_iterator_after_contention(data, splitter_type, count):
    X, y = data
    groups = np.repeat(np.arange(6), 2) if splitter_type is GroupKFold else None
    splitter = splitter_type(n_splits=3)
    expected = list(splitter.split(X, y, groups))
    pending = splitter.split(X, y, groups)

    with warnings.catch_warnings(record=True) as delivered:
        warnings.simplefilter("always", UserWarning)
        filters = warnings.filters
        entries = filters.copy()
        with warning_state_guard(), warnings.catch_warnings(record=True):
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(ConcurrentOperationError):
                _in_worker(build_cv_folds, X, y, groups=groups, folds=pending, **count)
        actual = build_cv_folds(X, y, groups=groups, folds=pending, **count)
        assert warnings.filters is filters and warnings.filters == entries
        sentinel = UserWarning("after fold retry")
        warnings.warn(sentinel, stacklevel=1)
        assert any(item.message is sentinel for item in delivered)

    for (train, valid), (expected_train, expected_valid) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(valid, expected_valid)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Requires process-wide sklearn warning capture")
@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("count", [{}, {"cv": 3}], ids=["inferred", "explicit"])
def test_materialized_folds_can_overlap_but_subclass_hooks_are_guarded(data, container, count):
    X, y = data
    pairs = container(StratifiedKFold(n_splits=3).split(X, y))
    calls = []

    class CustomFolds(container):
        def __iter__(self):
            calls.append("iter")
            return self._yield_pairs()

        def _yield_pairs(self):
            with pytest.raises(ConcurrentOperationError):
                _in_worker(build_cv_folds, X, y)
            yield from super().__iter__()

        def __len__(self):
            calls.append("len")
            return super().__len__()

    custom = CustomFolds(pairs)
    with warning_state_guard():
        assert len(_in_worker(build_cv_folds, X, y, folds=pairs, **count)) == 3
        with pytest.raises(ConcurrentOperationError):
            _in_worker(build_cv_folds, X, y, folds=custom, **count)
        assert calls == []
    assert len(build_cv_folds(X, y, folds=custom, **count)) == 3
    assert "iter" in calls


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
