"""Validation warning coverage follows eager and deferred prediction labels."""

import os
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import FeatureSPA, evaluation, projection_warning_coverage
from supervised_nmf import _calibration
from supervised_nmf._knn_execution import call_nmf_knn_head
from test_worker_warning_reporting_regression import unobserved_projection_blocks


class _ProjectedLabels:
    def __init__(self, projector, X, fail):
        self.projector = projector
        self.X = X
        self.fail = fail
        self.converted = False

    def __array__(self, dtype=None, copy=None):
        if self.converted:
            raise AssertionError("prediction labels were materialized twice")
        self.converted = True
        coordinates = self.projector.transform(self.X)
        if self.fail:
            raise ValueError("label conversion failed after projection")
        return np.asarray(coordinates[:, 0] > 1.5, dtype=np.int64 if dtype is None else dtype)


class _ProjectionClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, workers=1, eager=False, fail=False):
        self.workers = workers
        self.eager = eager
        self.fail = fail

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.projector_ = FeatureSPA(n_components=1, projection_workers=self.workers,
                                     projection_solver="scipy", projection_batch_size=256,
                                     projection_native_threads=1).fit(X)
        return self

    def predict(self, X):
        labels = _ProjectedLabels(self.projector_, X, self.fail)
        return np.asarray(labels) if self.eager else labels


@pytest.fixture
def problem():
    # Each validation fold has exactly two dispatchable 256-row blocks.
    X = np.tile([1., 2., 1., 2.], 256)[:, None]
    y = np.tile([0, 1, 0, 0], 256)
    left, right = np.arange(512), np.arange(512, 1024)
    return X, y, [(left, right), (right, left)]


@pytest.mark.parametrize("scoring, expected", [("accuracy", .75), ("balanced_accuracy", (2/3 + 1)/2)])
@unobserved_projection_blocks()
def test_deferred_labels_match_eager_handoffs_scores_and_selection(problem, tmp_path, monkeypatch, scoring, expected):
    X, y, folds = problem
    path = tmp_path / "cv.json"
    conversions = []
    materialize = _ProjectedLabels.__array__

    def observe(labels, *args, **kwargs):
        with projection_warning_coverage() as actual:
            result = materialize(labels, *args, **kwargs)
        conversions.append((actual.incomplete, result.copy()))
        return result

    monkeypatch.setattr(_ProjectedLabels, "__array__", observe)
    # Order the older false winner first. All four candidates return identical labels.
    grid = [{"workers": [workers], "eager": [eager]} for workers in (2, 1) for eager in (False, True)]
    settings = dict(cv=2, folds=folds, scoring=scoring, threads=1, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(_ProjectionClassifier(), grid, X, y, **settings).report

    assert len(conversions) == 8
    for i, (handoff, labels) in enumerate(conversions):
        assert handoff is (i < 4)
        np.testing.assert_array_equal(labels, np.tile([0, 1, 0, 1], 128))
    for candidate in report["candidates"]:
        process = candidate["parameters"]["workers"] == 2
        for fold in candidate["folds"]:
            assert fold["score"] == fold[scoring] == expected
            assert fold["warnings"] == []
            assert fold["projection_warning_coverage"] == {
                "training": "no_handoff_observed",
                "validation": "incomplete" if process else "no_handoff_observed",
            }
            assert fold["status"] == ("provisional_worker_warning_coverage" if process else "valid")
        assert candidate["valid"] is (not process)
        assert candidate["mean_score"] == (None if process else expected)
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": expected}
    assert report["selected_candidate_index"] == 2
    assert report["selected_parameters"] == {"workers": 1, "eager": False}
    assert report["selected_mean_score"] == expected
    assert evaluation.load_calibration_report(path) == report
    assert evaluation.calibration_search(_ProjectionClassifier(), grid, X, y, **settings).report == report
    assert len(conversions) == 8


@unobserved_projection_blocks()
def test_failed_materialization_keeps_the_handoff_without_publishing_a_score(problem, tmp_path):
    X, y, folds = problem
    path = tmp_path / "failed.json"
    report = evaluation.calibration_search(_ProjectionClassifier(workers=2, fail=True), {}, X, y, cv=2,
                                           folds=folds, threads=1, refit=False, checkpoint_path=path).report
    assert report["selected_candidate_index"] is None and report["provisional_score_leader"] is None
    for fold in report["candidates"][0]["folds"]:
        assert fold["projection_warning_coverage"] == {"training": "no_handoff_observed", "validation": "incomplete"}
        assert fold["status"] == "failed" and fold["error_type"] == "ValueError"
        assert fold["error"] == "label conversion failed after projection"
        assert "score" not in fold and "accuracy" not in fold
    assert evaluation.load_calibration_report(path) == report


@unobserved_projection_blocks()
def test_scorer_handoff_is_separate_and_deferred_conversion_keeps_its_timing_boundary(problem, monkeypatch):
    X, y, folds = problem
    scorer_projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                                  projection_batch_size=256, projection_native_threads=1).fit(X)
    metric = _calibration._SCORERS["accuracy"]
    metric_handoffs = []
    elapsed = 0

    def metric_with_projection(truth, predictions):
        nonlocal elapsed
        with projection_warning_coverage() as actual:
            scorer_projector.transform(X[:len(truth)])
        metric_handoffs.append(actual.incomplete)
        elapsed += 10
        return metric(truth, predictions)

    materialize = _ProjectedLabels.__array__

    def timed_conversion(labels, *args, **kwargs):
        nonlocal elapsed
        elapsed += 1
        return materialize(labels, *args, **kwargs)

    monkeypatch.setitem(_calibration._SCORERS, "accuracy", metric_with_projection)
    monkeypatch.setattr(_ProjectedLabels, "__array__", timed_conversion)
    monkeypatch.setattr(evaluation, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    report = evaluation.calibration_search(_ProjectionClassifier(), {"eager": [False, True]}, X, y,
                                           cv=2, folds=folds, threads=1, refit=False).report
    assert metric_handoffs == [True] * 4
    for candidate in report["candidates"]:
        for fold in candidate["folds"]:
            assert fold["score"] == .75 and fold["status"] == "valid"
            assert fold["projection_warning_coverage"] == {
                "training": "no_handoff_observed", "validation": "no_handoff_observed"}
            assert fold["prediction_seconds"] == (1 if candidate["parameters"]["eager"] else 0)


def _record_query_distance(left, right, *, directory):
    # Each training set contains one population. Only validation crosses populations.
    if abs(left[0] - right[0]) > 5:
        marker = Path(directory) / f"query-{os.getpid()}"
        if not marker.exists():
            marker.touch()
    return float(np.linalg.norm(left - right))


class _TreeLabels:
    def __init__(self, head, X, input_type):
        self.head = head
        self.X = X
        self.input_type = input_type

    def __array__(self, dtype=None, copy=None):
        # sklearn accepts both forms. Only ordinary array inputs qualify the
        # fitted tree's distance attribution on the package's registered query.
        query = self.X.tolist() if self.input_type == "list" else self.X
        return np.asarray(call_nmf_knn_head(self.head, query, "predict"), dtype=dtype)


class _TreeClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, directory, eager_input=None, deferred_input=None):
        self.directory = directory
        self.eager_input = eager_input
        self.deferred_input = deferred_input

    def fit(self, X, y):
        self.head_ = KNeighborsClassifier(n_neighbors=1, algorithm="ball_tree", leaf_size=4, n_jobs=2,
                                          metric=_record_query_distance, metric_params={"directory": self.directory})
        self.head_.fit(X, y)
        self.classes_ = self.head_.classes_
        return self

    def predict(self, X):
        if self.eager_input is not None:
            labels = np.asarray(_TreeLabels(self.head_, X, self.eager_input))
            if self.deferred_input is None:
                return labels
        return _TreeLabels(self.head_, X, self.deferred_input)


@pytest.mark.parametrize("eager, deferred, qualified", [
    ("array", None, True), (None, "array", True), (None, "list", False),
    ("list", "array", True), ("array", "list", True),
])
def test_knn_distance_evidence_spans_prediction_and_conversion(tmp_path, eager, deferred, qualified):
    y = np.tile([0, 1], 20)
    X = np.column_stack([np.repeat([0., 10.], 20), 5. * y])
    left, right = np.arange(20), np.arange(20, 40)
    path = tmp_path / "tree.json"
    model = _TreeClassifier(str(tmp_path), eager_input=eager, deferred_input=deferred)
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluation.calibration_search(model, {}, X, y, cv=2, folds=[(left, right), (right, left)],
                                               threads=1, refit=False, checkpoint_path=path).report
    workers = {int(p.name.split("-")[1]) for p in tmp_path.glob("query-*")}
    assert workers and os.getpid() not in workers
    for fold in report["candidates"][0]["folds"]:
        assert fold["score"] == 1 and fold["warnings"] == []
        assert fold["projection_warning_coverage"] == {
            "training": "no_handoff_observed", "validation": "no_handoff_observed"}
        if qualified:
            assert fold["knn_worker_warning_coverage"] == "potentially_incomplete"
            assert "knn_worker_warning_attribution" not in fold
            assert fold["status"] == "provisional_worker_warning_coverage"
        else:
            assert fold["knn_worker_warning_attribution"] == "unverified"
            assert "knn_worker_warning_coverage" not in fold
            assert fold["status"] == "valid"
    assert report["selected_candidate_index"] == (None if qualified else 0)
    assert evaluation.load_calibration_report(path) == report


def test_scorer_name_comparison_runs_once_outside_prediction_coverage(problem, monkeypatch):
    X, y, folds = problem
    projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                           projection_batch_size=256, projection_native_threads=1).fit(X)
    events = []
    active = False

    class ScoringName(str):
        __hash__ = str.__hash__

        def __ne__(self, other):
            if active and other == "balanced_accuracy":
                with projection_warning_coverage() as receipt:
                    projector.transform(X[:512])
                events.append(("select scorer", receipt.incomplete))
            return str.__ne__(self, other)

        def __eq__(self, other):
            if active and other == "balanced_accuracy":
                raise AssertionError("the fold changed inequality to equality")
            return str.__eq__(self, other)

    original_predict = _ProjectionClassifier.predict
    metric = _calibration._SCORERS["accuracy"]
    materialize = _ProjectedLabels.__array__

    def predict(model, rows):
        nonlocal active
        active = True
        return original_predict(model, rows)

    def convert(labels, *args, **kwargs):
        events.append("convert")
        return materialize(labels, *args, **kwargs)

    def score(truth, predictions):
        nonlocal active
        active = False
        events.append("score")
        return metric(truth, predictions)

    monkeypatch.setattr(_ProjectionClassifier, "predict", predict)
    monkeypatch.setattr(_ProjectedLabels, "__array__", convert)
    monkeypatch.setitem(_calibration._SCORERS, "accuracy", score)
    report = evaluation.calibration_search(_ProjectionClassifier(), {}, X, y, cv=2, folds=folds,
                                           threads=1, refit=False, scoring=ScoringName("accuracy")).report
    assert events == [("select scorer", True), "convert", "score"] * 2
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "valid" and fold["score"] == .75
        assert fold["projection_warning_coverage"]["validation"] == "no_handoff_observed"


def test_labels_cannot_reactivate_the_public_predict_context(problem, monkeypatch):
    X, y, folds = problem
    observed = []
    original = _ProjectionClassifier.predict

    def predict(model, rows):
        saved = copy_context()
        result = original(model, rows)

        class Labels:
            def __array__(self, dtype=None, copy=None):
                def in_saved_context():
                    with projection_warning_coverage() as receipt:
                        values = np.asarray(result, dtype=dtype)
                    observed.append(receipt.incomplete)
                    return values

                return saved.run(in_saved_context)

        return Labels()

    monkeypatch.setattr(_ProjectionClassifier, "predict", predict)
    report = evaluation.calibration_search(_ProjectionClassifier(workers=2), {}, X, y, cv=2, folds=folds,
                                           threads=1, refit=False).report
    assert observed == [True, True]
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "valid" and fold["score"] == .75
        assert fold["projection_warning_coverage"]["validation"] == "no_handoff_observed"


def test_prediction_result_lives_through_scoring_and_the_next_public_call(problem, monkeypatch):
    X, y, folds = problem
    events = []
    count = 0
    metric = _calibration._SCORERS["accuracy"]

    def predict(model, rows):
        nonlocal count
        count += 1
        number = count
        events.append(("predict", number))

        class Labels:
            def __array__(self, dtype=None, copy=None):
                events.append(("convert", number))
                return np.asarray(rows[:, 0] > 1.5, dtype=np.int64 if dtype is None else dtype)

            def __del__(self):
                events.append(("release", number))

        return Labels()

    def score(truth, labels):
        events.append(("score", count))
        return metric(truth, labels)

    monkeypatch.setattr(_ProjectionClassifier, "predict", predict)
    monkeypatch.setitem(_calibration._SCORERS, "accuracy", score)
    report = evaluation.calibration_search(_ProjectionClassifier(), {}, X, y, cv=2, folds=folds,
                                           threads=1, refit=False).report
    assert events == [("predict", 1), ("convert", 1), ("score", 1), ("predict", 2), ("release", 1),
                      ("convert", 2), ("score", 2), ("release", 2)]
    assert report["selected_mean_score"] == .75
