"""Held-out KNN warning coverage depends on the query, fitted distance and scheduler."""

import os
import sys
import warnings

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf import ConcurrentOperationError, FeatureSPA, NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary


FIELD = "knn_worker_warning_coverage"
STATUS = "provisional_worker_warning_coverage"
WORKER_MESSAGE = "warning from the fitted BallTree distance"
PARENT_MESSAGE = "warning from the KNN vote"


class RecordedDistance:
    def __init__(self, directory, noisy=False):
        self.directory = directory
        self.noisy = noisy
        self.last_pid = None

    def __call__(self, left, right):
        pid = os.getpid()
        if self.last_pid != pid and (self.directory / "armed").exists():
            self.last_pid = pid
            # Each deserialized copy shares the same first-call record per PID.
            try:
                (self.directory / f"distance-{pid}").touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                if self.noisy:
                    warnings.warn(WORKER_MESSAGE, ConvergenceWarning)
        return np.linalg.norm(left - right)


def distance_pids(directory):
    return {int(path.name.split("-")[1]) for path in directory.glob("distance-*")}


@pytest.fixture
def data():
    rng = np.random.default_rng(811)
    labels = np.arange(42) % 2
    rows = rng.uniform(.1, .4, (len(labels), 4))
    rows[:, 0] += labels
    rows[:, 1] += 1 - labels
    return rows[:32], labels[:32], rows[32:], labels[32:]


def fit_head(data, route="direct", *, metric, jobs, weights="uniform", metric_params=None):
    train, labels, _, _ = data
    settings = dict(algorithm="ball_tree", leaf_size=4, metric=metric, n_neighbors=3,
                    n_jobs=jobs, weights=weights, metric_params=metric_params)
    if route == "nmf":
        model = NMFClassifier(n_components=2, solver="spa", screening="none",
                              projection_workers=1, n_neighbors=3, knn_n_jobs=jobs).fit(train, labels)
        head = model.classifier_
        head.set_params(**settings).fit(model.training_coordinates_, labels)
    elif route == "pipeline":
        head = KNeighborsClassifier(**settings)
        model = Pipeline([("spa", FeatureSPA(n_components=2, projection_workers=1)),
                          ("knn", head)]).fit(train, labels)
    else:
        head = model = KNeighborsClassifier(**settings).fit(train, labels)
    assert head._fit_method == "ball_tree"
    return model, head


@pytest.mark.parametrize("route", ["nmf", "pipeline"])
@pytest.mark.parametrize("noisy", [False, True], ids=["quiet", "warning"])
def test_process_distance_qualifies_the_report_and_preserves_predictions(data, tmp_path, route, noisy):
    distance = RecordedDistance(tmp_path, noisy=noisy)
    model, head = fit_head(data, route, metric=distance, jobs=1)
    (tmp_path / "armed").touch()
    _, _, query, truth = data
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        serial = evaluate_classifier(model, query, truth)
        assert distance_pids(tmp_path) == {os.getpid()}
        assert FIELD not in serial["diagnostics"]
        assert serial["status"] == ("provisional_nonconvergence" if noisy else "valid")
        expected = [{"category": "ConvergenceWarning", "message": WORKER_MESSAGE}] if noisy else []
        assert serial["warnings"] == expected

        head.n_jobs = 2
        parallel = evaluate_classifier(model, query, truth)
    assert distance_pids(tmp_path) - {os.getpid()}
    assert parallel["diagnostics"].get(FIELD) == "potentially_incomplete"
    assert parallel["status"] == STATUS
    assert parallel["warnings"] == []
    assert parallel["metrics"] == serial["metrics"]
    assert parallel["predictions"] == serial["predictions"]
    assert parallel["prediction_operation"] == serial["prediction_operation"]
    assert "KNN distance callback" in format_evaluation_summary({"evaluation": parallel})


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_native_fitted_distance_and_callable_vote_do_not_qualify(data, tmp_path, metric):
    voters = []

    def weights(distances):
        voters.append(os.getpid())
        return np.ones_like(distances)

    head, _ = fit_head(data, metric=metric, jobs=2, weights=weights)
    # Mutating the public parameter does not rebuild the tree.
    head.metric = RecordedDistance(tmp_path)
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(head, *data[2:])
    assert voters and set(voters) == {os.getpid()}
    assert not distance_pids(tmp_path)
    assert report["status"] == "valid"
    assert FIELD not in report["diagnostics"]
    assert "KNN distance callback" not in format_evaluation_summary(report)


@pytest.mark.parametrize("hidden", [False, True], ids=["pyfunc", "hidden-after-fit"])
def test_fitted_python_distance_with_inherited_process_width(data, tmp_path, hidden):
    distance = RecordedDistance(tmp_path)
    head, _ = fit_head(data, metric="pyfunc", metric_params={"func": distance}, jobs=None)
    if hidden:
        head.set_params(metric="euclidean", metric_params=None)
        head.effective_metric_, head.effective_metric_params_ = "euclidean", {}
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(head, *data[2:])
    assert distance_pids(tmp_path) and os.getpid() not in distance_pids(tmp_path)
    assert report["status"] == STATUS
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"


@pytest.mark.parametrize("jobs,config", [
    (-1, {"backend": "loky", "n_jobs": 2}),
    (None, {"n_jobs": 2, "require": "sharedmem"}),
    (None, {"backend": "loky", "n_jobs": 2, "require": "sharedmem"}),
    (2, {"backend": "sequential"}),
], ids=["negative-resolves-to-one", "sharedmem", "loky-sharedmem", "sequential"])
def test_proven_inline_query_retains_parent_warning(data, tmp_path, monkeypatch, jobs, config):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    head, _ = fit_head(data, metric=RecordedDistance(tmp_path, noisy=True), jobs=jobs)
    (tmp_path / "armed").touch()
    with parallel_config(**config):
        report = evaluate_classifier(head, *data[2:])
    assert distance_pids(tmp_path) == {os.getpid()}
    assert report["status"] == "provisional_nonconvergence"
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": WORKER_MESSAGE}]
    assert FIELD not in report["diagnostics"]


@pytest.mark.parametrize("fail", [False, True], ids=["parent-warning", "parent-failure"])
def test_process_distance_preserves_parent_warning_and_failure(data, tmp_path, fail):
    warned = False

    def weights(distances):
        nonlocal warned
        if not warned:
            warnings.warn(PARENT_MESSAGE, ConvergenceWarning)
            warned = True
        if fail:
            raise RuntimeError("KNN vote failed")
        return np.ones_like(distances)

    head, _ = fit_head(data, metric=RecordedDistance(tmp_path), jobs=2, weights=weights)
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(head, *data[2:])
    assert distance_pids(tmp_path) - {os.getpid()}
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": PARENT_MESSAGE}]
    summary = format_evaluation_summary(report)
    assert "KNN distance callback" in summary and PARENT_MESSAGE in summary
    if fail:
        assert report["status"] == "failed"
        assert report["error_type"] == "RuntimeError"
        assert report["error"] == "KNN vote failed"
        assert report["error"] in summary
    else:
        assert report["status"] == "provisional_nonconvergence"


@pytest.mark.parametrize("case", ["getter-only", "unverified-prediction", "enclosing-prediction"])
def test_failed_report_excludes_knn_from_its_diagnostic_getter(data, tmp_path, case):
    model, head = fit_head(data, "nmf", metric=RecordedDistance(tmp_path), jobs=2)
    _, _, query, truth = data
    (tmp_path / "armed").touch()
    vote_pids = []
    error = "prediction stopped before the distance ran"

    class FailingVote:
        def __eq__(self, other):
            # The backend sees work, but it only runs this comparison's jobs.
            vote_pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
            raise RuntimeError(error)

        def __call__(self, distances):
            raise AssertionError("the vote should never be reached")

    class FailingEstimator:
        classes_ = model.classes_

        def predict(self, rows):
            warnings.warn(PARENT_MESSAGE, ConvergenceWarning)
            if case == "unverified-prediction":
                head.weights = FailingVote()
                try:
                    return model.predict(rows)
                finally:
                    head.weights = "uniform"
            raise RuntimeError(error)

        @property
        def n_iter_(self):
            self.getter_labels = model.predict(query)
            return 7

    failed = FailingEstimator()

    class EnclosingEstimator:
        classes_ = model.classes_

        def predict(self, rows):
            self.inner_report = evaluate_classifier(failed, rows, truth)
            return failed.getter_labels

    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        if case == "enclosing-prediction":
            enclosing = EnclosingEstimator()
            outer = evaluate_classifier(enclosing, query, truth)
            assert outer["status"] == STATUS
            assert outer["diagnostics"][FIELD] == "potentially_incomplete"
            np.testing.assert_array_equal(outer["predictions"]["predicted_labels"], failed.getter_labels)
            report = enclosing.inner_report
        else:
            report = evaluate_classifier(failed, query, truth)

    assert distance_pids(tmp_path) - {os.getpid()}
    assert report["status"] == "failed"
    assert (report["error_type"], report["error"]) == ("RuntimeError", error)
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": PARENT_MESSAGE}]
    assert "predictions" not in report and "metrics" not in report
    diagnostics = report["diagnostics"]
    assert diagnostics["n_iter"] == 7
    assert FIELD not in diagnostics
    assert "KNN distance callback" not in format_evaluation_summary(report)
    if case == "unverified-prediction":
        assert len(vote_pids) == 2 and os.getpid() not in vote_pids
        assert diagnostics["knn_worker_warning_attribution"] == "unverified"
    else:
        assert "knn_worker_warning_attribution" not in diagnostics


@pytest.mark.parametrize("route", ["pipeline", "direct"])
def test_overridden_prediction_can_bypass_the_fitted_tree(data, tmp_path, monkeypatch, route):
    model, _ = fit_head(data, route, metric=RecordedDistance(tmp_path, noisy=True), jobs=2)
    (tmp_path / "armed").touch()
    calls = []

    def labels(rows):
        calls.append("labels")
        return np.zeros(len(rows), dtype=int)

    def probabilities(rows):
        calls.append("probabilities")
        return np.tile([1., 0.], (len(rows), 1))

    monkeypatch.setattr(model, "predict", labels)
    monkeypatch.setattr(model, "predict_proba", probabilities)
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(model, *data[2:])
    assert calls == ["labels", "probabilities"]
    assert not distance_pids(tmp_path)
    assert report["status"] == "valid" and report["warnings"] == []
    assert FIELD not in report["diagnostics"]
    assert "KNN distance callback" not in format_evaluation_summary(report)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="The concurrency guard applies to process-global warning filters")
def test_threading_guard_still_rejects_before_the_distance_runs(data, tmp_path):
    head, _ = fit_head(data, metric=RecordedDistance(tmp_path), jobs=2)
    (tmp_path / "armed").touch()
    with parallel_config(backend="threading", n_jobs=2):
        with pytest.raises(ConcurrentOperationError):
            evaluate_classifier(head, *data[2:])
    assert not distance_pids(tmp_path)
