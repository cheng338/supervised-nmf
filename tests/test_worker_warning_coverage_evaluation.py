"""Held-out reports distinguish unobserved SPA worker warnings from convergence evidence."""

import asyncio
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary


def test_synchronous_estimator_driving_an_event_loop_records_worker_handoff(fitted):
    model, query, truth = fitted
    model.set_params(projection_workers=2)

    class LoopPredictor:
        classes_ = model.classes_

        def predict(self, X):
            async def project():
                return model.predict(X)

            return asyncio.run(project())

    report = evaluate_classifier(LoopPredictor(), query, truth)
    assert report["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
    assert report["status"] == "provisional_worker_warning_coverage"


@pytest.fixture
def fitted():
    rng = np.random.default_rng(1234)
    y = np.arange(48) % 2
    X = rng.uniform(0.2, 1.0, size=(len(y), 5))
    X[:, 0] += 3 * y
    X[:, 1] += 3 * (1 - y)
    model = NMFClassifier(screening="none", solver="spa", n_components=2,
                          classifier="logistic", projection_batch_size=256).fit(X, y)
    return model, np.tile(X[:16], (32, 1)), np.tile(y[:16], 32)


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "pipeline"])
def test_only_dispatched_projections_qualify_successful_reports(fitted, wrapped):
    model, query, truth = fitted
    estimator = Pipeline([("nmf", model)]) if wrapped else model
    serial = evaluate_classifier(estimator, query, truth)
    assert serial["status"] == "valid"
    assert "projection_worker_warning_coverage" not in serial["diagnostics"]

    model.set_params(projection_workers=2)
    parallel = evaluate_classifier(estimator, query, truth)
    assert parallel["status"] == "provisional_worker_warning_coverage"
    assert parallel["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
    assert parallel["warnings"] == []
    assert parallel["metrics"] == serial["metrics"]
    np.testing.assert_array_equal(parallel["predictions"]["predicted_labels"],
                                  serial["predictions"]["predicted_labels"])
    np.testing.assert_allclose(parallel["predictions"]["positive_class_probability"],
                               serial["predictions"]["positive_class_probability"])
    summary = format_evaluation_summary({"evaluation": parallel})
    assert "Warning coverage is incomplete for SPA projection workers" in summary
    assert "| Latest projection | passed |" not in summary
    parallel["diagnostics"]["last_transform_converged"] = 1
    assert "| Latest projection | passed |" not in format_evaluation_summary(parallel)

    serial_again = evaluate_classifier(estimator, query[:-1], truth[:-1])
    assert serial_again["status"] == "valid"
    assert "projection_worker_warning_coverage" not in serial_again["diagnostics"]
    assert "| Latest projection | passed |" in format_evaluation_summary(serial_again)


@pytest.mark.parametrize("outcome", ["quiet", "warning", "failure"])
def test_two_public_calls_preserve_first_models_coverage_and_warnings(fitted, outcome):
    parallel, query, truth = fitted
    serial = NMFClassifier(screening="none", solver="spa", n_components=2,
                           classifier="logistic").fit(query[:32], truth[:32])
    parallel.set_params(projection_workers=2)
    message = "convergence warning before the scoring call"

    class TwoModelRule:
        classes_ = serial.classes_

        def predict(self, X):
            labels = parallel.predict(X)
            if outcome != "quiet":
                warnings.warn(message, ConvergenceWarning)
            return labels

        def predict_proba(self, X):
            if outcome == "failure":
                raise RuntimeError("probability call failed")
            return serial.predict_proba(X)

    report = evaluate_classifier(TwoModelRule(), query, truth)
    assert report["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
    assert report["warnings"] == ([] if outcome == "quiet" else [
        {"category": "ConvergenceWarning", "message": message}
    ])
    if outcome == "failure":
        assert report["status"] == "failed"
        assert report["error_type"] == "RuntimeError"
        assert report["error"] == "probability call failed"
        assert "metrics" not in report and "predictions" not in report
    else:
        expected = "provisional_nonconvergence" if outcome == "warning" else "provisional_worker_warning_coverage"
        assert report["status"] == expected
        np.testing.assert_array_equal(report["predictions"]["true_labels"], truth)
    summary = format_evaluation_summary(report)
    assert "Warning coverage is incomplete for SPA projection workers" in summary
    if outcome != "quiet":
        assert message in summary
