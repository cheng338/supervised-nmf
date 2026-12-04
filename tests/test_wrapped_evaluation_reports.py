"""Held-out reports for public sklearn wrappers of one fitted NMF."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier


@pytest.fixture(scope="module", params=["knn", "limited_logistic"])
def fitted_search(request):
    rng = np.random.default_rng(1567)
    y = np.tile([2, 7], 48)
    X = rng.uniform(0.25, 2.0, (len(y), 8))
    X[:, 0] += 4.0 * (y == 7)
    X[:, 1] += 3.0 * (y == 2)
    limited = request.param == "limited_logistic"
    estimator = NMFClassifier(
        solver="spa", n_components=2, screening="percentile", percentile=50,
        classifier="logistic" if limited else "knn", n_neighbors=3,
        logistic_max_iter=1, logistic_tol=1e-10, random_state=17,
    )
    search = GridSearchCV(
        estimator, {"n_components": [2]}, scoring="accuracy", refit=True,
        cv=StratifiedKFold(2, shuffle=True, random_state=89), n_jobs=1, error_score="raise",
    )
    with threadpool_limits(limits=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            search.fit(X[:64], y[:64])
        assert bool(search.best_estimator_.classifier_converged_) is (not limited)
        yield search, X[64:], y[64:]


def test_wrapped_reports_identify_the_fitted_head_selector_and_latest_projection(fitted_search):
    search, query, y = fitted_search
    fitted = search.best_estimator_
    pipeline = Pipeline([("nmf", fitted)])
    selected = fitted.get_support(indices=True).tolist()
    assert 0 < len(selected) < query.shape[1]
    coordinates = fitted.transform(query)
    expected_labels = fitted.classifier_.predict(coordinates)
    expected_scores = fitted.classifier_.predict_proba(coordinates)[:, 1]
    head = fitted.classifier_
    if isinstance(head, Pipeline):
        head = head.steps[-1][1]
    expected_iterations = np.asarray(head.n_iter_).tolist() if hasattr(head, "n_iter_") else None
    expected_status = "valid" if fitted.classifier_converged_ else "provisional_nonconvergence"

    direct = evaluate_classifier(fitted, query, y)
    for estimator in (pipeline, search):
        report = evaluate_classifier(estimator, query, y)
        assert report["status"] == direct["status"] == expected_status
        assert report["warnings"] == []
        assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
        assert report["metrics"] == direct["metrics"]
        assert report["data_sha256"] == direct["data_sha256"]
        diag = report["diagnostics"]
        assert diag["classifier_n_iter"] == expected_iterations
        assert diag["n_iter"] == fitted.decomposition_.n_iter_
        assert diag["classifier_converged"] is bool(fitted.classifier_converged_)
        assert diag["classifier_convergence_warnings"] == list(fitted.classifier_convergence_warnings_)
        assert diag["fitted_classifier_type"] == f"{type(head).__module__}.{type(head).__qualname__}"
        assert diag["n_selected_features"] == len(selected)
        assert diag["selected_feature_indices"] == selected
        assert diag["last_transform_performed"] is True
        assert diag["last_transform_converged"] is True
        assert diag["last_transform_error"] is None
        assert diag["last_transform_warnings"] == []
        assert diag["last_transform_seconds"] >= 0


def test_wrapped_projection_failure_and_recovery_are_call_local(fitted_search):
    search, query, y = fitted_search
    for estimator in (Pipeline([("nmf", search.best_estimator_)]), search):
        failed = evaluate_classifier(estimator, query[:, :-1], y)
        assert failed["status"] == "failed"
        assert "predictions" not in failed and "metrics" not in failed
        diag = failed["diagnostics"]
        assert diag["last_transform_performed"] is True
        assert diag["last_transform_converged"] is False
        assert diag["last_transform_error"] == f"{failed['error_type']}: {failed['error']}"
        recovered = evaluate_classifier(estimator, query, y)
        assert recovered["diagnostics"]["last_transform_error"] is None
        assert recovered["diagnostics"]["last_transform_converged"] is True
        assert diag["last_transform_converged"] is False


def test_preprocessor_probe_is_not_the_terminal_prediction(fitted_search):
    search, query, y = fitted_search
    fitted = search.best_estimator_
    calls = []

    def probe_then_raise(X):
        calls.append(fitted.predict(X[:1]))
        raise RuntimeError("preprocessing stopped before terminal dispatch")

    prefix = FunctionTransformer(probe_then_raise).fit(query)
    wrapped = Pipeline([("prefix", prefix), ("nmf", fitted)])
    report = evaluate_classifier(wrapped, query, y)
    assert len(calls) == 1
    assert report["status"] == "failed"
    assert report["error_type"] == "RuntimeError"
    assert report["error"] == "preprocessing stopped before terminal dispatch"
    assert report["diagnostics"].get("last_transform_performed") is not True


def test_fittedness_probe_is_not_the_terminal_prediction(fitted_search, monkeypatch):
    search, query, y = fitted_search
    fitted = search.best_estimator_
    wrapped = Pipeline([("nmf", fitted)])
    probes = []

    def check_fitted():
        probes.append(fitted.transform(query[:1]))
        raise RuntimeError("failure during fittedness check")

    monkeypatch.setattr(fitted, "__sklearn_is_fitted__", check_fitted, raising=False)
    report = evaluate_classifier(wrapped, query, y)
    assert len(probes) == 1 and probes[0].shape[0] == 1
    assert report["status"] == "failed"
    assert report["error_type"] == "RuntimeError"
    assert report["error"] == "failure during fittedness check"
    assert report["diagnostics"].get("last_transform_performed") is not True
    assert report["diagnostics"].get("last_transform_converged") is not True


def test_wrapped_invalid_fitted_positive_label_returns_failure(fitted_search, monkeypatch):
    search, query, y = fitted_search
    fitted = search.best_estimator_
    monkeypatch.setattr(fitted, "positive_label_", "invalid\x00")
    report = evaluate_classifier(Pipeline([("nmf", fitted)]), query, y)
    assert report["status"] == "failed"
    assert report["error_type"] == "ValueError"
    assert "NUL" in report["error"]
    assert "predictions" not in report and "metrics" not in report
