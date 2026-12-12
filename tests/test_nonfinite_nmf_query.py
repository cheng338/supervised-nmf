"""Reject invalid CD/MU query results before projection success or head dispatch."""

import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier, _mu_rowwise
from supervised_nmf.evaluation import evaluate_classifier


@pytest.fixture(scope="module", autouse=True)
def serial():
    with threadpool_limits(limits=1):
        yield


def fitted(solver="cd", policy="raw", dtype=np.float64, head="knn", mode="batch"):
    rows = np.array([[1, 2], [2, 1], [2, 2], [4, 5], [5, 4], [5, 5]], dtype=dtype)
    return NMFClassifier(
        solver=solver, screening="none", n_components=1, n_neighbors=1, random_state=42,
        nmf_input_scaling=policy, mu_projection=mode, max_iter=20, tol=0,
        classifier="knn" if head == "knn_sd" else head,
        knn_normalization="sd" if head == "knn_sd" else "none",
    ).fit(rows, [0, 0, 0, 1, 1, 1])


@pytest.mark.parametrize("solver", ["cd", "mu"])
@pytest.mark.parametrize("policy,train_dtype,query_dtype,head,bad", [
    ("raw", np.float32, np.float32, "knn", np.nan),
    ("raw", np.float32, np.float64, "knn_sd", np.inf),
    ("training_mean", np.float64, np.float32, "logistic", -np.inf),
    ("training_mean", np.float64, np.float64, "linear_svm", np.nan),
])
def test_invalid_query_precedes_head_and_preserves_fit(
        monkeypatch, solver, policy, train_dtype, query_dtype, head, bad):
    model = fitted(solver, policy, train_dtype, head)
    query = np.array([[1, 1], [4, 4]], dtype=query_dtype)
    expected = model.predict(query)
    fit_converged = model.converged_
    basis = model.decomposition_.components_.copy()
    training = model.training_coordinates_.copy()
    model.set_params(solver="mu" if solver == "cd" else "cd",
                     nmf_input_scaling="raw" if policy == "training_mean" else "training_mean")
    dtype = np.result_type(train_dtype, query_dtype)
    calls = []

    def invalid(decomposition, rows):
        calls.append(rows.dtype)
        return np.array([[1], [bad]], dtype=rows.dtype)

    def unexpected_head(coordinates):
        pytest.fail("Invalid coordinates reached the classifier or its scaler")

    with monkeypatch.context() as patch, config_context(assume_finite=True):
        patch.setattr(NMF, "transform", invalid)
        patch.setattr(model, "_head_input", unexpected_head)
        for operation in (model.transform, model.predict):
            with pytest.raises(FloatingPointError) as caught:
                operation(query)
            message = str(caught.value)
            assert solver.upper() in message and policy in message and dtype.name in message
            assert "query projection" in message.lower() and "nonfinite" in message.lower()
        report = evaluate_classifier(model, query, [0, 1])
    assert calls == [dtype] * 3
    assert report["status"] == "failed" and report["error_type"] == "FloatingPointError"
    assert "metrics" not in report and "predictions" not in report
    diagnostic = report["diagnostics"]
    assert diagnostic["last_transform_performed"] is True
    assert diagnostic["last_transform_converged"] is False
    assert diagnostic["last_transform_error"] == f"FloatingPointError: {report['error']}"
    assert diagnostic["converged"] is model.converged_ is fit_converged
    np.testing.assert_array_equal(model.decomposition_.components_, basis)
    np.testing.assert_array_equal(model.training_coordinates_, training)
    assert model.transform(query).dtype == dtype
    np.testing.assert_array_equal(model.predict(query), expected)


def test_head_failure_after_valid_projection_keeps_its_source(monkeypatch):
    model = fitted()

    def failed_head(coordinates):
        assert np.isfinite(coordinates).all()
        raise FloatingPointError("head arithmetic failed")

    monkeypatch.setattr(model.classifier_, "predict_proba", failed_head)
    report = evaluate_classifier(model, np.ones((2, 2)), [0, 1])
    assert report["status"] == "failed" and report["error"] == "head arithmetic failed"
    assert report["diagnostics"]["last_transform_converged"] is True
    assert report["diagnostics"]["last_transform_error"] is None


@pytest.mark.parametrize("action", ["ignore", "error"])
def test_convergence_warning_replay_preserves_invalid_result_error(monkeypatch, action):
    model = fitted()
    query = np.ones((2, 2))

    def capped(decomposition, rows):
        warnings.warn("projection capped", ConvergenceWarning)
        return np.full((len(rows), 1), np.nan)

    monkeypatch.setattr(NMF, "transform", capped)
    with warnings.catch_warnings():
        warnings.simplefilter(action, ConvergenceWarning)
        with pytest.raises(FloatingPointError):
            model.transform(query)
    report = evaluate_classifier(model, query, [0, 1])
    assert report["error_type"] == "FloatingPointError"
    assert report["diagnostics"]["last_transform_warnings"] == ["projection capped"]
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": "projection capped"}]


def test_input_errors_and_interrupted_solver_keep_precedence(monkeypatch):
    model = fitted()
    failure = ValueError("native projection failure")

    def interrupted(decomposition, rows):
        warnings.warn("native arithmetic warning", RuntimeWarning)
        raise failure

    monkeypatch.setattr(NMF, "transform", interrupted)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="features"):
            model.transform([[1]])
        with pytest.raises(RuntimeWarning, match="native arithmetic"):
            model.transform([[1, 2]])
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError) as caught:
            model.transform([[1, 2]])
        assert caught.value is failure


@pytest.mark.parametrize("recover", [True, False])
def test_rowwise_mu_checks_only_final_coordinates(monkeypatch, recover):
    model = fitted("mu", mode="rowwise")
    query = np.array([[1., 1.], [4., 4.]])
    native = _mu_rowwise._native_rows

    def incomplete(*args):
        output, counts, retry = native(*args)
        output[-1] = np.nan
        retry[-1] = recover
        if recover:
            counts[-1] = -1
        return output, counts, retry

    monkeypatch.setattr(_mu_rowwise, "_native_rows", incomplete)
    if recover:
        h = model.decomposition_.components_[0]
        np.testing.assert_allclose(model.transform(query)[:, 0], query @ h / (h @ h), rtol=1e-12)
    else:
        with pytest.raises(FloatingPointError, match="MU"):
            model.transform(query)


def test_historical_raw_projection_and_custom_dispatch(monkeypatch):
    model = fitted()
    del model.nmf_input_scaling, model.nmf_input_scaling_, model.nmf_input_scale_
    query = np.ones((1, 2))
    monkeypatch.setattr(NMF, "transform", lambda self, rows: np.array([[np.inf]]))
    with pytest.raises(FloatingPointError, match="raw"):
        model.transform(query)
    custom = object()
    monkeypatch.setattr(model.decomposition_, "transform", lambda rows: custom)
    assert model.transform(query) is custom
