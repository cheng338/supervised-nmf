"""Held-out MU diagnostics retain per-row range-recovery caps."""

from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Barrier
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import _mu, _mu_dispatch, _mu_rowwise, _mu_updates
from supervised_nmf.evaluation import evaluate_classifier
from test_mu_projection_policy import fitted_with_basis


FIELD = "last_transform_mu_rowwise_capped_rows"


def raise_cap(message, category, *, stacklevel):
    with warnings.catch_warnings(action="error", category=category):
        warnings.warn(message, category, stacklevel=stacklevel + 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("emitter", ["recovery", "aggregate"])
def test_failure_reports_all_accepted_caps_once(dtype, emitter, monkeypatch):
    tiny = np.finfo(dtype).smallest_subnormal
    basis = np.array([[1., .25, .75], [.25, 1., .75]], dtype=dtype)
    query = np.array([[tiny, 1., .25], [.3, .8, .1], [0., 0., 0.], [tiny, .6, .75]], dtype=dtype)
    model = fitted_with_basis(basis)
    model.decomposition_.max_iter = 2
    module = _mu if emitter == "recovery" else _mu_rowwise
    monkeypatch.setattr(module, "warnings", SimpleNamespace(warn=raise_cap))
    report = evaluate_classifier(model, query, [0, 1, 0, 1], threads=1)
    diagnostics = report["diagnostics"]
    assert report["status"] == "failed" and report["error_type"] == "ConvergenceWarning"
    # One ordinary row capped before recovery began. Promotion stops on
    # the first recovered row or after both recoveries at the aggregate.
    assert diagnostics[FIELD] == (2 if emitter == "recovery" else 3)
    assert diagnostics["last_transform_mu_rowwise_query_rows"] == len(query)
    assert ("during rowwise MU projection" in report["error"]) == (emitter == "aggregate")


def test_failed_recovery_excludes_discarded_widened_cap(monkeypatch):
    dtype = np.float32
    tiny = np.finfo(dtype).smallest_subnormal
    basis = np.array([[1., .25, .75], [.25, 1., .75]], dtype=dtype) * dtype(1e20)
    query = np.array([[tiny, 1., .25], [2e-19, 2e-19, 2e-19], [.3, .8, .1]], dtype=dtype)
    model = fitted_with_basis(basis)
    model.decomposition_.max_iter = 2
    # Both widened non-tiny inputs reach the numerical cap. The first has
    # subnormal float32 output, so only the last row's counts are committed.
    wide, counts, recovery = _mu_rowwise._native_rows(
        query[1:].astype(float), basis.astype(float), 2, model.decomposition_.tol)
    assert counts.tolist() == [2, 2] and not recovery.any()
    assert np.any((wide[0] > 0) & (wide[0] < np.finfo(dtype).tiny))
    assert np.all(wide[1] >= np.finfo(dtype).tiny)
    monkeypatch.setattr(_mu, "warnings", SimpleNamespace(warn=raise_cap))
    report = evaluate_classifier(model, query, [0, 1, 0], threads=1)
    assert report["status"] == "failed" and report["error_type"] == "ConvergenceWarning"
    assert report["diagnostics"][FIELD] == 2
    assert report["diagnostics"]["last_transform_mu_rowwise_query_rows"] == len(query)


@pytest.mark.parametrize("control", ["numpy", "plain_subclasses", "custom_tolerance", "custom_limit"])
def test_cap_observation_preserves_primary_failure_and_callback_effects(control, monkeypatch):
    failures, late_calls = [], []

    class PlainTolerance(float):
        pass

    class PlainLimit(int):
        pass

    class CustomTolerance(float):
        def __gt__(self, other):
            if failures:
                late_calls.append("tol comparison")
                raise RuntimeError("a second tolerance comparison")
            return float.__gt__(self, other)

    class CustomLimit(int):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            if failures:
                late_calls.append("limit ufunc")
                raise RuntimeError("a second limit comparison")
            args = tuple(int.__int__(self) if item is self else item for item in inputs)
            return getattr(ufunc, method)(*args, **kwargs)

    tiny = np.finfo(float).smallest_subnormal
    basis = np.array([[1., .25, .75], [.25, 1., .75]])
    query = np.array([[tiny, 1., .25], [.3, .8, .1]])
    decomposition = fitted_with_basis(basis).decomposition_
    decomposition.max_iter, decomposition.tol = {
        "numpy": (np.longlong(2), np.single(1e-4)),
        "plain_subclasses": (PlainLimit(2), PlainTolerance(1e-4)),
        "custom_tolerance": (2, CustomTolerance(1e-4)),
        "custom_limit": (CustomLimit(2), 1e-4),
    }[control]

    def late_sum(*args, **kwargs):
        late_calls.append("numpy sum")
        raise RuntimeError("a second reduction")

    def promote(message, category, *, stacklevel):
        primary = category(message)
        failures.append(primary)
        monkeypatch.setattr(np, "sum", late_sum)
        raise primary

    monkeypatch.setattr(_mu, "warnings", SimpleNamespace(warn=promote))
    evidence = {}
    with pytest.raises(ConvergenceWarning) as caught:
        _mu_rowwise.transform_mu_rowwise(decomposition, query, _projection_diagnostics=evidence)
    assert len(failures) == 1 and caught.value is failures[0] and not late_calls
    assert evidence["last_transform_mu_rowwise_query_rows"] == len(query)
    # Both controls must independently permit reading the native count.
    # The recovered row was witnessed before its warning for every case.
    assert evidence[FIELD] == (2 if control in ("numpy", "plain_subclasses") else 1)


@pytest.mark.parametrize("kind", ["log", "mixed", "overflow"])
def test_recovery_cap_survives_diverted_warning(kind, monkeypatch):
    tiny = np.finfo(float).smallest_subnormal
    basis = np.array([[1., .25, .75], [.25, 1., .75]])
    query = np.array([[tiny, 1., .25], [tiny, .6, .75]])
    if kind == "mixed":
        query[1, 0] = .2
    if kind == "overflow":
        basis = np.array([[tiny, 0., 0.], [0., tiny, 0.]])
        query[:, :2] = 1.
    model = fitted_with_basis(basis)
    model.decomposition_.max_iter = 2
    reference = evaluate_classifier(model, query, [0, 1], threads=1)
    peer_messages = []

    def divert(message, category, *, stacklevel):
        barrier = Barrier(2, timeout=10)
        def peer():
            with warnings.catch_warnings(record=True, action="always", category=ConvergenceWarning) as log:
                barrier.wait()
                barrier.wait()
            return [str(w.message) for w in log]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(peer)
            barrier.wait()
            try:
                warnings.warn(message, category, stacklevel=stacklevel + 1)
            finally:
                barrier.wait()
            peer_messages.extend(future.result(timeout=10))

    monkeypatch.setattr(_mu, "warnings", SimpleNamespace(warn=divert))
    report = evaluate_classifier(model, query, [0, 1], threads=1)
    diagnostics = report["diagnostics"]
    assert diagnostics[FIELD] == (1 if kind == "overflow" else 2)
    assert diagnostics["last_transform_mu_rowwise_query_rows"] == len(query)
    assert diagnostics["last_transform_converged"] is False
    if getattr(sys.flags, "context_aware_warnings", False):
        assert not peer_messages and report["warnings"] == reference["warnings"]
    else:
        own = [w for w in reference["warnings"] if "during rowwise MU projection" in w["message"]]
        assert peer_messages == [w["message"] for w in reference["warnings"] if w not in own]
        assert report["warnings"] == own
        assert diagnostics["last_transform_warnings"] == [w["message"] for w in own]
    if kind == "overflow":
        assert report["status"] == "failed" and report["error_type"] == "FloatingPointError"
        assert report["error"] == reference["error"]
    else:
        assert report["status"] == "provisional_nonconvergence"
        assert report["predictions"] == reference["predictions"]
        assert report["metrics"] == reference["metrics"]


@pytest.mark.skipif(not _mu_dispatch.QUALIFIED_VERSION, reason="requires the package-owned native MU solver")
def test_recovery_counts_a_row_once_across_native_and_log_caps(monkeypatch):
    basis = np.array([[2. ** -520, .25, .75], [.25, 1., .75]])
    model = fitted_with_basis(basis)
    model.decomposition_.max_iter = 2
    query = np.array([[.3, .8, .1], [.2, .7, .3]])
    deliveries = []

    def retry(message, category):
        deliveries.append(str(message))
        warnings.warn(message, category)
        raise FloatingPointError("Use the established logarithmic retry")

    monkeypatch.setattr(_mu_updates, "warnings", SimpleNamespace(warn=retry))
    report = evaluate_classifier(model, query, [0, 1], threads=1)
    assert len(deliveries) == len(query)
    assert [w["message"] for w in report["warnings"]] == [m for m in deliveries for _ in range(2)]
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"][FIELD] == len(query)
