"""Original-space checks for terminal NNLS rows in SPA fits and projections."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from supervised_nmf import FeatureSPA, NMFClassifier, _nnls


X = np.column_stack((np.eye(4), [0., 0., 3., 1.]))
QUERY = np.array([0., 0., 3., 1., 1.])
OPTIMUM = np.array([0., 0., 6 / 11, 2 / 11])


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
def test_small_integer_projection_is_independent_of_batch_boundary(solver):
    # X X.T is positive definite. This feasible stationary point is unique.
    np.testing.assert_allclose(X @ (X.T @ OPTIMUM - QUERY), 0, atol=1e-15)
    spa = FeatureSPA(4, projection_solver=solver).fit(X)
    np.testing.assert_array_equal(spa.components_, X)
    for n in (1, 31, 32, 33):
        z = spa.transform(np.tile(QUERY, (n, 1)))
        np.testing.assert_allclose(z, np.tile(OPTIMUM, (n, 1)), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("head", ["knn", "linear_svm", "logistic"])
def test_same_fitted_head_predicts_the_class_of_the_exact_projection(head):
    model = NMFClassifier(4, classifier=head, screening="none", n_neighbors=1,
                          random_state=42).fit(X, [0, 0, 1, 1])
    assert model.classifier_.predict(OPTIMUM[None, :])[0] == 1
    for n in (31, 32):
        np.testing.assert_array_equal(model.predict(np.tile(QUERY, (n, 1))), np.ones(n))


def test_basis_fit_checks_non_anchor_column_in_original_space():
    data = np.eye(5)
    data[:, -1] = [0, 0, 5, 5, 1]
    data[-1] = [0, 0, 3, .25, 1]
    spa = FeatureSPA(4).fit(data)
    optimum = np.array([0., 0., 73 / 161, 744 / 161])
    np.testing.assert_allclose(spa.components_[:, 4], optimum[spa.anchor_indices_], atol=1e-13)
    residual = spa.fit_coordinates_ @ spa.components_[:, 4] - data[:, 4]
    assert residual @ residual == pytest.approx(3721 / 161)


@pytest.mark.parametrize("route", ["scipy", "short", "rejected", "block", "qr_tail"])
def test_corrupt_success_cannot_escape_terminal_fallback(monkeypatch, route):
    design = np.eye(5, 2)
    rows = np.zeros((33 if route == "qr_tail" else 32, 5))
    rows[:, :2] = [2, 1]
    if route == "short":
        rows = rows[:1]
    recoveries = []
    raw, bvls = _nnls.nnls, _nnls.lsq_linear

    def corrupt(a, b, *, maxiter):
        if a.shape == (2, 2):
            # Reject only the reduced QR tail.
            if b[0] == 3:
                return np.zeros(2), 0.
            return raw(a, b, maxiter=maxiter)
        assert maxiter == 19
        return np.array([1., 2.]), 0.

    def recover(a, b, **kw):
        recoveries.append(kw["max_iter"])
        return bvls(a, b, **kw)

    def reject_first(a, b, x, **kwargs):
        return np.arange(b.shape[1]) != 0

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("block failed")

    monkeypatch.setattr(_nnls, "nnls", corrupt)
    monkeypatch.setattr(_nnls, "lsq_linear", recover)
    if route == "rejected":
        monkeypatch.setattr(_nnls, "_qualified_rows", reject_first)
    if route == "block":
        monkeypatch.setattr(_nnls, "_batched_block", fail)
    if route == "qr_tail":
        rows[-1, 0] = 3
    solver = {"qr_tail": "qr", "scipy": "scipy"}.get(route, "auto")
    z = _nnls.project_nnls(design, rows, solver=solver, batch_size=32, maxiter=19)
    np.testing.assert_allclose(z, rows[:, :2], atol=1e-14)
    assert recoveries == [19] * (32 if route in ("block", "scipy") else 1)


@pytest.mark.parametrize("span", [False, True])
@pytest.mark.parametrize("failure", ["primary", "cap", "incorrect", "unsuccessful"])
def test_no_unverified_basis_retry_after_solver_or_recovery_failure(monkeypatch, span, failure):
    data = np.eye(3)
    if span:
        data[0, 1] = 1e-300
    model = FeatureSPA(3).fit(data)
    calls = []

    def primary(a, b, *, maxiter):
        calls.append(maxiter)
        if failure == "primary":
            raise FloatingPointError("primary error")
        if failure == "cap":
            raise RuntimeError("iterations exhausted")
        return np.zeros(3), 0.

    def recovery(a, b, **kwargs):
        assert kwargs["max_iter"] == 9
        return SimpleNamespace(success=failure != "unsuccessful",
                               x=b if failure == "unsuccessful" else np.zeros(3))

    monkeypatch.setattr(_nnls, "nnls", primary)
    monkeypatch.setattr(_nnls, "lsq_linear", recovery)
    error, message = {"primary": (FloatingPointError, "primary error"),
                      "cap": (RuntimeError, "iterations exhausted")}.get(
                          failure, (FloatingPointError, "optimality"))
    with pytest.raises(error, match=message):
        model.fit(data)
    assert calls == [None] * (1 if failure in ("primary", "cap") else 3)
    with pytest.raises(NotFittedError):
        model.transform(data)


def test_signed_and_disjoint_solutions_stay_unchanged(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("verified solution was retried")

    monkeypatch.setattr(_nnls, "lsq_linear", unexpected)
    design = np.array([[1., 0.], [0., -2.], [0., 0.]])
    rows = np.array([[0., 0., 3.], [1., -4., 0.], [-2., 1., 0.]])
    np.testing.assert_array_equal(_nnls.project_nnls(design, rows), [[0, 0], [1, 2], [0, 0]])


@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_correction_preserves_small_independent_column_and_cap(monkeypatch, exponent):
    design = np.ldexp(np.diag([1., 1e-16]), exponent)
    rows = np.ldexp([[1., 1e-16]], exponent)
    attempts = []

    def wrong(a, b, *, maxiter):
        attempts.append(maxiter)
        return np.array([1., 0.]), 0.

    monkeypatch.setattr(_nnls, "nnls", wrong)
    z = _nnls.project_nnls(design, rows, maxiter=2)
    np.testing.assert_allclose(z, [[1., 1.]])
    assert attempts == [2]


@pytest.mark.parametrize("anchor,other", [(-600, 320), (600, -320)])
def test_wide_basis_retry_checks_in_representable_units(monkeypatch, anchor, other):
    # Either a zero or an infinite unscaled squared norm would make a
    # direct check of the first column unreliable.
    from supervised_nmf.decomposition import _fit_basis

    data = np.array([[2.**anchor, 2.**other]])
    monkeypatch.setattr(_nnls, "nnls", lambda *a, **kw: (np.zeros(1), 0.))
    basis = _fit_basis(data[:, :1], data, None)
    np.testing.assert_array_equal(basis, [[1., 2.**(other - anchor)]])


@pytest.mark.parametrize("solver", ["auto", "scipy", "qr", "batched"])
def test_reference_check_uses_requested_block_bound(monkeypatch, solver):
    sizes = []
    check = _nnls._scipy_optimal

    def observed(a, b, x, *, common_scale=False, **options):
        assert common_scale
        sizes.append(len(b))
        return check(a, b, x, common_scale=common_scale, **options)

    monkeypatch.setattr(_nnls, "_scipy_optimal", observed)
    # A zero column forces reference fallback even with explicit batching.
    _nnls.project_nnls(np.diag([1., 0.]), np.ones((7, 2)), solver=solver, batch_size=2)
    assert sizes == [2, 2, 2, 1]


def test_strict_check_shortcuts_only_bounded_complete_blocks(monkeypatch):
    # The proof for the shortcut depends on these input bounds.
    assert _nnls._MIN_EXPONENT >= -450 and _nnls._MAX_EXPONENT <= 450
    assert _nnls._MAX_SCALED_DIMENSION <= 2**32
    full_checks = []
    einsum = np.einsum

    def observe(subscripts, *args, **kwargs):
        if subscripts == "ij,ij->j":
            full_checks.append(subscripts)
        return einsum(subscripts, *args, **kwargs)

    monkeypatch.setattr(np, "einsum", observe)
    cap = 2.0**32
    design = np.eye(2)
    for value in (np.nextafter(cap, 0.), cap, np.nextafter(cap, np.inf)):
        rows = np.array([[value, 0.], [0., 0.]])
        np.testing.assert_array_equal(_nnls.project_nnls(design, rows, solver="scipy"), rows)
        assert len(full_checks) == int(value > cap)

    # The middle row needs the rounding allowance. Only the last row fails.
    x = 1. + np.array([[0.], [1.02e-12], [1.1e-12]])
    verified = _nnls._scipy_optimal(np.eye(1), np.ones_like(x), x, common_scale=True)
    np.testing.assert_array_equal(verified, [True, True, False])
    assert len(full_checks) == 2


def test_signed_cancellation_cannot_hide_overflow_in_the_full_check():
    design = np.array([[2.**449, -2.**449]])
    solution = np.full((1, 2), 2.**200)
    # The gradient vanishes, but the absolute product overflows.
    assert not _nnls._scipy_optimal(design, np.zeros((1, 1)), solution, common_scale=True)[0]


def test_recovery_and_wide_basis_keep_the_full_check(monkeypatch):
    checks = []
    check = _nnls._scipy_optimal

    def observed(a, b, x, *, common_scale=False, **options):
        checks.append(common_scale)
        return check(a, b, x, common_scale=common_scale, **options)

    monkeypatch.setattr(_nnls, "_scipy_optimal", observed)
    monkeypatch.setattr(_nnls, "nnls", lambda *args, **kw: (np.zeros(1), 0.))
    for a, b, expected in [(1., 1., [True, False]), (2.**600, 2.**-320, [False, False])]:
        checks.clear()
        result = _nnls.project_nnls([[a]], [[b]], solver="scipy", _basis_fit=True)
        np.testing.assert_array_equal(result, [[b / a]])
        assert checks == expected

    # Outside the common range the cross scale can hide actual overlap.
    assert not check(np.array([[1., 2.**-1030]]), np.ones((1, 1)), np.array([[1., 0.]]))[0]


def test_subnormal_cross_product_does_not_disqualify_an_exact_anchor():
    data = np.array([[1., 2.**-1030], [0., 1.]])
    spa = FeatureSPA(2).fit(data)
    np.testing.assert_allclose(spa.components_[:, spa.anchor_indices_], np.eye(2), atol=1e-14)


def test_worker_observation_requires_the_standard_recovery_solver(monkeypatch):
    from supervised_nmf import _projection

    args = (np.eye(2), np.ones((2, 2)), "scipy", None, 256, 1)

    def observable():
        return _projection._observable_projection_job(
            _projection._QR_STANDARD_BLOCK, args, {}, in_worker=True)

    assert observable()
    monkeypatch.setattr(_nnls, "lsq_linear", lambda *a, **kw: None)
    assert not observable()
