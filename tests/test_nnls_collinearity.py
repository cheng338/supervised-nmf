"""Coefficient accuracy on nearly dependent SPA bases and anchor matrices."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from supervised_nmf import FeatureSPA, NMFClassifier, _nnls, _nnls_exact


@pytest.mark.parametrize("rank, repeats, copies, cap", [(3, 7, 2, 8), (8, 32, 12, None)])
def test_anchor_copies_have_unit_weights_on_skewed_queries(rank, repeats, copies, cap):
    # Direct solves on disjoint columns and the default route on coupled ones.
    a = np.eye(rank)
    if rank == 8:
        a[1, 0] = .375
    a[:, 0] *= 2.**(-4 if rank == 3 else -8)
    x = np.tile(a, (repeats, copies))
    fit = FeatureSPA(rank, nnls_max_iter=cap).fit(x)
    groups = fit.anchor_indices_ % rank
    np.testing.assert_array_equal(fit.components_, np.tile(np.eye(rank)[groups], (1, copies)))
    assert fit.reconstruction_err_ == 0.

    # Each projected coordinate is the mean over its feature copies. A
    # spurious off-axis weight can consume much of the .75 coordinate.
    z = np.zeros(rank)
    z[:2] = [2.**52 * a[0, 0], .75]
    q = np.tile(z, (2, copies))
    q[1, :rank] = 0.
    q[1, rank:2*rank] *= 2.
    np.testing.assert_allclose(fit.transform(q), np.tile(z[groups], (2, 1)),
                               rtol=1e-13, atol=1e-13)


def test_three_anchor_basis_preserves_a_one_ulp_noncopy():
    # The last feature is exactly the first plus one ULP times the second.
    x = np.array([[1., 0., 0., 1.],
                  [2., 1., 0., np.nextafter(2., np.inf)],
                  [0., 0., 1., 0.]])
    fit = FeatureSPA(3).fit(x)
    np.testing.assert_array_equal(np.sort(fit.anchor_indices_), [0, 1, 2])
    expected = np.column_stack([np.eye(3), [1., np.spacing(2.), 0.]])
    np.testing.assert_array_equal(fit.components_, expected[fit.anchor_indices_])


def _problem(rank=4, power=36):
    m = 2.**power
    v = np.zeros(rank)
    v[:2] = m
    x = np.column_stack((v, v, np.eye(rank)))
    q = np.tile(x[1], (2, 1))
    q[:, :2] += (m / 65536) * np.array([[-1., 1.], [1., -1.]])
    return x, q


@pytest.mark.parametrize("head", ["knn", "linear_svm", "logistic"])
def test_swapping_identical_features_preserves_the_unique_minimizer(head):
    # The squared residual is ||z-e2||² + 2 m² (z1+z2-1)² + 2 (m/65536)².
    x, q = _problem()
    model = NMFClassifier(4, solver="spa", classifier=head, screening="none",
                          n_neighbors=1, random_state=42).fit(x, [0, 1, 0, 1])
    np.testing.assert_array_equal(model.decomposition_.components_, x)
    expected = np.tile(np.eye(4)[1], (2, 1))
    np.testing.assert_allclose(model.transform(q), expected, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(model.predict(q), [1, 1])
    np.testing.assert_array_equal(model.classifier_.predict(expected), [1, 1])


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
@pytest.mark.parametrize("power", [18, 36])
def test_refinement_uses_original_problem_across_batches_and_binary_scales(solver, power):
    x, q = _problem(power=power)
    design = np.pad(x.T, ((0, 2), (0, 0)))
    queries = np.pad(q, ((0, 0), (0, 2)))
    for n, shift in ((1, -700), (31, 0), (32, 700), (33, 0)):
        a = np.ldexp(design, shift)
        rows = np.ldexp(queries[np.arange(n) % 2], shift)
        a.setflags(write=False)
        rows.setflags(write=False)
        answer = _nnls.project_nnls(a, rows, solver=solver, batch_size=32)
        np.testing.assert_allclose(answer, np.tile(np.eye(4)[1], (n, 1)), atol=0, rtol=1e-13)


def test_column_normalization_cannot_hide_error_in_original_units():
    m, s = 3072., 2.**27
    v = np.array([m*s, m, 0., 0.])
    x = np.column_stack((v, v, np.eye(4)))
    model = NMFClassifier(4, solver="spa", screening="none", n_neighbors=1).fit(x, [0, 1, 0, 1])
    assert np.linalg.cond(x.T / x.max(axis=1)) < 1e4
    z = np.array([[1., .75, 0., 0.], [1., 1.25, 0., 0.]])
    q = z @ x
    q[:, :2] += m*s * np.array([[1., -1.], [-1., 1.]])
    np.testing.assert_allclose(model.transform(q), z, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(model.predict(q), [0, 1])


def test_basis_fit_recovers_tiny_non_anchor_weights_in_both_orders():
    x, q = _problem(rank=2)
    target = q[0] * 2.**-40
    for data in (np.column_stack((x.T, target)), np.column_stack((x.T, target))[::-1]):
        spa = FeatureSPA(2, normalize=False).fit(data)
        expected = np.array([0., 2.**-40])[spa.anchor_indices_]
        np.testing.assert_allclose(spa.components_[:, 2], expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("permutation", [[0, 1, 2], [2, 0, 1]])
def test_coupled_dependence_with_strictly_inactive_coordinate(permutation):
    # Neither pair is nearly parallel. The third column nearly equals
    # the sum of the others. At x the exact gradient is (0, 0, 1/2).
    m = 2.**34
    shared = [[m, 0., m], [0., m, m]]
    design = np.vstack([shared, shared, [1., 1., 1.], np.eye(3)])
    row = np.array([3*m/8, 7*m/8, m/8, 5*m/8, .5, .75, 1.25, 0.])
    x = np.array([.25, .75, 0.])
    answer = _nnls.project_nnls(design[:, permutation], row[None, :])
    np.testing.assert_allclose(answer[0], x[permutation], rtol=1e-13, atol=0)


def test_wide_basis_and_one_ulp_change_are_solved_on_stored_values():
    m = 2.**26
    design = np.vstack((np.eye(2), [m, m], [m, m], [0., 0.]))
    b = np.array([[.75, .25, 1.5*m, .5*m, 2.**-1000]])
    z = _nnls.project_nnls(design, b, _basis_fit=True)
    np.testing.assert_allclose(z, [[.75, .25]], atol=0, rtol=1e-13)
    design[2, 1] = np.nextafter(m, np.inf)
    z = _nnls.project_nnls(design, b, _basis_fit=True)
    np.testing.assert_allclose(z, [[.5, .5]], atol=0, rtol=1e-13)


def test_false_success_on_wrong_face_and_iteration_exhaustion(monkeypatch):
    x, q = _problem()

    def wrong_face(a, b, *, maxiter):
        return np.array([1., 0., 0., 0.]), 0.

    monkeypatch.setattr(_nnls, "nnls", wrong_face)
    # The scaled gradient check alone accepts the opposite axis.
    assert _nnls._scipy_optimal(x.T, q[:1], np.eye(4)[:1])[0]
    np.testing.assert_array_equal(_nnls.project_nnls(x.T, q[:1]), np.eye(4)[1:2])
    with pytest.raises(FloatingPointError, match="iteration budget"):
        _nnls.project_nnls(x.T, np.sum(x, axis=0, keepdims=True), maxiter=1)


def test_large_rank_keeps_zero_anchor_and_disjoint_padding_and_solves_dense_target():
    x, q = _problem(rank=65)
    rows = np.vstack([np.zeros_like(q[0]), x[0], q])
    expected = np.vstack([np.zeros(65), np.eye(65)[[0, 1, 1]]])
    z = _nnls.project_nnls(x.T, rows)
    np.testing.assert_allclose(z, expected, atol=0, rtol=1e-13)
    # The first pair has z2 - z1 = 1. All other coordinates are independent.
    m = 2**36
    t = (2*m + 1) / (1 + 4*m**2)
    z = _nnls.project_nnls(x.T, q[:1] + 1, maxiter=1000)
    np.testing.assert_allclose(z[0], np.r_[t, 1 + t, np.ones(63)], atol=0, rtol=1e-13)


def test_large_rank_recovers_exact_column_even_when_the_hint_is_wrong():
    x = np.column_stack([np.full(65, 2.**48), np.eye(65)])
    expected = np.eye(65)[1:2]
    wrong = np.eye(65)[:1]
    answer = _nnls_exact._sparse_rows(x.T, x[1:2], wrong, None)
    np.testing.assert_array_equal(answer, expected)
    spa = FeatureSPA(65, condition_limit=1e18).fit(x)
    np.testing.assert_array_equal(spa.transform(x[1:2]), expected)
    # All 65 columns share one feature. A one-ulp difference rules out
    # zero residual on the proposed axis and leaves the component too large.
    near = x[1:2].copy()
    near[0, 2] = np.nextafter(1., 2.)
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        _nnls.project_nnls(x.T, near, maxiter=1000)


def test_sparse_reduction_budgets_use_compact_support_and_sum_across_components(monkeypatch):
    # Every nonzero product underflows in float64. Column 3 is disjoint
    # from b, so its links disappear. Columns 0 and 2 still share a row
    # with b_i = 0. The last row contributes a constant residual.
    a = 2.**-600 * np.array([[1., 0., 0., 0.],
                             [0., 1., 0., 0.],
                             [0., 0., 1., 0.],
                             [1., 0., 1., 1.],
                             [0., 1., 0., 1.],
                             [0., 0., 0., 1.],
                             [0., 0., 0., 0.]])
    b = 2.**-600 * np.array([[3., 2., 3., 0., 0., 0., 1.]])
    hint = np.ones((1, 4))
    # Compact shapes (3, 2) and (2, 1) require 8 entries and 14 products.
    monkeypatch.setattr(_nnls_exact, "_MAX_RANK", 2)
    monkeypatch.setattr(_nnls_exact, "_MAX_ENTRIES", 8)
    monkeypatch.setattr(_nnls_exact, "_MAX_PRODUCTS", 14)
    answer = _nnls_exact._sparse_rows(a, b, hint, None)
    np.testing.assert_array_equal(answer, [[1., 1., 1., 0.]])
    for budget, limit in (("_MAX_ENTRIES", 7), ("_MAX_PRODUCTS", 13), ("_MAX_RANK", 1)):
        with monkeypatch.context() as patch:
            patch.setattr(_nnls_exact, budget, limit)
            with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
                _nnls_exact._sparse_rows(a, b, hint, None)


def test_sparse_reduction_keeps_hints_and_iteration_caps_per_component(monkeypatch):
    monkeypatch.setattr(_nnls_exact, "_MAX_RANK", 2)
    a = np.vstack((np.eye(4), [1., 0., 1., 0.], [0., 1., 0., 1.]))
    b = np.array([[1., 1., 1., 1., 2., 2.]])
    # Both pairs can enter their missing coordinate in one step each.
    hint = np.array([[1., 1., 0., 0.]])
    np.testing.assert_array_equal(_nnls_exact._sparse_rows(a, b, hint, 1), np.ones((1, 4)))
    hint[0, 1] = 0.
    with pytest.raises(FloatingPointError, match="iteration budget"):
        _nnls_exact._sparse_rows(a, b, hint, 1)


def test_sparse_reduction_rejects_transitive_overlap_and_signed_inputs(monkeypatch):
    monkeypatch.setattr(_nnls_exact, "_MAX_RANK", 2)
    a = np.vstack((np.eye(3), [1., 0., 1.], [0., 1., 1.]))
    b = np.array([[1., 1., 1., 0., 0.]])
    hint = np.ones((1, 3))
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        _nnls_exact._sparse_rows(a, b, hint, None)
    # A negative entry precludes the nonnegative reduction even if its
    # column or feature would otherwise have been removed.
    b[0, 2] = 0.
    a[2, 2] = -1.
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        _nnls_exact._sparse_rows(a, b, hint, None)
    a[2, 2] = 1.
    b[0, 1] = -1.
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        _nnls_exact._sparse_rows(a, b, hint, None)


@pytest.mark.parametrize("powers", [(0, 0), (600, 720), (-640, -530)])
def test_packed_higher_rank_preserves_column_units_and_duplicate_hints(powers, monkeypatch):
    rng = np.random.default_rng(901)
    design = np.ldexp(rng.uniform(.5, 1., (128, 4)), powers[0] + np.arange(4))
    targets = np.ldexp(rng.uniform(.5, 1., (18, 128)), powers[1])
    hints = rng.integers(2, size=(18, 4)).astype(float)
    targets[2:5] = targets[0]
    hints[2:4] = hints[0]
    hints[4] = 1 - hints[0]
    scales = [_nnls_exact._integers(col)[1] for col in design.T]
    packed, scale = _nnls_exact._packed_crosses(design, targets, scales)
    for row, values in zip(targets, packed):
        target, denom = _nnls_exact._integers(row)
        for col, value in zip(design.T, values):
            integers, _ = _nnls_exact._integers(col)
            assert value * denom == scale * sum(x*y for x, y in zip(target, integers))
    actual = _nnls_exact._active_set_rows(design, targets, hints, None)
    monkeypatch.setattr(_nnls_exact, "_packed_crosses", lambda *args: None)
    expected = _nnls_exact._active_set_rows(design, targets, hints, None)
    np.testing.assert_array_equal(actual, expected)


def test_repeated_target_does_not_hide_later_iteration_exhaustion():
    a = np.tile(np.eye(4), (32, 1))
    b = np.ones((16, 128))
    hints = np.ones((16, 4))
    hints[-1] = 0
    with pytest.raises(FloatingPointError, match="iteration budget"):
        _nnls_exact._active_set_rows(a, b, hints, 1)


def test_higher_rank_preparation_checks_design_bytes_and_preserves_caps():
    a = np.vstack([np.eye(3), np.zeros((2, 3))])
    b = np.ones((1, 5))
    h = np.ones((1, 3))
    previous = []
    solve = _nnls_exact._sensitive_rows
    np.testing.assert_array_equal(solve(a, b, h, None, previous), h)
    gram = previous[3]
    np.testing.assert_array_equal(solve(a.copy(), b * 2, h, 3, previous), 2*h)
    assert previous[3] is gram
    with pytest.raises(FloatingPointError, match="iteration budget"):
        solve(a, b, np.zeros_like(h), 1, previous)
    a[3, 0] = -0.
    np.testing.assert_array_equal(solve(a, b, h, None, previous), h)
    assert previous[3] is not gram
    a[0, 0] = 4.
    np.testing.assert_array_equal(solve(a, b, h, None, previous), [[.25, 1., 1.]])
    a[:, 1] = a[:, 0]
    assert solve(a, b, h, None, previous) is None
    assert not previous


def test_higher_rank_cache_cannot_skip_a_late_basis_veto(monkeypatch):
    a = np.eye(3)
    rows = np.ones((5, 3))
    values = np.zeros_like(rows)
    calls = []

    def verify(design, block, answer, **kwargs):
        calls.append(len(block))
        return np.full(len(block), len(calls) < 3)

    monkeypatch.setattr(_nnls, "_scipy_optimal", verify)
    _nnls._pair_refine(a, rows, values, 9, 2, True, "scipy", np.matmul, sensitive=True)
    assert calls == [2, 2, 1]
    assert not values.any()


def test_sparse_binary_targets_keep_exact_units_with_wide_design(monkeypatch):
    rng = np.random.default_rng(27)
    design = rng.uniform(.5, 1., size=(96, 3))
    design[0, 0] = 2.**-400
    rows = (rng.random((16, 96)) < .12).astype(float)
    rows[0] = 0.
    hints = np.ones((16, 3))
    got = _nnls_exact._active_set_rows(design, rows, hints, None)
    monkeypatch.setattr(_nnls_exact, "_binary_values", lambda _: False)
    np.testing.assert_array_equal(got, _nnls_exact._active_set_rows(design, rows, hints, None))


def test_unresolved_refinement_does_not_leave_a_fitted_model(monkeypatch):
    x, q = _problem(rank=2)
    spa = FeatureSPA(2, normalize=False).fit(np.eye(2))
    monkeypatch.setattr(_nnls_exact, "_MAX_PRODUCTS", 1)
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        spa.fit(np.column_stack((x.T, q[0] * 2.**-40)))
    with pytest.raises(NotFittedError):
        spa.transform(np.eye(2))


def test_ordinary_paths_skip_exact_products_and_condition_failure_is_conservative(monkeypatch):
    visited = []
    original = _nnls_exact._exact_rows

    def track(*args):
        visited.append(True)
        return original(*args)

    monkeypatch.setattr(_nnls_exact, "_exact_rows", track)
    a = np.vstack((np.eye(2), [1., 1.]))
    for n in (1, 32):
        _nnls.project_nnls(a, np.ones((n, 3)))
    assert not visited

    def failed(*args, **kwargs):
        raise np.linalg.LinAlgError("unavailable")

    monkeypatch.setattr(np.linalg, "cond", failed)
    x, q = _problem()
    np.testing.assert_allclose(_nnls.project_nnls(x.T, q[:1]), np.eye(4)[1:2], atol=0, rtol=1e-13)
    assert visited


def test_no_silent_loss_of_unrepresentable_coefficients():
    design = np.array([[2.**1000]])
    with pytest.raises(FloatingPointError, match="underflow"):
        _nnls_exact._exact_rows(design, np.array([[2.**-100]]), np.zeros((1, 1)), None)
    with pytest.raises(FloatingPointError, match="overflow"):
        _nnls_exact._exact_rows(np.array([[2.**-100]]), design, np.zeros((1, 1)), None)


def test_nonzero_subnormal_rounding_error_is_checked_in_original_units():
    # x1 is just below 0.75 times the smallest positive float. Rounding
    # to that float would still incur more than 33% coefficient error.
    design = np.array([[2.**312, 2.**312], [0., 2.**285], [2.**-449, 0.]])
    with pytest.raises(FloatingPointError, match="underflow"):
        _nnls.project_nnls(design, np.array([[0., 0., .375]]))
    exact = _nnls_exact._exact_rows(np.array([[2.**1000]]), np.array([[2.**-74]]),
                                   np.zeros((1, 1)), None)
    assert exact[0, 0] == 2.**-1074


def test_padded_pair_keeps_distinct_training_and_query_projections(monkeypatch):
    from fractions import Fraction

    # Simulate the work boundary with six features. Only five contribute
    # to the objective, including two where the first query is zero.
    monkeypatch.setattr(_nnls_exact, "_MAX_ENTRIES", 10)
    c = 3 * 2**53
    x = np.zeros((6, 6))
    x[:4, :5] = [[1, 0, 64, 64.5, 63.5], [0, 1, 64, 63.5, 64.5],
                 [0, 0, c, 0, 0], [0, 0, c, 1, 0]]
    # The sum and difference directions have Gram eigenvalues 24577 and 2.
    level = Fraction(64*c, 24577)
    mean = level + Fraction(64, 24577)
    expected = np.array([[level, level], [mean + Fraction(1, 4), mean - Fraction(1, 4)]],
                        dtype=float)
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn", n_neighbors=1,
                          projection_solver="batched", projection_workers=1,
                          projection_native_threads=1, knn_n_jobs=1).fit(x, [1, 0, 0, 1, 0, 0])
    assert model.decomposition_._sensitive_pair_
    np.testing.assert_array_equal(model.decomposition_.components_, x[:2])
    np.testing.assert_array_equal(model.training_coordinates_[2:4], expected)
    for solver, n in (("batched", 2), ("scipy", 2), ("auto", 32), ("qr", 32)):
        model.set_params(projection_solver=solver)
        labels = np.arange(n) % 2
        queries = x[labels + 2]
        np.testing.assert_array_equal(model.transform(queries), expected[labels])
        np.testing.assert_array_equal(model.predict(queries), labels)


@pytest.mark.parametrize("n", [1, 2])
def test_padded_weak_pair_without_training_flag_respects_cap(n, monkeypatch):
    monkeypatch.setattr(_nnls_exact, "_MAX_ENTRIES", 6)
    a = np.array([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
    t = 2.**-54
    rows = np.tile([1., t, 1., 0.], (n, 1))
    # The floating cross product can lose t. The interior solution is
    # (1 - t/3, 2t/3), whose first coordinate rounds to one.
    hint = np.tile([1., 0.], (n, 1))
    monkeypatch.setattr(_nnls, "_project_unscaled", lambda *args, **kwargs: hint.copy())
    np.testing.assert_array_equal(_nnls.project_nnls(a, rows, maxiter=2), hint)
    for cap in (3, 6):
        np.testing.assert_array_equal(_nnls.project_nnls(a, rows, maxiter=cap),
                                      np.tile([1., 2*t/3], (n, 1)))


def test_oversized_pair_hint_is_only_allowed_for_supplemental_work(monkeypatch):
    monkeypatch.setattr(_nnls_exact, "_MAX_ENTRIES", 5)
    a = np.array([[1., 0.], [0., 1.], [1., 1.]])
    rows = np.array([[1., 1., 0.], [1., 0., 0.]])
    hints = np.array([[np.nextafter(1/3, 1.), 1/3], [np.nextafter(.5, 1.), 0.]])
    assert _nnls._scipy_optimal(a, rows, hints).all()
    # The first row needs six entries. The second needs just two, since
    # its inactive column can be removed before counting shared features.
    result = _nnls._pair_exact(a, rows, hints, None)
    np.testing.assert_array_equal(result, [hints[0], [.5, 0.]])
    assert _nnls._recovery_rows(a, rows, hints, None) is None
    a[-1] = 2.**20
    with pytest.raises(FloatingPointError, match="coefficient refinement budget"):
        _nnls_exact.refine_coefficients(a, rows, hints, None)


@pytest.mark.parametrize("basis", [False, True])
def test_padded_pair_rechecks_full_design_and_honors_veto(basis, monkeypatch):
    monkeypatch.setattr(_nnls_exact, "_MAX_ENTRIES", 6)
    a = np.array([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
    rows = np.array([[1., 1., 2., 8.], [2., 2., 4., 8.]])
    values = np.zeros((2, 2))
    seen = []

    def veto(design, targets, candidate, **kwargs):
        np.testing.assert_array_equal(design, a)
        np.testing.assert_array_equal(targets, rows.T)
        np.testing.assert_array_equal(candidate.T, rows[:, :2])
        seen.append(True)
        return np.array([True, False])

    monkeypatch.setattr(_nnls, "_qualified_rows", veto)
    _nnls._pair_refine(a, rows, values, None, 32, basis, "batched", np.matmul, sensitive=True)
    assert seen == [True]
    np.testing.assert_array_equal(values, np.zeros_like(values) if basis else [[1., 1.], [0., 0.]])
