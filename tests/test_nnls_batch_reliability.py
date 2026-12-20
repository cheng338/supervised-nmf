"""Coefficient reliability in guarded batched NNLS."""
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from supervised_nmf import FeatureSPA, NMFClassifier, _nnls


@pytest.fixture(autouse=True)
def one_thread():
    with threadpool_limits(1):
        yield


def _fixture():
    t = 2.**-30
    w = np.array([[1., 0.], [0., 1.], [t, 1.-t], [.75, .25], [.5, .5], [.25, .75]])
    return (np.column_stack((w, np.full((6, 2), 4999.))), np.array([0, 0, 1, 0, 0, 1]),
            np.array([t, 1.-t, 7498.5, 2499.5]))


def _exact_interior(basis, query):
    # Orthogonalize the two stored binary64 columns independently of either solver.
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b, strict=True))

    u, v, b = [[Fraction(float(a)) for a in row] for row in (*basis, query)]
    ratio = dot(u, v) / dot(u, u)
    w = [y - ratio*x for x, y in zip(u, v, strict=True)]
    t = dot(w, b) / dot(w, w)
    s = dot(u, b) / dot(u, u) - ratio*t
    residual = [x*s + y*t - z for x, y, z in zip(u, v, b, strict=True)]
    assert min(s, t) > 0 and dot(u, residual) == dot(v, residual) == 0
    return np.array([float(s), float(t)])


@pytest.mark.parametrize("solver,workers", [("auto", 1), ("auto", 2), ("batched", 1)])
def test_close_training_neighbors_stay_distinct_across_query_blocks(solver, workers):
    x, y, q = _fixture()
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn", n_neighbors=1,
                          projection_solver=solver, projection_workers=workers, random_state=42,
                          projection_native_threads=1, knn_n_jobs=1).fit(x, y)
    reference = _exact_interior(model.decomposition_.components_, q)
    distances = np.linalg.norm(model.training_coordinates_ - reference, axis=1)
    gap = distances[y == 0].min() - distances[2]
    assert gap > 1.e-9
    for count in ((513, 543, 544) if workers == 2 else (1, 31, 32, 33)):
        rows = np.tile(q, (count, 1))
        got = model.transform(rows)
        assert np.linalg.norm(got - reference, axis=1).max() < gap / 4
        np.testing.assert_array_equal(model.predict(rows), np.ones(count, dtype=int))
    mixed = np.resize(x, (33, 4))
    mixed[[0, -1]] = q
    np.testing.assert_array_equal(model.predict(mixed)[[0, -1]], [1, 1])


@pytest.mark.parametrize("shift", [-600, 0, 600])
@pytest.mark.parametrize("reverse", [False, True])
def test_small_coordinates_survive_common_scale_and_column_order(shift, reverse):
    _, _, query = _fixture()
    design = np.array([[1., 0.], [0., 1.], [4999., 4999.], [4999., 4999.]])
    if reverse:
        design = design[:, ::-1]
    a = np.ldexp(design, shift)
    b = np.tile(np.ldexp(query, shift), (33, 1))
    result = _nnls.project_nnls(a, b, maxiter=20000)
    expected = _nnls.project_nnls(a, b, solver="scipy", maxiter=20000)
    np.testing.assert_array_equal(result, expected)
    assert np.max(abs(result - _exact_interior(design.T, query))) < 1.e-10


def test_basis_fit_checks_small_coefficients():
    _, _, query = _fixture()
    design = np.array([[1., 0.], [0., 1.], [4999., 4999.], [4999., 4999.]])
    x = np.column_stack((design, np.tile(query[:, None] * 2.**-16, (1, 30))))
    model = FeatureSPA(2, normalize=False, nnls_max_iter=20000).fit(x)
    assert set(model.anchor_indices_) == {0, 1}
    tiny = model.components_[list(model.anchor_indices_).index(0), 2:]
    np.testing.assert_allclose(tiny, 2.**-46, rtol=.02, atol=0.)


@pytest.mark.parametrize("fail", [False, True])
def test_retry_order_caps_and_strictly_inactive_rows(fail):
    # Both forged rows pass the original KKT check. Include a genuinely
    # inactive bound with positive slack, a zero target and an interior row.
    a = np.array([[1., 0.], [0., 1.], [1., 1.]])
    t = 2.**-48
    b = np.array([[t, 1.-t, 1.], [0., 1., .125], [0., 0., 0.], [1.-t, t, 1.], [1., 1., 2.]])
    z = np.array([[0., 1.], [0., .5625], [0., 0.], [1., 2.**-53], [1., 1.]])
    cross = np.einsum("ij,ki->jk", a, b)
    assert _nnls._qualified_rows(a, b.T, z.T, cross_scale=cross).all()
    original = _nnls._scipy_rows

    def retry(design, rows, cap):
        assert cap == 13
        np.testing.assert_array_equal(rows, b[[0, 3]])
        if fail:
            raise RuntimeError("checked retry failed")
        return original(design, rows, cap)

    prior = []
    refine = _nnls._pair_refine

    def observe(design, rows, values, *args):
        prior.append(values.copy())
        return refine(design, rows, values, *args)

    with (patch.object(_nnls, "_pair_refine", observe),
          patch.object(_nnls, "_batched_block", return_value=(z.T, np.ones(5, bool), cross)),
          patch.object(_nnls, "_scipy_rows", side_effect=retry) as checked):
        if fail:
            with pytest.raises(RuntimeError, match="checked retry failed"):
                _nnls.project_nnls(a, b, solver="batched", maxiter=13)
        else:
            got = _nnls.project_nnls(a, b, solver="batched", maxiter=13)
            np.testing.assert_array_equal(prior[0][[0, 3]], original(a, b[[0, 3]], 13))
            np.testing.assert_array_equal(got[[0, 3]], b[[0, 3], :2])
            np.testing.assert_array_equal(got[[1, 2, 4]], prior[0][[1, 2, 4]])
        checked.assert_called_once()


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0)])
@pytest.mark.parametrize("coupled", [False, True])
def test_isolated_coordinate_survives_an_unrelated_retry(coupled, order):
    a = np.vstack([np.eye(3), [[0., 4999., 4999.]] * 2])[:, order]
    tiny = 2.**-60
    t = 2.**-30 if coupled else .5
    rows = np.tile([tiny, t, 1.-t, 4999., 4999.], (32, 1))
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as retry:
        result = _nnls.project_nnls(a, rows)
    assert retry.call_count == int(coupled)
    np.testing.assert_array_equal(result[:, order.index(0)], np.full(32, tiny))
    np.testing.assert_allclose(result[:, order.index(1)], t, rtol=.02, atol=0.)


def test_diagonal_design_keeps_small_independent_coefficients():
    rows = np.tile([2.**-60, 1.], (32, 1))
    with patch.object(_nnls, "_scipy_rows", side_effect=AssertionError("Unexpected retry")):
        np.testing.assert_array_equal(_nnls.project_nnls(np.eye(2), rows), rows)


@pytest.mark.parametrize("reverse", [False, True])
def test_separate_group_keeps_its_own_coefficient_scale(reverse):
    design = np.vstack([np.eye(4), [0., 1., 1., 0.], [0., 1., 1., 0.]])
    if reverse:
        design = design[:, ::-1]
    truth = np.array([1., 2.**-60, 2.**-60, 1.])
    rows = np.tile(design @ truth, (32, 1))
    with patch.object(_nnls, "_scipy_rows", side_effect=AssertionError("Unexpected retry")):
        result = _nnls.project_nnls(design, rows)
    np.testing.assert_allclose(result, np.tile(truth, (32, 1)), rtol=1.e-13, atol=0.)


def test_mixed_groups_retry_only_uncertain_support():
    design = np.vstack([np.eye(4), [1., 1., 0., 0.], [0., 0., 4999., 4999.],
                        [0., 0., 4999., 4999.]])
    t, small = 2.**-30, 2.**-60
    truth = np.array([small, small, t, 1.-t])
    rows = np.tile(design @ truth, (32, 1))
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as retry:
        result = _nnls.project_nnls(design, rows)
    retry.assert_called_once()
    np.testing.assert_allclose(result[:, :2], np.full((32, 2), small), rtol=1.e-13, atol=0.)
    np.testing.assert_allclose(result[:, 2], t, rtol=.02, atol=0.)


@pytest.mark.parametrize("bridge", [0., 2.**-120])
@pytest.mark.parametrize("solver,n", [("auto", 1), ("scipy", 32), ("batched", 32)])
def test_large_coordinate_cannot_mask_error_in_coupled_pair(bridge, solver, n):
    w = np.array([1., 1., bridge])
    design = np.vstack([np.eye(3), w])
    b = design @ np.array([1., 2.**-44, 2.**60])
    # Solve (I + w w.T) x = b[:3] + w b[3] on the stored, rounded target.
    u, v = list(map(Fraction, w)), list(map(Fraction, b))
    d = (v[3] - sum(x*y for x, y in zip(u, v))) / (1 + sum(x*x for x in u))
    expected = np.array([float(y + d*x) for x, y in zip(u, v)])
    assert expected.min() > 0
    result = _nnls.project_nnls(design, np.tile(b, (n, 1)), solver=solver)
    np.testing.assert_allclose(result, np.tile(expected, (n, 1)), rtol=1.e-13, atol=0.)


def test_only_previously_qualified_rows_can_survive_a_poor_retry():
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    rows = np.tile([2.**-48, 1., 1.], (3, 1))
    cross = design.T @ rows.T
    z = np.array([[0., 1.], [0., 0.], [0., 1.]])
    flags = np.array([True, True, False])
    retry = np.array([[.25, .25], [2.**-48, 1.], [2.**-48, 1.]])
    with (patch.object(_nnls, "_batched_block", return_value=(z.T, flags, cross)),
          patch.object(_nnls, "_checked_scipy_rows", return_value=retry)):
        prior = _nnls._project_unscaled(design, rows, "batched", None, 256)
        result = _nnls.project_nnls(design, rows, solver="batched")
    np.testing.assert_array_equal(prior[0], z[0])
    np.testing.assert_array_equal(prior[1:], retry[1:])
    expected = _exact_interior(design.T, rows[0])
    np.testing.assert_array_equal(result, np.tile(expected, (3, 1)))


@pytest.mark.parametrize("budget", [False, True])
def test_successful_recovery_cannot_hide_a_lost_small_coordinate(budget):
    a = np.eye(2)
    rows = np.array([[1., 2.**-60]])
    recovery = SimpleNamespace(success=True, x=np.array([1., 0.]))
    with (patch.object(_nnls, "nnls", return_value=(np.zeros(2), 0.)),
          patch.object(_nnls, "lsq_linear", return_value=recovery) as retry,
          patch.object(_nnls._nnls_exact, "_within_budget", return_value=budget)):
        if budget:
            np.testing.assert_array_equal(_nnls.project_nnls(a, rows, maxiter=8), rows)
        else:
            with pytest.raises(FloatingPointError, match="optimality"):
                _nnls.project_nnls(a, rows, maxiter=8)
        assert retry.call_args.kwargs["max_iter"] == 8
