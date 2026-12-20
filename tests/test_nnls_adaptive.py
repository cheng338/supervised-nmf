"""Boundaries and checked fallback for automatic fixed-basis projection."""
from unittest.mock import patch

import numpy as np
import pytest

from supervised_nmf import _nnls


def rounds(a, b, **kw):
    with patch.object(_nnls, "_batched_block", wraps=_nnls._batched_block) as solve:
        result = _nnls.project_nnls(a, b, **kw)
    return result, [call.args[3] for call in solve.call_args_list]


@pytest.mark.parametrize("height,rank,n,budget", [
    (36, 7, 32, [21]), (36, 8, 31, []), (36, 8, 32, [2]),
    (64, 24, 257, [2, 2]), (65, 15, 32, [45]), (36, 25, 32, [75]),
])
def test_automatic_projection_scope(height, rank, n, budget):
    rng = np.random.default_rng(4019)
    a = rng.uniform(.1, 1., (height, rank))
    truth = rng.uniform(.2, 1., (n, rank))
    b = truth @ a.T
    x, used = rounds(a, b)
    assert used == budget
    np.testing.assert_allclose(x, truth, atol=1.e-11)
    assert rounds(a, b, solver="batched")[1] == [3 * rank] * ((n+255)//256)
    assert rounds(a, b, _basis_fit=True)[1] == [3 * rank] * len(budget)
    assert rounds(a, b, maxiter=3 * rank - 1)[1] == []


@pytest.mark.parametrize("order", [np.arange(15), np.roll(np.arange(15), 1)])
def test_overlap_guard_and_condition(order):
    a = np.eye(15)
    a[:, 0] = 1
    b = np.ones((32, 15))
    assert rounds(a[:, order], b)[1] == [45]
    for last, budget in [(128., 2), (144., 45)]:
        design = np.vstack((np.eye(15), np.full(15, last)))[:, order]
        assert rounds(design, np.ones((32, 16)))[1] == [budget]


def test_checked_rows_retain_cap_and_order_and_propagate_failure():
    rng = np.random.default_rng(133)
    a = rng.uniform(.1, 1., (36, 15))
    b = rng.uniform(.1, 1., (32, 36))
    b[::2] = np.ones((16, 15)) @ a.T
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as solve:
        x, budget = rounds(a, b, maxiter=153)
    assert budget == [2]
    retried = solve.call_args.args[1]
    assert len(retried) >= 2
    positions = [int(np.flatnonzero((b == row).all(axis=1))[0]) for row in retried]
    assert positions == sorted(set(positions)) and all(i % 2 for i in positions)
    assert solve.call_args.args[2] == 153
    np.testing.assert_allclose(x[::2], 1., atol=1.e-12)
    with patch.object(_nnls, "_checked_scipy_rows", side_effect=FloatingPointError("sentinel")) as fail:
        with pytest.raises(FloatingPointError, match="sentinel"):
            _nnls.project_nnls(a, np.tile(retried[0], (32, 1)))
        assert fail.call_count == 1


@pytest.mark.parametrize("extra", ["same", "zero", "partial"])
def test_second_pivot_also_solves_shared_support_in_mixed_blocks(extra):
    rank = 15
    a = np.vstack((np.eye(rank), np.ones(rank)))
    truth = np.zeros((32, rank))
    truth[:, :6] = np.arange(1, 33)[:, None] / 16.
    b = truth @ a.T
    b[:, :6] += 1. / 128
    b[:, -1] -= 1. / 128
    if extra != "same":
        b[12] = 0.
        if extra == "partial":
            b[12, 0] = 1.
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as solve:
        x, used = rounds(a, b)
    assert used == [2]
    compare = np.arange(32) != 12
    np.testing.assert_allclose(x[compare], truth[compare], atol=1.e-12)
    for call in solve.call_args_list:
        np.testing.assert_array_equal(call.args[1], b[12:13])


def test_automatic_budget_is_applied_per_scale_group():
    rank = 8
    a = np.vstack((np.eye(rank), np.ones(rank)))
    # Interleave 32 large and 31 small targets on the same overlapping basis.
    exponents = np.where(np.arange(63) % 2 == 0, 500, -500)
    truth = np.ldexp(np.ones((63, rank)), exponents[:, None])
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as solve:
        x, used = rounds(a, truth @ a.T)
    assert used == [2]
    assert [len(call.args[1]) for call in solve.call_args_list] == [31]
    np.testing.assert_allclose(x, truth, rtol=1.e-12, atol=0.)


def test_qr_failure_preserves_the_usual_batched_budget():
    rank = 8
    a = np.vstack((np.eye(rank), np.ones((rank, rank))))
    truth = np.ones((32, rank))
    b = truth @ a.T
    assert rounds(a, b)[1] == [2]
    with patch.object(_nnls.linalg, "qr", side_effect=np.linalg.LinAlgError) as qr:
        x, used = rounds(a, b, solver="qr")
    qr.assert_called_once()
    assert used == [3 * rank]
    np.testing.assert_allclose(x, truth, rtol=1.e-12, atol=0.)
