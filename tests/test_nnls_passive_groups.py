"""Passive-set indexing must preserve each factor, solve and RHS order."""

from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from supervised_nmf import _nnls


def _reference(gram, cross, passive, factors):
    # Independent grouping, in packed-byte order and original query order.
    groups = {}
    for j, pattern in enumerate(passive.T):
        groups.setdefault(np.packbits(pattern).tobytes(), []).append(j)
    result = np.zeros_like(cross)
    for key, columns in sorted(groups.items()):
        active = np.flatnonzero(passive[:, columns[0]])
        if not active.size:
            continue
        if key not in factors:
            factor = _nnls.linalg.cho_factor(gram[np.ix_(active, active)], check_finite=False)
            if len(factors) >= 128:
                factors.clear()
            factors[key] = factor
        where = np.ix_(active, columns)
        result[where] = _nnls.linalg.cho_solve(factors[key], cross[where], check_finite=False)
    return result


def _observe(solve, gram, cross, passive):
    trace = []
    factor, solve_system = _nnls.linalg.cho_factor, _nnls.linalg.cho_solve

    def factorize(a, **kwargs):
        trace.append(("factor", a.shape, a.strides, a.tobytes(), kwargs))
        return factor(a, **kwargs)

    def apply(f, b, **kwargs):
        trace.append(("solve", b.shape, b.strides, b.tobytes(), kwargs))
        return solve_system(f, b, **kwargs)

    factors = {}
    with (patch.object(_nnls.linalg, "cho_factor", factorize),
          patch.object(_nnls.linalg, "cho_solve", apply)):
        for b in (cross, cross * 2):
            z = solve(gram, b, passive, factors)
            trace.append(("answer", z.strides, z.tobytes(), list(factors)))
    return trace


@pytest.mark.parametrize("rank,width", [(1, 1), (2, 7), (8, 256), (9, 256), (15, 32),
                                         (16, 257), (17, 257), (40, 31)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_passive_group_parity(rank, width, order):
    rng = np.random.default_rng(8192 + rank)
    with threadpool_limits(1):
        a = rng.uniform(size=(2*rank, rank))
        gram = a.T @ a
        cross = np.array(rng.normal(size=(rank, width)), order=order)
        passive = np.array(rng.uniform(size=cross.shape) > .5, order=order)
        # Interleave repeated, empty and singleton groups. The larger
        # panels include enough distinct patterns to clear the cache.
        passive[:, ::17] = False
        passive[:, 2::7] = True
        if width == 1:
            passive[:] = True
        original = [x.copy() for x in (gram, cross, passive)]
        expected = _observe(_reference, gram, cross, passive)
        actual = _observe(_nnls._passive_solve, gram, cross, passive)
        assert actual == expected
        # Tracing replaces the public SciPy calls. Also exercise the
        # unwrapped factorization and solve with cold and warm caches.
        for mask in (passive, np.ones_like(passive)):
            reference_cache, actual_cache = {}, {}
            for rhs in (cross, cross * 2):
                expected_values = _reference(gram, rhs, mask, reference_cache)
                observed = _nnls._passive_solve(gram, rhs, mask, actual_cache)
                assert observed.tobytes() == expected_values.tobytes()
                assert list(actual_cache) == list(reference_cache)
        if rank in (16, 17):
            assert sum(t[0] == "factor" for t in actual) > 256
        for x, saved in zip((gram, cross, passive), original, strict=True):
            np.testing.assert_array_equal(x, saved)


def test_empty_pattern_and_factor_failure():
    gram = np.ones((2, 2))
    cross = np.ones((2, 4))
    factors = {}
    passive = np.zeros_like(cross, dtype=bool)
    result = _nnls._passive_solve(gram, cross, passive, factors)
    assert not result.any() and not factors
    passive[:, 1] = True
    with pytest.raises(np.linalg.LinAlgError):
        _nnls._passive_solve(gram, cross, passive, factors)
    assert not factors
