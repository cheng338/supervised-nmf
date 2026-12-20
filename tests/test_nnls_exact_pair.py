"""Exact NNLS face arithmetic and two-column selection boundaries."""
from fractions import Fraction
from itertools import combinations
import sys
from unittest.mock import patch

import numpy as np
import pytest

from supervised_nmf import _nnls, _nnls_exact as exact, _projection, _projection_coverage


def _reference(design, row):
    # Enumerate the faces independently, then check the optimality
    # conditions on the original binary inputs before rounding.
    x, y = (list(map(Fraction, col)) for col in design.T)
    b = list(map(Fraction, row))

    def dot(left, right):
        return sum(u * v for u, v in zip(left, right, strict=True))

    a, d, h = dot(x, x), dot(y, y), dot(x, y)
    u, v = dot(x, b), dot(y, b)
    det = a * d - h * h
    assert det > 0
    for p, q in [(0, 0), (u / a, 0), (0, v / d),
                 ((d * u - h * v) / det, (a * v - h * u) / det)]:
        g, k = a * p + h * q - u, h * p + d * q - v
        if min(p, q, g, k) >= 0 and p * g == q * k == 0:
            return float(p), float(q)
    raise AssertionError("No feasible face")


def _check(design, rows, cap=None):
    expected = np.array([_reference(design, row) for row in rows])
    hint = np.zeros_like(expected)
    actual = exact._exact_rows(design, rows, hint, cap)
    assert actual.tobytes() == expected.tobytes()
    assert not hint.any()


@pytest.mark.parametrize("count", [1, 255, 256, 257])
@pytest.mark.parametrize("reverse", [False, True])
def test_packed_and_scalar_faces(count, reverse):
    design = np.array([[1., 0.], [0., 1.], [.5, .25], [1., 1.]])
    values = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.125, .75]])
    rows = np.tile(values @ design.T, (52, 1))[:count]
    rows[:, 3] = np.where(rows[:, 3] > 0, np.nextafter(rows[:, 3], np.inf), 0.)
    rows = np.ldexp(rows, np.resize([-600, 600, 0, -40, 100], count)[:, None])
    if reverse:
        design = design[::-1, ::-1]
        rows = rows[:, ::-1]
    design.flags.writeable = rows.flags.writeable = False
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        _check(design, rows)
    assert scalar.call_count == int(count in (1, 257))


@pytest.mark.parametrize("power", [None, -850, 0, 850])
@pytest.mark.parametrize("repeats", [False, True])
def test_exact_binary_blocks_match_rational_faces(power, repeats):
    rng = np.random.default_rng(447)
    design = (rng.random((17, 2)) > .5).astype(float)
    design[:2] = np.eye(2)
    if power is not None:
        design = np.ldexp(design * rng.uniform(.5, 1., design.shape), power)
    rows = (rng.random((32, 17)) > .5).astype(float)
    rows[:3] = 0.
    rows[1:3, :2] = np.eye(2)
    if repeats:
        rows[4:] = rows[np.arange(28) % 4]
    rows = np.asfortranarray(rows[::-1])
    expected = np.array([_reference(design, row) for row in rows])
    actual = exact._binary_pairs(design, rows)
    assert actual.tobytes() == expected.tobytes()
    hints = np.zeros_like(actual)
    for cap in (None, 6):
        result = _nnls._pair_exact(design, rows, hints, cap)
        assert result.tobytes() == expected.tobytes()
    with patch.object(exact, "_binary_pairs", side_effect=AssertionError):
        actual = _nnls._pair_exact(design, rows, hints, 5)
    assert actual.tobytes() == expected.tobytes()


def test_binary_specialization_requires_only_zeros_and_ones_in_targets():
    design = np.tile(np.eye(2), (8, 1))
    rows = np.tile(design[:, 0], (32, 1))
    rows[-1, -1] = -0.
    assert exact._binary_pairs(design, rows) is not None
    assert exact._binary_pairs(np.ones_like(design), rows) is None
    for value in (np.nextafter(0., 1.), np.nextafter(1., 0.), -1.):
        rows[-1, -1] = value
        assert exact._binary_pairs(design, rows) is None


def test_binary_block_reuse_is_local_and_preserves_bitwise_keys():
    rng = np.random.default_rng(245)
    design = rng.uniform(.5, 1., size=(17, 2))
    rows = (rng.random((32, 17)) > .5).astype(float)
    rows[0, -1] = 0.
    before = rows.copy()
    cache = []
    with patch.object(exact, "_pack_design", wraps=exact._pack_design) as pack:
        first = exact._binary_pairs(design, rows, cache)
        wanted = first.copy()
        first[:] = 0.
        reused = exact._binary_pairs(design, rows.copy(), cache)
        assert reused.tobytes() == wanted.tobytes() and pack.call_count == 1
        rows[0, -1] = -0.
        signed = exact._binary_pairs(design, rows, cache)
        assert signed.tobytes() == wanted.tobytes() and pack.call_count == 2
        before[0, -1] = 1.
        changed = exact._binary_pairs(design, before, cache)
        assert not np.array_equal(changed[0], wanted[0]) and pack.call_count == 3
        scaled = exact._binary_pairs(2*design, before, cache)
        np.testing.assert_array_equal(2*scaled, changed)
        assert pack.call_count == 4


def test_reusing_binary_sums_keeps_late_veto():
    design = np.vstack([np.eye(2), np.full((14, 2), .5)])
    rows = np.tile(np.eye(16)[:2], (32, 1))
    initial = np.zeros((64, 2))
    with patch.object(_nnls, "_scipy_optimal",
                      side_effect=[np.ones(32, bool), np.zeros(32, bool)]) as check, \
            patch.object(exact, "_pack_design", wraps=exact._pack_design) as pack:
        _nnls._pair_refine(design, rows, initial, None, 32, True, "scipy",
                           np.matmul, sensitive=True)
    assert check.call_count == 2 and pack.call_count == 1
    assert not initial.any()


def test_tall_binary_singletons_reuse_integer_limbs_by_design_bytes():
    rng = np.random.default_rng(821)
    design = rng.uniform(.5, 1., (8193, 2))
    design[0, 1] = 0.
    rows = rng.integers(2, size=(3, len(design))).astype(float)
    expected = exact._integer_pairs(design, rows, np.empty((3, 2)))
    previous = []
    with patch.object(exact, "_pack_design", wraps=exact._pack_design) as pack:
        # Two distinct singletons can use the integer limbs directly.
        with patch.object(np, "einsum", side_effect=AssertionError):
            first = exact._binary_pairs(design, rows[:1], previous)
            second = exact._binary_pairs(design.copy(), rows[1:2], previous)
        assert first.tobytes() == expected[:1].tobytes()
        assert second.tobytes() == expected[1:2].tobytes()
        multiple = exact._binary_pairs(design, rows[1:], previous)
        tail = exact._binary_pairs(design, rows[:1], previous)
        assert multiple.tobytes() == expected[1:].tobytes()
        assert tail.tobytes() == expected[:1].tobytes()
        assert pack.call_count == 1
        design[0, 1] = -0.
        signed = exact._binary_pairs(design, rows, previous)
        assert signed.tobytes() == expected.tobytes() and pack.call_count == 2
        design *= 2.
        changed = exact._binary_pairs(design, rows, previous)
        assert changed.tobytes() == (expected / 2.).tobytes() and pack.call_count == 3


@pytest.mark.parametrize("basis", [False, True])
def test_tall_binary_reuse_across_mixed_block_keeps_late_veto(basis):
    design = np.zeros((65536, 2))
    design[:3] = [[1., 0.], [0., 1.], [.5, .5]]
    rows = np.zeros((5, len(design)))
    rows[:, :3] = [[1., 0., 0.], [1., 1., 1.], [.5, 1., .25], [0., 1., 0.], [1., 1., 0.]]
    expected = np.array([_reference(design[:3], row[:3]) for row in rows])
    result = np.zeros_like(expected)
    checks = [np.ones(2, bool), np.ones(2, bool), np.zeros(1, bool)]
    with (patch.object(exact, "_pack_design", wraps=exact._pack_design) as pack,
          patch.object(_nnls, "_scipy_optimal", side_effect=checks) as check):
        _nnls._pair_refine(design, rows, result, 6, 2, basis, "scipy", np.matmul, sensitive=True)
    # The nonbinary middle block packs separately. The tail reuses only
    # the first block's design and must still submit its own coefficients.
    assert pack.call_count == 2
    assert [len(call.args[1]) for call in check.call_args_list] == [2, 2, 1]
    proposed = np.concatenate([call.args[2] for call in check.call_args_list])
    assert proposed.tobytes() == expected.tobytes()
    expected[-1] = 0.
    if basis:
        expected[:] = 0.
    assert result.tobytes() == expected.tobytes()


def test_tall_binary_preparation_cannot_bypass_small_iteration_cap():
    design = np.zeros((8193, 2))
    design[:3] = [[1., 0.], [0., 1.], [.5, .5]]
    rows = np.zeros((1, len(design)))
    rows[0, :3] = 1.
    hints = np.zeros((1, 2))
    previous = []
    np.testing.assert_array_equal(_nnls._pair_exact(design, rows, hints, 6, previous), [[1., 1.]])
    with patch.object(exact, "_binary_pairs", side_effect=AssertionError):
        with pytest.raises(FloatingPointError, match="iteration budget"):
            _nnls._pair_exact(design, rows, hints, 1, previous)
        solved = _nnls._pair_exact(design, rows, np.ones_like(hints), 1, previous)
    np.testing.assert_array_equal(solved, [[1., 1.]])


@pytest.mark.parametrize("height,count", [(1016, 256), (1017, 256), (1024, 256),
                                          (8192, 32), (32769, 7), (65536, 4),
                                          (65537, 3), (131073, 1), (262145, 1)])
@pytest.mark.parametrize("mixed", [True, False])
def test_binary_projection_keeps_full_qualification_blocks(height, count, mixed):
    design = np.zeros((height, 2))
    design[0, 0], design[-1, 1] = 1., .5 if mixed else 1.
    # A tile of the design can be singular even when both columns are
    # independent. Nonzeros outside their support change only the residual.
    rows = np.zeros((count, height))
    rows[np.arange(count), np.arange(count) + 1] = 1.
    rows[:, 0] = np.arange(count) % 2
    rows[:, -1] = 1.
    expected = np.column_stack([rows[:, 0], rows[:, -1] / design[-1, 1]])
    with patch.object(exact, "_exact_rows", side_effect=AssertionError), \
            patch.object(_nnls, "_scipy_optimal", wraps=_nnls._scipy_optimal) as check:
        values = np.zeros_like(expected)
        _nnls._pair_refine(design, rows, values, None, 256, False,
                           "scipy", np.matmul, sensitive=True)
    check.assert_called_once()
    assert len(check.call_args.args[1]) == count
    np.testing.assert_array_equal(values, expected)
    rows[-1, -2] = np.nextafter(1., 0.)
    assert exact._binary_pairs(design, rows) is None


@pytest.mark.parametrize("order", ["C", "F"])
def test_binary_mask_at_full_target_capacity(order):
    rng = np.random.default_rng(947)
    design = rng.uniform(.5, 1., (1024, 2))
    rows = np.array(np.tile(rng.integers(2, size=(8, 1024)), (32, 1)), dtype=float, order=order)
    reference = exact._integer_pairs(design, rows[:8], np.empty((8, 2)))
    with patch.object(np, "packbits", wraps=np.packbits) as encode:
        result = exact._binary_pairs(design, rows)
    encode.assert_called_once()
    np.testing.assert_array_equal(result, np.tile(reference, (32, 1)))
    rows[-1, -1] = np.nextafter(1., 0.)
    assert exact._binary_pairs(design, rows) is None


def test_large_binary_counts_distinguish_a_single_entry():
    height = 2**20
    design = np.ones((height, 2))
    design[-1, 1] = 0.
    for j in range(2):
        result = exact._binary_pairs(design, design[:, j][None])
        np.testing.assert_array_equal(result, np.eye(2)[j:j+1])
    design[-1, 1] = 1.
    assert exact._binary_pairs(design, design[:, 0][None]) is None


def test_signed_cross_and_interior_cancellation():
    _check(np.array([[1., -1.], [0., 1.]]), np.array([[-1., 2.], [-2., -4.]]))
    d = 2.**-52
    design = np.tile([[2., 1. + d], [1., 1.]], (2, 1))
    rows = np.tile([1., 1. - d], (64, 2))
    rows[1, 0] = np.nextafter(1., 0.)
    rows[2, 0] = np.nextafter(1., 2.)
    _check(design, rows)


@pytest.mark.parametrize("height", [32, 33, 32768, 32769])
def test_packed_product_carries_and_span_boundary(height):
    # Near the upper end of each limb, every term contributes a carry.
    design = np.full((height, 2), np.nextafter(2., 0.))
    design[0, 0] = np.nextafter(design[0, 0], 0.)
    bits = min(30, (63 - (height - 1).bit_length()) // 2)
    rows = np.full((6, height), np.nextafter(2., 0.))
    rows[-1, -1] = np.ldexp(rows[-1, -1], 53 - 3 * bits)
    hint = np.zeros((6, 2))
    for shift in (0, 1):
        rows[-1, -1] *= 2.**-shift
        with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
            got = exact._exact_rows(design, rows, hint, None)
        assert scalar.call_count == int(shift > 0)
        expected = exact._active_set_rows(design, rows, hint, None)
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("cap", [1, 2, 3, 4, 5, 6, None])
def test_starting_faces_and_iteration_caps(cap):
    design = np.array([[1., -1.], [0., 1.]])
    target = np.array([[-1., 2.]])
    for face in [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]:
        hint = np.array([face])
        try:
            expected = exact._active_set_rows(design, target, hint, cap)
        except FloatingPointError:
            with pytest.raises(FloatingPointError, match="iteration budget"):
                exact._exact_rows(design, target, hint, cap)
        else:
            np.testing.assert_array_equal(exact._exact_rows(design, target, hint, cap), expected)


@pytest.mark.parametrize("width", [0, 1, 2, 5, 16, 17])
def test_repeated_restricted_solves_match_rational_elimination(width):
    rng = np.random.default_rng(2716)
    vectors = np.vstack([np.eye(17, dtype=int), rng.integers(-9, 10, (8, 17))])
    gram = (vectors.T @ vectors).tolist()
    face = tuple(rng.permutation(17)[:width].tolist())
    factor = exact._factor(gram, face)
    with patch.object(exact, "_adjugate", wraps=exact._adjugate) as build:
        for trial in range(3):
            cross = rng.integers(-80, 81, 17).tolist()
            # Use ordinary rational row operations on the original Gram
            # submatrix. Accumulate the determinant independently of Bareiss.
            table = [[Fraction(gram[i][j]) for j in face] + [Fraction(cross[i])] for i in face]
            determinant = Fraction(1)
            for k in range(width):
                pivot = table[k][k]
                determinant *= pivot
                table[k] = [x / pivot for x in table[k]]
                for j in range(width):
                    if j != k:
                        table[j] = [x - table[j][k] * y for x, y in zip(table[j], table[k])]
            expected = [Fraction(0)] * 17
            for i, row in zip(face, table):
                expected[i] = row[-1]
            answer, det = exact._restricted(factor, face, cross)
            assert det == determinant
            assert [Fraction(v, det) for v in answer] == expected
            assert build.call_count == int(trial > 0 and 2 <= width <= 16)


@pytest.mark.parametrize("extra", [0, 1])
def test_adjugate_storage_bit_limit_keeps_exact_substitution(extra):
    a, d = 1 << 2047, 1 << (2047 + extra)
    gram = [[a, 1], [1, d]]
    factor = exact._factor(gram, (0, 1))
    with patch.object(exact, "_adjugate", wraps=exact._adjugate) as build:
        for x, y in [(2, 3), (0, 0), (-5, 7)]:
            answer, det = exact._restricted(factor, (0, 1), [x, y])
            assert (answer, det) == ([d*x - y, a*y - x], a*d - 1)
    assert build.call_count == int(extra == 0)


def test_repeated_face_keeps_negative_trial_and_iteration_limit():
    design = np.vstack([np.eye(3), np.ones(3)])
    rows = np.array([[3., 4., 5., 2.], [4., 3., 0., 0.], [3., 4., 0., 0.]])
    hints = np.ones((1, 3))
    previous = []
    # The last two full-face trials have a negative third coordinate.
    # On the new face the two positive coefficients solve [[2,1],[1,2]].
    expected = [[.5, 1.5, 2.5], [5/3, 2/3, 0.], [2/3, 5/3, 0.]]
    with patch.object(exact, "_adjugate", wraps=exact._adjugate) as build:
        for i, row in enumerate(rows):
            answer = exact._active_set_rows(design.copy(), row[None], hints, 1, previous=previous)
            np.testing.assert_array_equal(answer[0], expected[i])
            assert build.call_count == i
        with pytest.raises(FloatingPointError, match="iteration budget"):
            exact._active_set_rows(design, rows[:1], 0*hints, 1, previous=previous)
        scaled = exact._active_set_rows(2*design, rows[:1], hints, 1, previous=previous)
        np.testing.assert_array_equal(2*scaled[0], expected[0])
        assert build.call_count == 2


def test_adjugates_share_the_eight_factor_bound():
    design = np.eye(5)
    pairs = [design[i] + design[j] for i, j in combinations(range(5), 2)]
    rows = np.vstack([pairs, 2*np.array(pairs)])
    previous = []
    with patch.object(exact, "_adjugate", wraps=exact._adjugate) as build:
        result = exact._active_set_rows(design, rows, rows, None, previous=previous)
    np.testing.assert_array_equal(result, rows)
    # One slot belongs to the full face even when no row uses it.
    assert len(previous[4]) == 8
    assert build.call_count == 7


@pytest.mark.parametrize("exponent,error", [(-600, "overflow"), (600, "underflow")])
@pytest.mark.parametrize("cap_first", [False, True])
def test_warm_adjugate_preserves_first_failure(exponent, error, cap_first):
    design = np.diag([2.**exponent, 1., 1.])
    targets = np.arange(1., 5.)[:, None] * np.diag(design)
    hints = np.ones_like(targets)
    exhausted, extreme = (2, 3) if cap_first else (3, 2)
    targets[extreme, 0] = 2.**-exponent
    targets[exhausted] = targets[0]
    hints[exhausted] = 0.
    with patch.object(exact, "_adjugate", wraps=exact._adjugate) as build:
        with pytest.raises(FloatingPointError, match="iteration budget" if cap_first else error):
            exact._active_set_rows(design, targets, hints, 1)
    build.assert_called_once()


def test_dependence_and_sparse_reduction_to_two_columns():
    for n in (1, 128):
        assert exact._exact_rows(np.ones((4, 2)), np.ones((n, 4)), np.ones((n, 2)), None) is None
    design = np.vstack([np.eye(65), np.r_[1., 1., np.zeros(63)]])
    row = np.r_[.25, .75, np.zeros(63), 1.]
    assert not exact._within_budget(*design.shape)
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        got = exact._sparse_rows(design, row[None, :], np.ones((1, 65)), None)
    scalar.assert_called_once()
    np.testing.assert_array_equal(got[0], row[:-1])


def test_rounding_in_target_units_and_range_errors():
    a = 1.
    b = np.nextafter(a, np.inf)
    c = np.nextafter(b, np.inf)
    _check(np.array([[1., 0.], [1., 0.], [0., 1.]]), np.array([[a, b, 1.], [b, c, 1.]]))
    for n in (1, 128):
        with patch.object(exact, "_packed_pairs", wraps=exact._packed_pairs) as packed:
            rhs = np.full((n, 2), 2.**-74)
            _check(np.eye(2) * 2.**1000, rhs)
            with pytest.raises(FloatingPointError, match="underflow"):
                exact._exact_rows(np.eye(2) * 2.**1001, rhs, np.zeros_like(rhs), None)
            with pytest.raises(FloatingPointError, match="overflow"):
                exact._exact_rows(np.eye(2) * 2.**-1000, 1. / rhs, np.zeros_like(rhs), None)
        assert packed.call_count == (3 if n == 128 else 0)


@pytest.mark.parametrize("helper", [
    "_rounded_ratio", "_solve_pair", "_integer_pairs", "_pack_limbs",
    "_limb_product", "_pack_design", "_packed_group", "_packed_pairs", "_binary_pairs",
    "_binary_values", "_binary_products",
    "_pair_gram", "_solve_products", "_packing_top", "_tiled_pairs", "_active_set_rows",
    "_active_columns", "_support_components", "_adjugate",
])
@pytest.mark.skipif(sys.implementation.name != "cpython" or not (3, 12) <= sys.version_info < (3, 14),
                    reason="Detached local interpreter monitoring requires CPython 3.12 or 3.13")
def test_exact_arithmetic_local_events_prevent_clean_receipt(helper):
    monitor = sys.monitoring
    code = getattr(exact, helper).__code__
    block = _projection._project_block
    design = np.vstack([np.eye(2), np.full((2, 2), 2.**17), np.zeros((32, 2))])
    count = 1 if helper in ("_integer_pairs", "_packing_top", "_tiled_pairs") else 32
    if helper in ("_packing_top", "_tiled_pairs"):
        design = np.pad(design, ((0, 87382 - len(design)), (0, 0)))
    cap = 5 if helper in ("_active_set_rows", "_adjugate") else 20000
    rows = np.tile(design @ np.array([.25, .75]), (count, 1))
    if helper in ("_binary_pairs", "_binary_values", "_binary_products"):
        design = np.vstack([np.eye(2), np.ones((34, 2))])
        if helper == "_binary_products":
            design[2:, 1] = .5
        rows = np.tile(design[:, 0], (count, 1))
    if helper in ("_active_columns", "_support_components"):
        # Rank 65 exceeds the dense budget. A non-anchor target requires
        # finding the coupled support of the two nearly parallel columns.
        design = np.vstack([np.eye(65), np.r_[2.**17, 2.**17, np.zeros(63)]])
        rows = (.25 * design[:, 0] + .75 * design[:, 1])[None, :]
    expected = _nnls.project_nnls(design, rows, solver="scipy", maxiter=cap)
    tool = next(i for i in reversed(range(6)) if monitor.get_tool(i) is None)
    seen = []
    monitor.use_tool_id(tool, "NNLS exact local event")
    event = monitor.events.PY_START
    try:
        monitor.register_callback(tool, event, lambda c, offset: seen.append(c))
        monitor.set_local_events(tool, code, event)
        monitor.free_tool_id(tool)
        assert monitor.get_local_events(tool, code) == event
        assert not _projection_coverage._unmonitored_projection(block)
        result, clean = _projection_coverage._worker_result(block, design, rows, "scipy", cap, 256, 1)
        assert code in seen and not clean
        np.testing.assert_array_equal(expected, result)
    finally:
        if monitor.get_tool(tool) is None:
            monitor.use_tool_id(tool, "NNLS exact local event cleanup")
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)


@pytest.mark.parametrize("bits", [22, 26, 30])
@pytest.mark.parametrize("power", [-1074, -1022, -50, 900])
@pytest.mark.parametrize("layout", ["reverse", "fortran", "broadcast"])
def test_packed_limbs_reconstruct_input_exactly(bits, power, layout):
    x = np.ldexp(np.array([[0., -0., 1., 2., 3., 5.], [7., 6., 5., 3., 2., 1.]]), power)
    if layout == "reverse":
        x = x[::-1, ::-1]
    elif layout == "fortran":
        x = np.asfortranarray(x)
    else:
        x = np.broadcast_to(x[0], x.shape)
    x.flags.writeable = False
    before = x.tobytes()
    with np.errstate(all="raise"):
        packed, shift = exact._pack_limbs(x, bits)
    assert packed.flags.c_contiguous and packed.dtype == np.int64
    assert np.all((0 <= packed) & (packed < 1 << bits))
    for digits, row in zip(packed.reshape(2, 3, -1), x, strict=True):
        for (a, b, c), value in zip(digits.T.tolist(), row, strict=True):
            numerator, denominator = float(value).as_integer_ratio()
            full = (a << (2 * bits)) + (b << bits) + c
            assert full * denominator << max(0, -shift) == numerator << max(shift, 0)
    assert x.tobytes() == before


@pytest.mark.parametrize("pos", [0, 1, 2, 5, None])
@pytest.mark.parametrize("bad", [-1., 2.**-128])
def test_large_pair_block_resumes_packing(pos, bad):
    height = 65536  # Two targets fit with the two design columns.
    design = np.zeros((height, 2))
    design[:2] = np.eye(2)
    rows = np.zeros((6, height))
    rows[:, :2] = np.arange(1., 13.).reshape(-1, 2)
    if pos is not None:
        rows[pos, 2] = bad
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        result = exact._exact_rows(design, rows, np.zeros((6, 2)), None)
    np.testing.assert_array_equal(result, rows[:, :2])
    assert scalar.call_count == int(pos is not None)
    if pos is not None:
        np.testing.assert_array_equal(scalar.call_args.args[1], rows[pos:pos + 1])


@pytest.mark.parametrize("height,tiles", [(87381, 0), (87382, 1)])
def test_packing_switches_to_feature_tiles_when_one_target_no_longer_fits(height, tiles):
    design = np.zeros((height, 2))
    design[:2] = np.eye(2)
    rows = np.zeros((2, height))
    rows[:, :2] = [[1., 0.], [0., 1.]]
    with (patch.object(exact, "_tiled_pairs", wraps=exact._tiled_pairs) as tiled,
          patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar):
        answer = exact._exact_rows(design, rows, np.zeros((2, 2)), 6)
    np.testing.assert_array_equal(answer, np.eye(2))
    assert tiled.call_count == tiles
    scalar.assert_not_called()


def test_ordered_packing_propagates_late_range_error():
    design = np.zeros((65537, 2))
    design[:2] = np.eye(2) * 2.**1001
    rows = np.zeros((3, len(design)))
    rows[:, 0] = [2.**1001, 2.**-74, -1.]
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        with pytest.raises(FloatingPointError, match="underflow"):
            exact._exact_rows(design, rows, np.zeros((3, 2)), None)
        scalar.assert_not_called()


@pytest.mark.parametrize("height,first", [(1017, 128), (1352, 128), (1618, 128), (1619, 159), (2000, 129)])
def test_split_reuses_design_and_preserves_short_tail(height, first):
    design = np.zeros((height, 2))
    design[:2] = np.eye(2)
    rows = np.zeros((257, height))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 1] = 1.
    with (patch.object(exact, "_pack_design", wraps=exact._pack_design) as columns,
          patch.object(exact, "_packed_group", wraps=exact._packed_group) as groups):
        result = exact._exact_rows(design, rows, np.zeros((257, 2)), None)
    np.testing.assert_array_equal(result, rows[:, :2])
    assert columns.call_count == 2
    assert [len(call.args[1]) for call in groups.call_args_list] == [first, 256 - first, 1]


@pytest.mark.parametrize("height", [87382, 131073])
def test_singular_feature_tiles_give_an_independent_complete_design(height):
    design = np.zeros((height, 2))
    design[0, 0] = 1.
    design[-1, 1] = 2.
    truth = np.ldexp(np.array([[.25, .75], [0., 0.], [.5, .125]]),
                     np.array([[-510], [0], [510]]))
    rows = truth @ design.T
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        result = exact._exact_rows(design, rows, np.zeros_like(truth), None)
    np.testing.assert_array_equal(result, truth)
    scalar.assert_not_called()


@pytest.mark.parametrize("bad", [-1., 2.**-130])
def test_tiled_refusal_preserves_the_solved_prefix(bad):
    design = np.zeros((87382, 2))
    design[0, 0] = design[1, 1] = 1.
    rows = np.zeros((2, len(design)))
    rows[:, :2] = np.eye(2)
    rows[1, -1] = bad
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        answer = exact._exact_rows(design, rows, np.zeros((2, 2)), None)
    np.testing.assert_array_equal(answer, np.eye(2))
    assert scalar.call_count == 1
    np.testing.assert_array_equal(scalar.call_args.args[1], rows[1:])


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("side", ["design", "target"])
def test_tiled_subnormal_span_at_lossless_limit(side, extra):
    height = 87382
    # Height gives 23-bit limbs, leaving a 16-bit exponent span.
    small = 2.**-1074
    large = 2.**(-1074 + 16 + extra)
    design = np.zeros((height, 2))
    design[0, 0] = small
    design[-1, 1] = large if side == "design" else small
    rows = np.zeros((2, height))
    rows[0, 0] = small
    rows[0, -1] = large if side == "target" else small
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        result = exact._exact_rows(design, rows, np.zeros((2, 2)), None)
    np.testing.assert_array_equal(result, [[1., rows[0, -1] / design[-1, 1]], [0., 0.]])
    assert scalar.call_count == extra


@pytest.mark.parametrize("height", [36, 1080])
@pytest.mark.parametrize("first", [1, 127, 128, 240, 255])
@pytest.mark.parametrize("negative_first", [False, True])
def test_only_unsuitable_targets_use_scalar(height, first, negative_first):
    design = np.zeros((height, 2))
    design[:2] = np.eye(2)
    rows = np.zeros((256, height))
    rows[1:, :2] = [1., .5]
    bad = [-1., 2.**-130] if negative_first else [2.**-130, -1.]
    stop = min(first + 2, len(rows))
    rows[first:stop, -1] = bad[:stop - first]
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        result = exact._exact_rows(design, rows, np.zeros((len(rows), 2)), None)
    np.testing.assert_array_equal(result, rows[:, :2])
    refused = np.concatenate([call.args[1] for call in scalar.call_args_list])
    np.testing.assert_array_equal(refused, rows[first:stop])


@pytest.mark.parametrize("refusal_first", [False, True])
def test_range_failure_before_or_after_refusal_across_a_split(refusal_first):
    design = np.zeros((1080, 2))
    design[:2] = np.eye(2) * 2.**1001
    rows = np.zeros((256, len(design)))
    rows[:, 0] = 2.**1001
    reject, fail = (127, 128) if refusal_first else (128, 127)
    rows[reject, -1] = -1.
    rows[fail, 0] = 2.**-74
    with patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar:
        with pytest.raises(FloatingPointError, match="underflow"):
            exact._exact_rows(design, rows, np.zeros((len(rows), 2)), None)
    assert scalar.call_count == int(refusal_first)
    if refusal_first:
        np.testing.assert_array_equal(scalar.call_args.args[1], rows[reject:reject + 1])


@pytest.mark.parametrize("height,count", [(36, 255), (1080, 256), (87382, 5)])
def test_mixed_blocks_only_convert_refused_rows_once(height, count):
    design = np.zeros((height, 2))
    design[:2] = np.eye(2)
    rows = np.zeros((count, height))
    rows[:, :2] = np.arange(1., 2*count + 1).reshape(-1, 2)
    rows[::4, -1] = -1.
    rows[2::4, -1] = 2.**-130
    with (patch.object(exact, "_integers", wraps=exact._integers) as conversions,
          patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar):
        result = exact._exact_rows(design, rows, np.zeros((count, 2)), None)
    np.testing.assert_array_equal(result, rows[:, :2])
    refused = np.concatenate([call.args[1] for call in scalar.call_args_list])
    np.testing.assert_array_equal(refused, rows[::2])
    assert conversions.call_count == len(refused) + 2


@pytest.mark.parametrize("scalar_first", [True, False])
@pytest.mark.parametrize("overflow_first", [True, False])
def test_first_rounding_error_in_mixed_group(scalar_first, overflow_first):
    design = np.zeros((36, 2))
    design[:2] = .75 * np.eye(2)
    rows = np.zeros((32, len(design)))
    rows[1:3, 0] = [np.finfo(float).max, 2.**-1074][::1 if overflow_first else -1]
    rows[1 if scalar_first else 2, -1] = -1.
    with pytest.raises(FloatingPointError, match="overflow" if overflow_first else "underflow"):
        exact._exact_rows(design, rows, np.zeros((32, 2)), None)


@pytest.mark.parametrize("singular", [False, True])
def test_mixed_targets_do_not_retry_design_refusal(singular):
    design = np.ones((36, 2))
    if not singular:
        design[0, 0] = 2.**-150
    rows = np.ones((32, len(design)))
    rows[1::2, -1] = -1.
    with (patch.object(exact, "_pack_design", wraps=exact._pack_design) as packed,
          patch.object(exact, "_integer_pairs", wraps=exact._integer_pairs) as scalar):
        result = exact._exact_rows(design, rows, np.zeros((32, 2)), None)
    assert (result is None) == singular
    packed.assert_called_once()
    scalar.assert_called_once()


@pytest.mark.parametrize("shape", [(33, 5, 37), (127, 7, 19), (129, 9, 15), (257, 11, 9)])
@pytest.mark.parametrize("spread", [0, 13, 21])
def test_dense_products_keep_every_limb_on_uneven_shapes(shape, spread):
    n, r, m = shape
    rng = np.random.default_rng(100 + n)
    a = rng.uniform(.5, 1., (n, r))
    b = rng.uniform(.5, 1., (m, n))
    a[0, 0] *= 2.**-spread
    b[0, 1] *= 2.**-spread
    columns, scales = zip(*(exact._integers(col) for col in a.T))
    crosses, scale = exact._packed_crosses(a, b, scales)
    for row, products in zip(b, crosses):
        integers, denominator = exact._integers(row)
        for col, value in zip(columns, products):
            assert value * denominator == scale * sum(x*y for x, y in zip(integers, col))


def test_verified_map_proves_full_and_single_omission_faces():
    # G = I + 11ᵀ. The first three RHSs exercise substitution, adjugate,
    # and the exact inverse identity. The fourth omits column 1.
    a = np.vstack([np.eye(4), np.ones(4)])
    rows = np.array([[2., 2., 2., 2., 8.]]*3 + [[2., 0., 3., 4., 5.]])
    hints = np.array([[1., 1., 1., 1.]]*3 + [[1., 0., 1., 1.]])
    rows[:3] *= np.arange(1., 4.)[:, None]
    previous = []
    answer = exact._active_set_rows(a, rows, hints, None, previous=previous)
    np.testing.assert_array_equal(answer[:3], np.repeat([[2.], [4.], [6.]], 4, axis=1))
    np.testing.assert_array_equal(answer[3], [1., 0., 2., 3.])
    full = previous[4][(0, 1, 2, 3)]
    assert isinstance(full.verified, tuple)
    assert (0, 2, 3) not in previous[4]


def test_corrupted_full_inverse_is_rejected_even_for_unchanged_product():
    a = np.eye(4)
    previous = []
    rows = np.array([[1.]*4, [2.]*4])
    exact._active_set_rows(a, rows, rows, None, previous=previous)
    factor = previous[4][(0, 1, 2, 3)]
    factor.adjugate[0][:2] = [2, -1]
    with pytest.raises(FloatingPointError, match="stationarity"):
        exact._active_set_rows(a, rows[:1], rows[:1], None, previous=previous)


@pytest.mark.parametrize("exponent", [-420, 0, 20, 180])
def test_dense_design_scaling_reproduces_scalar_denominators(exponent):
    rng = np.random.default_rng(83)
    a = np.ldexp(rng.integers(0, 32, (67, 7)).astype(float), exponent + np.arange(7))
    a[0] = 0.
    previous = []
    rows = a.T[:3]
    exact._active_set_rows(a, rows, np.eye(7)[:3], None, previous=previous)
    expected = [exact._integers(col) for col in a.T]
    assert list(zip(previous[1], previous[2])) == expected
