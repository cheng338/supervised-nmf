"""Regression controls for integer and interval shortcuts."""

from itertools import combinations, islice

import numpy as np
import pytest

from supervised_nmf import _checked_math as math


@pytest.mark.parametrize("width", [1, 2, 3, 31, 65, 524288])
def test_unsigned_partial_sums_do_not_wrap(width):
    high = 2**63 - 1
    for limit in (2**34 - 1, high):
        delta = np.full((1, 1, width), limit, dtype=np.int64)
        delta[..., ::2] *= -1
        assert math._exact_squares(delta) == [[width * limit**2]]


def test_lattice_vote_agrees_with_unrestricted_refinement():
    for distances in ([1, 1, 1, 1], [2, 2**140, 3, 2**139],
                      [0, 7, 0, 9], [4, 1, 4, 2**140], [2**130, 2**130 + 1]):
        for i in range(1 << len(distances)):
            labels = [(i >> j) & 1 for j in range(len(distances))]
            ds, ys = zip(*sorted(zip(distances, labels)))
            winner, scores = math._lattice_vote(distances, labels)
            expected, probabilities = math._exact_result(ds, ys, True)
            assert winner == expected
            np.testing.assert_array_equal(scores, probabilities)


def test_nested_array_policy_override_is_checked_before_fitting():
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from supervised_nmf import NMFClassifier
    from supervised_nmf._knn_policy import search_decision

    base = Pipeline([("model", NMFClassifier())])
    search = GridSearchCV(base, {"model__knn_policy": np.array(["checked"])})
    with pytest.raises(ValueError, match="direct"):
        search_decision(search)
    assert search_decision(search, [{"param_grid": {"model__knn_policy": ["stock"]}}]) is None


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("labels_only", [False, True])
def test_shared_estimates_leave_each_vote_independent(weights, labels_only, monkeypatch):
    rng = np.random.RandomState(137)
    train = rng.random_sample((32, 3))
    y = rng.randint(2, size=len(train))
    query = rng.random_sample((66, 3))
    train[1:5] = train[0]
    query[0] = train[0]
    train[9], train[10], query[1] = [1., 1., 0.], [1., 0., 1.], [1., 0., 0.]
    order = math._FoldOrder()
    calls = []
    original = math._squared_distances

    def count(z, t):
        calls.append((len(z), len(t)))
        return original(z, t)

    def compare(k):
        args = (train, y, query, k, weights, "portable")
        expected = math.vote(*args, labels_only=labels_only)
        with monkeypatch.context() as patch:
            patch.setattr(math, "_squared_distances", count)
            actual = math.vote(*args, labels_only=labels_only, fold_order=order)
        np.testing.assert_array_equal(actual[0], expected[0])
        if labels_only:
            assert actual[1] is None
        else:
            np.testing.assert_array_equal(actual[1], expected[1])

    for k in (1, 3, 2, 6, 10, 31):
        compare(k)
    y[:] = 1 - y
    compare(2)
    assert calls == [(66, 32)]
    train[3] += 10
    compare(1)
    train[3] = train[0]
    query[0] += 10
    compare(5)
    assert len(calls) == 5
    compare(32)


@pytest.mark.parametrize("shared", [False, True])
def test_four_coordinate_cutoff_across_distance_tiles(shared):
    # The first three small squares round away when added one at a time
    # to 1. Adding them first can reverse the ranking or hide an exact tie.
    s = 2.**-27
    t = np.full((65537, 4), 2.)
    t[-2:] = [[-1., s, s, s], [s, s, s / 2, 1.]]
    y = np.zeros(len(t), dtype=int)
    y[-1] = 1
    q = np.zeros((1, 4))
    for value, expected in [(s / 2, 1), (s, 0)]:
        order = math._FoldOrder() if shared else None
        t[-1, 2] = value
        labels, scores, info = math.vote(t, y, q, 1, "uniform", "portable", fold_order=order)
        assert labels.tolist() == [expected]
        assert scores.tolist() == [[1 - expected, expected]]
        assert info["exact_search"] == 1


@pytest.mark.parametrize("span", [0, 20, 200])
def test_four_coordinate_mixed_remainder_uses_live_labels(monkeypatch, span):
    # Three hits in a five-neighbor vote. Four nonadjacent mixed queries
    # alone are below the lattice threshold. Both shares must round separately.
    q = np.ones((16, 4))
    q[:, 0] += np.arange(len(q)) / 32
    q[:, 3] = 2.**-span
    t = np.repeat(q, 6, axis=0)
    t[:, 1] += np.tile([0, 0, 0, 1, 2, 3], len(q)) / 256
    y = np.repeat(np.arange(len(q)) % 2, 6)
    order = math._FoldOrder()
    calls = []
    original = math._lattice_vote
    scalar = math.weighted_selected
    scalar_calls = []

    def observe_scalar(rows, z, labels, nc):
        scalar_calls.append(len(rows))
        return scalar(rows, z, labels, nc)

    def observe(ds, ys):
        calls.append(len(ds))
        return original(ds, ys)

    monkeypatch.setattr(math, "_lattice_vote", observe)
    monkeypatch.setattr(math, "weighted_selected", observe_scalar)
    for count in (0, 4, 5):
        mixed = np.arange(count) * 3
        y.reshape(-1, 6)[mixed, :3] = [0, 1, 1]
        expected = np.arange(len(q)) % 2
        scores = np.eye(2)[expected]
        expected[mixed] = 1
        scores[mixed] = [1/3, 2/3]
        calls.clear()
        scalar_calls.clear()
        for only in (True, False):
            a, p, info = math.vote(t, y, q, 5, "distance", "portable",
                                   labels_only=only, fold_order=order)
            assert info["exact_vote"] == len(q)
            np.testing.assert_array_equal(a, expected)
            if only:
                assert p is None
            else:
                np.testing.assert_array_equal(p, scores)
        assert calls == [5] * (2 * count if span <= 128 else 0)
        assert scalar_calls == [5] * (2 * count if span > 128 else 0)


def test_unanimous_outliers_do_not_change_the_mixed_vote_method(monkeypatch):
    # The four outlying probes would leave a narrow exponent range and
    # just 131072 coordinates if filtered before deciding how to vote.
    k = 2048
    t = np.ones((2 * k, 4))
    t[:, 0] = np.repeat([1., 2., 4096.], [k // 2, k // 2, k])
    y = (t[:, 0] == 2.).astype(int)
    q = np.ones((20, 4))
    q[:, 0] = 1.25
    q[::5, 0] = 4096.

    def unexpected(*args):
        pytest.fail("The scalar two-point reduction should handle this tile")

    scalar = math.weighted_selected
    calls = []

    def observe(rows, z, labels, nc):
        calls.append(z[0])
        return scalar(rows, z, labels, nc)

    monkeypatch.setattr(math, "weighted_selected", observe)
    monkeypatch.setattr(math, "_exact_squares", unexpected)
    monkeypatch.setattr(math, "_cached_vote", unexpected)
    a, p, info = math.vote(t, y, q, k, "distance", "portable")
    assert info["exact_vote"] == len(q)
    assert calls == [1.25] * 16
    assert not a.any()
    np.testing.assert_array_equal(p, ([[1., 0.]] + [[.75, .25]] * 4) * 4)


@pytest.mark.parametrize("k, m, same, remaining", [(32769, 3, 2, 1), (512, 32, 1, 32),
                                                   (512, 16, 1, 15), (511, 16, 1, 16)])
def test_unanimity_gate_accounts_for_entries_and_fraction(monkeypatch, k, m, same, remaining):
    t = np.ones((2 * k, 4))
    y = np.repeat([0, 1], k)
    ids = np.tile(np.arange(k), (m, 1))
    ids[same:, 0] = k
    q = np.ones((m, 4))
    out = np.empty((m, 3))
    info = {"exact_vote": 0}
    shapes = []
    exact = math._exact_squares

    def observe(delta):
        shapes.append(delta.shape)
        return exact(delta)

    monkeypatch.setattr(math, "_exact_squares", observe)
    math._verified_votes(t, y, q, k, ids, np.arange(m), out, info)
    assert shapes == [(remaining, k, 4)]
    assert info["exact_vote"] == m
    np.testing.assert_array_equal(out, [[1., 0., 0.]] * same + [
        [(k-1)/k, 1/k, 0.]] * (m-same))


@pytest.mark.parametrize("k, m, span, processed", [
    (511, 32, 20, 32), (512, 32, 20, 31), (512, 64, 9, 64),
    (512, 64, 10, 63), (512, 64, 128, 63), (512, 64, 129, 64),
    (513, 64, 20, 64),
])
def test_sparse_unanimity_uses_original_cached_vote_limits(monkeypatch, k, m, span, processed):
    t = np.ones((k + 1, 4))
    t[:, -1] = 2.**-span
    q = np.repeat(t[:1], m, axis=0)
    q[1::2, 0] = 1.125
    ids = np.tile(np.arange(k), (m, 1))
    at = np.arange(1, 2 * m, 2)[::-1]
    y = np.zeros(len(t), dtype=int)
    y[-1] = 1
    counts = []
    cached, exact, scalar = math._cached_vote, math._exact_squares, math.weighted_selected

    def record_cached(t, q, *args):
        counts.append(("cached", len(q)))
        return cached(t, q, *args)

    def record_exact(delta):
        counts.append(("lattice", len(delta)))
        return exact(delta)

    def record_scalar(*args):
        counts.append(("scalar", 1))
        return scalar(*args)

    monkeypatch.setattr(math, "_cached_vote", record_cached)
    monkeypatch.setattr(math, "_exact_squares", record_exact)
    monkeypatch.setattr(math, "weighted_selected", record_scalar)
    # The unanimous query shares k - 1 neighbors with every mixed query.
    # Move it from an exact hit to a positive distance and flip the labels.
    for row, winner in [(6, 0), (7, 1)]:
        ids[:, 0] = k
        ids[row, 0] = 0
        out = np.full((2 * m, 3), -1.)
        info = {"exact_vote": 0}
        counts.clear()
        math._verified_votes(t, y, q, k, ids, at, out, info)
        if span == 9:
            assert counts == [("lattice", processed)]
        elif span > 128 or k * m > 32768:
            assert counts == [("scalar", 1)] * processed
        else:
            assert counts == [("cached", processed)]
        assert info["exact_vote"] == m
        assert (out[::2] == -1.).all()
        want = np.tile([(k - 1) / k, 1 / k, winner], (m, 1))
        want[row, :2] = [1., 0.]
        if winner:
            want[:, :2] = want[:, 1::-1]
        np.testing.assert_array_equal(out[at], want)
        y[:] = 1 - y


def test_unfiltered_scalar_fallback_reuses_gathered_rows(monkeypatch):
    k = 16
    t = np.ones((k + 1, 4))
    t[:, -1] = 2.**-30
    q = t[:8]
    ids = np.tile(np.arange(k), (len(q), 1))
    y = np.arange(len(t)) % 2
    gathered = []
    vote = math.weighted_selected

    def observe(points, *args):
        gathered.append(points.base)
        return vote(points, *args)

    monkeypatch.setattr(math, "weighted_selected", observe)
    out = np.empty((len(q), 3))
    info = {"exact_vote": 0}
    math._verified_votes(t, y, q, k, ids, np.arange(len(q)), out, info)
    assert len(gathered) == info["exact_vote"] == len(q)
    assert gathered[0] is not None and all(a is gathered[0] for a in gathered)
    np.testing.assert_array_equal(out, [[.5, .5, 0.]] * len(q))


def test_shared_estimates_obey_limits_and_leave_overflow_to_exact_ranking(monkeypatch):
    t = np.array([[0., 1.], [1., 0.], [0., 0.]])
    q = np.array([[2.**520, 1.]])
    order = math._FoldOrder()
    assert order.estimates(t, q) is None
    assert order._data is None
    args = (t, np.array([0, 1, 0]), q, 1, "uniform", "portable")
    winner, _, route = math.vote(*args, fold_order=order)
    assert winner.tolist() == [1] and route["exact_search"] == 1
    monkeypatch.setattr(math, "_TILE", 3)
    assert order.estimates(t, t) is None
    assert order.estimates(t, t[:1]) is None


@pytest.mark.parametrize("m", [1, 2, 3, 8])
def test_compact_rank_merges_exact_ties_and_discards_late_failure(m):
    # Near the signed accumulation limit. The nearest rows straddle
    # chunks, while the tied remainder must stay in training order.
    peak = float(2**28 - 1)
    train = np.full((4099, 32), peak)
    train[[1023, 1024, 4095, 4096], 0] = 0.
    query = np.full((m, 32), -peak)
    query[:, -1] += np.arange(m)
    distances, ids, blocks = math._compact_rank(train, query, 64)
    assert blocks > 1
    expected = [1023, 1024, 4095, 4096, *range(60)]
    np.testing.assert_array_equal(ids, np.tile(expected, (m, 1)))
    for row, z in zip(distances, query):
        exact = [sum((int(x) - int(v)) ** 2 for x, v in zip(train[j], z))
                 for j in expected]
        assert row.tolist() == exact
    train[-1, 0] = -.5
    assert math._compact_rank(train, query, 64) is None
    y = np.zeros(len(train), dtype=int)
    y[-1] = 1
    out = np.empty((m, 3))
    info = {}
    math._exact_rank(train, y, query, 1, True, out, np.arange(m), info)
    assert "chunk_int64_rows" not in info
    np.testing.assert_array_equal(out, np.tile([0., 1., 1.], (m, 1)))


def test_compact_grid_preserves_subnormals_and_rejects_underflow():
    tiny = float.fromhex("0x1p-1074")
    a = np.array([tiny, -tiny, 0., -0.])
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(math._compact_grid(a, 1074), [1, -1, 0, 0])
        assert math._compact_grid(a, -1) is None
        assert math._compact_grid(a, 1073) is None


@pytest.mark.parametrize("shift", [-1022, -1, 0, 1, 1023, 1024, 1074])
def test_grid_conversion_matches_exact_dyadic_scaling(shift):
    unit = float.fromhex(f"0x1p{-shift}")
    with np.errstate(all="raise"):
        values = np.array([-unit, 0., -0., unit])
        np.testing.assert_array_equal(math._compact_grid(values, shift), [-1, 0, 0, 1])
        if shift < 1074:
            values[-1] = float.fromhex("0x1p-1074")
            assert math._compact_grid(values, shift) is None


def test_wide_grid_merges_large_squares_and_preserves_each_cutoff_tie():
    peak = 2**62 - 512
    train = np.full((4095, 32), float(peak))
    probes = np.full((8, 32), -float(peak))
    train[[511, 512, 1024], -1] = 0.
    train[-1, -1] = -peak
    train.flags.writeable = probes.flags.writeable = False
    assert math._compact_rank(train, probes, 3) is None
    ds, ids, blocks = math._compact_rank(train, probes, 3, wide=True)
    assert blocks == 8
    base = 31 * (2 * peak)**2
    assert base > 2**128
    assert ds.tolist() == [[base, base + peak**2, base + peak**2]] * 8
    assert ids.tolist() == [[4094, 511, 512]] * 8


def test_wide_grid_fallback_preserves_a_strict_winner_at_rounded_half():
    t = np.zeros((512, 2))
    t[:, 0] = 2.**61
    t[:, 1] = np.arange(len(t)) + 1.
    y = np.zeros(len(t), dtype=int)
    y[-1] = 1
    for offset, wide in [(0., True), (2.**-120, False)]:
        t[-1, 1] = offset
        w, p, info = math.vote(t, y, np.zeros((1, 2)), 2, "distance", "portable")
        assert info.get("wide_grid", 0) == int(wide)
        assert w.tolist() == [1] and p.tolist() == [[.5, .5]]


@pytest.mark.parametrize("duplicate", [True, False])
def test_short_wide_batch_respects_duplicate_distance_sharing(duplicate):
    t = np.ones((512, 16))
    t[:, 0] += (np.arange(len(t)) % (8 if duplicate else len(t))) * np.spacing(1.)
    q = np.zeros((8, 16))
    q[:, -1] = 1 + np.arange(8) * np.spacing(1.)
    y = np.zeros(len(t), dtype=int)
    y[8] = 1
    _, p, info = math.vote(t, y, q, 64, "uniform", "portable")
    assert info["batch_integer" if duplicate else "wide_grid"] == 8
    if duplicate:
        assert info["unique_training"] == 8
    np.testing.assert_array_equal(p[:, 1], np.full(8, 1 / 64))


@pytest.mark.parametrize("n, k", [(4351, 8), (4607, 9), (8193, 64)])
def test_grouped_cutoff_keeps_repeated_residues_tail_and_ties(monkeypatch, n, k):
    values = np.full((16, n), 10.)
    stride = n // (n // (256 if k <= 8 else 512))
    values[0, ::stride] = 1.
    values[1, -k:] = 0.
    values[2, ::3] = 0.
    values[3, -1] = np.nextafter(10., 0.)
    original = math._grouped_boundary
    calls = []

    def observe(*args):
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(math, "_grouped_boundary", observe)
    ids, left, right, finite = math._boundary(values, k)
    assert calls == [k] and finite.all()
    expected = np.sort(values, axis=1)
    np.testing.assert_array_equal(left, expected[:, k - 1])
    np.testing.assert_array_equal(right, expected[:, k])
    for i, row in enumerate(ids):
        assert len(set(row)) == k + 1
        np.testing.assert_array_equal(np.sort(values[i, row]), expected[i, :k + 1])
    values[0, 0] = np.inf
    assert not math._boundary(values, k)[-1][0]
    assert calls == [k]


def test_transpose_and_norms_are_private_to_each_vote(monkeypatch):
    rng = np.random.default_rng(593)
    t = rng.random((4096, 16))
    y = np.arange(len(t)) % 2
    q = t[:129].copy()
    original = math._coarse_boundary
    buffers = []

    def observe(*args, **kwargs):
        buffers.append(kwargs["prepared"])
        return original(*args, **kwargs)

    monkeypatch.setattr(math, "_coarse_boundary", observe)
    for j in range(2):
        w, p, _ = math.vote(t, y, q, 5, "distance", "portable")
        assert w[0] == j and p[0, j] == 1.
        assert buffers[-3] is buffers[-2] is buffers[-1]
        norms, transposed = buffers[-1]
        assert not np.shares_memory(transposed, t) and transposed.flags.c_contiguous
        np.testing.assert_array_equal(transposed, t.T)
        np.testing.assert_array_equal(norms, np.einsum("ij,ij->i", t, t, optimize=False))
        t[[0, 1]] = t[[1, 0]]
    assert buffers[0] is not buffers[-1]
    math.vote(t, y, q[:31], 5, "distance", "portable")
    assert buffers[-1] is None


@pytest.mark.parametrize("d, n, m, k", [(8, 4096, 16, 1), (16, 8192, 32, 5),
                                        (27, 4097, 64, 8), (32, 16384, 32, 3)])
def test_single_tile_screen_preserves_integer_membership(d, n, m, k):
    rng = np.random.default_rng(590 + d)
    train = rng.integers(-2**24, 2**24, (n, d))
    query = rng.integers(-2**24, 2**24, (m, d))
    # Signed differences, squares and sums all fit int64.
    expected = np.array([np.argsort(((train - z)**2).sum(1), kind="stable")[:k]
                         for z in query])
    t = train.astype(float)
    q = query.astype(float)
    tt = np.einsum("ij,ij->i", t, t)
    qq = np.einsum("ij,ij->i", q, q)
    ids, safe, _, _ = math._screen_neighbors(q, t, k, tt, qq, tt.max() + qq, [])
    assert safe.all()
    np.testing.assert_array_equal(np.sort(ids), np.sort(expected))


def test_single_tile_guard_equality_and_exact_tie_order():
    rng = np.random.default_rng(591)
    t = rng.uniform(-1., 1., (4097, 27))
    q = rng.uniform(-1., 1., (16, 27))
    q[0] = 0.
    q[0, 0] = 4.
    t[0:32] = q[0]
    t[0:32, 1] = 2.**-5
    t[32] = 0.
    t[32, 1:4] = 4.
    t[-1] = q[0]
    # cap=64, guard=2**-10. All 33 rows must survive the equal gap.
    pending = []
    _, safe, _, _ = math._coarse_boundary(q, t, 1, screen=True, unresolved=pending)
    assert not safe[0] and safe[1:].all()
    np.testing.assert_array_equal(np.flatnonzero(pending[0]), [*range(32), 4096])
    y = np.zeros(len(t), dtype=int)
    y[-1] = 1
    # Both candidates have the same binary32 estimate. The last partial
    # group wins by a strict gap, then loses the tie to the earlier row.
    t[1:32, 1] = 1.
    t[0, 1] = 2.**-30
    for distance, expected in [(0., 1), (-2.**-30, 0)]:
        t[-1, 1] = distance
        for weights in ("distance", "uniform"):
            args = t, y, q, 1, weights, "portable"
            labels, scores, _ = math.vote(*args)
            assert labels[0] == expected
            np.testing.assert_array_equal(scores[0], [1 - expected, expected])
            np.testing.assert_array_equal(labels, math.vote(*args, labels_only=True)[0])


def test_single_tile_weights_use_original_values_and_live_labels():
    rng = np.random.default_rng(592)
    t = rng.uniform(-1., 1., (8192, 16))
    q = rng.uniform(-1., 1., (32, 16))
    q[0] = t[:3] = 1.
    t[:3, 0] += np.arange(1, 4) * 2.**-30
    y = np.zeros(len(t), dtype=int)
    y[0] = 1
    for expected in (1, 0):
        args = t, y, q, 2, "distance", "portable"
        labels, scores, _ = math.vote(*args)
        assert labels[0] == expected
        np.testing.assert_array_equal(scores[0, [expected, 1 - expected]], [2 / 3, 1 / 3])
        np.testing.assert_array_equal(labels, math.vote(*args, labels_only=True)[0])
        y[:2] = 1 - y[:2]


@pytest.mark.parametrize("style", ["shuffled", "interleaved", "sphere"])
def test_single_tile_schedules_crowded_sites_and_common_norms(style):
    rng = np.random.default_rng(593)
    t = rng.uniform(.5, 1., (8192, 16))
    q = rng.uniform(.5, 1., (32, 16))
    if style == "interleaved":
        centers = np.full((7, 16), .5)
        centers[np.arange(7), np.arange(7)] = 1 + np.arange(7) / 64
        t = centers[np.arange(len(t)) % 7]
        t[:, -1] += (np.arange(len(t)) // 7 + 1) * 2.**-18
        q = centers[np.arange(len(q)) % 3]
    elif style == "shuffled":
        t = t[rng.permutation(len(t)) // 16]
    else:
        t /= np.linalg.norm(t, axis=1)[:, None]
        q /= np.linalg.norm(q, axis=1)[:, None]
    tt = np.einsum("ij,ij->i", t, t)
    qq = np.einsum("ij,ij->i", q, q)
    result = math._screen_neighbors(q, t, 5, tt, qq, tt.max() + qq, [])
    assert (result is not None) == (style == "sphere")
    ids, safe, _, _ = math._coarse_boundary(q, t, 5, screen=True, unresolved=[])
    assert safe.all()
    direct = math._squared_distances(q, t)
    expected = np.argsort(direct, axis=1, kind="stable")[:, :5]
    np.testing.assert_array_equal(np.sort(ids), np.sort(expected))


@pytest.mark.parametrize("style", ["crowded", "separated", "mixed"])
def test_single_tile_near_origin_checks_the_lowest_norms(style):
    rng = np.random.default_rng(594)
    t = rng.uniform(.5, 1., (8192, 16))
    q = rng.uniform(-1., 1., (32, 16)) * 2.**-38
    q[0] = 0.
    if style != "separated":
        # A narrow ring at the minimum misses every sampled row.
        rows = np.arange(1, 8000, 16)
        t[rows] = 0.
        t[rows, rows % 15] = 1. + rows * 2.**-33
    if style == "mixed":
        q[1:] = t[500:531]
    tt = np.einsum("ij,ij->i", t, t)
    qq = np.einsum("ij,ij->i", q, q)
    result = math._screen_neighbors(q, t, 5, tt, qq, tt.max() + qq, [])
    assert (result is None) == (style == "crowded")
    if style == "crowded":
        ids, safe, _, _ = math._coarse_boundary(q, t, 5, screen=True, unresolved=[])
        assert safe.all()
        np.testing.assert_array_equal(np.sort(ids), np.tile(rows[:5], (len(q), 1)))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_single_tile_reuses_only_identical_probes(weights):
    t = np.ones((4096, 8))
    t[:3] = 0.
    t[2, 0] = 2.**-48
    q = np.zeros((16, 8))
    q[1::2] = -0.
    y = np.zeros(len(t), dtype=int)
    y[2] = 1
    args = t, y, q, 1, weights, "portable"
    for winner in (0, 1):
        labels, scores, info = math.vote(*args)
        assert info["reused"] == len(q) - 1 and info["hits"] == 1
        assert (labels == winner).all() and (scores[:, winner] == 1.).all()
        predicted, _, route = math.vote(*args, labels_only=True)
        np.testing.assert_array_equal(predicted, labels)
        assert route["hits"] == 1 and route["reused"] == len(q) - 1
        y[0] = 1
    y[0] = 0
    q[-1] = t[2]
    labels, scores, info = math.vote(*args)
    assert info["reused"] == 0 and labels.sum() == 1
    assert labels[-1] == 1 and scores[-1, 1] == 1.
    q[:] = .125
    _, _, info = math.vote(*args)
    assert info["reused"] == len(q) - 1 and info["hits"] == 0


def test_interleaved_duplicate_blocks_keep_training_order_and_live_votes():
    # Both sampling strides see distinct centers. The exact cutoff is in
    # the first eight copies of the same site for each query.
    positions = np.arange(1025)
    centers = np.zeros((len(positions), 16))
    centers[:, 0] = 1 + positions / 1024
    centers[positions, 1 + positions % 15] = .125
    t = np.tile(centers, (8, 1))
    q = centers[:32].copy()
    q[np.arange(32), 1 + np.arange(32) % 15] += 1 / 256
    pending = []
    ids, safe, _, _ = math._coarse_boundary(q, t, 5, screen=True, unresolved=pending)
    assert safe.all() and not pending
    np.testing.assert_array_equal(ids, np.arange(32)[:, None] + np.arange(5) * 1025)
    y = np.repeat([1, 0, 1, 0, 1, 0, 0, 0], 1025)
    for winner in (1, 0):
        args = t, y, q, 5, "distance", "portable"
        labels, scores, _ = math.vote(*args)
        assert (labels == winner).all()
        np.testing.assert_array_equal(scores[:, winner], np.full(len(q), .6))
        np.testing.assert_array_equal(labels, math.vote(*args, labels_only=True)[0])
        y[:] = 1 - y


def test_duplicate_cutoff_band_requires_identical_points():
    t = np.zeros((9, 16))
    t[:, 0] = 1.
    t[[2, 5, 8], 0] = [.5, .25, 3.]
    pool = np.arange(len(t))
    q = np.zeros(16)
    ids = math._screen_pool(t, q, pool, 5)
    np.testing.assert_array_equal(ids, [5, 2, 0, 1, 3])
    # A strict improvement within the error bound must not be skipped.
    t[7, 0] = np.nextafter(1., 0.)
    assert math._screen_pool(t, q, pool, 5) is None
    t[7, 0] = -1.
    assert math._screen_pool(t, q, pool, 5) is None


def test_large_candidate_pool_checks_hits_and_the_whole_site():
    t = np.ones((80, 16))
    pool = np.arange(0, len(t), 2)
    q = np.zeros(16)
    np.testing.assert_array_equal(math._screen_pool(t, q, pool, 5), pool[:5])
    t[20] = 0.
    assert math._screen_pool(t, q, pool, 5) is None
    t[pool[:5]] = 0.
    np.testing.assert_array_equal(math._screen_pool(t, q, pool, 5), pool[:5])


def test_compact_merge_with_blocks_shorter_than_k():
    train = np.zeros((129, 256))
    train[:-1, 0] = 1.
    q = np.zeros((64, 256))
    q[:, 1] = np.arange(64)
    _, ids, blocks = math._compact_rank(train, q, 64)
    assert blocks == 17
    np.testing.assert_array_equal(ids, np.tile([128, *range(63)], (64, 1)))


def test_compact_weighted_vote_keeps_the_late_winner_and_first_four_ties():
    train = np.zeros((1501, 32))
    columns = list(islice(combinations(range(29), 3), 1500))
    train[np.arange(1500)[:, None], columns] = 1.
    y = np.ones(len(train), dtype=int)
    y[:4] = 0
    q = np.eye(32)[-3:]
    w, p, info = math.vote(train, y, q, 5, "distance", "portable")
    # The last row has distance one. All other rows have distance two,
    # so the first four contribute double its total weight to class zero.
    assert info["chunk_int64_rows"] == 3 and info["chunk_blocks"] == 2
    np.testing.assert_array_equal(w, np.zeros(3))
    np.testing.assert_array_equal(p, np.tile([2 / 3, 1 / 3], (3, 1)))


@pytest.mark.parametrize("compressed", [False, True])
def test_rank_exclusions_use_the_right_fold_tile_and_training_rows(compressed):
    # Interleave duplicate rows so their removal changes all later indices.
    t = np.column_stack((np.arange(768.), np.zeros(768)))
    if compressed:
        t = np.insert(t, np.arange(0, 768, 3), [-10., 0.], axis=0)
    y = (t[:, 0].astype(int) % 3 != 1).astype(int)
    q = np.column_stack((np.arange(131.) + 5.5, np.ones(131)))
    q[66] = q[65]
    fold = math._FoldOrder()
    for k in (1, 5):
        ids = np.argsort(((q[:, None] - t)**2).sum(axis=2), kind="stable")[:, :k]
        ones = y[ids].sum(axis=1)
        for order in (None, fold):
            w, p, info = math.vote(t, y, q, k, "uniform", "portable", fold_order=order)
            assert info["split_rank_rows"] == len(q) - 1
            np.testing.assert_array_equal(w, 2 * ones > k)
            np.testing.assert_array_equal(p, np.column_stack((k - ones, ones)) / k)


def test_rank_filter_bounds_copied_coordinates(monkeypatch):
    t = np.zeros((512, 16))
    t[-64:] = 2.
    probes = np.ones((1, 16)) / 4
    ids = np.array([0])
    monkeypatch.setattr(math, "_TILE", 448 * 16 - 1)
    assert math._rank_pools(t, probes, 1, ids, None) == {None: [0]}
    monkeypatch.setattr(math, "_TILE", 448 * 16)
    mask, = math._rank_pools(t, probes, 1, ids, None)
    np.testing.assert_array_equal(np.frombuffer(mask, np.bool_), np.arange(512) < 448)


@pytest.mark.parametrize("n, scale", [(1024, 1.), (1025, 1.), (1024, 1.416)])
def test_overlapping_exact_searches_retain_shared_batch_and_ties(n, scale):
    # Each query has a different near-tie window. The union fits one
    # integer batch, including when the unfiltered table is too large.
    t = np.zeros((n, 4))
    t[:, 0] = 1.
    t[:, 1] = np.arange(n) * scale * 2.**-30
    query = np.zeros((32, 4))
    centers = 448 + 3 * np.arange(len(query))
    query[:, 1] = t[centers, 1]
    y = (np.arange(n) % 3 == 0).astype(int)
    w, p, info = math.vote(t, y, query, 5, "uniform", "portable")
    ones = y[centers[:, None] + np.arange(-2, 3)].sum(axis=1)
    assert info["batch_integer"] == info["split_rank_rows"] == len(query)
    np.testing.assert_array_equal(w, 2 * ones > 5)
    np.testing.assert_array_equal(p, np.column_stack((5 - ones, ones)) / 5)


@pytest.mark.parametrize("step, scale, expected", [(3, 1., "mixed"), (25, 3., "batch"),
                                                   (30, 64., "compact")])
def test_fragmented_rank_pools_preserve_membership(step, scale, expected):
    t = np.zeros((1024, 4))
    t[:, 0] = 1.
    t[:, 1] = np.arange(len(t)) * scale * 2.**-30
    q = np.zeros((32, 4))
    centers = 512 + (np.arange(32) - 16) * step
    q[:, 1] = t[centers, 1]
    if expected == "mixed":
        # Every row survives the last probe. The other windows can still
        # share one bounded batch.
        q[-1, 0] = -8.
    y = np.arange(len(t)) % 2
    w, p, info = math.vote(t, y, q, 5, "uniform", "portable")
    ones = y[centers[:, None] + np.arange(-2, 3)].sum(axis=1)
    np.testing.assert_array_equal(w, 2 * ones > 5)
    np.testing.assert_array_equal(p, np.column_stack((5 - ones, ones)) / 5)
    if expected == "mixed":
        assert info["split_rank_rows"] == info["batch_integer"] == 31
    elif expected == "batch":
        assert info["batch_integer"] == 32
    else:
        assert info["chunk_int64_rows"] == 32


@pytest.mark.parametrize("prepared", [False, True])
def test_negative_estimate_can_certify_membership_but_never_a_hit(prepared):
    t = np.zeros((4096, 16))
    t[:, 0] = 3.
    q = np.zeros((32, 16))
    q[:, 0] = 1 + 11 * 2.**-30
    t[0, 0] = 1 + 12 * 2.**-30
    y = np.arange(len(t)) % 2

    def screen(k, mask=None):
        table = (np.einsum("ij,ij->i", t, t), t.T.copy()) if prepared else None
        ids, safe, negative, _ = math._coarse_boundary(q, t, k, prepared=table, unresolved=mask)
        assert negative.all()
        return ids, safe

    # The first squared distance is 2**-60, estimated as -2**-52.
    ids, safe = screen(1)
    assert safe.all() and (ids == 0).all()
    t[1] = q[0]
    mask = []
    _, safe = screen(1, mask)
    assert not safe.any()
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), [0, 1])
    ids, safe = screen(2)
    assert safe.all()
    np.testing.assert_array_equal(np.sort(ids), np.tile([0, 1], (len(q), 1)))
    for k in (1, 2):
        winners, scores, _ = math.vote(t, y, q, k, "distance", "portable")
        assert (winners == 1).all() and (scores[:, 1] == 1.).all()

    # The strict winner survives even when both shares round to one half.
    t[1] = t[0]
    t[1, 1] = 2.**-80
    for only in (False, True):
        winners, scores, _ = math.vote(t, 1 - y, q, 2, "distance", "portable", labels_only=only)
        assert (winners == 1).all()
        assert scores is None if only else (scores == .5).all()


@pytest.mark.parametrize("m", [4, 32])
def test_signed_gap_equality_keeps_every_candidate(m):
    eps = 2.**-52
    offset = (2**25 + 1) * eps
    t = np.zeros((4096, 28))
    t[:, :3] = (1., 1., 1. - offset)
    t[:33, :3] = (1. + 2**26 * eps, 0., 0.)
    q = np.zeros((m, 28))
    q[:, 0] = 1. + offset
    # cap = 4, guard = 2**-38, a = -eps. Equality cannot exclude a tie.
    t[1:33, 1] = 2.**-19
    mask = []
    _, safe, negative, _ = math._coarse_boundary(q, t, 1, unresolved=mask)
    assert negative.all() and not safe.any()
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), np.arange(33))
    t[1:33, 1] *= 2
    ids, safe, negative, _ = math._coarse_boundary(q, t, 1)
    assert negative.all() and safe.all() and (ids == 0).all()


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_nonfinite_extrema_discard_mixed_pool(monkeypatch, bad):
    t = np.zeros((4096, 16))
    t[:, 0] = 3.
    t[:40, 0] = 1 + 12 * 2.**-30
    t[1:40, 1] = 2.**-30
    q = np.zeros((16, 16))
    q[:, 0] = 1 + 11 * 2.**-30
    t[40, 0] = 2 * t[0, 0]
    q[0, 0] *= 2
    original = math._boundary

    def inject(s, k):
        if s[0, 40] < 0:
            s[-1, -1] = bad
        return original(s, k)

    monkeypatch.setattr(math, "_boundary", inject)
    mask = []
    ids, safe, _, _ = math._coarse_boundary(q, t, 1, unresolved=mask)
    assert not mask and safe.sum() == 1 and safe[0] and ids[0, 0] == 40
    y = np.zeros(len(t), dtype=int)
    y[40] = 1
    winners, _, _ = math.vote(t, y, q, 1, "uniform", "portable")
    assert winners[0] == 1 and winners.sum() == 1


def test_signed_outlier_keeps_ordinary_weighted_batch(monkeypatch):
    rng = np.random.default_rng(589)
    t = rng.uniform(.5, 1., (4096, 16))
    q = rng.uniform(.5, 1., (32, 16))
    t[:6] = q[-1] = 0.
    q[-1, 0] = 16 * (1 + 11 * 2.**-30)
    t[:6, 0] = 16 + np.arange(6) / 100
    t[0, 0] = 16 * (1 + 12 * 2.**-30)
    t[:6, -1] = q[-1, -1] = 2.**-1024
    y = np.arange(len(t)) % 2
    original, sizes = math._lattice, []

    def trace(t, q, *args):
        sizes.append(len(q))
        return original(t, q, *args)

    monkeypatch.setattr(math, "_lattice", trace)
    w, p, _ = math.vote(t, y, q, 5, "distance", "portable")
    assert sorted(sizes) == [1, 31]
    for rows in (slice(-1, None), slice(None, -1)):
        a, b, _ = math.vote(t, y, q[rows], 5, "distance", "portable")
        np.testing.assert_array_equal(w[rows], a)
        np.testing.assert_array_equal(p[rows], b)


@pytest.mark.parametrize("size,d,prune", [(32, 16, False), (32, 128, True), (511, 16, True)])
def test_signed_pool_pruning_before_exact_ranking(monkeypatch, size, d, prune):
    t = np.zeros((4096, d))
    t[:, 0] = 3.
    t[:size, 0] = 1 + 12 * 2.**-30
    t[6:size, 1] = np.arange(1, size - 5) * 2.**-29
    q = np.zeros((32, d))
    q[:, 0] = 1 + 11 * 2.**-30
    q[:, 2] = np.arange(len(q)) * 2.**-40
    y = np.arange(len(t)) % 2
    original, sizes = math._rank_pools, []

    def trace(t, *args, **kwargs):
        sizes.append(len(t))
        return original(t, *args, **kwargs)

    monkeypatch.setattr(math, "_rank_pools", trace)
    w, p, _ = math.vote(t, y, q, 5, "distance", "portable")
    assert sizes == ([size] if prune else [])
    assert (w == 0).all()
    np.testing.assert_array_equal(p, np.tile([.6, .4], (len(q), 1)))


@pytest.mark.parametrize("k", [5, 64])
def test_dense_hits_stay_out_of_other_weighted_votes(monkeypatch, k):
    t = np.zeros((4096, 16))
    t[:, 0] = 3.
    t[0, 0] = 1 + 12 * 2.**-30
    t[1:k, 0] = 1 + np.arange(1, k) / 128
    q = np.zeros((128, 16))
    q[:, 0] = 1 + 11 * 2.**-30
    y = np.arange(len(t)) % 2
    # Two clusters of exact copies. Only the first has a negative
    # estimate nearby. Neither cluster belongs in the other votes.
    hit = np.array([1, 11, 62, 63, 64, 65, 91, 112])
    for j, pos in enumerate((128, 256)):
        probe = q[0].copy()
        probe[0] = 16 * q[0, 0] if j == 0 else 8.
        probe[-1] = 2.**-1074
        q[hit[j::2]] = probe
        t[pos:pos + 80] = probe
        if j == 0:
            t[pos + 79, 0] = 16 * t[0, 0]
    original, sizes = math._lattice, []

    def trace(t, q, *args):
        sizes.append(len(q))
        return original(t, q, *args)

    monkeypatch.setattr(math, "_lattice", trace)
    for flip in (False, True):
        if flip:
            y[128] = 1
            y[257] = 0
        sizes.clear()
        w, p, info = math.vote(t, y, q, k, "distance", "portable")
        assert sizes == [60, 60]
        assert info["hits"] == 8 and info["exact_vote"] == 120
        for j, pos in enumerate((128, 256)):
            ones = y[pos:pos + k].sum()
            scores = np.tile([(k - ones) / k, ones / k], (4, 1))
            np.testing.assert_array_equal(p[hit[j::2]], scores)
            assert (w[hit[j::2]] == (2 * ones > k)).all()
        labels, _, info = math.vote(t, y, q, k, "distance", "portable", labels_only=True)
        np.testing.assert_array_equal(w, labels)
        assert info["hits"] == 8 and info["exact_vote"] + info["margin"] == 120


@pytest.mark.parametrize("layout", ["strict", "tied", "broad", "contiguous", "miss"])
def test_large_coarse_pool_uses_only_full_direct_bounds(layout, monkeypatch):
    t = np.zeros((9000, 256))
    t[:, 0] = 3.
    q = np.zeros((4, 256))
    q[:, 0] = 1 + 11 * 2.**-30
    q[:, 2] = np.arange(4) * 2.**-43
    y = np.arange(len(t)) % 3 % 2
    rows = np.arange(4100) * (1 if layout == "contiguous" else 2)
    t[rows, 0] = 1 + 12 * 2.**-30
    t[rows, 1] = np.arange(len(rows)) * 2.**-39
    if layout == "tied":
        t[rows[:6], 1] = 0.
    elif layout == "broad":
        t[rows, 1] = np.where(y[rows], 1., -1.) * 2.**-31
    elif layout == "miss":
        # The sample looks separated but almost all unsampled rows tie.
        t[rows[np.arange(len(rows)) % 128 != 0], 1] = 0.
    original, seen = math._coarse_pool, []

    def watch(t, q, mask, *args):
        np.testing.assert_array_equal(np.flatnonzero(mask), rows)
        chosen, squared = original(t, q, mask, *args)
        if layout == "contiguous":
            assert np.shares_memory(t[chosen], t)
        retained = np.arange(len(t))[chosen]
        size = {"strict": 5, "tied": 6}.get(layout, len(rows))
        np.testing.assert_array_equal(retained, rows[:size])
        assert (squared is None) == (layout in ("broad", "contiguous"))
        if squared is not None:
            np.testing.assert_array_equal(squared, math._squared_distances(q, t[chosen]))
        seen.append(size)
        return chosen, squared

    monkeypatch.setattr(math, "_coarse_pool", watch)
    # Only the first six candidates can enter the first five, including
    # a possible tie resolved by original training position.
    earliest = rows[:6]
    for weights in ("uniform", "distance"):
        w, p, _ = math.vote(t[earliest], y[earliest], q, 5, weights, "portable")
        a, b, _ = math.vote(t, y, q, 5, weights, "portable")
        np.testing.assert_array_equal(a, w)
        np.testing.assert_array_equal(b, p)
    assert len(seen) == 2
