"""Checked two-dimensional pruning against exact ties and full portable votes."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier
from supervised_nmf._checked import record_routes
from supervised_nmf._checked_index import Boxes
from supervised_nmf._checked_math import vote


@pytest.fixture(scope="module", autouse=True)
def _serial():
    with threadpool_limits(limits=1):
        yield


def _compare(index, t, y, q, k, weights, reason, *, labels_only=False):
    args = (t, y, q, k, weights, "portable")
    labels, scores, _ = vote(*args, labels_only=labels_only)
    actual, probabilities, route = vote(*args, labels_only=labels_only, index=index)
    assert route["route"] == "portable" and route["boxes"] == reason
    np.testing.assert_array_equal(actual, labels)
    if labels_only:
        assert scores is probabilities is None
    else:
        np.testing.assert_array_equal(probabilities, scores)
    return actual, probabilities


@pytest.mark.parametrize("scale", [1., 2.**400, 2.**-1074])
def test_entire_tied_shell_and_adjacent_queries(scale):
    # The first 128 rows alternate between two different leaves. Their
    # squared-distance difference D(3s,4s) - D(5s,0) is 4s(x - 2y).
    # At s=1 the tie below gives unequal binary64 estimates. At the
    # smallest s even the squares for the non-tied probes round to zero.
    t = np.full((8192, 2), [4 * scale, 16 * max(1., scale)])
    t[:128:2] = [5 * scale, 0.]
    t[1:128:2] = [3 * scale, 4 * scale]
    y = 1 - np.arange(len(t)) % 2
    d = (11 * 2.**-54) * scale
    with np.errstate(under="ignore"):
        q = np.array([[2*d, d], [np.nextafter(2*d, -np.inf), d],
                      [np.nextafter(2*d, np.inf), d], t[0], t[1]])
    index = Boxes.build(t)
    ids, reason = index.candidates(t, q, 5)
    assert reason == "pruned" and set(range(128)).issubset(ids[0])
    for weights in ("uniform", "distance"):
        labels, scores, route = vote(t, y, q, 5, weights, "portable", index=index)
        assert route["boxes"] == "pruned"
        np.testing.assert_array_equal(labels, [1, 0, 1, 1, 0])
        np.testing.assert_array_equal(scores, [[.4, .6], [1, 0], [0, 1], [0, 1], [1, 0]])


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_full_leaf_and_single_row_tail_with_padding(weights):
    # Strictly increasing coordinates put row 8192 alone in the last
    # cell. It is both an exact hit and the row that -1 would address.
    t = np.repeat(np.arange(8193., dtype=float)[:, None], 2, axis=1)
    y = np.zeros(len(t), dtype=int)
    y[-1] = 1
    index = Boxes.build(t)
    q = t[[0, -1]]
    ids, reason = index.candidates(t, q, 64)
    assert reason == "pruned"
    for row, expected in zip(ids, (range(64), range(8128, 8193)), strict=True):
        assert (row == -1).any()
        np.testing.assert_array_equal(np.sort(row[row >= 0]), list(expected))
    # The single query retains exactly k rows. In the batch its first
    # excluded estimate is padding. Both must give the same answer.
    _compare(index, t, y, q[:1], 64, weights, "pruned")
    _, scores = _compare(index, t, y, q, 64, weights, "pruned")
    assert scores[1, 1] == (1. if weights == "distance" else 1/64)
    _compare(index, t, y, q + .25, 64, weights, "pruned", labels_only=True)


def test_changed_labels_and_geometry_are_read_at_vote_time():
    t = np.repeat(np.arange(8192.)[:, None], 2, axis=1)
    y = np.arange(len(t)) % 2
    q = t[[-1]]
    index = Boxes.build(t)
    for labels in (y, 1 - y):
        result, _ = _compare(index, t, labels, q, 1, "distance", "pruned")
        assert result[0] == labels[-1]
    # An earlier hit outside the original candidate set changes the winner.
    t[0] = q[0]
    result, _ = _compare(index, t, y, q, 1, "distance", "stale")
    assert result[0] == y[0]
    t[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        vote(t, y, q, 1, "distance", "portable", index=index)


def test_dense_overflow_and_oversize_fall_back_to_full_vote():
    t = np.zeros((8192, 2))
    y = np.arange(len(t)) % 2
    q = t[:1].copy()
    index = Boxes.build(t)
    _compare(index, t, y, q, 5, "uniform", "dense")
    _compare(index, t, y, q, 65, "uniform", "size")
    t[0, 0] = 2.**900
    _compare(Boxes.build(t), t, y, q, 1, "uniform", "nonfinite")


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 64])
def test_mixed_boxes_preserve_cutoff_ties_tail_and_query_order(weights, k):
    t = np.repeat(np.arange(8193.)[:, None], 2, axis=1)
    t[:4096] = 0.
    y = np.arange(len(t)) % 2
    index = Boxes.build(t)
    # The dense probes differ by a sign bit. The sparse probes include
    # an odd-k cutoff tie, a single-row final leaf and an off-grid vote.
    q = np.array([[6011.5, 6011.5], [0., 0.], t[-1], [-0., 0.],
                  [6011.5, 6011.5], [0., 0.], [6041.25, 6041.25]])
    assert index.candidates(t, q, k) == (None, "dense")
    args = t, y, q, k, weights, "portable"
    expected, scores, _ = vote(*args)
    for labels_only in (False, True):
        labels, actual, info = vote(*args, index=index, labels_only=labels_only)
        assert info["boxes"] == "split"
        assert info["split_index_rows"] == 3 and info["split_dense_rows"] == 2
        assert info["dense_copies"] == 2
        np.testing.assert_array_equal(labels, expected)
        if labels_only:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, scores)


def test_dense_reuse_stays_inside_each_block_and_reads_current_labels():
    t = np.zeros((8192, 2))
    index = Boxes.build(t)
    q = np.zeros((65, 2))
    q[1::2, 0] = -0.
    y = np.arange(len(t)) % 2
    for winner, pair in enumerate(([.6, .4], [.4, .6])):
        labels, scores, info = vote(t, y, q, 5, "distance", "portable", index=index)
        np.testing.assert_array_equal(labels, np.full(len(q), winner))
        np.testing.assert_array_equal(scores, np.tile(pair, (len(q), 1)))
        assert info["box_rows"] == {"dense": 65}
        assert info["hits"] == 5 and info["dense_copies"] == 60
        y[:] = 1 - y


def test_distinct_queries_can_fit_the_box_budget_after_dense_reuse():
    t = np.repeat(np.arange(65536.)[:, None], 2, axis=1)
    t[:9216] = 0.
    index = Boxes.build(t)
    y = np.arange(len(t)) % 2
    q = t[:32].copy()
    # 9216 candidates fit the density limit but exceed the tile budget
    # for 32 queries. A single distinct probe fits both limits.
    assert index.candidates(t, q, 5) == (None, "dense")
    labels, scores, info = vote(t, y, q, 5, "uniform", "portable", index=index)
    assert info["boxes"] == "pruned" and info["box_width"] == 9216
    assert info["dense_copies"] == 31
    np.testing.assert_array_equal(labels, np.zeros(32, dtype=int))
    np.testing.assert_array_equal(scores, np.tile([.6, .4], (32, 1)))


@pytest.mark.parametrize("labels_only", [True, False])
@pytest.mark.parametrize("constant", [True, False])
def test_tied_sparse_boxes_share_refinement_in_mixed_block(labels_only, constant, monkeypatch):
    from supervised_nmf import _checked_math as cm

    t = np.repeat([[0., 0.], [1., 1.], [2., 2.]], [4096, 2048, 2048], axis=0)
    if not constant:
        # Leave one slightly farther point in each pool, defeating the
        # identical-coordinate shortcut without changing the selected rows.
        t[[6143, 8191], 0] -= .001
    y = np.arange(len(t)) % 2
    y[4096:4101] = [1, 1, 0, 1, 1]
    q = np.array([[0., 0.]] + [[1. + j / 128, 1.] for j in range(1, 32)])
    q[1::2] += 1.
    calls = []
    portable = cm._portable

    def observe(train, labels, probes, *args, **kwargs):
        calls.append((len(train), len(probes)))
        return portable(train, labels, probes, *args, **kwargs)

    monkeypatch.setattr(cm, "_portable", observe)
    w, p, info = vote(t, y, q, 5, "distance", "portable",
                      index=Boxes.build(t), labels_only=labels_only)
    assert info["boxes"] == "split" and info["box_refined"] == 31
    if constant:
        assert calls == [(8192, 1)] and info["equal_distance"] == 31
    else:
        assert sorted(calls) == [(2048, 15), (2048, 16), (8192, 1)]
    expected = np.tile([.6, .4], (32, 1))
    expected[2::2] = [.2, .8]
    np.testing.assert_array_equal(w, expected.argmax(axis=1))
    if labels_only:
        assert p is None
    else:
        np.testing.assert_array_equal(p, expected)


def test_many_tied_pools_keep_original_rows_and_scatter(monkeypatch):
    from supervised_nmf import _checked_math as cm

    t = np.repeat(np.arange(33.)[:, None].repeat(2, axis=1), [4096] + [128] * 32, axis=0)
    starts = np.arange(4096, 8192, 128)
    t[starts + 127, 0] -= .001
    y = np.arange(len(t)) % 2
    y[starts[::2]] = 1
    order = np.random.default_rng(44).permutation(32)[:31]
    z = order + 1.
    q = np.vstack(([0., 0.], np.column_stack((z + .125, z))))
    original = cm._portable
    calls = []

    def observe(train, labels, probes, *args, **kwargs):
        calls.append(len(probes))
        return original(train, labels, probes, *args, **kwargs)

    monkeypatch.setattr(cm, "_portable", observe)
    w, p, info = vote(t, y, q, 5, "distance", "portable", index=Boxes.build(t))
    assert info["boxes"] == "split" and info["box_refined"] == 31
    assert calls == [31, 1]
    positive = np.r_[False, order % 2 == 0]
    np.testing.assert_array_equal(w, positive)
    np.testing.assert_array_equal(p, np.where(positive[:, None], [.4, .6], [.6, .4]))


@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_fitted_index_uses_head_coordinates_and_survives_pickle(normalization):
    rng = np.random.default_rng(139)
    x = rng.uniform(.1, 1., (8192, 2))
    y = np.where(np.arange(len(x)) % 2, "east", "west")
    q = rng.uniform(.1, 1., (5, 2))
    model = NMFClassifier(2, screening="none", n_neighbors=5, weights="distance",
                          knn_normalization=normalization, knn_policy="checked").fit(x, y)
    head, z = model._head_input(model.transform(q))
    codes, scores, _ = vote(head._fit_X, head._y, z, 5, "distance", "portable")
    assert not hasattr(clone(model), "_checked_index_")
    model.set_params(knn_policy="stock")
    restored = pickle.loads(pickle.dumps(model))
    for fitted in (model, restored):
        index = fitted._checked_index_
        assert index.matches(head._fit_X)
        for buffer in (index.geometry, index.order, index.bounds):
            assert memoryview(buffer).readonly
        with record_routes() as routes:
            labels, probabilities = fitted.predict_with_probabilities(q)
            np.testing.assert_array_equal(fitted.predict(q), labels)
            np.testing.assert_array_equal(fitted.predict_proba(q), probabilities)
        assert [event["boxes"] for event in routes] == ["pruned"] * 3
        np.testing.assert_array_equal(labels, model.classes_[codes])
        np.testing.assert_array_equal(probabilities, scores)
    restored.fit(x, y)
    assert getattr(restored, "_checked_index_", None) is None
    with pytest.raises(ValueError):
        model.set_params(knn_policy="checked", knn_n_jobs=2).fit(x, y)
    assert getattr(model, "_checked_index_", None) is None


def test_blocking_keeps_large_batches_indexed():
    rng = np.random.default_rng(138)
    t = rng.uniform(size=(8192, 2))
    y = np.arange(len(t)) % 2
    q = np.tile(t[:32], (17, 1))
    index = Boxes.build(t)
    for weight in ("uniform", "distance"):
        args = (t, y, q, 3, weight, "portable")
        winner, scores, route = vote(*args, index=index)
        assert route["boxes"] == "blocked" and route["box_rows"] == {"pruned": len(q)}
        reference, expected, _ = vote(*args)
        np.testing.assert_array_equal(winner, reference)
        np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("mixed", [False, True])
def test_checked_shared_grid_skips_unused_boxes_and_replays_the_route(tmp_path, mixed):
    from supervised_nmf.study import calibration_knn_grid

    n = 8192
    half = np.random.default_rng(903).random((n, 2))
    half[:2] = [[2., 0.], [0., 2.]]
    x = np.vstack((half, half))
    y = np.arange(2 * n) % 2
    left = np.arange(n)
    folds = [(left, left + n), (left + n, left)]
    model = NMFClassifier(2, screening="none", random_state=13, knn_policy="checked")
    grid = {"n_neighbors": [n, 1] if mixed else [n, n + 1]}

    def search():
        return calibration_knn_grid(model, grid, x, y, folds=folds, checkpoint_dir=tmp_path)

    first = search()
    replay = search()
    assert replay["reused_representation_folds"] == 2
    assert first["selected_parameters"] == replay["selected_parameters"] == {"n_neighbors": 1 if mixed else n}
    for result in (first, replay):
        assert result["candidates"][0]["mean_score"] == .5
        for row in result["representation_folds"]:
            route = row["neighbors"][str(n)]["knn_decision"]["route"]
            assert route["request"]["k"] == n and route["route"] == "portable"
            assert route.get("boxes") == ("size" if mixed else None)
            assert "box_rows" not in route
            if mixed:
                other = row["neighbors"]["1"]["knn_decision"]["route"]
                assert other["boxes"] == "blocked" and other["request"]["k"] == 1
            else:
                assert row["neighbors"][str(n + 1)]["status"] == "failed"


@pytest.mark.parametrize("k, weights", [(65, "uniform"), (65, "distance"), (8192, "uniform"), (8192, "distance")])
def test_checked_excess_neighborhood_bypasses_blocking(k, weights):
    rng = np.random.default_rng(87)
    t = rng.random((8192, 2))
    y = np.arange(len(t)) % 2
    q = t[:67].copy()
    index = Boxes.build(t)
    _compare(index, t, y, q, k, weights, "size")
    _compare(index, t, y, q, k, weights, "size", labels_only=True)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("repeated", [True, False])
def test_partial_tiles_keep_exact_reuse_across_the_old_window(weights, repeated):
    from supervised_nmf import _checked_math as cm

    t = np.tile(np.eye(2), (4096, 1))
    y = np.arange(len(t)) % 2
    q = np.tile([1., 2.], (64, 1))
    if not repeated:
        q[1::2] = [2., 1.]
    w, p, info = cm.vote(t, y, q, 65, weights, "portable")
    want = (q[:, 0] < q[:, 1]).astype(int)
    np.testing.assert_array_equal(w, want)
    np.testing.assert_array_equal(p, np.eye(2)[want])
    unique = 1 if repeated else 2
    assert info["exact_search"] == unique and info["reused"] == len(q) - unique


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_partial_tiles_reuse_probes_across_interleaved_exact_hits(weights):
    t = np.tile(np.eye(2), (4096, 1))
    y = np.arange(len(t)) % 2
    q = np.tile([2., 1.], (128, 1))
    q[0] = [1., 2.]
    q[1:64] = [1., 0.]
    w, p, info = vote(t, y, q, 65, weights, "portable")
    want = (q[:, 0] < q[:, 1]).astype(int)
    np.testing.assert_array_equal(w, want)
    np.testing.assert_array_equal(p, np.eye(2)[want])
    assert info["hits"] == 63
    assert info["exact_search"] == 2 and info["reused"] == 63


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("n", [8192, 8193, 16385])
@pytest.mark.parametrize("constant", [False, True])
def test_mixed_partial_batch_keeps_known_votes_and_reuses_probes(weights, n, constant):
    y = np.arange(n) % 2
    t = np.eye(2)[y]
    q = np.tile([2., 1.], (64, 1))
    if constant:
        q[:32] = (1 + np.arange(32) / 128)[:, None]
    else:
        q[:32] = [1., 0.]
    index = Boxes.build(t)
    assert index is not None
    for boxes in (index, None):
        winner, scores, info = vote(t, y, q, 65, weights, "portable", index=boxes)
        np.testing.assert_array_equal(winner, np.zeros(64, dtype=int))
        expected = np.tile([1., 0.], (64, 1))
        if constant:
            expected[:32] = np.array([33, 32]) / 65
        np.testing.assert_array_equal(scores, expected)
        assert info["exact_search"] == 1 and info["reused"] == 31
        assert info["equal_distance" if constant else "hits"] == 32


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_mixed_partial_batch_reloads_evicted_probes(weights):
    y = np.arange(8192) % 2
    t = np.eye(2)[y]
    q = np.column_stack((np.ones(65), 2. + np.arange(65) / 128))
    q = np.vstack((q, q[0], q[-1], q[-1]))
    w, p, info = vote(t, y, q, 65, weights, "portable")
    np.testing.assert_array_equal(w, np.ones(len(q), dtype=int))
    np.testing.assert_array_equal(p, np.tile([0., 1.], (len(q), 1)))
    assert info["exact_search"] == 66 and info["reused"] == 2


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [65, 129])
def test_mixed_partial_retains_first_k_labels_and_training_order(weights, k, monkeypatch):
    from supervised_nmf import _checked_math as cm

    n = 8192
    rows = np.arange(n)
    t = np.array([[0., 0.], [1., -0.], [0., 1.]])[rows % 3]
    y = np.random.default_rng(721).integers(0, 2, n)
    q = np.column_stack((np.full(13, .5), np.arange(13) / 32))
    # The first two locations tie strictly ahead of the third. Varying
    # labels within a location and across locations tests both orderings.
    chosen = y[rows % 3 != 2][:k]
    counts = np.bincount(chosen, minlength=2)
    sizes = []
    rank = cm._rank

    def trace(train, *args, **kwargs):
        sizes.append(len(train))
        return rank(train, *args, **kwargs)

    monkeypatch.setattr(cm, "_rank", trace)
    w, p, info = cm.vote(t, y, q, k, weights, "portable")
    np.testing.assert_array_equal(w, np.full(len(q), counts.argmax()))
    np.testing.assert_array_equal(p, np.tile(counts / k, (len(q), 1)))
    assert sizes and max(sizes) == 3 * k
    assert info["exact_search"] == len(q)


@pytest.mark.parametrize("k", [1, 63, 64, 65])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("d", [2, 3])
def test_exact_ranking_keeps_only_eligible_duplicate_occurrences(k, weights, d, monkeypatch):
    from supervised_nmf import _checked_math as cm

    y = np.arange(8192) % 2
    t = np.eye(d)[y]
    q = np.zeros((9, d))
    q[:, :2] = np.column_stack((np.ones(len(q)), 2. + np.arange(len(q)) / 128))
    sizes = []
    rank = cm._rank

    def trace(train, labels, query, count, weighted, out, indices, info, **kwargs):
        if len(indices):
            sizes.append(len(train))
        return rank(train, labels, query, count, weighted, out, indices, info, **kwargs)

    monkeypatch.setattr(cm, "_rank", trace)
    for index in ([Boxes.build(t), None] if d == 2 else [None]):
        sizes.clear()
        w, p, _ = cm.vote(t, y, q, k, weights, "portable", index=index)
        np.testing.assert_array_equal(w, np.ones(len(q), dtype=int))
        np.testing.assert_array_equal(p, np.tile([0., 1.], (len(q), 1)))
        assert sizes and max(sizes) == 2 * k


@pytest.mark.parametrize("n", [262144, 262146, 524288, 524290])
def test_two_coordinate_duplicate_cap_preserves_large_tables(n):
    from supervised_nmf import _checked_math as cm

    y = np.arange(n) % 2
    t = np.eye(2)[y]
    kept, labels, mask = cm._refinement_training(t, y, 65)
    np.testing.assert_array_equal(t[mask], kept)
    np.testing.assert_array_equal(kept, t[:130])
    np.testing.assert_array_equal(labels, y[:130])


@pytest.mark.parametrize("locations", [2, 8, 9, 32])
def test_duplicate_refinement_across_sort_chunks(locations):
    from supervised_nmf import _checked_math as cm

    n = 524290
    rows = np.arange(n)
    t = np.column_stack((rows % locations, rows % locations + 1.)).astype(float)
    y = (rows // locations) % 2
    kept, labels, mask = cm._refinement_training(t, y, 65)
    np.testing.assert_array_equal(t[mask], kept)
    np.testing.assert_array_equal(kept, t[:65 * locations])
    np.testing.assert_array_equal(labels, y[:65 * locations])


@pytest.mark.parametrize("n, expected", [(8192, 4161), (262146, 2112)])
def test_duplicate_cap_preserves_spaced_and_adjacent_probes(n, expected):
    from supervised_nmf import _checked_math as cm

    rows = np.arange(n)
    if n == 8192:
        t = np.column_stack((rows, np.ones(n)))
        t[32:4128, 0] = 32
    else:
        t = np.column_stack((rows % 32, rows >= 32)).astype(float)
    y = rows % 2
    kept, labels, mask = cm._refinement_training(t, y, 65)
    np.testing.assert_array_equal(t[mask], kept)
    assert len(kept) == expected
    positions = np.r_[0:97, 4128:8192] if n == 8192 else np.arange(expected)
    np.testing.assert_array_equal(kept, t[positions])
    np.testing.assert_array_equal(labels, y[positions])


@pytest.mark.parametrize("n, cold, warm", [(4096, 64, 32), (8191, 64, 32),
                                           (65537, 24, 1), (131072, 24, 1)])
def test_batch_index_lifetime_and_prediction_boundaries(n, cold, warm):
    import gc
    import weakref

    from supervised_nmf._checked_index import _deferred

    rng = np.random.default_rng(146)
    x = rng.uniform(.1, 1., (n, 2))
    x[:2] = 2. * np.eye(2)
    q = rng.uniform(.1, 1., (max(cold + 1, 33), 2))
    model = NMFClassifier(2, screening="none", weights="distance", knn_normalization="sd",
                          n_neighbors=33, knn_policy="checked").fit(x, np.arange(n) % 2)
    head = model.classifier_[-1]
    before = pickle.dumps(model)
    assert head not in _deferred and not hasattr(model, "_checked_index_")
    for m, indexed in [(1, False), (cold - 1, False), (cold, True), (cold + 1, True),
                       (31, warm <= 31), (warm, True), (1, warm == 1)]:
        # Projection rounding can depend on batch shape. Compare the same
        # stored coordinates at the vote boundary for each public call.
        _, z = model._head_input(model.transform(q[:m]))
        expected, scores, _ = vote(head._fit_X, head._y, z, 33, "distance", "portable")
        with record_routes() as events:
            labels, probs = model.predict_with_probabilities(q[:m])
        assert ("boxes" in events[0]) == indexed
        np.testing.assert_array_equal(labels, model.classes_[expected])
        np.testing.assert_array_equal(probs, scores)
        if m == cold - 1:
            assert head not in _deferred
    assert _deferred[head].matches(head._fit_X)
    assert pickle.dumps(model) == before
    assert pickle.loads(before).classifier_[-1] not in _deferred
    ref = weakref.ref(head)
    del head
    model.fit(x[:100], np.arange(100) % 2)
    gc.collect()
    assert ref() is None and model.classifier_[-1] not in _deferred


@pytest.mark.parametrize("n, early, regular", [(6144, 64, 80), (65537, 24, 28)])
def test_early_build_is_optional_and_separate_from_fold_setup(monkeypatch, n, early, regular):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci, _checked_math as cm

    rng = np.random.default_rng(151)
    t = rng.random((n, 2))
    y = np.arange(n) % 2
    q = rng.random((regular, 2))
    owner = KNeighborsClassifier()
    args = t, y, q[:early], 5, "distance", "portable"
    expected, scores, _ = vote(*args)
    order = cm._FoldOrder(share_estimates=False)
    vote(*args, fitted_head=owner, fold_order=order)
    assert owner not in ci._deferred and order.setup_seconds == 0.

    def fail(*args):
        raise MemoryError

    for name, attr in [(ci, "_early_batch"), (Boxes, "build")]:
        with monkeypatch.context() as patch:
            patch.setattr(name, attr, staticmethod(fail))
            labels, p, info = vote(*args, fitted_head=owner)
            assert "boxes" not in info and owner not in ci._deferred
            np.testing.assert_array_equal(labels, expected)
            np.testing.assert_array_equal(p, scores)
    vote(*args, fitted_head=owner)
    assert ci._deferred[owner].matches(t)
    other = KNeighborsClassifier()
    vote(t, y, q, 5, "distance", "portable", fitted_head=other, fold_order=order)
    assert ci._deferred[other].matches(t) and order.setup_seconds > 0.


@pytest.mark.parametrize("n, m", [(4096, 79), (131072, 27)])
def test_early_build_skips_nearly_equidistant_and_overflowing_probes(n, m):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    angle = np.linspace(.01, 1.56, n)
    t = np.column_stack((np.cos(angle), np.sin(angle)))
    y = np.arange(n) % 2
    q = np.random.default_rng(151).random((m, 2))
    owner = KNeighborsClassifier()
    with np.errstate(all="raise"):
        assert not ci._early_batch(t, q * 2.**800)
        assert not ci._early_batch(t * 2.**-800, q * 2.**-800)
    vote(t, y, q * .001, 5, "uniform", "portable", fitted_head=owner)
    assert owner not in ci._deferred
    vote(t, y, q, 5, "uniform", "portable", fitted_head=owner)
    assert ci._deferred[owner].matches(t)


def test_distinct_upper_probes_keep_short_search_on_warm_and_stale_geometry(monkeypatch):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci, _checked_math as cm

    rng = np.random.default_rng(152)
    t = rng.random((65537, 2))
    y = np.arange(len(t)) % 2
    q = rng.random((27, 2))
    q[22:] = [0., -0.]
    q[-1] = [-0., 0.]
    owner = KNeighborsClassifier()
    args = t, y, q, 5, "distance", "portable"
    vote(*args, fitted_head=owner)
    assert owner not in ci._deferred
    q[22] = t[22]
    vote(*args, fitted_head=owner)
    saved = ci._deferred[owner]
    q[:22] = q[-1]
    before = t[0].copy()
    seen = []
    portable = cm._portable

    def observe(*args, **kwargs):
        seen.append((len(args[2]), kwargs.get("_short")))
        return portable(*args, **kwargs)

    for stale in (False, True, False):
        y[:] = 1 - y
        t[0] = q[-1] if stale else before
        expected, scores, _ = vote(*args)
        seen.clear()
        with monkeypatch.context() as patch:
            patch.setattr(cm, "_portable", observe)
            a, p, info = vote(*args, fitted_head=owner)
        assert info["boxes"] == ("stale" if stale else "pruned")
        assert info["reused"] == len(q) - 2
        if stale:
            assert seen == [(2, True)]
        assert ci._deferred[owner] is saved
        np.testing.assert_array_equal(a, expected)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("m", [28, 32])
def test_stale_upper_index_can_refresh_or_give_way_to_compaction(m):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 65537
    rng = np.random.default_rng(157)
    t = rng.random((n, 2))
    y = np.arange(n) % 2
    q = rng.random((m, 2))
    head = KNeighborsClassifier()
    vote(t, y, q[:24], 5, "distance", "portable", fitted_head=head)
    old = ci._deferred[head]
    t[0] = q[0]
    repeated = np.repeat(q[:1], m, axis=0)
    a, p, info = vote(t, y, repeated, 5, "distance", "portable", fitted_head=head)
    assert info["boxes_refreshed"] and ci._deferred[head] is not old
    assert ci._deferred[head].matches(t) and not a.any() and not p[:, 1].any()
    sites = rng.random((41, 2))
    t[:] = sites[np.arange(n) % len(sites)]
    a, p, route = vote(t, y, sites[:27], 5, "distance", "portable", fitted_head=head)
    assert route["hits"] == 27 and "boxes" not in route
    assert type(ci._deferred[head]) is Boxes
    args = t, y, q, 5, "distance", "portable"
    expected = vote(*args)
    a, p, info = vote(*args, fitted_head=head)
    assert type(ci._deferred[head]) is ci._RetainedRows
    assert info["duplicate_rows_removed"] == n - 41 * 5
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])


def test_retained_rows_can_give_way_to_lower_index_after_head_refit(monkeypatch):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    rng = np.random.default_rng(158)
    head = KNeighborsClassifier(algorithm="brute", weights="distance", n_jobs=1)
    upper = rng.random((41, 2))[np.arange(65537) % 41]
    t = rng.random((4096, 2))
    q = rng.random((80, 2))

    def predict(m):
        args = head._fit_X, head._y, q[:m], 5, "distance", "portable"
        a, p, info = vote(*args, fitted_head=head)
        expected = vote(*args)
        np.testing.assert_array_equal(a, expected[0])
        np.testing.assert_array_equal(p, expected[1])
        return info

    head.fit(upper, np.arange(len(upper)) % 2)
    predict(28)
    saved = ci._deferred[head]
    assert type(saved) is ci._RetainedRows
    head.fit(t, np.arange(len(t)) % 2)
    assert "boxes" not in predict(79) and ci._deferred[head] is saved

    def fail(points):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(Boxes, "build", staticmethod(fail))
        assert "boxes" not in predict(80) and ci._deferred[head] is saved
    assert predict(80)["boxes"] == "pruned"
    current = ci._deferred[head]
    assert current.matches(t) and predict(32)["boxes"] == "pruned"
    assert ci._deferred[head] is current
    head.fit(upper, np.arange(len(upper)) % 2)
    predict(28)
    assert type(ci._deferred[head]) is ci._RetainedRows


@pytest.mark.parametrize("retained", [False, True])
def test_long_prediction_replaces_stale_geometry_and_retries_after_failure(monkeypatch, retained):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci, _checked_math as cm

    n = 65537
    rng = np.random.default_rng(155)
    old = rng.random((n, 2))
    if retained:
        old[:] = (np.arange(n) % 17)[:, None]
    t = rng.random((n, 2))
    y = np.arange(n) % 2
    q = rng.random((65, 2))
    head = KNeighborsClassifier()
    vote(old, y, q[:28 if retained else 24], 5, "distance", "portable", fitted_head=head)
    saved = ci._deferred[head]
    assert type(saved) is (ci._RetainedRows if retained else Boxes)
    q[0, 0] = 2.**60
    expected = vote(t, y, q, 5, "distance", "portable", fitted_head=KNeighborsClassifier())
    sizes = []
    short = cm._short_search

    def record(t, y, probes, *args):
        sizes.append(len(probes))
        return short(t, y, probes, *args)

    def fail(points):
        raise MemoryError

    def predict():
        a, p, _ = vote(t, y, q, 5, "distance", "portable", fitted_head=head)
        np.testing.assert_array_equal(a, expected[0])
        np.testing.assert_array_equal(p, expected[1])

    with monkeypatch.context() as patch:
        patch.setattr(Boxes, "build", staticmethod(fail))
        patch.setattr(cm, "_short_search", record)
        predict()
        assert sizes == [32, 32, 1] and ci._deferred[head] is saved
    predict()
    current = ci._deferred[head]
    assert current.matches(t)
    predict()
    assert ci._deferred[head] is current
    if not retained:
        # Restoring the coordinates can require a new index.
        vote(old, y, q[1:], 5, "distance", "portable", fitted_head=head)
        assert ci._deferred[head].matches(old)


def test_upper_early_build_preserves_periodic_run_reduction():
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci, _checked_math as cm

    rng = np.random.default_rng(156)
    t = rng.random((65537, 2))
    q = rng.random((24, 2)) * .05 + 3.
    step = len(t) // 32
    t[(np.arange(len(t)) + step // 4) % step < step // 2] = 3.
    assert not cm._frequent_sites(t)
    owner = KNeighborsClassifier()
    _, _, info = vote(t, np.arange(len(t)) % 2, q, 5, "distance", "portable", fitted_head=owner)
    assert owner not in ci._deferred and info["duplicate_rows_removed"] > len(t) // 3


@pytest.mark.parametrize("m", [28, 32])
def test_repeated_probes_still_build_at_regular_threshold(m):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    t = np.random.default_rng(154).random((65537, 2))
    y = np.arange(len(t)) % 2
    q = np.zeros((m, 2))
    q[::2, 0] = -0.
    head = KNeighborsClassifier()
    args = t, y, q, 5, "distance", "portable"
    expected, scores, _ = vote(*args)
    for _ in range(2):
        labels, p, info = vote(*args, fitted_head=head)
        assert ci._deferred[head].matches(t)
        assert info["boxes"] == "pruned" and info["reused"] == m - 1
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("n", [4096, 6143, 8192, 65537, 131072])
def test_stripe_extrema_cover_every_cell_including_partial_tail(n):
    t = np.random.default_rng(153).integers(-8, 9, (n, 2)).astype(float)
    t[::3] *= -1.
    index = Boxes.build(t)
    ids = np.frombuffer(index.order, np.int32)
    np.testing.assert_array_equal(np.sort(ids[:n]), np.arange(n))
    assert np.all(ids[n:] == -1)
    starts = np.arange(0, n, index.leaf)
    expected = [op.reduceat(coord, starts) for coord in t[ids[:n]].T
                for op in (np.minimum, np.maximum)]
    np.testing.assert_array_equal(np.frombuffer(index.bounds, float).reshape(4, -1), expected)
    assert index.geometry == t.tobytes()


@pytest.mark.parametrize("n", [4095, 4096, 4097, 8191, 65537, 131072, 131073])
def test_batch_cells_keep_short_leaf_and_two_full_witnesses(n):
    t = np.repeat(np.arange(n, dtype=float)[:, None], 2, axis=1)
    y = np.arange(n) % 2
    index = Boxes.build(t)
    if n in (4095, 131073):
        assert index is None
        return
    assert index.leaf == (32 if n < 8192 else 64)
    q = np.stack((t[-1], t[-1] - .5, t[31] + .5))
    for k in (32, 33, 64, 65):
        _compare(index, t, y, q, k, "distance", "size" if k > 64 else "pruned")


@pytest.mark.parametrize("k", [1, 33, 64])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_batch_duplicates_keep_earliest_copies_and_live_labels(k, weights):
    from sklearn.neighbors import KNeighborsClassifier

    from supervised_nmf._checked_index import _deferred

    rows = np.arange(4096)
    t = np.eye(2)[rows % 2]
    t[::4, 1] = -0.
    t[-1] = [.25, .25]
    q = np.tile([[1., 0.], [.5, .5], [.25, .25], [0., .9]], (32, 1))
    owner = KNeighborsClassifier()
    for y in (rows % 3 == 0, rows % 3 != 0):
        args = t, y.astype(int), q, k, weights, "portable"
        labels, scores, _ = vote(*args)
        actual, probabilities, route = vote(*args, fitted_head=owner)
        assert route["duplicate_rows_removed"] == len(t) - 2 * k - 1
        assert owner not in _deferred
        np.testing.assert_array_equal(actual, labels)
        np.testing.assert_array_equal(probabilities, scores)
        small, _, event = vote(t, args[1], q[:1], k, weights, "portable", fitted_head=owner)
        assert event["duplicate_rows_removed"] == route["duplicate_rows_removed"]
        np.testing.assert_array_equal(small, labels[:1])


def test_spaced_duplicate_sample_cannot_exclude_distinct_rows():
    from supervised_nmf._checked_index import compact_training

    t = np.repeat(np.arange(65537.)[:, None], 2, axis=1)
    y = np.arange(len(t)) % 2
    t[::2] = .5
    assert compact_training(t, y, 5) is None
    t[1:32] = .5
    assert compact_training(t, y, 5) is None


def test_deferred_allocation_failure_retries_and_stale_geometry_scans(monkeypatch):
    from sklearn.neighbors import KNeighborsClassifier

    from supervised_nmf._checked_index import _deferred

    t = np.repeat(np.arange(4097.)[:, None], 2, axis=1)
    y = np.arange(len(t)) % 2
    q = t[-128:].copy()
    owner = KNeighborsClassifier()
    args = t, y, q, 1, "uniform", "portable"

    def fail(train):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(Boxes, "build", staticmethod(fail))
        expected, scores, info = vote(*args, fitted_head=owner)
        assert "boxes" not in info and owner not in _deferred
    labels, probabilities, info = vote(*args, fitted_head=owner)
    assert info["boxes"] == "pruned"
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(probabilities, scores)
    t[0] = q[0]
    labels, _, info = vote(t, y, q[:79], 1, "uniform", "portable", fitted_head=owner)
    assert info["boxes"] == "stale" and labels[0] == 0 != expected[0]
    labels, _, info = vote(*args, fitted_head=owner)
    assert info["boxes_refreshed"] and _deferred[owner].matches(t)
    assert labels[0] == 0


@pytest.mark.parametrize("n", [4097, 65537])
@pytest.mark.parametrize("k", [5, 33, 64])
def test_indexed_partial_hits_and_underflow_respect_original_row_order(n, k):
    t = np.repeat(np.arange(n, dtype=float)[:, None], 2, axis=1)
    t[:80] = 0.
    t[::2][:40, 0] = -0.
    t[80:100] = 99.
    y = np.zeros(n, dtype=int)
    y[:k] = 1
    y[80:100] = 1
    q = np.array([[0., -0.], [99., 99.], t[-1], [101.5, 101.5]])
    for weights in ("distance", "uniform"):
        index = Boxes.build(t)
        _, scores = _compare(index, t, y, q, k, weights, "pruned")
        assert scores[0, 1] == 1.
        if weights == "distance":
            assert scores[1, 1] == 1.
        else:
            assert scores[1, 1] == min(20, k) / k
        _compare(index, t, y, q, k, weights, "pruned", labels_only=True)
    # An earlier nonhit with a square rounded to zero cannot displace a
    # true hit. Mask padding is also ineligible even when the last row votes.
    t[0, 0] = 2.**-800
    y[-1] = 1
    _, scores = _compare(Boxes.build(t), t, y, q, k, "distance", "pruned")
    assert scores[0, 1] == (k - 1) / k and scores[2, 1] == 1.


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_indexed_cluster_ties_across_ranking_blocks(weights):
    rng = np.random.default_rng(149)
    centers = rng.integers(0, 11, (4096, 2))
    t = centers.astype(float)
    y = rng.integers(0, 2, len(t))
    q = t[:128].copy()
    q[::7] = np.nextafter(q[::7], np.inf)
    _compare(Boxes.build(t), t, y, q, 64, weights, "pruned")


@pytest.mark.parametrize("name", ["__eq__", "__hash__"])
@pytest.mark.parametrize("warm", [False, True])
def test_batch_index_avoids_binding_key_descriptors(monkeypatch, name, warm):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._checked_index import batch_index

    t = np.arange(8192.).reshape(-1, 2)
    head = KNeighborsClassifier().fit(t, np.arange(len(t)) % 2)
    if warm:
        assert batch_index(head, t, None, build=True) is not None
    calls = []

    class Descriptor:
        def __get__(self, instance, cls):
            calls.append(instance is None)
            return getattr(object, name)

    with monkeypatch.context() as patch:
        patch.setattr(type(head), name, Descriptor())
        assert batch_index(head, t, None, build=True) is None
        assert not calls
    assert (batch_index(head, t, None, build=False) is not None) == warm


@pytest.mark.parametrize("n, limit", [(4096, 8), (65537, 48)])
def test_sample_cutoff_keeps_first_k_labels(n, limit):
    from supervised_nmf._checked_index import compact_training

    for sites in (limit, limit + 1):
        rows = np.arange(n) % sites
        spaced = rows[::n // 63]
        spaced[:] = np.arange(len(spaced)) % sites
        t = np.column_stack([rows, rows]).astype(float)
        y = np.arange(n) // sites % 2
        result = compact_training(t, y, 5)
        if sites > limit:
            assert result is None
        else:
            positions = np.sort(np.concatenate([np.flatnonzero(rows == j)[:5] for j in range(sites)]))
            np.testing.assert_array_equal(result[0], t[positions])
            np.testing.assert_array_equal(result[1], y[positions])


@pytest.mark.parametrize("missed_sites", [False, True])
def test_cached_boxes_bypass_failed_duplicate_removal(monkeypatch, missed_sites):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 65537
    x = np.arange(n) % 49
    t = np.column_stack([x // 7, x % 7]).astype(float)
    y = np.arange(n) % 2
    # The first sample misses sites. When the second also misses
    # them, the full comparison must only run on the cold call.
    centers = t[:49].copy()
    t[32:64] = t[:32]
    t[::n // 63] = t[0]
    secondary = t[::n // 257]
    secondary[:] = t[0] if missed_sites else centers[np.arange(len(secondary)) % 49]
    owner = KNeighborsClassifier()
    q = t[12:40] + .25
    expected = vote(t, y, q, 64, "distance", "portable")
    retain = ci._retain
    attempts = []

    def observe(*args):
        attempts.append(1)
        return retain(*args)

    monkeypatch.setattr(ci, "_retain", observe)
    for m in (28, 1, 2):
        a, p, route = vote(t, y, q[:m], 64, "distance", "portable", fitted_head=owner)
        assert route["boxes"] == "pruned"
        assert len(attempts) == int(missed_sites)
        np.testing.assert_array_equal(a, expected[0][:m])
        np.testing.assert_array_equal(p, expected[1][:m])


@pytest.mark.parametrize("n, sites", [(65537, 48), (131072, 90), (131072, 100)])
def test_periodic_locations_skip_unproductive_compaction(monkeypatch, n, sites):
    from supervised_nmf import _checked_index as ci

    t = np.repeat((np.arange(n) % sites)[:, None], 2, axis=1).astype(float)
    t[:2] = np.eye(2) * 2
    monkeypatch.setattr(ci, "_retain", lambda *a: pytest.fail("redundant full comparisons"))
    assert ci.compact_training(t, np.arange(n) % 2, 5) is None


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("only", [False, True])
@pytest.mark.parametrize("k", [1, 5, 64])
def test_cold_hits_require_exact_coordinates_and_keep_first_k(weights, only, k):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._checked_index import _deferred

    n = 65537
    t = np.repeat((1. + np.arange(n) % 41)[:, None], 2, axis=1)
    y = np.zeros(n, dtype=int)
    # The first row has a zero distance estimate but is not a match.
    # Alternate signs of zero and give the later matches opposite labels.
    t[0] = [2.**-800, 0.]
    hits = np.r_[1, 4095, 4096:4250]
    t[hits] = [0., -0.]
    t[hits[::2]] = [-0., 0.]
    y[hits[:k]] = 1
    owner = KNeighborsClassifier()
    q = np.array([[0., -0.], t[7], [-0., 0.], t[7], [0., -0.]])
    for m in (1, 2, 5, 27):
        probes = q[np.arange(m) % len(q)]
        a, p, route = vote(t, y, probes, k, weights, "portable",
                           labels_only=only, fitted_head=owner)
        expected = (probes[:, 0] == 0).astype(int)
        np.testing.assert_array_equal(a, expected)
        if only:
            assert p is None
        else:
            np.testing.assert_array_equal(p, np.column_stack([1 - expected, expected]))
        assert route["hits"] == m and "duplicate_rows_removed" not in route
        assert owner not in _deferred


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_cold_hits_handle_partial_matches_and_preserve_build_gate(weights):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._checked_index import _deferred

    t = np.repeat((np.arange(131072) % 41.)[:, None], 2, axis=1)
    t[:4] = 99.
    y = np.arange(len(t)) % 3 == 0
    owner = KNeighborsClassifier()
    q = np.array([t[11], t[1], t[22]])
    for probes in (q, np.nextafter(q, np.inf), t[4:32], q[:1]):
        args = t, y.astype(int), probes, 5, weights, "portable"
        a, p, event = vote(*args, fitted_head=owner)
        labels, scores, _ = vote(*args)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)
        if probes is q and weights == "distance":
            assert event["hits"] == len(q) and "duplicate_rows_removed" not in event
        else:
            assert "duplicate_rows_removed" in event
        assert (owner in _deferred) == (len(probes) in (1, 28))


@pytest.mark.parametrize("only", [True, False])
@pytest.mark.parametrize("weights", ["distance", "uniform"])
def test_cold_late_partial_vote_reuses_only_complete_scans(monkeypatch, only, weights):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    # Most sites need the suffix to complete their neighborhoods. The
    # last one has three exact hits, two of which are beyond the prefix.
    n = 65537
    t = np.full((n, 2), 28.)
    t[:27] = np.arange(1., 28.)[:, None]
    t[4096:] = (1. + np.arange(n - 4096) % 26)[:, None]
    t[-2:] = 27.
    t[28] = [0., 2.**-800]
    t[[26, n - 2, n - 1]] = [0., -0.]
    y = np.arange(n) % 2
    y[[26, n - 2, n - 1]] = [1, 0, 1]
    owner = KNeighborsClassifier()
    matches = ci._matches
    scans = []

    def observe(rows, key):
        if len(rows) == n:
            scans.append(key)
        return matches(rows, key)

    monkeypatch.setattr(ci, "_matches", observe)
    q = t[:27].copy()
    for missing in (False, True):
        if missing:
            # A nearby point is not equal despite squared underflow.
            q[-1] = [0., 2.**-801]
        scans.clear()
        args = t, y, q, 5, weights, "portable"
        a, p, event = vote(*args, labels_only=only, fitted_head=owner)
        assert len(scans) == len(set(scans)) and len(scans) >= 27
        assert owner not in ci._deferred
        if weights == "distance" and not missing:
            assert event["hits"] == len(q) and "duplicate_rows_removed" not in event
            if not only:
                np.testing.assert_array_equal(p[-1], [1 / 3, 2 / 3])
        else:
            assert "duplicate_rows_removed" in event
        labels, scores, _ = vote(*args, labels_only=only)
        np.testing.assert_array_equal(a, labels)
        if only:
            assert p is scores is None
        else:
            np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("mixed", [False, True])
def test_cold_scan_reuses_numeric_sites_across_zero_signs(monkeypatch, mixed):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 65537
    t = np.zeros((n, 2))
    t[:27, 1] = np.arange(1, 28)
    t[27:4096, 1] = 28
    t[4096:, 1] = np.arange(n - 4096) % 26 + 1
    if mixed:
        t[::2, 0] = -0.
        t[4096:4122, 0] = -0.
    q = t[:27].copy()
    q[:, 0] = -0.
    y = np.arange(n) % 2
    matches = ci._matches
    scans = []

    def observe(rows, key):
        if len(rows) == n:
            scans.append(key)
        return matches(rows, key)

    monkeypatch.setattr(ci, "_matches", observe)
    args = t, y, q, 5, "uniform", "portable"
    a, p, route = vote(*args, fitted_head=KNeighborsClassifier())
    assert "duplicate_rows_removed" in route
    assert len(scans) == len(set(scans)) == 28
    labels, scores, _ = vote(*args)
    np.testing.assert_array_equal(a, labels)
    np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [5, 64])
def test_unsampled_sites_preserve_votes_and_bound_full_scans(monkeypatch, weights, k):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 131072
    t = np.zeros((n, 2))
    t[:, 1] = 1 + np.arange(n) % 41
    y = (np.arange(n) % 3 == 0).astype(int)
    sites = np.column_stack((np.zeros(5), np.arange(50., 55.)))
    owner = KNeighborsClassifier()
    matches = ci._matches
    scans = []

    def observe(rows, key):
        if len(rows) == n:
            scans.append(key)
        return matches(rows, key)

    monkeypatch.setattr(ci, "_matches", observe)
    # The two sample strides are 2,080 and 510. These blocks are
    # between their probes, including one beyond the wider prefix.
    for start in (100, 8340, 40870):
        train = t.copy()
        train[start:start + len(sites) * k] = np.repeat(sites, k, axis=0)
        keys = set(ci._sample(train))
        keys.update(train[::n // 257].view(ci._SITE).ravel().tolist())
        assert not keys.intersection(map(tuple, sites))
        for count, short in ((1, 0), (4, 0), (5, 0), (4, 1), (4, k)):
            block = train.copy()
            end = start + count * k
            block[end - short:end] = t[end - short:end]
            q = np.vstack((t[0], sites[:count], sites[0]))
            args = block, y, q, k, weights, "portable"
            scans.clear()
            a, p, route = vote(*args, fitted_head=owner)
            visit = [key for key in scans if key not in keys]
            expected = count if start > 4096 and count <= 4 else int(short > 0)
            assert len(visit) == expected
            assert len(scans) == len(set(scans))
            direct = short == 0 or (short < k and weights == "distance")
            assert ("duplicate_rows_removed" not in route) == direct
            if direct:
                assert route["hits"] == len(q)
            assert owner not in ci._deferred
            labels, scores, _ = vote(*args)
            np.testing.assert_array_equal(a, labels)
            np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("count", [5, 9, 21, 22])
def test_grouped_hits_preserve_training_order_and_check_both_coordinates(weights, count):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n, k = 65537, 5
    t = np.zeros((n, 2))
    t[:, 1] = 2 * (1 + np.arange(n) % 41)
    y = np.zeros(n, dtype=int)
    # The two coordinates overlap the sampled ranges. Reversing a sign
    # gives an earlier row with the same filter value but a different site.
    sites = np.column_stack((np.zeros(count), 1. + 2 * np.arange(count)))
    mask = np.ones(n, dtype=bool)
    mask[:n // 3] = False
    mask[::n // 63] = mask[::n // 257] = False
    slots = np.flatnonzero(mask)
    length = count * k
    rows = np.repeat(sites, k, axis=0)
    t[slots[:length]] = -rows
    early = slots[length:2 * length]
    t[early] = rows
    y[early] = 1
    t[slots[-length:]] = rows
    q = sites[np.arange(27) % count]
    q[::2, 0] = -0.
    owner = KNeighborsClassifier()
    for short in (0, k - 1, k):
        block = t.copy()
        if short:
            block[slots[-k:]] = t[0]
            block[early[-short:]] = t[0]
        args = block, y, q, k, weights, "portable"
        a, p, route = vote(*args, fitted_head=owner)
        direct = short == 0 or (short < k and weights == "distance")
        assert ("duplicate_rows_removed" not in route) == direct
        if direct:
            assert route["hits"] == len(q)
            np.testing.assert_array_equal(p[:, 1], np.ones(len(q)))
        assert owner not in ci._deferred
        labels, scores, _ = vote(*args)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_large_filtered_groups_reuse_only_complete_searches(monkeypatch, weights):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n, k = 65537, 5
    t = np.zeros((n, 2))
    t[:, 1] = 1 + np.arange(n) % 41
    t[0] = [1., 0.]
    y = np.arange(n) % 2
    sites = np.column_stack((np.zeros(21), np.arange(50., 71.)))
    mask = np.ones(n, dtype=bool)
    mask[:n // 4] = False
    mask[::n // 63] = mask[::n // 257] = False
    slots = np.flatnonzero(mask)
    # Three frequent sites escape the original sample. Every site has
    # later copies with opposing labels.
    t[slots[:30000]] = np.tile(sites[:3], (10000, 1))
    y[slots[:30000]] = 1
    tail = slots[-len(sites) * k:]
    t[tail] = np.repeat(sites, k, axis=0)
    y[tail] = 0
    matches = ci._matches
    scans = []

    def observe(rows, key):
        if len(rows) == n:
            scans.append(tuple(key))
        return matches(rows, key)

    monkeypatch.setattr(ci, "_matches", observe)
    owner = KNeighborsClassifier()
    for extra, direct in ((sites[0], True), (t[0], weights == "distance"), ([0., 71.], False)):
        q = np.vstack((sites, extra))
        scans.clear()
        args = t, y, q, k, weights, "portable"
        a, p, route = vote(*args, fitted_head=owner)
        assert len(scans) == len(set(scans))
        if direct:
            assert route["hits"] == len(q) and "duplicate_rows_removed" not in route
            np.testing.assert_array_equal(a[:3], [1, 1, 1])
        else:
            assert route["duplicate_rows_removed"] > 7 * n // 8
        assert owner not in ci._deferred
        labels, scores, _ = vote(*args)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_group_budget_counts_only_outstanding_searches(monkeypatch, weights):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 65537
    t = np.zeros((n, 2))
    t[n // 8:, 0] = 1.25 + np.arange(n - n // 8) / (2 * n)
    t[8192:8224, 0] = np.tile([1., 2.], 16)
    t[::n // 63] = 0.
    y = np.arange(n) % 2
    owner = KNeighborsClassifier()
    matches = ci._matches
    scans = []

    def track(rows, key):
        # The interval contains most rows, but its two frequent sites
        # are already fully located when the work budget is checked.
        assert len(rows) <= n // 8 or len(rows) == n
        if len(rows) == n:
            scans.append(key)
        return matches(rows, key)

    monkeypatch.setattr(ci, "_matches", track)
    for extra in (False, True):
        sites = [[1., -0.], [2., 0.]]
        if extra:
            t[-100:-95, 0] = 1.875
            sites.append([1.875, 0.])
        q = np.asarray(sites)[np.arange(27) % len(sites)]
        scans.clear()
        args = t, y, q, 5, weights, "portable"
        a, p, route = vote(*args, fitted_head=owner)
        assert len(scans) == len(set(scans)) == len(sites)
        assert route["hits"] == 27 and "duplicate_rows_removed" not in route
        assert owner not in ci._deferred
        labels, scores, _ = vote(*args)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("k", [5, 64])
def test_failed_group_recovers_cluster_between_sample_strides(overlap, first, k):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci

    n = 131072
    t = np.zeros((n, 2))
    t[:, 1] = 2 * (1 + np.arange(n) % 41)
    mask = np.ones(n, dtype=bool)
    mask[:n // 6] = False
    mask[::n // 63] = mask[::n // 257] = False
    slots = np.flatnonzero(mask)
    q = np.zeros((5, 2))
    q[:, 1] = (1 if overlap else 101) + 2 * np.arange(5)
    t[slots[-3 * k:]] = np.repeat(q[1:4], k, axis=0)
    t[slots[:n * (15 if k == 5 else 11) // 100]] = q[0]
    assert not set(map(tuple, q)).intersection(map(tuple, t[~mask]))
    if first:
        q = q[::-1]
    owner = KNeighborsClassifier()
    for weights in ("uniform", "distance"):
        args = t, np.arange(n) % 2, q, k, weights, "portable"
        a, p, route = vote(*args, fitted_head=owner)
        assert n - route["duplicate_rows_removed"] == 45 * k
        assert owner not in ci._deferred
        labels, scores, _ = vote(*args)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("m,k", [(2, 64), (27, 5)])
def test_short_unindexed_search_shares_signed_zeros_only_within_vote(monkeypatch, weights, m, k):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_math as cm, _checked_index as ci

    t = np.random.default_rng(41).random((65537, 2))
    y = np.arange(len(t)) % 2
    owner = KNeighborsClassifier()
    q = np.zeros((m, 2))
    q[1::2, 1] = -0.
    q.flags.writeable = False
    calls = []
    squared = cm._squared_distances

    def count(probes, points):
        calls.append(len(probes))
        return squared(probes, points)

    for only in (False, True):
        y[:] = 1 - y
        args = t, y, q, k, weights, "portable"
        labels, scores, _ = vote(*args, labels_only=only)
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(cm, "_squared_distances", count)
            a, p, info = vote(*args, fitted_head=owner, labels_only=only)
        assert calls == [1] and info["reused"] == m - 1
        assert owner not in ci._deferred
        np.testing.assert_array_equal(a, labels)
        if only:
            assert p is scores is None
        else:
            np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("miss", [0, 13, 26, None])
def test_short_mixed_search_keeps_settled_votes_and_all_cutoff_ties(monkeypatch, weights, miss):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_math as cm, _checked_index as ci

    n = 65537
    cut = n // 8
    t = np.zeros((n, 2))
    t[cut:, 0] = 1.25 + np.arange(n - cut) / (2 * n)
    t[cut + 400:cut + 670, 0] = np.repeat(2. + np.arange(27), 10)
    t[::n // 63] = 0.
    y = (np.arange(n) % 3 == 0).astype(int)
    q = np.zeros((27, 2))
    if miss is None:
        q[:, 0] = np.resize([2., 3., 60.], len(q))
        q[::2, 1] = -0.
    else:
        q[:, 0] = 2. + np.arange(27)
        q[miss, 0] = 60.
    owner = KNeighborsClassifier()
    for only in (False, True):
        y[:] = 1 - y
        args = t, y, q, 5, weights, "portable"
        labels, scores, _ = vote(*args, labels_only=only)
        with monkeypatch.context() as patch:
            def observe(points, labels, k):
                assert len(points) < n
                return points, labels, None

            patch.setattr(cm, "_refinement_training", observe)
            a, p, route = vote(*args, fitted_head=owner, labels_only=only)
        assert route["hits"] == (18 if miss is None else 26)
        assert route["reused"] == (8 if miss is None else 0)
        assert route["exact_search"] == 1 and owner not in ci._deferred
        np.testing.assert_array_equal(a, labels)
        if only:
            assert p is scores is None
        else:
            np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("sites", [1, 2, 3, 9])
def test_short_rank_reuses_reduced_pools_only_inside_vote(monkeypatch, sites):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_math as cm

    n = 65537
    t = np.zeros((n, 2))
    t[n // 8:, 0] = 1.25 + np.arange(n - n // 8) / (2 * n)
    copies = 3 * n // (5 * sites)
    for i in range(sites):
        start = n // 8 + i * copies
        t[start:start + copies, 0] = 3. + i
    # Exercise repeated pools even when there are no long runs to trim.
    np.random.default_rng(531).shuffle(t[n // 8:])
    t[::n // 63] = 0.
    q = np.zeros((27, 2))
    q[:, 0] = 3.125 + np.arange(len(q)) % sites + np.arange(len(q)) / 65536
    y = np.arange(n) % 2
    args = t, y, q, 5, "distance", "portable"
    owner = KNeighborsClassifier()
    counts = [np.count_nonzero(t[:, 0] == 3. + i) for i in range(sites)]
    excluded = sum(n - counts[i % sites] for i in range(len(q)))
    sizes = []
    refine = cm._refinement_training

    def track(points, y, k):
        sizes.append(len(points))
        return refine(points, y, k)

    for _ in range(2):
        y[:] = 1 - y
        labels, scores, _ = vote(*args)
        a, p, _ = vote(*args, fitted_head=owner)
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)
        sizes.clear()
        with monkeypatch.context() as patch:
            # Force the later reduction even when the sample found a site.
            patch.setattr(cm, "_trim_frequent", lambda t, y, k: (t, y))
            patch.setattr(cm, "_refinement_training", track)
            a, p, route = vote(*args, fitted_head=owner)
        assert route["reused"] == 0 and route["exact_search"] == len(q)
        assert route["split_rank_exclusions"] == excluded
        assert sizes == counts
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


@pytest.mark.parametrize("case", ["tiny", "mixed", "overflow", "distant", "subnormal"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_short_vote_keeps_true_neighbors_when_squared_gaps_disappear(case, weights):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.random.default_rng(817).uniform(1., 2., (n, 2))
    y = np.zeros(n, dtype=int)
    y[-2] = 1
    # In each case the final two rows are equidistant and the penultimate
    # one wins by training order. The other rows are strictly farther.
    if case == "overflow":
        b = 2.**1023
        t *= -.6 * b
        t[:5] = -.5 * b
        q = np.array([[b, b]])
        # Direct subtraction overflows on the winners. Their true
        # distances are 2.0625 b, below sqrt(4.5) b for the five witnesses.
        t[-2:] = [[-1.0625 * b, b], [b, -1.0625 * b]]
    elif case == "distant":
        q = np.full((1, 2), 2.**700)
        t[-2:] = [[4., 2.], [2., 4.]]
    else:
        q = np.zeros((1, 2))
        t[-2:] = [[.5, .25], [.25, .5]]
        if case == "subnormal":
            t = np.ldexp(np.rint(t * 1024), -1074)
        else:
            t *= 2.**-800
        if case == "mixed":
            t[n // 2, 1] = 2.**800
    with np.errstate(all="raise"):
        a, p, event = vote(t, y, q, 1, weights, "portable", fitted_head=KNeighborsClassifier())
    np.testing.assert_array_equal(a, [1])
    np.testing.assert_array_equal(p, [[0., 1.]])
    assert event["split_rank_exclusions"] == n - 2


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("case", [
    "finite", "first", "last", "overflow", "tiny", "constant", "opposite",
    "simplex", "rounded", "unequal",
])
def test_distant_short_search_preserves_the_first_exact_tie(case, weights):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.random.default_rng(139).random((n, 2))
    q = np.full((1, 2), 2.**80)
    t[-2:] = [[1., 2.], [2., 1.]]
    if case in ("first", "last", "overflow"):
        # A strictly farther row cannot determine the surviving scale.
        t[-3 if case == "last" else 0, 0] = -2.**(700 if case == "overflow" else 100)
    elif case == "tiny":
        t *= 2.**-800
        q.fill(2.**-500)
    elif case == "constant":
        t[:, 0] += 1.
        t[:, 1] = .75
        q[0, 0] = .5
        t[-2:, 0] = [.25, .75]
    elif case == "opposite":
        t[:, 0] += .5
        t[:, 1] = t[:, 0]
        q[0, 1] *= -1.
        t[-2:] = [[-.25, -.25], [.25, .25]]
    elif case in ("simplex", "rounded", "unequal"):
        t[:, 0] = np.arange(n) * 2.**-19
        t[:, 1] = 1. - t[:, 0]
        t[-2:] = .5
        if case == "rounded":
            # All computed sums round to one. The exact sum on the
            # final pair is larger, despite its larger squared norm.
            t[0] = .5
            t[-2:] = [.75, .25 + 2.**-53]
        elif case == "unequal":
            q[0, 1] = np.nextafter(q[0, 0], 0.)
    y = np.zeros(n, dtype=int)
    y[-2] = 1
    if case == "last":
        t, y = np.roll(t, -2, axis=0), np.roll(y, -2)
    with np.errstate(all="raise"):
        a, p, info = vote(t, y, q, 1, weights, "portable", fitted_head=KNeighborsClassifier())
    np.testing.assert_array_equal(a, [1])
    np.testing.assert_array_equal(p, [[0., 1.]])
    assert info["split_rank_exclusions"] == n - 2


@pytest.mark.parametrize("case", ["midpoint", "across", "subnormal"])
def test_diagonal_refinement_keeps_real_differences_below_a_rounded_sum(case):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.empty((n, 2))
    y = np.zeros(n, dtype=int)
    if case == "midpoint":
        # The last projection exceeds the others by 2**-106. Subtracting
        # both parts of a reference sum separately can round this to zero.
        step = 2.**-53
        t[:, 0] = .5 + np.arange(n) * step
        t[:, 1] = .5 + (1 - np.arange(n)) * step
        t[-1] = [1. + 2.**-52, -step + 2.**-106]
        q = np.full((1, 2), 2.**110)
        y[-1] = 1
    elif case == "across":
        # Opposite sides of a midpoint. Row 2 has a smaller norm than
        # row 1, enough to outweigh row 1's slightly larger projection.
        step, bit = 2.**-54, 2.**-107
        t[0] = [.5, step - bit]
        t[1] = [.5, step + 2 * bit]
        t[2:, 0] = .25 + np.arange(n - 2) * 2.**-20
        t[2:, 1] = .25 - np.arange(n - 2) * 2.**-20 + step
        q = np.full((1, 2), 3. * 2.**100)
        y[2] = 1
    else:
        # The projection is exactly constant. The norm selects the middle.
        t[:, 0] = np.arange(n)
        t[:, 1] = n - 1 - t[:, 0]
        t = np.ldexp(t, -1074)
        q = np.full((1, 2), 2.**80)
        y[n // 2] = 1
    with np.errstate(all="raise"):
        a, p, info = vote(t, y, q, 1, "distance", "portable", fitted_head=KNeighborsClassifier())
    np.testing.assert_array_equal(a, [1])
    np.testing.assert_array_equal(p, [[0., 1.]])
    if case == "subnormal":
        assert info["split_rank_exclusions"] == n - 1


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("probe", [0., .5, 2.**80])
def test_short_constant_coordinate_uses_the_other_axis_for_ranking(weights, probe):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.column_stack([np.arange(n) / 65536., np.full(n, 2.**40)])
    q = np.array([[probe, 0.], [probe, 2.**80], [probe, 2.**700]])
    # The three offsets have different inverse weights. Removing their
    # common contribution is valid only for choosing the neighbors.
    y = np.arange(n) % 3 == 0
    y = y.astype(int)
    middle = 0 if probe == 0. else n - 1 if probe > 1. else n // 2
    first = min(max(0, middle - 2), n - 5)
    labels, scores, _ = vote(t[first:first + 5], y[first:first + 5], q, 5, weights, "portable")
    with np.errstate(all="raise"):
        a, p, info = vote(t, y, q, 5, weights, "portable", fitted_head=KNeighborsClassifier())
    np.testing.assert_array_equal(a, labels)
    np.testing.assert_array_equal(p, scores)
    assert info["split_rank_exclusions"] == 3 * (n - 5)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_short_overflowing_fixed_coordinate_keeps_only_line_neighbors(weights):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.column_stack([np.arange(n) / 65536., np.full(n, 2.**700)])
    q = np.array([[0., 0.], [.5, 0.]])
    y = (np.arange(n) % 3 == 0).astype(int)
    with np.errstate(all="raise"):
        a, p, info = vote(t, y, q, 5, weights, "portable", fitted_head=KNeighborsClassifier())
    for j, first in enumerate((0, n // 2 - 2)):
        sl = slice(first, first + 5)
        win, score, _ = vote(t[sl], y[sl], q[j:j + 1], 5, weights, "portable")
        assert a[j] == win[0]
        np.testing.assert_array_equal(p[j], score[0])
        single = vote(t, y, q[j:j + 1], 5, weights, "portable", fitted_head=KNeighborsClassifier())
        np.testing.assert_array_equal(single[0], win)
        np.testing.assert_array_equal(single[1], score)
        assert single[2]["split_rank_exclusions"] == n - 5
    # The joint ranking shares the union of the two disjoint five-row sets.
    assert info["split_rank_exclusions"] == 2 * (n - 10)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_short_interior_line_distinguishes_rounded_absolute_ties(weights, sign):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.zeros((n, 2))
    t[:, 0] = sign * np.arange(n) / 65536.
    # One much larger point makes the probe interior. All the smaller
    # x coordinates give the same rounded absolute difference.
    t[-1, 0] = sign * 1.5 * 2.**80
    q = np.array([[sign * 2.**80, 0.]])
    y = np.zeros(n, dtype=int)
    y[-4:] = 1
    owner = KNeighborsClassifier()
    expected = vote(t[-5:], y[-5:], q, 5, weights, "portable")
    a, p, info = vote(t, y, q, 5, weights, "portable", fitted_head=owner)
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])
    assert info["split_rank_exclusions"] >= n - 10


def test_short_line_reuse_requires_the_same_side_and_eligible_rows():
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.zeros((n, 2))
    t[:, 0] = np.arange(n) / n
    t[:, 1] = 2.**40
    y = (np.arange(n) > n // 2).astype(int)
    # Each side has two distinct queries. Changing sides reverses
    # order even though the initial set of eligible points is identical.
    q = np.array([[-2., 0.], [-1., 0.], [2., 0.], [3., 0.], [0.75, 0.]])
    a, _, info = vote(t, y, q, 1, "uniform", "portable", fitted_head=KNeighborsClassifier())
    np.testing.assert_array_equal(a, [0, 0, 1, 1, 1])
    assert info["split_rank_exclusions"] == len(q) * (n - 1)


@pytest.mark.parametrize("k", [1, 5, 64])
def test_run_trimming_preserves_first_copies_and_order(k):
    from supervised_nmf import _checked_math as cm

    n = 65537
    t = np.zeros((n, 2))
    t[1::2, 1] = -0.
    t[:, 0] = np.arange(n) // 2000
    t[::103] = [1., 2.]
    # Matching endpoints k steps apart cannot prove a run on their own.
    t[100:100 + k + 1, 0] = 3.
    t[100 + k // 2, 0] = 4.
    y = np.arange(n)
    keep = []
    for i, point in enumerate(t):
        if i == 0 or not np.array_equal(point, t[i - 1]):
            start = i
        if i - start < k:
            keep.append(i)
    x, selected = cm._trim_runs(t, y, k)
    np.testing.assert_array_equal(selected, keep)
    np.testing.assert_array_equal(x.view(np.uint64), t[keep].view(np.uint64))


@pytest.mark.parametrize("k", [1, 5, 64])
def test_scattered_copy_trimming_checks_both_axes_and_keeps_signed_rows(k):
    from supervised_nmf import _checked_math as cm

    n = 65537
    t = np.empty((n, 2))
    t[:, 0] = np.arange(n) % 4
    t[:, 1] = 0.
    t[4::8, 1] = -0.
    # A rare point with the same first coordinate is a different site.
    t[-1, 1] = np.nextafter(0., 1.)
    y = np.arange(n)
    x, selected = cm._trim_frequent(t, y, k)
    keep = np.r_[np.arange(4 * k), n - 1]
    np.testing.assert_array_equal(selected, keep)
    np.testing.assert_array_equal(x.view(np.uint64), t[keep].view(np.uint64))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_short_consecutive_runs_and_live_labels(weights):
    from sklearn.neighbors import KNeighborsClassifier

    n = 65537
    t = np.zeros((n, 2))
    t[n // 8:, 0] = 1.25 + np.arange(n - n // 8) / (2 * n)
    t[n // 8:n // 8 + 40000, 0] = np.repeat(3. + np.arange(4), 10000)
    t[::n // 63] = 0.
    y = (np.arange(n) % 3 == 0).astype(int)
    q = np.zeros((27, 2))
    q[:, 0] = 3.125 + np.arange(27) % 4 + np.arange(27) / 65536.
    owner = KNeighborsClassifier()
    for _ in range(2):
        y[:] = 1 - y
        args = t, y, q, 5, weights, "portable"
        labels, scores, _ = vote(*args)
        a, p, info = vote(*args, fitted_head=owner)
        assert info["duplicate_rows_removed"] > n // 2
        np.testing.assert_array_equal(a, labels)
        np.testing.assert_array_equal(p, scores)


def test_uniform_ties_reuse_queries_across_ranking_slices():
    rng = np.random.default_rng(551)
    t = rng.integers(0, 11, (4096, 2)).astype(float)
    y = rng.integers(0, 2, len(t))
    q = np.tile(t[:64], (2, 1))
    expected = vote(t, y, q, 64, "uniform", "portable")
    a, p, route = vote(t, y, q, 64, "uniform", "portable", index=Boxes.build(t))
    assert route["reused"] >= 64
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("compact", [True, False])
def test_small_pool_reuses_repeated_probes_on_grid_and_fallback(weights, compact):
    t = np.column_stack([np.arange(4096.), np.zeros(4096)])
    y = np.arange(len(t)) % 3 == 0
    y = y.astype(int)
    # The two rows at distance sqrt(32**2 + h**2) tie at the cutoff.
    # Original row order selects the left one. Only h=1 fits the grid.
    h = 1. if compact else np.nextafter(1., 2.)
    q = np.tile([1024., h], (128, 1))
    index = Boxes.build(t)
    labels, scores, _ = vote(t[992:1056], y[992:1056], q[:1], 64, weights, "portable")
    for only in (False, True):
        actual, p, route = vote(t, y, q, 64, weights, "portable", index=index, labels_only=only)
        assert route["reused"] == 127
        assert route.get("chunk_int64_rows", 0) == int(compact)
        np.testing.assert_array_equal(actual, np.repeat(labels, len(q)))
        if not only:
            np.testing.assert_array_equal(p, np.repeat(scores, len(q), axis=0))


def test_dense_blocks_share_training_without_affecting_sparse_probes(monkeypatch):
    from supervised_nmf import _checked_math as cm
    from supervised_nmf._checked_index import _FullScan

    n = 131072
    t = np.repeat(np.arange(n, dtype=float)[:, None] + 10, 2, axis=1)
    t[32:40000] = 0.
    t[40000:80000] = 1.
    y = np.arange(n) % 2
    q = np.tile([.5, .5], (96, 1))
    offset = np.arange(len(q)) / 1024
    q[:, 0] += offset
    q[:, 1] -= offset
    q[32:64] = t[90000:90032]
    expected = vote(t, y, q, 5, "distance", "portable")
    reductions = []
    reduce = _FullScan._reduce

    def prepare(scan):
        reduce(scan)
        reductions.append(len(scan.t))

    monkeypatch.setattr(_FullScan, "_reduce", prepare)
    sizes = []
    refine = cm._refinement_training

    def observe(points, labels, k):
        sizes.append(len(points))
        return refine(points, labels, k)

    monkeypatch.setattr(cm, "_refinement_training", observe)
    a, p, route = vote(t, y, q, 5, "distance", "portable", index=Boxes.build(t))
    assert route["box_rows"] == {"dense": 64, "pruned": 32}
    # Prepare the reduced table just once, then restrict each dense
    # probe to the two surviving clusters before exact selection.
    assert reductions == [n - (80000 - 32) + 10]
    assert sizes == reductions
    assert route["split_rank_rows"] == 64
    assert route["split_rank_exclusions"] == 64 * (reductions[0] - 10)
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])


@pytest.mark.parametrize("reverse", [False, True])
def test_indexed_full_refinement_uses_current_scale_across_blocks(monkeypatch, reverse):
    from supervised_nmf import _checked_math as cm

    # The estimates cannot separate any of these sites. Each occurs too
    # rarely for the initial cluster scan, but refinement can keep one copy.
    i = np.arange(65537)
    t = (1. + np.column_stack((i % 16, i // 16 % 16)) * 2.**-52) * 2.**-800
    y = (i == 0).astype(int)
    q = np.repeat([[0., 0.], [0., 1.], [0., 0.]], 32, axis=0)
    if reverse:
        q[:, 1] = 1. - q[:, 1]
    # The tiny probes select the minimum corner. Mixing their scaled
    # values with unscaled training would select the maximum instead.
    # Probes at one select the top left corner without rescaling.
    winner = (q[:, 1] == 0).astype(int)
    q[winner == 1] = 2.**-802
    # Enter the first scale a second time with a distinct probe.
    q[64:] *= .5
    calls = []
    refine = cm._refinement_training

    def observe(points, labels, k):
        result = refine(points, labels, k)
        calls.append(len(result[0]))
        return result

    monkeypatch.setattr(cm, "_refinement_training", observe)
    a, p, info = vote(t, y, q, 1, "distance", "portable", index=Boxes.build(t))
    assert calls == [256]
    assert info["box_rows"] == {"dense": 96}
    assert "duplicate_rows_removed" not in info
    np.testing.assert_array_equal(a, winner)
    np.testing.assert_array_equal(p, np.column_stack((1 - winner, winner)))


@pytest.mark.parametrize("scale", [2.**60, 2.**700])
def test_indexed_fallback_keeps_local_queries_and_exact_cutoff(scale):
    # Five nearest points to the remote query all have x=1. The last
    # two of the six candidates tie. Training order selects row four.
    n = 65537
    t = np.random.default_rng(817).uniform(.1, .9, (n, 2))
    t[:6] = np.column_stack((np.ones(6), [0., 1., 2., 3., 4., -4.]))
    y = np.arange(n) % 2
    q = t[100:165].copy()
    q[[0, 3, 32, 64]] = [scale, 0.]
    local = q[:, 0] < 1.
    index = Boxes.build(t)
    for weights in ("uniform", "distance"):
        for only in (False, True):
            labels, p, info = vote(t, y, q, 5, weights, "portable", index=index, labels_only=only)
            assert info["box_rows"] == {"split": 64, "dense" if scale < 2.**512 else "nonfinite": 1}
            assert info["split_dense_rows"] == 2 and info["split_index_rows"] == 61
            assert info["dense_copies"] == 1
            assert info["reused"] == 2
            assert info["split_rank_exclusions"] == n - 6
            nearby, local_scores, _ = vote(t, y, q[local], 5, weights, "portable")
            np.testing.assert_array_equal(labels[local], nearby)
            expected, scores, _ = vote(t[:6], y[:6], q[:1], 5, weights, "portable")
            assert expected[0] == 0
            np.testing.assert_array_equal(labels[[0, 3, 32, 64]], np.zeros(4))
            if only:
                assert p is None
            else:
                np.testing.assert_array_equal(p[local], local_scores)
                np.testing.assert_array_equal(p[[0, 3, 32, 64]], np.repeat(scores, 4, axis=0))
            y[6:] = 1 - y[6:]


@pytest.mark.parametrize("labels_only", [True, False])
def test_rejected_probes_evict_in_insertion_order_within_one_vote(labels_only):
    n = 65537
    t = np.column_stack((np.arange(n, dtype=float), np.zeros(n)))
    index = Boxes.build(t)
    y = np.arange(n) % 2
    q = np.column_stack((np.arange(1., 99.) * 2.**90, np.zeros(98)))
    # The two signed zeros have different byte keys. The first two blocks
    # fill all 64 slots. One new key evicts the oldest, despite 31 copies.
    q[1] = [q[0, 0], -0.]
    q[65:96] = q[64]
    q[96:] = q[:2]
    for k, weight in ((1, "uniform"), (5, "distance")):
        a, p, info = vote(t, y, q, k, weight, "portable", index=index, labels_only=labels_only)
        assert info["box_rows"] == {"dense": len(q)}
        assert info["dense_copies"] == 31 and info["reused"] == 1
        assert info["exact_search"] == 66
        # All probes are to the right of every training point.
        b, r, _ = vote(t[-k:], y[-k:], q, k, weight, "portable")
        np.testing.assert_array_equal(a, b)
        if labels_only:
            assert p is None
        else:
            np.testing.assert_array_equal(p, r)
        y[:] = 1 - y


def test_rejected_partial_hits_preserve_exact_batches():
    n = 65537
    t = np.random.default_rng(448).random((n, 2)) + 3.
    i = np.arange(49152)
    t[:len(i)] = 1. + np.column_stack((i % 12, i // 12 % 12)) * 2.**-52
    y = np.arange(n) % 2
    q = t[-64:].copy()
    q[:4] = np.arange(4)[:, None] * .00011
    q[32:36] = np.arange(4)[:, None] * .000111 + .0002
    q[32] = q[0]
    index = Boxes.build(t)
    a, p, info = vote(t, y, q, 32, "distance", "portable", index=index)
    # A single hit must not strand the three misses on the scalar path.
    assert info["batch_integer"] == 7
    assert info["reused"] == 1
    assert info["split_dense_rows"] == 8
    expected = vote(t, y, q, 32, "distance", "portable")
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])


@pytest.mark.parametrize("labels_only", [False, True])
def test_rejected_keys_precede_rescaling_and_scatter_live_winners(labels_only):
    y = np.arange(65537) % 2
    t = np.column_stack((y * 2.**-800, np.zeros(len(y))))
    probes = np.array([[2.**-802, 0.], [2.**-202, 0.]])
    # Scaling the first probe gives the second probe's original bytes.
    # Their nearest sites have opposite labels.
    np.testing.assert_array_equal(probes[0] * 2.**600, probes[1])
    ids = np.r_[np.ones(32, int), np.arange(32) % 2, np.zeros(32, int), np.ones(32, int)]
    index = Boxes.build(t)
    for order in (ids, 1 - ids):
        a, p, info = vote(t, y, probes[order], 5, "distance", "portable",
                          index=index, labels_only=labels_only)
        assert info["dense_copies"] == 123 and info["reused"] == 3
        np.testing.assert_array_equal(a, order)
        if labels_only:
            assert p is None
        else:
            np.testing.assert_array_equal(p, np.eye(2)[order])


@pytest.mark.parametrize("sites,left,right,diagonal,hit,batched", [
    ((144, 145), 5, 4, 0, True, 8),  # One hit makes the union tie on work.
    ((144, 144), 3, 1, 0, True, 3),  # Charge three misses as four.
    ((96, 96), 3, 2, 2, True, 6),    # The union absorbs full searches.
    ((96, 96), 1, 1, 4, False, 4),   # Only the full group fits on its own.
    ((64, 64), 4, 1, 0, False, 5),   # Joining rescues a scalar search.
    ((64, 64), 5, 4, 0, True, 8),    # A legal union would double the work.
])
def test_indexed_union_preserves_integer_batches(sites, left, right, diagonal, hit, batched):
    # Two groups near the coordinate axes. At most 32 copies of each
    # site matter. Tiny offsets prevent the compact grids from fitting.
    n = 65537
    start = 0 if diagonal else 10000
    mid = (n + start) // 2
    t = np.full((n, 2), 4.)
    for axis, group in enumerate((t[start:mid], t[mid:])):
        j = np.arange(len(group)) % sites[axis]
        group[:, axis] = 1. + j * 2.**-52
        group[:, 1 - axis] = (1 + j % 2) * 2.**-100
    y = (t[:, 0] > t[:, 1]).astype(int)
    q = np.repeat([[2., 1.], [1., 2.], [1., 1.]], [left, right, diagonal], axis=0)
    q *= np.arange(1, len(q) + 1)[:, None] / 1024
    if hit:
        q = np.vstack((np.repeat(q[:1], 32, axis=0), q))

    a, p, info = vote(t, y, q, 32, "distance", "portable", index=Boxes.build(t))
    assert info["reused"] == int(hit)
    assert info["batch_integer"] == batched
    if sites == (64, 64) and hit:
        # The first block has one distinct query. Every query ranked
        # from scratch can omit the opposite half of the reduced table.
        assert info["split_rank_rows"] == 9
        assert info["split_rank_exclusions"] == 9 * (64 * 32 + 32)
    # At the diagonal, tied locations from the first group come first.
    expected = (q[:, 0] >= q[:, 1]).astype(int)
    np.testing.assert_array_equal(a, expected)
    np.testing.assert_array_equal(p, np.eye(2)[expected])


def test_rejected_misses_stay_in_their_original_distance_tiles():
    rng = np.random.default_rng(753)
    t = rng.uniform(4., 6., (131072, 2))
    i = np.arange(49152) % 144
    t[:len(i)] = 1. + np.column_stack((i % 12, i // 12)) * 2.**-52
    t[len(i):2 * len(i)] = -t[:len(i)]
    rng.shuffle(t)
    y = (t[:, 0] > 0).astype(int)
    # Each group of four has one sign. Shifting other probes into
    # vacancies mixes two pools of 4,608 rows, too large to batch.
    q = np.repeat((np.arange(1, 65) * .000111)[:, None], 2, axis=1)
    q[np.arange(64) // 4 % 2 == 1] *= -1.
    q[32::8] = q[:32:8]
    a, p, info = vote(t, y, q, 32, "distance", "portable", index=Boxes.build(t))
    assert info["reused"] == 4 and info["batch_integer"] == 60
    expected = (q[:, 0] > 0).astype(int)
    np.testing.assert_array_equal(a, expected)
    np.testing.assert_array_equal(p, np.eye(2)[expected])


def test_shortened_exact_batches_keep_the_four_probe_work_limit():
    from supervised_nmf import _checked_math as cm

    t = np.ones((8193, 2))
    y = np.zeros(len(t), dtype=int)
    q, out, ids = np.zeros((1, 2)), np.empty((1, 3)), np.array([0])
    assert not cm._batched_distances(t[:-1], y[:-1], q, 1, False, out, ids, {})
    assert not cm._batched_distances(t, y, q, 1, False, out, ids, {}, shortened=True)
    assert cm._batched_distances(t[:-1], y[:-1], q, 1, False, out, ids, {}, shortened=True)
    np.testing.assert_array_equal(out, [[1., 0., 0.]])


def test_shortened_sites_count_local_repeats_and_preserve_signed_zeros():
    from supervised_nmf import _checked_math as cm

    # With a limit of two sites, a byte-only check would refuse the
    # first three rows before recognizing the two signs of zero.
    t = np.array([[0., 1.], [-0., 1.], [0., 2.], [0., 2.]] * 2)
    before = t.tobytes()
    y = np.arange(len(t)) % 2
    q = np.array([[0., 1.5], [0., 2.5]])
    out = np.empty((2, 3))
    info = {}
    assert cm._batched_distances(t, y, q, 5, True, out, np.arange(2), info, shortened=True)
    assert info["unique_training"] == 2 and info["batch_integer"] == 2
    assert t.tobytes() == before
    a, p, _ = vote(t, y, q, 5, "distance", "portable")
    np.testing.assert_array_equal(out[:, 2], a)
    np.testing.assert_array_equal(out[:, :2], p)
    t[-3:, 1] = [3., 4., 5.]
    for table in (t, t[::-1]):
        assert not cm._batched_distances(table, y, q, 5, True, out, np.arange(1), {},
                                         shortened=True)


@pytest.mark.parametrize("m, repeats, batch", [(1, 1, 0), (1, 2, 1), (2, 1, 2),
                                                (3, 2, 3), (3, 4, 3)])
def test_shortened_survivor_groups_try_the_wide_grid_once(monkeypatch, m, repeats, batch):
    from collections import Counter
    from supervised_nmf import _checked_math as cm

    # The probes fit a compact grid. The first training row introduces
    # a coordinate that cannot share that grid with the rest of the pool.
    n = 1024
    t = np.column_stack((np.arange(n) % (n // repeats), np.ones(n)))
    t[t[:, 0] == 0, 1] = 2.**-800
    y = np.arange(n) % 2
    q = np.column_stack((np.arange(m, dtype=float), np.full(m, .25)))
    expected = vote(t, y, q, 5, "distance", "portable")
    attempts = []
    compact = cm._compact_vote

    def observe(*args, **kwargs):
        attempts.append(kwargs.get("wide", False))
        return compact(*args, **kwargs)

    monkeypatch.setattr(cm, "_compact_vote", observe)
    out = np.empty((m, 3))
    info = Counter()
    cm._exact_rank(t, y, q, 5, True, out, np.arange(m), info, shortened=True)
    assert attempts == ([False] if repeats == 4 else [False, True])
    assert info["batch_integer"] == batch
    np.testing.assert_array_equal(out[:, 2], expected[0])
    np.testing.assert_array_equal(out[:, :2], expected[1])


def test_indexed_overlapping_pools_share_refinement_and_batching(monkeypatch):
    from supervised_nmf import _checked_math as cm

    # Near a diagonal shell, successive probes have slightly different
    # cutoff pools. Their union fits the small exact batch budget.
    n = 65537
    rng = np.random.default_rng(227)
    t = rng.uniform(3., 4., (n, 2))
    d = (np.arange(49152) % 800) * 2.**-31
    t[:len(d)] = np.column_stack((1. + d, 1. - d))
    y = rng.integers(0, 2, n)
    rng.shuffle(t)
    q = np.zeros((32, 2))
    q[:, 0] = np.arange(len(q)) / (len(q) * 1e7)
    expected = vote(t, y, q, 5, "distance", "portable")
    refine, exact = cm._refinement_training, cm._exact_rank
    prepared, batches = [], []

    def prepare(t, y, k):
        prepared.append(len(t))
        return refine(t, y, k)

    def rank(points, labels, queries, k, weighted, out, indices, info, **kwargs):
        batches.append(len(indices))
        return exact(points, labels, queries, k, weighted, out, indices, info, **kwargs)

    monkeypatch.setattr(cm, "_refinement_training", prepare)
    monkeypatch.setattr(cm, "_exact_rank", rank)
    a, p, route = vote(t, y, q, 5, "distance", "portable", index=Boxes.build(t))
    assert route["boxes"] == "dense"
    assert prepared == [n]
    assert sum(batches) == len(q) and min(batches) >= 4
    np.testing.assert_array_equal(a, expected[0])
    np.testing.assert_array_equal(p, expected[1])


def test_indexed_reduction_to_few_rows_preserves_live_labels_and_k():
    t = np.eye(2)[np.arange(65537) % 2]
    y = np.arange(len(t)) % 2
    index = Boxes.build(t)
    q = np.column_stack((np.arange(7.) + 1., np.arange(7.) + 1.))
    for k in (1, 5, 64):
        # Every distance ties. The first k rows suffice for the full vote.
        expected = vote(t[:k], y[:k], q, k, "distance", "portable")
        a, p, info = vote(t, y, q, k, "distance", "portable", index=index)
        assert info["boxes"] == "dense"
        np.testing.assert_array_equal(a, expected[0])
        np.testing.assert_array_equal(p, expected[1])
        y[:] = 1 - y


def test_compact_positions_respect_owner_geometry_labels_and_k(monkeypatch):
    import gc
    import weakref
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _checked_index as ci
    from supervised_nmf._checked_math import _FoldOrder

    n = 65537
    t = np.repeat((np.arange(n) % 17.)[:, None], 2, axis=1)
    y = np.arange(n) // 17 % 2
    q = np.repeat(np.arange(28.)[:, None] / 4, 2, axis=1)
    head = KNeighborsClassifier().fit(t, y)
    before = pickle.dumps(head)

    def predict(m, k, order=None):
        args = t, y, q[:m], k, "distance", "portable"
        labels, scores, _ = vote(*args, fitted_head=head, fold_order=order)
        expected = vote(*args)
        np.testing.assert_array_equal(labels, expected[0])
        np.testing.assert_array_equal(scores, expected[1])

    predict(27, 5)
    predict(28, 5, _FoldOrder(share_estimates=False))
    assert head not in ci._deferred
    predict(28, 5)
    saved = ci._deferred[head]
    assert type(saved) is ci._RetainedRows
    assert pickle.dumps(head) == before and pickle.loads(before) not in ci._deferred
    assert len(saved.positions) == 17 * 5 * 4
    y[:] = 1 - y
    with monkeypatch.context() as patch:
        patch.setattr(ci, "_retain", lambda *a: pytest.fail("unexpected reselection"))
        predict(1, 5)
        predict(2, 5)
        predict(2, 3)
    predict(2, 9)
    # A previously discarded row becomes a unique hit.
    t[-1] = q[1]
    predict(2, 5)
    assert ci._deferred[head] is saved
    ref = weakref.ref(head)
    del head
    gc.collect()
    assert ref() is None
