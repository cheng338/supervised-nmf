"""Validate the wide distance certificate against independent integer ordering."""
import numpy as np
import pytest
from supervised_nmf import _checked_math as cm


@pytest.mark.parametrize("size,width", [(4095, 16), (4096, 8), (4097, 16), (8192, 16), (4096, 257)])
@pytest.mark.parametrize("case", ["normal", "hit", "tie", "offset", "overflow", "underflow"])
def test_integer_membership(size, width, case):
    rng = np.random.default_rng(13)
    t = rng.integers(0, 2**16, (size, width))
    q = rng.integers(0, 2**16, (4, width))
    exponent = {"overflow": 500, "underflow": -555}.get(case, 0)
    if case == "hit":
        t[:4] = q
    if case == "tie":
        t[:9] = q[0]
    if case == "offset":
        t += 2**49
        q += 2**49
    y = rng.integers(2, size=size)
    ids = np.array([np.argsort(((t - z)**2).sum(axis=1), kind="stable")[:5] for z in q])
    x = np.ldexp(t.astype(float), exponent)
    probes = np.ldexp(q.astype(float), exponent)
    with np.errstate(all="ignore"):
        screened = cm._coarse_boundary(probes, x, 5)
    if screened is not None:
        selected, safe, _, _ = screened
        np.testing.assert_array_equal(np.sort(selected[safe]), np.sort(ids[safe]))
    elif case == "normal" and size >= 4096 and width <= 256:
        pytest.fail("Expected this ordinary cutoff to be certified")
    labels, scores, _ = cm.vote(x, y, probes, 5, "uniform", "portable")
    counts = y[ids].sum(axis=1)
    np.testing.assert_array_equal(labels, counts >= 3)
    np.testing.assert_array_equal(scores, np.column_stack([5 - counts, counts]) / 5)


@pytest.mark.parametrize("k", [1, 5, 24, 64, 65])
@pytest.mark.parametrize("width", [2, 16])
def test_weighted_against_direct_scalar(monkeypatch, k, width):
    rng = np.random.default_rng(71)
    t = rng.random((4096, width))
    q = rng.random((9, width))
    y = rng.integers(2, size=len(t))
    t[:, -1] *= 2.**-26
    q[:, -1] *= 2.**-26
    q[0] = t[12]
    args = t, y, q, k, "distance", "portable"
    labels, probabilities, _ = cm.vote(*args)
    independent, _, _ = cm.vote(*args, labels_only=True)
    monkeypatch.setattr(cm, "_coarse_boundary", lambda *args, **kwargs: None)
    monkeypatch.setattr(cm, "_lattice", lambda *args: False)
    direct, scores, _ = cm.vote(*args)
    np.testing.assert_array_equal(labels, direct)
    np.testing.assert_array_equal(independent, direct)
    np.testing.assert_array_equal(probabilities, scores)



@pytest.mark.parametrize("span", [9, 10, 128, 129, 1022, 1023])
@pytest.mark.parametrize("k,width", [(5, 8), (5, 4), (9, 4), (10, 4), (24, 4), (65, 8)])
def test_lattice_dispatch(monkeypatch, span, k, width):
    from unittest.mock import patch
    rng = np.random.default_rng(123)
    t = rng.uniform(.5, 1., (128, width))
    t[:, 0] = np.ldexp(.75, -span)
    q = t[:8].copy()
    q[1:, -1] = .75
    y = np.arange(len(t)) % 2
    ids = np.tile(np.arange(k), (len(q), 1))
    out = np.empty((len(q), 3))
    with patch.object(cm, "_enclose", wraps=cm._enclose) as enclosure, \
            patch.object(cm, "_cached_vote", wraps=cm._cached_vote) as cache:
        handled = cm._lattice(t, q, ids, y, out, np.arange(len(q)))
    assert enclosure.call_count == int(k == 5 and width > 4 and 9 < span <= 1022)
    cached = k >= 24 or (width <= 4 and k <= 9)
    assert cache.call_count == int(cached and 9 < span <= 128)
    assert handled == (span <= (128 if cached else 1022 if width > 4 else 9))
    if handled:
        for j, z in enumerate(q):
            label, score = cm.weighted_selected(t[:k], z, y[:k], 2)
            np.testing.assert_array_equal(out[j], [*score, label])


@pytest.mark.parametrize("duplicate", [True, False])
def test_uncertain_groups_preserve_order(duplicate):
    t = np.full((4096, 16), 10.)
    q = np.zeros((9, 16))
    q[:, -1] = np.arange(9) / 32
    t[:6] = 0
    if not duplicate:
        t[:6, :6] = np.eye(6)
    y = np.zeros(len(t), dtype=np.int64)
    y[[1, 3, 5]] = 1
    labels, scores, info = cm.vote(t, y, q, 5, "distance", "portable")
    assert info["exact_search"] == len(q)
    np.testing.assert_array_equal(labels, np.zeros(len(q)))
    np.testing.assert_array_equal(scores, np.tile([.6, .4], (len(q), 1)))


def test_mixed_fallback_preserves_rows():
    rng = np.random.default_rng(58)
    t, q = rng.random((4096, 16)), rng.random((32, 16))
    t[:36] = np.eye(16)[np.arange(36) % 16] * .03
    q[4] = 0.
    y = rng.integers(0, 2, len(t))
    ids, safe, _, _ = cm._coarse_boundary(q, t, 5)
    np.testing.assert_array_equal(np.flatnonzero(~safe), [4])
    for weights in ["distance", "uniform"]:
        labels, probabilities, _ = cm.vote(t, y, q, 5, weights, "portable")
        for j, row in enumerate(q):
            single, score, _ = cm.vote(t, y, row[None, :], 5, weights, "portable")
            assert single[0] == labels[j]
            np.testing.assert_array_equal(score[0], probabilities[j])


@pytest.mark.parametrize("k", [5, 33, 64])
def test_dense_exact_hits_in_training_order(k):
    t = np.ones((4096, 16))
    q = np.zeros((32, 16))
    t[1:161:2] = 0.
    y = np.zeros(len(t), dtype=int)
    y[1:161:2] = np.arange(80) < (k // 2 + 1)
    ids, safe, _, hits = cm._coarse_boundary(q, t, k)
    assert safe.all()
    np.testing.assert_array_equal(hits, np.arange(len(q)))
    np.testing.assert_array_equal(ids, np.tile(np.arange(1, 2*k, 2), (32, 1)))
    labels, scores, info = cm.vote(t, y, q, k, "distance", "portable")
    # Only the single-tile search with up to eight neighbors can
    # answer this constant batch with one vote.
    assert (info["hits"], info["reused"]) == ((1, 31) if k == 5 else (32, 0))
    np.testing.assert_array_equal(labels, np.ones(len(q)))
    count = k // 2 + 1
    np.testing.assert_array_equal(scores, np.tile([k-count, count], (32, 1)) / k)

    # Two exact sites force the full batch through the dense hit path.
    t[2:162:2] = .5
    y[2:162:2] = 1 - y[1:161:2]
    q[1::2] = .5
    labels, scores, info = cm.vote(t, y, q, k, "distance", "portable")
    assert info["hits"] == len(q) and info["reused"] == 0
    np.testing.assert_array_equal(labels, np.tile([1, 0], len(q) // 2))
    expected = np.array([[k-count, count], [count, k-count]]) / k
    np.testing.assert_array_equal(scores, np.tile(expected, (len(q) // 2, 1)))


@pytest.mark.parametrize("k", [5, 33])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_nonhit_union_preserves_exact_cutoffs(monkeypatch, k, weights):
    # Groups interleave in training order. A third query is well separated.
    t = np.full((4096, 16), 30.)
    y = (np.arange(len(t)) // 2 % 3 == 0).astype(int)
    for g in (0, 1):
        t[g:80:2] = 4*g + np.eye(16)[np.arange(40) % 16] / 4
    t[80:160] = np.arange(80)[:, None] / 128 + 8.
    q = np.repeat([0., 4., 0., 4., 8.], 16).reshape(-1, 16)
    mask = []
    _, safe, _, _ = cm._coarse_boundary(q, t, k, unresolved=mask)
    np.testing.assert_array_equal(safe, [False, False, False, False, True])
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), np.arange(80))
    args = t, y, q, k, weights, "portable"
    labels, scores, _ = cm.vote(*args)
    with monkeypatch.context() as patch:
        patch.setattr(cm, "_coarse_boundary", lambda *args, **kwargs: None)
        direct, probabilities, _ = cm.vote(*args)
    np.testing.assert_array_equal(labels, direct)
    np.testing.assert_array_equal(scores, probabilities)
    count = y[0:2*k:2].sum()
    np.testing.assert_array_equal(scores[:4], np.tile([k-count, count], (4, 1)) / k)


@pytest.mark.parametrize("size", [2047, 2048, 2049, 4096])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_large_ambiguous_union_uses_direct_scan(size, weights):
    t = np.full((4096, 16), 9.)
    t[:size] = 1.
    q = np.zeros((4, 16))
    y = (np.arange(len(t)) % 3 == 0).astype(int)
    mask = []
    result = cm._coarse_boundary(q, t, 5, unresolved=mask)
    assert (result is None) == (size >= 2048)
    assert bool(mask) == (size < 2048)
    labels, scores, _ = cm.vote(t, y, q, 5, weights, "portable")
    np.testing.assert_array_equal(labels, np.zeros(4))
    np.testing.assert_array_equal(scores, np.tile([.6, .4], (4, 1)))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_nonhit_union_abandoned_for_uncertified_rows(monkeypatch, weights):
    t = np.full((4096, 16), 9.)
    t[:40] = np.eye(16)[np.arange(40) % 16]
    q = np.zeros((4, 16))
    q[2] = 9.
    y = np.zeros(len(t), dtype=int)
    y[40:] = 1
    boundary = cm._boundary

    def uncertain(squared, k):
        ids, a, b, valid = boundary(squared, k)
        valid[2] = False
        return ids, a, b, valid

    monkeypatch.setattr(cm, "_boundary", uncertain)
    mask = []
    assert cm._coarse_boundary(q, t, 5, unresolved=mask) is None
    assert not mask
    labels, scores, _ = cm.vote(t, y, q, 5, weights, "portable")
    np.testing.assert_array_equal(labels, [0, 0, 1, 0])
    np.testing.assert_array_equal(scores, np.eye(2)[labels.astype(int)])
