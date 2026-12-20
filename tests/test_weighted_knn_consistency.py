"""Weighted KNN convenience paths must preserve the native fitted decision."""
from contextlib import contextmanager
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from supervised_nmf import NMFClassifier
from supervised_nmf._neighbors import _KNNQueryReuse
from supervised_nmf.evaluation import evaluate_classifier
from tests.test_neighbor_full_membership import native_queries


def near_tie_data():
    # Finite Euclidean data, found by a fixed bounded roundoff probe. The two
    # native sklearn reductions disagree at a rounding-level weighted tie.
    rng = np.random.default_rng(3881)
    y = np.arange(32) % 2
    for _ in range(2):
        weights = rng.uniform(.1, 1, 32)
        extra = weights[y == 0].sum() - weights[y == 1].sum()
        i = np.flatnonzero(y == (1 if extra > 0 else 0))[0]
        weights[i] += abs(extra)
    return (1. / weights)[:, None], y, np.zeros((1, 1))


def wrapper(head, threshold=None, positive_index=1):
    # Isolate prediction post-processing from the independently tested NNLS.
    model = NMFClassifier()
    model.classifier_ = head
    model.classes_ = head.classes_
    model.decision_threshold_ = threshold
    model.positive_class_index_ = positive_index
    model.transform = Mock(side_effect=lambda X: X)
    return model


@contextmanager
def native_label_inputs(head):
    code = KNeighborsClassifier.predict.__code__
    calls = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is code and frame.f_locals["self"] is head:
            calls.append(frame.f_locals["X"])

    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        yield calls
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize("labels", [np.array([0, 1]), np.array(["absent", "present"])])
def test_roundoff_tie_combined_labels_match_native_predict(labels):
    X, y, query = near_tie_data()
    head = KNeighborsClassifier(n_neighbors=32, weights="distance", algorithm="kd_tree").fit(X, labels[y])
    model = wrapper(head)
    expected = head.predict(query)
    expected_proba = head.predict_proba(query)
    assert abs(expected_proba[0, 1] - .5) < 1e-14
    with native_queries({head.n_neighbors: head}) as neighbors:
        predicted, probability = model.predict_with_probabilities(query)
    np.testing.assert_array_equal(predicted, expected)
    np.testing.assert_array_equal(probability, expected_proba)
    assert len(neighbors) == 2
    model.transform.assert_called_once_with(query)


@pytest.mark.parametrize("positive_index", [0, 1])
def test_explicit_threshold_keeps_strict_probability_rule(positive_index):
    X, y, query = near_tie_data()
    head = KNeighborsClassifier(n_neighbors=32, weights="distance", algorithm="kd_tree").fit(X, y)
    model = wrapper(head, threshold=.5, positive_index=positive_index)
    with patch.object(head, "predict", side_effect=AssertionError("explicit rule must not use native decision")):
        predicted, probability = model.predict_with_probabilities(query)
    expected = np.where(probability[:, positive_index] > .5, positive_index, 1 - positive_index)
    np.testing.assert_array_equal(predicted, expected)
    model.transform.assert_called_once_with(query)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree", "brute"])
def test_unambiguous_votes_keep_one_neighbor_query(dtype, weights, algorithm):
    X = np.array([[0.], [1.], [2.], [8.], [9.], [10.]], dtype=dtype)
    y = np.array([0, 0, 0, 1, 1, 1])
    query = np.array([[.2], [9.8]], dtype=dtype)
    head = KNeighborsClassifier(n_neighbors=3, weights=weights, algorithm=algorithm).fit(X, y)
    expected, expected_proba = head.predict(query), head.predict_proba(query)
    model = wrapper(head)
    with native_queries({head.n_neighbors: head}) as neighbors:
        predicted, probability = model.predict_with_probabilities(query)
    # sklearn's native uniform/brute path bypasses Python kneighbors.
    assert len(neighbors) <= 1
    np.testing.assert_array_equal(predicted, expected)
    np.testing.assert_array_equal(probability, expected_proba)
    model.transform.assert_called_once_with(query)


def test_roundoff_fallback_preserves_whole_query_batch():
    X, y, first = near_tie_data()
    query = np.vstack((first, [[10.]]))
    head = KNeighborsClassifier(n_neighbors=32, weights="distance", algorithm="kd_tree").fit(X, y)
    model = wrapper(head)
    expected = head.predict(query)
    with native_label_inputs(head) as calls:
        predicted, _ = model.predict_with_probabilities(query)
    assert len(calls) == 1 and calls[0] is query
    np.testing.assert_array_equal(predicted, expected)
    model.transform.assert_called_once_with(query)


def test_odd_k_does_not_remove_distance_weighted_vote_tie():
    X = np.array([[1.], [2.], [2.]])
    y = np.array([0, 1, 1])
    query = np.zeros((1, 1))
    head = KNeighborsClassifier(n_neighbors=3, weights="distance", algorithm="kd_tree").fit(X, y)
    model = wrapper(head)
    predicted, probability = model.predict_with_probabilities(query)
    np.testing.assert_array_equal(predicted, [0])
    np.testing.assert_array_equal(probability, [[.5, .5]])
    model.transform.assert_called_once_with(query)


@pytest.mark.parametrize("count", [np.int8(127), np.uint8(255), 127], ids=["int8", "uint8", "python_int"])
def test_neighbor_count_preserves_native_decision_at_a_weighted_tie(count):
    # Each class has one unit vote. Class 1 also has many votes of 2**-54,
    # which can accumulate differently in predict and predict_proba.
    X = np.full((int(count), 1), 2.0**54)
    X[:2] = 1.0
    y = np.ones(len(X), dtype=int)
    y[0] = 0
    query = np.zeros((2, 1))
    head = KNeighborsClassifier(n_neighbors=count, algorithm="kd_tree", weights="distance", n_jobs=1).fit(X, y)
    expected_labels = head.predict(query)
    expected_scores = head.predict_proba(query)

    report = evaluate_classifier(head, query, [0, 1])
    assert report["status"] == "valid", report
    assert not any("overflow" in item["message"] for item in report["warnings"])
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores[:, 1])

    with np.errstate(over="raise"):
        labels, scores = wrapper(head).predict_with_probabilities(query)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(scores, expected_scores)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled_distance_head_preserves_labels_and_scales_once(dtype):
    rng = np.random.default_rng(277)
    X = rng.uniform(.1, 3, (30, 3)).astype(dtype)
    y = np.arange(30) % 2
    query = rng.uniform(.1, 3, (7, 3)).astype(dtype)
    pipeline = Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        ("knn", KNeighborsClassifier(n_neighbors=5, weights="distance", algorithm="brute")),
    ]).fit(X, y)
    model = wrapper(pipeline)
    expected, expected_proba = pipeline.predict(query), pipeline.predict_proba(query)
    scaler = pipeline.named_steps["scale"]
    with patch.object(scaler, "transform", wraps=scaler.transform) as scaling:
        predicted, probability = model.predict_with_probabilities(query)
    scaling.assert_called_once_with(query)
    model.transform.assert_called_once_with(query)
    np.testing.assert_array_equal(predicted, expected)
    np.testing.assert_array_equal(probability, expected_proba)


def test_callable_weights_delegate_to_native_decision():
    X = np.arange(6, dtype=float)[:, None]
    y = np.array([0, 0, 0, 1, 1, 1])
    head = KNeighborsClassifier(n_neighbors=3, weights=lambda d: 1 / (1 + d), algorithm="kd_tree").fit(X, y)
    query = np.array([[.2], [4.9]])
    model = wrapper(head)
    expected = head.predict(query)
    with native_label_inputs(head) as calls:
        predicted, _ = model.predict_with_probabilities(query)
    assert len(calls) == 1 and calls[0] is query
    np.testing.assert_array_equal(predicted, expected)
    model.transform.assert_called_once_with(query)


def test_duplicate_zero_distances_and_exact_weighted_tie():
    X = np.array([[0.], [0.], [1.], [2.]])
    y = np.array([0, 1, 1, 1])
    query = np.zeros((2, 1))
    head = KNeighborsClassifier(n_neighbors=4, weights="distance", algorithm="kd_tree").fit(X, y)
    model = wrapper(head)
    predicted, probability = model.predict_with_probabilities(query)
    np.testing.assert_array_equal(predicted, head.predict(query))
    np.testing.assert_array_equal(probability, np.full((2, 2), .5))
    model.transform.assert_called_once_with(query)


@pytest.mark.parametrize("probabilities", [False, True])
def test_overflowed_neighbor_distances_force_public_batch_fallback(probabilities):
    X = (np.arange(1, 11, dtype=float) * 1e200)[:, None]
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    query = np.zeros((2, 1))
    models = {k: KNeighborsClassifier(n_neighbors=k, weights="uniform", algorithm="kd_tree").fit(X, y)
              for k in (3, 5)}
    shared = _KNNQueryReuse(models, query, _head_fit_input=X)
    with np.errstate(invalid="raise"):
        predicted, metadata, _ = shared.predict(3, probabilities=probabilities)
    expected = models[3].predict_proba(query) if probabilities else models[3].predict(query)
    np.testing.assert_array_equal(predicted, expected)
    assert not metadata["accelerated"]
    assert metadata["reason"] == "nonfinite_neighbor_distances"
    assert metadata["invalid_distance_rows"] == 2
    assert metadata["public_fallback_query_rows"] == len(query)


@pytest.mark.parametrize("bad_distance", [np.nan, np.inf])
def test_nonfinite_shared_query_never_qualifies_cached_votes(bad_distance):
    X = np.arange(10, dtype=float)[:, None]
    y = np.arange(10) % 2
    query = np.array([[.1], [8.9]])
    models = {k: KNeighborsClassifier(n_neighbors=k, weights="distance", algorithm="kd_tree").fit(X, y)
              for k in (3, 5)}
    shared = _KNNQueryReuse(models, query, _head_fit_input=X)
    def faulty_shared(count, result):
        assert count == 6
        distances, _ = result
        distances[0, -1] = bad_distance

    with native_queries(models, on_shared=faulty_shared):
        predicted, metadata, _ = shared.predict(3)
    np.testing.assert_array_equal(predicted, models[3].predict(query))
    assert not metadata["accelerated"]
    assert metadata["invalid_distance_rows"] == 1
    assert metadata["public_fallback_query_rows"] == 2


@pytest.mark.parametrize("algorithm", ["brute", "kd_tree", "ball_tree"])
@pytest.mark.parametrize("weight", [None, "uniform", "distance"])
@pytest.mark.parametrize("scaled", [False, True])
def test_distant_rank_uses_all_training_points_and_the_fitted_scale(algorithm, weight, scaled):
    x = np.repeat([[0., 2.], [1., 0.], [2., 1.]], 3, axis=0)
    y = np.repeat([0, 0, 1], 3)
    head = KNeighborsClassifier(n_neighbors=3, weights=weight, n_jobs=1, algorithm=algorithm)
    if scaled:
        scaler = StandardScaler(with_mean=False).set_output(transform="default")
        head = Pipeline([("scale", scaler), ("knn", head)])
    model = wrapper(head.fit(x, y))
    q = np.array([[0., 2.], [2.**80, .75]])
    untouched = q.copy()
    expected = np.array([0, 1])
    probabilities = np.eye(2)[expected]
    np.testing.assert_array_equal(model.predict(q), expected)
    np.testing.assert_array_equal(model.predict_proba(q), probabilities)
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(scores, probabilities)
    np.testing.assert_array_equal(q, untouched)
    np.testing.assert_array_equal(model.predict(q[1:]), [1])
    np.testing.assert_array_equal(wrapper(head, threshold=1.).predict(q), [0, 0])


@pytest.mark.parametrize("value", [2.**80, 2.**52 + 2])
def test_correct_neighbor_does_not_require_a_representable_probability_gap(value):
    head = KNeighborsClassifier(n_neighbors=2, weights="distance", n_jobs=1)
    model = wrapper(head.fit(np.arange(2.)[:, None], [0, 1]))
    query = np.array([[value]])
    labels, scores = model.predict_with_probabilities(query)
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(scores, [[(int(value)-1)/(2*int(value)-1), .5]])
    np.testing.assert_array_equal(wrapper(head, threshold=.5).predict(query), [0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("exponent", [-8, 0, 8])
def test_distant_shared_heads_use_the_selected_public_query(dtype, exponent):
    train = np.ldexp(np.repeat(np.arange(6., dtype=dtype), 3)[:, None], exponent)
    y = np.repeat([0, 1, 0, 1, 0, 1], 3)
    q = np.ldexp(np.array([[0.], [2.**28]], dtype=dtype), exponent)
    models = {k: KNeighborsClassifier(n_neighbors=k, n_jobs=1).fit(train, y) for k in (1, 3)}
    reuse = _KNNQueryReuse(models, q, _head_fit_input=train, _nmf_head=True)
    for k in models:
        labels, state, _ = reuse.predict(k)
        np.testing.assert_array_equal(labels, [0, 1])
        assert not state["accelerated"]
        scores, _, _ = reuse.predict(k, probabilities=True)
        np.testing.assert_array_equal(scores, np.eye(2))


def test_distant_knn_preserves_custom_methods_and_exceptions():
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1).fit([[0.], [1.]], [0, 1])
    model = wrapper(head)
    q = np.array([[2.**80]])

    def custom(X):
        del head.predict
        return np.array([0])

    head.predict = custom
    np.testing.assert_array_equal(model.predict(q), [0])
    with patch.object(head, "predict", side_effect=ValueError("native failure")):
        with pytest.raises(ValueError, match="native failure"):
            model.predict(q)


@pytest.mark.parametrize("power, degree", [(128, 6), (200, 4), (450, 3), (455, 3)])
def test_distant_weighted_votes_resolve_higher_order_differences(power, degree):
    from fractions import Fraction
    from math import comb

    values = [j + 1 for j in range(degree+1) for _ in range(comb(degree, j))]
    y = np.array([int((v-1) % 2 == degree % 2) for v in values])
    q = 1 << power
    assert sum(Fraction(2*int(c)-1, q-v) for c, v in zip(y, values)) > 0
    model = wrapper(KNeighborsClassifier(n_neighbors=len(y), weights="distance", n_jobs=1)
                    .fit(np.array(values, float)[:, None], y))
    labels, scores = model.predict_with_probabilities(np.array([[float(q)]]))
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(scores, [[.5, .5]])


def test_distant_irrational_votes_use_strict_convexity():
    # 0 + 25 = 9 + 16. The more dispersed pair has the larger sum
    # of inverse roots after the same positive offset is added to each.
    x = np.array([[1., b] for b in [0, 3, 4, 5]])
    model = wrapper(KNeighborsClassifier(n_neighbors=4, weights="distance", n_jobs=1)
                    .fit(x, [1, 0, 0, 1]))
    np.testing.assert_array_equal(model.predict(np.array([[2.**200, 0.]])), [1])


@pytest.mark.parametrize("weight", [None, "uniform", np.str_("uniform"), "distance"])
@pytest.mark.parametrize("shift", [-300, 0, 200])
def test_distant_query_with_an_unrelated_large_training_coordinate(weight, shift):
    x = np.ldexp(np.array([[0., 0.], [1., 0.], [0., 2.**200]]), shift)
    q = np.ldexp(np.array([[2.**200, 0.]]), shift)
    model = wrapper(KNeighborsClassifier(n_neighbors=1, weights=weight, n_jobs=1).fit(x, [0, 1, 0]))
    np.testing.assert_array_equal(model.predict(q), [1])
    np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.]])


@pytest.mark.parametrize("weight", ["uniform", "distance"])
@pytest.mark.parametrize("value", [0., 1.])
def test_distant_equal_points_choose_first_k_in_training_order(weight, value):
    x = np.full((64, 2), value)
    q = np.array([[2.**80, 1.], [2.**80, 1.], [1., 2.**80]])
    y = np.r_[1, 0, 1, np.zeros(61, dtype=int)]
    model = wrapper(KNeighborsClassifier(n_neighbors=3, weights=weight, n_jobs=1).fit(x, y))
    labels, probabilities = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, np.ones(3))
    np.testing.assert_array_equal(probabilities, np.tile([1/3, 2/3], (3, 1)))


def test_equal_sums_of_distinct_reciprocal_roots():
    from supervised_nmf._neighbors import _weighted_result

    # 1/sqrt(2) equals two votes of 1/sqrt(8), with a shared third root.
    assert _weighted_result([2, 3, 3, 8, 8], [0, 0, 1, 1, 1], 2) == (0, [.5, .5])


@pytest.mark.parametrize("normalization", ["none", "sd"])
@pytest.mark.parametrize("weights", [None, "uniform", "distance"])
def test_mapped_fitted_knn_keeps_exact_neighbor_order(tmp_path, normalization, weights):
    import joblib

    x = np.tile(np.eye(8), (32, 12))
    y = np.tile(np.arange(8) == 7, 32).astype(int)
    query = np.tile(np.eye(8) * 2.**80, (1, 12))
    model = NMFClassifier(8, screening="none", knn_normalization=normalization, weights=weights,
                          n_neighbors=1, knn_n_jobs=1, projection_workers=1, projection_native_threads=1).fit(x, y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path, compress=0)
    loaded = joblib.load(path, mmap_mode="r")
    head = loaded.classifier_
    if normalization == "sd":
        assert type(head.steps[0][1].scale_) is np.memmap
        head = head.steps[-1][1]
    matrix = head._fit_X
    assert type(matrix) is np.memmap
    expected = y[:8]
    np.testing.assert_array_equal(loaded.predict(query), expected)
    np.testing.assert_array_equal(loaded.predict_proba(query), np.eye(2)[expected])
    labels, scores = loaded.predict_with_probabilities(query)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(scores, np.eye(2)[expected])
    assert head._fit_X is matrix and not matrix.flags.writeable


def test_distant_balanced_groups_skip_radical_comparisons():
    from supervised_nmf import _neighbors

    d = (2**80 - 1)**2
    distances = [d + j*j for j in range(128) for _ in range(2)]
    labels = [0, 1] * 128
    with patch.object(_neighbors, "_rational_votes", side_effect=AssertionError):
        assert _neighbors._weighted_result(distances, labels, 2) == (0, [.5, .5])
        labels[-1] = 0
        winner, probabilities = _neighbors._weighted_result(distances, labels, 2)
        assert winner == 0 and probabilities[0] > .5


def test_distant_balanced_pairs_keep_a_strict_irrational_winner():
    from supervised_nmf import _neighbors

    d = (2**200 - 1)**2
    distances = [d + b*b for b in (0, 3, 4, 5)]
    distances.extend(d + j*j for j in range(6, 1028) for _ in range(2))
    labels = [1, 0, 0, 1] + [0, 1] * 1022
    assert _neighbors._weighted_result(distances, labels, 2) == (1, [.5, .5])


@pytest.mark.parametrize("outlier", [0, 2])
def test_distant_outlier_keeps_only_uncancelled_votes(outlier):
    from supervised_nmf import _neighbors

    q = 2**200
    d = (q - 1)**2
    pairs = [d + j*j for j in range(6, 135)]
    pairs.append((q - outlier)**2 + 135**2)
    votes = [(d + v*v, c) for v, c in zip([0, 3, 4, 5], [1, 0, 0, 1])]
    votes.extend((r, c) for r in pairs for c in (0, 1))
    distances, labels = map(list, zip(*sorted(votes)))
    with patch.object(_neighbors, "_rational_votes", wraps=_neighbors._rational_votes) as check:
        assert _neighbors._weighted_result(distances, labels, 2) == (1, [.5, .5])
    assert all(len(call.args[0]) <= 4 for call in check.call_args_list)


def test_distant_cancellation_retains_full_multiclass_probabilities():
    from supervised_nmf._neighbors import _weighted_result

    d = 2**200
    distances = [d, d] + [d+1]*5 + [d+2]*3
    labels = [0, 1, 0, 1, 1, 2, 2, 0, 0, 1]
    # Classes 0 and 1 have four votes each. After removing shared votes,
    # class 1 has its last vote one unit closer, and class 2 keeps its score.
    assert _weighted_result(distances, labels, 3) == (1, [.4, .4, .2])
    labels[-3] = 1
    labels[4] = 0
    assert _weighted_result(distances, labels, 3) == (0, [.4, .4, .2])


def test_reciprocal_square_groups_handle_shared_prime_factors_and_absent_classes():
    from supervised_nmf._neighbors import _rational_votes

    votes = []
    for j in range(1, 42):
        d = (j*j + 1) * 3**10 * 5**7
        # One vote at d equals seven at 49d, whatever other square
        # factors divide the radicands. No vote is cast for class 2.
        votes.append((d, 0))
        votes.extend([(49*d, 1)]*7)
    distances, labels = map(list, zip(*sorted(votes)))
    signatures, probabilities = _rational_votes(distances, labels, 3)
    assert signatures[0] == signatures[1] != signatures[2]
    assert probabilities == {0: .5, 1: .5, 2: 0.}


def test_equal_radical_votes_stop_at_the_proof():
    import math
    from supervised_nmf import _neighbors

    # One vote at d equals three at 9d. The rounded probabilities are
    # already settled before the vote equality is established.
    d = 2**200 + 7
    original = _neighbors._rational_votes
    completed = []

    def prove(*args):
        result = original(*args)
        completed.append(roots.isqrt.call_count)
        return result

    with (patch.object(_neighbors, "math", wraps=math) as roots,
          patch.object(_neighbors, "_rational_votes", side_effect=prove)):
        result = _neighbors._weighted_result([d, 9*d, 9*d, 9*d], [0, 1, 1, 1], 2)
    assert result == (0, [.5, .5])
    assert completed == [roots.isqrt.call_count]


def test_distant_probability_call_skips_proving_the_label():
    from supervised_nmf import _neighbors

    # Three equal farther votes tie with the nearest. The score bounds
    # settle well before comparing the reciprocal roots for equality.
    x = np.array([[0., 0., 0.]] + [[0., 2.**81, 2.**81]] * 3 + [[1., 2.**84, 0.]])
    q = np.array([[2.**80, 0., 0.]])
    head = KNeighborsClassifier(n_neighbors=4, weights="distance", n_jobs=1).fit(x, [0, 1, 1, 1, 0])
    model = wrapper(head)
    with patch.object(_neighbors, "_rational_votes", side_effect=AssertionError):
        np.testing.assert_array_equal(model.predict_proba(q), [[.5, .5]])
    np.testing.assert_array_equal(model.predict(q), [0])


@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
def test_empty_class_metadata_preserves_distant_correction(algorithm):
    from sklearn.utils import parallel

    x = np.tile(np.eye(2), (2, 1))
    q = np.array([[0., 2.**80]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=1).fit(x, [0, 1]*2)
    model = wrapper(head)
    with (patch.object(parallel.Parallel, "__annotations__", {}, create=True),
          patch.object(parallel._FuncWrapper, "__annotations__", {}, create=True),
          patch.object(parallel.Parallel, "__slotnames__", [], create=True),
          patch.object(parallel._FuncWrapper, "__slotnames__", [], create=True)):
        from supervised_nmf import _neighbors

        with patch.object(parallel.Parallel, "__slotnames__", ["extra"]):
            assert not _neighbors._native_query_methods(head, head)
        np.testing.assert_array_equal(model.predict(q), [1])
        np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.]])
        with patch.object(head, "predict", return_value=np.array([0])):
            np.testing.assert_array_equal(model.predict(q), [0])


@pytest.mark.parametrize("sd", [False, True])
def test_distant_training_peak_outside_sparse_sample_is_checked(sd):
    # Sparse class ordering leaves the only active point outside both
    # samples. The screen still checks it before deciding to correct.
    from supervised_nmf._neighbors import _distant_rows

    x = np.zeros((4096, 2))
    x[1500, 1] = 1.
    y = np.zeros(len(x), dtype=int)
    y[1500] = 1
    q = np.array([[0., 1.], [0., 2.**80]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    if sd:
        head = Pipeline([("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                         ("knn", head)])
    np.testing.assert_array_equal(_distant_rows(x, q), [1])
    model = wrapper(head.fit(x, y))
    np.testing.assert_array_equal(model.predict(q), [1, 1])
    np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.], [0., 1.]])


@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_named_projection_checks_the_same_extreme_queries(normalization):
    pd = pytest.importorskip("pandas")

    class Named(NMFClassifier, auto_wrap_output_keys=("transform",)):
        pass

    model = Named(n_components=2, screening="none", n_neighbors=1,
                  knn_normalization=normalization, random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    model.set_output(transform="pandas")
    q = 2.**80 * np.eye(2)
    assert isinstance(model.transform(q), pd.DataFrame)
    with pytest.warns(UserWarning, match="feature names"):
        labels = model.predict(q)
    with pytest.warns(UserWarning, match="feature names"):
        probabilities = model.predict_proba(q)
    with pytest.warns(UserWarning, match="feature names"):
        both = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(probabilities, np.eye(2))
    np.testing.assert_array_equal(both[0], labels)
    np.testing.assert_array_equal(both[1], probabilities)


def test_distant_label_does_not_refine_discarded_midpoint_probability():
    from supervised_nmf import _neighbors

    x = np.tile([[3.], [1.]], (1024, 1))
    y = np.tile([1, 0], 1024)
    model = wrapper(KNeighborsClassifier(n_neighbors=len(x), weights="distance", n_jobs=1).fit(x, y))
    q = np.array([[2.**53 + 2.]])
    # Class 1 has probability 1/2 + 2**-54. Its label is already certain
    # before deciding which way the exact binary64 midpoint rounds.
    with patch.object(_neighbors, "_rational_votes", side_effect=AssertionError):
        np.testing.assert_array_equal(model.predict(q), [1])
    np.testing.assert_array_equal(model.predict_proba(q), [[.5 - 2.**-54, .5]])
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(scores, [[.5 - 2.**-54, .5]])


def test_label_only_exact_vote_preserves_class_order():
    from supervised_nmf import _neighbors

    d = 2**200 + 7
    assert _neighbors._weighted_result(
        [d, 9*d, 9*d, 9*d], [1, 0, 0, 0], 3, operation="predict",
    ) == (0, None)


@pytest.mark.parametrize("normalization", ["none", "sd"])
@pytest.mark.parametrize("threshold", [None, .5])
def test_combined_distant_predictions_share_only_the_current_projection(normalization, threshold):
    from supervised_nmf import _neighbors

    x = np.tile([[3.], [1.]], (32, 1))
    y = np.tile([1, 0], 32)
    head = KNeighborsClassifier(n_neighbors=len(x), weights="distance", n_jobs=1)
    if normalization == "sd":
        head = Pipeline([("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                         ("knn", head)])
    model = wrapper(head.fit(x, y), threshold=threshold)
    far = 2.**200
    q = np.array([[far], [1.], [far], [3.]])
    expected = model.predict(q), model.predict_proba(q)
    with patch.object(_neighbors, "_distant_votes", wraps=_neighbors._distant_votes) as votes:
        labels, scores = model.predict_with_probabilities(q)
        assert votes.call_count == 1
        assert votes.call_args.kwargs["operation"] == (None if threshold is None else "predict_proba")
        np.testing.assert_array_equal(labels, expected[0])
        np.testing.assert_array_equal(scores, expected[1])
        np.testing.assert_array_equal(labels, [int(threshold is None), 0, int(threshold is None), 1])
        q[0] = 3.
        other, _ = model.predict_with_probabilities(q)
        assert votes.call_count == 2
        assert other[0] == 1


@pytest.mark.parametrize("algorithm, metric", [
    ("kd_tree", "manhattan"), ("ball_tree", "manhattan"), ("ball_tree", "callable"),
])
def test_distant_neighbor_inherited_non_euclidean_tree_keeps_native_metric(algorithm, metric):
    from sklearn.neighbors import NearestNeighbors

    calls = []

    def distance(x, y):
        calls.append(1)
        return float(np.abs(x-y).sum())

    x = np.array([[0., 0.], [1., 2.]])
    tree = NearestNeighbors(algorithm=algorithm, metric=distance if metric == "callable" else metric).fit(x)
    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, metric="euclidean", n_jobs=1)
    model = wrapper(head.fit(tree, np.array([0, 1])))
    q = np.array([[256., 0.]])
    # The inherited tree uses Manhattan distance (256 versus 257).
    # Euclidean distance would reverse the order.
    calls.clear()
    np.testing.assert_array_equal(model.predict(q), [0])
    np.testing.assert_array_equal(model.predict_proba(q), [[1., 0.]])
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_array_equal(scores, [[1., 0.]])
    if metric == "callable":
        assert calls


@pytest.mark.parametrize("mode", ["pandas", np.str_("pandas")])
def test_named_sd_scaler_keeps_standalone_and_combined_predictions_aligned(mode):
    pytest.importorskip("pandas")
    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    model.classifier_.named_steps["scale"].set_output(transform=mode)
    q = 2.**80 * np.eye(2)
    with pytest.warns(UserWarning, match="feature names"):
        p = model.predict_proba(q)
    with pytest.warns(UserWarning, match="feature names"):
        labels, both = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(p, np.eye(2))
    np.testing.assert_array_equal(both, p)


@pytest.mark.parametrize("k", [1, 3, 2048])
def test_combined_none_weight_alias_ranks_once_and_keeps_native_label_call(k):
    from supervised_nmf import _knn_execution, _neighbors

    x = np.column_stack([np.ones(4096), np.arange(4096.)])
    model = wrapper(KNeighborsClassifier(n_neighbors=k, weights=None, n_jobs=1)
                    .fit(x, np.arange(len(x)) % 2))
    q = np.array([[2.**80, 0.], [1., 1.], [2.**80, 3.]])
    expected = model.predict(q), model.predict_proba(q)
    with (patch.object(_neighbors, "_distant_votes", wraps=_neighbors._distant_votes) as votes,
          patch.object(_knn_execution, "_run_nmf_head", wraps=_knn_execution._run_nmf_head) as native):
        labels, scores = model.predict_with_probabilities(q)
    assert votes.call_count == 1
    assert [call.args[2] for call in native.call_args_list] == ["predict_proba", "predict"]
    np.testing.assert_array_equal(labels, expected[0])
    np.testing.assert_array_equal(scores, expected[1])


@pytest.mark.parametrize("replace", ["scores", "error"])
def test_named_scaler_can_rebind_probability_head(replace):
    from sklearn.dummy import DummyClassifier

    pytest.importorskip("pandas")
    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    x = np.tile(np.eye(2), (2, 1))
    y = [0, 1, 0, 1]
    model.fit(x, y)
    pipe = model.classifier_
    scaler = pipe.named_steps["scale"].set_output(transform="pandas")
    dummy = DummyClassifier(strategy="constant", constant=1).fit(x, y)

    def names(*args):
        pipe.steps[-1] = ("knn", dummy)
        return np.array(["a", "b"], dtype=object)

    scaler.get_feature_names_out = names
    q = 2.**80 * np.eye(2)
    if replace == "error":
        with (patch.object(dummy, "predict_proba", side_effect=ValueError("rebound head")),
              pytest.raises(ValueError, match="rebound head")):
            model.predict_proba(q)
    else:
        np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.], [0., 1.]])


@pytest.mark.parametrize("changes", [
    {"copy": False}, {"copy": np.bool_(True)}, {"copy": np.bool_(False)},
    {"with_mean": True}, {"with_std": False}, {"with_mean": True, "with_std": False, "copy": False},
    {"with_mean": np.bool_(False), "with_std": np.bool_(True)},
])
def test_distant_probabilities_use_the_fitted_scaler_settings(changes):
    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    model.classifier_.named_steps["scale"].set_params(**changes)
    q = 2.**80 * np.eye(2)
    np.testing.assert_array_equal(model.predict(q), [0, 1])
    np.testing.assert_array_equal(model.predict_proba(q), np.eye(2))
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(scores, np.eye(2))


@pytest.mark.parametrize("constant", [1., 2.**55])
def test_constant_training_column_does_not_obscure_separated_neighbors(constant):
    from supervised_nmf import _neighbors

    x = np.column_stack((np.full(64, constant), np.arange(64)))
    head = KNeighborsClassifier(n_neighbors=3, weights=None, n_jobs=1).fit(x, np.arange(64) % 2)
    q = np.array([[2.**80, 0.], [2.**80, 2.]])
    with patch.object(_neighbors, "_integer_coordinates", side_effect=AssertionError):
        labels, scores = wrapper(head).predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(scores, [[2/3, 1/3], [1/3, 2/3]])


def test_constant_training_column_still_counts_for_inverse_distances():
    x = np.array([[1., 0.], [1., 1.], [1., 3.], [1., 4.]])
    head = KNeighborsClassifier(n_neighbors=2, weights="distance", n_jobs=1).fit(x, [1, 0, 1, 0])
    # Dropping the constant column entirely would give an exact match.
    # Both weights round alike but the point at (1, 0) is strictly closer.
    labels, scores = wrapper(head).predict_with_probabilities(np.array([[2.**80, 0.]]))
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(scores, [[.5, .5]])


@pytest.mark.parametrize("change", [{"metric": "manhattan"}, {"p": 1}, {"metric_params": {"w": np.array([1., 100.])}}])
def test_uniform_brute_respects_live_metric_after_fit(change):
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    head.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    head.set_params(**change)
    assert head.effective_metric_ == "euclidean"
    q = np.array([[256., 0.], [2.**80, 0.]])
    # The uniform brute kernel can use the current metric. Its dispatch
    # also depends on sklearn settings, so preserve its actual decision.
    labels, scores = head.predict(q), head.predict_proba(q)
    model = wrapper(head)
    np.testing.assert_array_equal(model.predict(q), labels)
    np.testing.assert_array_equal(model.predict_proba(q), scores)
    both = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(both[0], labels)
    np.testing.assert_array_equal(both[1], scores)


@pytest.mark.parametrize("params", [
    {"metric": "l2"}, {"metric": np.str_("euclidean")}, {"p": np.float32(2)},
    {"algorithm": np.str_("brute")}, {"algorithm": np.str_("kd_tree")},
])
def test_distant_euclidean_aliases_keep_the_correction(params):
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1, **params)
    head.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = wrapper(head)
    labels, scores = model.predict_with_probabilities(np.array([[2.**80, 0.]]))
    np.testing.assert_array_equal(labels, [1])
    np.testing.assert_array_equal(scores, [[0., 1.]])


@pytest.mark.parametrize("weight", ["uniform", "distance"])
@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_distant_predictions_with_string_enum_options(weight, normalization):
    from enum import StrEnum

    class Options(StrEnum):
        UNIFORM = "uniform"
        DISTANCE = "distance"
        DEFAULT = "default"

    model = NMFClassifier(n_components=2, screening="none", n_neighbors=4 if weight == "distance" else 1,
                          weights=Options(weight), knn_normalization=normalization, random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    if normalization == "sd":
        model.classifier_.named_steps["scale"].set_output(transform=Options.DEFAULT)
    q = 2.**80 * np.eye(2)
    expected = np.full((2, 2), .5) if weight == "distance" else np.eye(2)
    np.testing.assert_array_equal(model.predict(q), [0, 1])
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(scores, expected)


def test_custom_string_comparison_keeps_native_weight_calls():
    calls = []

    class Weight(str):
        def __eq__(self, other):
            calls.append(other)
            return super().__eq__(other)

        __hash__ = str.__hash__

    head = KNeighborsClassifier(n_neighbors=1, weights=Weight("uniform"), n_jobs=1)
    head.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    q = np.array([[2.**80, 0.]])
    calls.clear()
    expected = head.predict(q), head.predict_proba(q)
    direct = calls.copy()
    calls.clear()
    model = wrapper(head)
    np.testing.assert_array_equal(model.predict(q), expected[0])
    np.testing.assert_array_equal(model.predict_proba(q), expected[1])
    assert calls == direct


@pytest.mark.parametrize("threshold", [None, .5])
@pytest.mark.parametrize("hook", ["comparison", "transform", "restore"])
def test_distant_custom_scaler_keeps_native_decision_across_methods(hook, threshold):
    events = []

    class Mode(str):
        def __eq__(self, other):
            events.append("compare")
            return super().__eq__(other)

        __hash__ = str.__hash__

    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    model.decision_threshold_ = threshold
    model.positive_class_index_ = 1
    scaler = model.classifier_.named_steps["scale"]
    q = 2.**80 * np.eye(2)

    def transform(*args):
        events.append("transform")
        if hook == "restore":
            del scaler.transform
        return StandardScaler.transform(scaler, *args)

    def run(method, argument):
        if hook == "comparison":
            scaler.set_output(transform=Mode("default"))
        else:
            scaler.transform = transform
        events.clear()
        result = method(argument)
        return result, events.copy()

    scores, expected = run(model.classifier_.predict_proba, model.transform(q))
    labels = model.classes_[(scores[:, 1] > .5).astype(int)]
    assert expected
    for method, value in [(model.predict, labels), (model.predict_proba, scores)]:
        result, calls = run(method, q)
        assert calls == expected
        np.testing.assert_array_equal(result, value)
    (joint_labels, joint_scores), calls = run(model.predict_with_probabilities, q)
    assert calls == expected
    np.testing.assert_array_equal(joint_labels, labels)
    np.testing.assert_array_equal(joint_scores, scores)


@pytest.mark.parametrize("hook", ["fitted", "unfit", "error", "tags"])
def test_distant_scaler_keeps_terminal_fit_checks(hook):
    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    head = model.classifier_.named_steps["knn"]
    events = []

    def fitted():
        events.append(hook)
        if hook == "error":
            raise ValueError("terminal fit check")
        return hook == "fitted"

    def tags():
        events.append(hook)
        return KNeighborsClassifier.__sklearn_tags__(head)

    if hook == "tags":
        head.__sklearn_tags__ = tags
    else:
        head.__sklearn_is_fitted__ = fitted
    q = 2.**80 * np.eye(2)

    def observe(method, argument):
        events.clear()
        try:
            result = method(argument).tolist()
        except ValueError as error:
            result = type(error), str(error)
        return result, events.copy()

    expected = observe(model.classifier_.predict_proba, model.transform(q))
    assert expected[1]
    assert observe(model.predict_proba, q) == expected


@pytest.mark.parametrize("offset", [0., 2.**48])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_distant_rescreen_excludes_an_outlier_then_uses_the_remaining_box(offset, dtype):
    from supervised_nmf import _neighbors

    x = np.column_stack((np.ones(256), np.arange(256) + offset)).astype(dtype)
    x[-1, 0] = 0.
    y = np.arange(len(x)) % 2
    q = np.array([[2.**80, offset]], dtype=dtype)
    head = KNeighborsClassifier(n_neighbors=3, weights=None, n_jobs=1).fit(x, y)
    with patch.object(_neighbors, "_integer_coordinates", side_effect=AssertionError):
        labels, scores = wrapper(head).predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_array_equal(scores, [[2/3, 1/3]])


def test_distant_group_boundary_ties_retain_training_order():
    from supervised_nmf import _neighbors

    x = np.column_stack((np.eye(4)[np.arange(256) % 4], np.arange(256)))
    y = np.arange(len(x)) % 4
    # The four leading coordinates make equal contributions. Points
    # 0 and 3 tie for the last place. Point 0 has the lower input index.
    q = np.array([[2.**80]*4 + [1.5]])
    head = KNeighborsClassifier(n_neighbors=3, n_jobs=1).fit(x, y)
    with patch.object(_neighbors, "_integer_coordinates", wraps=_neighbors._integer_coordinates) as convert:
        labels, scores = wrapper(head).predict_with_probabilities(q)
    assert convert.call_count <= 13
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_array_equal(scores, [[1/3, 1/3, 1/3, 0.]])


@pytest.mark.parametrize("hook", ["fitted", "unfit", "second", "slice", "transform", "init"])
def test_distant_probability_preserves_pipeline_class_hooks(hook, monkeypatch):
    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    q = 2.**80 * np.eye(2)
    coords = model.transform(q)
    calls = []

    def check(scaler):
        calls.append(scaler)
        if hook == "second" and len(calls) > 1:
            raise ValueError("unexpected extra fitted check")
        return hook != "unfit"

    def forbidden(*args, **kwargs):
        raise AssertionError("probability prediction introduced a pipeline slice")

    if hook in ("slice", "transform", "init"):
        name = {"slice": "__getitem__", "transform": "transform", "init": "__init__"}[hook]
        monkeypatch.setattr(Pipeline, name, forbidden)
    else:
        monkeypatch.setattr(StandardScaler, "__sklearn_is_fitted__", check, raising=False)

    def observe(method, argument):
        calls.clear()
        try:
            result = method(argument).tolist()
        except ValueError as error:
            result = type(error), str(error)
        return result, calls.copy()

    expected = observe(model.classifier_.predict_proba, coords)
    assert observe(model.predict_proba, q) == expected


@pytest.mark.parametrize("algorithm", ["brute", "kd_tree", "ball_tree"])
@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_custom_metric_comparisons_keep_native_tag_checks(algorithm, normalization):
    events = []

    class Metric(str):
        def __eq__(self, other):
            if isinstance(other, str) and str.__eq__(other, "nan_euclidean"):
                events.append(other)
            return super().__eq__(other)

        __hash__ = str.__hash__

    x = np.array([[0., 0.], [1., 2.]])
    q = np.array([[2.**80, 0.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=1)
    pipe = head
    if normalization == "sd":
        pipe = Pipeline([("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                         ("knn", head)])
    model = wrapper(pipe.fit(x, [0, 1]))
    head.set_params(metric=Metric("euclidean"))
    events.clear()
    expected = pipe.predict_proba(q)
    calls = events.copy()
    events.clear()
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    assert events == calls
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(labels, expected.argmax(axis=1))


@pytest.mark.parametrize("hook", ["tags", "third", "compare", "validation"])
def test_distant_probabilities_preserve_inherited_scaler_hooks(hook, monkeypatch):
    from sklearn.base import TransformerMixin
    from sklearn.utils import validation

    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    q = 2.**80 * np.eye(2)
    coords = model.transform(q)
    calls = []
    original_tags = TransformerMixin.__sklearn_tags__
    original_check = validation.get_tags

    def tags(estimator):
        if type(estimator) is StandardScaler:
            calls.append("tags")
            if hook == "third" and len(calls) == 3:
                raise RuntimeError("third scaler check")
        return original_tags(estimator)

    def compare(estimator, other):
        calls.append("compare")
        return object.__ne__(estimator, other)

    def get_tags(estimator):
        if type(estimator) is StandardScaler:
            calls.append("validation")
        return original_check(estimator)

    if hook == "validation":
        monkeypatch.setattr(validation, "get_tags", get_tags)
    elif hook == "compare":
        monkeypatch.setattr(TransformerMixin, "__ne__", compare)
    else:
        monkeypatch.setattr(TransformerMixin, "__sklearn_tags__", tags)

    def observe(method, argument):
        calls.clear()
        try:
            result = method(argument).tolist()
        except RuntimeError as error:
            result = str(error)
        return result, calls.copy()

    expected = observe(model.classifier_.predict_proba, coords)
    assert observe(model.predict_proba, q) == expected


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("option", ["count", "exponent", "metric"])
def test_distant_knn_delegates_custom_parameters(option, scaled, monkeypatch):
    events = []

    class Count(int):
        def __ne__(self, other):
            if self is other:
                raise AssertionError("unexpected count comparison")
            return super().__ne__(other)

    class Exponent(float):
        def __eq__(self, other):
            events.append("p")
            return super().__eq__(other)

        __hash__ = float.__hash__

    def metric(_head):
        events.append("metric")
        return "manhattan"

    x = np.array([[0., 0.], [1., 2.]])
    q = np.array([[256., 0.], [2.**80, 0.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree" if option == "exponent" else "brute", n_jobs=1)
    classifier = head
    if scaled:
        classifier = Pipeline([("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                               ("knn", head)])
    model = wrapper(classifier.fit(x, [0, 1]))
    if option == "metric":
        monkeypatch.setattr(KNeighborsClassifier, "metric", property(metric), raising=False)
    elif option == "count":
        head.n_neighbors = Count(1)
    else:
        head.p = Exponent(2)
    expected = classifier.predict_proba(q)
    calls = events.copy()
    events.clear()
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    assert events == calls
    np.testing.assert_array_equal(model.predict(q), classifier.predict(q))
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, classifier.predict(q))
    np.testing.assert_array_equal(scores, expected)


def test_stock_integer_counts_keep_distant_correction():
    from enum import IntEnum

    class Size(IntEnum):
        ONE = 1

    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1).fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = wrapper(head)
    q = np.array([[2.**80, 0.]])
    for count in (1, np.int64(1), np.uint64(1), Size.ONE):
        head.n_neighbors = count
        np.testing.assert_array_equal(model.predict(q), [1])
        np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.]])


@pytest.mark.parametrize("scaled", [False, True])
def test_distant_weights_property_with_private_storage_preserves_live_metric(monkeypatch, scaled):
    events = []

    def weights(head):
        events.append("read")
        return head._weights

    def assign(head, value):
        head._weights = value

    monkeypatch.setattr(KNeighborsClassifier, "weights", property(weights, assign), raising=False)
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    classifier = head
    if scaled:
        classifier = Pipeline([("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                               ("knn", head)])
    model = wrapper(classifier.fit(np.array([[0., 0.], [1., 2.]]), [0, 1]))
    head.set_params(metric="manhattan")
    assert "weights" not in vars(head)
    q = np.array([[256., 0.], [2.**80, 0.]])
    events.clear()
    expected = classifier.predict_proba(q)
    calls = events.copy()
    events.clear()
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    assert events == calls
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(labels, expected.argmax(axis=1))


@pytest.mark.parametrize("field", ["mean_", "scale_"])
@pytest.mark.parametrize("storage", ["subclass", "mapped", "lookup", "finalize", "setter"])
def test_distant_custom_scaler_array_keeps_native_decisions(field, storage, tmp_path, monkeypatch):
    calls = []

    def cast(*args, **kwargs):
        calls.append(field)
        return raw.astype(*args, **kwargs)

    class CustomArray(np.ndarray):
        def astype(self, *args, **kwargs):
            return cast(*args, **kwargs)

    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    scaler = model.classifier_.named_steps["scale"]
    scaler.set_params(with_mean=True)
    raw = getattr(scaler, field)
    if storage != "subclass":
        value = np.memmap(tmp_path / "parameter", dtype=raw.dtype, shape=raw.shape, mode="w+")
        value[:] = raw
        if storage == "setter":
            def assign(array, name, data):
                calls.append(name)
                np.ndarray.__setattr__(array, name, data)

            monkeypatch.setattr(np.memmap, "__setattr__", assign)
        elif storage == "finalize":
            finalize = np.memmap.__array_finalize__

            def on_copy(array, source):
                if source is value:
                    calls.append(field)
                return finalize(array, source)

            monkeypatch.setattr(np.memmap, "__array_finalize__", on_copy)
        elif storage == "lookup":
            def lookup(array, name):
                if array is value and name == "astype":
                    return cast
                return np.ndarray.__getattribute__(array, name)

            monkeypatch.setattr(np.memmap, "__getattribute__", lookup)
        else:
            value.astype = cast
    else:
        value = raw.view(CustomArray)
    setattr(scaler, field, value)
    q = 2.**80 * np.eye(2)
    scores = model.classifier_.predict_proba(model.transform(q))
    labels = model.classes_[scores.argmax(axis=1)]
    expected = calls.copy()
    for method, reference in [(model.predict, labels), (model.predict_proba, scores),
                              (model.predict_with_probabilities, (labels, scores))]:
        calls.clear()
        result = method(q)
        assert calls == expected
        if isinstance(reference, tuple):
            for actual, target in zip(result, reference):
                np.testing.assert_array_equal(actual, target)
        else:
            np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("exponent", [0, 80])
def test_distant_screen_never_compares_scaler_array_types(exponent):
    class ArrayType(type):
        def __eq__(self, other):
            raise AssertionError("unexpected array type comparison")

        __hash__ = type.__hash__

    class Scale(np.ndarray, metaclass=ArrayType):
        def astype(self, *args, **kwargs):
            return np.asarray(self).astype(*args, **kwargs)

    model = NMFClassifier(n_components=2, screening="none", n_neighbors=1,
                          knn_normalization="sd", random_state=0)
    model.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    scaler = model.classifier_.named_steps["scale"]
    scaler.scale_ = scaler.scale_.view(Scale)
    q = 2.**exponent * np.eye(2)
    scores = model.classifier_.predict_proba(model.transform(q))
    labels = model.classes_[scores.argmax(axis=1)]
    np.testing.assert_array_equal(model.predict(q), labels)
    np.testing.assert_array_equal(model.predict_proba(q), scores)
    predicted, probabilities = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(predicted, labels)
    np.testing.assert_array_equal(probabilities, scores)


@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("scaled", [False, True])
def test_distant_direct_tree_respects_its_actual_geometry(algorithm, metric, scaled):
    from sklearn.neighbors import BallTree, KDTree

    tree_cls = KDTree if algorithm == "kd_tree" else BallTree
    tree = tree_cls(np.array([[0., 0.], [1., 2.]]), metric=metric)
    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=1, metric="euclidean")
    head.fit(tree, np.array([0, 1]))
    classifier = head
    if scaled:
        scaler = StandardScaler(with_mean=False).set_output(transform="default")
        scaler.fit(np.array([[0., 0.], [2., 2.]]))
        classifier = Pipeline([("scale", scaler), ("knn", head)])
    model = wrapper(classifier)
    q = np.array([[256., 0.], [2.**80, 0.]])
    expected = [1, 1] if metric == "euclidean" else classifier.predict(q)
    scores = np.eye(2)[expected]
    np.testing.assert_array_equal(model.predict(q), expected)
    np.testing.assert_array_equal(model.predict_proba(q), scores)
    labels, probabilities = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(probabilities, scores)


@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
def test_distant_tree_respects_dynamic_query_lookup(algorithm, monkeypatch):
    from sklearn.neighbors import BallTree, KDTree

    tree_cls = KDTree if algorithm == "kd_tree" else BallTree
    x = np.array([[0., 0.], [1., 2.]])
    other = tree_cls(x, metric="manhattan")
    model = wrapper(KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=1).fit(x, [0, 1]))
    tree = model.classifier_._tree

    def lookup(obj, name):
        if obj is tree:
            if name == "__dict__":
                raise AssertionError("unexpected tree inspection")
            if name == "query":
                return other.query
        return object.__getattribute__(obj, name)

    monkeypatch.setattr(tree_cls, "__getattribute__", lookup)
    q = np.array([[256., 0.]])
    np.testing.assert_array_equal(model.predict(q), [0])
    np.testing.assert_array_equal(model.predict_proba(q), [[1., 0.]])
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, [0])
    np.testing.assert_array_equal(scores, [[1., 0.]])


def test_distant_query_avoids_mapped_training_ufunc(tmp_path, monkeypatch):
    x = np.array([[0., 0.], [1., 2.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1).fit(x, [0, 1])
    model = wrapper(head)
    train = np.memmap(tmp_path / "train", dtype=x.dtype, shape=x.shape, mode="w+")
    train[:] = x
    head._fit_X = train

    def ufunc(self, function, method, *args, **kwargs):
        if self is train and function is np.isfinite:
            raise AssertionError("extra finiteness check on memory map")
        return getattr(function, method)(*map(np.asarray, args), **kwargs)

    monkeypatch.setattr(np.memmap, "__array_ufunc__", ufunc)
    q = np.array([[2.**80, 0.]])
    np.testing.assert_array_equal(model.predict(q), head.predict(q))
    np.testing.assert_array_equal(model.predict_proba(q), head.predict_proba(q))


@pytest.mark.parametrize("key", ["_y", "classes_", "_fit_X"])
def test_distant_preserves_mapped_label_and_length_methods(monkeypatch, tmp_path, key):
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1)
    head.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = wrapper(head)
    original = getattr(head, key)
    mapped = np.memmap(tmp_path / "storage", mode="w+", dtype=original.dtype, shape=original.shape)
    mapped[:] = original
    setattr(head, key, mapped)
    if key == "_fit_X":
        def length(array):
            if array is mapped:
                raise AssertionError("unexpected training length check")
            return np.ndarray.__len__(array)

        monkeypatch.setattr(np.memmap, "__len__", length)
    elif key == "_y":
        mapped.reshape = original[::-1].reshape
    else:
        mapped.take = original[::-1].take
    q = np.array([[256., 0.], [2.**80, 0.]])
    np.testing.assert_array_equal(model.predict(q), head.predict(q))
    np.testing.assert_array_equal(model.predict_proba(q), head.predict_proba(q))


def test_distant_preserves_tree_replaced_during_count_comparison():
    from sklearn.neighbors import KDTree

    x = np.array([[0., 0.], [1., 2.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1).fit(x, [0, 1])
    model = wrapper(head)
    original = head._tree
    other = KDTree(x, metric="manhattan")

    class Count(int):
        def __lt__(self, value):
            head._tree = other
            return int.__lt__(self, value)

    head.n_samples_fit_ = Count(2)
    q = np.array([[256., 0.]])
    for method, expected in [(model.predict, [0]), (model.predict_proba, [[1., 0.]])]:
        head._tree = original
        np.testing.assert_array_equal(method(q), expected)
        assert head._tree is other


def test_distant_tree_ignores_state_override_captured_at_import(monkeypatch):
    from supervised_nmf import _neighbors

    x = np.array([[0., 0.], [1., 2.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1).fit(x, [0, 1])
    model = wrapper(head)
    owner, query, _ = _neighbors._FULL_MEMBERSHIP_TREES["kd_tree"]

    def unexpected(tree):
        raise AssertionError("called an unverified tree override")

    monkeypatch.setitem(_neighbors._FULL_MEMBERSHIP_TREES, "kd_tree", (owner, query, unexpected))
    np.testing.assert_array_equal(model.predict(np.array([[2.**80, 0.]])), [1])


@pytest.mark.parametrize("power", [0, 80])
def test_distant_sd_check_skips_custom_storage_keys(power):
    class Key(str):
        def __eq__(self, other):
            raise AssertionError("an explicit tree query does not inspect training coordinates")

        __hash__ = str.__hash__

    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1, algorithm="kd_tree")
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    classifier = Pipeline([("scale", scaler), ("knn", head)])
    classifier.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = wrapper(classifier)
    state = vars(head)
    state[Key("_fit_X")] = state.pop("_fit_X")
    q = np.array([[2.**power, 0.]])
    expected = classifier.predict_proba(q)
    labels = classifier.predict(q)
    np.testing.assert_array_equal(model.predict(q), labels)
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    predicted, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(predicted, labels)
    np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
def test_distant_screen_skips_custom_tree_keys(algorithm):
    calls = []

    class Key(str):
        def __eq__(self, other):
            calls.append(other)
            if len(calls) > 1:
                raise AssertionError("unexpected second lookup")
            return super().__eq__(other)

        __hash__ = str.__hash__

    x = np.array([[0., 0.], [1., 2.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=1).fit(x, [0, 1])
    model = wrapper(head)
    tree = head._tree
    vars(tree)[Key("query")] = tree.query
    q = np.array([[2.**80, 0.]])
    for native, method in [(head.predict, model.predict), (head.predict_proba, model.predict_proba)]:
        calls.clear()
        expected = native(q)
        count = len(calls)
        calls.clear()
        np.testing.assert_array_equal(method(q), expected)
        assert len(calls) == count


@pytest.mark.parametrize("scaled", [False, True])
def test_correction_does_not_add_dynamic_classifier_lookups(scaled):
    class Dynamic(NMFClassifier):
        def __getattribute__(self, name):
            if name == "classifier_":
                reads.append(sys._getframe(1).f_code.co_name)
            return super().__getattribute__(name)

    reads = []
    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1)
    classifier = head
    if scaled:
        scaler = StandardScaler(with_mean=False).set_output(transform="default")
        classifier = Pipeline([("scale", scaler), ("knn", head)])
    classifier.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = Dynamic()
    model.classifier_ = classifier
    model.classes_ = head.classes_
    model.transform = lambda q: q
    model.decision_threshold_ = None
    model.positive_class_index_ = 1
    q = np.array([[2.**80, 0.]])
    expected = classifier.predict(q)
    probabilities = classifier.predict_proba(q)
    reads.clear()
    np.testing.assert_array_equal(model.predict(q), expected)
    assert reads and "_predict_labels" not in reads
    np.testing.assert_array_equal(model.predict_proba(q), probabilities)
    labels, scores = model.predict_with_probabilities(q)
    assert "predict_with_probabilities" not in reads
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(scores, probabilities)


def test_default_sd_output_manager_retains_its_native_decision(monkeypatch):
    from sklearn.utils import _set_output

    manager = type(_set_output.ADAPTERS_MANAGER)
    getter = manager.supported_outputs.fget
    calls = []

    def supported(self):
        calls.append("outputs")
        return getter(self)

    head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", n_jobs=1)
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    classifier = Pipeline([("scale", scaler), ("knn", head)])
    classifier.fit(np.array([[0., 0.], [1., 2.]]), [0, 1])
    model = wrapper(classifier)
    monkeypatch.setattr(manager, "supported_outputs", property(supported))
    q = np.array([[2.**80, 0.]])
    expected = classifier.predict_proba(q)
    count = len(calls)
    assert count
    calls.clear()
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    assert len(calls) == count
    np.testing.assert_array_equal(model.predict(q), expected.argmax(axis=1))
    labels, scores = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(labels, expected.argmax(axis=1))
    np.testing.assert_array_equal(scores, expected)


@pytest.mark.parametrize("weights", ["uniform", None])
def test_distant_full_uniform_vote_skips_ranking(monkeypatch, weights):
    from supervised_nmf import _neighbors

    def unexpected(*args, **kwargs):
        raise AssertionError("all training points have the same vote for every query")

    x = np.arange(5., dtype=float)[:, None]
    head = KNeighborsClassifier(n_neighbors=len(x), weights=weights, n_jobs=1)
    model = wrapper(head.fit(x, ["c", "b", "a", "b", "c"]))
    q = np.array([[2.**80], [1.], [2.**82]])
    labels = np.array(["b"] * len(q))
    scores = np.tile([.2, .4, .4], (len(q), 1))
    monkeypatch.setattr(_neighbors, "_distant_votes", unexpected)
    np.testing.assert_array_equal(model.predict(q), labels)
    np.testing.assert_array_equal(model.predict_proba(q), scores)
    predicted, probabilities = model.predict_with_probabilities(q)
    np.testing.assert_array_equal(predicted, labels)
    np.testing.assert_array_equal(probabilities, scores)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="worker preflight applies to global warning filters")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
@pytest.mark.parametrize("value", [192., 2.**80])
def test_distant_pipeline_checks_workers_before_inplace_scale(compiled, algorithm, value):
    from sklearn import config_context

    from supervised_nmf import ConcurrentOperationError

    head = KNeighborsClassifier(n_neighbors=1, algorithm=algorithm, n_jobs=2)
    scaler = StandardScaler(with_mean=False, copy=False).set_output(transform="default")
    classifier = Pipeline([("scale", scaler), ("knn", head)])
    classifier.fit(np.tile(np.eye(2), (2, 1)), [0, 1, 0, 1])
    model = wrapper(classifier)
    head._snmf_knn_n_jobs = model.knn_n_jobs_ = 2
    q = np.array([[value, 0.]])
    with config_context(enable_cython_pairwise_dist=compiled):
        with pytest.raises(ConcurrentOperationError):
            model.predict_proba(q)
    np.testing.assert_array_equal(q, [[value, 0.]])


@pytest.mark.parametrize("order", ["C", "F", "reverse"])
@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_distant_sparse_extrema_match_full_scan(kind, order):
    from supervised_nmf._neighbors import _distant_rows

    x = np.zeros((4099, 10), dtype=kind, order="F" if order == "F" else "C")
    if order == "reverse":
        x = x[::-1]
    x[1500, 0], x[-2, 1], x[-1, 2] = -2., 4., 1.
    x[100:500, 3], x[200, 4] = 8., 2.**-40
    peaks = np.abs(x).max(axis=0)
    peaks[peaks == 0] = peaks.max()
    boundary = peaks * 256.
    q = np.vstack((np.nextafter(boundary, kind(0)), np.diag(boundary), -np.diag(boundary)))
    np.testing.assert_array_equal(_distant_rows(x, q), np.arange(1, len(q)))
    assert _distant_rows(x, q[:1]) is None
    x[1500, 0] = 1.
    np.testing.assert_array_equal(_distant_rows(x, q[:1]), [0])


def test_distant_sampled_peak_avoids_overflow_warning():
    from supervised_nmf._neighbors import _distant_rows

    x = np.zeros((4096, 2))
    x[-2, 1] = 1.e308
    with np.errstate(over="raise"):
        assert _distant_rows(x, np.array([[0., 1.]])) is None


@pytest.mark.parametrize("sd", [False, True])
def test_distant_periodic_rows_skip_full_scan_until_needed(monkeypatch, sd):
    from supervised_nmf import _knn_execution, _neighbors

    # The ordinary reverse stride of 65 visits only columns 5 and 0.
    x = np.eye(10)[np.arange(4096) % 10]
    y = (x[:, 9] > 0).astype(int)
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1, algorithm="kd_tree")
    classifier = head
    if sd:
        scale = StandardScaler(with_mean=False).set_output(transform="default")
        classifier = Pipeline([("scale", scale), ("knn", head)])
    model = wrapper(classifier.fit(x, y))
    q = np.eye(10)[[9]]
    full = Mock(wraps=_knn_execution._column_extreme)
    monkeypatch.setattr(_knn_execution, "_column_extreme", full)
    monkeypatch.setattr(_neighbors, "_column_extreme", full)
    np.testing.assert_array_equal(model.predict(q), [1])
    np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.]])
    full.assert_not_called()
    labels, scores = model.predict_with_probabilities(np.vstack([q, q * 2.**80]))
    np.testing.assert_array_equal(labels, [1, 1])
    np.testing.assert_array_equal(scores, [[0., 1.], [0., 1.]])
    assert full.called


def test_distant_field_lookup_uses_live_class_declarations(monkeypatch):
    from supervised_nmf._knn_execution import _stored, _UNKNOWN

    scaler = StandardScaler(with_mean=False)
    assert _stored(scaler, "with_mean") is False
    getter = Mock(side_effect=AssertionError("called a custom descriptor"))
    with monkeypatch.context() as context:
        context.setattr(StandardScaler, "with_mean", property(getter), raising=False)
        assert _stored(scaler, "with_mean") is _UNKNOWN
    getter.assert_not_called()
    assert _stored(scaler, "with_mean") is False


@pytest.mark.parametrize("operation", ["predict", "predict_proba", "predict_with_probabilities"])
@pytest.mark.parametrize("position", [4, 1500, 4094])
def test_inplace_scaling_cannot_exclude_using_an_overwritten_peak(operation, position):
    x = np.zeros((4096, 2))
    x[position - 1, 1] = x[position, 0] = 2.**80
    y = np.zeros(len(x), dtype=int)
    y[position] = 1
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1).fit(x, y)
    scaler = StandardScaler(with_mean=False, copy=False).set_output(transform="default")
    scaler.fit(np.array([[0., 0.], [2., 2.**81]]))
    model = wrapper(Pipeline([("scale", scaler), ("knn", head)]))
    # Scaling the second coordinate overwrites the peak in the first
    # training column. Only the post-transform geometry is authoritative.
    j = position * 2
    q = head._fit_X.ravel()[j - 1:j + 1].reshape(1, 2)
    result = getattr(model, operation)(q)
    np.testing.assert_array_equal(q, [[2.**80, 1.]])
    if operation != "predict_proba":
        np.testing.assert_array_equal(result if operation == "predict" else result[0], [1])
    if operation != "predict":
        np.testing.assert_array_equal(result if operation == "predict_proba" else result[1], [[0., 1.]])


def test_inplace_scaling_rechecks_columns_sharing_the_same_element():
    x = np.zeros((4096, 2))
    x[:, 1] = 2.**80
    x[-2, 0] = 1.
    y = np.zeros(len(x), dtype=int)
    y[-2] = 1
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1).fit(x, y)
    scaler = StandardScaler(with_mean=False, copy=False).set_output(transform="default")
    scaler.fit(np.array([[0., 0.], [2., 2.**-79]]))
    model = wrapper(Pipeline([("scale", scaler), ("knn", head)]))
    q = np.ndarray((1, 2), dtype=float, buffer=np.ones(2), strides=(8, 0))
    np.testing.assert_array_equal(model.predict(q), [1])


@pytest.mark.parametrize("width", [2, 5, 10])
def test_sd_rounding_margin_uses_scaled_sample(monkeypatch, width):
    from supervised_nmf import _knn_execution, _neighbors

    # At width 5 the prefix covers the query but stride 65 misses it.
    # At width 10 the tail covers a column missed by both earlier probes.
    x = np.eye(width)[np.arange(4096) % width]
    y = (x[:, -1] > 0).astype(int)
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    model = wrapper(Pipeline([("scale", scaler), ("knn", head)]).fit(x, y))

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("The scaled sample already covers the query.")

    for module in (_knn_execution, _neighbors):
        monkeypatch.setattr(module, "_column_extreme", unexpected_scan)
    np.testing.assert_array_equal(model.predict_proba(192. * np.eye(width)[[-1]]), [[0., 1.]])


@pytest.mark.parametrize("n", [64, 4096])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_sd_interior_peak_reuses_first_scan(monkeypatch, n, sign):
    from supervised_nmf import _knn_execution, _neighbors

    x = np.zeros((n, 2))
    x[n // 2, 0] = sign
    x[:, 1] = 1.
    y = (x[:, 0] != 0).astype(int)
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    model = wrapper(Pipeline([("scale", scaler), ("knn", head)]).fit(x, y))

    def unexpected_check(*args, **kwargs):
        raise AssertionError("An ordinary scaled query should use the native head.")

    monkeypatch.setattr(_neighbors, "_distant_rows", unexpected_check)
    for factor in (128., 192., 255., 255.99):
        q = np.array([[factor * sign, 0.]])
        assert not _knn_execution._possible_distant_sd(scaler, head, q)
        np.testing.assert_array_equal(model.predict_proba(q), [[0., 1.]])
    for factor in (np.nextafter(256., 0.), 256., np.nextafter(256., np.inf)):
        assert _knn_execution._possible_distant_sd(scaler, head, np.array([[factor * sign, 0.]]))


def test_sd_tiny_products_retain_rounding_margin():
    from supervised_nmf._knn_execution import _needs_scaled_check

    tiny = np.finfo(float).tiny
    for product, scale in [(tiny / 2., 1.), (tiny, 2.)]:
        assert _needs_scaled_check(np.array([192. * product]), np.array([product]), np.array([scale]))


@pytest.mark.parametrize("n", [64, 127, 128])
def test_sd_empty_feature_uses_complete_peak_before_qualification(n):
    from supervised_nmf._knn_execution import _possible_distant_sd

    x = np.zeros((n, 2))
    y = np.arange(n) % 2
    x[:, 1] = y
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1)
    Pipeline([("scale", scaler), ("knn", head)]).fit(x, y)
    q = np.array([[.75, 0.]])
    assert not _possible_distant_sd(scaler, head, q)
    limit = 256. * head._fit_X[:, 1].max() * scaler.scale_[0]
    assert _possible_distant_sd(scaler, head, np.array([[limit, 0.]]))
    # A tiny nonzero column uses its own peak even when a sample misses it.
    head._fit_X[17, 0] = 2.**-40
    assert _possible_distant_sd(scaler, head, q)


@pytest.mark.parametrize("n", [64, 127, 128])
def test_sd_empty_fit_keeps_nonzero_queries(n):
    from supervised_nmf._knn_execution import _possible_distant_sd

    x = np.zeros((n, 2))
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1)
    Pipeline([("scale", scaler), ("knn", head)]).fit(x, np.arange(n) % 2)
    assert not _possible_distant_sd(scaler, head, np.zeros((1, 2)))
    assert _possible_distant_sd(scaler, head, np.array([[0., .75]]))


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("n", [64, 4096])
def test_lower_precision_sd_checks_scale_and_division_rounding(dtype, n):
    from supervised_nmf._knn_execution import _possible_distant_sd

    x = np.zeros((n, 2), dtype=dtype)
    x[:, 1] = np.arange(n) % 2
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1)
    Pipeline([("scale", scaler), ("knn", head)]).fit(x, np.arange(n) % 2)
    assert not _possible_distant_sd(scaler, head, np.array([[.75, 0.]], dtype=dtype))
    head._fit_X[17, 0] = 1.
    scaler.scale_[0] = 1. + float(np.finfo(dtype).eps) / 4
    assert not _possible_distant_sd(scaler, head, np.array([[192., 0.]], dtype=dtype))
    q = np.array([[256., 0.]], dtype=dtype)
    assert scaler.transform(q)[0, 0] == 256.
    assert _possible_distant_sd(scaler, head, q)
    scaler.scale_[0] = float(np.finfo(dtype).tiny) / 2
    assert _possible_distant_sd(scaler, head, np.array([[1., 0.]], dtype=dtype))


@pytest.mark.parametrize("peak", [-2, 700])
def test_sd_float32_rechecks_unsampled_peak(monkeypatch, peak):
    from supervised_nmf import _knn_execution

    x = np.full((4096, 2), 1.e-6, dtype=np.float32)
    x[peak, 0] = x[peak - 1, 1] = 1.
    scaler = StandardScaler(with_mean=False).set_output(transform="default")
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1, algorithm="kd_tree")
    Pipeline([("scale", scaler), ("knn", head)]).fit(x, np.arange(len(x)) % 2)

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("The tail sample contains the peak.")

    if peak == -2:
        monkeypatch.setattr(_knn_execution, "_column_extreme", unexpected_scan)
    for q in (x[[peak]], np.array([[192., 0.]], dtype=np.float32)):
        assert not _knn_execution._possible_distant_sd(scaler, head, q)
