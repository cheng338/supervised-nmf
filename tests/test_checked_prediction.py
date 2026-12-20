"""Checked KNN public calls against a full, independent stored-coordinate vote."""

from collections import Counter
from fractions import Fraction
from math import isqrt
import pickle

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier


@pytest.fixture(scope="module", autouse=True)
def serial():
    with threadpool_limits(limits=1):
        yield


def _ranking(model, query):
    """Compute exact squared distances to every row, breaking ties by row number."""
    train = model.training_coordinates_
    points = model.transform(query)
    head = model.classifier_
    if model.knn_normalization_ == "sd":
        scaler, head = head.steps[0][1], head.steps[1][1]
        train, points = scaler.transform(train), scaler.transform(points)
    np.testing.assert_array_equal(head._fit_X, train)
    rows = [tuple(map(Fraction, row)) for row in train.tolist()]
    rankings = []
    for point in points.tolist():
        target = tuple(map(Fraction, point))
        rankings.append(sorted(
            (sum((a - b) ** 2 for a, b in zip(row, target, strict=True)), i)
            for i, row in enumerate(rows)
        ))
    return rankings


def _vote(neighbors, codes, weights):
    """Prove both rounded probabilities and the winner for these fixtures."""
    if weights != "distance" or neighbors[0][0] == 0:
        votes = [codes[i] for d, i in neighbors if weights != "distance" or d == 0]
        counts = [votes.count(c) for c in (0, 1)]
        return int(counts[1] > counts[0]), [n / len(votes) for n in counts]

    groups = [Counter(d for d, i in neighbors if codes[i] == c) for c in (0, 1)]
    if groups[0] == groups[1]:
        return 0, [.5, .5]
    # Enclose each inverse distance relative to the largest weight in units
    # of 2**-160. All subsequent operations up to binary64 conversion are exact.
    low, high = [0, 0], [0, 0]
    for c, group in enumerate(groups):
        for d, count in group.items():
            square = (neighbors[0][0] / d) * (1 << 320)
            floor = isqrt(square.numerator // square.denominator)
            low[c] += count * floor
            high[c] += count * (floor + (floor**2 < square))
    assert low[1] > high[0] or low[0] > high[1]
    lower = [float(Fraction(low[c], low[c] + high[1-c])) for c in (0, 1)]
    upper = [float(Fraction(high[c], high[c] + low[1-c])) for c in (0, 1)]
    assert lower == upper
    return int(low[1] > high[0]), lower


def _reference(model, y, query):
    classes, codes = np.unique(y, return_inverse=True)
    np.testing.assert_array_equal(model.classes_, classes)
    votes = [_vote(row[:model.n_neighbors], codes, model.weights)
             for row in _ranking(model, query)]
    labels, probabilities = zip(*votes, strict=True)
    return classes[list(labels)], np.asarray(probabilities)


def _check_predictions(model, query, labels, scores):
    np.testing.assert_array_equal(model.predict(query), labels)
    np.testing.assert_array_equal(model.predict_proba(query), scores)
    joint_labels, joint_scores = model.predict_with_probabilities(query)
    np.testing.assert_array_equal(joint_labels, labels)
    np.testing.assert_array_equal(joint_scores, scores)
    assert model.score(query, labels) == 1


def _original_data():
    # Original rank-16 in-range failure, including the non-endpoint query.
    x = np.zeros((256, 16))
    x[:, -1] = 2.**30
    x[np.arange(14), np.arange(1, 15)] = 1
    x[146:151, 0] = np.arange(1, 6)
    y = np.zeros(len(x), dtype=int)
    y[146:151] = 1
    q = x[[150, 150]]
    q[1, 0] += .25
    return x, y, q


@pytest.mark.parametrize("normalization", ["none", "sd"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_positive_gap_public_prediction(weights, normalization):
    x, y, q = _original_data()
    model = NMFClassifier(16, n_neighbors=5, screening="none", weights=weights,
                          knn_normalization=normalization, knn_policy="checked").fit(x, y)
    rankings = _ranking(model, q)
    for row in rankings:
        assert [i for d, i in row[:5]] == [150, 149, 148, 147, 146]
        assert row[5][0] > row[4][0]
    if normalization == "none":
        assert [d for d, i in rankings[0][:6]] == [0, 1, 4, 9, 16, 25]
        assert [r[5][0] - r[4][0] for r in rankings] == [9, 9.5]
    labels, scores = _reference(model, y, q)
    np.testing.assert_array_equal(scores, [[0, 1], [0, 1]])
    for compiled in (False, True):
        with config_context(enable_cython_pairwise_dist=compiled):
            for rows in ([0], [1], [0, 1]):
                _check_predictions(model, q[rows], labels[rows], scores[rows])


def _symmetric_data():
    x = np.tile(np.eye(2), (2, 1))
    y = np.array(["amber", "blue"] * 2)
    b = 2.**30
    q = np.array([[b, b + 1], [b + 1, b], [.5, .5], [.3, .8]])
    return x, y, q


def _weighted_model(**options):
    x, y, _ = _symmetric_data()
    return NMFClassifier(2, n_neighbors=4, screening="none", weights="distance",
                         knn_policy="checked", **options).fit(x, y)


@pytest.mark.parametrize("positive", ["amber", "blue"])
def test_strict_winner_and_thresholds_on_rounded_scores(positive):
    _, y, q = _symmetric_data()
    model = _weighted_model(positive_label=positive)
    labels, scores = _reference(model, y, q)
    np.testing.assert_array_equal(scores[:3], np.full((3, 2), .5))
    np.testing.assert_array_equal(labels[:3], ["blue", "amber", "amber"])
    _check_predictions(model, q, labels, scores)
    j = int(positive == "blue")
    for value in (.5, scores[3, j]):
        for threshold in (np.nextafter(value, 0.), value, np.nextafter(value, 1.)):
            thresholded = _weighted_model(positive_label=positive, decision_threshold=threshold)
            expected = np.where(scores[:, j] > threshold, positive, y[1-j])
            _check_predictions(thresholded, q, expected, scores)


@pytest.mark.parametrize("positive", [0, 1])
def test_four_coordinate_unanimous_hits_and_strict_halves(positive):
    x = np.repeat(np.eye(4), [2, 2, 4, 4], axis=0)
    y = np.repeat([0, 1, 0, 1], [2, 2, 4, 4])
    b = 2.**30
    q = np.tile([[0, 0, 1, 0], [b, b+1, 0, 0], [0, 0, 0, 1],
                 [b+1, b, 0, 0], [.5, .5, 0, 0]], (4, 1))
    model = NMFClassifier(4, n_neighbors=4, screening="none", weights="distance",
                          positive_label=positive, knn_policy="checked").fit(x, y)
    labels, scores = _reference(model, y, q)
    np.testing.assert_array_equal(labels, [0, 1, 1, 0, 0] * 4)
    np.testing.assert_array_equal(scores, [[1, 0], [.5, .5], [0, 1], [.5, .5], [.5, .5]] * 4)
    _check_predictions(model, q, labels, scores)
    for threshold in (0., .5, 1.):
        fitted = clone(model).set_params(decision_threshold=threshold).fit(x, y)
        expected = np.where(scores[:, positive] > threshold, positive, 1 - positive)
        _check_predictions(fitted, q, expected, scores)


@pytest.mark.parametrize("weights", [None, "uniform", "distance"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_equal_distance_cutoff_follows_training_order(weights, k):
    x, y, q = _symmetric_data()
    for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
        model = NMFClassifier(2, n_neighbors=k, screening="none", knn_policy="checked",
                              weights=weights).fit(x[order], y[order])
        query = q[[2]]
        ranked, = _ranking(model, query)
        assert len({d for d, i in ranked}) == 1
        labels, scores = _reference(model, y[order], query)
        assert labels[0] == (y[order[0]] if k % 2 else "amber")
        _check_predictions(model, query, labels, scores)


def test_inverse_distance_uses_only_exact_hits():
    x = np.tile(np.eye(2), (3, 1))
    y = np.array([1, 0, 1, 0, 0, 0])
    q = x[:2]
    model = NMFClassifier(2, n_neighbors=6, screening="none", weights="distance",
                          knn_policy="checked").fit(x, y)
    labels, scores = _reference(model, y, q)
    np.testing.assert_array_equal(scores, [[1/3, 2/3], [1, 0]])
    _check_predictions(model, q, labels, scores)


@pytest.mark.parametrize("field", ["decision_threshold_", "positive_class_index_"])
def test_raw_probabilities_do_not_consume_label_policy(field):
    _, y, q = _symmetric_data()
    model = _weighted_model(positive_label="amber", decision_threshold=.5)
    _, expected = _reference(model, y, q)
    model.set_params(decision_threshold=None, positive_label="blue")
    delattr(model, field)
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    for operation in (model.predict, model.predict_with_probabilities):
        with pytest.raises(AttributeError, match=field):
            operation(q)
    if field == "positive_class_index_":
        model = _weighted_model()
        labels, scores = _reference(model, y, q)
        del model.positive_class_index_
        _check_predictions(model, q, labels, scores)


def test_fitted_policy_survives_pending_change_pickle_clone_and_refit():
    x, y, q = _original_data()
    model = NMFClassifier(16, screening="none", knn_policy="checked").fit(x, y)
    expected = _reference(model, y, q)
    fresh = clone(model)
    assert fresh.knn_policy == "checked" and "knn_backend" not in fresh.get_params()
    assert not hasattr(fresh, "knn_policy_")
    model.set_params(knn_policy="stock")
    restored = pickle.loads(pickle.dumps(model))
    assert restored.knn_policy_ == "checked" and restored.knn_backend_ == "portable"
    assert clone(restored).knn_policy == "stock"
    _check_predictions(restored, q, *expected)
    restored.fit(x, y)
    with pytest.warns(FutureWarning, match="Implicit stock KNN"):
        default = NMFClassifier(16, screening="none").fit(x, y)
    assert default.knn_policy_ == "stock"
    _check_predictions(NMFClassifier(16, screening="none", knn_policy="auto").fit(x, y), q, *expected)
    legacy = NMFClassifier(16, screening="none", knn_policy="stock").fit(x, y)
    assert restored.knn_policy_ == legacy.knn_policy_ == "stock"
    restored.set_params(knn_policy="checked")
    for operation in ("predict", "predict_proba"):
        np.testing.assert_array_equal(getattr(restored, operation)(q), getattr(legacy, operation)(q))
        np.testing.assert_array_equal(getattr(default, operation)(q), getattr(legacy, operation)(q))
    restored.fit(x, y)
    _check_predictions(restored, q, *expected)


@pytest.mark.parametrize("field", ["knn_policy_", "knn_backend_"])
def test_damaged_checked_fit_never_reverts_to_stock(field):
    x, y, q = _symmetric_data()
    model = _weighted_model()
    model.set_params(knn_policy="stock")
    delattr(model, field)
    for operation in ("predict", "predict_proba", "predict_with_probabilities"):
        with pytest.raises(AttributeError, match=field):
            getattr(model, operation)(q)
    with pytest.raises(AttributeError, match=field):
        pickle.loads(pickle.dumps(model)).predict(q)
    model.set_params(knn_policy="checked").fit(x, y)
    assert model.knn_policy_ == "checked" and model.knn_backend_ == "portable"


@pytest.mark.parametrize("options", [
    {"knn_n_jobs": 2}, {"knn_n_jobs": None}, {"weights": np.exp},
    {"classifier": "logistic"}, {"classifier": "linear_svm"},
    {"knn_policy": "unknown"},
])
def test_unsupported_checked_refit_clears_old_fit(options):
    x, y, _ = _symmetric_data()
    model = _weighted_model().set_params(**options)
    with pytest.raises(ValueError):
        model.fit(x, y)
    assert not hasattr(model, "classifier_")
    assert not hasattr(model, "knn_policy_")
    assert not hasattr(model, "knn_backend_")


@pytest.mark.parametrize("solver, mode", [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
@pytest.mark.parametrize("training", ["fit_transform", "transform"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_cd_mu_projection_and_mixed_precision(solver, mode, training, dtype, normalization):
    rng = np.random.default_rng(1729)
    x = rng.uniform(.125, 2, (18, 5)).astype(dtype)
    y = np.arange(len(x)) % 2
    model = NMFClassifier(
        2, solver=solver, mu_projection=mode, training_coordinates=training,
        screening="none", random_state=17, tol=0, max_iter=40, n_neighbors=7,
        weights="distance", knn_normalization=normalization, knn_policy="checked",
    ).fit(x, y)
    assert model.training_coordinates_.dtype == dtype
    query = rng.uniform(.125, 2, (3, 5))
    for supplied in (query.astype(np.float32), query):
        assert model.transform(supplied).dtype == np.result_type(dtype, supplied.dtype)
        _check_predictions(model, supplied, *_reference(model, y, supplied))
    assert model.decomposition_.components_.dtype == dtype


def test_checked_policy_has_no_public_backend_selector():
    with pytest.raises(TypeError, match="knn_backend"):
        NMFClassifier(knn_backend="native")
