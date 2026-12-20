"""Exercise checked decisions through public tuning, refit and recovery APIs."""

import json
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier, evaluation
from supervised_nmf._neighbors import _KNNQueryReuse
from supervised_nmf.evaluation import (
    calibration_search, evaluate_classifier, load_calibration_report, run_comparison,
)
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid


@pytest.fixture(autouse=True)
def _serial():
    with threadpool_limits(limits=1):
        yield


def _model(**params):
    return NMFClassifier(screening="none", random_state=13, knn_policy="checked", **params)


def _folds(n):
    a, b = np.arange(n), np.arange(n, 2 * n)
    return [(a, b), (b, a)]


def _decision(row):
    for source in (row, row.get("calibration", {}), row.get("diagnostics", {})):
        if "knn_decision" in source:
            return source["knn_decision"]
    pytest.fail("Missing checked KNN decision record")


def _checked(row):
    decision = _decision(row)
    assert (decision["policy"], decision["backend"]) == ("checked", "portable")


def _verify_folds(report, model, X, y, folds):
    """Rebuild each candidate independently, including the expansion stage."""
    _checked(report["identity"])
    metric = report["scoring"]
    scorer = {"accuracy": accuracy_score, "balanced_accuracy": balanced_accuracy_score}[metric]
    means = []
    for candidate in report["candidates"]:
        assert candidate["valid"]
        scores = []
        for i, (row, (train, valid)) in enumerate(zip(candidate["folds"], folds, strict=True)):
            assert row["status"] == "valid" and row["fold"] == i
            _checked(row)
            independent = clone(model).set_params(**candidate["parameters"])
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                independent.fit(X[train], y[train])
                predicted = independent.predict(X[valid])
            assert [(w["category"], w["message"]) for w in row["warnings"]] == [
                (w.category.__name__, str(w.message)) for w in seen]
            scores.append(scorer(y[valid], predicted))
            assert row["score"] == row[metric] == scores[-1]
        means.append(float(np.mean(scores)))
        assert candidate["mean_score"] == means[-1]
    winner = report["candidates"][int(np.argmax(means))]
    assert report["selected_parameters"] == winner["parameters"]
    assert report["selected_mean_score"] == max(means)


@pytest.mark.parametrize("positive", [None, 0, 1])
def test_rounded_scores_strict_votes_and_thresholds(tmp_path, monkeypatch, positive):
    # On the first fold, both inverse-distance totals round to the same
    # probability on [b, b+1], even though class 1 is strictly nearer.
    b = 2.**30
    X = np.vstack((np.eye(2), np.eye(2), [[b, b+1], [b, 0]] * 2))
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    folds = _folds(4)
    model = _model(weights="distance", n_neighbors=4, positive_label=positive,
                   decision_threshold=None if positive is None else .5)
    first = clone(model).fit(X[:4], y[:4])
    expected = [int(positive != 1), 0] * 2
    labels, scores = first.predict_with_probabilities(X[4:])
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(scores[::2], np.full((2, 2), .5))
    first.set_params(knn_policy="stock", decision_threshold=1.)
    held = evaluate_classifier(first, X[4:], y[4:])
    assert held["status"] == "valid"
    _checked(held)
    assert held["predictions"]["predicted_labels"] == expected
    assert held["predictions"]["positive_class_probability"] == scores[:, 1].tolist()
    assert held["metrics"]["accuracy"] == first.score(X[4:], y[4:])

    # The general search uses the effective candidates even on a stock template.
    grid = {"n_neighbors": [4, 1]}
    general = calibration_search(clone(model).set_params(knn_policy="stock"),
                                 dict(grid, knn_policy=["checked"]), X, y, folds=folds)
    assert not general.report["is_fallback"]
    assert general.estimator.knn_policy_ == "checked"
    assert general.estimator.knn_backend_ == "portable"
    assert general.estimator.n_neighbors == general.report["selected_parameters"]["n_neighbors"]
    _verify_folds(general.report, model, X, y, folds)
    _checked(evaluate_classifier(general, X[4:], y[4:]))

    def forbid_stock(*args, **kwargs):
        pytest.fail("A checked candidate used stock neighbor reuse")

    monkeypatch.setattr(_KNNQueryReuse, "predict", forbid_stock)
    shared = calibration_knn_grid(model, grid, X, y, folds=folds, checkpoint_dir=tmp_path)
    _verify_folds(shared, model, X, y, folds)
    assert shared["unique_representation_fits"] == len(folds)
    assert shared["selected_parameters"]["n_neighbors"] == general.estimator.n_neighbors
    assert shared["candidates"][0]["folds"][0]["score"] == accuracy_score(y[4:], expected)


def test_in_range_positive_gap_survives_shared_calibration(tmp_path):
    # A common large coordinate can erase the squared-distance gap in
    # a dot-product search. The held-out 5.25 still has a unique nearest 5.
    block = np.zeros((32, 16))
    block[:, -1] = 2.**30
    block[np.arange(14), np.arange(1, 15)] = 1.
    block[16:21, 0] = np.arange(1, 6)
    X = np.vstack((block, block))
    X[32 + 20, 0] += .25
    y = (X[:, 0] > 0).astype(int)
    folds = _folds(32)
    model = _model(n_components=16)
    grid = {"n_neighbors": [5, 1]}
    shared = calibration_knn_grid(model, grid, X, y, folds=folds,
                                  scoring="balanced_accuracy", checkpoint_dir=tmp_path)
    _verify_folds(shared, model, X, y, folds)
    assert shared["candidates"][1]["mean_score"] == 1.


def test_four_coordinate_shared_estimates_and_resume(tmp_path, monkeypatch):
    from supervised_nmf._checked_math import _FoldOrder

    rng = np.random.default_rng(137)
    X = rng.random((64, 4))
    X[:4] = X[32:36] = 3 * np.eye(4)
    y = (X[:, 0] > X[:, 1]).astype(int)
    model = _model(n_components=4, weights="distance", knn_normalization="sd",
                   decision_threshold=.5, positive_label=0)
    folds = _folds(32)
    preparations = []
    prepare = _FoldOrder._prepare

    def record(self, t, q):
        preparations.append((t.shape, q.shape))
        return prepare(self, t, q)

    monkeypatch.setattr(_FoldOrder, "_prepare", record)
    grid = {"n_neighbors": list(range(1, 17))}
    shared = calibration_knn_grid(model, grid, X, y, folds=folds, checkpoint_dir=tmp_path)
    _verify_folds(shared, model, X, y, folds)
    resumed = calibration_knn_grid(model, grid, X, y, folds=folds, checkpoint_dir=tmp_path)
    assert resumed["new_representation_fits"] == 0
    assert resumed["candidates"] == shared["candidates"]
    assert preparations == [((32, 4), (32, 4))] * 2


def test_rank_expansion_and_resume_keep_training_order_ties(tmp_path):
    X = np.tile(np.eye(2), (8, 1))
    y = np.tile([1, 0, 0, 1, 1, 0, 0, 0], 2)
    folds = _folds(8)
    model = _model(knn_normalization="sd")
    grid = {"n_components": [1], "n_neighbors": [1, 2, 8]}

    def search(estimator):
        return calibration_rank_search(estimator, grid, X, y, folds=folds,
                                       scoring="balanced_accuracy", checkpoint_dir=tmp_path)

    initial = search(model)
    assert initial["expansions_performed"] == 1
    # The first exact hit for each distinct row has label 1 and 0 respectively.
    assert initial["candidates"][0]["mean_score"] == pytest.approx((2/3 + 3/5) / 2)
    assert initial["candidates"][1]["mean_score"] == .5
    _verify_folds(initial, model, X, y, folds)
    resumed = search(model)
    assert resumed["new_representation_fits"] == 0
    assert resumed["reused_representation_folds"] == 4
    assert resumed["candidates"] == initial["candidates"]
    with pytest.raises(ValueError, match="incompatible"):
        search(clone(model).set_params(knn_policy="stock"))


def test_partial_general_checkpoint_and_completed_report(tmp_path, monkeypatch):
    X, y = np.tile(np.eye(2), (8, 1)), np.tile([0, 1], 8)
    path = tmp_path / "search.json"
    options = dict(checkpoint_path=path, refit=False, folds=_folds(8))
    grid = {"n_neighbors": [1, 3]}
    write = evaluation.write_json

    def stop_after_fold(target, report):
        write(target, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise InterruptedError

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(evaluation, "write_json", stop_after_fold)
        calibration_search(_model(), grid, X, y, **options)
    first = json.loads(path.read_bytes())["candidates"][0]["folds"][0]
    _checked(first)
    with pytest.raises(ValueError, match="incompatible"):
        calibration_search(_model().set_params(knn_policy="stock"), grid, X, y, **options)
    report = calibration_search(_model(), grid, X, y, **options).report
    assert report["candidates"][0]["folds"][0] == first
    assert load_calibration_report(path) == report
    _verify_folds(report, _model(), X, y, options["folds"])


def test_comparison_reuses_only_compatible_decisions(tmp_path):
    X, y = np.tile(np.eye(2), (10, 1)), np.tile([0, 1], 10)
    b = 2.**30
    query = np.array([[b, b+1], [b+1, b]])

    def compare(model):
        return run_comparison({"case": (model, {"n_neighbors": [16]})}, X, y,
                              query, np.array([1, 0]), output_dir=tmp_path)["models"]["case"]

    model = _model(weights="distance")
    record = compare(model)
    assert not record["is_fallback"]
    _checked(record["evaluation"])
    expected = clone(model).set_params(n_neighbors=16).fit(X, y)
    labels, scores = expected.predict_with_probabilities(query)
    assert record["evaluation"]["predictions"]["predicted_labels"] == labels.tolist()
    assert record["evaluation"]["predictions"]["positive_class_probability"] == scores[:, 1].tolist()
    assert compare(model) == record
    with pytest.raises(ValueError, match="incompatible"):
        compare(clone(model).set_params(knn_policy="stock"))


@pytest.mark.parametrize("route", ["general", "shared", "rank", "comparison"])
@pytest.mark.parametrize("axis,values", [
    ("knn_policy", ["stock", "checked"]),
])
def test_mixed_policy_refused_before_checkpoint(tmp_path, route, axis, values):
    X, y = np.tile(np.eye(2), (10, 1)), np.tile([0, 1], 10)
    grid = {"n_components": [2], "n_neighbors": [1], axis: values}
    with pytest.raises(ValueError):
        if route == "comparison":
            run_comparison({"case": (_model(), grid)}, X, y, X, y, output_dir=tmp_path)
        elif route == "general":
            calibration_search(_model(), grid, X, y, checkpoint_path=tmp_path / "cv.json")
        else:
            search = calibration_knn_grid if route == "shared" else calibration_rank_search
            search(_model(), grid, X, y, checkpoint_dir=tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_checked_wrapper_and_backend_errors_cannot_be_scored(tmp_path, monkeypatch):
    from supervised_nmf import _checked as backend

    X, y = np.tile(np.eye(2), (8, 1)), np.tile([0, 1], 8)
    wrapped = Pipeline([("inner", _model().set_params(knn_policy="stock"))])
    with pytest.raises(ValueError):
        calibration_search(wrapped, {"inner__knn_policy": ["checked"]}, X, y, cv=2)

    def broken_vote(*args, **kwargs):
        raise RuntimeError("broken checked vote")

    monkeypatch.setattr(backend, "vote", broken_vote)
    with pytest.raises(RuntimeError):
        calibration_search(_model(), {}, X, y, cv=2)
    with pytest.raises(RuntimeError):
        calibration_knn_grid(_model(), {}, X, y, cv=2, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_estimates_charge_setup_once_and_resume(tmp_path, reverse):
    rng = np.random.RandomState(137)
    x, y = rng.random_sample((40, 5)), np.tile([0, 1], 20)
    counts = list(range(1, 17))
    if reverse:
        counts.reverse()
    folds = _folds(20)
    model = _model(knn_normalization="sd", weights="distance")
    args = model, {"n_components": [2], "n_neighbors": counts}, x, y
    report = calibration_knn_grid(*args, folds=folds, checkpoint_dir=tmp_path)
    _verify_folds(report, model, x, y, folds)
    rows = report["representation_folds"]
    costs = report["compute_seconds"]
    assert all(row["neighbor_reuse_setup_seconds"] > 0 for row in rows)
    assert costs["knn_reuse_setup_seconds"] == sum(row["neighbor_reuse_setup_seconds"] for row in rows)
    assert costs["knn_shared_query_seconds"] == 0
    resumed = calibration_knn_grid(*args, folds=folds, checkpoint_dir=tmp_path)
    assert resumed["new_representation_fits"] == 0
    assert resumed["compute_seconds"] == costs


def test_shared_estimates_count_only_feasible_partial_neighborhoods(tmp_path):
    x, y = np.tile(np.eye(2), (16, 1)), np.tile([0, 1], 16)
    report = calibration_knn_grid(
        _model(), {"n_components": [2], "n_neighbors": list(range(1, 20))},
        x, y, folds=_folds(16), checkpoint_dir=tmp_path)
    assert report["compute_seconds"]["knn_reuse_setup_seconds"] == 0
