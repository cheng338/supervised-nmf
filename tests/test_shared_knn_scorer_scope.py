"""Separate scorer-owned process projections from shared KNN head predictions."""

from contextvars import copy_context
import sys
import warnings

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import FeatureSPA, NMFClassifier, evaluation, projection_warning_coverage
from supervised_nmf.evaluation import calibration_search
from supervised_nmf.study import calibration_knn_grid
from test_worker_warning_reporting_regression import unobserved_projection_blocks


def test_shared_knn_scorer_projection_keeps_qualified_winner(tmp_path):
    # k=1 scores .7 and 1 on these folds. k=9 always predicts the majority
    # label, scoring .9 on both. The scorer callback cannot change the labels.
    first = np.r_[np.arange(9), 100.]
    second = np.r_[np.arange(6), [100.1, 100.2, 100.3], 100.]
    X = np.repeat(np.r_[first, second], 2)[:, None]
    y = np.repeat(np.tile(np.r_[np.zeros(9, dtype=int), 1], 2), 2)
    left, right = np.arange(20), np.arange(20, 40)
    options = dict(cv=2, folds=[(left, right), (right, left)], threads=1)
    grid = {"n_neighbors": [1, 9]}
    model = KNeighborsClassifier(algorithm="brute")
    query = np.tile([[1.], [2.]], (256, 1))
    projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                           projection_batch_size=256, projection_native_threads=1).fit(query[:4])
    handoffs = []

    class ScoringName(str):
        def __hash__(self):
            with projection_warning_coverage() as receipt:
                projector.transform(query)
            handoffs.append(receipt.incomplete)
            return str.__hash__(self)

    scoring = ScoringName("accuracy")
    reports = [calibration_knn_grid(model, grid, X, y, **options, scoring="accuracy",
                                    checkpoint_dir=tmp_path / "plain")]
    with projection_warning_coverage() as ordinary_receipt:
        reports.append(calibration_search(model, grid, X, y, **options, scoring=scoring, refit=False).report)
    ordinary_handoffs = handoffs.copy()
    assert ordinary_receipt.incomplete and len(ordinary_handoffs) >= 4 and all(ordinary_handoffs)
    handoffs.clear()
    with projection_warning_coverage() as shared_receipt:
        shared = calibration_knn_grid(model, grid, X, y, **options, scoring=scoring,
                                      checkpoint_dir=tmp_path / "callback")
    # Each call validates the name on entry and when building its identity,
    # before four scorer lookups. Placing a receipt must not repeat a lookup.
    assert shared_receipt.incomplete and handoffs == ordinary_handoffs == [True] * 6
    expected_coverage = {"training": "no_handoff_observed", "validation": "no_handoff_observed"}
    for report in [*reports, shared]:
        summary = {
            "candidates": [(c["parameters"]["n_neighbors"], c["valid"], c["mean_score"],
                            [(f["status"], f["score"], f["projection_warning_coverage"]["validation"])
                             for f in c["folds"]]) for c in report["candidates"]],
            "winner": report["selected_parameters"], "score": report["selected_mean_score"],
        }
        print(summary)
        for candidate, expected in zip(report["candidates"], ([.7, 1.], [.9, .9]), strict=True):
            folds = candidate["folds"]
            assert [fold["score"] for fold in folds] == pytest.approx(expected)
            assert all(fold["warnings"] == [] for fold in folds)
            assert [fold["projection_warning_coverage"] for fold in folds] == [expected_coverage] * 2, summary
            assert all(fold["status"] == "valid" for fold in folds)
            assert candidate["valid"] and candidate["mean_score"] == pytest.approx(np.mean(expected))
        assert report["selected_parameters"] == {"n_neighbors": 9}
        assert report["selected_mean_score"] == pytest.approx(.9)
    for row in shared["representation_folds"]:
        assert row["status"] == "valid" and row["projection_warning_coverage"] == expected_coverage
        for head in row["neighbors"].values():
            assert head["status"] == "valid" and head["projection_warning_coverage"] == expected_coverage
    resumed = calibration_knn_grid(model, grid, X, y, **options, scoring=scoring,
                                  checkpoint_dir=tmp_path / "callback")
    assert resumed["reused_representation_folds"] == 2 and resumed["new_representation_fits"] == 0
    assert resumed["candidates"] == shared["candidates"]


def _project_distance_weights(distances):
    # A public callable KNN weighting function whose actual answer depends on
    # a process projection. Each one-neighbor validation batch has 512 rows.
    projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                           projection_batch_size=256, projection_native_threads=1).fit([[1.], [2.], [1.], [2.]])
    coordinates = projector.transform(1. + distances.reshape(-1, 1))
    warnings.warn("projected neighbor distances", UserWarning)
    return 1. / (1. + coordinates.reshape(distances.shape))


@unobserved_projection_blocks()
def test_shared_knn_prediction_keeps_real_handoff_and_warning(tmp_path):
    X = np.tile([[1.], [2.]], (512, 1))
    y = np.tile([0, 1], 512)
    left, right = np.arange(512), np.arange(512, 1024)
    model = KNeighborsClassifier(weights=_project_distance_weights, algorithm="brute")
    options = dict(cv=2, folds=[(left, right), (right, left)], threads=1, checkpoint_dir=tmp_path)
    with projection_warning_coverage() as actual:
        report = calibration_knn_grid(model, {"n_neighbors": [1]}, X, y, **options)
    assert actual.incomplete and report["selected_parameters"] is None
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.}
    for representation, fold in zip(report["representation_folds"], report["candidates"][0]["folds"], strict=True):
        head = representation["neighbors"]["1"]
        assert representation["projection_warning_coverage"]["validation"] == "no_handoff_observed"
        assert representation["status"] == "valid"
        assert head["projection_warning_coverage"] == fold["projection_warning_coverage"] == {
            "training": "no_handoff_observed", "validation": "incomplete"}
        assert head["warnings"] == fold["warnings"] == [{"category": "UserWarning",
                                                       "message": "projected neighbor distances"}]
        assert head["status"] == fold["status"] == "provisional_worker_warning_coverage"
        assert head["score"] == fold["score"] == 1.
    resumed = calibration_knn_grid(model, {"n_neighbors": [1]}, X, y, **options)
    assert resumed["reused_representation_folds"] == 2 and resumed["candidates"] == report["candidates"]


@pytest.mark.parametrize("conversion", ["direct", "failed", "saved_context"])
@unobserved_projection_blocks()
def test_shared_knn_deferred_label_conversion(tmp_path, monkeypatch, conversion):
    X = np.tile([[1.], [2.]], (8, 1))
    y = np.tile([0, 1], 8)
    query = np.tile(X, (32, 1))
    projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                           projection_batch_size=256, projection_native_threads=1).fit(X)
    native_predict = KNeighborsClassifier.predict
    conversions = []

    def predict(head, rows):
        saved = copy_context()
        original = native_predict(head, rows)

        class Labels:
            def __array__(self, dtype=None, copy=None):
                def materialize():
                    with projection_warning_coverage() as actual:
                        projector.transform(query)
                    conversions.append(actual.incomplete)
                    if conversion == "failed":
                        raise ValueError("deferred projection failed after dispatch")
                    return np.asarray(original, dtype=dtype)

                return saved.run(materialize) if conversion == "saved_context" else materialize()

        return Labels()

    monkeypatch.setattr(KNeighborsClassifier, "predict", predict)
    left, right = np.arange(8), np.arange(8, 16)
    model = KNeighborsClassifier(algorithm="brute")
    options = dict(cv=2, folds=[(left, right), (right, left)], threads=1, checkpoint_dir=tmp_path)
    report = calibration_knn_grid(model, {"n_neighbors": [1]}, X, y, **options)
    assert conversions == [True, True]
    for fold in report["candidates"][0]["folds"]:
        assert fold["projection_warning_coverage"] == {
            "training": "no_handoff_observed",
            "validation": "no_handoff_observed" if conversion == "saved_context" else "incomplete"}
        if conversion == "failed":
            assert fold["status"] == "failed" and "score" not in fold
            assert (fold["error_type"], fold["error"]) == ("ValueError", "deferred projection failed after dispatch")
        else:
            assert fold["status"] == ("valid" if conversion == "saved_context" else "provisional_worker_warning_coverage")
            assert fold["score"] == 1.
    resumed = calibration_knn_grid(model, {"n_neighbors": [1]}, X, y, **options)
    assert resumed["reused_representation_folds"] == 2 and resumed["candidates"] == report["candidates"]
    assert conversions == [True, True]


@pytest.mark.parametrize("field", ["decision_threshold_", "positive_class_index_"])
@pytest.mark.parametrize("fail", [False, True])
@unobserved_projection_blocks()
def test_full_neighbor_decision_getter_runs_inside_its_head(tmp_path, monkeypatch, field, fail):
    X = np.random.default_rng(451).uniform(.2, 2., (16, 4))
    y = np.tile([0, 1], 8)
    query = np.tile([[1.], [2.]], (256, 1))
    projector = FeatureSPA(n_components=1, projection_workers=2, projection_solver="scipy",
                           projection_batch_size=256, projection_native_threads=1).fit(query[:4])
    calls = []

    def read(model):
        if field not in vars(model):
            raise AttributeError(field)
        value = vars(model)[field]
        if sys._getframe(1).f_code is evaluation._diagnostics.__code__ or "_decision_read" in vars(model):
            return value
        with projection_warning_coverage() as receipt:
            result = projector.transform(query)
        calls.append(receipt.incomplete)
        if fail:
            raise LookupError("decision setting failed")
        vars(model)["_decision_read"] = True
        assert result.min() > 0.
        return value

    monkeypatch.setattr(NMFClassifier, field, property(read, lambda m, v: vars(m).__setitem__(field, v),
                                                       lambda m: vars(m).pop(field, None)), raising=False)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, training_coordinates="fit_transform",
                          max_iter=1, tol=0., random_state=451,
                          decision_threshold=.5 if field == "positive_class_index_" else None)

    def run():
        return calibration_knn_grid(model, {"n_neighbors": [8]}, X, y, cv=2, threads=1, checkpoint_dir=tmp_path)

    report = run()
    assert calls == [True, True] and report["selected_parameters"] is None
    for fold in report["candidates"][0]["folds"]:
        assert fold["neighbor_prediction_started"] and fold["projection_warning_coverage"]["validation"] == "incomplete"
        if fail:
            assert fold["status"] == "failed" and fold["error"] == "decision setting failed" and "score" not in fold
        else:
            assert fold["status"] == "provisional_worker_warning_coverage" and fold["score"] == .5
    resumed = run()
    assert resumed["candidates"] == report["candidates"] and resumed["reused_representation_folds"] == 2
    assert calls == [True, True]
