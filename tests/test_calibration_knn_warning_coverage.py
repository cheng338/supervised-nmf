"""A validation prediction can run its fitted BallTree distance outside the caller."""

from copy import deepcopy
import json
import os
from pathlib import Path
import warnings

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from supervised_nmf import evaluation, study


COVERAGE = "knn_worker_warning_coverage"
ATTRIBUTION = "knn_worker_warning_attribution"
PROVISIONAL = "provisional_worker_warning_coverage"
POLICY = "observed-knn-validation-v1"
DISTANCE_WARNING = "warning from a validation distance"
VOTE_WARNING = "warning from the validation vote"


@pytest.fixture
def problem():
    y = np.tile([0, 1], 20)
    X = np.column_stack([np.repeat([0., 10.], 20), 5. * y, np.tile(np.arange(20) * .001, 2)])
    first, second = np.arange(20), np.arange(20, 40)
    return X, y, [(first, second), (second, first)]


def recorded_distance(left, right, *, directory, noisy=False):
    # Each CV fit receives just one population. Cross-population queries
    # distinguish callback execution in validation from tree construction.
    if abs(left[0] - right[0]) > 5:
        marker = Path(directory) / f"distance-{os.getpid()}"
        if not marker.exists():
            try:
                marker.touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                if noisy:
                    warnings.warn(DISTANCE_WARNING, ConvergenceWarning)
    return float(np.linalg.norm(left - right))


def model(directory, *, jobs=2, noisy=False, weights="uniform"):
    return KNeighborsClassifier(algorithm="ball_tree", leaf_size=4, n_neighbors=1, n_jobs=jobs,
                                metric=recorded_distance, weights=weights,
                                metric_params={"directory": str(directory), "noisy": noisy})


def pids(directory):
    return {int(path.name.split("-")[1]) for path in directory.glob("distance-*")}


def process_backend():
    return parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1)


def assert_spa_phases(fold):
    assert fold["projection_warning_coverage"] == {
        "training": "no_handoff_observed", "validation": "no_handoff_observed"}


def reseal(path, report):
    report["fingerprint"] = evaluation._digest(report["identity"])
    report["checkpoint_sha256"] = evaluation._digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


@pytest.mark.parametrize("jobs", [1, 2], ids=["inline", "process"])
def test_generic_selects_the_qualified_tied_candidate(problem, tmp_path, jobs):
    X, y, folds = problem
    head = model(tmp_path, jobs=jobs, noisy=True)
    grid = [{}, {"metric": ["euclidean"], "metric_params": [None]}]
    with process_backend():
        report = evaluation.calibration_search(head, grid, X, y, cv=2, folds=folds,
                                               scoring="balanced_accuracy").report
    assert report["identity"]["knn_warning_policy"] == POLICY
    assert report["selected_candidate_index"] == 1 and not report["is_fallback"]
    assert [a["candidate_index"] for a in report["final_fit_attempts"]] == [1]
    assert all(COVERAGE not in a and ATTRIBUTION not in a for a in report["final_fit_attempts"])
    callback, native = report["candidates"]
    assert not callback["valid"] and callback["mean_score"] is None
    assert native["valid"] and native["mean_score"] == 1
    for row in callback["folds"] + native["folds"]:
        assert row["score"] == row["balanced_accuracy"] == 1
        assert_spa_phases(row)
    assert all(r["status"] == "valid" and COVERAGE not in r and ATTRIBUTION not in r for r in native["folds"])
    if jobs == 1:
        assert pids(tmp_path) == {os.getpid()}
        assert [r["status"] for r in callback["folds"]] == ["nonconverged", "valid"]
        assert [w["message"] for w in callback["folds"][0]["warnings"]] == [DISTANCE_WARNING]
        assert all(COVERAGE not in r and ATTRIBUTION not in r for r in callback["folds"])
        assert report["provisional_score_leader"] is None
    else:
        assert pids(tmp_path) and os.getpid() not in pids(tmp_path)
        assert all(r["status"] == PROVISIONAL and r[COVERAGE] == "potentially_incomplete"
                   and ATTRIBUTION not in r and r["warnings"] == [] for r in callback["folds"])
        assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.0}
    assert report["coverage_selection_reason"] is None


def test_quiet_process_cv_only_and_fallback_preserve_fold_scores(problem, tmp_path):
    X, y, folds = problem
    head = model(tmp_path)
    path = tmp_path / "calibration.json"
    kwargs = dict(cv=2, folds=folds, checkpoint_path=path)
    with process_backend():
        cv = evaluation.calibration_search(head, {}, X, y, refit=False, **kwargs)
        assert cv.estimator is None and cv.report["selected_candidate_index"] is None
        assert not cv.report["is_fallback"] and cv.report["final_fit_attempts"] == []
        assert evaluation.load_calibration_report(path) == cv.report
        with pytest.raises(ValueError, match="incompatible"):
            evaluation.calibration_search(head, {}, X, y, refit=True, **kwargs)
        path = tmp_path / "refit.json"
        kwargs["checkpoint_path"] = path
        with pytest.warns(evaluation.CalibrationFallbackWarning):
            refit = evaluation.calibration_search(head, {}, X, y, refit=True, **kwargs)
    report = refit.report
    assert report["is_fallback"] and report["selected_candidate_index"] is None
    assert [a["status"] for a in report["final_fit_attempts"]] == ["fallback"]
    assert COVERAGE not in report["final_fit_attempts"][0] and ATTRIBUTION not in report["final_fit_attempts"][0]
    assert [row["score"] for row in report["candidates"][0]["folds"]] == [
        row["score"] for row in cv.report["candidates"][0]["folds"]]
    with process_backend(), pytest.warns(evaluation.CalibrationFallbackWarning):
        resumed = evaluation.calibration_search(head, {}, X, y, refit=True, **kwargs)
    assert resumed.report["candidates"] == report["candidates"]
    for row in report["candidates"][0]["folds"]:
        assert row["score"] == 1 and row["status"] == PROVISIONAL and row["warnings"] == []
    assert report["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.0}
    for location, changes in (
        ("fold", {COVERAGE: "unknown"}), ("fold", {ATTRIBUTION: "unverified"}),
        ("fold", {"status": "valid"}), ("fallback", {COVERAGE: "potentially_incomplete"}),
    ):
        changed = deepcopy(report)
        row = changed["candidates"][0]["folds"][0] if location == "fold" else changed["final_fit_attempts"][0]
        row.update(changes)
        reseal(path, changed)
        with process_backend(), pytest.raises(ValueError):
            evaluation.calibration_search(head, {}, X, y, refit=True, **kwargs)


def warn_vote(distances):
    warnings.warn(VOTE_WARNING, ConvergenceWarning)
    return np.ones_like(distances)


def fail_vote(distances):
    warnings.warn(VOTE_WARNING, ConvergenceWarning)
    raise RuntimeError("the validation vote failed")


@pytest.mark.parametrize("weights", [warn_vote, fail_vote], ids=["nonconvergence", "failure"])
@pytest.mark.parametrize("kind", ["generic", "shared"])
def test_parent_vote_has_precedence_over_distance_coverage(problem, tmp_path, weights, kind):
    X, y, folds = problem
    head = model(tmp_path, weights=weights)
    with process_backend():
        if kind == "generic":
            report = evaluation.calibration_search(head, {}, X, y, cv=2, folds=folds, refit=False).report
        else:
            report = study.calibration_knn_grid(head, {"n_neighbors": [1]}, X, y, cv=2, folds=folds,
                                                checkpoint_dir=tmp_path / "shared")
    assert pids(tmp_path) and os.getpid() not in pids(tmp_path)
    for row in report["candidates"][0]["folds"]:
        assert row[COVERAGE] == "potentially_incomplete" and ATTRIBUTION not in row
        assert [w["message"] for w in row["warnings"]] == [VOTE_WARNING]
        if weights is warn_vote:
            assert row["status"] == "nonconverged" and row["score"] == 1
        else:
            assert row["status"] == "failed" and "score" not in row
            assert (row["error_type"], row["error"]) == ("RuntimeError", "the validation vote failed")
    assert report["provisional_score_leader"] is None


def test_shared_heads_own_only_their_reached_queries(problem, tmp_path):
    X, y, folds = problem
    head = model(tmp_path)
    directory = tmp_path / "shared"
    kwargs = dict(cv=2, folds=folds, checkpoint_dir=directory)
    grid = {"n_neighbors": [1, 3, 21]}
    with process_backend():
        report = study.calibration_knn_grid(head, grid, X, y, **kwargs)
        resumed = study.calibration_knn_grid(head, grid, X, y, **kwargs)
    assert pids(tmp_path) and os.getpid() not in pids(tmp_path)
    assert report["identity"]["calibration"]["knn_warning_policy"] == POLICY
    assert report["ranked_candidate_indices"] == [] and report["selected_parameters"] is None
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.0}
    assert report["coverage_selection_reason"] == "insufficient_warning_coverage_and_other_disqualifications"
    assert resumed["new_representation_fits"] == 0 and resumed["reused_representation_folds"] == 2
    assert resumed["candidates"] == report["candidates"]
    for candidate in report["candidates"]:
        k = candidate["parameters"]["n_neighbors"]
        for row, representation in zip(candidate["folds"], report["representation_folds"]):
            stored = representation["neighbors"][str(k)]
            assert representation["status"] == "valid"
            assert COVERAGE not in representation and ATTRIBUTION not in representation
            assert_spa_phases(row)
            for item in (row, stored):
                assert ATTRIBUTION not in item
                if k == 21:
                    assert item["status"] == "failed" and "score" not in item and COVERAGE not in item
                else:
                    assert item["score"] == 1 and item["status"] == PROVISIONAL
                    assert item[COVERAGE] == "potentially_incomplete"
    path = next((directory / "folds").glob("*.json"))
    receipt = study._read_receipt(path)
    for owner, changes in ((None, {ATTRIBUTION: "unverified"}), ("1", {"status": "valid"}),
                           ("21", {COVERAGE: "potentially_incomplete"}), ("21", {ATTRIBUTION: "unverified"})):
        changed = deepcopy(receipt)
        row = changed if owner is None else changed["neighbors"][owner]
        row.update(changes)
        study._write_receipt(path, changed)
        with process_backend(), pytest.raises(ValueError):
            study.calibration_knn_grid(head, grid, X, y, **kwargs)


def forward_values(rows):
    return rows


def test_opaque_transform_retains_informational_attribution(problem, tmp_path):
    X, y, folds = problem
    pipeline = Pipeline([("forward", FunctionTransformer(forward_values)), ("head", model(tmp_path))])
    path = tmp_path / "opaque.json"
    with process_backend():
        report = evaluation.calibration_search(pipeline, {}, X, y, cv=2, folds=folds, refit=False,
                                               checkpoint_path=path).report
    assert pids(tmp_path) and os.getpid() not in pids(tmp_path)
    assert report["selected_candidate_index"] == 0 and report["provisional_score_leader"] is None
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "valid" and fold["score"] == 1
        assert fold[ATTRIBUTION] == "unverified" and COVERAGE not in fold
    assert evaluation.load_calibration_report(path) == report


def test_spa_only_archive_retains_its_recorded_selection(problem, tmp_path):
    X, y, folds = problem
    path = tmp_path / "archive.json"
    head = KNeighborsClassifier(n_neighbors=1, n_jobs=1)
    kwargs = dict(cv=2, folds=folds, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(head, {}, X, y, **kwargs).report
    assert report["identity"].pop("knn_warning_policy") == POLICY
    reseal(path, report)
    assert evaluation.load_calibration_report(path) == report
    with pytest.raises(ValueError):
        evaluation.calibration_search(head, {}, X, y, **kwargs)
    report["candidates"][0]["folds"][0][ATTRIBUTION] = "unverified"
    reseal(path, report)
    with pytest.raises(ValueError):
        evaluation.load_calibration_report(path)
