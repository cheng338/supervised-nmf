"""Retain numerical failures and their stage when saving and resuming CV."""

import warnings

import numpy as np
import pytest
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier, _mu_rowwise, evaluation, study


WARNING = "CD warning before returning an invalid result"


def _calibrate(shared, tmp_path):
    values = np.arange(1., 9.)
    values = np.r_[values, values + .25]
    X = np.column_stack((values, 2 * values))
    y = (values > 4.5).astype(int)
    a, b = np.arange(8), np.arange(8, 16)
    model = NMFClassifier(solver="cd", screening="percentile", percentile=100,
                          n_components=1, random_state=42, max_iter=10, tol=0)
    grid = [{"nmf_input_scaling": ["raw"], "n_neighbors": [1, 3]},
            {"nmf_input_scaling": ["training_mean"], "n_neighbors": [1]}]
    options = dict(cv=2, folds=[(a, b), (b, a)], threads=1)
    if shared:
        report = study.calibration_knn_grid(model, grid, X, y, checkpoint_dir=tmp_path, **options)
        resumed = study.calibration_knn_grid(model, grid, X, y, checkpoint_dir=tmp_path, **options)
        assert resumed["new_representation_fits"] == 0
        assert resumed["candidates"] == report["candidates"]
        assert report["ranked_candidate_indices"] == [2]
        assert all(row["screening_cache_used"] for row in report["representation_folds"])
        failed, = (row for row in report["representation_folds"] if row["status"] == "failed")
        assert failed["neighbors"] == {} and failed["neighbor_queries"] == []
    else:
        path = tmp_path / "calibration.json"
        options.update(checkpoint_path=path, refit=False)
        report = evaluation.calibration_search(model, grid, X, y, **options).report
        assert evaluation.load_calibration_report(path) == report
        assert evaluation.calibration_search(model, grid, X, y, **options).report == report
        assert report["selected_candidate_index"] == 2
    return report


@pytest.mark.parametrize("shared", [False, True], ids=["search", "shared-knn"])
@pytest.mark.parametrize("stage,output", [
    ("factorization", "coordinates"),
    ("factorization", "reconstruction error"),
    ("query projection", "coordinates"),
])
def test_nonfinite_fold_excluded_despite_perfect_other_fold(tmp_path, monkeypatch, shared, stage, output):
    query = stage == "query projection"
    method = "transform" if query else "fit_transform"
    original = getattr(NMF, method)

    def inject(model, rows):
        coordinates = original(model, rows)
        # Only subset a in raw units starts at 1. It trains fold 0 and validates fold 1.
        if rows[0, 0] == 1:
            warnings.warn(WARNING, ConvergenceWarning)
            if output == "coordinates":
                coordinates[0, 0] = np.nan
            else:
                model.reconstruction_err_ = np.float64(np.inf)
        return coordinates

    monkeypatch.setattr(NMF, method, inject)
    report = _calibrate(shared, tmp_path)
    first, second, control = report["candidates"]
    assert control["valid"] and control["mean_score"] == 1
    assert report["selected_parameters"] == control["parameters"]
    for candidate in (first, second):
        assert not candidate["valid"] and candidate["invalid_fold_count"] == 1
        assert candidate["mean_score"] is candidate["mean_accuracy"] is None
        failed, valid = candidate["folds"][::-1] if query else candidate["folds"]
        assert valid["status"] == "valid" and valid["score"] == 1
        assert failed["status"] == "failed" and "score" not in failed and "accuracy" not in failed
        assert failed["error_type"] == "FloatingPointError"
        assert f"CD {stage}" in failed["error"] and f"nonfinite {output}" in failed["error"]
        warning, = failed["warnings"]
        assert (warning["category"], warning["message"]) == ("ConvergenceWarning", WARNING)
        if shared:
            assert failed["failure_stage"] == ("projection" if query else "fit")
        diagnostics = failed["diagnostics"]
        assert diagnostics["last_transform_performed"] is query
        if query:
            assert diagnostics["converged"] and diagnostics["last_transform_converged"] is False
            assert diagnostics["last_transform_warnings"] == [WARNING]
            assert diagnostics["last_transform_error"] == f"FloatingPointError: {failed['error']}"
        else:
            assert "fitted_classifier_type" not in diagnostics and "decomposition" not in diagnostics


def test_failed_mu_projection_keeps_cap_evidence_on_resume(tmp_path, monkeypatch):
    native = _mu_rowwise._native_rows

    def invalid(rows, basis, limit, tol):
        coordinates, counts, retry = native(rows, basis, limit, tol)
        if tol:
            # Keep real stopping counts and the resulting aggregate warning.
            assert not retry.any()
            coordinates[-1, 0] = np.nan
        return coordinates, counts, retry

    monkeypatch.setattr(_mu_rowwise, "_native_rows", invalid)
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, random_state=451)
    path = tmp_path / "mu.json"

    def search():
        return evaluation.calibration_search(model, {"tol": [1e-4, 0.]}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report

    report = search()
    assert evaluation.load_calibration_report(path) == search() == report
    failed, control = report["candidates"]
    assert not failed["valid"] and control["valid"] and report["selected_candidate_index"] == 1
    for fold in failed["folds"]:
        assert fold["status"] == "failed" and "score" not in fold
        assert fold["error_type"] == "FloatingPointError" and "MU query projection" in fold["error"]
        diagnostics = fold["diagnostics"]
        assert diagnostics["last_transform_converged"] is False
        assert diagnostics["last_transform_mu_rowwise_capped_rows"] == 8
        assert diagnostics["last_transform_mu_rowwise_query_rows"] == 8
        assert any("rowwise MU" in message for message in diagnostics["last_transform_warnings"])
