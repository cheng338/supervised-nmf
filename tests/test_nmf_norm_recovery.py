"""Keep recovered NMF norms and stopping evidence distinct across CV restarts."""

import numpy as np
import pytest

from supervised_nmf import NMFClassifier, evaluation, study


def _calibrate(shared, tmp_path):
    rows = np.array([[2, 1], [2, 1], [1, 2], [1, 2]], dtype=np.float32) * np.float32(1e21)
    X, y = np.tile(rows, (2, 1)), np.tile([0, 0, 1, 1], 2)
    a, b = np.arange(4), np.arange(4, 8)
    options = dict(cv=2, folds=[(a, b), (b, a)], threads=1)
    # Four neighbors give each valid representation the same balanced-fold
    # score. The second CD head also exercises sharing without assuming how
    # one-neighbor predictions break ties between nearly equal coordinates.
    model = NMFClassifier(solver="cd", n_components=1, screening="none", n_neighbors=4,
                          nmf_input_scaling="raw", max_iter=80, tol=0., random_state=42)
    grid = [
        {"solver": ["mu"], "tol": [1e-4]},
        {"max_iter": [1], "tol": [1e-4]},
        {"n_neighbors": [4, 1]},
        {"solver": ["mu"]},
        {"training_coordinates": ["transform"]},
        {"nmf_input_scaling": ["training_mean"]},
    ]
    if shared:
        options.update(checkpoint_dir=tmp_path)
        report = study.calibration_knn_grid(model, grid, X, y, **options)
        assert study._read_receipt(tmp_path / "report.json") == report
        resumed = study.calibration_knn_grid(model, grid, X, y, **options)
        assert resumed["new_representation_fits"] == 0
        assert resumed["representation_folds"] == report["representation_folds"]
        assert resumed["candidates"] == report["candidates"]
        assert resumed["ranked_candidate_indices"] == report["ranked_candidate_indices"]
    else:
        path = tmp_path / "calibration.json"
        options.update(checkpoint_path=path, refit=False)
        report = evaluation.calibration_search(model, grid, X, y, **options).report
        assert evaluation.load_calibration_report(path) == report
        assert evaluation.calibration_search(model, grid, X, y, **options).report == report
    return report


def _assert_recovered(fold, *, projected=False):
    decomposition = fold["diagnostics"]["decomposition"]
    assert decomposition["nmf_input_scaling"] == "raw"
    recovery = decomposition["reconstruction_error_recovery"]
    assert set(recovery) == ({"factorization", "training_projection"} if projected else {"factorization"})
    assert decomposition["reconstruction_err"] == recovery["factorization"]["value"]
    # The leading rank-one approximation has all entries 1.5e21.
    for record in recovery.values():
        assert record["original"] == "+inf"
        assert record["method"] == "scaled_float64"
        assert record["dtype"] == "float32"
        assert record["value"] == pytest.approx(np.sqrt(2.) * 1e21, rel=1e-5)


@pytest.mark.parametrize("shared", [False, True], ids=["search", "shared-knn"])
def test_norm_recovery_preserves_fold_eligibility_and_warnings(tmp_path, shared):
    report = _calibrate(shared, tmp_path)
    failed, capped, cd, sibling, mu, projected, control = report["candidates"]
    for candidate, status in ((failed, "failed"), (capped, "nonconverged")):
        assert not candidate["valid"] and candidate["invalid_fold_count"] == 2
        assert candidate["mean_score"] is None
        for fold in candidate["folds"]:
            assert fold["status"] == status
            assert any(w["category"] == "ConvergenceWarning" for w in fold["warnings"])
    for fold in failed["folds"]:
        assert fold["error_type"] == "FloatingPointError" and "score" not in fold
        assert "MU factorization" in fold["error"] and "reconstruction error" in fold["error"]
        assert "decomposition" not in fold["diagnostics"]
        if shared:
            assert fold["failure_stage"] == "fit"
    for fold in capped["folds"]:
        _assert_recovered(fold)
        assert fold["diagnostics"]["factorization_converged"] is False
        assert fold["diagnostics"]["factorization_convergence_warnings"]

    for candidate in (cd, sibling, mu, projected, control):
        assert candidate["valid"] and candidate["invalid_fold_count"] == 0
        if candidate is not sibling:
            assert candidate["mean_score"] == .5
        for fold in candidate["folds"]:
            assert fold["status"] == "valid" and np.isfinite(fold["score"])
            assert not any(w["category"] == "ConvergenceWarning" for w in fold["warnings"])
            if candidate is control:
                decomposition = fold["diagnostics"]["decomposition"]
                assert decomposition["nmf_input_scaling"] == "training_mean"
                assert np.isfinite(decomposition["reconstruction_err"])
                assert not decomposition.get("reconstruction_error_recovery")
            else:
                _assert_recovered(fold, projected=candidate is projected)

    winner = sibling if sibling["mean_score"] > cd["mean_score"] else cd
    assert report["selected_parameters"] == winner["parameters"]
    if shared:
        assert set(report["ranked_candidate_indices"]) == {2, 3, 4, 5, 6}
        for left, right in zip(cd["folds"], sibling["folds"], strict=True):
            assert left["shared_representation_key"] == right["shared_representation_key"]
    else:
        assert report["selected_candidate_index"] == winner["index"]
