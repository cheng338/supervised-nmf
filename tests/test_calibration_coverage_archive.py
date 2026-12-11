"""Coverage receipts qualify selection and survive restart and archive inspection."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from supervised_nmf import NMFClassifier
from supervised_nmf import evaluation
from supervised_nmf._calibration_report import _check_calibration_coverage_checkpoint
from test_worker_warning_reporting_regression import unobserved_projection_blocks


PROVISIONAL = "provisional_worker_warning_coverage"


def data(rows):
    block = [[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]]
    return np.tile(block, (rows // 4, 1)), np.tile([0, 1, 0, 1], rows // 4)


def model():
    return NMFClassifier(n_components=2, solver="spa", screening="none", classifier="logistic",
                         projection_solver="scipy", projection_batch_size=256,
                         projection_native_threads=1, random_state=5)


@pytest.fixture(scope="module")
@unobserved_projection_blocks()
def archive(tmp_path_factory):
    path = tmp_path_factory.mktemp("coverage-archive") / "cv.json"
    X, y = data(768)
    evaluation.calibration_search(model(), {"projection_workers": [2, 1]}, X, y, cv=3,
                                  threads=1, refit=False, checkpoint_path=path)
    return evaluation.load_calibration_report(path)


def store(path, report):
    report["fingerprint"] = evaluation._digest(report["identity"])
    report["checkpoint_sha256"] = evaluation._digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def test_coverage_archive_keeps_the_scores_and_qualified_winner(archive):
    provisional, eligible = archive["candidates"]
    assert [f["status"] for f in provisional["folds"]] == [PROVISIONAL] * 3
    assert [f["score"] for f in provisional["folds"]] == [f["score"] for f in eligible["folds"]]
    assert all(f["projection_warning_coverage"] == {"training": "incomplete", "validation": "no_handoff_observed"}
               for f in provisional["folds"])
    assert provisional["mean_score"] is None and not provisional["valid"] and eligible["valid"]
    assert archive["selected_candidate_index"] == 1
    assert archive["provisional_score_leader"] == {"index": 0, "mean_score": eligible["mean_score"]}


@pytest.mark.parametrize("mutation", [
    "missing_phase", "unknown_value", "missing_score", "never_entered", "valid_gap",
    "unobserved_nonconvergence", "denied_fit_receipt", "missing_fit_receipt", "unknown_fit_receipt",
    "unknown_validation", "wrong_leader", "wrong_reason", "unversioned",
])
def test_resealed_contradictory_coverage_is_rejected(tmp_path, archive, mutation):
    changed = deepcopy(archive)
    fold = changed["candidates"][0]["folds"][0]
    states = fold["projection_warning_coverage"]
    if mutation == "missing_phase":
        del states["validation"]
    elif mutation == "unknown_value":
        states["training"] = True
    elif mutation == "missing_score":
        del fold["score"]
    elif mutation == "never_entered":
        states["validation"] = "not_run"
    elif mutation == "valid_gap":
        fold["status"] = "valid"
    elif mutation == "unobserved_nonconvergence":
        fold["status"] = "nonconverged"
    elif mutation == "denied_fit_receipt":
        states.update(training="no_handoff_observed", validation="incomplete")
    elif mutation == "missing_fit_receipt":
        del fold["fitted_training_projection_worker_warning_coverage"]
    elif mutation == "unknown_fit_receipt":
        states["training"] = fold["fitted_training_projection_worker_warning_coverage"] = "unknown"
    elif mutation == "unknown_validation":
        states["validation"] = "unknown"
    elif mutation == "wrong_leader":
        changed["provisional_score_leader"]["index"] = 1
    elif mutation == "wrong_reason":
        changed["coverage_selection_reason"] = "insufficient_cv_warning_coverage"
    else:
        del changed["identity"]["projection_warning_policy"]
    path = tmp_path / "resealed.json"
    store(path, changed)
    with pytest.raises(ValueError):
        evaluation.load_calibration_report(path)


def test_partial_checkpoint_checks_completed_folds_before_resume(archive):
    partial = deepcopy(archive)
    partial["state"] = "calibrating"
    for key in ("coverage_selection_reason", "provisional_score_leader"):
        del partial[key]
    for candidate in partial["candidates"]:
        for key in ("valid", "invalid_fold_count", "mean_score", "fold_score_std", "mean_accuracy"):
            candidate.pop(key, None)
        candidate["folds"] = candidate["folds"][:1]
    _check_calibration_coverage_checkpoint(partial)
    del partial["candidates"][0]["folds"][0]["projection_warning_coverage"]["training"]
    with pytest.raises(ValueError):
        _check_calibration_coverage_checkpoint(partial)


def test_stable_stock_fit_coverage_is_checked_at_read_and_resume(tmp_path):
    path = tmp_path / "ordinary.json"
    X, y = data(32)
    estimator = model().set_params(projection_workers=1)
    args = dict(cv=2, scoring="balanced_accuracy", threads=1, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(estimator, {}, X, y, **args).report
    assert evaluation.load_calibration_report(path) == report
    fold = report["candidates"][0]["folds"][0]
    assert fold["fitted_training_projection_worker_warning_coverage"] == "no_handoff_observed"
    fold["diagnostics"]["training_projection_worker_warning_coverage"] = "incomplete"
    store(path, report)
    with pytest.raises(ValueError, match="fit diagnostics disagree"):
        evaluation.load_calibration_report(path)
    with pytest.raises(ValueError, match="fit diagnostics disagree"):
        evaluation.calibration_search(estimator, {}, X, y, **args)


class ChangesFitReceiptDuringPrediction(NMFClassifier):
    def predict(self, X):
        labels = super().predict(X)
        self.training_projection_worker_warning_coverage_ = "incomplete"
        return labels


def test_later_callback_diagnostics_leave_the_original_fit_receipt_intact(tmp_path):
    X, y = data(32)
    path = tmp_path / "callback.json"
    estimator = ChangesFitReceiptDuringPrediction(**model().set_params(projection_workers=1).get_params())
    report = evaluation.calibration_search(estimator, {}, X, y, cv=2, scoring="balanced_accuracy",
                                           threads=1, refit=False, checkpoint_path=path).report
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "valid"
        assert fold["fitted_training_projection_worker_warning_coverage"] == "no_handoff_observed"
        assert fold["diagnostics"]["training_projection_worker_warning_coverage"] == "no_handoff_observed"
    assert evaluation.load_calibration_report(path) == report


@unobserved_projection_blocks()
def test_refit_gap_preserves_evidence_through_retries(tmp_path):
    # Each fold fits and predicts on 256 rows in the caller. Only the
    # full-training fit crosses the 512-row SPA process-dispatch threshold.
    X, y = data(512)
    path = tmp_path / "refit.json"
    estimator = model().set_params(projection_workers=2)
    for trial in range(2):
        with pytest.warns(evaluation.CalibrationFallbackWarning):
            report = evaluation.calibration_search(estimator, {}, X, y, cv=2, threads=1,
                                                   refit=True, checkpoint_path=path).report
        _check_calibration_coverage_checkpoint(report)
        assert report["final_fit_attempt_start_index"] == 2 * trial
        assert [a["status"] for a in report["final_fit_attempts"]] == [PROVISIONAL, "fallback"] * (trial + 1)
        assert report["coverage_selection_reason"] == "insufficient_refit_warning_coverage"
        assert report["is_fallback"] and report["selected_candidate_index"] is None
    broken = deepcopy(report)
    broken["final_fit_attempts"][-2]["status"] = "nonconverged"
    with pytest.raises(ValueError, match="convergence check"):
        _check_calibration_coverage_checkpoint(broken)
    broken = deepcopy(report)
    broken["final_fit_attempt_start_index"] = 0
    with pytest.raises(ValueError, match="ranked refit attempts"):
        _check_calibration_coverage_checkpoint(broken)
    broken = deepcopy(report)
    broken["final_fit_attempts"][-2]["diagnostics"]["training_projection_worker_warning_coverage"] = "no_handoff_observed"
    with pytest.raises(ValueError, match="fit diagnostics disagree"):
        _check_calibration_coverage_checkpoint(broken)
    broken = deepcopy(report)
    broken["final_fit_attempts"][-1]["projection_warning_coverage"]["training"] = "not_run"
    with pytest.raises(ValueError, match="majority fallback"):
        _check_calibration_coverage_checkpoint(broken)

    # A fallback carrying the same index would overwrite the provisional
    # refit when reconstructing the current pass's coverage summary.
    for fields in ({"candidate_index": 0}, {"parameters": {}}, {"candidate_index": 0, "parameters": {}}):
        broken = deepcopy(report)
        broken["final_fit_attempts"][-1].update(fields)
        if "candidate_index" in fields:
            broken.update(provisional_score_leader=None, coverage_selection_reason=None)
        store(path, broken)
        with pytest.raises(ValueError, match="majority fallback"):
            evaluation.calibration_search(estimator, {}, X, y, cv=2, threads=1,
                                          refit=True, checkpoint_path=path)


def test_genuine_historical_coverage_is_not_reconstructed():
    path = Path(__file__).with_name("fixtures") / "calibration_legacy_score" / "genuine-4x4.json"
    archived = json.loads(path.read_bytes())
    assert "projection_warning_policy" not in archived["identity"]
    assert evaluation.load_calibration_report(path) == archived
