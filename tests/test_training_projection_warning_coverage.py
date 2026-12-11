"""Training evidence survives a later serial query and calibration selection."""

import os
import pickle

import numpy as np
import pytest

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import (
    CalibrationFallbackWarning, calibration_search, evaluate_classifier, format_evaluation_summary,
    load_calibration_report,
)
from test_worker_warning_reporting_regression import _SAMPLES, _issuer_pids, _warning_solver
from test_worker_warning_reporting_regression import unobserved_projection_blocks


def _model(workers):
    return NMFClassifier(n_components=2, solver="spa", screening="none", classifier="logistic",
                         projection_solver="scipy", projection_workers=workers,
                         projection_batch_size=256, projection_native_threads=1, random_state=7)


def _data():
    return np.tile(_SAMPLES, (192, 1)), np.tile([0, 1, 0, 1], 192)


class OwnsCoverageProperty(NMFClassifier):
    @property
    def training_projection_worker_warning_coverage_(self):
        raise AssertionError("subclass diagnostic property was accessed")


class OwnsCoverageAssignment(NMFClassifier):
    def __setattr__(self, name, value):
        if name == "training_projection_worker_warning_coverage_":
            raise AssertionError("subclass assignment was invoked")
        return super().__setattr__(name, value)


class WritesOwnCoverage(NMFClassifier):
    def fit(self, X, y):
        super().fit(X, y)
        self.training_projection_worker_warning_coverage_ = "no_handoff_observed"
        return self


def test_subclass_display_cannot_qualify_a_process_or_historical_fit():
    X, y = _data()
    fitted = WritesOwnCoverage(**_model(2).get_params()).fit(X, y)
    assert fitted.training_projection_worker_warning_coverage_ == "no_handoff_observed"
    for expected in ("incomplete", "unknown"):
        report = evaluate_classifier(fitted, X[:32], y[:32])
        assert report["diagnostics"]["training_projection_worker_warning_coverage"] == expected
        assert report["status"] == "provisional_worker_warning_coverage"
        vars(fitted.decomposition_).pop("_classifier_training_warning_coverage", None)


@pytest.mark.parametrize("owner", [OwnsCoverageProperty, OwnsCoverageAssignment])
def test_subclass_owns_its_coverage_attribute(owner):
    X, y = _data()
    model = owner(**_model(2).get_params()).fit(X, y)
    for fitted, expected in ((model, "incomplete"), (pickle.loads(pickle.dumps(model)), "incomplete")):
        report = evaluate_classifier(fitted, X[:32], y[:32])
        assert report["status"] == "provisional_worker_warning_coverage"
        assert report["diagnostics"]["training_projection_worker_warning_coverage"] == expected
    model.fit(X[:32], y[:32])
    assert evaluate_classifier(model, X[:32], y[:32])["status"] == "valid"


@pytest.mark.parametrize("failure", [False, True])
def test_predict_callback_can_refit_after_computing_the_original_outputs(failure):
    X, y = _data()
    model = _model(2).fit(X, y)
    predict = model.predict_with_probabilities

    def refit_after_prediction(query):
        result = predict(query)
        model.fit(X[:32], y[:32])
        if failure:
            raise FloatingPointError("later numerical error")
        return result

    model.predict_with_probabilities = refit_after_prediction
    report = evaluate_classifier(model, X[:32], y[:32])
    assert report["diagnostics"]["training_projection_worker_warning_coverage_at_entry"] == "incomplete"
    assert report["diagnostics"]["training_projection_worker_warning_coverage"] == "no_handoff_observed"
    assert report["status"] == ("failed" if failure else "provisional_worker_warning_coverage")
    if failure:
        assert report["error_type"] == "FloatingPointError"


def test_training_worker_warning_is_qualified_after_serial_query_and_pickle(tmp_path):
    X, y = _data()
    directory = tmp_path / "issuer"
    model = _model(2).set_params(projection_solver=_warning_solver(directory)).fit(X, y)
    assert _issuer_pids(directory) - {os.getpid()}
    assert model.training_projection_worker_warning_coverage_ == "incomplete"
    model.set_params(projection_solver="scipy", projection_workers=1)
    model.decomposition_.set_params(projection_solver="scipy", projection_workers=1)
    restored = pickle.loads(pickle.dumps(model))
    report = evaluate_classifier(restored, X[:32], y[:32])
    assert report["status"] in ("provisional_nonconvergence", "provisional_worker_warning_coverage")
    assert report["diagnostics"]["training_projection_worker_warning_coverage"] == "incomplete"
    assert "projection_worker_warning_coverage" not in report["diagnostics"]
    assert "| Training projection | passed |" not in format_evaluation_summary(report)
    del restored.training_projection_worker_warning_coverage_
    legacy = evaluate_classifier(restored, X[:32], y[:32])
    assert legacy["diagnostics"]["training_projection_worker_warning_coverage"] == "unknown"
    assert legacy["status"] in ("provisional_nonconvergence", "provisional_worker_warning_coverage")
    assert legacy["predictions"] == report["predictions"]
    restored.fit(X[:32], y[:32])
    assert restored.training_projection_worker_warning_coverage_ == "no_handoff_observed"
    assert evaluate_classifier(restored, X[:32], y[:32])["status"] == "valid"


@pytest.mark.parametrize("final_only", [False, True], ids=["asymmetric-folds", "full-refit-only"])
@unobserved_projection_blocks()
def test_selection_requires_phase_evidence_and_preserves_scored_provisional_leader(tmp_path, final_only):
    X, y = _data()
    cut = 384 if final_only else 256
    left, right = np.arange(cut), np.arange(cut, len(y))
    kwargs = dict(cv=2, folds=[(right, left), (left, right)], threads=1)
    path = tmp_path / "cv.json"
    grid = {"projection_workers": [2, 1]}
    cv = calibration_search(_model(2), grid, X, y, refit=False, checkpoint_path=path, **kwargs).report
    assert load_calibration_report(path)["candidates"] == cv["candidates"]
    score = cv["candidates"][0]["folds"][0]["score"]
    assert all(f["score"] == score for c in cv["candidates"] for f in c["folds"])
    assert cv["selected_candidate_index"] == (0 if final_only else 1)
    expected_leader = {"index": 0, "mean_score": score}
    assert cv["provisional_score_leader"] == (None if final_only else expected_leader)
    if not final_only:
        assert [f["projection_warning_coverage"] for f in cv["candidates"][0]["folds"]] == [
            {"training": "incomplete", "validation": "no_handoff_observed"},
            {"training": "no_handoff_observed", "validation": "incomplete"},
        ]
    completed = calibration_search(_model(2), grid, X, y, refit=True, **kwargs).report
    assert completed["selected_candidate_index"] == 1 and not completed["is_fallback"]
    assert completed["provisional_score_leader"] == expected_leader
    assert [a["status"] for a in completed["final_fit_attempts"]] == (
        ["provisional_worker_warning_coverage", "valid"] if final_only else ["valid"])
    with pytest.warns(CalibrationFallbackWarning):
        fallback = calibration_search(_model(2), {}, X, y, refit=True, **kwargs)
    assert fallback.report["is_fallback"] and fallback.report["selected_candidate_index"] is None
    assert fallback.report["coverage_selection_reason"] == (
        "insufficient_refit_warning_coverage" if final_only else "insufficient_cv_warning_coverage")
    assert fallback.report["provisional_score_leader"] == expected_leader
