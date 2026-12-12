"""Calibration evidence for the bounded matrix-free SVM correction."""

from copy import deepcopy
import json
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import _svm_quality, _svm_wide
from supervised_nmf.evaluation import (
    _digest, calibration_search, comparison_models, evaluate_classifier,
    format_evaluation_summary, load_calibration_report,
)


@pytest.fixture(autouse=True)
def _serial():
    with threadpool_limits(limits=1):
        yield


def _search(path, *, nested=False, weights=None, cap=np.int64(300), grid=None, refit=False):
    # Two distinct rows give a well-conditioned active quadratic whose
    # slope and intercept require more than one LSQR iteration from zero.
    X = np.zeros((24, 127 if nested else 128))
    y = np.tile([0, 1], 12)
    X[:, 0] = 1. + 2.*y
    models = comparison_models(classifier="linear_svm", random_state=13, svm_max_iter=cap,
                               svm_class_weight=weights, svm_policy="recover")
    model = models["raw_linear_svm"][0].set_params(linear_svm__C=.125)
    if nested:
        # The fitted head sees an extra constant column and its own bias.
        model = Pipeline([("features", PolynomialFeatures(degree=1)), ("inner", model)])

    def run():
        return calibration_search(model, grid or {}, X, y, cv=2, threads=1, refit=refit, checkpoint_path=path).report

    return run, model, X, y


def _premature_stop(monkeypatch, *, interrupt=None, remaining=None):
    fit = LinearSVC.fit
    calls = []

    def stopped(head, rows, *args, **kwargs):
        calls.append(len(rows))
        if len(calls) == interrupt:
            raise KeyboardInterrupt
        fit(head, rows, *args, **kwargs)
        head.coef_.fill(0.)
        head.intercept_.fill(0.)
        if remaining is not None:
            head.n_iter_ = int(head.max_iter) - remaining
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    return calls


def _first(report):
    return report["candidates"][0]["folds"][0]["diagnostics"]


def _reject(path, report, run, *, partial=False):
    report["checkpoint_sha256"] = _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    altered = json.dumps(report, allow_nan=False).encode()
    path.write_bytes(altered)
    if not partial:
        with pytest.raises(ValueError):
            load_calibration_report(path)
    with pytest.raises(ValueError):
        run()
    assert path.read_bytes() == altered


def _recost(info):
    # Recompute the work too, so a bad dimension or inner count cannot
    # be rejected solely because we forgot to update the cost.
    n, p = info["repair_shape"]
    repair = info["repair"]
    repair["work"] = _svm_wide.new_trial(n, p)["work"] + sum(
        _svm_wide._round_cost(n, p, *entry) for entry in repair["rounds"])


def test_verified_nested_wide_fit_binds_method_shape_work_and_numpy_cap(monkeypatch, tmp_path):
    calls = _premature_stop(monkeypatch)
    path = tmp_path / "nested.json"
    run, model, X, y = _search(path, nested=True)
    report = run()
    assert load_calibration_report(path) == report == run()
    assert report["identity"]["svm_evidence_version"] == 3
    assert report["selected_candidate_index"] == 0
    for fold in report["candidates"][0]["folds"]:
        diagnostics = fold["diagnostics"]
        assert diagnostics["n_features_in"] == 127
        assert diagnostics["svm_input_width"] == 128 and diagnostics["svm_max_iter"] == 300
        info = diagnostics["svm_diagnostics"]
        assert info["repair_shape"] == [12, 129] and info["source"] == "refinement"
        repair = info["repair"]
        assert repair["method"] == "active_set_lsqr" and repair["outcome"] == "verified"
        assert repair["steps"] == len(repair["rounds"]) == 1
        assert repair["rounds"][0][0] == 12 and repair["rounds"][0][1] > 1
        assert 0 < repair["work"] <= 128_000_000

    for change in ("work", "steps", "active", "iterations", "backtracks", "final_backtrack", "method", "width",
                   "allowance", "over_cap", "source", "outcome", "version"):
        altered = deepcopy(report)
        diagnostics = _first(altered)
        info = diagnostics["svm_diagnostics"]
        repair = info["repair"]
        if change == "work":
            repair["work"] -= 1
        elif change == "steps":
            repair["steps"] = True
        elif change in ("active", "iterations", "backtracks", "final_backtrack"):
            entry = repair["rounds"][0]
            if change == "active":
                entry[0] = 13
            elif change == "iterations":
                entry[1] = 0
            else:
                entry[2] = -1 if change == "backtracks" else 1
            _recost(info)
        elif change == "method":
            info["repair"] = dict(method="active_set_svd", outcome="verified", steps=1)
        elif change == "width":
            info["repair_shape"][1] += 1
            _recost(info)
        elif change == "allowance":
            diagnostics["svm_max_iter"] += 1
        elif change == "over_cap":
            # One round fits in this allowance. Its inner iterations do not.
            diagnostics["classifier_n_iter"] = info["native_iterations"] = 299
        elif change == "source":
            info["source"] = "liblinear"
        elif change == "outcome":
            repair["outcome"] = "unverified"
        else:
            altered["identity"]["svm_evidence_version"] = 2
            altered["identity"].pop("svm_raw_input_width")
            altered["fingerprint"] = _digest(altered["identity"])
            for fold in altered["candidates"][0]["folds"]:
                fold["diagnostics"].pop("svm_input_width")
                fold["diagnostics"].pop("svm_max_iter")
                fold["diagnostics"].pop("svm_positive_rows")
        _reject(path, altered, run)
    assert calls == [12, 12]
    model.fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    summary = format_evaluation_summary(evaluate_classifier(model, X, y))
    assert all(word in summary for word in ("active_set_lsqr", "inner iterations", "work units"))


@pytest.mark.parametrize("weights", [{0: np.float64(0.), 1: 1.},
                                      {np.int64(0): 0., np.int64(1): 1.},
                                      {np.int32(0): np.float32(-0.)},
                                      {np.float32(-0.): 0., np.float64(1.): 1.}])
def test_wide_repair_budget_uses_retained_rows(monkeypatch, tmp_path, weights):
    _premature_stop(monkeypatch)
    path = tmp_path / "weighted.json"
    run, _, X, y = _search(path, weights=weights)
    y[:] = np.tile([0, 0, 1], 8)
    X[:, 0] = 1. + 2.*y
    report = run()
    assert report == load_calibration_report(path) == run()
    info = _first(report)["svm_diagnostics"]
    assert info["repair_shape"] == [4, 129]
    assert info["repair"]["rounds"][0][0] == _first(report)["svm_positive_rows"] == 4
    for forged in (8, 12):
        info["repair_shape"][0] = forged
        _recost(info)
        _reject(path, report, run)
        # Even a coordinated edit must respect the declared class weights.
        _first(report)["svm_positive_rows"] = forged
        _reject(path, report, run)
        _first(report)["svm_positive_rows"] = 4


@pytest.mark.parametrize("case", ["iteration_limit", "arithmetic", "no_progress"])
def test_failed_wide_repair_preserves_warning_and_native_source(monkeypatch, tmp_path, case):
    _premature_stop(monkeypatch, remaining=1 if case == "iteration_limit" else None)
    if case == "arithmetic":
        def failed(*args, **kwargs):
            raise FloatingPointError("failure before the first round")
        monkeypatch.setattr(_svm_quality, "wide_proposal", failed)
    elif case == "no_progress":
        monkeypatch.setattr(_svm_wide, "_increment", lambda *args: (None, 0, 0))
    path = tmp_path / "failed.json"
    run, *_ = _search(path)
    report = run()
    assert report == load_calibration_report(path) == run()
    assert report["selected_candidate_index"] is None
    diagnostics = _first(report)
    info = diagnostics["svm_diagnostics"]
    repair = info["repair"]
    assert info["status"] == "unqualified" and info["source"] == "liblinear"
    assert not diagnostics["classifier_converged"] and diagnostics["classifier_convergence_warnings"]
    assert repair["outcome"] == ("unverified" if case == "arithmetic" else case)
    if case == "iteration_limit":
        assert repair["rounds"][0][1] == 1 and info["native_iterations"] == 299
        extra = deepcopy(report)
        extra_info = _first(extra)["svm_diagnostics"]
        extra_info["repair"].update(outcome="no_progress", steps=2)
        extra_info["repair"]["rounds"].append([12, 0, 0])
        _recost(extra_info)
        _reject(path, extra, run)
        diagnostics["classifier_n_iter"] = info["native_iterations"] = 298
    elif case == "arithmetic":
        assert info["triggers"][-1] == "unverifiable" and repair["rounds"] == []
        repair["outcome"] = "ill_conditioned"
    else:
        assert repair["rounds"] == [[12, 0, 0]]
        repair["outcome"] = "unverified"
    _reject(path, report, run)


def test_interrupted_wide_cv_rejects_forged_work_before_fitting(monkeypatch, tmp_path):
    calls = _premature_stop(monkeypatch, interrupt=2)
    path = tmp_path / "partial.json"
    run, *_ = _search(path)
    with pytest.raises(KeyboardInterrupt):
        run()
    saved = path.read_bytes()
    interrupted = json.loads(saved)
    assert len(interrupted["candidates"][0]["folds"]) == 1
    _first(interrupted)["svm_diagnostics"]["repair"]["work"] += 1
    _reject(path, interrupted, run, partial=True)
    assert calls == [12, 12]
    path.write_bytes(saved)
    completed = run()
    assert calls == [12, 12, 12]
    assert completed == load_calibration_report(path) == run()
    assert _first(completed) == _first(json.loads(saved))


@pytest.mark.parametrize("refit", [False, True])
def test_interrupted_nested_search_binds_every_candidate_before_resume(monkeypatch, tmp_path, refit):
    calls = _premature_stop(monkeypatch, interrupt=5 if refit else 4)
    path = tmp_path / "ranked.json"
    key = "inner__linear_svm__C"
    run, *_ = _search(path, nested=True, grid={key: [.125, .25]}, refit=refit)
    with pytest.raises(KeyboardInterrupt):
        run()
    saved = path.read_bytes()
    before = calls.copy()
    for change in ("removed", "parameters", "index"):
        altered = json.loads(saved)
        candidates = altered["candidates"]
        if change == "removed":
            candidates.pop()
        elif change == "parameters":
            candidates[1]["parameters"][key] = .5
        else:
            candidates[1]["index"] = 0
        _reject(path, altered, run, partial=True)
    if refit:
        altered = json.loads(saved)
        altered["pending_final_fit"] = dict(candidate_index=0, parameters={key: .125},
                                            projection_warning_coverage={"training": "not_run"},
                                            diagnostics=_first(altered))
        _reject(path, altered, run, partial=True)
    assert calls == before
    path.write_bytes(saved)
    completed = run()
    assert len(calls) == len(before) + 1
    assert [c["parameters"][key] for c in completed["candidates"]] == [.125, .25]
    assert all(c["valid"] for c in completed["candidates"])
    if refit:
        info = completed["final_fit_attempts"][0]["diagnostics"]["svm_diagnostics"]
        assert info["repair"]["outcome"] == "verified"
        info["repair"]["rounds"][-1][2] = 1
        _recost(info)
        _reject(path, completed, run, partial=True)
        assert len(calls) == len(before) + 1
    else:
        assert load_calibration_report(path) == completed == run()


def test_failed_verification_needs_a_full_step(monkeypatch, tmp_path):
    _premature_stop(monkeypatch)
    monkeypatch.setattr(_svm_quality, "_verified", lambda *args: False)
    path = tmp_path / "unverified.json"
    run, *_ = _search(path)
    report = run()
    assert report == load_calibration_report(path) == run()
    info = _first(report)["svm_diagnostics"]
    assert info["repair"]["outcome"] == "unverified" and "unverifiable" not in info["triggers"]
    info["repair"]["rounds"][-1][2] = 1
    _recost(info)
    _reject(path, report, run)


@pytest.mark.parametrize("status", ["native", "dual", "native_warning"])
def test_v3_native_only_fits_bind_width_and_numpy_cap(monkeypatch, tmp_path, status):
    path = tmp_path / "native.json"
    run, model, X, y = _search(path, nested=status == "dual")
    X[:, 0] = 2.*y - 1.
    if status == "dual":
        model.set_params(inner__linear_svm__dual="auto")
    else:
        model.set_params(linear_svm__svm_policy="direct")
    if status == "native_warning":
        fit = LinearSVC.fit

        def warned(head, *args, **kwargs):
            result = fit(head, *args, **kwargs)
            warnings.warn("upstream convergence warning", ConvergenceWarning)
            return result

        monkeypatch.setattr(LinearSVC, "fit", warned)
    report = run()
    assert report == load_calibration_report(path) == run()
    assert report["identity"]["svm_raw_input_width"] == X.shape[1]
    diagnostics = _first(report)
    assert diagnostics["svm_max_iter"] == 300 and diagnostics["svm_input_width"] == 128
    assert diagnostics["svm_diagnostics"]["status"] == status
    assert diagnostics["svm_diagnostics"]["repair"] is None
    altered = deepcopy(report)
    forged = _first(altered)
    forged["classifier_n_iter"] = forged["svm_diagnostics"]["native_iterations"] = 301
    _reject(path, altered, run)
    if status == "dual":
        diagnostics["svm_diagnostics"]["auto_shape"][1] += 1
    else:
        diagnostics.update(n_features_in=129, n_selected_features=129, svm_input_width=129)
    _reject(path, report, run)


def test_unsupported_candidate_cannot_claim_terminal_svm_evidence(tmp_path):
    path = tmp_path / "mixed.json"
    run, *_ = _search(path, grid={"linear_svm__dual": [False, True]})
    report = run()
    assert report == load_calibration_report(path) == run()
    for field in ("svm_diagnostics", "svm_input_width", "svm_max_iter"):
        altered = deepcopy(report)
        unsupported = altered["candidates"][1]["folds"][0]["diagnostics"]
        assert field not in unsupported
        unsupported[field] = _first(report)[field]
        _reject(path, altered, run)


@pytest.mark.parametrize("backtrack", [False, True])
def test_work_limit_requires_a_blocked_round_or_backtrack(monkeypatch, tmp_path, backtrack):
    # At n=1500, p=500, after 28 inner iterations there is room for one
    # backtrack but no new round. Exhausting the cap changes which exits
    # are possible. Exercise both via the actual proposal and report paths.
    _premature_stop(monkeypatch, remaining=28 if backtrack else 29)
    path = tmp_path / "work.json"
    _, model, *_ = _search(path)
    X = np.zeros((3000, 499))
    y = np.tile([0, 1], 1500)
    X[:, 0] = 2.*y - 1.

    def increment(*args):
        delta = np.zeros(500)
        delta[0] = .1
        return delta, 7, 28

    monkeypatch.setattr(_svm_wide, "_increment", increment)
    if backtrack:
        monkeypatch.setattr(_svm_quality, "_improves", lambda *args: False)

    def run():
        return calibration_search(model, {}, X, y, cv=2, threads=1, refit=False, checkpoint_path=path).report

    report = run()
    assert report == load_calibration_report(path) == run()
    diagnostics = _first(report)
    info = diagnostics["svm_diagnostics"]
    assert info["repair_shape"] == [1500, 500]
    repair = info["repair"]
    assert repair["outcome"] == "work_limit" and repair["rounds"] == [[1500, 28, int(backtrack)]]
    repair["rounds"][0][2] = 0
    diagnostics["classifier_n_iter"] = info["native_iterations"] = 272
    _recost(info)
    assert repair["work"] == 123_644_000
    _reject(path, report, run)


def test_work_limit_at_round_and_backtrack_ceilings():
    for n, p, rounds in ((1431, 200, [[1431, 1, 0] for _ in range(24)]), (1500, 500, [[1500, 1, 15]])):
        repair = _svm_wide.new_trial(n, p)
        repair.update(outcome="work_limit", steps=len(rounds), rounds=rounds)
        info = dict(repair=repair, repair_shape=[n, p])
        _recost(info)
        # The 24th round has room to backtrack. In the second case all
        # 15 backtracks have already run and no inner iterations remain.
        with pytest.raises(ValueError, match="work limit"):
            _svm_wide.validate_wide(repair, n, p, remaining=25 if len(rounds) == 24 else 1)
        if len(rounds) == 24:
            rounds[-1][2] = 3
            _recost(info)
            assert _svm_wide.validate_wide(repair, n, p, remaining=24) == 24
        else:
            assert _svm_wide.validate_wide(repair, n, p, remaining=2) == 1
