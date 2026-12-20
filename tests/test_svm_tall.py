"""Recovery of narrow SVM fits whose full augmented design exceeds the SVD cap."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import _svm_quality as quality, _svm_tall as tall
from supervised_nmf.evaluation import (
    _digest, calibration_search, comparison_models, load_calibration_report,
)


@pytest.fixture(autouse=True)
def serial():
    with threadpool_limits(1):
        yield


def _design(n=9902, filler=4.):
    # 99 features + bias. At unit slope just the first pair is on the
    # hinge. With unit weights the minimizer is 4/5 if the rest stay out.
    y = np.tile([-1, 1], n//2)
    X = np.zeros((n, 99))
    X[:, 0] = filler*y
    X[:2, 0] = y[:2]
    return X, y


def _head(slope=1., remaining=100):
    head = LinearSVC(dual=False, tol=1.e-6, max_iter=remaining+1)
    head.classes_ = np.array([-1, 1])
    head.coef_ = np.zeros((1, 99))
    head.coef_[0, 0] = slope
    head.intercept_ = np.zeros(1)
    head.n_iter_ = 1
    return head


@pytest.mark.parametrize("slope", [1., 1.25])
@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
def test_verified_tall_svd_with_empty_or_boundary_active_set(monkeypatch, slope, layout):
    X, y = _design()
    head = _head(slope)
    original = sparse.csr_matrix.toarray

    def constrained(rows, *args, **kwargs):
        assert rows.shape[0] <= 2
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", constrained)
    quality.check_svm(head, layout(X), y, policy="recover")
    info = head.svm_diagnostics_
    repair = info["repair"]
    assert info["status"] == "recovered" and info["repair_shape"] == [9902, 100]
    assert repair["rounds"][0][0] == (2 if slope == 1. else 0)
    assert repair["rounds"][-1] == [2, 0]
    assert repair["outcome"] == "verified"
    tall.validate_tall(repair, 9902, 100, 100, False)
    np.testing.assert_allclose(head.coef_[0], np.r_[.8, np.zeros(98)], atol=1.e-14)
    assert abs(head.intercept_[0]) < 1.e-14


def test_weighted_boundary_and_direct_policy():
    X, y = _design()
    weights = np.ones(len(y))
    weights[:2] = .5
    for dropped in (0, 2):
        head = _head()
        weights[len(y)-dropped:] = 0.
        quality.check_svm(head, X, y, policy="recover", sample_weight=weights)
        info = head.svm_diagnostics_
        assert info["repair_shape"] == [9902-dropped, 100]
        assert info["repair"]["method"] == ("active_set_svd" if dropped else "tall_active_set_svd")
        assert head.coef_[0, 0] == pytest.approx(2./3.)
    head = _head()
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="direct")
    assert head.svm_diagnostics_["repair"] is None and head.coef_[0, 0] == 1.


@pytest.mark.parametrize("remaining,outcome", [(1, "iteration_limit"), (2, "size_limit")])
def test_tall_growth_stops_before_densifying_and_preserves_model(monkeypatch, remaining, outcome):
    X, y = _design(filler=1.2499)
    X = sparse.csr_matrix(X)
    original = sparse.csr_matrix.toarray

    def constrained(rows, *args, **kwargs):
        assert rows.shape[0] == 2
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", constrained)
    head = _head(remaining=remaining)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="recover")
    repair = head.svm_diagnostics_["repair"]
    assert repair["outcome"] == outcome and repair["rounds"] == [[2, 0]]
    assert repair["blocked_rows"] == (None if remaining == 1 else len(y))
    assert head.coef_[0, 0] == 1. and not head.intercept_.any()
    tall.validate_tall(repair, len(y), 100, remaining, False)


def test_tall_backtracking_and_verification_failure(monkeypatch):
    X, y = _design()
    X[2:42, 0] = 1.125*y[2:42]
    head = _head()
    quality.check_svm(head, X, y, policy="recover")
    repair = head.svm_diagnostics_["repair"]
    assert repair["rounds"][0][1] > 0 and repair["rounds"][-1] == [42, 0]
    assert repair["outcome"] == "verified"
    tall.validate_tall(repair, len(y), 100, 100, False)
    expected = 2.*(2.+40.*1.125)/(1.+2.*(2.+40.*1.125**2))
    assert head.coef_[0, 0] == pytest.approx(expected)
    monkeypatch.setattr(quality, "_verified", lambda *args: False)
    head = _head()
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="recover")
    assert head.coef_[0, 0] == 1. and head.svm_diagnostics_["repair"]["outcome"] == "unverified"


@pytest.mark.parametrize("n,active", [(32000, 2), (9902, 9000)])
def test_work_refusal_before_setup_or_before_solve(n, active, monkeypatch):
    X, y = _design(n)
    X[:active, 0] = y[:active]
    head = _head()
    monkeypatch.setattr(quality, "lstsq", lambda *args, **kw: pytest.fail("over budget"))
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="recover")
    repair = head.svm_diagnostics_["repair"]
    assert repair["outcome"] == "work_limit" and not repair["steps"]
    assert repair["blocked_rows"] == (None if n == 32000 else active)
    tall.validate_tall(repair, n, 100, 100, False)
    with pytest.raises(ValueError):
        tall.validate_tall(dict(repair, work=repair["work"]+1), n, 100, 100, False)


@pytest.mark.parametrize("n,back,blocked", [(29900, 0, None), (28000, 1, 42)])
def test_work_exhaustion_during_and_after_line_search(n, back, blocked):
    X, y = _design(n)
    X[2:42, 0] = 1.125*y[2:42]
    head = _head()
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="recover")
    repair = head.svm_diagnostics_["repair"]
    assert repair["outcome"] == "work_limit" and repair["rounds"] == [[2, back]]
    assert repair["blocked_rows"] == blocked and head.coef_[0, 0] == 1.
    tall.validate_tall(repair, n, 100, 100, False)
    with pytest.raises(ValueError):
        tall.validate_tall(dict(repair, blocked_rows=n), n, 100, 100, False)


def test_tall_numerical_failure_keeps_native_head(monkeypatch):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError

    X, y = _design()
    head = _head()
    monkeypatch.setattr(quality, "lstsq", fail)
    with pytest.warns(ConvergenceWarning, match="could not be verified"):
        quality.check_svm(head, X, y, policy="recover")
    info = head.svm_diagnostics_
    assert info["triggers"] == ["descent", "unverifiable"]
    assert info["repair"]["outcome"] == "unverified" and head.coef_[0, 0] == 1.
    tall.validate_tall(info["repair"], len(y), 100, 100, True)


def _reseal(path, report):
    report["checkpoint_sha256"] = _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


@pytest.mark.parametrize("refit", [False, True])
def test_tall_calibration_rechecks_admissions_and_refits(monkeypatch, tmp_path, refit):
    X, y = _design()
    n = len(y)
    X, y = np.tile(X, (2, 1)), np.tile(y, 2)
    first, second = np.arange(n), np.arange(n, 2*n)
    path = tmp_path / "tall.json"
    fit = LinearSVC.fit

    def stopped(head, X, y, **kwargs):
        fit(head, X, y, **kwargs)
        head.coef_.fill(0.)
        head.coef_[0, 0] = 1.
        head.intercept_.fill(0.)
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    model = comparison_models(classifier="linear_svm", svm_policy="recover",
                              svm_tol=1.e-6, random_state=0)["raw_linear_svm"][0]

    def run():
        return calibration_search(model, {}, X, y, folds=[(first, second), (second, first)],
                                  checkpoint_path=path, refit=refit, threads=1).report

    report = run()
    assert report["identity"]["svm_evidence_version"] == 5
    assert report["selected_candidate_index"] == 0
    if not refit:
        assert load_calibration_report(path) == report
    assert run()["candidates"] == report["candidates"]
    if not refit:
        # Version 4 debited the probe before the first solve. This
        # small active set still fit, so the old report remains readable.
        old = deepcopy(report)
        old["identity"]["svm_evidence_version"] = 4
        old["fingerprint"] = _digest(old["identity"])
        for fold in old["candidates"][0]["folds"]:
            trial = fold["diagnostics"]["svm_diagnostics"]["repair"]
            assert trial.pop("centered") == "not_run"
            trial["work"] += 32*n*100
        _reseal(path, old)
        before = path.read_bytes()
        assert load_calibration_report(path) == old
        with pytest.raises(ValueError, match="incompatible"):
            run()
        assert path.read_bytes() == before
    for mutation in ("work", "active", "empty", "steps", "backtrack", "refusal", "method", "version"):
        changed = deepcopy(report)
        row = changed["final_fit_attempts"][0] if refit else changed["candidates"][0]["folds"][0]
        info = row["diagnostics"]["svm_diagnostics"]
        trial = info["repair"]
        assert trial["outcome"] == "verified" and trial["method"] == "tall_active_set_svd"
        if mutation == "work":
            trial["work"] += 1
        elif mutation == "active":
            trial["rounds"][0][0] = True
        elif mutation == "empty":
            trial["work"] -= trial["rounds"][0][0]*info["repair_shape"][1]**2
            trial["rounds"][0][0] = 0
        elif mutation == "steps":
            trial["steps"] = True
        elif mutation == "backtrack":
            trial["rounds"][-1][1] = 1
            trial["work"] += info["repair_shape"][0]*(2*info["repair_shape"][1]+4)
        elif mutation == "refusal":
            trial["blocked_rows"] = 0
        elif mutation == "method":
            info["repair"] = dict(method="active_set_svd", steps=1, outcome="verified")
        else:
            changed["identity"]["svm_evidence_version"] = 3
            changed["fingerprint"] = _digest(changed["identity"])
        _reseal(path, changed)
        before = path.read_bytes()
        if not refit:
            with pytest.raises(ValueError):
                load_calibration_report(path)
        with pytest.raises(ValueError):
            run()
        assert path.read_bytes() == before


def _collapsed_design(active):
    X, y = _design(10000, filler=256.)
    t = 2.**-20
    X[:active, 0] = t*y[:active]
    # A varying offset column is balanced within each pair. The corrected
    # active scores are below sqrt(eps), while the native scores exceed it.
    X[:, 1] = np.tile([1., 1., 1.25, 1.25], 2500)
    return X, y, t


@pytest.mark.parametrize("active", [5258, 5260])
@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
def test_centered_verification_charged_at_the_ceiling(monkeypatch, active, layout):
    from supervised_nmf import _svm_center as center

    X, y, t = _collapsed_design(active)
    head = _head(slope=16.)
    before = head.coef_.copy()
    entered = []
    columns = center._columns

    def track(*args):
        entered.append(True)
        return columns(*args)

    monkeypatch.setattr(center, "_columns", track)
    if active == 5258:
        quality.check_svm(head, layout(X), y, policy="recover")
        assert entered == [True]
        optimum = 2.*active*t/(1.+2.*active*t**2)
        assert head.coef_[0, 0] == pytest.approx(optimum)
        assert head.svm_diagnostics_["status"] == "recovered"
    else:
        with pytest.warns(ConvergenceWarning, match="descent"):
            quality.check_svm(head, layout(X), y, policy="recover")
        assert not entered
        np.testing.assert_array_equal(head.coef_, before)
        assert not head.intercept_.any()
        assert head.svm_diagnostics_["status"] == "unqualified"
    trial = head.svm_diagnostics_["repair"]
    assert trial["rounds"] == [[active, 0]]
    assert trial["centered"] == ("charged" if active == 5258 else "refused")
    assert trial["work"] == (128_000_000 if active == 5258 else 96_020_000)
    assert trial["outcome"] == ("verified" if active == 5258 else "work_limit")
    tall.validate_tall(trial, len(y), 100, 100, False)
    with pytest.raises(ValueError):
        tall.validate_tall(trial, len(y), 100, 100, False, bias=False)
    with pytest.raises(ValueError):
        tall.validate_tall(dict(trial, centered="not_run"), len(y), 100, 100, False)
    with pytest.raises(ValueError):
        tall.validate_tall(dict(trial, work=trial["work"]+1), len(y), 100, 100, False)


@pytest.mark.parametrize("bias", [False, True])
def test_tall_cv_fits_without_speculative_centered_charge(tmp_path, bias):
    n = 10000
    y = np.tile([-1, 1], n//2)
    X = np.zeros((n, 100-int(bias)))
    X[:, 0] = y
    X[6000:, 0] *= 4.
    X[8000:9900, 0] = 1.e6*y[8000:9900]
    X, y = np.tile(X, (2, 1)), np.tile(y, 2)
    first, second = np.arange(n), np.arange(n, 2*n)
    path = tmp_path / "frontier.json"
    model = comparison_models(classifier="linear_svm", random_state=42,
                              svm_tol=1.e-5)["raw_linear_svm"][0]
    model.set_params(linear_svm__dual=False, linear_svm__fit_intercept=bias)

    def run():
        return calibration_search(model, {}, X, y, folds=[(first, second), (second, first)],
                                  checkpoint_path=path, threads=1, refit=False).report

    report = run()
    assert load_calibration_report(path) == report == run()
    assert report["selected_candidate_index"] == 0
    assert report["selected_mean_score"] == 1.
    for fold in report["candidates"][0]["folds"]:
        info = fold["diagnostics"]["svm_diagnostics"]
        assert info["status"] == "recovered" and info["repair_shape"] == [n, 100]
        assert info["repair"]["rounds"] == [[6000, 0]]
        assert info["repair"]["work"] == 103_420_000
        assert info["repair"]["centered"] == "not_run"
    # Changing only the cost and decisions to a precharged version 4
    # success would exceed the allowance, even without an intercept.
    old = deepcopy(report)
    old["identity"]["svm_evidence_version"] = 4
    old["fingerprint"] = _digest(old["identity"])
    for fold in old["candidates"][0]["folds"]:
        repair = fold["diagnostics"]["svm_diagnostics"]["repair"]
        repair.pop("centered")
        repair["work"] += 32*n*100
    _reseal(path, old)
    with pytest.raises(ValueError):
        load_calibration_report(path)


@pytest.mark.parametrize("active", [5258, 5260])
def test_centered_verification_checkpoint(monkeypatch, tmp_path, active):
    X, y, _ = _collapsed_design(active)
    n = len(y)
    X, y = np.tile(X, (2, 1)), np.tile(y, 2)
    first, second = np.arange(n), np.arange(n, 2*n)
    path = tmp_path / "centered.json"
    fit = LinearSVC.fit

    def stopped(head, X, y, **kwargs):
        fit(head, X, y, **kwargs)
        head.coef_.fill(0.)
        head.coef_[0, 0] = 16.
        head.intercept_.fill(0.)
        head.n_iter_ = 1
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    model = comparison_models(classifier="linear_svm", svm_policy="recover",
                              svm_tol=1.e-6, random_state=0)["raw_linear_svm"][0]

    def run():
        return calibration_search(model, {}, X, y, folds=[(first, second), (second, first)],
                                  checkpoint_path=path, refit=False, threads=1).report

    report = run()
    assert load_calibration_report(path) == report == run()
    assert report["candidates"][0]["valid"] is (active == 5258)
    for mutation in ("switch", "missing", "work", "blocked"):
        changed = deepcopy(report)
        trial = changed["candidates"][0]["folds"][0]["diagnostics"]["svm_diagnostics"]["repair"]
        assert trial["centered"] == ("charged" if active == 5258 else "refused")
        if mutation == "switch":
            trial["centered"] = "refused" if active == 5258 else "charged"
        elif mutation == "missing":
            trial.pop("centered")
        elif mutation == "work":
            trial["work"] += 1
        else:
            trial["blocked_rows"] = n
        _reseal(path, changed)
        before = path.read_bytes()
        with pytest.raises(ValueError):
            load_calibration_report(path)
        with pytest.raises(ValueError):
            run()
        assert path.read_bytes() == before
