"""Public fit, evaluation and selection contracts for the two SVM policies."""

import json
import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import (
    CalibrationFallbackWarning, calibration_search, comparison_models,
    evaluate_classifier, format_evaluation_summary, load_calibration_report,
)


@pytest.fixture(autouse=True)
def _serial():
    with threadpool_limits(limits=1):
        yield


def _atoms(scale=1.0):
    # Rank-one SPA retains the original units. Each stratified split still
    # contains just two distinct rows, so the reference is two-dimensional.
    return np.tile([[scale], [3 * scale]], (12, 1)), np.tile(["apple", "zinc"], 12)


def _nmf(**options):
    return NMFClassifier(n_components=1, screening="none", classifier="linear_svm",
                         solver="spa", random_state=13, svm_C=.125, **options)


def _raw(policy):
    models = comparison_models(classifier="linear_svm", random_state=13, svm_policy=policy)
    return models["raw_linear_svm"][0].set_params(linear_svm__C=.125)


@pytest.fixture
def missed_intercept(monkeypatch):
    # Keep sklearn's fitted classes, shape and iteration count. Supply a
    # controlled premature stop so a future liblinear fix cannot disable the
    # regression. These slopes minimize the unweighted loss at fixed b=0,
    # with the raw slope penalty included. No validation rows are involved.
    fit = LinearSVC.fit

    def stopped(head, X, y, sample_weight=None):
        result = fit(head, X, y, sample_weight=sample_weight)
        x = X[:, 0]
        signs = np.where(y == head.classes_[1], 1., -1.)
        head.coef_[0, 0] = (2 * head.C * (signs @ x)) / (1 + 2 * head.C * (x @ x))
        head.intercept_[0] = 0.
        return result

    monkeypatch.setattr(LinearSVC, "fit", stopped)


def _active_reference(head, X, y, weights):
    # Direct normal equations for this small, well-conditioned system.
    # Scale the column and its penalty together and retain the b^2 penalty.
    scale = max(1., np.max(X))
    design = np.column_stack((X[:, 0] / scale, np.ones(len(y))))
    signs = np.where(y == "zinc", 1., -1.)
    weighted = design.T * (2 * head.C * weights)
    penalty = np.diag([scale ** -2, 1.])
    expected = np.linalg.solve(weighted @ design + penalty, weighted @ signs)
    # All hinges active makes the quadratic optimum the primal optimum.
    assert np.all(signs * (design @ expected) < 1)
    return scale, expected


def _assert_optimum(head, X, y, weights):
    scale, expected = _active_reference(head, X, y, weights)
    actual = [scale * head.coef_[0, 0], head.intercept_[0]]
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-14)


@pytest.mark.parametrize("policy", ["recover", "direct"])
def test_qualified_native_fit_preserves_raw_sklearn_solution(policy):
    X, y = _atoms()
    model = _nmf(svm_policy=policy).fit(X, y)
    head = model.classifier_
    assert type(head) is LinearSVC
    ref = LinearSVC(C=.125, dual=False, loss="squared_hinge", penalty="l2",
                    random_state=13, tol=1e-5, max_iter=20000).fit(model.training_coordinates_, y)
    np.testing.assert_array_equal(head.coef_, ref.coef_)
    np.testing.assert_array_equal(head.intercept_, ref.intercept_)
    query = X[:6] * 1.2
    np.testing.assert_array_equal(model.predict(query), ref.predict(model.transform(query)))
    np.testing.assert_array_equal(model.decision_function(query), ref.decision_function(model.transform(query)))
    assert model.classifier_converged_ and model.converged_
    info = model.svm_diagnostics_
    assert info == head.svm_diagnostics_
    assert info["native_iterations"] == model.classifier_n_iter_ == ref.n_iter_
    assert info["policy"] == policy and info["status"] == "native"
    assert info["source"] == "liblinear" and not info["triggers"] and info["repair"] is None


def test_genuine_ties_are_qualified_and_use_first_class():
    X, y = _atoms()
    X[:] = 1.
    model = _nmf(positive_label="apple").fit(X, y)
    labels, margins = model.predict_with_decision_function(X)
    assert model.svm_diagnostics_["status"] == "native" and model.classifier_converged_
    np.testing.assert_array_equal(margins, np.zeros(len(y)))
    np.testing.assert_array_equal(labels, np.full(len(y), "apple"))


def test_resolved_small_margins_alone_do_not_trigger_recovery(monkeypatch):
    X, y = _atoms(1e-6)
    fit = LinearSVC.fit

    def accurate(head, rows, labels, **kwargs):
        result = fit(head, rows, labels, **kwargs)
        scale, (slope, intercept) = _active_reference(head, rows, labels, np.ones(len(labels)))
        head.coef_[0, 0] = slope / scale
        head.intercept_[0] = intercept
        return result

    monkeypatch.setattr(LinearSVC, "fit", accurate)
    model = _nmf().fit(X, y)
    labels, margins = model.predict_with_decision_function(X)
    assert model.svm_diagnostics_["status"] == "native" and model.classifier_converged_
    assert 0 < np.min(np.abs(margins)) <= np.max(np.abs(margins)) < 1e-9
    np.testing.assert_array_equal(labels, y)


@pytest.mark.parametrize("scale, trigger", [(1e6, "descent"), (1e-6, "sensitivity")])
def test_direct_keeps_flagged_fit_and_recovery_solves_same_primal(missed_intercept, scale, trigger):
    X, y = _atoms(scale)
    original = X.copy()
    with pytest.warns(ConvergenceWarning, match="SVM") as caught:
        direct = _nmf(svm_policy="direct", positive_label="apple").fit(X, y)
    head = direct.classifier_
    ref = clone(head).fit(direct.training_coordinates_, y)
    np.testing.assert_array_equal(head.coef_, ref.coef_)
    np.testing.assert_array_equal(head.intercept_, ref.intercept_)
    np.testing.assert_array_equal(direct.predict(X), ref.predict(direct.transform(X)))
    assert not direct.converged_ and not direct.classifier_converged_
    messages = tuple(str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning))
    assert messages == direct.classifier_convergence_warnings_ == direct.convergence_warnings_
    assert direct.training_projection_converged_ and direct.factorization_converged_
    info = direct.svm_diagnostics_
    assert info["status"] == "unqualified" and info["source"] == "liblinear"
    assert trigger in info["triggers"] and info["repair"] is None
    if trigger == "sensitivity":
        assert "descent" not in info["triggers"]
    assert info["native_iterations"] == head.n_iter_ == ref.n_iter_
    report = evaluate_classifier(direct, X, y)
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"]["svm_diagnostics"] == info
    assert report["diagnostics"]["classifier_convergence_warnings"] == list(messages)
    summary = format_evaluation_summary(report)
    assert all(word in summary for word in ("direct", "unqualified", trigger, "liblinear"))

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        repaired = _nmf(positive_label="apple").fit(X, y)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(repaired.components_, direct.components_)
    np.testing.assert_array_equal(repaired.training_coordinates_, direct.training_coordinates_)
    assert type(repaired.classifier_) is LinearSVC
    assert repaired.classifier_.C == .125 and repaired.classifier_.intercept_scaling == 1.
    assert repaired.classifier_converged_ and repaired.converged_
    evidence = repaired.svm_diagnostics_
    assert evidence == repaired.classifier_.svm_diagnostics_ == json.loads(json.dumps(evidence, allow_nan=False))
    assert evidence["policy"] == "recover" and evidence["status"] == "recovered"
    assert evidence["source"] == "refinement" and evidence["triggers"] == info["triggers"]
    assert evidence["native_iterations"] == repaired.classifier_n_iter_ == repaired.classifier_.n_iter_ == ref.n_iter_
    assert evidence["repair"]["method"] == "active_set_svd"
    assert evidence["repair"]["steps"] > 0 and evidence["repair"]["outcome"] == "verified"
    _assert_optimum(repaired.classifier_, repaired.training_coordinates_, y, np.ones(len(y)))
    labels, margins = repaired.predict_with_decision_function(X)
    np.testing.assert_array_equal(labels, y)
    np.testing.assert_array_equal(labels, repaired.classes_[(margins > 0).astype(int)])
    assert np.any(labels != direct.predict(X))
    assert not hasattr(repaired, "predict_proba")
    if trigger == "sensitivity":
        assert np.max(np.abs(margins)) < 1e-9


def test_weighted_raw_comparison_and_user_estimator_are_distinct(missed_intercept):
    X, y = _atoms(1e6)
    weights = np.tile([2., 1.], 12)
    class_weight = {"apple": .5, "zinc": 1.5}
    effective = weights * np.where(y == "apple", .5, 1.5)
    pipe = _raw("recover").set_params(linear_svm__class_weight=class_weight)
    pipe.fit(X, y, linear_svm__sample_weight=weights)
    head = pipe.named_steps["linear_svm"]
    _assert_optimum(head, X, y, effective)
    assert head.converged_ and head.svm_diagnostics_["status"] == "recovered"
    assert clone(pipe).get_params()["linear_svm__svm_policy"] == "recover"
    report = evaluate_classifier(pipe, X, y)
    assert report["status"] == "valid"
    assert report["diagnostics"]["svm_diagnostics"] == head.svm_diagnostics_
    summary = format_evaluation_summary(report)
    assert all(word in summary for word in ("recovered", "refinement", "active_set_svd", "verified"))
    ordinary = LinearSVC(dual=False, C=.125, random_state=13)
    result = calibration_search(ordinary, {}, X, y, cv=2)
    assert result.report["candidates"][0]["valid"]
    assert type(result.estimator) is LinearSVC
    assert not hasattr(result.estimator, "svm_diagnostics_")
    assert result.estimator.intercept_[0] == 0.


def test_repaired_pickle_queued_policy_clone_and_failed_refit(missed_intercept):
    X, y = _atoms(1e6)
    model = _nmf().fit(X, y)
    before = model.decision_function(X)
    model.set_params(svm_policy="direct")
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.svm_policy == "direct" and loaded.svm_diagnostics_["policy"] == "recover"
    assert loaded.svm_diagnostics_ == model.svm_diagnostics_
    np.testing.assert_array_equal(loaded.decision_function(X), before)
    fresh = clone(loaded)
    assert fresh.svm_policy == "direct" and not hasattr(fresh, "svm_diagnostics_")
    with pytest.raises(ValueError, match="svm_policy"):
        loaded.set_params(svm_policy="disable").fit(X, y)
    assert not any(name.endswith("_") for name in vars(loaded))
    with pytest.raises(NotFittedError):
        loaded.predict(X)


def test_saved_comparison_preserves_legacy_warning_and_queued_policy(missed_intercept):
    X, y = _atoms(1.e6)
    with pytest.warns(ConvergenceWarning):
        old = _raw("direct").fit(X, y)
    head = old.named_steps["linear_svm"]
    # Emulate an otherwise loadable prior model with an existing warning.
    del head.svm_policy, head.svm_diagnostics_
    saved = pickle.loads(pickle.dumps(old))
    legacy = saved.named_steps["linear_svm"]
    assert not legacy.converged_ and legacy.convergence_warnings_ == head.convergence_warnings_
    assert not hasattr(legacy, "svm_diagnostics_")
    assert clone(saved).named_steps["linear_svm"].svm_policy == "direct"
    np.testing.assert_array_equal(saved.decision_function(X), old.decision_function(X))
    with pytest.warns(ConvergenceWarning):
        saved.fit(X, y)
    assert saved.named_steps["linear_svm"].svm_diagnostics_["policy"] == "direct"

    model = _raw("recover").fit(X, y)
    model.set_params(linear_svm__svm_policy="direct")
    loaded = pickle.loads(pickle.dumps(model))
    restored = loaded.named_steps["linear_svm"]
    assert restored.svm_policy == "direct" and restored.svm_diagnostics_["status"] == "recovered"
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            loaded.fit(X, y)
    assert not hasattr(restored, "coef_") and not hasattr(restored, "svm_diagnostics_")


def test_legacy_pickle_preserves_coefficients_without_retrospective_qualification():
    X, y = _atoms()
    model = _nmf().fit(X, y)
    del model.svm_policy, model.svm_diagnostics_, model.classifier_.svm_diagnostics_
    model.classifier_.intercept_[0] = 17.
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.svm_policy == clone(loaded).svm_policy == "direct"
    assert not hasattr(loaded, "svm_diagnostics_") and not hasattr(loaded.classifier_, "svm_diagnostics_")
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))


@pytest.mark.parametrize("classifier", ["knn", "logistic"])
def test_switching_away_from_svm_discards_evidence_and_ignores_inactive_policy(classifier):
    X, y = _atoms()
    model = _nmf().fit(X, y)
    model.set_params(classifier=classifier, svm_policy="inactive").fit(X, y)
    assert not hasattr(model, "svm_diagnostics_")
    assert "svm_diagnostics" not in evaluate_classifier(model, X, y)["diagnostics"]
    assert hasattr(model, "predict_proba")


def test_iteration_cap_keeps_upstream_warning_and_never_repairs():
    X, y = _atoms()
    with pytest.warns(ConvergenceWarning, match="(?i)liblinear"):
        model = _nmf(svm_max_iter=1).fit(X, y)
    assert not model.classifier_converged_ and not model.converged_
    assert any("liblinear" in text.lower() for text in model.classifier_convergence_warnings_)
    info = model.svm_diagnostics_
    assert info["status"] == "native_warning" and info["triggers"] == ["iteration_limit"]
    assert info["native_iterations"] == model.classifier_n_iter_ == 1
    assert info["source"] == "liblinear" and info["repair"] is None


def test_native_warning_below_cap_still_disqualifies(monkeypatch):
    X, y = _atoms()
    fit = LinearSVC.fit

    def warned(head, *args, **kwargs):
        result = fit(head, *args, **kwargs)
        warnings.warn("upstream convergence warning", ConvergenceWarning)
        return result

    monkeypatch.setattr(LinearSVC, "fit", warned)
    with pytest.warns(ConvergenceWarning, match="upstream convergence warning"):
        model = _nmf().fit(X, y)
    assert model.classifier_n_iter_ < model.svm_max_iter
    assert not model.classifier_converged_ and not model.converged_
    assert "upstream convergence warning" in model.classifier_convergence_warnings_


@pytest.mark.parametrize("raw", [False, True])
def test_mixed_policies_cannot_compete_in_calibration(raw):
    X, y = _atoms()
    model = _raw("direct") if raw else _nmf(svm_policy="direct")
    key = "linear_svm__svm_policy" if raw else "svm_policy"
    with pytest.raises(ValueError, match="svm_policy"):
        calibration_search(model, {key: ["direct", "recover"]}, X, y, cv=2)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("policy", ["direct", "recover"])
def test_cv_eligibility_checkpoint_and_refit(missed_intercept, tmp_path, raw, policy):
    X, y = _atoms(1e6)
    model = _raw(policy) if raw else _nmf(svm_policy=policy)
    path = tmp_path / "cv.json"
    options = dict(cv=2, threads=1, checkpoint_path=path)
    cv = calibration_search(model, {}, X, y, refit=False, **options)
    report = load_calibration_report(path)
    assert cv.estimator is None and not report["is_fallback"] and not report["final_fit_attempts"]
    assert report["identity"]["svm_policy"] == policy
    qualified = policy == "recover"
    assert report["selected_candidate_index"] == (0 if qualified else None)
    assert report["selected_parameters"] == ({} if qualified else None)
    candidate, = report["candidates"]
    assert candidate["valid"] is qualified
    assert candidate["invalid_fold_count"] == (0 if qualified else 2)
    for fold in candidate["folds"]:
        assert fold["status"] == ("valid" if qualified else "nonconverged")
        evidence = fold["diagnostics"]["svm_diagnostics"]
        assert evidence["policy"] == policy
        assert evidence["status"] == ("recovered" if qualified else "unqualified")
        assert evidence["native_iterations"] == fold["diagnostics"]["classifier_n_iter"]
        if not qualified:
            assert any(w["is_convergence_warning"] and "SVM" in w["message"] for w in fold["warnings"])
    resumed = calibration_search(model, {}, X, y, refit=False, **options)
    assert resumed.report == report
    key = "linear_svm__svm_policy" if raw else "svm_policy"
    other = clone(model).set_params(**{key: "direct" if qualified else "recover"})
    with pytest.raises(ValueError, match="incompatible"):
        calibration_search(other, {}, X, y, refit=False, **options)
    with pytest.raises(ValueError, match="incompatible"):
        calibration_search(model, {}, X, y, refit=True, **options)
    options["checkpoint_path"] = tmp_path / "refit.json"
    if qualified:
        result = calibration_search(model, {}, X, y, refit=True, **options)
        assert not result.report["is_fallback"]
        attempt, = result.report["final_fit_attempts"]
        assert attempt["status"] == "valid"
        assert attempt["diagnostics"]["svm_diagnostics"]["status"] == "recovered"
        np.testing.assert_array_equal(result.estimator.predict(X), y)
    else:
        with pytest.warns(CalibrationFallbackWarning, match="training-majority"):
            result = calibration_search(model, {}, X, y, refit=True, **options)
        assert result.report["is_fallback"] and isinstance(result.estimator, DummyClassifier)
        assert [a["status"] for a in result.report["final_fit_attempts"]] == ["fallback"]
    with warnings.catch_warnings():
        if not qualified:
            warnings.simplefilter("ignore", CalibrationFallbackWarning)
        resumed = calibration_search(model, {}, X, y, refit=True, **options)
    assert result.report["candidates"] == resumed.report["candidates"]
    assert [f["status"] for f in result.report["candidates"][0]["folds"]] == [
        f["status"] for f in candidate["folds"]]


def test_only_first_ranked_refit_is_unqualified(monkeypatch):
    X, y = _atoms()
    fit = LinearSVC.fit

    def first_refit_stops(head, rows, *args, **kwargs):
        result = fit(head, rows, *args, **kwargs)
        if len(rows) == len(X) and head.C == .25:
            head.intercept_[0] = 0.
        return result

    monkeypatch.setattr(LinearSVC, "fit", first_refit_stops)
    result = calibration_search(_nmf(svm_policy="direct"), {"svm_C": [.25, .5]}, X, y, cv=2)
    assert [candidate["mean_score"] for candidate in result.report["candidates"]] == [1., 1.]
    first, second = result.report["final_fit_attempts"]
    assert first["status"] == "nonconverged" and second["status"] == "valid"
    assert first["diagnostics"]["svm_diagnostics"]["status"] == "unqualified"
    assert second["diagnostics"]["svm_diagnostics"]["status"] == "native"
    assert not result.report["is_fallback"] and result.report["selected_candidate_index"] == 1
    assert result.estimator.svm_C == .5 and result.estimator.svm_policy == "direct"


def _pipeline(*steps):
    from sklearn.pipeline import Pipeline
    return Pipeline(list(steps))


def _reseal(path, report):
    from supervised_nmf.evaluation import _digest
    report["checkpoint_sha256"] = _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def _legacy_svm_layout(report, version):
    from supervised_nmf.evaluation import _digest

    identity = report["identity"]
    identity.pop("svm_raw_input_width")
    if version is None:
        identity.pop("svm_evidence_version")
    else:
        identity["svm_evidence_version"] = version
    report["fingerprint"] = _digest(identity)
    for candidate in report["candidates"]:
        for fold in candidate["folds"]:
            for owner in (fold["diagnostics"], *fold.get("svm_prefix_fits", {}).values()):
                owner.pop("svm_input_width")
                owner.pop("svm_max_iter")
                owner.pop("svm_positive_rows", None)
                if version is None:
                    owner["svm_diagnostics"].pop("repair_shape", None)


def test_archive_sensitivity_wording_tracks_evidence_version(missed_intercept, tmp_path):
    X, y = _atoms(1.e-6)
    path = tmp_path / "sensitivity.json"

    def run():
        return calibration_search(_nmf(svm_policy="direct"), {}, X, y, cv=2,
                                  refit=False, checkpoint_path=path).report

    report = run()
    assert report == load_calibration_report(path) == run()
    assert report["identity"]["svm_evidence_version"] == 3
    current = "remaining coefficient error"
    legacy = "remaining intercept error"
    text = json.dumps(report)
    assert current in text
    previous = json.loads(text)
    _legacy_svm_layout(previous, 2)
    _reseal(path, previous)
    assert load_calibration_report(path) == previous
    with pytest.raises(ValueError, match="incompatible"):
        run()
    older = json.loads(text.replace(current, legacy))
    _reseal(path, older)
    with pytest.raises(ValueError):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        run()
    _legacy_svm_layout(older, 1)
    _reseal(path, older)
    assert load_calibration_report(path) == older
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("width, bias", [(127, True), (128, np.bool_(False)), (128, True), (129, False)])
def test_repair_budget_at_automatic_primal_boundary(monkeypatch, tmp_path, width, bias):
    # The auto solver stays primal on both sides of the dense SVD ceiling.
    X = np.zeros((320, width))
    X[:, 0] = np.tile([-1., 1.], 160)
    y = np.tile([0, 1], 160)
    fit = LinearSVC.fit

    def stopped(head, *args, **kwargs):
        fit(head, *args, **kwargs)
        head.coef_.fill(0.)
        if head.fit_intercept:
            head.intercept_.fill(0.)
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    model = _raw("recover").set_params(linear_svm__dual="auto", linear_svm__fit_intercept=bias)
    path = tmp_path / "width.json"

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    report = run()
    assert report == load_calibration_report(path) == run()
    small = width + int(bias) == 128
    assert report["candidates"][0]["valid"]
    for fold in report["candidates"][0]["folds"]:
        info = fold["diagnostics"]["svm_diagnostics"]
        assert info["auto_shape"] == [160, width]
        assert info["repair_shape"] == [160, width+int(bias)]
        assert info["repair"]["outcome"] == "verified"
        assert info["repair"]["method"] == ("active_set_svd" if small else "active_set_lsqr")
    # Even coordinated edits must agree with the raw width in the identity.
    info["auto_shape"][1] += 1 if small else -1
    info["repair_shape"][1] += 1 if small else -1
    fold["diagnostics"]["svm_input_width"] = info["auto_shape"][1]
    fold["diagnostics"]["n_features_in"] = fold["diagnostics"]["n_selected_features"] = info["auto_shape"][1]
    _reseal(path, report)
    with pytest.raises(ValueError):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("corruption", ["legacy_width", "width", "rows", "work", "missing", "version",
                                         "fixed_width", "weighted_rows", "numpy_rows", "numpy_work"])
def test_inconsistent_repair_evidence_is_never_eligible(missed_intercept, tmp_path, corruption):
    X, y = _atoms(1.e6)
    X, y = np.tile(X, (20, 1)), np.tile(y, 20)
    model = _raw("recover").set_params(linear_svm__dual=False if corruption == "fixed_width" else "auto")
    if corruption == "weighted_rows":
        model.set_params(linear_svm__class_weight={"apple": 1., "zinc": 1.})
    elif corruption.startswith("numpy_"):
        model.set_params(linear_svm__class_weight={"apple": np.float64(1.), "zinc": np.int64(1)})
    path = tmp_path / "report.json"

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    report = run()
    folds = report["candidates"][0]["folds"]
    info = folds[0]["diagnostics"]["svm_diagnostics"]
    assert info["status"] == "recovered" and info["repair_shape"] == [240, 2]
    if corruption == "legacy_width":
        # Historical evidence without retained row counts remains readable,
        # but its recorded automatic dimensions can still prove a violation.
        _legacy_svm_layout(report, None)
        _reseal(path, report)
        assert load_calibration_report(path) == report
        info["auto_shape"][1] = 129
        folds[0]["diagnostics"].update(n_features_in=129, n_selected_features=129)
    elif corruption == "width":
        info["auto_shape"][1] = 128
        folds[0]["diagnostics"].update(n_features_in=128, n_selected_features=128)
    elif corruption == "fixed_width":
        folds[0]["diagnostics"].update(n_features_in=128, n_selected_features=128)
    elif corruption in ("rows", "weighted_rows", "numpy_rows"):
        info["repair_shape"][0] -= 1
    elif corruption in ("work", "numpy_work"):
        info["auto_shape"][1] = 127
        folds[0]["diagnostics"].update(n_features_in=127, n_selected_features=127, svm_input_width=127)
        info["repair_shape"][1] = 128
        if corruption == "numpy_work":
            info["repair_shape"][0] = 80  # falsely imply a larger work allowance
        info["repair"]["steps"] = 24  # 24 * (240 + 128) * 128² exceeds 128 million
    elif corruption == "missing":
        info.pop("repair_shape")
    else:
        report["identity"]["svm_evidence_version"] = True
        from supervised_nmf.evaluation import _digest
        report["fingerprint"] = _digest(report["identity"])
    _reseal(path, report)
    with pytest.raises(ValueError):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("weights", [{"apple": np.float32(1.), "zinc": np.float32(-0.)},
                                      {"zinc": np.float64(0.)}, {1: 0.}])
def test_zero_class_weight_can_reduce_repair_rows(missed_intercept, tmp_path, weights):
    X, y = _atoms(1.e6)
    if 1 in weights:
        y = (y == "zinc").astype(int)
    model = _raw("recover").set_params(linear_svm__dual="auto", linear_svm__class_weight=weights)
    path = tmp_path / "report.json"

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    report = run()
    info = report["candidates"][0]["folds"][0]["diagnostics"]["svm_diagnostics"]
    assert info["repair_shape"] == [6, 2] and info["auto_shape"] == [12, 1]
    assert load_calibration_report(path) == run() == report
    for impossible in (1, 12):
        info["repair_shape"][0] = impossible
        _reseal(path, report)
        with pytest.raises(ValueError):
            load_calibration_report(path)
        with pytest.raises(ValueError):
            run()

    refit_path = tmp_path / "refit.json"

    def refit():
        return calibration_search(model, {}, X, y, cv=2, refit=True, checkpoint_path=refit_path).report

    full = refit()
    shape = full["final_fit_attempts"][0]["diagnostics"]["svm_diagnostics"]["repair_shape"]
    assert shape == [12, 2]
    assert refit()["candidates"] == full["candidates"]
    shape[0] = 1
    _reseal(refit_path, full)
    with pytest.raises(ValueError):
        refit()


def test_numeric_string_weight_lookup_preserves_the_fitted_rows(missed_intercept, tmp_path):
    X, y = _atoms(1.e6)
    y = np.where(y == "apple", "0", "1")
    weights = {0: 1., 1: 1., "0": 0., "1": 1.}
    model = _raw("recover").set_params(linear_svm__class_weight=weights)
    path = tmp_path / "report.json"

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    report = run()
    assert load_calibration_report(path) == run() == report
    if report["identity"]["software"]["scikit-learn"] == "1.9.1":
        info = report["candidates"][0]["folds"][0]["diagnostics"]["svm_diagnostics"]
        assert info["repair_shape"] == [12, 2]
        info["repair_shape"][0] = 6
        _reseal(path, report)
        with pytest.raises(ValueError):
            load_calibration_report(path)
        with pytest.raises(ValueError):
            run()


def test_legacy_size_refusal_requires_an_oversize_design(missed_intercept, tmp_path):
    # Obtain a genuine refusal with auto primal and (720 + 712)*712 > 1e6.
    X, y = _atoms()
    X = np.pad(np.tile(X, (60, 1)), ((0, 0), (0, 710)))
    y = np.tile(y, 60)
    model = _raw("recover").set_params(linear_svm__dual="auto")
    path = tmp_path / "legacy.json"

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    current = json.dumps(run())
    for version in (None, 1, 2):
        # Replay a width-only refusal at 129 parameters, legal before v3.
        text = current if version == 2 else current.replace("remaining coefficient error", "remaining intercept error")
        report = json.loads(text)
        _legacy_svm_layout(report, version)
        for fold in report["candidates"][0]["folds"]:
            diagnostics = fold["diagnostics"]
            diagnostics.update(n_features_in=128, n_selected_features=128)
            info = diagnostics["svm_diagnostics"]
            assert info["repair"]["outcome"] == "size_limit"
            info["auto_shape"][1] = 128
            if version is not None:
                info["repair_shape"][1] = 129
        _reseal(path, report)
        assert load_calibration_report(path) == report
        with pytest.raises(ValueError, match="incompatible"):
            run()
        info["auto_shape"][1] = 127
        diagnostics.update(n_features_in=127, n_selected_features=127)
        if version is not None:
            info["repair_shape"][1] = 128
        _reseal(path, report)
        with pytest.raises(ValueError, match="size or work"):
            load_calibration_report(path)


def test_repair_cannot_exhaust_an_unspent_allowance(missed_intercept, monkeypatch, tmp_path):
    from supervised_nmf import _svm_quality

    monkeypatch.setattr(_svm_quality, "_verified", lambda *args: False)
    X, y = _atoms(1.e6)
    path = tmp_path / "early.json"
    model = _raw("recover").set_params(linear_svm__max_iter=np.int64(300))

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report

    report = run()
    assert load_calibration_report(path) == report
    info = report["candidates"][0]["folds"][0]["diagnostics"]["svm_diagnostics"]
    assert info["repair"]["outcome"] == "unverified" and info["repair"]["steps"] == 1
    info["repair"]["outcome"] = "iteration_limit"
    _reseal(path, report)
    with pytest.raises(ValueError, match="size or work"):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("transform", ["screen", "pca"])
def test_repair_width_follows_transformed_features(monkeypatch, tmp_path, transform):
    from sklearn.decomposition import PCA
    from supervised_nmf.screening import BinaryScreening

    fit = LinearSVC.fit

    def stopped(head, *args, **kwargs):
        fit(head, *args, **kwargs)
        head.coef_.fill(0.)
        head.intercept_.fill(0.)
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    X, y = _atoms()
    X = np.column_stack((X, np.arange(len(X))*.01))
    step = (BinaryScreening(screening="percentile", percentile=50.) if transform == "screen"
            else PCA(n_components=1, svd_solver="full", random_state=42))
    model = _pipeline((transform, step), ("svm", _raw("recover").steps[-1][1]))
    path = tmp_path / "transformed.json"
    report = calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report
    assert load_calibration_report(path) == report
    diag = report["candidates"][0]["folds"][0]["diagnostics"]
    info = diag["svm_diagnostics"]
    assert diag["n_features_in"] == 2 and info["repair_shape"] == [12, 2]
    info["repair_shape"][1] = 3
    _reseal(path, report)
    with pytest.raises(ValueError, match="repair dimensions"):
        load_calibration_report(path)


def test_auto_wide_folds_and_square_primal_refit(monkeypatch, tmp_path):
    X, y = _atoms()
    X = np.pad(X, ((0, 0), (0, len(X) - 1)))
    fit = LinearSVC.fit

    def stopped_primal(head, rows, *args, **kwargs):
        result = fit(head, rows, *args, **kwargs)
        if rows.shape[0] >= rows.shape[1]:
            head.intercept_[0] = 0.
        return result

    monkeypatch.setattr(LinearSVC, "fit", stopped_primal)
    model = _raw("recover").set_params(linear_svm__dual="auto")
    path = tmp_path / "auto.json"
    result = calibration_search(model, {}, X, y, cv=2, checkpoint_path=path)
    report = result.report
    assert report["identity"]["svm_policy"] == "recover"
    for fold in report["candidates"][0]["folds"]:
        info = fold["diagnostics"]["svm_diagnostics"]
        assert info["auto_shape"] == [12, 24] and info["status"] == "dual"
        assert info["repair"] is None and not info["triggers"]
    attempt, = report["final_fit_attempts"]
    info = attempt["diagnostics"]["svm_diagnostics"]
    assert info["auto_shape"] == [24, 24] and info["status"] == "recovered"
    np.testing.assert_array_equal(result.estimator.predict(X), y)
    info["auto_shape"][1] += 1
    _reseal(path, report)
    with pytest.raises(ValueError):
        calibration_search(model, {}, X, y, cv=2, checkpoint_path=path)


def test_auto_tall_primal_and_mixed_replacement_policies(missed_intercept):
    X, y = _atoms()
    model = _raw("direct").set_params(linear_svm__dual="auto")
    with pytest.warns(ConvergenceWarning, match="SVM"):
        model.fit(X, y)
    info = model.named_steps["linear_svm"].svm_diagnostics_
    assert info["auto_shape"] == [24, 1] and info["status"] == "unqualified"
    with pytest.raises(ValueError, match="svm_policy"):
        calibration_search(model, {"linear_svm__svm_policy": ["direct", "recover"]}, X, y, cv=2)
    nested = _pipeline(("inner", clone(model)))
    with pytest.raises(ValueError, match="svm_policy"):
        calibration_search(nested, {"inner": [clone(model), _raw("recover")]}, X, y, cv=2)


@pytest.mark.parametrize("policy, width, cap, status", [
    ("direct", 1, 20000, "unqualified"),
    ("recover", 1000, 20000, "unqualified"),
    ("recover", 1, 1, "native_warning"),
    ("recover", 1, 20000, "recovered"),
])
def test_nested_raw_heldout_uses_fitted_leaf(missed_intercept, policy, width, cap, status):
    X, y = _atoms()
    X = np.pad(X, ((0, 0), (0, width - 1)))
    model = _pipeline(("inner", _raw(policy).set_params(linear_svm__max_iter=cap)))
    qualified = status == "recovered"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught) is not qualified
    report = evaluate_classifier(model, X, y)
    assert report["status"] == ("valid" if qualified else "provisional_nonconvergence")
    assert report["diagnostics"]["classifier_converged"] is qualified
    assert report["diagnostics"]["svm_diagnostics"]["status"] == status
    if qualified:
        model.named_steps["inner"].converged_ = False
        assert evaluate_classifier(model, X, y)["status"] == "provisional_nonconvergence"
        model.named_steps["inner"].converged_ = True
        model.converged_ = False
        assert evaluate_classifier(model, X, y)["status"] == "provisional_nonconvergence"


@pytest.mark.parametrize("case", ["fixed", "override", "nested", "no_bias", "feature_spa",
                                  "legacy", "refit", "auto_only", "unknown"])
def test_terminal_svm_width_after_stock_nmf(monkeypatch, tmp_path, case):
    from sklearn.preprocessing import PolynomialFeatures
    from supervised_nmf.decomposition import FeatureSPA

    # The outer input has four features. NMF passes one to the terminal
    # head regardless of the classifier it fitted on its own coordinates.
    X, y = _atoms()
    X = np.pad(X, ((0, 0), (0, 3)))
    prefix = _nmf()
    if case in ("nested", "no_bias", "unknown"):
        prefix.set_params(classifier="knn")
    grid = {}
    if case == "feature_spa":
        prefix = FeatureSPA(n_components=1)
    if case == "override":
        grid = {"features": [_nmf().set_params(n_components=2)],
                "features__n_components": [np.int64(1)]}
    if case == "nested":
        prefix = _pipeline(("a/b", prefix), ("skip", "passthrough"))
    dual = "auto" if case in ("nested", "override", "auto_only", "legacy", "unknown") else False
    terminal = _raw("recover").steps[-1][1].set_params(
        dual=dual, fit_intercept=case != "no_bias")
    middle = PolynomialFeatures(degree=1, include_bias=True) if case == "unknown" else None
    model = _pipeline(("features", prefix), ("middle", middle), ("head", terminal))
    if case != "auto_only":
        fit = LinearSVC.fit

        def stopped(head, *args, **kwargs):
            fit(head, *args, **kwargs)
            head.coef_.fill(0.)
            if head.fit_intercept:
                head.intercept_.fill(0.)
            return head

        monkeypatch.setattr(LinearSVC, "fit", stopped)
    path = tmp_path/"record.json"
    refit = case == "refit"

    def run():
        return calibration_search(model, grid, X, y, cv=2, refit=refit, checkpoint_path=path).report

    report = run()
    assert report["selected_candidate_index"] == 0
    if not refit:
        assert load_calibration_report(path) == run() == report
    else:
        assert run()["candidates"] == report["candidates"]
    folds = report["candidates"][0]["folds"]
    row = report["final_fit_attempts"][0] if refit else folds[0]
    info = row["diagnostics"]["svm_diagnostics"]
    if case == "unknown":
        # A genuine intervening expansion invalidates the prior rank.
        assert info["auto_shape"] == [12, 2] and info["repair_shape"] == [12, 3]
        return
    if case == "legacy":
        _legacy_svm_layout(report, None)
        _reseal(path, report)
        assert load_calibration_report(path) == report
        info["auto_shape"][1] += 1
    elif case == "auto_only":
        assert info["repair"] is None and info["auto_shape"] == [12, 1]
        info["auto_shape"][1] = 2
    else:
        assert info["status"] == "recovered"
        assert info["repair_shape"] == [24 if refit else 12, 1 if case == "no_bias" else 2]
        info["repair_shape"][1] += 1
        if dual == "auto":
            info["auto_shape"][1] += 1
    _reseal(path, report)
    altered = path.read_bytes()
    if not refit:
        with pytest.raises(ValueError):
            load_calibration_report(path)
    if case != "legacy":
        with pytest.raises(ValueError):
            run()
    assert path.read_bytes() == altered


@pytest.mark.parametrize("name, key", [("features", "/features"), ("", "/"), ("a/~b", "/a~1~0b")])
def test_stock_nmf_prefix_policy_and_separate_evidence(missed_intercept, tmp_path, name, key):
    X, y = _atoms()
    model = _pipeline((name, _nmf(svm_policy="direct")), ("last", DummyClassifier()))
    with pytest.raises(ValueError, match="svm_policy"):
        calibration_search(model, {name+"__svm_policy": ["direct", "recover"]}, X, y, cv=2)
    path = tmp_path / "prefix.json"
    calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    assert report["identity"]["svm_policy"] == "direct"
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "nonconverged"
        assert fold["svm_prefix_fits"][key]["svm_diagnostics"]["status"] == "unqualified"
        assert "svm_diagnostics" not in fold["diagnostics"]
        assert fold["diagnostics"]["fitted_classifier_type"].endswith(".DummyClassifier")
    fold["diagnostics"]["svm_diagnostics"] = fold["svm_prefix_fits"][key]["svm_diagnostics"]
    _reseal(path, report)
    with pytest.raises(ValueError, match="Unexpected SVM evidence"):
        load_calibration_report(path)
    with pytest.raises(ValueError, match="Unexpected SVM evidence"):
        calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path)


@pytest.mark.parametrize("raw", [False, True])
def test_upstream_warning_vetoes_repair_of_bad_fit(missed_intercept, monkeypatch, raw, tmp_path):
    X, y = _atoms()
    fit = LinearSVC.fit

    def warned(head, *args, **kwargs):
        result = fit(head, *args, **kwargs)
        warnings.warn("upstream convergence warning", ConvergenceWarning)
        return result

    monkeypatch.setattr(LinearSVC, "fit", warned)
    model = _raw("recover") if raw else _nmf()
    with pytest.warns(ConvergenceWarning, match="upstream convergence warning"):
        model.fit(X, y)
    head = model.named_steps["linear_svm"] if raw else model.classifier_
    info = head.svm_diagnostics_
    assert head.n_iter_ < head.max_iter and head.intercept_[0] == 0.
    assert info["status"] == "native_warning" and info["triggers"] == ["upstream"]
    assert info["repair"] is None and info["source"] == "liblinear"
    path = tmp_path / "upstream.json"
    calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path)
    for fold in load_calibration_report(path)["candidates"][0]["folds"]:
        assert fold["status"] == "nonconverged"
        assert fold["diagnostics"]["classifier_convergence_warnings"] == ["upstream convergence warning"]
        assert fold["diagnostics"]["svm_diagnostics"]["triggers"] == ["upstream"]


@pytest.mark.parametrize("mutation", ["missing", "policy"])
def test_rejected_owner_evidence_is_readable_but_never_scored(monkeypatch, tmp_path, mutation):
    X, y = _atoms()
    model = _raw("recover")
    tracked = type(model.named_steps["linear_svm"])
    fit = tracked.fit

    def altered(head, *args, **kwargs):
        result = fit(head, *args, **kwargs)
        if mutation == "missing":
            del head.svm_diagnostics_
        else:
            head.svm_diagnostics_["policy"] = "direct"
        return result

    monkeypatch.setattr(tracked, "fit", altered)
    path = tmp_path / "rejected.json"
    calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    assert report["selected_candidate_index"] is None
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "failed" and "score" not in fold
        assert "svm_diagnostics" not in fold["diagnostics"]
        rejected = fold["rejected_svm_fit"][""]
        if mutation == "missing":
            assert "svm_diagnostics" not in rejected
        else:
            assert rejected["svm_diagnostics"]["policy"] == "direct"
    assert calibration_search(model, {}, X, y, cv=2, refit=False, checkpoint_path=path).report == report


def test_rehashed_warning_and_repair_contradictions(missed_intercept, tmp_path):
    for policy in ("direct", "recover"):
        X, y = _atoms()
        if policy == "recover":
            # The augmented design exceeds one million elements.
            X = np.pad(X, ((0, 0), (0, 999)))
        model = _raw(policy)
        path = tmp_path / f"{policy}.json"
        options = dict(cv=2, refit=False, checkpoint_path=path)
        calibration_search(model, {}, X, y, **options)
        original = path.read_bytes()
        fold = load_calibration_report(path)["candidates"][0]["folds"][0]
        assert fold["status"] == "nonconverged"
        if policy == "recover":
            repair = fold["diagnostics"]["svm_diagnostics"]["repair"]
            assert repair["outcome"] == "size_limit" and repair["steps"] == 0
            mutations = ("limit", "steps", "outcome", "source")
        else:
            mutations = ("trigger", "phase", "notification")
        for mutation in mutations:
            report = json.loads(original)
            fold = report["candidates"][0]["folds"][0]
            info = fold["diagnostics"]["svm_diagnostics"]
            if mutation == "limit":
                info["repair"].update(outcome="no_progress", steps=25)
            elif mutation == "steps":
                info["repair"]["steps"] = 1
            elif mutation == "outcome":
                info["repair"].update(outcome="invented", steps=1)
            elif mutation == "source":
                info["source"] = "refinement"
            elif mutation == "trigger":
                assert "descent" in info["triggers"]
                info["triggers"] = ["sensitivity"]
            elif mutation == "phase":
                fold["svm_fit_warning_stop"] = 0
            else:
                warning = next(w for w in fold["warnings"] if w["is_convergence_warning"])
                warning["message"] = "unrelated upstream warning"
            _reseal(path, report)
            with pytest.raises(ValueError):
                load_calibration_report(path)
            with pytest.raises(ValueError):
                calibration_search(model, {}, X, y, **options)


@pytest.mark.parametrize("fail_all", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_interrupted_failed_recovery_preserves_ranked_retries(monkeypatch, tmp_path, fail_all, wide):
    X, y = _atoms()
    X = np.pad(X, ((0, 0), (0, 127 if wide else 999)))
    fit = LinearSVC.fit
    calls = []

    def stop_at_refit(head, rows, *args, **kwargs):
        calls.append((len(rows), head.C))
        if len(rows) == len(X) and head.C == .5 and calls.count((len(X), .5)) == 1:
            raise KeyboardInterrupt
        result = fit(head, rows, *args, **kwargs)
        if len(rows) == len(X) and (head.C == .25 or fail_all):
            head.intercept_[0] = 0.
            if wide:
                head.coef_.fill(0.)
                head.n_iter_ = int(head.max_iter) - 1
        return result

    monkeypatch.setattr(LinearSVC, "fit", stop_at_refit)
    path = tmp_path / "refit.json"

    def run():
        return calibration_search(_raw("recover"), {"linear_svm__C": [.25, .5]}, X, y,
                                  cv=2, checkpoint_path=path)

    with pytest.raises(KeyboardInterrupt):
        run()
    original = path.read_bytes()
    interrupted = json.loads(original)
    assert interrupted["state"] == "refitting"
    first, = interrupted["final_fit_attempts"]
    assert first["status"] == "nonconverged" and first["candidate_index"] == 0
    repair = first["diagnostics"]["svm_diagnostics"]["repair"]
    if wide:
        assert repair["method"] == "active_set_lsqr" and repair["outcome"] == "iteration_limit"
        assert repair["steps"] == repair["rounds"][0][1] == 1
        repair["work"] += 1
    else:
        assert repair["outcome"] == "size_limit" and repair["steps"] == 0
        repair["steps"] = 1
    _reseal(path, interrupted)
    with pytest.raises(ValueError):
        run()
    path.write_bytes(original)
    if fail_all:
        with pytest.warns(CalibrationFallbackWarning, match="training-majority"):
            result = run()
        assert isinstance(result.estimator, DummyClassifier)
        assert result.report["is_fallback"] and result.report["selected_candidate_index"] is None
        statuses = ["nonconverged", "nonconverged", "fallback"]
    else:
        result = run()
        assert result.report["selected_candidate_index"] == 1 and not result.report["is_fallback"]
        np.testing.assert_array_equal(result.estimator.predict(X), y)
        statuses = ["nonconverged", "valid"]
    report = result.report
    assert report["candidates"] == interrupted["candidates"]
    assert report["final_fit_attempt_start_index"] == 1
    attempts = report["final_fit_attempts"]
    assert attempts[:1] == json.loads(original)["final_fit_attempts"]
    assert [a["status"] for a in attempts[1:]] == statuses
    assert [a["candidate_index"] for a in attempts[1:3]] == [0, 1]
    assert calls == [(12, .25), (12, .25), (12, .5), (12, .5)] + [(24, .25), (24, .5)] * 2
    if fail_all:
        attempts[-1]["diagnostics"] = {"svm_max_iter": 20000}
        _reseal(path, report)
        with pytest.raises(ValueError, match="Unexpected SVM evidence"):
            run()
        attempts[-1].pop("diagnostics")
    # Even a failed attempt from a prior pass remains part of the evidence.
    attempts[0]["diagnostics"]["svm_diagnostics"]["repair"]["steps"] += 1
    _reseal(path, report)
    with pytest.raises(ValueError):
        run()

@pytest.mark.parametrize("phase", ["terminal", "prefix", "refit"])
def test_head_fitted_before_pipeline_failure_is_only_partial_evidence(monkeypatch, tmp_path, phase):
    X, y = _atoms()
    model = _raw("recover")
    path = tmp_path / "incomplete.json"
    if phase == "prefix":
        bad = DummyClassifier(strategy="constant", constant="absent", random_state=13)
        model = _pipeline(("features", _nmf()), ("last", bad))
    else:
        tracked = type(model.named_steps["linear_svm"])
        native = tracked.fit

        def late_error(head, rows, *args, **kwargs):
            native(head, rows, *args, **kwargs)
            if phase == "terminal" or len(rows) == len(y):
                raise ValueError("exception after head fit")
            return head

        monkeypatch.setattr(tracked, "fit", late_error)

    def run():
        return calibration_search(model, {}, X, y, cv=2, refit=phase == "refit", checkpoint_path=path).report

    if phase == "refit":
        with pytest.warns(CalibrationFallbackWarning):
            report = run()
        assert report["is_fallback"]
        failed = report["final_fit_attempts"][:1]
        with pytest.warns(CalibrationFallbackWarning):
            resumed = run()
        assert resumed["final_fit_attempts"][0] == failed[0]
    else:
        report = run()
        assert report["selected_candidate_index"] is None
        assert report == load_calibration_report(path) == run()
        failed = report["candidates"][0]["folds"]
    for row in failed:
        assert row["status"] == "failed" and "score" not in row
        assert "svm_diagnostics" not in row.get("diagnostics", {})
        key = "/features" if phase == "prefix" else ""
        assert row["rejected_svm_fit"][key]["svm_diagnostics"]["policy"] == "recover"


def test_large_native_tolerance_does_not_disable_material_descent(monkeypatch):
    fit = LinearSVC.fit

    def stopped(head, *args, **kwargs):
        fit(head, *args, **kwargs)
        head.coef_.fill(0.)
        head.intercept_.fill(0.)
        return head

    monkeypatch.setattr(LinearSVC, "fit", stopped)
    X, y = np.array([[-1.], [1.]]), [0, 1]
    direct = _raw("direct").set_params(linear_svm__tol=2., linear_svm__C=.5)
    with pytest.warns(ConvergenceWarning, match="descent"):
        direct.fit(X, y)
    head = direct.named_steps["linear_svm"]
    assert head.tol == 2. and not head.converged_ and not head.coef_.any()
    solved = clone(direct).set_params(linear_svm__svm_policy="recover").fit(X, y)
    assert solved.named_steps["linear_svm"].svm_diagnostics_["status"] == "recovered"
    np.testing.assert_allclose(solved.decision_function(X), [-2./3., 2./3.], atol=2.e-14)
