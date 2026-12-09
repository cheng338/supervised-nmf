"""Calibration checkpoints retain call-local rowwise MU iteration counts."""

from copy import deepcopy
from contextvars import copy_context
import json
import sys
from types import SimpleNamespace
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier, _mu_rowwise, classifier, evaluation
from supervised_nmf._calibration_report import _check_calibration_coverage_checkpoint


COUNT = "last_transform_mu_rowwise_capped_rows"
QUERY_ROWS = "last_transform_mu_rowwise_query_rows"


def search(path, *, grid=None, **settings):
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)
    estimator = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                              training_coordinates="fit_transform", max_iter=1, random_state=451, **settings)
    if grid is None:
        grid = {"tol": [1e-4, 0.]}
    return evaluation.calibration_search(estimator, grid, X, y, cv=2, threads=1,
                                         refit=False, checkpoint_path=path).report


def reseal(path, report):
    report["fingerprint"] = evaluation._digest(report["identity"])
    report["checkpoint_sha256"] = evaluation._digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


@pytest.fixture(scope="module")
def diverted_archive(tmp_path_factory):
    path = tmp_path_factory.mktemp("mu-caps") / "cv.json"
    with pytest.MonkeyPatch.context() as patch:
        # Only divert the stock rowwise solver's notification. Its iteration
        # counts, the fit warning, the enclosing recorders and scoring stay real.
        patch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *args, **kwargs: None))
        report = search(path)
        assert evaluation.load_calibration_report(path) == search(path) == report
    capped, fixed_iterations = report["candidates"]
    assert report["selected_candidate_index"] == 1 and fixed_iterations["valid"] and not capped["valid"]
    for fold in capped["folds"]:
        diagnostics = fold["diagnostics"]
        assert fold["status"] == "nonconverged" and diagnostics[COUNT] == diagnostics[QUERY_ROWS] == 8
        assert diagnostics["last_transform_converged"] is False and diagnostics["last_transform_warnings"] == []
    assert all({COUNT, QUERY_ROWS}.isdisjoint(fold["diagnostics"]) for fold in fixed_iterations["folds"])
    return report


@pytest.mark.parametrize("change", ["missing", "zero", "boolean", "float", "negative", "too_many",
                                   "passed", "unperformed", "zero_tol", "unversioned", "old_version"])
def test_cap_evidence_contradictions_cannot_be_read_or_reused(diverted_archive, tmp_path, change):
    report = deepcopy(diverted_archive)
    capped, fixed_iterations = report["candidates"]
    diagnostics = capped["folds"][0]["diagnostics"]
    if change == "missing":
        del diagnostics[COUNT]
    elif change == "passed":
        diagnostics["last_transform_converged"] = True
    elif change == "unperformed":
        diagnostics["last_transform_performed"] = False
    elif change == "zero_tol":
        fixed_iterations["folds"][0]["diagnostics"].update({COUNT: 1, QUERY_ROWS: 8})
    elif change == "unversioned":
        del report["identity"]["mu_rowwise_cap_policy"]
    elif change == "old_version":
        report["identity"]["fold_evidence_version"] = 5
    else:
        diagnostics[COUNT] = {"zero": 0, "boolean": True, "float": 1., "negative": -1, "too_many": 9}[change]
    path = tmp_path / "cv.json"
    reseal(path, report)
    with pytest.raises(ValueError):
        evaluation.load_calibration_report(path)
    with pytest.raises(ValueError):
        _check_calibration_coverage_checkpoint(report)


@pytest.mark.parametrize("value", [None, 0, True, 8., -1, 7, sys.maxsize + 1])
def test_invalid_or_missing_projected_row_count(diverted_archive, tmp_path, value):
    report = deepcopy(diverted_archive)
    diagnostics = report["candidates"][0]["folds"][0]["diagnostics"]
    if value is None:
        del diagnostics[QUERY_ROWS]
    else:
        diagnostics[QUERY_ROWS] = value
    path = tmp_path / "invalid.json"
    reseal(path, report)
    with pytest.raises(ValueError):
        evaluation.load_calibration_report(path)
    with pytest.raises(ValueError):
        _check_calibration_coverage_checkpoint(report)


@pytest.mark.parametrize("phase", ["pending_final_fit", "final_fit_attempts"])
@pytest.mark.parametrize("field", [COUNT, QUERY_ROWS])
def test_refit_has_no_heldout_row_counts(diverted_archive, phase, field):
    report = deepcopy(diverted_archive)
    attempt = {"diagnostics": {field: 2}}
    report[phase] = [attempt] if phase == "final_fit_attempts" else attempt
    with pytest.raises(ValueError, match="without a validation projection"):
        _check_calibration_coverage_checkpoint(report)


@pytest.mark.parametrize("previous_policy", [None, "rowwise-mu-query-cap-v1"])
def test_previous_mu_archive_is_readable(tmp_path, previous_policy):
    path = tmp_path / "cv.json"
    report = search(path)
    for fold in report["candidates"][0]["folds"]:
        diagnostics = fold["diagnostics"]
        del fold["mu_rowwise_query_evidence"]
        if previous_policy is None:
            assert diagnostics["last_transform_warnings"] and diagnostics.pop(COUNT) == 8
            assert diagnostics.pop(QUERY_ROWS) == 8
    if previous_policy is None:
        del report["identity"]["mu_rowwise_cap_policy"]
    else:
        report["identity"]["mu_rowwise_cap_policy"] = previous_policy
    reseal(path, report)
    assert evaluation.load_calibration_report(path) == report
    with pytest.raises(ValueError, match="incompatible"):
        search(path)


@pytest.mark.parametrize("changed_policy", [False, True])
def test_archived_mu_cap_survives_diverted_replay(tmp_path, monkeypatch, changed_policy):
    captured = []
    settings = {}
    if changed_policy:
        settings = dict(grid={"n_neighbors": [1, 2]}, mu_projection="batch", tol=0)
        original = NMFClassifier.predict

        def predict(model, rows):
            if model.n_neighbors != 1:
                return original(model, rows)
            basis = model.decomposition_
            saved = model.mu_projection_, basis.tol, basis.max_iter
            try:
                model.mu_projection_, basis.tol, basis.max_iter = "rowwise", 1e-4, 2
                return original(model, rows)
            finally:
                model.mu_projection_, basis.tol, basis.max_iter = saved

        monkeypatch.setattr(NMFClassifier, "predict", predict)

    def replay(message, category, **kwargs):
        if "during rowwise MU projection" in str(message):
            captured.append(str(message))
        else:
            warnings.warn(message, category, **kwargs)

    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))
    path = tmp_path / "replay.json"
    report = search(path, **settings)
    assert evaluation.load_calibration_report(path) == search(path, **settings) == report
    for fold in report["candidates"][0]["folds"]:
        diagnostics = fold["diagnostics"]
        assert fold["status"] == "nonconverged" and diagnostics[COUNT] == 8
        assert diagnostics["last_transform_warnings"] == [captured[0]]
        assert captured[0] not in [item["message"] for item in fold["warnings"]]


def test_partial_resume_allows_custom_transform_without_stock_record(tmp_path, monkeypatch):
    path = tmp_path / "custom.json"
    original = NMFClassifier.transform

    def transform(model, X):
        return original(model, X)

    monkeypatch.setattr(NMFClassifier, "transform", transform)
    writer = evaluation.write_json

    def interrupt(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("saved custom fold")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="saved custom fold"):
            search(path)
    partial = json.loads(path.read_bytes())
    saved = partial["candidates"][0]["folds"][0]
    assert "score" in saved and "last_transform_performed" not in saved["diagnostics"]
    _check_calibration_coverage_checkpoint(partial)
    # Observe the first durable write for the next fold after reopening.
    def stop_when_reused(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 2:
            raise RuntimeError("reused custom fold")

    monkeypatch.setattr(evaluation, "write_json", stop_when_reused)
    with pytest.raises(RuntimeError, match="reused custom fold"):
        search(path)
    assert json.loads(path.read_bytes())["candidates"][0]["folds"][0] == saved


@pytest.mark.parametrize("expanded", [False, True])
def test_interrupted_calibration_reuses_the_verified_mu_fold(tmp_path, monkeypatch, expanded):
    path = tmp_path / "cv.json"
    if expanded:
        original = NMFClassifier.predict

        def predict(model, rows):
            predictions = original(model, np.concatenate([rows, rows]))
            return predictions[:len(rows)]

        monkeypatch.setattr(NMFClassifier, "predict", predict)
    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *args, **kwargs: None))
    writer = evaluation.write_json

    def stop_after_one_fold(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("stopped after saving the first fold")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", stop_after_one_fold)
        with pytest.raises(RuntimeError, match="stopped after saving"):
            search(path)
    partial = json.loads(path.read_bytes())
    first = partial["candidates"][0]["folds"][0]
    assert len(partial["folds"][first["fold"]]["validation_indices"]) == 8
    assert first["diagnostics"][COUNT] == first["diagnostics"][QUERY_ROWS] == (16 if expanded else 8)
    assert not first["diagnostics"]["last_transform_warnings"]
    inconsistent = deepcopy(partial)
    del inconsistent["candidates"][0]["folds"][0]["diagnostics"][COUNT]
    changed = tmp_path / "changed.json"
    reseal(changed, inconsistent)
    with pytest.raises(ValueError, match="query convergence"):
        search(changed)
    resumed = search(path)
    assert resumed["candidates"][0]["folds"][0] == first
    assert resumed["selected_candidate_index"] == 1 and evaluation.load_calibration_report(path) == resumed


@pytest.mark.parametrize("last_capped", [False, True])
@pytest.mark.parametrize("divert", [False, True])
def test_repeated_rowwise_calls_keep_evidence_and_the_last_prediction(tmp_path, monkeypatch, last_capped, divert):
    original = NMFClassifier.predict
    labels = []

    def predict(model, rows):
        if model.n_neighbors != 1:
            return original(model, rows)
        basis = model.decomposition_
        previous = basis.tol
        try:
            basis.tol = 1e-4
            original(model, rows)
            basis.tol = 1e-4 if last_capped else 0.
            result = original(model, rows)
            labels.append(result.copy())
            return result
        finally:
            basis.tol = previous

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    if divert:
        monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
            catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter,
            warn=lambda *args, **kwargs: None))
    path = tmp_path / "repeat.json"
    settings = dict(grid={"n_neighbors": [1, 2]}, tol=0.)
    report = search(path, **settings)
    assert evaluation.load_calibration_report(path) == search(path, **settings) == report
    assert report["selected_candidate_index"] == 1 and len(labels) == 2
    for fold, predictions in zip(report["candidates"][0]["folds"], labels):
        d = fold["diagnostics"]
        entries = fold["mu_rowwise_query_evidence"]
        checked = fold["convergence_check"]
        truth = np.tile([0, 1], 8)[report["folds"][fold["fold"]]["validation_indices"]]
        assert fold["score"] == fold["accuracy"] == np.mean(truth == predictions)
        assert fold["status"] == "nonconverged" and d["converged"] is True
        assert d["last_transform_converged"] is (not last_capped)
        assert checked["flag_checks"]["last_transform_converged"]["passed"] is (not last_capped)
        assert checked["reason"] == ("warning" if not divert else "estimator" if last_capped else "mu_rowwise_cap")
        assert [entry["reported"] for entry in entries] == ([False, True] if last_capped else [False])
        assert all(entry["capped_rows"] == entry["query_rows"] == 8 for entry in entries)
        assert (d.get(COUNT), d.get(QUERY_ROWS)) == ((8, 8) if last_capped else (None, None))
        for entry in entries:
            i, = entry["replayed"]
            if divert:
                assert i is None
            else:
                assert fold["warnings"][i]["message"] == entry["warnings"][0]

    if last_capped and not divert:
        # One recorded occurrence cannot corroborate two local emissions.
        forged = deepcopy(report)
        first, second = forged["candidates"][0]["folds"][0]["mu_rowwise_query_evidence"]
        second["replayed"] = first["replayed"]
        reseal(path, forged)
        with pytest.raises(ValueError, match="NMF (query convergence|convergence diagnostics omit a recorded stock solver warning)"):
            evaluation.load_calibration_report(path)
        with pytest.raises(ValueError, match="NMF query convergence"):
            _check_calibration_coverage_checkpoint(forged)


@pytest.mark.parametrize("divert", ["peer", "all"])
def test_peer_warning_in_rowwise_capture_has_independent_replay_evidence(monkeypatch, tmp_path, divert):
    peer = "concurrent diagnostic during projection"
    def inject(message, category, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(copy_context().run, warnings.warn, peer, ConvergenceWarning).result(timeout=5)
        warnings.warn(message, category, **kwargs)

    def replay(message, category, **kwargs):
        if str(message) == peer or divert == "all" and "during rowwise MU projection" in str(message):
            return
        warnings.warn(message, category, **kwargs)

    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=inject))
    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))
    path = tmp_path / "peer.json"
    report = search(path)
    assert evaluation.load_calibration_report(path) == search(path) == report
    assert report["selected_candidate_index"] == 1
    for fold in report["candidates"][0]["folds"]:
        entry, = fold["mu_rowwise_query_evidence"]
        assert entry["reported"] and entry["capped_rows"] == 8
        assert entry["warnings"] == fold["diagnostics"]["last_transform_warnings"]
        assert entry["warnings"][0] == peer and entry["replayed"][0] is None
        assert (entry["replayed"][1] is None) is (divert == "all")
        assert peer not in [w["message"] for w in fold["warnings"]]

    # A local capture cannot explain an unrelated solver warning recorded
    # after the last owned replay; fit-phase witnesses are still required.
    for edit in ("extra", "missing_fit"):
        changed = deepcopy(report)
        fold = changed["candidates"][0]["folds"][0]
        if edit == "extra":
            fit_message = fold["diagnostics"]["factorization_convergence_warnings"][0]
            fold["warnings"].append(next(w for w in fold["warnings"] if w["message"] == fit_message))
            fold["convergence_check"]["warnings_checked"] += 1
        else:
            fold["diagnostics"]["factorization_convergence_warnings"].append("absent fit warning")
            fold["diagnostics"]["convergence_warnings"].append("absent fit warning")
        reseal(path, changed)
        with pytest.raises(ValueError, match="NMF"):
            evaluation.load_calibration_report(path)
        with pytest.raises(ValueError, match="NMF"):
            _check_calibration_coverage_checkpoint(changed)


@pytest.mark.parametrize("score_fails", [False, True])
@pytest.mark.parametrize("kind", ["changing_display", "replacement", "two_replacements"])
def test_exceptional_replay_preserves_actual_observations(tmp_path, monkeypatch, kind, score_fails):
    class ChangingDisplay(ConvergenceWarning):
        displays = 0

        def __str__(self):
            self.displays += 1
            return f"query warning display {self.displays}"

    if kind == "changing_display":
        def warn(message, category, **kwargs):
            warnings.warn(ChangingDisplay())
            warnings.warn(message, category, **kwargs)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=warn))
    else:
        def replay(message, category, **kwargs):
            if "during rowwise MU projection" in str(message):
                for _ in range(2 if kind == "two_replacements" else 1):
                    warnings.warn(category(*message.args), category, **kwargs)
            else:
                warnings.warn(message, category, **kwargs)
        monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
            catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))

    if score_fails:
        def fail_score(*args, **kwargs):
            raise ValueError("scoring interrupted after projection")
        monkeypatch.setattr(evaluation, "_score_calibration_fold", fail_score)

    path = tmp_path / "exceptional.json"
    report = search(path)
    assert evaluation.load_calibration_report(path) == search(path) == report
    for fold in report["candidates"][0]["folds"]:
        query, = fold["mu_rowwise_query_evidence"]
        window, = query["replay_windows"]
        pos, start, records = window["position"], window["start"], window["observed"]
        assert records == fold["warnings"][start:start + len(records)]
        assert pos == 0 and len(records) == (2 if kind == "two_replacements" else 1)
        if kind == "changing_display":
            assert query["replayed"][pos] == start
            assert query["warnings"][pos] != records[0]["message"]
            assert records[0]["category"] == "ChangingDisplay"
        else:
            assert query["replayed"][pos] is None
            assert all(item["message"] == query["warnings"][pos] for item in records)
        assert fold["status"] == ("failed" if score_fails else "nonconverged")
        assert ("score" in fold) is (not score_fails)

    for edit in ("outside", "window"):
        changed = deepcopy(report)
        fold = changed["candidates"][0]["folds"][0]
        window = fold["mu_rowwise_query_evidence"][0]["replay_windows"][0]
        if edit == "outside":
            # A scalar stock cap outside every replay window is still surplus.
            cap = fold["diagnostics"]["factorization_convergence_warnings"][0]
            fold["warnings"].append(next(w.copy() for w in fold["warnings"] if w["message"] == cap))
            if "convergence_check" in fold:
                fold["convergence_check"]["warnings_checked"] += 1
        else:
            window["observed"][0]["message"] = "unobserved display"
        reseal(path, changed)
        with pytest.raises(ValueError, match="NMF"):
            evaluation.load_calibration_report(path)
        with pytest.raises(ValueError, match="NMF"):
            _check_calibration_coverage_checkpoint(changed)


@pytest.mark.parametrize("score_fails", [False, True])
def test_partial_resume_checks_unqualified_scalar_cap_without_receipt(tmp_path, monkeypatch, score_fails):
    original = NMFClassifier.predict
    def predict(model, rows):
        basis = model.decomposition_
        previous = basis.tol
        try:
            basis.tol = 1e-4
            original(model, rows)
            basis.tol = 0.
            return original(model, rows)
        finally:
            basis.tol = previous

    scalar = "Maximum number of iterations 1 reached. Increase it to improve convergence."
    def scalar_warning(message, category, **kwargs):
        warnings.warn(scalar, category, **kwargs)

    if score_fails:
        def fail_score(*args, **kwargs):
            raise ValueError("scoring stopped")
        monkeypatch.setattr(evaluation, "_score_calibration_fold", fail_score)
    monkeypatch.setattr(NMFClassifier, "predict", predict)
    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=scalar_warning))
    writer = evaluation.write_json
    def stop_after_first(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("one fold saved")
    path = tmp_path / "scalar.json"
    settings = dict(grid={"n_neighbors": [1]}, tol=0.)
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", stop_after_first)
        with pytest.raises(RuntimeError, match="one fold saved"):
            search(path, **settings)
    partial = json.loads(path.read_bytes())
    _check_calibration_coverage_checkpoint(partial)
    fold = partial["candidates"][0]["folds"][0]
    assert fold["diagnostics"]["last_transform_converged"] is True
    assert [item["message"] for item in fold["warnings"] if item["is_convergence_warning"]] == [scalar]
    assert fold.pop("mu_rowwise_query_evidence")[0]["capped_rows"] == 8
    reseal(path, partial)
    with pytest.raises(ValueError, match="omit a recorded stock solver warning"):
        search(path, **settings)


@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize("emit_convergence", [True, False])
def test_ordinary_warning_replay_observes_outer_convergence(tmp_path, monkeypatch, capped, emit_convergence):
    notice = "ordinary rowwise diagnostic"
    cap = "Maximum number of iterations 1 reached. Increase it to improve convergence."
    native = _mu_rowwise._native_rows
    def project(*args, **kwargs):
        warnings.warn(notice, UserWarning)
        return native(*args, **kwargs)

    def replay(message, category, **kwargs):
        if emit_convergence and category is UserWarning and message.args == (notice,):
            warnings.warn(cap, ConvergenceWarning)
        warnings.warn(message, category, **kwargs)

    monkeypatch.setattr(_mu_rowwise, "_native_rows", project)
    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))
    path = tmp_path / "ordinary.json"
    settings = dict(grid={"tol": [1e-4 if capped else 0.]})
    writer = evaluation.write_json
    def interrupt(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("first fold recorded")
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="first fold recorded"):
            search(path, **settings)
    partial = json.loads(path.read_bytes())
    saved = partial["candidates"][0]["folds"][0]
    _check_calibration_coverage_checkpoint(partial)
    report = search(path, **settings)
    assert report["candidates"][0]["folds"][0] == saved
    assert evaluation.load_calibration_report(path) == search(path, **settings) == report
    assert report["selected_candidate_index"] == (None if capped or emit_convergence else 0)
    for fold in report["candidates"][0]["folds"]:
        diagnostics = fold["diagnostics"]
        assert fold["status"] == ("nonconverged" if capped or emit_convergence else "valid")
        assert diagnostics["last_transform_converged"] is (not capped)
        assert diagnostics["factorization_converged"] is (not capped)
        assert fold["score"] == fold["accuracy"]
        if not capped and not emit_convergence:
            assert "mu_rowwise_query_evidence" not in fold
            assert [w["message"] for w in fold["warnings"]] == [notice]
            continue
        entry, = fold["mu_rowwise_query_evidence"]
        assert entry["reported"] and (entry.get("capped_rows") == 8 if capped else "capped_rows" not in entry)
        if emit_convergence:
            window, = entry["replay_windows"]
            assert window["position"] is None
            assert [(w["message"], w["is_convergence_warning"]) for w in window["observed"]] == [
                (cap, True), (notice, False)]
        else:
            assert "replay_windows" not in entry
    if emit_convergence:
        for changed in (deepcopy(report), partial):
            fold = changed["candidates"][0]["folds"][0]
            window = fold["mu_rowwise_query_evidence"][0]["replay_windows"][0]
            fold["warnings"].append(window["observed"][0].copy())
            fold["convergence_check"]["warnings_checked"] += 1
            reseal(path, changed)
            with pytest.raises(ValueError, match="omit a recorded stock solver warning"):
                _check_calibration_coverage_checkpoint(changed)
            if changed["state"] == "cv_completed":
                with pytest.raises(ValueError, match="omit a recorded stock solver warning"):
                    evaluation.load_calibration_report(path)
