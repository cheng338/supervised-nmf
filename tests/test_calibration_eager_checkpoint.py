"""Custom eager predictions retain their observed warnings on checkpoint recovery."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
import sys
from threading import Event
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import NMFClassifier, classifier, evaluation
from supervised_nmf._calibration import _score_label_values


@pytest.mark.parametrize("emitter", ["direct", "donor", "ordinary", "error"])
def test_eager_prediction_checkpoint_recovery(tmp_path, monkeypatch, emitter):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    settings = dict(solver="mu", screening="none", n_components=2, n_neighbors=1,
                    training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    donor = NMFClassifier(**settings).fit(X, y)
    donor.decomposition_.tol = 1e-4
    template = NMFClassifier(**settings)
    calls = []

    def predict(recipient, rows):
        assert type(recipient) is NMFClassifier and recipient is not donor and recipient is not template
        calls.append(recipient)
        if emitter == "donor":
            donor.transform(rows[:3])
        else:
            warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.",
                          UserWarning if emitter == "ordinary" else ConvergenceWarning)
        if emitter == "error":
            raise LookupError("eager prediction interrupted")
        return np.zeros(len(rows), dtype=int)

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "eager.json"

    def run():
        return evaluation.calibration_search(template, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report

    writer = evaluation.write_json
    def stop_after_fold(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("first fold saved")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", stop_after_fold)
        with pytest.raises(RuntimeError, match="first fold saved"):
            run()
    saved, = json.loads(path.read_bytes())["candidates"][0]["folds"]
    assert len(calls) == 1
    report = run()
    candidate, = report["candidates"]
    assert saved == candidate["folds"][0]
    assert evaluation.load_calibration_report(path) == run() == report
    assert len(calls) == 2 and calls[0] is not calls[1]
    assert candidate["valid"] is (emitter == "ordinary")
    assert report["selected_candidate_index"] == (0 if emitter == "ordinary" else None)
    for fold in candidate["folds"]:
        warning, = fold["warnings"]
        assert warning["is_convergence_warning"] is (emitter != "ordinary")
        if emitter == "donor":
            assert "3 rows during rowwise MU projection" in warning["message"]
        else:
            assert warning["message"] == "Maximum number of iterations 1 reached. Increase it to improve convergence."
        assert fold["diagnostics"]["last_transform_performed"] is False
        assert "mu_rowwise_query_evidence" not in fold
        if emitter == "error":
            assert fold["status"] == "failed" and "score" not in fold
            assert (fold["error_type"], fold["error"]) == ("LookupError", "eager prediction interrupted")
        else:
            assert fold["status"] == ("valid" if emitter == "ordinary" else "nonconverged")
            assert fold["score"] == fold["accuracy"] == .5


def _write_report(path, report):
    report["fingerprint"] = evaluation._digest(report["identity"])
    report["checkpoint_sha256"] = evaluation._digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


@pytest.mark.parametrize("solver, mode", [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
def test_distinguish_fit_public_query_and_output_warning_occurrences(tmp_path, monkeypatch, solver, mode):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver=solver, mu_projection=mode, screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=1e-4, random_state=451)
    path = tmp_path / "mixed.json"

    def predict(recipient, rows):
        text, = recipient.factorization_convergence_warnings_
        warnings.warn(text, ConvergenceWarning)
        recipient.transform(rows)
        warnings.warn(text, ConvergenceWarning)

        class Labels:
            def __array__(self, dtype=None, copy=None):
                warnings.warn(text, ConvergenceWarning)
                return np.zeros(len(rows), dtype=int if dtype is None else dtype)
        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)

    def search():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1, refit=False, checkpoint_path=path).report

    report = search()
    assert evaluation.load_calibration_report(path) == search() == report
    assert report["selected_candidate_index"] is None
    for fold in report["candidates"][0]["folds"]:
        assert fold["score"] == .5 and fold["status"] == "nonconverged"
        fit, first, query, after, output = fold["warnings"]
        assert fit == first == after == output
        if mode != "rowwise":
            assert query == fit
        observed = fold["nmf_predict_warning_observation"]
        assert (observed["warning_start"], observed["warning_stop"]) == (1, 4)
        assert observed["records"] == [{"index": 1, "observed": first}, {"index": 3, "observed": after}]
        owned, = (fold["mu_rowwise_query_evidence"] if mode == "rowwise" else observed["projection_replays"])
        assert owned["reported"] and owned["replayed"] == [2]
        assert owned["warnings"] == fold["diagnostics"]["last_transform_warnings"] == [query["message"]]
        assert fold["nmf_output_warning_observation"]["records"] == [{"index": 4, "observed": output}]

    for corruption in ("claim_fit", "claim_owned", "claim_output", "lose_record", "lose_projection", "old_policy"):
        changed = deepcopy(report)
        fold = changed["candidates"][0]["folds"][0]
        observed = fold["nmf_predict_warning_observation"]
        if corruption == "claim_fit":
            observed["warning_start"] = 0
            observed["records"].insert(0, {"index": 0, "observed": fold["warnings"][0]})
        elif corruption == "claim_owned":
            observed["records"].insert(1, {"index": 2, "observed": fold["warnings"][2]})
        elif corruption == "claim_output":
            observed["warning_stop"] = 5
            observed["records"].append({"index": 4, "observed": fold["warnings"][4]})
        elif corruption == "lose_record":
            observed["records"].pop()
        elif corruption == "lose_projection":
            if mode == "rowwise":
                del fold["mu_rowwise_query_evidence"]
            else:
                del observed["projection_replays"]
        else:
            changed["identity"]["mu_rowwise_cap_policy"] = "rowwise-mu-query-cap-v3"
        _write_report(path, changed)
        with pytest.raises(ValueError):
            evaluation.load_calibration_report(path)
        with pytest.raises(ValueError):
            search()


@pytest.mark.parametrize("raises", [False, True])
def test_custom_predict_descriptor_warning_precedes_invocation(tmp_path, monkeypatch, raises):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    stock = NMFClassifier.predict
    resolved = []

    class Prediction:
        def __get__(self, recipient, owner):
            if recipient is None:
                return stock
            resolved.append(recipient)
            warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.", ConvergenceWarning)
            if raises:
                raise LookupError("getter failed")
            return stock.__get__(recipient, owner)

    monkeypatch.setattr(NMFClassifier, "predict", Prediction())
    path = tmp_path / "getter.json"
    options = dict(cv=2, threads=1, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(model, {}, X, y, **options).report
    assert evaluation.load_calibration_report(path) == evaluation.calibration_search(model, {}, X, y, **options).report == report
    assert len(resolved) == 2 and resolved[0] is not resolved[1]
    for fold in report["candidates"][0]["folds"]:
        assert fold["nmf_predict_warning_observation"]["records"] == [{"index": 0, "observed": fold["warnings"][0]}]
        assert fold["diagnostics"]["last_transform_performed"] is (not raises)
        if raises:
            assert fold["status"] == "failed" and fold["error"] == "getter failed" and "score" not in fold
        else:
            assert fold["status"] == "nonconverged" and "score" in fold


@pytest.mark.parametrize("name, route", [
    ("accuracy", "stock"), ("balanced_accuracy", "deferred"), ("accuracy", "ordinary"),
    ("balanced_accuracy", "metric_error"), ("accuracy", "before_error"),
])
def test_score_callbacks_keep_public_and_deferred_warning_boundaries(tmp_path, monkeypatch, name, route):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    # At positive tolerance both the stock fit and batch query emit the
    # same scalar warning that the scorer deliberately repeats.
    model = NMFClassifier(solver="mu", mu_projection="batch", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=1e-4, random_state=451)
    cap = "Maximum number of iterations 1 reached. Increase it to improve convergence."
    category = UserWarning if route == "ordinary" else ConvergenceWarning
    events = []

    class Scorer(str):
        def __ne__(self, other):
            if sys._getframe(1).f_code is evaluation._score_calibration_fold.__code__:
                events.append("before")
                warnings.warn(cap, category)
                if route == "before_error":
                    raise LookupError("before labels")
            return str.__ne__(self, other)

        def __hash__(self):
            if sys._getframe(1).f_code is _score_label_values.__code__:
                events.append("metric")
                warnings.warn(cap, category)
                if route == "metric_error":
                    raise LookupError("in metric")
            return str.__hash__(self)

    if route == "deferred":
        def predict(recipient, rows):
            class Labels:
                def __array__(self, dtype=None, copy=None):
                    recipient.transform(rows)
                    warnings.warn("label conversion notice", ConvergenceWarning)
                    return np.zeros(len(rows), dtype=int if dtype is None else dtype)
            return Labels()
        monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "scorer.json"

    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1, refit=False,
                                             scoring=Scorer(name), checkpoint_path=path).report

    if route in ("before_error", "metric_error"):
        writer = evaluation.write_json
        def interrupt(destination, current):
            writer(destination, current)
            if len(current["candidates"][0]["folds"]) == 1:
                raise RuntimeError("scorer failure saved")

        with monkeypatch.context() as patch:
            patch.setattr(evaluation, "write_json", interrupt)
            with pytest.raises(RuntimeError, match="scorer failure saved"):
                run()
        saved, = json.loads(path.read_bytes())["candidates"][0]["folds"]
        assert saved["status"] == "failed" and "score" not in saved
    report = run()
    if route in ("before_error", "metric_error"):
        assert report["candidates"][0]["folds"][0] == saved
    assert evaluation.load_calibration_report(path) == run() == report
    assert events == (["before"] if route == "before_error" else ["before", "metric"]) * 2
    for fold in report["candidates"][0]["folds"]:
        assert [w["message"] for w in fold["warnings"]] == [
            "label conversion notice" if route == "deferred" and i == 3 else cap for i in range(len(fold["warnings"]))]
        if route in ("before_error", "metric_error"):
            assert fold["status"] == "failed" and fold["error_type"] == "LookupError" and "score" not in fold
        else:
            assert fold["status"] == "nonconverged" and "score" in fold
        if route == "ordinary":
            assert "nmf_score_warning_observation" not in fold
            assert [w["is_convergence_warning"] for w in fold["warnings"]] == [True, True, False, False]
            continue
        score = fold["nmf_score_warning_observation"]
        indices = [item["index"] for item in score["records"]]
        if route == "deferred":
            assert score["output_interval"] == [2, 4]
            assert indices == [1, 4]
            assert fold["nmf_output_projection_replay"]["replayed"] == [2]
            assert fold["nmf_output_warning_observation"]["records"] == [{"index": 3, "observed": fold["warnings"][3]}]
        else:
            assert "output_interval" not in score
            assert indices == ([2] if route == "before_error" else [2, 3])
        assert (score["warning_start"], score["warning_stop"]) == (indices[0], indices[-1] + 1)

    if route in ("stock", "deferred"):
        corruptions = ("omit", "claim_projection", "duplicate", "old_policy")
        if route == "deferred":
            corruptions += ("omit_output",)
        for corruption in corruptions:
            changed = deepcopy(report)
            fold = changed["candidates"][0]["folds"][0]
            score = fold["nmf_score_warning_observation"]
            if corruption == "omit":
                del fold["nmf_score_warning_observation"]
            elif corruption == "omit_output":
                del fold["nmf_output_warning_observation"]
            elif corruption == "duplicate":
                score["records"].append(score["records"][-1])
            elif corruption == "old_policy":
                changed["identity"]["mu_rowwise_cap_policy"] = "rowwise-mu-query-cap-v3"
            elif route == "stock":
                score["warning_start"] -= 1
                score["records"].insert(0, {"index": 1, "observed": fold["warnings"][1]})
            else:
                score["output_interval"][0] += 1
                score["records"].insert(1, {"index": 2, "observed": fold["warnings"][2]})
            _write_report(path, changed)
            with pytest.raises(ValueError):
                evaluation.load_calibration_report(path)
            with pytest.raises(ValueError):
                run()


@pytest.mark.parametrize("mode, tol, fail", [("batch", 0., False), ("batch", 1e-4, False), ("rowwise", 1e-4, True)])
def test_native_predict_can_delegate_to_warning_producing_head(tmp_path, monkeypatch, mode, tol, fail):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", mu_projection=mode, screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=tol, random_state=451)
    cap = "Maximum number of iterations 1 reached. Increase it to improve convergence."
    stock_vote = KNeighborsClassifier.predict
    calls = []

    def vote(head, coordinates):
        result = stock_vote(head, coordinates)
        calls.append(head)
        warnings.warn(cap, ConvergenceWarning)
        if fail:
            raise LookupError("vote failed")
        return result

    monkeypatch.setattr(KNeighborsClassifier, "predict", vote)
    path = tmp_path / "head.json"
    options = dict(cv=2, refit=False, threads=1, checkpoint_path=path)
    report = evaluation.calibration_search(model, {}, X, y, **options).report
    assert evaluation.load_calibration_report(path) == evaluation.calibration_search(model, {}, X, y, **options).report == report
    assert len(calls) == 2 and calls[0] is not calls[1]
    for fold in report["candidates"][0]["folds"]:
        outer = fold["warnings"]
        assert len(outer) == (3 if tol else 1) and outer[-1]["message"] == cap
        predict = fold["nmf_predict_warning_observation"]
        assert predict["records"] == [{"index": len(outer) - 1, "observed": outer[-1]}]
        assert fold["diagnostics"]["last_transform_converged"] is (not tol)
        if tol:
            receipt, = (fold["mu_rowwise_query_evidence"] if mode == "rowwise" else predict["projection_replays"])
            assert receipt["reported"] and receipt["replayed"] == [1]
            assert receipt["warnings"] == fold["diagnostics"]["last_transform_warnings"] == [outer[1]["message"]]
        else:
            assert fold["diagnostics"]["last_transform_warnings"] == [] and "projection_replays" not in predict
        if fail:
            assert fold["status"] == "failed" and "score" not in fold
            assert (fold["error_type"], fold["error"]) == ("LookupError", "vote failed")
        else:
            assert fold["status"] == "nonconverged" and fold["score"] == fold["accuracy"]


def test_stock_batch_query_preserves_warning_displays(tmp_path, monkeypatch):
    class Reference(NMFClassifier):
        pass

    class NativeWarning(ConvergenceWarning):
        calls = 0

        def __str__(self):
            self.calls += 1
            return f"native display {self.calls}"

    messages = []
    project = classifier._project_coordinates

    def native(*args, **kwargs):
        message = NativeWarning()
        messages.append(message)
        warnings.warn(message)
        return project(*args, **kwargs)

    monkeypatch.setattr(classifier, "_project_coordinates", native)
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    def run(estimator, path=None):
        messages.clear()
        model = estimator(solver="mu", mu_projection="batch", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
        report = evaluation.calibration_search(model, {}, X, y, cv=2, threads=1, refit=False, checkpoint_path=path).report
        return report, [w.calls for w in messages]

    reference, expected = run(Reference)
    path = tmp_path / "displays.json"
    report, actual = run(NMFClassifier, path)
    assert len(actual) == 2 and actual == expected
    assert evaluation.load_calibration_report(path) == report
    for fold, base in zip(report["candidates"][0]["folds"], reference["candidates"][0]["folds"]):
        assert fold["warnings"] == base["warnings"] and fold["score"] == base["score"]
        replay, = fold["nmf_predict_warning_observation"]["projection_replays"]
        window, = replay["replay_windows"]
        assert replay["reported"] and window["observed"] == fold["warnings"]


@pytest.mark.parametrize("publishes", [False, True], ids=["absent", "custom_fields"])
def test_completed_checkpoint_accepts_observed_custom_transform(tmp_path, monkeypatch, publishes):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    stock = NMFClassifier.transform
    calls = []
    def transform(recipient, rows):
        calls.append(recipient)
        coordinates = stock(recipient, rows)
        if publishes:
            recipient.last_transform_converged_ = False
            recipient.last_transform_warnings_ = ["custom qualification"]
        return coordinates
    monkeypatch.setattr(NMFClassifier, "transform", transform)
    path = tmp_path / "custom-transform.json"
    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report
    report = run()
    assert len(calls) == 2 and calls[0] is not calls[1]
    for fold in report["candidates"][0]["folds"]:
        assert "last_transform_performed" not in fold["diagnostics"]
        assert fold["status"] == ("nonconverged" if publishes else "valid") and "score" in fold
        assert fold["warnings"] == []
    assert evaluation.load_calibration_report(path) == run() == report and len(calls) == 2
    for corruption in ("missing", "foreign", "missing_fit", "old_policy"):
        changed = deepcopy(report)
        fold = changed["candidates"][0]["folds"][0]
        record = fold["nmf_custom_projection_report"]
        assert record == {"dispatch": "transform", "fields": ["last_transform_converged", "last_transform_warnings"]
                          if publishes else []}
        if corruption == "missing":
            del fold["nmf_custom_projection_report"]
        elif corruption == "foreign":
            record["fields"].append("last_transform_performed")
        elif corruption == "old_policy":
            changed["identity"]["mu_rowwise_cap_policy"] = "rowwise-mu-query-cap-v3"
        else:
            diagnostics = fold["diagnostics"]
            diagnostics["converged"] = diagnostics["factorization_converged"] = False
            diagnostics["convergence_warnings"] = diagnostics["factorization_convergence_warnings"] = ["absent fit warning"]
        _write_report(path, changed)
        with pytest.raises(ValueError):
            evaluation.load_calibration_report(path)
        with pytest.raises(ValueError):
            run()


@pytest.mark.parametrize("mode", ["rowwise", "batch"])
@pytest.mark.parametrize("forward", [False, True])
def test_eager_replay_excludes_nested_query_in_copied_context(tmp_path, monkeypatch, mode, forward):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", mu_projection=mode, screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    pending, queries = [], []
    def replay(message, category, **kwargs):
        if pending:
            context, recipient, rows = pending.pop()
            queries.append(context.run(recipient.transform, rows[:2]).shape)
        if forward:
            warnings.warn(message, category, **kwargs)

    def predict(recipient, rows):
        recipient.decomposition_.tol = 1e-4
        pending.append((copy_context(), recipient, rows))
        coordinates = recipient.transform(rows)
        return recipient.classifier_.predict(coordinates)

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        warn=replay, catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter))
    path = tmp_path / "nested.json"
    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report
    report = run()
    assert evaluation.load_calibration_report(path) == run() == report and queries == [(2, 2), (2, 2)]
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "nonconverged" and "score" in fold
        outer = fold["warnings"]
        assert len(outer) == (2 if forward else 0)
        if mode == "rowwise":
            receipt, = fold["mu_rowwise_query_evidence"]
            assert receipt["capped_rows"] == receipt["query_rows"] == 8
        else:
            receipt, = fold["nmf_predict_warning_observation"]["projection_replays"]
        assert receipt["reported"] and receipt["warnings"] == fold["diagnostics"]["last_transform_warnings"]
        assert receipt["replayed"] == [1 if forward else None]
        if forward:
            assert receipt["replay_windows"] == [{"position": 0, "start": 0, "observed": outer}]


@pytest.mark.parametrize("copied", [False, True])
def test_unknown_task_can_verify_the_original_eager_context(tmp_path, monkeypatch, copied):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    monkeypatch.setattr(classifier, "_current_owner", lambda: None)
    def predict(recipient, rows):
        recipient.decomposition_.tol = 1e-4
        if copied:
            copy_context().run(recipient.transform, rows)
        else:
            recipient.transform(rows)
        return np.zeros(len(rows), dtype=int)
    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "owner.json"
    options = dict(cv=2, threads=1, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(model, {}, X, y, **options).report
    assert evaluation.load_calibration_report(path) == report
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "nonconverged" and fold["score"] == .5
        assert fold["diagnostics"]["last_transform_performed"] is (not copied)
        assert ("mu_rowwise_query_evidence" in fold) == (not copied)
        assert ("nmf_predict_warning_observation" in fold) == copied


@pytest.mark.parametrize("warn", [False, True])
def test_failed_predict_lookup_replaces_transform(tmp_path, monkeypatch, warn):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    lookups, transforms, transform_reads = [], [], []
    ordinary_get = NMFClassifier.__getattribute__
    def get(recipient, name):
        if name == "transform" and any(item is recipient for item in lookups):
            transform_reads.append(recipient)
        return ordinary_get(recipient, name)

    class Prediction:
        def __get__(self, recipient, owner):
            if recipient is None:
                return self
            lookups.append(recipient)
            def transform(rows):
                transforms.append(recipient)
                return rows
            recipient.transform = transform
            if warn:
                warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.", ConvergenceWarning)
            raise LookupError("lookup failed before prediction")

    monkeypatch.setattr(NMFClassifier, "__getattribute__", get)
    monkeypatch.setattr(NMFClassifier, "predict", Prediction())
    path = tmp_path / "failed-lookup.json"
    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report
    writer = evaluation.write_json
    def stop_after_one(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("saved incomplete CV")
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", stop_after_one)
        with pytest.raises(RuntimeError, match="saved incomplete CV"):
            run()
    partial = json.loads(path.read_bytes())
    saved, = partial["candidates"][0]["folds"]
    assert saved["status"] == "failed" and "score" not in saved
    assert (saved["error_type"], saved["error"]) == ("LookupError", "lookup failed before prediction")
    assert [w["is_convergence_warning"] for w in saved["warnings"]] == ([True] if warn else [])
    assert "last_transform_performed" not in saved["diagnostics"]
    assert saved["nmf_custom_projection_report"] == {"dispatch": "predict_lookup", "fields": []}
    changed = deepcopy(partial)
    del changed["candidates"][0]["folds"][0]["nmf_custom_projection_report"]
    _write_report(path, changed)
    with pytest.raises(ValueError):
        run()
    _write_report(path, partial)
    report = run()
    assert saved == report["candidates"][0]["folds"][0]
    assert evaluation.load_calibration_report(path) == run() == report
    assert len(lookups) == 2 and lookups[0] is not lookups[1] and transforms == transform_reads == []


@pytest.mark.parametrize("output", [False, True], ids=["predict", "labels"])
def test_copied_binding_expires_during_owner_check(monkeypatch, output):
    capture = classifier._ProjectionCapture(NMFClassifier(), fold_warnings=[])
    capture.returned_output_only = output
    capture.owner = None
    checking, expired = Event(), Event()
    def check(owner):
        checking.set()
        assert expired.wait(10)
        return False
    monkeypatch.setattr(classifier, "_owns_current_mu_context", check)
    def read_capture():
        return classifier._projection_record.get().capture
    with ThreadPoolExecutor(max_workers=1) as executor:
        with capture.scope():
            result = executor.submit(copy_context().run, read_capture)
            assert checking.wait(10)
        expired.set()
        assert result.result(timeout=10) is None


def _equal_neighbor_weights(distances):
    return np.ones_like(distances)


@pytest.mark.parametrize("outcome, warn, weights", [
    ("propagate", True, "uniform"), ("translate", True, "uniform"), ("translate", False, "uniform"),
    ("return", True, "uniform"), ("return", False, "uniform"), ("score_error", False, "uniform"),
    ("deferred_query", True, "uniform"), ("warn_in_display", True, "uniform"),
    ("quiet_replay", False, "uniform"),
    pytest.param("return", True, _equal_neighbor_weights, id="scored-error-with-callable-weights"),
])
def test_custom_predict_handles_a_failed_recipient_projection(tmp_path, monkeypatch, outcome, warn, weights):
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451, weights=weights)
    errors = []

    class PredictionError(LookupError):
        def __str__(self):
            warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.", ConvergenceWarning)
            return "prediction translated the error"

    def predict(recipient, rows):
        if warn:
            warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.", ConvergenceWarning)
        if outcome == "warn_in_display":
            recipient.decomposition_.tol = 1e-4
            recipient.transform(rows[:3])
        if outcome == "quiet_replay":
            recipient.decomposition_.tol = 1e-4
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                recipient.transform(rows[:3])
        try:
            recipient.transform(rows[:, :-1])
        except ValueError as inner:
            errors.append(str(inner))
            if outcome == "translate":
                raise LookupError("prediction translated the error") from inner
            if outcome in ("warn_in_display", "quiet_replay"):
                raise PredictionError() from inner
            if outcome == "return":
                return np.zeros(len(rows), dtype=int)
            if outcome in ("score_error", "deferred_query"):
                class BadLabels:
                    def __array__(self, dtype=None, copy=None):
                        if outcome == "deferred_query":
                            recipient.decomposition_.tol = 1e-4
                            recipient.transform(rows[:3])
                        raise LookupError("returned labels could not be converted")
                return BadLabels()
            raise
        raise AssertionError("wrong-width projection succeeded")

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "handled.json"
    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report

    writer = evaluation.write_json
    def interrupt(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("first fold saved")
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="first fold saved"):
            run()
    partial = json.loads(path.read_bytes())
    saved, = partial["candidates"][0]["folds"]
    assert len(errors) == 1 and saved["diagnostics"]["last_transform_error"] == "ValueError: " + errors[0]
    key = "nmf_custom_predict_projection_error"
    if outcome == "propagate":
        assert key not in saved and saved["error"] == errors[0]
    else:
        witness = saved[key]
        assert witness["projection_error"] == saved["diagnostics"]["last_transform_error"]
        assert witness["outcome"] == ("raised" if outcome in ("translate", "warn_in_display", "quiet_replay") else "returned")
    changed = deepcopy(partial)
    bad = changed["candidates"][0]["folds"][0]
    if outcome in ("propagate", "translate", "warn_in_display"):
        bad["error"] = "forged outer exception"
    elif outcome == "quiet_replay":
        assert bad[key]["warning_stop"] == 0 and "nmf_predict_warning_observation" not in bad
        query, = bad["mu_rowwise_query_evidence"]
        assert query["warning_start"] == query["warning_stop"] == 0 and query["replayed"] == [None]
        query["warning_start"] = query["warning_stop"] = 1
    elif outcome == "deferred_query":
        query, = bad["mu_rowwise_query_evidence"]
        assert [query["warning_start"], query["warning_stop"]] == [1, 2]
        assert bad["nmf_predict_warning_observation"]["warning_stop"] == 1
        bad[key].update(outcome="raised", error_type=bad["error_type"], error=bad["error"], warning_stop=1)
    else:
        del bad[key]
    _write_report(path, changed)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        run()
    assert path.read_bytes() == before and len(errors) == 1
    if weights is _equal_neighbor_weights:
        changed = deepcopy(partial)
        flag = changed["candidates"][0]["folds"][0]["convergence_check"]["flag_checks"]["last_transform_converged"]
        assert flag == {"passed": False, "exact_scalar": True}
        flag["exact_scalar"] = False
        _write_report(path, changed)
        before = path.read_bytes()
        with pytest.raises(ValueError):
            run()
        assert path.read_bytes() == before and len(errors) == 1
    _write_report(path, partial)
    report = run()
    assert evaluation.load_calibration_report(path) == run() == report and len(errors) == 2
    assert report["selected_candidate_index"] is None and report["candidates"][0]["folds"][0] == saved
    for fold in report["candidates"][0]["folds"]:
        expected_warnings = [True] if warn else []
        if outcome in ("deferred_query", "warn_in_display"):
            expected_warnings.append(True)
        if outcome == "warn_in_display":
            expected_warnings.append(True)
            query, = fold["mu_rowwise_query_evidence"]
            assert query["warning_stop"] == fold["nmf_predict_warning_observation"]["warning_stop"] == 2
            assert fold["nmf_error_display_warning_start"] == 2
            assert fold["warnings"][2] == fold["warnings"][0]
        if outcome == "quiet_replay":
            expected_warnings.append(True)
            assert fold["nmf_error_display_warning_start"] == 0
        assert [w["is_convergence_warning"] for w in fold["warnings"]] == expected_warnings
        if outcome == "return":
            assert fold["status"] == "nonconverged" and fold["score"] == fold["accuracy"] == .5
        else:
            assert fold["status"] == "failed" and "score" not in fold
            if outcome == "translate":
                assert (fold["error_type"], fold["error"]) == ("LookupError", "prediction translated the error")
            if outcome in ("score_error", "deferred_query"):
                assert (fold["error_type"], fold["error"]) == ("LookupError", "returned labels could not be converted")
    if outcome != "propagate":
        changed = deepcopy(report)
        changed["candidates"][0]["folds"][0][key]["projection_error"] = "ValueError: forged inner exception"
        _write_report(path, changed)
        with pytest.raises(ValueError):
            evaluation.load_calibration_report(path)
    if outcome == "deferred_query":
        changed = deepcopy(report)
        bad = changed["candidates"][0]["folds"][0]
        bad[key].update(outcome="raised", error_type=bad["error_type"], error=bad["error"], warning_stop=1)
        _write_report(path, changed)
        with pytest.raises(ValueError):
            evaluation.load_calibration_report(path)
    if weights is _equal_neighbor_weights:
        for corruption in ("missing", "opaque_flag"):
            changed = deepcopy(report)
            fold = changed["candidates"][0]["folds"][0]
            if corruption == "missing":
                del fold[key]
            else:
                fold["convergence_check"]["flag_checks"]["last_transform_converged"]["exact_scalar"] = False
            _write_report(path, changed)
            before = path.read_bytes()
            with pytest.raises(ValueError):
                evaluation.load_calibration_report(path)
            with pytest.raises(ValueError):
                run()
            assert path.read_bytes() == before and len(errors) == 2
    if outcome in ("translate", "score_error") and not warn:
        for original in (partial, report):
            edits = [("accuracy", .5), ("balanced_accuracy", .5), ("balanced_accuracy_hits", [2, 2])]
            if outcome == "translate":
                edits.extend([("error_type", 17), ("error", None)])
            for field, value in edits:
                changed = deepcopy(original)
                fold = changed["candidates"][0]["folds"][0]
                fold[field] = value
                if field in ("error_type", "error"):
                    fold[key][field] = value
                _write_report(path, changed)
                before = path.read_bytes()
                if original is report:
                    with pytest.raises(ValueError):
                        evaluation.load_calibration_report(path)
                with pytest.raises(ValueError):
                    run()
                assert path.read_bytes() == before and len(errors) == 2


@pytest.mark.parametrize("phase", ["predict", "score"])
def test_exception_display_cannot_supply_a_missing_fit_warning(tmp_path, monkeypatch, phase):
    cap = "Maximum number of iterations 1 reached. Increase it to improve convergence."
    displays = []
    class OperationError(LookupError):
        def __str__(self):
            displays.append(self)
            warnings.warn(cap, ConvergenceWarning)
            return "public operation stopped"

    class Scorer(str):
        def __hash__(self):
            if phase == "score" and sys._getframe(1).f_code is _score_label_values.__code__:
                raise OperationError()
            return str.__hash__(self)

    def predict(recipient, rows):
        if phase == "score":
            return np.zeros(len(rows), dtype=int)
        try:
            recipient.transform(rows[:, :-1])
        except ValueError as error:
            raise OperationError() from error
    monkeypatch.setattr(NMFClassifier, "predict", predict)
    X = np.random.default_rng(451).uniform(.2, 2., (16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=1e-4, random_state=451)
    path = tmp_path / "display.json"
    def run():
        return evaluation.calibration_search(model, {}, X, y, cv=2, threads=1, refit=False,
                                             scoring=Scorer("accuracy"), checkpoint_path=path).report
    writer = evaluation.write_json
    def interrupt(destination, report):
        writer(destination, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise RuntimeError("one fold saved")
    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="one fold saved"):
            run()
    partial = json.loads(path.read_bytes())
    report = run()
    assert evaluation.load_calibration_report(path) == run() == report
    assert len(displays) == 2
    for original in (partial, report):
        changed = deepcopy(original)
        fold = changed["candidates"][0]["folds"][0]
        assert fold["status"] == "failed" and "score" not in fold and fold["error"] == "public operation stopped"
        assert fold["nmf_error_display_warning_start"] == 1
        first, display = fold["warnings"]
        assert first == display == {"message": cap, "category": "ConvergenceWarning", "is_convergence_warning": True}
        del fold["warnings"][0]
        fold["nmf_error_display_warning_start"] = 0
        if phase == "predict":
            fold["nmf_custom_predict_projection_error"]["warning_stop"] = 0
        _write_report(path, changed)
        before = path.read_bytes()
        if original is report:
            with pytest.raises(ValueError, match="forwarded phase warning"):
                evaluation.load_calibration_report(path)
        with pytest.raises(ValueError, match="forwarded phase warning"):
            run()
        assert path.read_bytes() == before and len(displays) == 2
