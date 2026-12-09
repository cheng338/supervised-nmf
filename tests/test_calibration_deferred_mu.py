"""General calibration archives MU queries performed by deferred prediction labels."""

from contextlib import nullcontext
from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier, _mu_rowwise, classifier, evaluation
from supervised_nmf._calibration_report import _check_calibration_coverage_checkpoint


@pytest.mark.parametrize("public, output, divert, fail", [
    ("quiet", "capped", False, False),
    ("quiet", "capped", True, False),
    ("quiet", "capped", False, True),
    ("capped", "capped", True, False),
    ("none", "quiet", False, False),
    ("none", "capped", False, False),
    ("none", "capped", True, False),
    ("none", "capped", False, True),
])
def test_fold_keeps_public_projection_and_archives_label_queries(tmp_path, monkeypatch, public, output, divert, fail):
    template = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                             training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    stock_predict = NMFClassifier.predict
    recipients, conversions = [], []

    def project(operation, model, rows, mode):
        basis = model.decomposition_
        previous = basis.tol
        try:
            basis.tol = 1e-4 if mode == "capped" else 0.
            with warnings.catch_warnings() if divert else nullcontext():
                if divert:
                    warnings.simplefilter("ignore", ConvergenceWarning)
                operation(model, rows)
        finally:
            basis.tol = previous

    def predict(model, rows):
        assert type(model) is NMFClassifier and model is not template
        recipients.append(model)
        if public != "none":
            project(stock_predict, model, rows, public)

        class Labels:
            def __array__(self, dtype=None, copy=None):
                conversions.append(model)
                # The result can discard the query and return cached labels.
                # Project fewer rows so the archive distinguishes both calls.
                project(NMFClassifier.transform, model, rows[:3], output)
                if fail:
                    raise ValueError("cannot materialize validation labels")
                return np.zeros(len(rows), dtype=np.int64 if dtype is None else dtype)

        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)
    path = tmp_path / "folds.json"

    def run():
        return evaluation.calibration_search(template, {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report

    report = run()
    assert evaluation.load_calibration_report(path) == report
    assert run() == report
    assert conversions == recipients and len(recipients) == 2 and recipients[0] is not recipients[1]
    for fold in report["candidates"][0]["folds"]:
        expected = []
        if public == "capped":
            expected.append((8, True))
        if output == "capped":
            expected.append((3, public == "none"))
        queries = fold.get("mu_rowwise_query_evidence", [])
        assert [(q["capped_rows"], q["reported"]) for q in queries] == expected
        for position, (query, (rows, _)) in enumerate(zip(queries, expected)):
            assert query["query_rows"] == rows
            text, = query["warnings"]
            assert f"for {rows} rows during rowwise MU projection" in text
            assert query["replayed"] == [None if divert else position]
            if not divert:
                assert fold["warnings"][position]["message"] == text
        assert len(fold["warnings"]) == (0 if divert else len(queries))
        diagnostics = fold["diagnostics"]
        assert diagnostics["last_transform_performed"] is True
        last = public if public != "none" else output
        assert diagnostics["last_transform_converged"] is (last == "quiet")
        if last == "capped":
            assert diagnostics["last_transform_mu_rowwise_query_rows"] == (3 if public == "none" else 8)
        else:
            assert "last_transform_mu_rowwise_query_rows" not in diagnostics
        if fail:
            assert fold["status"] == "failed" and "score" not in fold
            assert (fold["error_type"], fold["error"]) == ("ValueError", "cannot materialize validation labels")
        else:
            assert fold["status"] == ("nonconverged" if expected else "valid")
            assert fold["score"] == fold["accuracy"] == .5
            if public == "quiet" and output == "capped" and divert:
                assert fold["convergence_check"]["reason"] == "mu_rowwise_cap"


@pytest.mark.parametrize("warn_during_display", [False, True])
def test_deferred_mu_warning_keeps_ordinary_display_and_replay_order(tmp_path, monkeypatch, warn_during_display):
    class UninstrumentedNMF(NMFClassifier):
        pass

    class ChangingDisplay(ConvergenceWarning):
        calls = 0
        replayed = False

        def __str__(self):
            self.calls += 1
            if warn_during_display and self.replayed:
                self.replayed = False
                warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.",
                              ConvergenceWarning)
            return f"conversion warning display {self.calls}"

    messages = []

    def replay(message, category, **kwargs):
        warnings.warn(message, category, **kwargs)
        if type(message) is ChangingDisplay:
            message.replayed = True

    def emit(message, category, **kwargs):
        extra = ChangingDisplay()
        messages.append(extra)
        warnings.warn(extra)
        warnings.warn(message, category, **kwargs)

    def predict(model, rows):
        class Labels:
            def __array__(self, dtype=None, copy=None):
                previous = model.decomposition_.tol
                try:
                    model.decomposition_.tol = 1e-4
                    model.transform(rows)
                finally:
                    model.decomposition_.tol = previous
                return np.zeros(len(rows), dtype=np.int64 if dtype is None else dtype)
        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=emit))
    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)

    def run(estimator):
        messages.clear()
        model = estimator(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
        checkpoint = tmp_path / "cv.json" if estimator is NMFClassifier else None
        report = evaluation.calibration_search(model, {}, X, y, cv=2, threads=1,
                                              refit=False, checkpoint_path=checkpoint).report
        return report, [warning.calls for warning in messages]

    ordinary, expected = run(UninstrumentedNMF)
    report, observed = run(NMFClassifier)
    assert evaluation.load_calibration_report(tmp_path / "cv.json") == report
    assert run(NMFClassifier)[0] == report
    assert observed == expected and len(observed) == 2
    for actual, reference in zip(report["candidates"][0]["folds"], ordinary["candidates"][0]["folds"]):
        assert actual["warnings"] == reference["warnings"] and actual["score"] == reference["score"]
        query, = actual["mu_rowwise_query_evidence"]
        window, = query["replay_windows"]
        assert window["position"] == 0 and window["observed"] == [actual["warnings"][0]]
        if warn_during_display:
            extra, = actual["nmf_output_warning_observation"]["records"]
            assert extra == {"index": 2, "observed": actual["warnings"][2]}
            assert query["warning_start"] <= extra["index"] < query["warning_stop"]
            assert extra["index"] not in query["replayed"]
        else:
            assert "nmf_output_warning_observation" not in actual


@pytest.mark.parametrize("kind", [
    "cached", "deferred", "donor", "public_and_donor", "batch_donor", "expired", "callback",
    "batch_first", "batch_first_filtered", "batch_first_replaced", "batch_first_and_callback", "caught",
])
def test_custom_predict_can_return_cached_labels_and_run_a_donor_projection(tmp_path, monkeypatch, kind):
    params = dict(solver="mu", screening="none", n_components=2, n_neighbors=1, training_coordinates="fit_transform",
                  max_iter=1, tol=0., random_state=451)
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)
    donor = NMFClassifier(**params).fit(X, y)
    donor.decomposition_.tol = 1e-4
    if kind == "batch_donor":
        donor.mu_projection_ = "batch"
    if kind == "batch_first_replaced":
        def replace(message, category, **kwargs):
            warnings.warn("forwarded batch warning", category, **kwargs)
        monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
            catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replace))
    original = NMFClassifier.predict

    def predict(model, rows):
        assert model is not donor
        dispatch = copy_context()
        if kind == "public_and_donor":
            original(model, rows)
        labels = np.zeros(len(rows), dtype=int)
        if kind == "cached":
            return labels

        class Labels:
            def __array__(self, dtype=None, copy=None):
                if kind in ("donor", "public_and_donor", "batch_donor"):
                    donor.transform(rows[:3])
                if kind == "expired" or kind.startswith("batch_first"):
                    previous = model.decomposition_.tol
                    model.decomposition_.tol = 1e-4
                    try:
                        if kind == "expired":
                            dispatch.run(model.transform, rows[:3])
                        else:
                            model.mu_projection_ = "batch"
                            with warnings.catch_warnings() if kind == "batch_first_filtered" else nullcontext():
                                if kind == "batch_first_filtered":
                                    warnings.simplefilter("ignore", ConvergenceWarning)
                                model.transform(rows[:3])
                    finally:
                        model.decomposition_.tol = previous
                if kind in ("callback", "batch_first_and_callback"):
                    # A warning with identical text can also come directly
                    # from the array implementation, with no projection.
                    warnings.warn("Maximum number of iterations 1 reached. Increase it to improve convergence.",
                                  ConvergenceWarning)
                if kind == "caught":
                    # There is cap evidence even though the promoted warning
                    # interrupts the projection before it returns a result.
                    previous = model.decomposition_.tol
                    model.decomposition_.tol = 1e-4
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", ConvergenceWarning)
                            model.transform(rows[:3])
                    except ConvergenceWarning:
                        pass
                    finally:
                        model.decomposition_.tol = previous
                return np.asarray(labels, dtype=dtype)
        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "cached.json"
    def run():
        return evaluation.calibration_search(NMFClassifier(**params), {}, X, y, cv=2, threads=1,
                                             refit=False, checkpoint_path=path).report

    report = run()
    assert evaluation.load_calibration_report(path) == run() == report
    for fold in report["candidates"][0]["folds"]:
        assert fold["score"] == .5
        assert fold["status"] == ("valid" if kind in ("cached", "deferred") else "nonconverged")
        performed = kind == "public_and_donor" or kind.startswith("batch_first")
        assert fold["diagnostics"]["last_transform_performed"] is performed
        assert fold.get("nmf_custom_predict_without_projection") is (None if performed else True)
        if kind == "caught":
            query, = fold["mu_rowwise_query_evidence"]
            assert query["reported"] is False and query["capped_rows"] == query["query_rows"] == 3
            assert query["warnings"] == fold["warnings"] == []
        else:
            assert "mu_rowwise_query_evidence" not in fold
        if kind.startswith("batch_first"):
            replay = fold["nmf_output_projection_replay"]
            assert replay["reported"] and "capped_rows" not in replay
            assert replay["warnings"] == fold["diagnostics"]["last_transform_warnings"]
            assert len(replay["warnings"]) == 1 and "Maximum number of iterations 1 reached" in replay["warnings"][0]
            assert replay["replayed"] == [None if kind in ("batch_first_filtered", "batch_first_replaced") else 0]
            assert replay["warning_start"] == 0 and replay["warning_stop"] == (0 if kind == "batch_first_filtered" else 1)
            if kind == "batch_first_filtered":
                assert fold["warnings"] == []
            if kind == "batch_first_replaced":
                assert replay["replay_windows"] == [{"start": 0, "position": 0, "observed": fold["warnings"]}]
                assert fold["warnings"][0]["message"] == "forwarded batch warning"
        else:
            assert "nmf_output_projection_replay" not in fold
        if kind in ("donor", "public_and_donor", "batch_donor", "batch_first_and_callback", "expired", "callback"):
            index = int(kind == "batch_first_and_callback")
            warning = fold["warnings"][index]
            if kind in ("donor", "public_and_donor", "expired"):
                assert "3 rows during rowwise MU projection" in warning["message"]
            else:
                assert "Maximum number of iterations 1 reached" in warning["message"]
            assert fold["nmf_output_warning_observation"] == {
                "warning_start": 0, "warning_stop": index + 1, "reported_projection": kind == "batch_first_and_callback",
                "records": [{"index": index, "observed": warning}]}
        else:
            assert "nmf_output_warning_observation" not in fold

    changed = deepcopy(report)
    fold = changed["candidates"][0]["folds"][0]
    if kind == "public_and_donor":
        fold["nmf_output_warning_observation"]["warning_start"] = 1
    elif kind.startswith("batch_first"):
        fold["nmf_output_projection_replay"]["reported"] = False
    else:
        del fold["nmf_custom_predict_without_projection"]
    with pytest.raises(ValueError, match="NMF"):
        _check_calibration_coverage_checkpoint(changed)
    # Previous policies never recorded the bound custom method or the work
    # performed during output validation and retain their original checks.
    changed = deepcopy(report)
    changed["identity"]["mu_rowwise_cap_policy"] = "rowwise-mu-query-cap-v2"
    with pytest.raises(ValueError, match="NMF prediction output observations"):
        _check_calibration_coverage_checkpoint(changed)

    if kind in ("donor", "public_and_donor", "expired", "callback", "batch_donor"):
        changed = deepcopy(report)
        del changed["candidates"][0]["folds"][0]["nmf_output_warning_observation"]
        with pytest.raises(ValueError, match="omit a recorded stock solver warning"):
            _check_calibration_coverage_checkpoint(changed)
    if kind == "batch_first_and_callback":
        changed = deepcopy(report)
        changed["candidates"][0]["folds"][0]["nmf_output_warning_observation"]["reported_projection"] = False
        with pytest.raises(ValueError, match="contradicts the materialization"):
            _check_calibration_coverage_checkpoint(changed)
    if kind in ("batch_first_filtered", "batch_first_replaced"):
        changed = deepcopy(report)
        del changed["candidates"][0]["folds"][0]["nmf_output_projection_replay"]
        with pytest.raises(ValueError, match="lack a corresponding forwarded"):
            _check_calibration_coverage_checkpoint(changed)


def test_output_warning_partition_excludes_fit_and_recipient_replays(tmp_path, monkeypatch):
    X = np.random.default_rng(451).uniform(.2, 2, size=(16, 4))
    y = np.tile([0, 1], 8)
    template = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                             training_coordinates="fit_transform", max_iter=1, tol=1e-4, random_state=451)

    def predict(model, rows):
        class Labels:
            def __array__(self, dtype=None, copy=None):
                model.transform(rows[:3])
                # Deliberately reproduce the wording of an earlier fit warning.
                warnings.warn(model.factorization_convergence_warnings_[0], ConvergenceWarning)
                return np.zeros(len(rows), dtype=int if dtype is None else dtype)
        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "partition.json"
    settings = dict(cv=2, threads=1, checkpoint_path=path, refit=False)
    report = evaluation.calibration_search(template, {}, X, y, **settings).report
    assert evaluation.load_calibration_report(path) == report
    assert evaluation.calibration_search(template, {}, X, y, **settings).report == report
    example = report["candidates"][0]["folds"][0]
    fit, owned, callback = example["warnings"]
    assert fit == callback and owned != fit
    query, = example["mu_rowwise_query_evidence"]
    assert (query["warning_start"], query["warning_stop"], query["reported"]) == (1, 2, True)
    assert example["nmf_output_warning_observation"] == {
        "warning_start": 1, "warning_stop": 3, "reported_projection": True,
        "records": [{"index": 2, "observed": callback}]}
    for change in ("claim_owned", "claim_fit", "duplicate", "missing", "after_stop"):
        changed = deepcopy(report)
        fold = changed["candidates"][0]["folds"][0]
        observation = fold["nmf_output_warning_observation"]
        records = observation["records"]
        if change == "claim_owned":
            records.insert(0, {"index": 1, "observed": owned})
        elif change == "claim_fit":
            observation["warning_start"] = 0
            records.insert(0, {"index": 0, "observed": fit})
        elif change == "duplicate":
            records.append(records[0])
        elif change == "missing":
            records.clear()
        else:
            fold["warnings"].append(callback.copy())
            fold["convergence_check"]["warnings_checked"] += 1
        with pytest.raises(ValueError, match="NMF"):
            _check_calibration_coverage_checkpoint(changed)
