"""A copied context can observe MU label queries only while its owner is active."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from supervised_nmf import NMFClassifier, classifier, evaluation


def _problem():
    X = np.random.default_rng(451).uniform(.2, 2., size=(16, 4))
    y = np.tile([0, 1], 8)
    model = NMFClassifier(solver="mu", screening="none", n_components=2, n_neighbors=1,
                          training_coordinates="fit_transform", max_iter=1, tol=0., random_state=451)
    return model, X, y


@pytest.mark.parametrize("route", ["same_task", "child_task", "other_thread", "expired"])
def test_copied_conversion_context_owns_only_its_active_query(route, monkeypatch):
    model, X, y = _problem()
    model.fit(X, y)
    model.decomposition_.tol = 1e-4
    replays = []
    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter,
        warn=lambda message, category, **kwargs: replays.append(str(message))))
    capture = classifier._ProjectionCapture(model, fold_warnings=[])

    async def observe():
        with capture.deferred_label_queries():
            saved = copy_context()
            if route == "same_task":
                saved.run(model.transform, X[:3])
            elif route == "child_task":
                async def child():
                    model.transform(X[:3])

                await asyncio.create_task(child(), context=saved)
            elif route == "other_thread":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(saved.run, model.transform, X[:3]).result(timeout=10)
        if route == "expired":
            # The expired copy also cannot borrow a later live observation.
            with capture.deferred_label_queries():
                saved.run(model.transform, X[:3])

    asyncio.run(observe())
    assert len(replays) == 1 and "for 3 rows during rowwise MU projection" in replays[0]
    fold = {"warnings": []}
    capture.add_fold_query_evidence(fold)
    assert "nmf_output_warning_observation" not in fold
    rows = [q["capped_rows"] for q in fold.get("mu_rowwise_query_evidence", [])]
    assert rows == ([3] if route == "same_task" else [])


def test_saved_context_cannot_claim_nested_transform_in_warning_replay(tmp_path, monkeypatch):
    template, X, y = _problem()
    pending = []

    def replay(message, category, **kwargs):
        if pending:
            context, model, rows = pending.pop()
            context.run(model.transform, rows[:2])
        warnings.warn(message, category, **kwargs)

    monkeypatch.setattr(classifier, "warnings", SimpleNamespace(
        catch_warnings=warnings.catch_warnings, simplefilter=warnings.simplefilter, warn=replay))

    def predict(model, rows):
        class Labels:
            def __array__(self, dtype=None, copy=None):
                pending.append((copy_context(), model, rows))
                model.decomposition_.tol = 1e-4
                model.transform(rows[:3])
                return np.zeros(len(rows), dtype=np.int64 if dtype is None else dtype)

        return Labels()

    monkeypatch.setattr(NMFClassifier, "predict", predict)
    path = tmp_path / "nested.json"
    settings = dict(cv=2, threads=1, refit=False, checkpoint_path=path)
    report = evaluation.calibration_search(template, {}, X, y, **settings).report
    for fold in report["candidates"][0]["folds"]:
        assert fold["status"] == "nonconverged" and fold["score"] == .5
        assert len(fold["warnings"]) == 2
        for record, rows in zip(fold["warnings"], (2, 3)):
            assert f"for {rows} rows during rowwise MU projection" in record["message"]
        query, = fold["mu_rowwise_query_evidence"]
        assert query["reported"] and query["capped_rows"] == query["query_rows"] == 3
        assert query["replayed"] == [1]
        window, = query["replay_windows"]
        assert window == {"position": 0, "start": 0, "observed": fold["warnings"]}
        assert "nmf_output_warning_observation" not in fold
    assert evaluation.load_calibration_report(path) == report
    assert evaluation.calibration_search(template, {}, X, y, **settings).report == report
