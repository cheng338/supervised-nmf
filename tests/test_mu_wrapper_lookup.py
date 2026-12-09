"""Trace the boundaries of public wrapper prediction dispatch."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context
from inspect import getattr_static
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV

from supervised_nmf import _mu_rowwise, classifier
from supervised_nmf.evaluation import evaluate_classifier
from test_mu_wrapped_cap_attribution import CLAIM, FIELD, wrapper


@pytest.fixture
def diverted(monkeypatch):
    events = []
    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: events.append(a)))
    return events


def cap(leaf, query):
    with patch.object(leaf.decomposition_, "tol", .0001):
        return leaf.transform(query)


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
@pytest.mark.parametrize("stage", ["label_lookup", "score_hasattr", "score_lookup", "unavailable", "failed",
                                    "expired_lookup", "metadata"])
def test_lookup_can_project_before_either_bypass_runs(wrapper, diverted, monkeypatch, stage):
    search, leaf, query, truth = wrapper
    labels, scores = search.predict(query), search.predict_proba(query)
    events = []
    saved = []
    seen = {"predict": 0, "predict_proba": 0}
    point = {"label_lookup": ("predict", 1), "score_hasattr": ("predict_proba", 1),
             "score_lookup": ("predict_proba", 2), "unavailable": ("predict_proba", 1),
             "failed": ("predict", 1), "expired_lookup": ("predict", 1)}.get(stage)

    class Lookup:
        def __init__(self, name, value):
            self.name, self.value = name, value
            self.original = getattr_static(type(leaf), name)

        def __get__(self, instance, owner):
            if instance is not leaf:
                return self.original.__get__(instance, owner)
            name = self.name
            seen[name] += 1
            if (name, seen[name]) == point:
                if stage == "expired_lookup":
                    saved.append(copy_context())
                else:
                    cap(leaf, query)
                if stage in ("failed", "unavailable"):
                    raise AttributeError("unavailable on this lookup")

            def bypass(rows):
                events.append(name)
                if stage == "expired_lookup" and name == "predict":
                    saved[0].run(cap, leaf, query)
                return self.value.copy()
            return bypass

    if stage == "metadata":
        original_classes = GridSearchCV.classes_

        def classes(estimator):
            if not saved:
                saved.append(True)
                cap(leaf, query)
            return original_classes.__get__(estimator)

        monkeypatch.setattr(GridSearchCV, "classes_", property(classes))
    monkeypatch.setattr(type(leaf), "predict", Lookup("predict", labels))
    monkeypatch.setattr(type(leaf), "predict_proba", Lookup("predict_proba", scores))
    report = evaluate_classifier(search, query, truth)
    diagnostics = report["diagnostics"]
    assert len(diverted) == 1 and report["warnings"] == [] and CLAIM not in diagnostics
    if stage in ("expired_lookup", "metadata"):
        assert FIELD not in diagnostics and report["status"] == "valid"
    else:
        assert diagnostics[FIELD] == "unresolved"
        assert report["status"] == ("failed" if stage == "failed" else "provisional_projection_attribution")
    if stage == "failed":
        assert events == [] and report["error_type"] == "AttributeError"
    else:
        assert events == (["predict"] if stage == "unavailable" else ["predict", "predict_proba"])
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        if stage != "unavailable":
            np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores[:, 1])


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
def test_fitted_head_can_run_incidental_cap_on_same_recipient(wrapper, diverted, monkeypatch):
    search, leaf, query, truth = wrapper
    expected = search.predict(query)
    head = leaf.classifier_
    original = head.predict

    def predict(rows):
        cap(leaf, query)
        return original(rows)

    monkeypatch.setattr(head, "predict", predict)
    report = evaluate_classifier(search, query, truth)
    assert len(diverted) == 1 and report["warnings"] == []
    assert report["diagnostics"][FIELD] == "unresolved" and CLAIM not in report["diagnostics"]
    assert report["status"] == "provisional_projection_attribution"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected)


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("later_cap", [False, True])
def test_saved_outer_context_cannot_claim_nested_work(wrapper, diverted, monkeypatch, failure, later_cap):
    search, leaf, query, truth = wrapper
    labels = search.predict(query)

    def outer(rows):
        parent = copy_context()

        class Inner:
            classes_ = leaf.classes_

            def predict(self, inner_rows):
                parent.run(cap, leaf, inner_rows)
                if failure:
                    raise ValueError("inner failure")
                return labels.copy()

        child = Context().run(evaluate_classifier, Inner(), rows, truth)
        assert child["status"] == ("failed" if failure else "valid")
        if later_cap:
            cap(leaf, rows)
        return labels.copy()

    monkeypatch.setattr(leaf, "predict", outer)
    report = evaluate_classifier(search, query, truth)
    assert len(diverted) == 1 + int(later_cap)
    assert (FIELD in report["diagnostics"]) == later_cap and CLAIM not in report["diagnostics"]
    assert report["status"] == ("provisional_projection_attribution" if later_cap else "valid")


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
@pytest.mark.parametrize("context", ["other_thread", "other_task", "unknown_task"])
def test_live_foreign_context_cannot_own_a_real_mu_cap(wrapper, diverted, monkeypatch, context):
    _, leaf, query, _ = wrapper

    async def check():
        owner = classifier._current_owner()
        receipt = classifier._WrappedMUCap(leaf, owner)
        with receipt.dispatch():
            if context == "other_thread":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(copy_context().run, cap, leaf, query).result(timeout=10)
            elif context == "other_task":
                async def child():
                    cap(leaf, query)
                await asyncio.create_task(child())
            else:
                monkeypatch.setattr(classifier, "_current_owner", lambda: (owner[0], None, classifier._UNKNOWN_TASK))
                cap(leaf, query)
        assert not receipt.observed

    asyncio.run(check())
    assert len(diverted) == 1
