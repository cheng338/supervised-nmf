"""Distinguish a witnessed wrapper-scope cap from attributable prediction work."""

from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from supervised_nmf import _mu_rowwise
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary
from test_mu_projection_policy import fitted_with_basis


FIELD = "wrapped_mu_rowwise_cap_attribution"
CLAIM = "prediction_mu_rowwise_cap_observed"


class CustomTemplateStep(FunctionTransformer):
    pass


@pytest.fixture
def wrapper(request):
    query = np.array([[1., 2., 1.], [2., .5, 1.]])
    truth = [0, 1]
    leaf = fitted_with_basis(np.array([[1., .2, .4], [.3, 1., .6]]))
    leaf.decomposition_.max_iter = 2
    leaf.decomposition_.tol = 0.
    if request.param == "reordered":
        columns = ColumnTransformer([("reverse", "passthrough", [2, 1, 0])]).fit(query)
        prefix, fitted = columns, columns
    else:
        prefix, fitted = CustomTemplateStep(), "passthrough"
    template = Pipeline([("prefix", prefix), ("model", deepcopy(leaf))])
    search = GridSearchCV(template, {})
    search.best_estimator_ = Pipeline([("prefix", fitted), ("model", leaf)])
    return search, leaf, query, truth


@pytest.mark.parametrize("wrapper", ["reordered", "opaque"], indirect=True)
@pytest.mark.parametrize("source", ["labels", "received", "bypass", "donor", "nested", "nested_wrapped",
                                     "expired", "failure"])
def test_cap_requires_its_own_recipient_and_active_call(wrapper, monkeypatch, source):
    search, leaf, query, truth = wrapper
    donor = deepcopy(leaf)
    labels, probabilities = search.predict(query), search.predict_proba(query)
    stock, score = leaf.predict, leaf.predict_proba
    state = {}
    diverted = []

    def divert(message, category, *, stacklevel):
        assert category is ConvergenceWarning
        diverted.append(message)

    if source != "received":
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=divert))

    def capped(model, method, rows):
        with patch.object(model.decomposition_, "tol", .0001):
            return method(rows)

    def predict(rows):
        if source in ("labels", "received", "failure"):
            value = capped(leaf, stock, rows)
            if source == "failure":
                raise RuntimeError("after capped labels")
            return value
        if source == "donor":
            return capped(donor, donor.predict, rows)
        if source == "nested":
            state["child"] = capped(leaf, lambda data: evaluate_classifier(leaf, data, truth), rows)
        elif source == "nested_wrapped":
            with patch.object(leaf, "predict", stock):
                state["child"] = capped(leaf, lambda data: evaluate_classifier(search, data, truth), query)
        elif source == "expired":
            state["previous"] = copy_context()
        return labels.copy()

    def predict_proba(rows):
        if source == "expired":
            state["previous"].run(capped, leaf, stock, rows)
        return probabilities.copy() if source == "bypass" else score(rows)

    monkeypatch.setattr(leaf, "predict", predict)
    monkeypatch.setattr(leaf, "predict_proba", predict_proba)
    report = evaluate_classifier(search, query, truth)
    diagnostics = report["diagnostics"]
    assert [item["category"] for item in report["warnings"]] == (["ConvergenceWarning"] if source == "received" else [])
    reordered = isinstance(search.best_estimator_.steps[0][1], ColumnTransformer)
    confirmed = reordered and source in ("labels", "received")
    unresolved = not confirmed and source in ("labels", "received", "failure")
    assert (CLAIM in diagnostics) is confirmed
    if confirmed:
        assert diagnostics[CLAIM] is True
        # The later score projection uses the original uncapped tolerance.
        assert diagnostics["last_transform_converged"] is True
    assert (FIELD in diagnostics) is unresolved
    if unresolved:
        assert diagnostics[FIELD] == "unresolved"
        assert "contribution to the prediction is unresolved" in format_evaluation_summary(report)
    if source == "failure":
        assert report["status"] == "failed" and report["error"] == "after capped labels"
        assert "metrics" not in report
    else:
        statuses = {"labels": "provisional_projection_attribution", "received": "provisional_nonconvergence"}
        assert report["status"] == ("provisional_nonconvergence" if confirmed else statuses.get(source, "valid"))
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])
    if source == "nested":
        assert state["child"]["diagnostics"][CLAIM] is True
    if source == "nested_wrapped":
        child = state["child"]["diagnostics"]
        if reordered:
            assert child[CLAIM] is True and FIELD not in child
        else:
            assert child[FIELD] == "unresolved" and CLAIM not in child
    assert bool(diverted) == (source not in ("bypass", "received"))


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
def test_same_recipient_tag_probe_cannot_qualify_the_returned_prediction(wrapper, monkeypatch):
    search, leaf, query, truth = wrapper
    labels, scores = search.predict(query), search.predict_proba(query)
    original_tags = search.estimator.__sklearn_tags__
    tags_called = []

    def tags():
        with patch.object(leaf.decomposition_, "tol", .0001):
            leaf.transform(query)
        tags_called.append(True)
        return original_tags()

    # Both final methods bypass every projection. The template alone caps.
    monkeypatch.setattr(search.estimator, "__sklearn_tags__", tags)
    monkeypatch.setattr(leaf, "predict", lambda rows: labels.copy())
    monkeypatch.setattr(leaf, "predict_proba", lambda rows: scores.copy())
    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
    report = evaluate_classifier(search, query, truth)
    assert tags_called and report["warnings"] == []
    assert report["status"] == "provisional_projection_attribution"
    assert report["diagnostics"][FIELD] == "unresolved" and CLAIM not in report["diagnostics"]
    assert "last_transform_performed" not in report["diagnostics"]["refitted_estimator"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores[:, 1])
