"""Deferred held-out outputs can project while their values are being validated."""

from contextvars import copy_context
from unittest.mock import patch

import numpy as np
import pytest

from supervised_nmf import evaluation
from supervised_nmf._concurrency import ConcurrentOperationError
from test_mu_wrapper_lookup import cap, diverted
from test_mu_wrapped_cap_attribution import CLAIM, FIELD, wrapper


@pytest.mark.parametrize("wrapper", ["opaque", "reordered"], indirect=True)
@pytest.mark.parametrize("stage", ["labels", "invalid", "contention", "earlier", "expired", "metrics"])
def test_label_materialization_preserves_callbacks_and_timing(wrapper, diverted, monkeypatch, stage):
    search, leaf, query, truth = wrapper
    expected_labels, expected_scores = search.predict(query), search.predict_proba(query)
    stock = leaf.predict
    timing, events = {}, []

    def predict(rows):
        events.append("predict")
        dispatch_context = copy_context()
        if stage == "earlier":
            cap(leaf, rows)
        class Labels:
            def __array__(self, dtype=None, copy=None):
                events.append("convert labels")
                # The established serial interval ends after the public calls.
                assert "finished_utc" in timing
                if stage in ("labels", "invalid", "contention"):
                    with patch.object(leaf.decomposition_, "tol", .0001):
                        result = stock(rows)
                    if stage == "invalid":
                        raise ValueError("deferred labels unavailable")
                    if stage == "contention":
                        raise ConcurrentOperationError("deferred label contention")
                    return result
                if stage == "expired":
                    dispatch_context.run(cap, leaf, rows)
                return expected_labels.copy()
        return Labels()

    def predict_proba(rows):
        events.append("predict_proba")
        assert "finished_utc" not in timing
        return expected_scores.copy()

    original_metric = evaluation.roc_auc_score
    def metric(*args, **kwargs):
        events.append("metric")
        if stage == "metrics":
            cap(leaf, query)
        return original_metric(*args, **kwargs)

    monkeypatch.setattr(leaf, "predict", predict)
    monkeypatch.setattr(leaf, "predict_proba", predict_proba)
    monkeypatch.setattr(evaluation, "roc_auc_score", metric)
    if stage == "contention":
        with pytest.raises(ConcurrentOperationError, match="deferred label contention"):
            evaluation.evaluate_classifier(search, query, truth, _serial_timing=timing)
        assert events == ["predict", "predict_proba", "convert labels"] and len(diverted) == 1
        return
    report = evaluation.evaluate_classifier(search, query, truth, _serial_timing=timing)
    assert timing["verified"] and report["prediction_seconds"] == timing["seconds"]
    assert report["warnings"] == [] and CLAIM not in report["diagnostics"]
    assert len(diverted) == 1
    assert events == ["predict", "predict_proba", "convert labels"] + ([] if stage == "invalid" else ["metric"])
    assert (FIELD in report["diagnostics"]) == (stage in ("labels", "invalid", "earlier"))
    if stage == "invalid":
        assert (report["status"], report["error_type"], report["error"]) == (
            "failed", "ValueError", "deferred labels unavailable")
        assert "metrics" not in report
    else:
        assert report["status"] == ("provisional_projection_attribution" if stage in ("labels", "earlier") else "valid")
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores[:, 1])


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
@pytest.mark.parametrize("stage", ["finite", "less", "greater", "invalid_probability", "margin", "invalid_margin"])
def test_deferred_score_checks_preserve_warning_error_and_call_order(wrapper, diverted, monkeypatch, stage):
    search, leaf, query, truth = wrapper
    labels, probabilities = search.predict(query), search.predict_proba(query)
    events = []
    def predict(rows):
        events.append("predict")
        return labels.copy()
    monkeypatch.setattr(leaf, "predict", predict)
    if stage in ("margin", "invalid_margin"):
        stock = leaf.predict_proba
        class Unavailable:
            def __get__(self, instance, owner):
                raise AttributeError("no probabilities")
        class Margin:
            def __array__(self, dtype=None, copy=None):
                events.append("convert margin")
                with patch.object(leaf.decomposition_, "tol", .0001):
                    values = stock(query)[:, 1] - .5
                if stage == "invalid_margin":
                    values[0] = np.nan
                return values
        def decision(rows):
            events.append("decision_function")
            return Margin()
        monkeypatch.setattr(type(leaf), "predict_proba", Unavailable())
        monkeypatch.setattr(leaf, "decision_function", decision, raising=False)
    else:
        trigger = {"finite": "isfinite", "invalid_probability": "isfinite"}.get(stage, stage)
        class Scores(np.ndarray):
            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                events.append(ufunc.__name__)
                if ufunc.__name__ == trigger and events.count(trigger) == 1:
                    cap(leaf, query)
                native = tuple(a.view(np.ndarray) if isinstance(a, Scores) else a for a in inputs)
                return getattr(ufunc, method)(*native, **kwargs)
        def predict_proba(rows):
            events.append("predict_proba")
            values = probabilities.copy()
            if stage == "invalid_probability":
                values[0, 1] = np.nan
            return values.view(Scores)
        monkeypatch.setattr(leaf, "predict_proba", predict_proba)
    report = evaluation.evaluate_classifier(search, query, truth)
    assert len(diverted) == 1 and report["warnings"] == []
    assert report["diagnostics"][FIELD] == "unresolved" and CLAIM not in report["diagnostics"]
    if stage in ("margin", "invalid_margin"):
        assert events == ["predict", "decision_function", "convert margin"]
    elif stage == "invalid_probability":
        assert events == ["predict", "predict_proba", "isfinite"]
    else:
        assert events[:5] == ["predict", "predict_proba", "isfinite", "less", "greater"]
    if stage.startswith("invalid"):
        assert report["status"] == "failed" and report["error_type"] == "ValueError" and "metrics" not in report
        assert report["error"] == ("Nonfinite or invalid predicted probabilities." if stage == "invalid_probability"
                                    else "Decision margins must be a finite one-dimensional binary score.")
    else:
        assert report["status"] == "provisional_projection_attribution"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        if stage == "margin":
            np.testing.assert_array_equal(report["predictions"]["positive_class_decision_margin"], probabilities[:, 1] - .5)
        else:
            np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])
