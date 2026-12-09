"""A reported extraction error must preserve cleanup of Python result objects."""

import gc
import warnings

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from supervised_nmf.evaluation import evaluate_classifier
from test_mu_direct_result_attribution import OUTPUT, _fitted_model
from test_mu_wrapper_lookup import cap, diverted
from test_mu_wrapped_cap_attribution import CLAIM


def _transcript(records):
    return [{"category": record.category.__name__, "message": str(record.message)} for record in records]


@pytest.mark.parametrize("kind", ["probabilities", "margin"])
def test_extra_yield_runs_generator_cleanup_before_error_reporting(kind, diverted, monkeypatch):
    leaf, query, truth = _fitted_model()
    labels, scores = leaf.predict_with_probabilities(query)
    events = []

    def pair(rows):
        try:
            yield labels
            yield scores if kind == "probabilities" else scores[:, 1] - .5
            yield None
        finally:
            events.append("generator closed")
            cap(leaf, rows)
            warnings.warn("cleanup of overlong prediction result", UserWarning)

    if kind == "probabilities":
        monkeypatch.setattr(leaf, "predict_with_probabilities", pair)
    else:
        def unavailable(self):
            raise AttributeError("no probabilities")
        for name in ("predict_with_probabilities", "predict_proba"):
            monkeypatch.setattr(type(leaf), name, property(unavailable))
        monkeypatch.setattr(leaf, "predict_with_decision_function", pair, raising=False)

    def native_unpack():
        with warnings.catch_warnings(record=True, action="always") as native:
            try:
                first, second = pair(query)
            except ValueError as error:
                return str(error), _transcript(native), tuple(events)
        pytest.fail("the native unpack accepted three values")

    message, expected, before_error = native_unpack()
    assert before_error == ("generator closed",)
    assert [r["message"] for r in expected] == ["cleanup of overlong prediction result"]
    events.clear()
    with warnings.catch_warnings(record=True, action="always") as escaped:
        result = evaluate_classifier(leaf, query, truth)
        gc.collect()
    assert result["status"] == "failed" and result["error_type"] == "ValueError" and result["error"] == message
    assert result["warnings"] == expected and _transcript(escaped) == []
    assert events == ["generator closed"] and len(diverted) == 2
    assert result["diagnostics"][OUTPUT] == "unresolved" and CLAIM not in result["diagnostics"]
    assert "predictions" not in result and "metrics" not in result


@pytest.mark.parametrize("route", ["separate-temporary", "combined-named", "external-temporary"])
@pytest.mark.parametrize("success", [False, True], ids=["native-index-error", "successful-index"])
def test_score_cleanup_keeps_the_public_expression_lifetime(route, success, diverted, monkeypatch):
    leaf, query, truth = _fitted_model()
    labels, probabilities = leaf.predict_with_probabilities(query)
    events = []
    retained = route == "combined-named"

    class Scores(tuple):
        # Native tuple indexing raises without a Python __getitem__ frame
        # that would itself retain the receiver through the traceback.
        def __del__(self):
            events.append("scores released")
            cap(leaf, query)
            warnings.warn("score result released", UserWarning)

    if success:
        class ReturningScores(Scores):
            def __getitem__(self, index):
                return probabilities[index]
        kind = ReturningScores
    else:
        kind = Scores

    def combined(rows):
        return labels.copy(), kind()

    def proba(rows):
        return kind()

    def native_consume():
        with warnings.catch_warnings(record=True, action="always") as native:
            try:
                if retained:
                    predicted, all_probabilities = combined(query)
                    positive = all_probabilities[:, 1]
                else:
                    positive = proba(query)[:, 1]
            except TypeError as error:
                return str(error), _transcript(native), tuple(events)
            np.testing.assert_array_equal(positive, probabilities[:, 1])
            return None, _transcript(native), tuple(events)

    with warnings.catch_warnings(record=True, action="always"):
        message, expected, before_report = native_consume()
        gc.collect()
    assert before_report == (() if retained else ("scores released",))
    assert len(expected) == int(not retained)
    assert events == ["scores released"] and len(diverted) == 1
    events.clear()
    if retained:
        model = leaf
        monkeypatch.setattr(leaf, "predict_with_probabilities", combined)
    elif route == "external-temporary":
        class External:
            classes_ = leaf.classes_

            def predict(self, rows):
                return labels.copy()

            def predict_proba(self, rows):
                return proba(rows)

        model = External()
    else:
        model = Pipeline([("model", leaf)])
        monkeypatch.setattr(leaf, "predict_proba", proba)

    with warnings.catch_warnings(record=True, action="always"):
        result = evaluate_classifier(model, query, truth)
        gc.collect()
    assert events == ["scores released"] and len(diverted) == 2
    assert result["warnings"] == expected
    assert (OUTPUT in result["diagnostics"]) == (route == "separate-temporary") and CLAIM not in result["diagnostics"]
    if success:
        assert result["status"] == ("provisional_projection_attribution" if route == "separate-temporary" else "valid")
        np.testing.assert_array_equal(result["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(result["predictions"]["positive_class_probability"], probabilities[:, 1])
    else:
        assert result["status"] == "failed" and result["error_type"] == "TypeError" and result["error"] == message
        assert "metrics" not in result
