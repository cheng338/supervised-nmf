"""An NMF method and the object it returns can each project on the same receiver."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary
from test_mu_projection_policy import fitted_with_basis
from test_mu_wrapper_lookup import cap, diverted
from test_mu_wrapped_cap_attribution import CLAIM, FIELD


OUTPUT = "output_mu_rowwise_cap_attribution"


class Inherited(NMFClassifier):
    pass


def _fitted_model(inherited=False):
    query = np.array([[1., 2., 1.], [2., .5, 1.]])
    truth = [0, 1]
    leaf = fitted_with_basis(np.array([[1., .2, .4], [.3, 1., .6]]))
    if inherited:
        original = leaf
        leaf = Inherited(**original.get_params(deep=False)).fit(np.tile(query, (4, 1)), np.tile(truth, 4))
        leaf.decomposition_ = original.decomposition_
    leaf.decomposition_.max_iter = 2
    leaf.decomposition_.tol = 0.
    return leaf, query, truth


@pytest.mark.parametrize("route", ["direct", "inherited", "pipeline", "search", "override",
                                    "inherited_pipeline", "inherited_search", "predict_only"])
def test_lazy_labels_reach_original_stored_nmf_after_return(route, diverted, monkeypatch):
    leaf, query, truth = _fitted_model("inherited" in route)
    labels, probabilities = leaf.predict_with_probabilities(query)
    predict = leaf.predict
    timing, events = {}, []
    class LazyLabels:
        def __init__(self, rows):
            self.rows = rows

        def __array__(self, dtype=None, copy=None):
            events.append("convert")
            assert "finished_utc" in timing
            with patch.object(leaf.decomposition_, "tol", .0001):
                return predict(self.rows)

    def labels_only(rows):
        events.append("labels")
        return LazyLabels(rows)

    if route in ("direct", "inherited"):
        model = leaf
        monkeypatch.setattr(leaf, "predict_with_probabilities", lambda rows: (labels_only(rows), probabilities))
    else:
        model = Pipeline([("model", leaf)])
        if route in ("search", "inherited_search", "override"):
            search = GridSearchCV(model, {})
            search.best_estimator_ = model
            model = search
        monkeypatch.setattr(model if route == "override" else leaf, "predict", labels_only)
        if route == "predict_only":
            def unavailable(self):
                raise AttributeError("scores unavailable")
            monkeypatch.setattr(type(leaf), "predict_proba", property(unavailable))
    result = evaluate_classifier(model, query, truth, _serial_timing=timing)
    assert events == ["labels", "convert"] and len(diverted) == 1
    assert result["warnings"] == [] and result["status"] == "provisional_projection_attribution"
    d = result["diagnostics"]
    assert d[OUTPUT] == "unresolved" and FIELD not in d and CLAIM not in d
    assert result["prediction_seconds"] == timing["seconds"] and timing["verified"]
    np.testing.assert_array_equal(result["predictions"]["predicted_labels"], labels)
    if route == "predict_only":
        assert result["prediction_operation"] == "predict_only"
        assert result["predictions"]["positive_class_probability"] is None
    else:
        np.testing.assert_array_equal(result["predictions"]["positive_class_probability"], probabilities[:, 1])


@pytest.mark.parametrize("phase", ["native", "owned", "bypass", "unused", "index", "both", "donor", "nested",
                                    "index_error", "received"])
def test_method_and_output_have_independent_evidence(phase, monkeypatch):
    leaf, query, truth = _fitted_model()
    stock = leaf.predict_with_probabilities
    labels, probabilities = stock(query)
    donor = deepcopy(leaf)
    events, warnings = [], []
    if phase != "received":
        from types import SimpleNamespace
        from supervised_nmf import _mu_rowwise
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: warnings.append(a)))
    class Scores:
        def __getitem__(self, index):
            events.append("index")
            if phase == "nested":
                with patch.object(leaf, "predict_with_probabilities", stock), patch.object(leaf.decomposition_, "tol", .0001):
                    child = evaluate_classifier(leaf, query, truth)
                assert child["diagnostics"][CLAIM] is True
            else:
                cap(donor if phase == "donor" else leaf, query)
            if phase == "index_error":
                raise RuntimeError("score extraction failed")
            # This callback can discard the coordinates and use cached scores.
            return probabilities[index]

    def combined(rows):
        events.append("method")
        if phase in ("owned", "both"):
            with patch.object(leaf.decomposition_, "tol", .0001):
                stock(rows)
        if phase in ("bypass", "owned"):
            return labels, probabilities
        scores = Scores()
        return labels, probabilities if phase == "unused" else scores

    if phase != "native":
        monkeypatch.setattr(leaf, "predict_with_probabilities", combined)
    result = evaluate_classifier(leaf, query, truth)
    d = result["diagnostics"]
    assert (CLAIM in d) == (phase in ("owned", "both"))
    assert (OUTPUT in d) == (phase in ("index", "both", "index_error", "received")) and FIELD not in d
    if OUTPUT in d:
        assert d[OUTPUT] == "unresolved" and "while the evaluator read" in format_evaluation_summary(result)
    if phase == "index_error":
        assert result["status"] == "failed" and result["error"] == "score extraction failed"
        assert "metrics" not in result
    else:
        states = {"owned": "provisional_nonconvergence", "both": "provisional_nonconvergence",
                  "received": "provisional_nonconvergence", "index": "provisional_projection_attribution"}
        assert result["status"] == states.get(phase, "valid")
        np.testing.assert_array_equal(result["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(result["predictions"]["positive_class_probability"], probabilities[:, 1])
    indexed = phase not in ("native", "owned", "bypass", "unused")
    assert events == ([] if phase == "native" else ["method"] + (["index"] if indexed else []))
    assert len(result["warnings"]) == int(phase == "received")
    if phase != "received":
        assert len(warnings) == int(indexed) + int(phase in ("owned", "both"))


@pytest.mark.parametrize("kind", ["probabilities", "margin"])
@pytest.mark.parametrize("ending", ["stop", "error", "extra"])
def test_third_iteration_in_combined_unpack_is_observed(kind, ending, diverted, monkeypatch):
    leaf, query, truth = _fitted_model()
    labels, scores = leaf.predict_with_probabilities(query)
    timing, events = {}, []
    def combined(rows):
        events.append("method")
        def pair():
            events.append("first")
            yield labels
            events.append("second")
            yield scores if kind == "probabilities" else scores[:, 1] - .5
            events.append("third")
            assert "finished_utc" not in timing
            cap(leaf, rows)
            if ending == "error":
                raise ValueError("combined result unavailable")
            if ending == "extra":
                yield None
        return pair()
    if kind == "probabilities":
        monkeypatch.setattr(leaf, "predict_with_probabilities", combined)
    else:
        def unavailable(self):
            raise AttributeError("no probabilities")
        for name in ("predict_with_probabilities", "predict_proba"):
            monkeypatch.setattr(type(leaf), name, property(unavailable))
        monkeypatch.setattr(leaf, "predict_with_decision_function", combined, raising=False)
    result = evaluate_classifier(leaf, query, truth, _serial_timing=timing)
    assert result["warnings"] == [] and len(diverted) == 1
    assert events == ["method", "first", "second", "third"] and timing["verified"]
    d = result["diagnostics"]
    assert d[OUTPUT] == "unresolved" and CLAIM not in d and FIELD not in d
    if ending == "stop":
        assert result["status"] == "provisional_projection_attribution"
        np.testing.assert_array_equal(result["predictions"]["predicted_labels"], labels)
    else:
        assert result["status"] == "failed" and result["error_type"] == "ValueError" and "metrics" not in result
        if ending == "extra":
            assert "too many values to unpack" in result["error"]
        else:
            assert result["error"] == "combined result unavailable"
