"""Held-out operation labels follow the method and coordinates actually used."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier


X = np.array([[2., .2], [.2, 2.], [3., .4], [.3, 3.], [4., .3], [.4, 4.]])
Y = np.tile([0, 1], 3)
ROUTES = [
    ("knn", "predict_with_probabilities", "probability"),
    ("linear_svm", "predict_with_decision_function", "margin"),
]


class Inherited(NMFClassifier):
    pass


def fitted(cls, head, rows=X):
    return cls(screening="none", solver="spa", n_components=2, n_neighbors=1, classifier=head,
               projection_workers=1, projection_native_threads=1, random_state=7).fit(rows, Y)


@pytest.mark.parametrize(("head", "name", "score"), ROUTES)
@pytest.mark.parametrize("route", ["stock", "inherited", "none", "twice", "coordinates", "transform"])
def test_combined_operation_uses_the_actual_projection(head, name, score, route, monkeypatch):
    model = fitted(Inherited if route == "inherited" else NMFClassifier, head)
    stock = getattr(model, name)
    expected = stock(X)

    if route == "none":
        monkeypatch.setattr(model, name, lambda rows: expected)
    elif route == "twice":
        def combined(rows):
            selected = stock(rows)
            stock(rows[::-1])
            return selected
        monkeypatch.setattr(model, name, combined)
    elif route in ("coordinates", "transform"):
        # An unmodified public combined method can delegate to an override.
        target = "_prediction_coordinates" if route == "coordinates" else "transform"
        original = getattr(model, target)

        def repeat(rows):
            original(rows[::-1])
            return original(rows)

        monkeypatch.setattr(model, target, repeat)

    decomposition = model.decomposition_
    with patch.object(decomposition, "transform", wraps=decomposition.transform) as project:
        report = evaluate_classifier(model, X, Y)

    assert project.call_count == {"stock": 1, "inherited": 1, "none": 0, "twice": 2,
                                  "coordinates": 2, "transform": 2}[route]
    assert report["prediction_operation"] == f"{name}_call"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected[0])
    if score == "probability":
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected[1][:, 1])
    else:
        np.testing.assert_array_equal(report["predictions"]["positive_class_decision_margin"], expected[1])


@pytest.mark.parametrize(("head", "name", "score"), ROUTES)
@pytest.mark.parametrize("second", ["stock", "custom", "error"])
@pytest.mark.parametrize("named", [False, True], ids=["subclass", "named-exact-nmf"])
def test_combined_descriptor_preserves_dispatch_lookups(head, name, score, second, named, monkeypatch):
    query = pytest.importorskip("pandas").DataFrame(X, columns=["left", "right"]) if named else X
    cls = NMFClassifier if named else Inherited
    model = fitted(cls, head, query)
    stock = getattr(model, name)
    expected = stock(query)
    lookups = []
    # The exact NMF named-data path also checks availability when deciding
    # whether to prepare a second private copy before timed prediction.
    required = 3 if named else 2

    def resolve(self):
        lookups.append(self)
        if len(lookups) < required:
            return lambda rows: pytest.fail("Called the availability probe")
        if len(lookups) != required:
            pytest.fail("Unexpected descriptor lookup")
        if second == "error":
            raise AttributeError("unavailable after validation")
        return stock if second == "stock" else lambda rows: expected

    monkeypatch.setattr(cls, name, property(resolve))
    report = evaluate_classifier(model, query, Y)
    assert len(lookups) == required and all(receiver is model for receiver in lookups)
    if second == "error":
        assert report["status"] == "failed" and report["error_type"] == "AttributeError"
        assert report["error"] == "unavailable after validation"
        assert "prediction_operation" not in report
    else:
        assert report["prediction_operation"] == f"{name}_call"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected[0])


class CountTransform(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.calls_ = 0
        return self

    def transform(self, X):
        self.calls_ += 1
        return X


class NativeLabelSVC(LinearSVC):
    def predict(self, X):
        return super().predict(X)


@pytest.mark.parametrize(("head", "score"), [
    (KNeighborsClassifier(n_neighbors=1), "probability"), (LogisticRegression(), "probability"),
    (LinearSVC(dual=False, random_state=7), "margin"), (NativeLabelSVC(dual=False, random_state=7), "margin"),
], ids=["knn-reuse", "logistic-native", "svc-reuse", "svc-native"])
@pytest.mark.parametrize("prefix", ["empty", "disabled", "one", "two"])
def test_pipeline_operation_reports_its_shared_preprocessing_pass(head, score, prefix):
    steps = []
    if prefix == "disabled":
        steps = [("off", None), ("pass", "passthrough")]
    elif prefix in ("one", "two"):
        steps = [("first", CountTransform())]
        if prefix == "two":
            steps.append(("second", CountTransform()))
    model = Pipeline([*steps, ("head", clone(head))]).fit(X, Y)
    labels = model.predict(X)
    scores = model.predict_proba(X)[:, 1] if score == "probability" else model.decision_function(X)
    stages = [step for _, step in model.steps[:-1] if isinstance(step, CountTransform)]
    for stage in stages:
        stage.calls_ = 0
    report = evaluate_classifier(model, X, Y)
    assert [stage.calls_ for stage in stages] == {"empty": [], "disabled": [], "one": [1], "two": [1, 1]}[prefix]
    suffix = "one_projection" if stages else "no_projection"
    assert report["prediction_operation"] == f"joint_label_and_{score}_prediction_{suffix}"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    field = "positive_class_probability" if score == "probability" else "positive_class_decision_margin"
    np.testing.assert_allclose(report["predictions"][field], scores)
