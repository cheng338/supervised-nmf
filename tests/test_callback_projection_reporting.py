"""Projection diagnostics belong to the operation being reported."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import (
    calibration_search, evaluate_classifier, format_evaluation_summary, load_calibration_report,
)


QUERY = np.array([[2.2, .2], [.2, 2.4], [3.7, .4], [.6, 4.7]])
LABELS = [0, 1, 0, 1]


def fit_knn(weights):
    train = np.array([[2, .2], [.2, 2], [3, .4], [.3, 3],
                      [4, .3], [.4, 4], [5, .5], [.5, 5]])
    return NMFClassifier(
        screening="none", solver="spa", n_components=2, n_neighbors=3,
        weights=weights, random_state=42, projection_workers=1, projection_native_threads=1,
    ).fit(train, np.tile([0, 1], 4))


def test_handled_transform_in_weights_preserves_evaluation():
    reenter = False
    caught = []

    def weights(distances):
        if reenter and not caught:
            try:
                model.transform(QUERY[:1, :1])
            except ValueError as error:
                caught.append(str(error))
        return np.ones_like(distances)

    model = fit_knn(weights)
    control = evaluate_classifier(model, QUERY, LABELS)
    reenter = True
    report = evaluate_classifier(model, QUERY, LABELS)

    assert len(caught) == 1
    assert control["predictions"]["predicted_labels"] == LABELS
    assert report["status"] == control["status"] == "valid"
    for field in ("predictions", "metrics", "warnings", "prediction_operation"):
        assert report[field] == control[field]
    outer = report["diagnostics"]
    assert outer["last_transform_performed"] is True
    assert outer["last_transform_converged"] is True
    assert outer["last_transform_warnings"] == []
    assert outer["last_transform_error"] is None
    assert caught[0] not in format_evaluation_summary(report)


def test_uncaught_transform_in_weights_is_a_prediction_failure_after_projection():
    calls = 0

    def weights(distances):
        nonlocal calls
        calls += 1
        model.transform(QUERY[:1, :1])
        return np.ones_like(distances)

    model = fit_knn(weights)
    bad_query = evaluate_classifier(model, QUERY[:, :1], LABELS)
    assert calls == 0
    bad_callback = evaluate_classifier(model, QUERY, LABELS)
    assert calls > 0

    for report in (bad_query, bad_callback):
        assert report["status"] == "failed"
        assert report["error_type"] == "ValueError"
        assert "predictions" not in report and "metrics" not in report
        assert report["diagnostics"]["last_transform_performed"] is True
    assert bad_callback["error"] == bad_query["error"]
    outer_error = f"ValueError: {bad_query['error']}"
    assert bad_query["diagnostics"]["last_transform_converged"] is False
    assert bad_query["diagnostics"]["last_transform_error"] == outer_error
    assert outer_error in format_evaluation_summary(bad_query)
    assert bad_callback["diagnostics"]["last_transform_converged"] is True
    assert bad_callback["diagnostics"]["last_transform_error"] is None


def test_nested_transform_during_projection_cannot_overwrite_outer_error():
    model = fit_knn("uniform")
    original = model.decomposition_.transform
    caught = []

    def project(query):
        try:
            model.transform(QUERY[:1, :1])
        except ValueError as error:
            caught.append(str(error))
        return original(query)

    model.decomposition_.transform = project
    report = evaluate_classifier(model, QUERY, LABELS)
    assert len(caught) == 1
    assert report["status"] == "valid"
    assert report["diagnostics"]["last_transform_converged"] is True
    assert report["diagnostics"]["last_transform_error"] is None


def test_nested_evaluation_keeps_its_own_report_and_head_warning_stays_visible():
    inner = []

    def weights(distances):
        if not inner:
            inner.append(evaluate_classifier(model, QUERY[:, :1], LABELS))
            warnings.warn("head warning", ConvergenceWarning)
        return np.ones_like(distances)

    model = fit_knn(weights)
    outer = evaluate_classifier(model, QUERY, LABELS)
    assert inner[0]["status"] == "failed"
    assert inner[0]["diagnostics"]["last_transform_error"] == f"ValueError: {inner[0]['error']}"
    assert outer["status"] == "provisional_nonconvergence"
    assert outer["diagnostics"]["last_transform_converged"] is True
    assert outer["diagnostics"]["last_transform_error"] is None
    assert outer["diagnostics"]["last_transform_warnings"] == []
    assert outer["warnings"] == [{"category": "ConvergenceWarning", "message": "head warning"}]


def test_calibration_ranks_the_fold_predictions_after_a_handled_callback_error(tmp_path):
    handled_on = set()

    class FoldClassifier(NMFClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            if self.n_neighbors == 1:
                # Bind to this fitted clone. Calibration never fits the template.
                def weights(distances):
                    with pytest.raises(ValueError, match="expecting 2 features"):
                        self.transform(X[:1, :1])
                    handled_on.add(self)
                    return np.ones_like(distances)

                self.classifier_.set_params(weights=weights)
            return self

    # Every stratified fold has six class-0 rows and two class-1 rows.
    # One neighbor identifies the repeated class prototype perfectly. Using
    # all eight neighbors always predicts the majority class.
    y = np.tile([0, 0, 0, 1], 4)
    X = np.eye(2)[y]
    path = tmp_path / "calibration.json"
    report = calibration_search(
        FoldClassifier(screening="none", n_components=2, random_state=7),
        {"n_neighbors": [8, 1]}, X, y, cv=2, seed=3, refit=False, checkpoint_path=path,
    ).report

    assert len(handled_on) == 2
    assert report["selected_candidate_index"] == 1
    saved = load_calibration_report(path)
    assert saved["candidates"] == report["candidates"]
    assert saved["selected_candidate_index"] == 1
    assert report["selected_parameters"] == {"n_neighbors": 1}
    for candidate, accuracy in zip(report["candidates"], [0.75, 1.0], strict=True):
        assert candidate["valid"] and candidate["mean_score"] == accuracy
        for fold in candidate["folds"]:
            assert fold["status"] == "valid" and fold["score"] == accuracy
            assert fold["warnings"] == []
            diagnostics = fold["diagnostics"]
            assert diagnostics["last_transform_performed"] is True
            assert diagnostics["last_transform_converged"] is True
            assert diagnostics["last_transform_error"] is None


def test_pandas_output_name_callback_preserves_evaluated_projection():
    pytest.importorskip("pandas")
    handled = []
    reenter = False

    class NamedClassifier(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def get_feature_names_out(self, input_features=None):
            if reenter:
                with pytest.raises(ValueError, match="expecting 2 features") as caught:
                    self.transform(QUERY[:1, :1])
                handled.append(str(caught.value))
            return np.array(["first", "second"], dtype=object)

    model = NamedClassifier(screening="none", solver="spa", n_components=2, n_neighbors=1,
                            projection_workers=1, projection_native_threads=1, random_state=42)
    model.fit(QUERY, LABELS).set_output(transform="pandas")
    control = evaluate_classifier(model, QUERY, LABELS)
    reenter = True
    report = evaluate_classifier(model, QUERY, LABELS)

    assert handled
    assert report["status"] == control["status"] == "valid"
    for field in ("predictions", "metrics", "warnings", "prediction_operation"):
        assert report[field] == control[field]
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is True
    assert diagnostics["last_transform_error"] is None


def test_formatting_a_head_exception_preserves_successful_projection():
    handled = []

    class HeadError(RuntimeError):
        def __str__(self):
            with pytest.raises(ValueError, match="expecting 2 features") as caught:
                model.transform(QUERY[:1, :1])
            handled.append(str(caught.value))
            return "weight calculation failed"

    def weights(distances):
        raise HeadError()

    model = fit_knn(weights)
    report = evaluate_classifier(model, QUERY, LABELS)

    assert handled
    assert report["status"] == "failed"
    assert report["error_type"] == "HeadError"
    assert report["error"] == "weight calculation failed"
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is True
    assert diagnostics["last_transform_error"] is None


def test_separate_score_call_reports_its_own_projection_failure():
    calls = []

    class SeparateCalls(NMFClassifier):
        @property
        def predict_with_probabilities(self):
            raise AttributeError("separate prediction methods")

        def predict(self, X):
            calls.append("labels")
            return super().predict(X.copy())

        def predict_proba(self, X):
            calls.append("probability")
            return super().predict_proba(X[:, :1])

    model = SeparateCalls(screening="none", n_neighbors=1, random_state=42).fit(QUERY, LABELS)
    report = evaluate_classifier(model, QUERY, LABELS)
    assert calls == ["labels", "probability"]
    assert report["status"] == "failed"
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_converged"] is False
    assert diagnostics["last_transform_error"] == f"ValueError: {report['error']}"


@pytest.mark.parametrize("prediction_fails", [False, True], ids=["handled-probe", "failed-prediction"])
def test_prediction_override_reports_its_delegated_projection(prediction_fails):
    class ProbingClassifier(NMFClassifier):
        def predict_with_probabilities(self, X):
            if prediction_fails:
                self.transform(X[:1])
                return super().predict_with_probabilities(X[:, :1].copy())
            with pytest.raises(ValueError, match="expecting 2 features"):
                self.transform(X[:1, :1])
            return super().predict_with_probabilities(X.copy())

    model = ProbingClassifier(screening="none", solver="spa", n_components=2, n_neighbors=1,
                              projection_workers=1, projection_native_threads=1, random_state=42)
    model.fit(QUERY, LABELS)
    report = evaluate_classifier(model, QUERY, LABELS)
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is (not prediction_fails)
    if prediction_fails:
        assert report["status"] == "failed" and report["error_type"] == "ValueError"
        assert "expecting 2 features" in report["error"]
        assert diagnostics["last_transform_error"] == f"ValueError: {report['error']}"
        assert "predictions" not in report and "metrics" not in report
    else:
        assert report["status"] == "valid"
        assert report["predictions"]["predicted_labels"] == LABELS
        assert report["metrics"]["accuracy"] == 1.0
        assert diagnostics["last_transform_error"] is None


@pytest.mark.parametrize("hook", ["sklearn_tags", "transform_lookup"])
def test_prediction_hook_cannot_claim_the_coordinate_projection(hook):
    in_prediction = False
    probing = False
    handled = []

    def probe(model):
        nonlocal probing
        if not in_prediction or probing:
            return
        probing = True
        try:
            with pytest.raises(ValueError, match="expecting 2 features") as caught:
                model.transform(QUERY[:1, :1])
            handled.append(str(caught.value))
        finally:
            probing = False

    class HookedClassifier(NMFClassifier):
        def predict_with_probabilities(self, X):
            nonlocal in_prediction
            in_prediction = True
            try:
                return super().predict_with_probabilities(X)
            finally:
                in_prediction = False

    class TagHook(HookedClassifier):
        def __sklearn_tags__(self):
            probe(self)
            return super().__sklearn_tags__()

    class LookupHook(HookedClassifier):
        def __getattribute__(self, name):
            # Exercise the lookup used to dispatch transform, once per prediction.
            if name == "transform" and not handled:
                probe(self)
            return super().__getattribute__(name)

    cls = TagHook if hook == "sklearn_tags" else LookupHook
    model = cls(screening="none", solver="spa", n_components=2, n_neighbors=1,
                projection_workers=1, projection_native_threads=1, random_state=42).fit(QUERY, LABELS)
    report = evaluate_classifier(model, QUERY, LABELS)

    assert handled
    assert report["status"] == "valid"
    assert report["predictions"]["predicted_labels"] == LABELS
    assert report["metrics"]["accuracy"] == 1.0
    assert report["warnings"] == []
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is True
    assert diagnostics["last_transform_error"] is None


def test_head_lookup_preserves_the_stock_prediction_projection():
    armed = False
    probing = False
    handled = []

    class HeadLookup(NMFClassifier):
        def __getattribute__(self, name):
            nonlocal probing
            value = super().__getattribute__(name)
            if name == "classifier_" and armed and not probing:
                probing = True
                try:
                    with pytest.raises(ValueError, match="expecting 2 features") as error:
                        self.transform(QUERY[:1, :1])
                    handled.append(str(error.value))
                finally:
                    probing = False
            return value

    model = HeadLookup(screening="none", solver="spa", n_components=2, n_neighbors=1,
                       projection_workers=1, projection_native_threads=1, random_state=42).fit(QUERY, LABELS)
    control = evaluate_classifier(model, QUERY, LABELS)
    armed = True
    report = evaluate_classifier(model, QUERY, LABELS)

    assert handled
    assert report["status"] == control["status"] == "valid"
    for field in ("predictions", "metrics", "warnings", "prediction_operation"):
        assert report[field] == control[field]
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is True
    assert diagnostics["last_transform_error"] is None


@pytest.mark.parametrize("projection_warns", [False, True])
def test_returning_a_saved_prediction_after_handling_a_later_transform_error(projection_warns):
    handled = []

    class ProbingClassifier(NMFClassifier):
        def predict_with_probabilities(self, X):
            result = super().predict_with_probabilities(X)
            with pytest.raises(ValueError, match="expecting 2 features") as error:
                self.transform(X[:, :1])
            handled.append(str(error.value))
            return result

    model = ProbingClassifier(screening="none", n_neighbors=1, random_state=42).fit(QUERY, LABELS)
    if projection_warns:
        original = model.decomposition_.transform

        def project(X):
            warnings.warn("outer projection warning", ConvergenceWarning)
            return original(X)

        model.decomposition_.transform = project
    report = evaluate_classifier(model, QUERY, LABELS)
    assert len(handled) == 1
    assert report["status"] == ("provisional_nonconvergence" if projection_warns else "valid")
    assert report["predictions"]["predicted_labels"] == LABELS
    assert report["metrics"]["accuracy"] == 1.0
    assert report["diagnostics"]["last_transform_error"] is None
    assert report["diagnostics"]["last_transform_converged"] is (not projection_warns)
    assert report["diagnostics"]["last_transform_warnings"] == (["outer projection warning"] if projection_warns else [])


def test_score_call_uses_its_own_projection_evidence_when_falling_back():
    caught = []

    class FallbackScores(NMFClassifier):
        @property
        def predict_with_probabilities(self):
            raise AttributeError("separate prediction methods")

        def predict_proba(self, X):
            with pytest.raises(ValueError, match="expecting 2 features") as failure:
                super().predict_proba(X[:, :1])
            caught.append(str(failure.value))
            return np.full((len(X), 2), 0.5)

    model = FallbackScores(screening="none", n_components=2, n_neighbors=1,
                           random_state=42).fit(QUERY, LABELS)
    report = evaluate_classifier(model, QUERY, LABELS)

    assert len(caught) == 1
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    assert report["predictions"]["predicted_labels"] == LABELS
    assert report["predictions"]["positive_class_probability"] == [0.5] * len(QUERY)
    assert report["metrics"]["accuracy"] == 1.0
    assert report["warnings"] == []
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is False
    assert diagnostics["last_transform_error"] == f"ValueError: {caught[0]}"
    assert report["status"] == "provisional_nonconvergence"
