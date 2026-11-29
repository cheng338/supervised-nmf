"""Reporting preserves imbalance, missing observations and timing boundaries."""

from copy import deepcopy

import numpy as np
import pytest

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary


def imbalanced_report():
    return {
        "status": "valid",
        "metrics": {
            "accuracy": 1004 / 1024,
            "balanced_accuracy": .5,
            "per_class": [
                {"label": "majority", "precision": 1004 / 1024, "recall": 1, "support": 1004},
                {"label": "minority", "precision": 0, "recall": 0, "support": 20},
            ],
        },
        "training_majority_reference": {
            "available": True, "label": "majority", "accuracy": 1004 / 1024,
            "balanced_accuracy": .5, "class_labels": ["minority", "majority"],
            "training_class_counts": [80, 4016],
        },
    }


def test_high_accuracy_does_not_hide_minority_failure_or_class_balance():
    report = imbalanced_report()
    before = deepcopy(report)
    text = format_evaluation_summary(report)
    assert "| Accuracy | 0.980469 |" in text
    assert "| Balanced accuracy | 0.5 |" in text
    assert "| majority | 0.980469 | 1 | 1004 | 4016 |" in text
    assert "| minority | 0 | 0 | 20 | 80 |" in text
    assert report == before


def test_threshold_on_first_class_keeps_second_class_ranking_in_report_and_summary():
    query = np.array([[1.], [2.], [3.], [4.]])
    X_train = np.repeat(query, 4, axis=0)
    # Each query has four exact neighbors with a known number of control labels.
    y_train = [
        "case", "control", "control", "control",
        "case", "case", "control", "control",
        "case", "case", "case", "control",
        "case", "case", "case", "case",
    ]
    model = NMFClassifier(n_components=1, screening="none", n_neighbors=4,
                          projection_solver="scipy", decision_threshold=.5,
                          positive_label="case").fit(X_train, y_train)
    model.set_params(decision_threshold=0., positive_label="control")
    report = evaluate_classifier(model, query, ["case", "control", "case", "case"])
    predictions, metrics = report["predictions"], report["metrics"]
    assert predictions["positive_class_probability"] == [.75, .5, .25, 0.]
    assert predictions["predicted_labels"] == ["control", "control", "case", "case"]
    assert metrics["positive_class"] == "control"
    assert metrics["confusion_matrix_labels"] == ["case", "control"]
    assert metrics["confusion_matrix"] == [[2, 1], [0, 1]]
    assert metrics["average_precision"] == .5
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == pytest.approx((.5, 1., 2 / 3))

    text = format_evaluation_summary({"evaluation": report})
    assert "Ranking metrics use 'control' as the positive class." in text
    assert "The fitted decision threshold is 0.5 for 'case'." in text


@pytest.mark.parametrize(("diagnostics", "threshold_sentence"), [
    ({"decision_threshold": 0., "positive_label": -1}, "The fitted decision threshold is 0.0 for -1."),
    ({"decision_threshold": .5000000000000001, "positive_label": -1},
     "The fitted decision threshold is 0.5000000000000001 for -1."),
    ({"decision_threshold": .5, "positive_label": 0}, None),
    ({"decision_threshold": None, "positive_label": -1}, None),
    ({"decision_threshold": .5}, None),
    ({}, None),
])
def test_summary_uses_available_class_and_active_threshold_metadata(diagnostics, threshold_sentence):
    report = {"metrics": {"positive_class": 0, "roc_auc": None, "average_precision": None},
              "diagnostics": diagnostics}
    text = format_evaluation_summary(report)
    assert "Ranking metrics use 0 as the positive class." in text
    if threshold_sentence is None:
        assert "The fitted decision threshold" not in text
    else:
        assert threshold_sentence in text


def test_empty_and_multiline_class_labels_remain_distinguishable_in_summary():
    report = {"metrics": {"positive_class": "two\nlines"},
              "diagnostics": {"positive_label": "", "decision_threshold": .5}}
    text = format_evaluation_summary(report)
    assert "Ranking metrics use 'two\\nlines' as the positive class." in text
    assert "The fitted decision threshold is 0.5 for ''." in text


def test_missing_training_counts_are_not_inferred_from_evaluation():
    report = imbalanced_report()
    report.pop("training_majority_reference")
    text = format_evaluation_summary(report)
    assert "| majority | 0.980469 | 1 | 1004 | unavailable |" in text
    assert "| minority | 0 | 0 | 20 | unavailable |" in text
    assert "training labels were not supplied" in text


def test_large_class_counts_remain_exact_integers():
    report = imbalanced_report()
    report["metrics"]["per_class"][0]["support"] = 1234567
    report["training_majority_reference"]["training_class_counts"][1] = 9876543
    text = format_evaluation_summary(report)
    assert "| majority | 0.980469 | 1 | 1234567 | 9876543 |" in text


def test_failed_prediction_still_reports_known_counts_without_fabricating_metrics():
    report = {
        "status": "failed", "error": "Prediction failed",
        "support_diagnostics": {
            "sample_count": 12, "class_labels": ["negative", "positive"],
            "class_counts": [10, 2],
        },
    }
    text = format_evaluation_summary(report)
    assert "Evaluation status: failed" in text
    assert "| negative | unavailable | unavailable | 10 | unavailable |" in text
    assert "| positive | unavailable | unavailable | 2 | unavailable |" in text
    assert "| Accuracy |" not in text
    assert "as the positive class" not in text


def test_legacy_missing_precision_and_undefined_metrics_stay_explicit():
    report = {
        "status": "valid",
        "diagnostics": {"decision_threshold": .5, "positive_label": "other"},
        "metrics": {
            "accuracy": 1, "balanced_accuracy": None,
            "undefined_reason": "Evaluation split contains only one class.",
            "per_class": [{"label": "absent|class", "recall": 0, "support": 0}],
        },
    }
    text = format_evaluation_summary(report)
    assert "| Balanced accuracy | unavailable |" in text
    assert "Evaluation split contains only one class." in text
    assert "| absent\\|class | unavailable | 0 | 0 | unavailable |" in text
    assert "as the positive class" not in text
    assert "The fitted decision threshold" not in text


def test_refit_cost_and_fitted_estimator_components_are_not_added():
    report = {
        "tuning_seconds": 12.5, "final_fit_seconds": 3,
        "evaluation": {
            "status": "valid", "prediction_seconds": .2,
            "diagnostics": {"fit_times": {"screening": .1, "factorization": .125,
                                          "classifier": .001, "total": .25}},
        },
    }
    text = format_evaluation_summary(report)
    assert "| Tuning | 12.5 |" in text
    assert "| Final fitting (recorded attempts) | 3 |" in text
    assert "| Prediction | 0.2 |" in text
    assert "| Fit: factorization | 0.125 |" in text
    assert "| Fit: training projection | unavailable |" in text
    assert "| Fit: total | 0.25 |" in text
    assert "unsuccessful refit attempts" in text
    assert "Do not add these overlapping totals" in text
    assert "batch throughput are separate measurements" in text
    report["cumulative_final_fit_seconds"] = 7
    timed = format_evaluation_summary(report)
    assert "| Final fitting (evaluated model) | 3 |" in timed
    assert "| Final fitting (all recorded attempts) | 7 |" in timed
    report.update(tuning_seconds_complete=False, cumulative_final_fit_seconds_complete=False)
    incomplete = format_evaluation_summary(report)
    assert "| Tuning (measured subtotal, incomplete) | 12.5 |" in incomplete
    assert "| Final fitting (measured subtotal, incomplete) | 7 |" in incomplete
    assert "| Final fitting (evaluated model) | 3 |" in incomplete


def test_absent_timing_is_not_synthesized_from_components():
    report = {"diagnostics": {"fit_times": {"screening": .2, "factorization": .3}}}
    text = format_evaluation_summary(report)
    assert "| Final fitting (recorded attempts) | unavailable |" in text
    assert "| Fit: total | unavailable |" in text
    assert "| Prediction | unavailable |" in text
