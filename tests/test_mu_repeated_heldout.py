"""An owned rowwise MU cap can precede the latest reported projection."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from supervised_nmf import _mu_rowwise
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary
from test_mu_projection_policy import fitted_with_basis


OBSERVED = "prediction_mu_rowwise_cap_observed"


@pytest.mark.parametrize("route", ["combined", "pipeline", "caught_error", "donor", "nested"])
def test_earlier_mu_cap_belongs_to_its_heldout_evaluation(monkeypatch, route):
    query = np.array([[1., 2., 1.], [2., .5, 1.]])
    truth = [0, 1]
    model = fitted_with_basis(np.asarray([[1., .2, .4], [.3, 1., .6]]))
    model.decomposition_.max_iter = 2
    # Keep the final projection quiet on every route.
    model.decomposition_.tol = 0.
    stock = model.predict_with_probabilities
    expected_labels, expected_probabilities = stock(query)
    donor = deepcopy(model)
    intercepted = []

    def intercept(message, category, *, stacklevel):
        intercepted.append((category, message))
        if route == "caught_error":
            raise category(message)

    monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=intercept))

    def capped(X):
        recipient = donor if route == "donor" else model
        with patch.object(recipient.decomposition_, "tol", .0001):
            if route == "nested":
                with patch.object(model, "predict_with_probabilities", stock):
                    child = evaluate_classifier(model, X, truth)
                assert child["status"] == "provisional_nonconvergence"
                assert child["diagnostics"][OBSERVED] is True
            elif route == "caught_error":
                with pytest.raises(ConvergenceWarning):
                    stock(X)
            else:
                (donor.predict_with_probabilities if route == "donor" else stock)(X)

    def combined(X):
        capped(X)
        return stock(X)

    if route == "pipeline":
        # The outer Pipeline requests labels and probabilities in separate
        # public calls. The second call resets its latest projection record.
        labels = model.predict
        def capped_labels(X):
            with patch.object(model.decomposition_, "tol", .0001):
                return labels(X)
        monkeypatch.setattr(model, "predict", capped_labels)
        estimator = Pipeline([("model", model)])
    else:
        monkeypatch.setattr(model, "predict_with_probabilities", combined)
        estimator = model

    report = evaluate_classifier(estimator, query, truth)
    assert intercepted == [(ConvergenceWarning, "Maximum number of iterations 2 reached for 2 rows "
                            "during rowwise MU projection. Increase it to improve convergence.")]
    assert report["warnings"] == []
    d = report["diagnostics"]
    assert d["last_transform_converged"] is True and d["last_transform_warnings"] == []
    assert "last_transform_mu_rowwise_capped_rows" not in d and "last_transform_mu_rowwise_query_rows" not in d
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
    if route in ("donor", "nested"):
        assert OBSERVED not in d and report["status"] == "valid"
    else:
        assert d[OBSERVED] is True and report["status"] == "provisional_nonconvergence"
        assert "reached its iteration limit during prediction" in format_evaluation_summary(report)
