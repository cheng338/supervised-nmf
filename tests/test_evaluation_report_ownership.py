"""Keep process-wide warning ownership from held-out prediction through reporting."""

from concurrent.futures import ThreadPoolExecutor
import sys
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from supervised_nmf import BinaryScreening, ConcurrentOperationError, evaluation
from supervised_nmf._concurrency import native_state_guard


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Warning-only operations can overlap on context-aware runtimes")
@pytest.mark.parametrize("boundary", ["before_metrics", "selector_diagnostics"])
def test_prediction_owns_warning_state_through_report(boundary, monkeypatch):
    X = np.array([[1., 3.], [3., 1.], [2., 4.], [4., 2.], [3., 5.], [5., 3.]])
    y = np.tile([0, 1], 3)
    selector = BinaryScreening(score_threshold=0).fit(X, y)
    peer_selector = BinaryScreening(score_threshold=0).fit(X, y)
    outcomes = []

    def independent_reader():
        # Reporting releases the native limiter even while it needs warning ownership.
        with native_state_guard():
            pass
        try:
            peer_selector.get_support()
        except ConcurrentOperationError:
            return "rejected"
        return "entered"

    def try_peer():
        if not outcomes:
            outcomes.append(pool.submit(independent_reader).result(timeout=5))

    class Predictor:
        classes_ = np.array([0, 1])
        calls = 0

        def predict(self, X):
            self.calls += 1
            warnings.warn("predicting")
            return (X[:, 0] > X[:, 1]).astype(int)

        @property
        def selector_(self):
            if self.calls and boundary == "selector_diagnostics":
                try_peer()
            return selector

        @property
        def converged_(self):
            warnings.warn("reporting fitted convergence")
            return True

    model = Predictor()

    def clock():
        if model.calls and boundary == "before_metrics":
            try_peer()
        return perf_counter()

    # Replace the evaluator's reference only. Its elapsed-time read occurs
    # after the prediction contexts exit and before sklearn evaluates metrics.
    monkeypatch.setattr(evaluation, "time", SimpleNamespace(perf_counter=clock))
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        with warnings.catch_warnings(record=True, action="always") as caller:
            report = evaluation.evaluate_classifier(model, X, y, threads=1)
        assert outcomes == ["rejected"] and model.calls == 1
        assert report["status"] == "valid" and report["metrics"]["accuracy"] == 1.0
        assert report["diagnostics"]["selected_feature_indices"] == [0, 1]
        assert report["warnings"] == [{"category": "UserWarning", "message": "predicting"}]
        assert caller and all(str(w.message) == "reporting fitted convergence" for w in caller)
        assert pool.submit(independent_reader).result(timeout=5) == "entered"
    finally:
        # Release the owner's scope if a regression ever changes refusal to waiting.
        pool.shutdown(wait=False)
