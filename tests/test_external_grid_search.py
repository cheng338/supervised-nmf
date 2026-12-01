"""External cross-validation with strict fit and scoring error handling."""
from concurrent.futures import ThreadPoolExecutor
import sys

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from supervised_nmf import ConcurrentOperationError, NMFClassifier
from supervised_nmf._concurrency import warning_state_guard


@pytest.fixture
def component_search():
    # Both folds contain all four patterns. Only the second feature
    # determines the class, and the two-component model separates it.
    half = np.tile([[4.0, 0.1], [4.0, 2.0], [8.0, 0.1], [8.0, 2.0]], (4, 1))
    X = np.vstack((half, np.roll(half, 2, axis=0)))
    y = (X[:, 1] > 1).astype(int)
    first, second = np.split(np.arange(len(y)), 2)
    model = NMFClassifier(solver="spa", classifier="logistic", screening="none",
                          random_state=42, projection_workers=1)
    search = GridSearchCV(model, {"n_components": [1, 2]}, scoring="accuracy",
                          cv=[(first, second), (second, first)], n_jobs=1, error_score="raise")
    return search, X, y


def test_strict_serial_and_loky_grid_search_agree(component_search):
    search, X, y = component_search
    serial = search.fit(X, y)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parallel = clone(search).set_params(n_jobs=2).fit(X, y)

    for split in range(2):
        key = f"split{split}_test_score"
        scores = serial.cv_results_[key]
        assert np.isfinite(scores).all()
        assert scores[1] > scores[0]
        np.testing.assert_array_equal(parallel.cv_results_[key], scores)
    assert serial.best_params_ == parallel.best_params_ == {"n_components": 2}


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Requires process-wide Python warning capture")
def test_strict_threaded_grid_search_propagates_contention(component_search):
    search, X, y = component_search

    def fit_threaded():
        with parallel_config(backend="threading"):
            # One dispatched fold is enough to contend with the test thread.
            search.set_params(n_jobs=2, pre_dispatch=1).fit(X, y)

    with ThreadPoolExecutor(max_workers=1) as executor:
        # Release the guard before joining the caller, including on timeout.
        with warning_state_guard():
            caller = executor.submit(fit_threaded)
            with pytest.raises(ConcurrentOperationError):
                caller.result(timeout=15)
