"""Warning ownership during sklearn input validation in standalone operations."""

from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event
import warnings

import numpy as np
import pytest
from sklearn.exceptions import DataConversionWarning

from supervised_nmf import BinaryScreening, ConcurrentOperationError
from supervised_nmf._labels import _check_labeled_data
from supervised_nmf.classifier import _record_warnings


pytestmark = pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                                reason="Requires process-wide Python warning capture")


def test_standalone_dense_conversion_owns_its_warning_context():
    X = np.arange(24.).reshape(12, 2)
    screen = BinaryScreening(score_threshold=0).fit(X, np.arange(12) % 2)
    expected = screen.transform(X)
    entered, release = Event(), Event()

    class PausedArray:
        shape = X.shape

        def __array__(self, dtype=None, copy=None):
            # sklearn calls this conversion inside its complex-cast warning filter.
            entered.set()
            assert release.wait(10)
            return np.asarray(X, dtype=dtype)

    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(screen.transform, PausedArray())
        try:
            assert entered.wait(10)
            with pytest.raises(ConcurrentOperationError):
                screen.transform(X)
        finally:
            release.set()
        np.testing.assert_array_equal(first.result(timeout=10), expected)
    np.testing.assert_array_equal(screen.transform(X), expected)


def test_checked_column_target_warns_only_on_admitted_call():
    X = np.arange(12.).reshape(6, 2)
    y = (np.arange(6) % 2).reshape(-1, 1)
    with ThreadPoolExecutor(max_workers=1) as worker, warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ConcurrentOperationError):
            _record_warnings(lambda: worker.submit(_check_labeled_data, X, y).result(timeout=5))
    assert not seen
    with pytest.warns(DataConversionWarning, match="column-vector"):
        _, checked, _ = _check_labeled_data(X, y)
    np.testing.assert_array_equal(checked, y[:, 0])
