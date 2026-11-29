"""Conflicting SPA calls must decline before constructing a second native limiter."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from supervised_nmf import FeatureSPA, _projection
from supervised_nmf._concurrency import ConcurrentOperationError, shared_state_guard


def _pool_limits():
    return {pool["filepath"]: pool["num_threads"] for pool in threadpool_info()}


@pytest.mark.parametrize("solver_failure", [False, True])
def test_standalone_transform_rejects_another_model_and_restores_limits(monkeypatch, solver_failure):
    train = np.eye(3)
    query = np.ones((2, 3))
    first = FeatureSPA(3, projection_solver="scipy", projection_native_threads=1).fit(train)
    other = FeatureSPA(3, projection_solver="scipy", projection_native_threads=2).fit(train)
    expected = other.transform(query)
    if solver_failure:
        first.set_params(nnls_max_iter=1)

    entered, release = Event(), Event()
    numeric = _projection.project_nnls
    controller = _projection._native_controller()
    controller_threads = []

    def observe_controller():
        controller_threads.append(get_ident())
        return controller

    def observe_solve(*args, **kwargs):
        if not entered.is_set():
            active_limits = _pool_limits()
            entered.set()
            assert release.wait(10)
            assert _pool_limits() == active_limits
        return numeric(*args, **kwargs)

    monkeypatch.setattr(_projection, "_native_controller", observe_controller)
    monkeypatch.setattr(_projection, "project_nnls", observe_solve)

    def admitted_transform():
        previous_limits = _pool_limits()
        try:
            if solver_failure:
                with pytest.raises(RuntimeError, match="iterations"):
                    first.transform(query)
            else:
                np.testing.assert_array_equal(first.transform(query), expected)
        finally:
            assert _pool_limits() == previous_limits
        return get_ident()

    original_limits = _pool_limits()
    with ThreadPoolExecutor(max_workers=1) as pool:
        admitted = pool.submit(admitted_transform)
        try:
            assert entered.wait(10)
            with pytest.raises(ConcurrentOperationError):
                other.transform(query)
        finally:
            release.set()
        assert controller_threads == [admitted.result(timeout=10)]
    assert _pool_limits() == original_limits
    np.testing.assert_array_equal(other.transform(query), expected)


@pytest.mark.parametrize("path", ["weak", "shared", "parent"])
def test_prepared_qr_rejects_contention_before_constructing_limiter(monkeypatch, path):
    # Exercise every optional limit boundary even on unqualified backends.
    # Only parent admission needs a nonempty native observation to reach it.
    monkeypatch.setattr(_projection, "_qr_native_context", lambda: object())
    monkeypatch.setattr(_projection, "_native_controller",
                        lambda: pytest.fail("The rejected call reached the native controller"))
    design = np.eye(3)
    rows = np.ones((2, 3))
    with ThreadPoolExecutor(max_workers=1) as pool, shared_state_guard():
        if path == "parent":
            future = pool.submit(_projection._qr_parent_payload, design, 1, None, True)
        elif path == "weak":
            future = pool.submit(_projection._project_weak_block, design, rows,
                                 "qr", None, 32, 1, design)
        else:
            future = pool.submit(_projection._project_shared_block, design, rows,
                                 "qr", None, 32, 1, None)
        with pytest.raises(ConcurrentOperationError):
            future.result(timeout=10)
