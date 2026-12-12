"""Cold and reused SPA workers must qualify the actual native provider path."""

import os
import sys
from unittest.mock import patch
import warnings

from joblib.externals.loky import ProcessPoolExecutor
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
import threadpoolctl

from supervised_nmf import _projection, _projection_coverage
from supervised_nmf._projection_providers import observable_native_providers


def _project():
    return _projection_coverage._worker_result(
        _projection._QR_STANDARD_BLOCK, np.eye(2), np.array([[1., .25], [.5, 1.]]),
        "scipy", None, 256, 1,
    )


def _check_worker():
    # The version is descriptive. Use the real installed discovery code,
    # including the registry-only branch on the minimum dependency.
    with patch.object(threadpoolctl, "__version__", "3.7.1"):
        _projection._controller = None
        for phase in ("cold", "warm", "stale"):
            if phase == "stale":
                _projection._controller_pid = -1
            coordinates, observed = _project()
            assert observed, phase
            np.testing.assert_array_equal(coordinates, [[1., .25], [.5, 1.]])


def test_metadata_alone_cannot_disqualify_first_projection():
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(_check_worker).result()


@pytest.fixture(scope="module")
def provider_worker():
    # Collecting unrelated tests can register extra providers (e.g. scipy.io).
    # Exercise a real worker without changing the application's registry.
    with ProcessPoolExecutor(max_workers=1) as pool:
        yield pool


def _check_change(change):
    assert observable_native_providers(None, None)
    with pytest.MonkeyPatch.context() as monkeypatch:
        change(monkeypatch)
    assert observable_native_providers(None, None)


def _change_discovery_code(monkeypatch):
    lookup = threadpoolctl.ThreadpoolController._make_controller_from_path
    # A changed function can retain its identity, globals and original registry.
    def alternate(self, filepath):
        return threadpoolctl._ALL_CONTROLLERS, self.other_providers

    monkeypatch.setattr(lookup, "__code__", alternate.__code__)
    assert not observable_native_providers(None, None)


def test_changed_discovery_code_cannot_qualify_even_with_registry_reference(provider_worker):
    provider_worker.submit(_check_change, _change_discovery_code).result()


def _change_limiter(monkeypatch):
    controller = threadpoolctl.ThreadpoolController()
    assert observable_native_providers(controller, os.getpid())
    monkeypatch.setattr(threadpoolctl._ThreadpoolLimiter, "_set_threadpool_limits", lambda self: None)
    assert not observable_native_providers(controller, os.getpid())


def test_changed_limiter_cannot_qualify_warm_inventory(provider_worker):
    provider_worker.submit(_check_change, _change_limiter).result()


def _suppressed_limiter_warning():
    history = {}
    calls = []
    limiter = threadpoolctl._ThreadpoolLimiter
    enter = limiter.__enter__

    def issue():
        warnings.warn_explicit("limiter callback", ConvergenceWarning, "limiter", 1,
                               module="test_limiter", registry=history)

    def wrapped(self):
        calls.append(True)
        issue()
        return enter(self)

    # Load the observer before changing the method, then exercise the real
    # limiter twice. Its private warning history suppresses both deliveries.
    assert observable_native_providers(None, None)
    issue()
    assert history.get(("limiter callback", ConvergenceWarning, 1))
    _projection._controller = None
    with patch.object(limiter, "__enter__", wrapped):
        observations = []
        for _ in range(2):
            values, observed = _project()
            np.testing.assert_array_equal(values, [[1., .25], [.5, 1.]])
            observations.append(observed)
    assert len(calls) == 2
    assert _project()[1]
    return observations


def test_limiter_callback_with_private_warning_history_stays_provisional():
    with ProcessPoolExecutor(max_workers=1) as pool:
        assert pool.submit(_suppressed_limiter_warning).result() == [False, False]


def _deny_limiter_inspection():
    from importlib import reload
    from supervised_nmf import _projection_providers

    target = threadpoolctl.ThreadpoolController.limit
    denied = []

    def audit(event, args):
        if event == "object.__getattr__" and args[0] is target and args[1] == "__code__":
            denied.append(True)
            raise PermissionError("Code inspection denied")

    assert observable_native_providers(None, None)
    sys.addaudithook(audit)
    # Check a previously captured binding and a first import with the same
    # restriction. In both cases the real numerical block still has to run.
    for fresh in (False, True):
        denied.clear()
        if fresh:
            reload(_projection_providers)
        values, observed = _project()
        assert denied and not observed
        np.testing.assert_array_equal(values, [[1., .25], [.5, 1.]])


def test_denied_limiter_inspection_preserves_numerical_execution():
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(_deny_limiter_inspection).result()


def _change_registry(monkeypatch):
    controller = threadpoolctl.ThreadpoolController()
    assert observable_native_providers(None, None)
    assert observable_native_providers(controller, -1)
    assert observable_native_providers(controller, os.getpid())
    monkeypatch.setattr(threadpoolctl, "_ALL_CONTROLLERS", [*threadpoolctl._ALL_CONTROLLERS, object()])
    assert not observable_native_providers(None, None)
    assert not observable_native_providers(controller, -1)
    assert observable_native_providers(controller, os.getpid())


def test_unrecognized_registry_only_matters_when_discovery_can_run(provider_worker):
    provider_worker.submit(_check_change, _change_registry).result()


def _change_cache_presence(monkeypatch):
    if hasattr(threadpoolctl, "_CDLL_CACHE"):
        monkeypatch.delattr(threadpoolctl, "_CDLL_CACHE")
        monkeypatch.setattr(threadpoolctl, "__version__", "3.7.0")
    else:
        monkeypatch.setattr(threadpoolctl, "_CDLL_CACHE", object(), raising=False)
    assert not observable_native_providers(None, None)


def test_missing_or_spurious_cache_cannot_change_discovery_paths(provider_worker):
    provider_worker.submit(_check_change, _change_cache_presence).result()


def _change_cached_discovery(monkeypatch):
    cache = threadpoolctl._CDLL_CACHE
    with monkeypatch.context() as changed:
        changed.setitem(cache._controller_cache, "removed", (object, "path", "prefix"))
        assert not observable_native_providers(None, None)
    assert observable_native_providers(None, None)
    with monkeypatch.context() as changed:
        changed.setitem(cache._controller_cache, "invalid", (None, "", object()))
        assert not observable_native_providers(None, None)
    assert observable_native_providers(None, None)
    with monkeypatch.context() as changed:
        changed.setattr(cache, "_cdll_cache", object())
        assert not observable_native_providers(None, None)
    assert observable_native_providers(None, None)
    monkeypatch.setitem(vars(cache), "create_controller", lambda *args: pytest.fail("called during inspection"))
    assert not observable_native_providers(None, None)


@pytest.mark.skipif(not hasattr(threadpoolctl, "_CDLL_CACHE"), reason="Requires cached discovery")
def test_unregistered_match_and_shadowed_factory_stay_unobservable(provider_worker):
    provider_worker.submit(_check_change, _change_cached_discovery).result()


def _discarded_provider():
    # A provider constructor can repeat a warning from its own registry and
    # still disappear from the resulting inventory at the symbol check.
    history = {}
    calls = []

    def issue():
        warnings.warn_explicit("provider discovery", ConvergenceWarning, "provider", 1,
                               module="test_discovery", registry=history)

    class Discarded(threadpoolctl.LibController):
        user_api = "blas"
        internal_api = "test_discarded"
        filename_prefixes = ((f"python{sys.version_info.major}{sys.version_info.minor}",)
                             if os.name == "nt" else ("libc.so", "libc-", "ld-musl-", "libc.musl-"))
        check_symbols = ("_snmf_nonexistent_test_symbol",)

        def get_version(self):
            calls.append(True)
            issue()
            return "fixture"

        def get_num_threads(self):
            return 1

        def set_num_threads(self, count):
            raise AssertionError("A discarded provider cannot limit numerical threads")

    assert observable_native_providers(None, None)
    threadpoolctl.register(Discarded)
    issue()
    assert history.get(("provider discovery", ConvergenceWarning, 1))
    _projection._controller = None
    values, observed = _project()
    assert calls and not observed
    assert all(type(lib) is not Discarded for lib in _projection._controller.lib_controllers)
    np.testing.assert_array_equal(values, [[1., .25], [.5, 1.]])


@pytest.mark.skipif(sys.platform not in ("linux", "win32"), reason="Requires a known system library prefix")
def test_unobservable_constructor_discarded_after_discovery():
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(_discarded_provider).result()

