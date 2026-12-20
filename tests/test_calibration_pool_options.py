"""Exercise the effective Joblib options after a search attaches its projection pool."""

from contextlib import contextmanager
import os

import joblib
from joblib import Parallel, delayed, effective_n_jobs, executor, parallel_config
from joblib.externals.loky import reusable_executor
from joblib.externals.loky.process_executor import TerminatedWorkerError
import numpy as np
import pytest

from supervised_nmf import _projection_coverage as coverage, _projection_pool as pool
from tests.test_calibration_observed_spa_blocks import fresh_projection_workers
from tests.test_calibration_spa_worker_ownership import _unblock_if_search_uses_shared_workers, _wait_for_pids


@pytest.fixture
def search(fresh_projection_workers, monkeypatch):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    # The last factory arguments can outlive Joblib's previous executor.
    monkeypatch.setattr(executor, "_executor_args", None)
    with pool.calibration_projection_pool(), coverage._projection_warning_coverage(observe_stock=True):
        current = pool._pool.get()
        yield current
        children = tuple(current.workers._processes.values()) if current.workers is not None else ()
    assert all(not child.is_alive() for child in children)


@contextmanager
def _attached(**options):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parallel = Parallel(n_jobs=2, batch_size=1)
        assert pool.attach_projection_pool(parallel)
        try:
            parallel._backend.backend_kwargs.update(options)
            yield parallel
        finally:
            pool.detach_projection_pool(parallel)


def _configured(**options):
    # Configure the real queues without starting a child process.
    with _attached(**options) as parallel, parallel:
        return parallel._backend._workers


@pytest.mark.parametrize("options", [{"initializer": None}, {"initargs": ()}, {"initargs": ("value",)},
                                    {"backward_reducers": {}}, {"extra_option": object()}])
def test_late_options_reach_ordinary_joblib(search, options):
    assert _configured(**options) is reusable_executor._executor
    assert search.workers is None
    assert all(executor._executor_args[key] is value for key, value in options.items())


def test_late_initializer_failure_reaches_caller(search, tmp_path):
    def fail(marker):
        marker.touch()
        raise ValueError("deliberate startup failure")

    marker = tmp_path / "started"
    with _attached() as parallel:
        parallel._backend_kwargs.update(initializer=fail, initargs=(marker,))
        with pytest.raises(TerminatedWorkerError):
            parallel([delayed(abs)(-1)])
    assert marker.exists() and search.workers is None


@pytest.mark.parametrize("custom_first", [False, True], ids=["plain-first", "custom-first"])
def test_late_serializer_applies_only_to_the_requested_call(search, custom_first):
    class Payload:
        def __reduce__(self):
            return str, ("plain",)

    def encode(value):
        return str, ("custom",)

    for custom in (custom_first, not custom_first):
        options = {"forward_reducers": {Payload: encode}} if custom else {}
        with _attached(**options) as parallel, parallel:
            expected = reusable_executor._executor if custom else search.workers
            assert parallel._backend._workers is expected
            assert parallel([delayed(str)(Payload())]) == ["custom" if custom else "plain"]
    assert search.workers is not reusable_executor._executor


def test_reducer_selected_during_manager_setup_expires_when_factory_returns(search, monkeypatch):
    manager = executor.TemporaryResourcesManager
    init = manager.__init__
    original = executor.get_memmapping_reducers
    calls = []

    def alternate(**kwargs):
        calls.append("alternate")
        return original(**kwargs)

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        changed.setattr(executor, "get_memmapping_reducers", alternate)

    with monkeypatch.context() as changed:
        changed.setattr(manager, "__init__", setup)
        first = _configured()
        assert first is search.workers and calls == ["alternate"]
    assert _configured() is not first and first._flags.shutdown
    assert _configured() is search.workers


@pytest.mark.skipif(joblib.__version__ != "1.6.0", reason="Requires the reviewed Joblib reducer factory")
def test_explicit_false_rechecks_the_private_array_reducer(search):
    class Substitute:
        _prewarm = False

    first = _configured()
    assert _configured(prewarm=False) is first
    table = first._call_queue._reducers
    table[np.ndarray] = table[np.memmap] = Substitute()
    second = _configured(prewarm=False)
    assert second is search.workers and second is not first and first._flags.shutdown
    assert coverage._array_transport_reducer(second._call_queue)._prewarm is False


@contextmanager
def _busy_workers(shared, directory):
    directory.mkdir()
    stop = directory.with_suffix(".stop")

    def park():
        pid = os.getpid()
        (directory / str(pid)).touch()
        # Only two jobs exist. The observer releases both on submit or shutdown.
        _wait_for_pids(directory, 3, stop)
        return pid

    try:
        jobs = [shared.submit(park) for _ in range(2)]
        pids = _wait_for_pids(directory, 2, stop)
        assert pids == shared._processes.keys()
        with _unblock_if_search_uses_shared_workers(shared, stop) as events:
            yield events
    finally:
        stop.touch()
    assert {job.result(timeout=60) for job in jobs} == pids


def test_late_startup_can_queue_on_or_replace_busy_application_workers(search, tmp_path, monkeypatch):
    key = "SNMF_TEST_LATE_STARTUP"
    monkeypatch.delenv(key, raising=False)

    def initialize(value):
        os.environ[key] = value

    private = _configured()
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=2) as application:
        shared = application._backend._workers
        with _busy_workers(shared, tmp_path / "empty") as events:
            with _attached(initializer=None, initargs=()) as parallel:
                assert parallel([delayed(os.getenv)(key)]) == [None]
        assert events == ["submit"] and reusable_executor._executor is shared

        with _busy_workers(shared, tmp_path / "custom") as events:
            with _attached(initializer=initialize, initargs=("custom",)) as parallel:
                assert parallel([delayed(os.getenv)(key)]) == ["custom"]
        assert events == ["shutdown"] and shared._flags.shutdown
        assert reusable_executor._executor is not shared
        # Loky forwards this existing application's next submission to the replacement.
        assert application([delayed(os.getenv)(key)]) == ["custom"]
    assert _configured() is private is search.workers
