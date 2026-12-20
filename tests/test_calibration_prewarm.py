"""Only verified, search-owned prewarm=False batches can qualify SPA observations."""

from functools import partial
import os
import sys
from threading import get_ident

import joblib
from joblib import Parallel, delayed, effective_n_jobs, executor, parallel_config
from joblib._parallel_backends import LokyBackend
from joblib.externals.loky import reusable_executor
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import _projection, _projection_coverage as coverage, _projection_pool as pool, evaluation
from tests.test_calibration_observed_spa_blocks import (
    _one_mapped_projection, _run_one_mapped_projection, calibration_data, fresh_projection_workers, model,
)
from tests.test_calibration_pool_options import _attached, search
from tests.test_calibration_spa_worker_ownership import (
    _observe_processes, _record_mapping, _wait_for_pids, _witness_numerical_block,
)


pytestmark = pytest.mark.skipif(joblib.__version__ != "1.6.0", reason="Requires the reviewed Joblib reducer factory")


def _history(directory, prime):
    from sklearn.linear_model import LogisticRegression, _logistic

    pid = os.getpid()
    (directory / str(pid)).touch()
    _wait_for_pids(directory, 2, directory.with_suffix(".stop"))
    if prime:
        x = np.arange(32, dtype=float).reshape(-1, 1)
        LogisticRegression(max_iter=1).fit(x, x[:, 0] >= 16)
    registry = getattr(_logistic, "__warningregistry__", {})
    keys = tuple(k for k in registry if type(k) is tuple and k[1] is ConvergenceWarning)
    return pid, (id(registry), registry["version"], keys) if keys else None


def _application(directory, options, prime=False):
    directory.mkdir()
    with parallel_config(backend="loky", inner_max_num_threads=1, **options):
        return dict(Parallel(n_jobs=2, batch_size=1)(delayed(_history)(directory, prime) for _ in range(2)))


@pytest.mark.parametrize("prime", [False, True], ids=["clean", "prior-warning"])
@pytest.mark.parametrize("mixed", [False, True], ids=["prewarm", "prewarm-and-idle"])
def test_late_false_preserves_eligible_spa_tie_and_refit(
        prime, mixed, tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    options = {"prewarm": False}
    if mixed:
        options["idle_worker_timeout"] = 300
    shared = _application(tmp_path / "before", options, prime)
    assert len(shared) == 2 and all((history is not None) == prime for history in shared.values())
    original = LokyBackend.effective_n_jobs
    insertions = []

    def configure(self, n_jobs):
        count = original(self, n_jobs)
        if sys._getframe(1).f_code is LokyBackend.configure.__code__:
            # Only the first training projection changes, after the private pool was attached.
            monkeypatch.setattr(LokyBackend, "effective_n_jobs", original)
            insertions.append(pool._pool.get().backend is self)
            self.backend_kwargs.update(options)
        return count

    x, y = calibration_data(1024)
    monkeypatch.setattr(LokyBackend, "effective_n_jobs", configure)
    with _observe_processes() as (created, children):
        result = evaluation.calibration_search(model(2), {"n_neighbors": [1, 3]}, x, y,
                                               cv=2, threads=1, seed=17, refit=True)
    assert insertions == [True] and created == [2]
    assert len(children) == 2 and children.keys().isdisjoint(shared)
    assert all(not process.is_alive() for process in children.values())
    assert _application(tmp_path / "after", options) == shared
    report = result.report
    assert not report["is_fallback"] and report["coverage_selection_reason"] is None
    assert report["selected_parameters"] == {"n_neighbors": 1} and report["selected_candidate_index"] == 0
    assert len(report["candidates"]) == 2
    for candidate in report["candidates"]:
        assert candidate["valid"] and len(candidate["folds"]) == 2
        for fold in candidate["folds"]:
            assert fold["status"] == "valid" and fold["score"] == 1.0
            assert fold["projection_warning_coverage"] == {
                "training": "worker_observed", "validation": "worker_observed"}
    refit, = report["final_fit_attempts"]
    assert refit["candidate_index"] == 0 and refit["status"] == "valid"
    assert refit["projection_warning_coverage"] == {"training": "worker_observed"}
    assert result.estimator.training_projection_worker_warning_coverage_ == "worker_observed"
    np.testing.assert_array_equal(result.estimator.predict(x[:32]), y[:32])
    np.testing.assert_array_equal(result.estimator.predict_proba(x[:32]), np.eye(2)[y[:32]])


def test_prewarm_observation_requires_exact_false_and_private_ownership(search, tmp_path, monkeypatch):
    design, rows = _one_mapped_projection(tmp_path)
    log = tmp_path / "mapped"
    log.mkdir()
    with _attached(prewarm=False) as parallel:
        # Force the prepared 4 KiB array through the private memmapping reducer.
        parallel._backend_kwargs["max_nbytes"] = 1024
        with parallel:
            assert parallel._backend._workers is search.workers
            with monkeypatch.context() as changed:
                changed.setattr(coverage, "_marked_worker_result", partial(_record_mapping, log))
                assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
            pids = {int(path.name) for path in log.iterdir()}
            assert pids and pids <= search.workers._processes.keys()
            # A private queue already known to use False cannot vouch for a changed request.
            for value in (0, None, np.bool_(False), True, "auto"):
                assert not pool._stock_executor_factory({"timeout": 300, "prewarm": value})
                with monkeypatch.context() as changed:
                    changed.setitem(parallel._backend.backend_kwargs, "prewarm", value)
                    assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
    with parallel_config(backend="loky", inner_max_num_threads=1, prewarm=False), Parallel(n_jobs=2) as ordinary:
        assert ordinary._backend._workers is reusable_executor._executor is not search.workers
        assert _run_one_mapped_projection(ordinary, design, rows, True) == "incomplete"


@pytest.mark.parametrize("source", ["backend", "parallel", "both"])
def test_prewarm_requires_the_options_bound_to_the_private_queue(source, search, tmp_path, monkeypatch):
    design, rows = _one_mapped_projection(tmp_path)
    with _attached() as parallel:
        backend = parallel._backend.backend_kwargs
        parameters = parallel._backend_kwargs
        if source != "parallel":
            backend["prewarm"] = False
        if source != "backend":
            parameters["prewarm"] = False
        with parallel:
            assert parallel._backend._workers is search.workers
            assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
            for options in (backend, parameters):
                if source == "parallel" and options is parameters:
                    continue  # The established Parallel-only route has no backend option to qualify.
                with monkeypatch.context() as change:
                    if "prewarm" in options:
                        change.delitem(options, "prewarm")
                    else:
                        change.setitem(options, "prewarm", False)
                    assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
            assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
    with _attached() as plain, plain:
        assert plain._backend._workers is search.workers
        assert _run_one_mapped_projection(plain, design, rows, True) == "worker_observed"
        plain._backend.backend_kwargs["prewarm"] = False
        assert _run_one_mapped_projection(plain, design, rows, True) == "incomplete"


def test_prewarm_rejects_rebound_array_reducer_class(search, tmp_path, monkeypatch):
    from joblib import _memmapping_reducer as mapping

    design, rows = _one_mapped_projection(tmp_path)
    original = mapping.ArrayMemmapForwardReducer

    class Alternate(original):
        def __getattribute__(self, name):
            if name == "_prewarm":
                return True
            return super().__getattribute__(name)

    monkeypatch.setattr(mapping, "ArrayMemmapForwardReducer", Alternate)
    with _attached(prewarm=False) as parallel, parallel:
        assert parallel._backend._workers is search.workers
        reducer = coverage._array_transport_reducer(search.workers._call_queue)
        assert type(reducer) is Alternate and vars(reducer)["_prewarm"] is False and reducer._prewarm is True
        assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"


def test_prewarm_refuses_changed_reducer_defaults(search, tmp_path, monkeypatch):
    design, rows = _one_mapped_projection(tmp_path)
    with _attached(prewarm=False) as parallel, parallel:
        factory = executor.get_memmapping_reducers
        with monkeypatch.context() as change:
            change.setattr(factory, "__defaults__", (*factory.__defaults__[:-2], True, True))
            assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"


def test_prewarm_private_worker_warning_stays_incomplete(search, tmp_path, monkeypatch):
    design, rows = _one_mapped_projection(tmp_path)
    log = tmp_path / "worker"
    log.mkdir()
    monkeypatch.setattr(coverage, "_marked_worker_result", partial(_witness_numerical_block, log, 2))
    with _attached(prewarm=False) as parallel, parallel:
        assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        pids = {int(path.name) for path in log.iterdir()}
        assert pids and pids <= search.workers._processes.keys() and os.getpid() not in pids


def test_prewarm_rechecks_factory_used_to_build_the_actual_queue(search, tmp_path, monkeypatch):
    design, rows = _one_mapped_projection(tmp_path)
    manager = executor.TemporaryResourcesManager
    initialize = manager.__init__
    original = executor.get_memmapping_reducers
    called = []

    def alternate(**options):
        called.append(options["prewarm"] is False)
        # Restore the binding before dispatch. The new queue still came from this factory.
        monkeypatch.setattr(executor, "get_memmapping_reducers", original)
        return original(**options)

    def setup(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        monkeypatch.setattr(executor, "get_memmapping_reducers", alternate)

    monkeypatch.setattr(manager, "__init__", setup)
    with _attached(prewarm=False) as parallel, parallel:
        assert called == [True] and parallel._backend._workers is search.workers
        assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"


@pytest.mark.parametrize("change", ["reducer", "queue"])
def test_prewarm_rechecks_transport_after_feeder_preparation(change, search, tmp_path, monkeypatch):
    # Ordinary transport reopens the file. A verified projection sends the caller's private values.
    path = tmp_path / "private.npy"
    np.save(path, np.zeros((4, 2)))
    mapping = np.load(path, mmap_mode="c")
    mapping[:] = np.tile(np.eye(2), (2, 1))
    rows = np.asarray(mapping)
    job = (_projection._project_block, (np.eye(2), rows, "scipy", None, 256, 1), {})
    prepare = _projection._observable_projection_job
    changes = []

    def mutate(block, args, kwargs, **options):
        prepared = prepare(block, args, kwargs, **options)
        if not options["in_worker"] and args[1] is rows:
            changes.append((get_ident(), prepared[1] is not rows))
            if change == "reducer":
                changed.setattr(reducer, "_prewarm", True)
            else:
                # The manager and feeder still have the original queue for this single job.
                changed.setattr(workers, "_call_queue", None)
        return prepared

    try:
        with _attached(prewarm=False) as parallel, parallel:
            workers = search.workers
            queue = workers._call_queue
            reducer = coverage._array_transport_reducer(queue)
            with monkeypatch.context() as changed, coverage._projection_warning_coverage(observe_stock=True) as scope:
                changed.setattr(_projection, "_observable_projection_job", mutate)
                actual, = coverage._run_projection_jobs(parallel, [job])
            assert changes == [(queue._thread.ident, True)] and scope.state == "incomplete"
            np.testing.assert_array_equal(actual, np.zeros_like(rows))
            assert _run_one_mapped_projection(parallel, job[1][0], rows, True) == "worker_observed"
    finally:
        mapping._mmap.close()


def test_parallel_only_prewarm_preserves_shared_mapped_values(fresh_projection_workers, tmp_path):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    path = tmp_path / "private.npy"
    np.save(path, np.zeros((4, 2)))
    mapping = np.load(path, mmap_mode="c")
    try:
        mapping[:] = np.tile(np.eye(2), (2, 1))
        with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=2, prewarm=False) as ordinary:
            assert ordinary._backend._workers is reusable_executor._executor
            assert _run_one_mapped_projection(ordinary, np.eye(2), np.asarray(mapping), True) == "worker_observed"
    finally:
        mapping._mmap.close()


def test_prewarm_refuses_worker_reconstruction_before_observation(search, tmp_path):
    import warnings

    marker = tmp_path / "executed"

    def reconstruct():
        marker.write_text(str(os.getpid()), encoding="utf-8")
        warnings.warn_explicit("during memmap reconstruction", ConvergenceWarning, "mapping.py", 1, registry={})
        return "r"

    class Mode(str):
        def __reduce__(self):
            return reconstruct, ()

    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _attached(prewarm=False) as parallel:
        parallel._backend_kwargs.update(max_nbytes=1024, mmap_mode=Mode("r"))
        with parallel:
            assert parallel._backend._workers is search.workers
            status = _run_one_mapped_projection(parallel, np.eye(2), rows, True)
            assert int(marker.read_text(encoding="utf-8")) in search.workers._processes
            assert status == "incomplete"



@pytest.mark.parametrize("options", [{"max_nbytes": None}, {"mmap_mode": "c"}])
def test_parallel_only_prewarm_preserves_private_mapped_values(options, search, tmp_path):
    path = tmp_path / "private.npy"
    np.save(path, np.zeros((4, 2)))
    mapping = np.load(path, mmap_mode="c")
    try:
        mapping[:] = np.tile(np.eye(2), (2, 1))
        with _attached() as parallel:
            parallel._backend_kwargs.update(prewarm=False, **options)
            with parallel:
                assert parallel._backend._workers is search.workers
                assert _run_one_mapped_projection(parallel, np.eye(2), np.asarray(mapping), True) == "worker_observed"
    finally:
        mapping._mmap.close()


@pytest.mark.parametrize("name", ["loads", "load_temporary_memmap"])
def test_prewarm_refuses_unverified_array_loaders(name, search, tmp_path, monkeypatch):
    import warnings
    from joblib import _memmapping_reducer as mapping

    original = getattr(mapping, name)
    marker = tmp_path / "called"

    def load(*args, **kwargs):
        marker.write_text(str(os.getpid()), encoding="utf-8")
        warnings.warn_explicit("worker array load", ConvergenceWarning, "loader.py", 1, registry={})
        return original(*args, **kwargs)

    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _attached(prewarm=False) as parallel:
        parallel._backend_kwargs["max_nbytes"] = 1024
        with parallel:
            assert parallel._backend._workers is search.workers
            monkeypatch.setattr(mapping, name, load)
            status = _run_one_mapped_projection(parallel, np.eye(2), rows, True)
            assert int(marker.read_text(encoding="utf-8")) in search.workers._processes
            assert status == "incomplete"


@pytest.mark.parametrize("custom_first", [True, False])
def test_prewarm_checks_both_requested_and_active_mapping_modes(custom_first, search, tmp_path):
    class Mode(str):
        pass

    design, rows = _one_mapped_projection(tmp_path)
    for custom in (custom_first, not custom_first, False):
        with _attached(prewarm=False) as parallel:
            parallel._backend_kwargs["mmap_mode"] = Mode("r") if custom else "r"
            with parallel:
                assert parallel._backend._workers is search.workers
                actual = coverage._array_transport_reducer(search.workers._call_queue)
                expected = "incomplete" if custom or type(actual._mmap_mode) is Mode else "worker_observed"
                assert _run_one_mapped_projection(parallel, design, rows, True) == expected
