"""SPA calibration owns its numerical workers without changing an application's pool."""

from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import sys
import time
import warnings

from joblib import Parallel, delayed, effective_n_jobs, parallel_config
from joblib._parallel_backends import LokyBackend
from joblib.externals.loky import ProcessPoolExecutor
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier, _projection_coverage, evaluation
from tests.test_calibration_observed_spa_blocks import calibration_data, fresh_projection_workers, model


def _application_history(directory, prime):
    from sklearn.linear_model import LogisticRegression, _logistic

    # Two tasks wait for distinct workers, so one fast worker cannot supply both observations.
    pid = os.getpid()
    (directory / str(pid)).touch()
    deadline = time.monotonic() + 60
    while len(list(directory.iterdir())) < 2:
        if time.monotonic() > deadline:
            raise RuntimeError("The second application worker did not reach the barrier")
        time.sleep(.025)
    if prime:
        X = np.arange(32, dtype=float).reshape(-1, 1)
        LogisticRegression(max_iter=1).fit(X, X[:, 0] >= 16)
    registry = _logistic.__warningregistry__
    keys = [k for k in registry if type(k) is tuple and k[1] is ConvergenceWarning]
    assert keys and all(registry[key] is True for key in keys)
    return pid, (id(registry), registry["version"], tuple(keys))


def _application_workers(directory, prime, temp_folder=None):
    directory.mkdir()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return dict(Parallel(n_jobs=2, batch_size=1, temp_folder=temp_folder)(
            delayed(_application_history)(directory, prime) for _ in range(2)))


@contextmanager
def _observe_processes():
    """Observe the caller's actual submissions and retain child handles through teardown."""
    started = []
    processes = {}
    initialize = ProcessPoolExecutor.__init__.__code__
    submit = LokyBackend.submit.__code__

    def watch(frame, event, result):
        if event == "call" and frame.f_code is initialize:
            started.append(frame.f_locals["max_workers"])
        elif event == "return" and frame.f_code is submit and result is not None:
            processes.update(frame.f_locals["self"]._workers._processes)

    previous = sys.getprofile()
    try:
        sys.setprofile(watch)
        yield started, processes
    finally:
        sys.setprofile(previous)


def _record_mapping(directory, marker, block, design, rows, *args, **kwargs):
    from supervised_nmf._projection_coverage import _marked_worker_result

    assert type(rows) is np.memmap
    path = Path(rows.filename)
    assert path.is_file()
    (directory / str(os.getpid())).write_text(str(path), encoding="utf-8")
    return _marked_worker_result(marker, block, design, rows, *args, **kwargs)


@pytest.mark.parametrize("explicit_folder", [False, True], ids=["default", "explicit-app-folder"])
def test_prior_application_warnings_do_not_choose_the_calibrated_model(
        explicit_folder, tmp_path, tmp_path_factory, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(1024)
    temp_folder = None
    if explicit_folder:
        # Joblib adds two UUIDs plus process/thread IDs below this directory.
        temp_folder = str(tmp_path_factory.mktemp("m"))
        records = tmp_path / "mapped-blocks"
        records.mkdir()
        # Every 256-row SPA block must cross Joblib's default 1 MiB threshold.
        X = np.tile(X, (1, 171))
        assert X[:256].nbytes > 1024**2
        monkeypatch.setattr(_projection_coverage, "_marked_worker_result", partial(_record_mapping, records))
    grid = {"n_neighbors": [1, 3]}
    settings = dict(cv=2, threads=1, seed=17)
    shared = _application_workers(tmp_path / "prime", prime=True, temp_folder=temp_folder)
    assert len(shared) == 2
    with _observe_processes() as (created, serial_children):
        reference = evaluation.calibration_search(model(1), grid, X, y, **settings)
    assert not created and not serial_children

    with _observe_processes() as (created, private_children):
        result = evaluation.calibration_search(model(2), grid, X, y, **settings)
    if result.report["is_fallback"]:
        details = [("fold", row["index"], fold) for row in result.report["candidates"] for fold in row["folds"]]
        details.extend(("refit", attempt["candidate_index"], attempt) for attempt in result.report["final_fit_attempts"])
        pytest.fail("\n".join([f"Fallback: {result.report['coverage_selection_reason']}"] + [
            f"{phase} candidate {index}: {detail.get('status')} {detail.get('error_type')} {detail.get('error')}"
            for phase, index, detail in details]))
    assert created == [2]  # One compatible pool covers every fold and the final refit.
    assert len(private_children) == 2 and private_children.keys().isdisjoint(shared)
    assert all(not process.is_alive() for process in private_children.values())
    assert _application_workers(tmp_path / "after", prime=False, temp_folder=temp_folder) == shared
    if explicit_folder:
        mappings = list(records.iterdir())
        assert mappings and {int(w.name) for w in mappings} <= private_children.keys()
        for witness in mappings:
            path = Path(witness.read_text(encoding="utf-8"))
            assert path.parent.parent == Path(temp_folder) and not path.parent.exists()

    assert type(result.estimator) is NMFClassifier and result.estimator.projection_workers == 2
    assert result.report["selected_parameters"] == reference.report["selected_parameters"] == {"n_neighbors": 1}
    for candidate, control in zip(result.report["candidates"], reference.report["candidates"], strict=True):
        assert candidate["parameters"] == control["parameters"] and candidate["valid"]
        for fold, expected in zip(candidate["folds"], control["folds"], strict=True):
            assert fold["score"] == expected["score"] == 1.0 and fold["status"] == "valid"
            assert fold["projection_warning_coverage"] == {"training": "worker_observed", "validation": "worker_observed"}
    refit, = result.report["final_fit_attempts"]
    assert refit["status"] == "valid" and refit["projection_warning_coverage"] == {"training": "worker_observed"}
    np.testing.assert_array_equal(result.estimator.predict(X[:32]), reference.estimator.predict(X[:32]))
    np.testing.assert_array_equal(result.estimator.predict_proba(X[:32]), reference.estimator.predict_proba(X[:32]))


def _witness_numerical_block(directory, warned_rank, marker, block, *args, **kwargs):
    # Execute the original worker observer and solver. A deeper SciPy call emits a
    # genuine warning after admission. Its repeat can be suppressed in this worker.
    from importlib import import_module
    from unittest.mock import patch
    from supervised_nmf._projection_coverage import _marked_worker_result

    module = import_module("scipy.optimize._nnls")
    kernel = module._nnls
    rank = args[0].shape[1]
    first = True

    def numerical(*arguments):
        nonlocal first
        if first:
            (directory / str(os.getpid())).touch()
            if rank == warned_rank:
                warnings.warn("owned SPA block warning", ConvergenceWarning)
            first = False
        return kernel(*arguments)

    with patch.object(module, "_nnls", numerical):
        return _marked_worker_result(marker, block, *args, **kwargs)


def test_real_warning_in_search_workers_keeps_scores_provisional(tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    shared = _application_workers(tmp_path / "shared", prime=True)
    X, y = calibration_data(1024)
    for issue_warning in (False, True):
        log = tmp_path / ("warned" if issue_warning else "quiet")
        log.mkdir()
        monkeypatch.setattr(_projection_coverage, "_marked_worker_result",
                            partial(_witness_numerical_block, log, 2 if issue_warning else None))
        result = evaluation.calibration_search(model(2).set_params(projection_solver="scipy"), {},
                                               X, y, cv=2, refit=False, threads=1)
        actual_pids = {int(path.name) for path in log.iterdir()}
        assert actual_pids and actual_pids.isdisjoint(shared) and os.getpid() not in actual_pids
        selected, reason = ((None, "insufficient_cv_warning_coverage") if issue_warning else (0, None))
        assert result.report["selected_candidate_index"] == selected
        assert result.report["coverage_selection_reason"] == reason
        coverage = "incomplete" if issue_warning else "worker_observed"
        status = "provisional_worker_warning_coverage" if issue_warning else "valid"
        for fold in result.report["candidates"][0]["folds"]:
            assert fold["score"] == 1.0 and fold["status"] == status
            assert fold["projection_warning_coverage"] == {"training": coverage, "validation": coverage}
    assert _application_workers(tmp_path / "still-shared", prime=False) == shared


@pytest.mark.parametrize("ranks", [(1, 2), (2, 1)], ids=["warning-first", "warning-last"])
def test_quiet_rank_is_selected_and_refitted_after_another_rank_warns(
        ranks, tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(1024)
    grid = {"n_components": list(ranks)}
    serial = evaluation.calibration_search(model(1).set_params(projection_solver="scipy"),
                                            grid, X, y, cv=2, threads=1)
    expected = {row["parameters"]["n_components"]: [fold["score"] for fold in row["folds"]]
                for row in serial.report["candidates"]}
    monkeypatch.setattr(_projection_coverage, "_marked_worker_result",
                        partial(_witness_numerical_block, tmp_path, 1))
    result = evaluation.calibration_search(model(2).set_params(projection_solver="scipy"),
                                           grid, X, y, cv=2, threads=1)
    assert any(tmp_path.iterdir())
    assert result.report["selected_parameters"] == {"n_components": 2}
    assert result.report["selected_candidate_index"] == ranks.index(2)
    assert result.report["is_fallback"] is False and type(result.estimator) is NMFClassifier
    for row in result.report["candidates"]:
        rank = row["parameters"]["n_components"]
        coverage = "worker_observed" if rank == 2 else "incomplete"
        status = "valid" if rank == 2 else "provisional_worker_warning_coverage"
        assert row["valid"] is (rank == 2)
        assert [fold["score"] for fold in row["folds"]] == expected[rank]
        for fold in row["folds"]:
            assert fold["status"] == status
            assert fold["projection_warning_coverage"] == {"training": coverage, "validation": coverage}
    refit, = result.report["final_fit_attempts"]
    assert refit["candidate_index"] == ranks.index(2) and refit["status"] == "valid"
    assert refit["projection_warning_coverage"] == {"training": "worker_observed"}
    control = model(1).set_params(projection_solver="scipy", n_components=2).fit(X, y)
    np.testing.assert_array_equal(result.estimator.predict(X[:32]), control.predict(X[:32]))
    np.testing.assert_array_equal(result.estimator.predict_proba(X[:32]), control.predict_proba(X[:32]))


@pytest.mark.parametrize("hook", ["base-submit", "reusable-submit", "queue", "detached-queue",
                                  "global-reducer", "reimported-serializer"])
def test_public_calibration_preserves_shared_submission_and_transport(hook, monkeypatch, fresh_projection_workers):
    from importlib import import_module
    from joblib.parallel import BatchedCalls
    from joblib.externals.loky import backend, reusable_executor
    from joblib.externals.loky.backend import reduction

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=2)(delayed(abs)(-i) for i in range(2))
    shared = reusable_executor._executor
    queue = shared._call_queue
    assert queue._thread.is_alive()
    submitted_rows = []

    def alter_projection(batch):
        # All projected rows now coincide. The measured validation accuracy is
        # one half for the balanced fold, while the ordinary clean score is one.
        assert type(batch) is BatchedCalls
        for index, (function, arguments, options) in enumerate(batch.items):
            design, rows, *controls = arguments
            submitted_rows.append(len(rows))
            batch.items[index] = function, (design, np.full_like(rows, .5), *controls), options

    def reduce_batch(batch):
        alter_projection(batch)
        return batch.__reduce__()

    X, y = calibration_data(1024)
    left, right = np.split(np.arange(len(y)), 2)
    splits = [(left, right), (right, left)]
    with monkeypatch.context() as changed:
        if hook in ("base-submit", "reusable-submit"):
            cls = ProcessPoolExecutor if hook == "base-submit" else reusable_executor._ReusablePoolExecutor
            stock = cls.submit

            def submit(executor, batch, *args, **kwargs):
                assert executor is shared
                alter_projection(batch)
                return stock(executor, batch, *args, **kwargs)

            changed.setattr(cls, "submit", submit)
        elif hook in ("queue", "detached-queue"):
            live_table = queue._reducers
            if hook == "detached-queue":
                # The feeder thread retains its original dictionary.
                changed.setattr(queue, "_reducers", live_table.copy())
            changed.setitem(live_table, BatchedCalls, reduce_batch)
        else:
            changed.setitem(reduction._dispatch_table, BatchedCalls, reduce_batch)
            if hook == "reimported-serializer":
                # Both module lookup paths now show fresh stock registrations.
                # The already-running feeder still serializes with its old ones.
                queues = backend.queues
                for module in (queues, reduction):
                    changed.delattr(backend, module.__name__.rsplit(".", 1)[-1])
                    changed.delitem(sys.modules, module.__name__)
                assert import_module(queues.__name__) is not queues
                assert backend.reduction is not reduction and BatchedCalls not in backend.reduction._dispatch_table

        measured = []
        for train, validation in splits:
            estimator = model(2).fit(X[train], y[train])
            labels = estimator.predict(X[validation])
            assert np.unique(labels).size == 1
            measured.append(float(np.mean(labels == y[validation])))
        baseline_batches = sorted(submitted_rows)
        assert baseline_batches and measured == [.5, .5]
        submitted_rows.clear()
        with _observe_processes() as (created, workers):
            result = evaluation.calibration_search(model(2), {}, X, y, folds=splits, refit=False, threads=1)
        assert not created and workers.keys() == shared._processes.keys()
        assert sorted(submitted_rows) == baseline_batches
    assert result.report["selected_candidate_index"] is None
    assert result.report["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
    folds = result.report["candidates"][0]["folds"]
    assert [fold["score"] for fold in folds] == measured
    for fold in folds:
        assert fold["status"] == "provisional_worker_warning_coverage"
        assert fold["projection_warning_coverage"] == {"training": "incomplete", "validation": "incomplete"}


def _wait_for_pids(directory, minimum, stop):
    deadline = time.monotonic() + 60
    while not stop.exists():
        pids = {int(file.name) for file in directory.iterdir()}
        if len(pids) >= minimum:
            return pids
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for {minimum} processes in {directory.name}")
        time.sleep(.025)
    return set()


def _initialize_application_worker():
    os.environ["SNMF_TEST_APPLICATION_INITIALIZER"] = "active"


def _wait_for_calibration(ready, numerical, acknowledged, stop, initialized):
    if initialized:
        assert os.environ.get("SNMF_TEST_APPLICATION_INITIALIZER") == "active"
    pid = os.getpid()
    (ready / str(pid)).touch()
    witnesses = _wait_for_pids(numerical, 1, stop)
    if witnesses:
        (acknowledged / str(pid)).touch()
    return pid, witnesses


def _handshake_after_projection(numerical, acknowledged, stop, marker, block, *args, **kwargs):
    from supervised_nmf._projection_coverage import _marked_worker_result

    # Confirm that a real block finished while the two application jobs were active.
    assert os.environ.get("SNMF_TEST_APPLICATION_INITIALIZER") is None
    result = _marked_worker_result(marker, block, *args, **kwargs)
    (numerical / str(os.getpid())).touch()
    _wait_for_pids(acknowledged, 2, stop)
    return result


@contextmanager
def _unblock_if_search_uses_shared_workers(shared, stop):
    # The faulty path can wait for jobs that are themselves waiting for a
    # projection. Release those jobs as soon as it tries to submit or shut down.
    shutdown = ProcessPoolExecutor.shutdown.__code__
    submit = LokyBackend.submit.__code__
    interference = []

    def watch(frame, event, result):
        if event == "call":
            if (frame.f_code is shutdown and frame.f_locals["self"] is shared
                    or frame.f_code is submit and frame.f_locals["self"]._workers is shared):
                interference.append(frame.f_code.co_name)
                stop.touch()

    previous = sys.getprofile()
    try:
        sys.setprofile(watch)
        yield interference
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize("options", [{"max_nbytes": None}, {"mmap_mode": "c"},
                                    {"initializer": _initialize_application_worker}],
                         ids=["no-memmap-threshold", "copy-on-write-mode", "plain-initializer"])
def test_busy_application_workers_keep_their_own_mapping_settings(
        options, tmp_path, monkeypatch, fresh_projection_workers):
    from joblib.externals.loky import reusable_executor

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    ready, numerical, acknowledged = (tmp_path / label for label in ("ready", "numerical", "ack"))
    for directory in (ready, numerical, acknowledged):
        directory.mkdir()
    stop = tmp_path / "stop"
    monkeypatch.setattr(_projection_coverage, "_marked_worker_result",
                        partial(_handshake_after_projection, numerical, acknowledged, stop))
    X, y = calibration_data(1024)
    with (parallel_config(backend="loky", inner_max_num_threads=1),
          Parallel(n_jobs=2, batch_size=1, return_as="generator", **options) as application):
        jobs = application(delayed(_wait_for_calibration)(ready, numerical, acknowledged, stop,
                                                          "initializer" in options) for _ in range(2))
        try:
            app_pids = _wait_for_pids(ready, 2, stop)
            shared = application._backend._workers
            assert reusable_executor._executor is shared and set(shared._processes) == app_pids
            with _unblock_if_search_uses_shared_workers(shared, stop) as interference:
                result = evaluation.calibration_search(model(2), {}, X, y, cv=2, threads=1)
        finally:
            stop.touch()
            responses = dict(jobs)
        assert not interference
        assert reusable_executor._executor is shared and shared is application._backend._workers
        assert set(shared._processes) == app_pids and all(p.is_alive() for p in shared._processes.values())
        assert list(application(delayed(abs)(-i) for i in (1, 2))) == [1, 2]
    actual = {int(path.name) for path in numerical.iterdir()}
    assert actual and actual.isdisjoint(app_pids) and os.getpid() not in actual
    assert set(responses) == app_pids and all(seen and seen <= actual for seen in responses.values())
    assert result.report["selected_candidate_index"] == 0 and result.report["is_fallback"] is False
    for fold in result.report["candidates"][0]["folds"]:
        assert fold["status"] == "valid" and fold["score"] == 1.0
        assert fold["projection_warning_coverage"] == {"training": "worker_observed", "validation": "worker_observed"}
    attempt, = result.report["final_fit_attempts"]
    assert attempt["status"] == "valid" and attempt["projection_warning_coverage"] == {"training": "worker_observed"}


def test_opaque_cached_mapping_mode_preserves_joblib_comparison_error(monkeypatch, fresh_projection_workers):
    from joblib import executor

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(1024)
    model(2).fit(X, y)
    original = executor._executor_args
    assert original["mmap_mode"] == "r"
    comparisons = []
    message = "application mapping comparison failed"

    class Mode(str):
        def __eq__(self, other):
            comparisons.append(sys._getframe(1).f_code)
            raise LookupError(message)

    # Only Joblib's ordinary factory may perform this comparison. Its
    # exception is visible to a direct fit and is recorded by calibration.
    with monkeypatch.context() as changed:
        changed.setitem(original, "mmap_mode", Mode("r"))
        with pytest.raises(LookupError, match=message):
            model(2).fit(X, y)
        result = evaluation.calibration_search(model(2), {}, X, y, cv=2, refit=False, threads=1)
    factory = executor.MemmappingExecutor.get_memmapping_executor.__func__.__code__
    assert comparisons == [factory] * 3
    assert result.report["selected_candidate_index"] is None
    for fold in result.report["candidates"][0]["folds"]:
        assert fold["status"] == "failed" and fold["error_type"] == "LookupError"
        assert fold["error"] == message
