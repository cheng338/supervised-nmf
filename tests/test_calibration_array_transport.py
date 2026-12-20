"""Warning coverage when Joblib writes SPA projection inputs to memory or disk."""

from contextlib import contextmanager
import copyreg
from functools import partial
import os
import time
import warnings

from joblib import Parallel, _memmapping_reducer as mapping, effective_n_jobs, parallel_config
from joblib.numpy_pickle import NumpyArrayWrapper
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import evaluation
from tests.test_calibration_observed_spa_blocks import (
    _run_one_mapped_projection, calibration_data, fresh_projection_workers, model,
)
from tests.test_calibration_pool_options import _attached, search


def _reader_warning(directory):
    # Array reconstruction precedes the numerical warning observer.
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.warn_explicit("array input", ConvergenceWarning, "array-input", 1, registry={})
    assert [w.category for w in records] == [ConvergenceWarning]
    with (directory / f"read-{os.getpid()}").open("ab") as log:
        log.write(b"1")


def _read_header(directory, fields):
    _reader_warning(directory)
    return np.dtype(fields) if type(fields) is str else NumpyArrayWrapper(**fields)


def _write_header(directory, header):
    with (directory / f"write-{os.getpid()}").open("ab") as log:
        log.write(b"1")
    if isinstance(header, np.dtype):
        return _read_header, (directory, header.str)
    fields = vars(header).copy()
    # Keep Joblib's normal state step for reading the numerical data.
    return _read_header, (directory, fields), fields


def _pids(directory, phase):
    return {int(f.name.split("-")[1]) for f in directory.glob(phase + "-*")}


def _replace_reader(monkeypatch, name, directory):
    if name == "header":
        monkeypatch.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, directory))
        return
    original = getattr(mapping, name)

    def load(*args, **kwargs):
        _reader_warning(directory)
        return original(*args, **kwargs)

    monkeypatch.setattr(mapping, name, load)


@contextmanager
def _workers(search, route, limit):
    if route == "shared":
        with parallel_config(backend="loky", inner_max_num_threads=1):
            with Parallel(n_jobs=2, max_nbytes=limit) as parallel:
                assert parallel._backend._workers is not search.workers
                yield parallel
    else:
        with _attached(**({"prewarm": False} if route == "prewarm" else {})) as parallel:
            parallel._backend_kwargs["max_nbytes"] = limit
            with parallel:
                assert parallel._backend._workers is search.workers
                yield parallel


@pytest.mark.parametrize("route", ["private", "prewarm", "shared"])
@pytest.mark.parametrize("limit", [16, 1024, 4096, None])
def test_loader_coverage_follows_actual_reads(search, route, limit, tmp_path, monkeypatch):
    # 32-byte design and 4 KiB rows exercise files only, mixed, and inline only.
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _workers(search, route, limit) as parallel:
        # Establish the writer of any cached files before changing readers.
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
        for name, used in (("loads", limit != 16), ("load_temporary_memmap", limit in (16, 1024))):
            directory = tmp_path / name
            directory.mkdir()
            with monkeypatch.context() as changed:
                _replace_reader(changed, name, directory)
                status = _run_one_mapped_projection(parallel, design, rows, True)
            readers = _pids(directory, "read")
            assert bool(readers) == used and readers <= set(parallel._backend._workers._processes)
            assert status == ("incomplete" if used else "worker_observed")
        # A changed reader does not taint the stock file after restoration.
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"


@pytest.mark.parametrize("route", ["prewarm", "private", "shared"])
@pytest.mark.parametrize("name", ["loads", "load_temporary_memmap"])
def test_late_loader_change_keeps_private_values(route, name, search, tmp_path, monkeypatch):
    from supervised_nmf import _projection

    path = tmp_path / "rows.npy"
    np.save(path, np.zeros((256, 4)))
    mapped = np.load(path, mmap_mode="c")
    rows = np.asarray(mapped[:, ::2])
    rows[:] = np.arange(512).reshape(256, 2)
    prepare = _projection._observable_projection_job

    def change_reader(block, args, kwargs, **options):
        prepared = prepare(block, args, kwargs, **options)
        if not options["in_worker"] and args[1] is rows:
            _replace_reader(monkeypatch, name, tmp_path)
        return prepared

    try:
        with _workers(search, route, 1024) as parallel:
            monkeypatch.setattr(_projection, "_observable_projection_job", change_reader)
            status = _run_one_mapped_projection(parallel, np.eye(2), rows, True)
            assert _pids(tmp_path, "read") and os.getpid() not in _pids(tmp_path, "read")
            assert status == "incomplete"
        assert not np.any(np.load(path))
    finally:
        mapped._mmap.close()


@pytest.mark.parametrize("custom_first", [False, True])
def test_file_writer_qualification_follows_file_creation(custom_first, search, monkeypatch):
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    writes = []
    dump = mapping.dump

    def write(*args, **kwargs):
        writes.append(args[0])
        return dump(*args, **kwargs)

    with _workers(search, "prewarm", 1024) as parallel:
        states = []
        for changed in (custom_first, not custom_first, False):
            monkeypatch.setattr(mapping, "dump", write if changed else dump)
            states.append(_run_one_mapped_projection(parallel, design, rows, True))
        assert len(writes) == int(custom_first)
        assert states == ["incomplete" if custom_first else "worker_observed"] * 3
        assert _run_one_mapped_projection(parallel, design, rows.copy(), True) == "worker_observed"


def test_shared_qr_only_array_views_use_the_array_loader(search, tmp_path, monkeypatch):
    from supervised_nmf import _projection, _projection_coverage as coverage

    design = np.eye(32, 2)
    rows = np.eye(32)
    basis = design.tobytes()
    factor = np.eye(2).tobytes()
    # Only the 32-byte triangular factor can use the inline NumPy loader.
    with _workers(search, "private", 64) as parallel:
        _replace_reader(monkeypatch, "loads", tmp_path)
        for buffer in (factor, np.frombuffer(factor, dtype=np.uint8)):
            payload = (design.shape, basis, basis, buffer, "C", ())
            job = (_projection._project_shared_block, (design, rows, "qr", None, 256, 1, payload), {})
            with coverage._projection_warning_coverage(observe_stock=True) as receipt:
                coordinates, = coverage._run_projection_jobs(parallel, [job])
            np.testing.assert_array_equal(coordinates, design)
            assert bool(_pids(tmp_path, "read")) == isinstance(buffer, np.ndarray)
            assert receipt.state == ("worker_observed" if isinstance(buffer, bytes) else "incomplete")


def test_custom_pickling_of_the_loader_itself(tmp_path, search, monkeypatch):
    from joblib.externals.loky.backend import reduction

    def restore():
        _reader_warning(tmp_path)
        return mapping.loads

    def replace(function):
        if function is mapping.loads:
            return restore, ()
        return function.__reduce__()

    with _workers(search, "private", 1024) as parallel:
        design = np.eye(2)
        assert _run_one_mapped_projection(parallel, design, design, True) == "worker_observed"
        monkeypatch.setitem(reduction._dispatch_table, type(mapping.loads), replace)
        status = _run_one_mapped_projection(parallel, design, design, True)
        assert _pids(tmp_path, "read") and os.getpid() not in _pids(tmp_path, "read")
        assert status == "incomplete"


def test_custom_pickling_of_the_loader_by_value(monkeypatch):
    import sys
    from joblib.externals.loky.backend import reduction
    from supervised_nmf import _projection_coverage as coverage

    cloudpickle = sys.modules[reduction._LokyPickler.__base__.__module__]
    assert coverage._standard_file_function(mapping, "load_temporary_memmap")
    monkeypatch.setattr(cloudpickle, "_PICKLE_BY_VALUE_MODULES", {"joblib.numpy_pickle"})
    assert not coverage._standard_file_function(mapping, "load_temporary_memmap")


@pytest.mark.parametrize("route", ["private", "shared"])
def test_cold_reducer_constructor_must_be_verified(route, search, tmp_path, monkeypatch):
    parent = os.getpid()

    class Alternate(mapping.ArrayMemmapForwardReducer):
        def __init__(self, *args, **kwargs):
            if os.getpid() != parent:
                _reader_warning(tmp_path)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mapping, "ArrayMemmapForwardReducer", Alternate)
    with _workers(search, route, None) as parallel:
        small = np.eye(2)
        status = _run_one_mapped_projection(parallel, small, small, True)
        readers = _pids(tmp_path, "read")
        assert readers and readers <= set(parallel._backend._workers._processes)
        assert status == "incomplete"


@pytest.mark.parametrize("hook", ["dumps", "reader_pickle", "callable"])
def test_inline_writer_can_change_the_next_file_header(hook, search, tmp_path, monkeypatch):
    from joblib.externals.loky.backend import reduction

    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    dumps = mapping.dumps

    def write(*args, **kwargs):
        changed.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
        return dumps(*args, **kwargs)

    def restore():
        return mapping.loads

    def reduce_reader(function):
        if function is not mapping.loads:
            return function.__reduce__()
        changed.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
        return restore, ()

    original = mapping.loads

    class Reader:
        def __reduce__(self):
            return reduce_reader(self)

        def __call__(self, *args):
            return original(*args)

    with _workers(search, "private", 1024) as parallel:
        assert _run_one_mapped_projection(parallel, design, design, True) == "worker_observed"
        with monkeypatch.context() as changed:
            if hook == "dumps":
                changed.setattr(mapping, "dumps", write)
            elif hook == "callable":
                changed.setattr(mapping, "loads", Reader())
            else:
                changed.setitem(reduction._dispatch_table, type(mapping.loads), reduce_reader)
            assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        status = _run_one_mapped_projection(parallel, design, rows, True)
        assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 2
        assert sum(f.stat().st_size for f in tmp_path.glob("write-*")) == 1
        assert status == "incomplete"
        assert _run_one_mapped_projection(parallel, design, rows.copy(), True) == "worker_observed"


@pytest.mark.parametrize("route", ["private", "shared"])
@pytest.mark.parametrize("option", ["_mmap_mode", "_unlink_on_gc_collect"])
def test_startup_serializes_reducer_options_even_without_files(option, route, search, tmp_path, monkeypatch):
    from supervised_nmf import _projection_coverage as coverage

    with _workers(search, route, None) as parallel:
        reducer = coverage._array_transport_reducer(parallel._backend._workers._call_queue)
        original = getattr(reducer, option)

        def restore():
            _reader_warning(tmp_path)
            return original

        class Setting:
            def __reduce__(self):
                # The feeder sees an ordinary value after the first spawn.
                setattr(reducer, option, original)
                return restore, ()

        monkeypatch.setattr(reducer, option, Setting())
        small = np.eye(2)
        status = _run_one_mapped_projection(parallel, small, small, True)
        # The first child may still be importing when another finishes the job.
        until = time.monotonic() + 10
        while not _pids(tmp_path, "read") and time.monotonic() < until:
            time.sleep(0.02)
        assert _pids(tmp_path, "read") and os.getpid() not in _pids(tmp_path, "read")
        assert status == "incomplete"
        assert _run_one_mapped_projection(parallel, small, small, True) == "worker_observed"


@pytest.mark.parametrize("route", ["private", "shared"])
def test_loader_arguments_are_observed_before_reconstruction(route, search, tmp_path, monkeypatch):
    from supervised_nmf import _projection_coverage as coverage

    def restore():
        _reader_warning(tmp_path)
        return "r"

    class Mode(str):
        def __reduce__(self):
            return restore, ()

    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _workers(search, route, 1024) as parallel:
        reducer = coverage._array_transport_reducer(parallel._backend._workers._call_queue)
        # Finish startup before testing the reconstruction tuple of a file.
        small = np.eye(2)
        assert _run_one_mapped_projection(parallel, small, small, True) == "worker_observed"
        monkeypatch.setattr(reducer, "_mmap_mode", Mode("r"))
        status = _run_one_mapped_projection(parallel, small, rows, True)
        assert _pids(tmp_path, "read") and os.getpid() not in _pids(tmp_path, "read")
        assert status == "incomplete"
        monkeypatch.setattr(reducer, "_mmap_mode", "c")
        # Restoration cannot prove what was written in the earlier batch.
        assert _run_one_mapped_projection(parallel, small, rows, True) == "incomplete"
        assert _run_one_mapped_projection(parallel, small, rows.copy(), True) == "worker_observed"


@pytest.mark.parametrize("route", ["private", "prewarm", "shared"])
@pytest.mark.parametrize("limit", [1024, 4096, 4097, None])
def test_array_read_coverage_follows_the_actual_file_transfer(search, route, limit, tmp_path, monkeypatch):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    assert rows.nbytes == 4096
    monkeypatch.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
    with _workers(search, route, limit) as parallel:
        status = _run_one_mapped_projection(parallel, np.eye(2), rows, True)
        children = set(parallel._backend._workers._processes)
    readers, writers = _pids(tmp_path, "read"), _pids(tmp_path, "write")
    if limit == 1024:
        assert readers and readers <= children and writers == {os.getpid()}
        assert status == "incomplete"
    else:
        assert not readers and not writers
        assert status == "worker_observed"


@pytest.mark.parametrize("reader", ["header", "loads", "load_temporary_memmap"])
@pytest.mark.parametrize("size", [512, 1024])
def test_array_read_warning_keeps_parallel_candidate_provisional(
        reader, size, tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    x, y = calibration_data(size)
    x = np.pad(x, ((0, 0), (0, 510)))
    assert x[:256].nbytes > 1024**2
    _replace_reader(monkeypatch, reader, tmp_path)
    result = evaluation.calibration_search(model(2), {"projection_workers": [2, 1]}, x, y,
                                           cv=2, threads=1, seed=17)
    report = result.report
    readers = _pids(tmp_path, "read")
    assert readers and os.getpid() not in readers
    assert _pids(tmp_path, "write") == ({os.getpid()} if reader == "header" else set())
    parallel, serial = report["candidates"]
    for candidate in (parallel, serial):
        assert [fold["score"] for fold in candidate["folds"]] == [1., 1.]
    assert serial["valid"] and not report["is_fallback"]
    attempts = report["final_fit_attempts"]
    if size == 512:
        # CV ran inline. Only the first refit used the temporary array format.
        assert parallel["valid"]
        assert [a["status"] for a in attempts] == ["provisional_worker_warning_coverage", "valid"]
        assert attempts[0]["projection_warning_coverage"]["training"] == "incomplete"
    else:
        assert not parallel["valid"]
        assert all(f["status"] == "provisional_worker_warning_coverage" for f in parallel["folds"])
        assert [a["status"] for a in attempts] == ["valid"]
    assert report["coverage_selection_reason"] is None
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.0}
    assert report["selected_candidate_index"] == 1
    assert result.estimator.projection_workers == 1


@pytest.mark.parametrize("custom_first", [False, True])
def test_same_input_in_managed_context(search, tmp_path, monkeypatch, custom_first):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    design = np.eye(2)
    with _attached() as parallel:
        parallel._backend_kwargs["max_nbytes"] = 1024
        with parallel:
            with monkeypatch.context() as changed:
                if custom_first:
                    changed.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
                first = _run_one_mapped_projection(parallel, design, rows, True)
            before = sum(f.stat().st_size for f in tmp_path.glob("read-*"))
            second = _run_one_mapped_projection(parallel, design, rows, True)
            after = sum(f.stat().st_size for f in tmp_path.glob("read-*")) - before
            fresh = _run_one_mapped_projection(parallel, design, rows.copy(), True)
            writes = sum(f.stat().st_size for f in tmp_path.glob("write-*"))
            assert writes == before == after == int(custom_first)
            assert first == second == ("incomplete" if custom_first else "worker_observed")
            assert fresh == "worker_observed"


@pytest.mark.parametrize("transfer", ["existing", "stock", "custom"])
def test_header_cache_follows_file_lifetime(search, tmp_path, monkeypatch, transfer):
    from pathlib import Path

    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    design = np.eye(2)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parallel = Parallel(n_jobs=2, max_nbytes=1024)
        with parallel:
            assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
            workers = parallel._backend._workers
            folders = workers._temp_folder_manager._cached_temp_folders
            path, = Path(folders[parallel._id]).glob("*.pkl")
            if transfer == "existing":
                monkeypatch.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
                status = _run_one_mapped_projection(parallel, design, rows, True)
                assert not _pids(tmp_path, "write") and not _pids(tmp_path, "read")
                assert status == "worker_observed"
                return
        assert not path.exists()
        with parallel:
            assert parallel._backend._workers is workers
            if transfer == "stock":
                assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
                return
            # Hold an outstanding reader's reference through the second read.
            # Joblib releases the folder's last reference on context exit.
            from joblib._memmapping_reducer import resource_tracker
            resource_tracker.register(str(path), "file")
            with monkeypatch.context() as changed:
                changed.setitem(copyreg.dispatch_table, NumpyArrayWrapper, partial(_write_header, tmp_path))
                assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
            assert path.is_file()
            assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 1
            status = _run_one_mapped_projection(parallel, design, rows, True)
            assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 2
            assert sum(f.stat().st_size for f in tmp_path.glob("write-*")) == 1
            assert status == "incomplete"


@pytest.mark.parametrize("table", ["class", "dtype", "original", "late"])
def test_custom_header_preserves_private_mapped_values(table, tmp_path, search, monkeypatch):
    from joblib.numpy_pickle import NumpyPickler
    from supervised_nmf import _projection

    path = tmp_path / "input.npy"
    np.save(path, np.zeros((256, 2)))
    mapped = np.load(path, mmap_mode="c")
    mapped[:] = np.arange(512).reshape(256, 2)
    rows = np.asarray(mapped)
    writer = partial(_write_header, tmp_path)
    try:
        with _attached(prewarm=False) as parallel:
            parallel._backend_kwargs["max_nbytes"] = 1024
            with parallel:
                if table in ("class", "dtype"):
                    target = NumpyArrayWrapper if table == "class" else type(rows.dtype)
                    monkeypatch.setattr(NumpyPickler, "dispatch_table", {target: writer}, raising=False)
                elif table == "original":
                    monkeypatch.setitem(copyreg.dispatch_table, NumpyArrayWrapper, writer)
                    monkeypatch.setattr(copyreg, "dispatch_table", {})
                else:
                    prepare = _projection._observable_projection_job

                    def register(*args, **kwargs):
                        values = prepare(*args, **kwargs)
                        if not kwargs["in_worker"] and args[1][1] is rows:
                            monkeypatch.setitem(copyreg.dispatch_table, NumpyArrayWrapper, writer)
                        return values

                    monkeypatch.setattr(_projection, "_observable_projection_job", register)
                status = _run_one_mapped_projection(parallel, np.eye(2), rows, True)
                assert _pids(tmp_path, "write") == {os.getpid()}
                assert _pids(tmp_path, "read") and os.getpid() not in _pids(tmp_path, "read")
                assert status == "incomplete"
        assert not np.any(np.load(path))
    finally:
        mapped._mmap.close()


def test_unused_loky_header_hook_and_disabled_mapping(search, tmp_path, monkeypatch):
    from joblib.externals.loky.backend import reduction
    from joblib.numpy_pickle import NumpyPickler

    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    writer = partial(_write_header, tmp_path)
    monkeypatch.setitem(reduction._dispatch_table, NumpyArrayWrapper, writer)
    monkeypatch.setattr(NumpyPickler, "dispatch_table", {type(np.dtype(np.uint8)): writer}, raising=False)
    with _attached(prewarm=False) as parallel:
        parallel._backend_kwargs["max_nbytes"] = 1024
        with parallel:
            assert _run_one_mapped_projection(parallel, np.eye(2), rows, True) == "worker_observed"
    with _attached(prewarm=False) as parallel:
        parameters = parallel._backend_kwargs
        parameters["max_nbytes"] = None
        with parallel:
            assert _run_one_mapped_projection(parallel, np.eye(2), rows, True) == "worker_observed"
            parameters["max_nbytes"] = 1024
            assert _run_one_mapped_projection(parallel, np.eye(2), rows, True) == "incomplete"
            del parameters["max_nbytes"]
            assert _run_one_mapped_projection(parallel, np.eye(2), rows, True) == "incomplete"
    assert not _pids(tmp_path, "write")


@pytest.mark.parametrize("reader", ["header", "loads", "load_temporary_memmap"])
@pytest.mark.parametrize("size, refit", [(512, True), (1024, False), (1024, True)])
def test_lone_array_warning_reports_coverage_reason(
        reader, size, refit, tmp_path, monkeypatch, fresh_projection_workers):
    from contextlib import nullcontext
    import json
    from supervised_nmf._calibration_report import _check_calibration_coverage_checkpoint

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    x, y = calibration_data(size)
    x = np.pad(x, ((0, 0), (0, 510)))
    _replace_reader(monkeypatch, reader, tmp_path)
    path = tmp_path / "result.json"
    with pytest.warns(evaluation.CalibrationFallbackWarning) if refit else nullcontext():
        result = evaluation.calibration_search(model(2), {}, x, y, cv=2, threads=1,
                                               seed=17, refit=refit, checkpoint_path=path)
    report = result.report
    assert report["selected_candidate_index"] is None
    assert report["is_fallback"] is refit
    assert report["provisional_score_leader"] == {"index": 0, "mean_score": 1.0}
    phase = "refit" if size == 512 else "cv"
    assert report["coverage_selection_reason"] == f"insufficient_{phase}_warning_coverage"
    saved = json.loads(path.read_bytes())
    _check_calibration_coverage_checkpoint(saved)
    assert saved["coverage_selection_reason"] == report["coverage_selection_reason"]
