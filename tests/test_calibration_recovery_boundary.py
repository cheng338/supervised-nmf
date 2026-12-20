"""Lifetimes and conservative fallbacks during managed array reuse."""

import gc
import os
from pathlib import Path
from weakref import ref

from joblib import Parallel, parallel_config
import numpy as np
import pytest

from supervised_nmf import _projection_coverage as coverage, _projection_files as files
from tests.test_calibration_array_transport import _workers, _replace_reader
from tests.test_calibration_observed_spa_blocks import _run_one_mapped_projection, fresh_projection_workers
from tests.test_calibration_pool_options import search
from tests.test_calibration_recovery_managed import _benign_reader


def test_recheck_on_every_read(search, monkeypatch):
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _workers(search, "private", 1024) as parallel:
        def project(value):
            return _run_one_mapped_projection(parallel, design, value, True)

        with monkeypatch.context() as changed:
            _benign_reader(changed, "loads")
            assert project(rows) == "incomplete"
        assert project(rows) == "worker_observed"
        workers = parallel._backend._workers
        reducer = coverage._array_transport_reducer(workers._call_queue)
        folder = Path(workers._temp_folder_manager._cached_temp_folders[parallel._id])
        path, = folder.glob("*.pkl")
        resolve = reducer._temp_folder_resolver
        with monkeypatch.context() as changed:
            changed.setattr(reducer, "_temp_folder_resolver", lambda: resolve())
            assert project(rows) == "incomplete"
        calls = []

        def deny(filename, array):
            calls.append(filename)
            raise PermissionError("unavailable")

        with monkeypatch.context() as changed:
            changed.setattr(files, "recognized", deny)
            assert project(rows) == "incomplete"
            ordinary = rows.copy()
            assert project(ordinary) == project(ordinary) == "worker_observed"
        assert [Path(n) for n in calls] == [path]
        assert project(rows) == "worker_observed"
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 2_000_000_000))
        assert project(rows) == "incomplete"
        pointer = ref(rows)
        del rows
        project(ordinary)
        gc.collect()
        assert pointer() is None


@pytest.mark.parametrize("case", ["deleted", "dropped", "header", "late"])
def test_incomplete_registration_or_writer(case, search, tmp_path, monkeypatch):
    from joblib import _memmapping_reducer as mapping
    from joblib._memmapping_reducer import resource_tracker

    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    writes = []
    original = mapping.ArrayMemmapForwardReducer.__call__

    def write(reducer, value):
        writes.append(value)
        return original(reducer, value)

    def restore():
        return mapping.loads

    class Reader:
        def __call__(self, *args):
            raise AssertionError

        def __reduce__(self):
            changed.setattr(mapping.ArrayMemmapForwardReducer, "__call__", write)
            return restore, ()

    with _workers(search, "shared", 1024) as parallel:
        def project():
            return _run_one_mapped_projection(parallel, design, rows, True)

        assert _run_one_mapped_projection(parallel, design, design, True) == "worker_observed"
        with monkeypatch.context() as changed:
            if case == "late":
                changed.setattr(mapping, "loads", Reader())
            elif case == "header":
                _replace_reader(changed, "header", tmp_path)
            else:
                _benign_reader(changed, "loads")
            assert project() == "incomplete"
        workers = parallel._backend._workers
        reducer = coverage._array_transport_reducer(workers._call_queue)
        path, = Path(workers._temp_folder_manager._cached_temp_folders[parallel._id]).glob("*.pkl")
        if case == "deleted":
            path.unlink()
        if case in ("dropped", "header"):
            reducer._temporary_memmaped_filenames.remove(str(path))
        try:
            status = project()
            if case == "header":
                assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 2
            if case == "late":
                assert len(writes) == 1 and writes[0] is rows
            assert status == "incomplete"
        finally:
            # Joblib registered a second ownership reference for this filename.
            if case in ("dropped", "header"):
                resource_tracker.maybe_unlink(str(path), "file")


def test_new_context_with_known_basename(search, monkeypatch):
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _workers(search, "shared", 1024) as first:
        assert _run_one_mapped_projection(first, design, rows, True) == "worker_observed"
        workers = first._backend._workers
    with _workers(search, "shared", 1024) as second:
        assert workers is second._backend._workers
        with monkeypatch.context() as changed:
            _benign_reader(changed, "loads")
            assert _run_one_mapped_projection(second, design, rows, True) == "incomplete"
        assert _run_one_mapped_projection(second, design, rows, True) == "worker_observed"
