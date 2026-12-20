"""Warning coverage for subsequent reads within one managed projection context."""

from pickle import PicklingError

from joblib import _memmapping_reducer as mapping
import numpy as np
import pytest

from supervised_nmf import _projection, _projection_coverage as coverage
from tests.test_calibration_array_transport import _pids, _replace_reader, _workers
from tests.test_calibration_observed_spa_blocks import _run_one_mapped_projection, fresh_projection_workers
from tests.test_calibration_pool_options import search


def _benign_reader(changed, name):
    original = getattr(mapping, name)
    reductions = []

    def restore():
        return getattr(mapping, name)

    class Reader:
        def __call__(self, *args):
            return original(*args)

        def __reduce__(self):
            reductions.append(name)
            return restore, ()

    changed.setattr(mapping, name, Reader())
    return reductions


def _job(design, rows):
    return _projection._project_block, (design, rows, "scipy", None, 256, 1), {}


@pytest.mark.parametrize("route", ["private", "shared", "prewarm"])
@pytest.mark.parametrize("name", ["loads", "load_temporary_memmap"])
def test_managed_reader_recovery_preserves_snapshot(route, name, search, monkeypatch):
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    original = rows.copy()
    with _workers(search, route, 1024) as parallel:
        assert _run_one_mapped_projection(parallel, design, design, True) == "worker_observed"
        with coverage._projection_warning_coverage(observe_stock=True) as cumulative:
            with monkeypatch.context() as changed:
                reductions = _benign_reader(changed, name)
                with coverage._projection_warning_coverage(observe_stock=True) as first:
                    coordinates, = coverage._run_projection_jobs(parallel, [_job(design, rows)])
            assert reductions == [name]
            assert first.state == "incomplete"
            np.testing.assert_array_equal(coordinates, original)

            # A new array would pick up all 512 changes. Both hits must read
            # Joblib's original numerical snapshot, even after one clean hit.
            rows += 1
            for _ in range(2):
                with coverage._projection_warning_coverage(observe_stock=True) as later:
                    coordinates, = coverage._run_projection_jobs(parallel, [_job(design, rows)])
                assert later.state == "worker_observed"
                np.testing.assert_array_equal(coordinates, original)
            assert _run_one_mapped_projection(parallel, design, rows.copy(), True) == "worker_observed"
        assert first.state == cumulative.state == "incomplete"


def test_managed_reader_recovery_checks_each_file_and_preserves_aliases(search, monkeypatch, tmp_path):
    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    unknown = rows.copy()
    with _workers(search, "shared", 16) as parallel:
        with monkeypatch.context() as changed:
            reductions = _benign_reader(changed, "load_temporary_memmap")
            assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        assert reductions == ["load_temporary_memmap"]
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
        # A single file used for both arguments must be reconstructed once.
        with monkeypatch.context() as changed:
            _replace_reader(changed, "load_temporary_memmap", tmp_path)
            assert _run_one_mapped_projection(parallel, design, design, True) == "incomplete"
        assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 1
        assert _pids(tmp_path, "read") <= set(parallel._backend._workers._processes)
        assert _run_one_mapped_projection(parallel, design, design, True) == "worker_observed"

        # Write an otherwise ordinary file outside the observation path.
        _run_one_mapped_projection(parallel, design, unknown, False)
        monkeypatch.setattr(parallel, "batch_size", 2)
        for last, expected in ((unknown, "incomplete"), (rows, "worker_observed")):
            blocks = (design, rows, rows, last)
            with coverage._projection_warning_coverage(observe_stock=True) as receipt:
                results = coverage._run_projection_jobs(parallel, [_job(design, a) for a in blocks])
            assert parallel.n_dispatched_batches == 2
            assert receipt.state == expected
            for result, block in zip(results, blocks, strict=True):
                np.testing.assert_array_equal(result, block)


def test_managed_reader_serialization_failure_preserves_error_and_receipt(search, monkeypatch):
    class BrokenReader:
        def __call__(self, *args):
            raise AssertionError("The worker should never receive this reader")

        def __reduce__(self):
            raise ValueError("failed to serialize the file reader")

    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    with _workers(search, "shared", 1024) as parallel:
        with monkeypatch.context() as changed:
            changed.setattr(mapping, "load_temporary_memmap", BrokenReader())
            with coverage._projection_warning_coverage(observe_stock=True) as failed:
                with pytest.raises(PicklingError) as error:
                    coverage._run_projection_jobs(parallel, [_job(design, rows)])
        assert "failed to serialize the file reader" in str(error.value.__cause__)
        assert failed.state == "incomplete"
        # The aborted context remains unverified, even for fresh input.
        assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        assert _run_one_mapped_projection(parallel, design, rows.copy(), True) == "incomplete"
    with _workers(search, "shared", 1024) as parallel:
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
        assert failed.state == "incomplete"


@pytest.mark.parametrize("method", ["reducer_override", "_function_reduce"])
@pytest.mark.parametrize("route", ["private", "prewarm", "shared"])
def test_loader_reconstructed_by_custom_pickler(search, monkeypatch, tmp_path, route, method):
    from joblib.externals.loky.backend import reduction
    from tests.test_calibration_array_transport import _reader_warning

    design = np.eye(2)
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    pickler = reduction.get_loky_pickler()
    original = getattr(pickler, method)

    def restore():
        _reader_warning(tmp_path)
        return mapping.load_temporary_memmap

    def override(self, value):
        if value is mapping.load_temporary_memmap:
            return restore, ()
        return original(self, value)

    with _workers(search, route, 1024) as parallel:
        with monkeypatch.context() as changed:
            _benign_reader(changed, "loads")
            assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
        with monkeypatch.context() as changed:
            changed.setattr(pickler, method, override)
            status = _run_one_mapped_projection(parallel, design, rows, True)
        readers = _pids(tmp_path, "read")
        assert readers and readers <= set(parallel._backend._workers._processes)
        assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
        assert sum(f.stat().st_size for f in tmp_path.glob("read-*")) == 1
        assert status == "incomplete"
