"""Managed recovery must preserve the snapshot of each prepared value."""

import warnings

import numpy as np
import pytest

from supervised_nmf import _projection, _projection_coverage as coverage, _projection_files as files
from tests.test_calibration_array_transport import _workers
from tests.test_calibration_observed_spa_blocks import _run_one_mapped_projection, fresh_projection_workers
from tests.test_calibration_pool_options import search
from tests.test_calibration_recovery_managed import _benign_reader


def _project(parallel, job, expected):
    with coverage._projection_warning_coverage(observe_stock=True) as receipt:
        coordinates, = coverage._run_projection_jobs(parallel, [job])
    np.testing.assert_array_equal(coordinates, expected)
    return receipt.state


@pytest.mark.parametrize("route", ["private", "shared", "prewarm"])
def test_reusable_design_survives_temporary_private_rows(route, tmp_path, search, monkeypatch):
    path = tmp_path / "private.npy"
    np.save(path, np.zeros((256, 4)))
    mapped = np.load(path, mmap_mode="c")
    rows = np.asarray(mapped[:, ::2])
    rows[:] = np.arange(512).reshape(256, 2)
    design = np.eye(2)
    try:
        with _workers(search, route, 16) as parallel:
            with monkeypatch.context() as changed:
                _benign_reader(changed, "load_temporary_memmap")
                assert _run_one_mapped_projection(parallel, design, rows, True) == "incomplete"
            # The prepared row copy can already have expired. Each new block
            # must transmit current private values and reuse the same design.
            for _ in range(2):
                rows += 1
                assert _run_one_mapped_projection(parallel, design, rows, True) == "worker_observed"
        assert not np.any(np.load(path))
    finally:
        mapped._mmap.close()


def test_reusable_qr_byte_views_preserve_aliases(search, monkeypatch):
    design = np.eye(32, 2)
    rows = np.eye(32)
    basis = np.frombuffer(design.tobytes(), dtype=np.uint8)
    factor = np.frombuffer(np.eye(2).tobytes(), dtype=np.uint8)
    # The basis is already orthonormal, so it can serve as Q as well.
    context = _projection._qr_context()
    payload = (design.shape, basis, basis, factor, "C", () if context is None else context[2])
    job = (_projection._project_shared_block, (design, rows, "qr", None, 256, 1, payload), {})
    seen = []
    recognize = files.recognized

    def record(path, array):
        seen.append(id(array))
        return recognize(path, array)

    with _workers(search, "private", 16) as parallel:
        with monkeypatch.context() as changed:
            _benign_reader(changed, "load_temporary_memmap")
            assert _project(parallel, job, design) == "incomplete"
        monkeypatch.setattr(files, "recognized", record)
        assert _project(parallel, job, design) == "worker_observed"
        assert sorted(seen) == sorted(map(id, (design, rows, basis, factor)))


@pytest.mark.parametrize("order", ["C", "F"])
def test_managed_order_change_keeps_original_coordinates(order, search, monkeypatch):
    design = np.eye(2)
    original = np.arange(512, dtype=np.float64).reshape(256, 2)
    rows = original.copy(order=order)
    job = (_projection._project_block, (design, rows, "scipy", None, 256, 1), {})
    with _workers(search, "shared", 1024) as parallel:
        with monkeypatch.context() as changed:
            _benign_reader(changed, "loads")
            assert _project(parallel, job, original) == "incomplete"
        assert _project(parallel, job, original) == "worker_observed"
        # Reinterpret the same storage with the opposite contiguous layout.
        # Both layouts span exactly the original allocation.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting the strides.*", category=DeprecationWarning)
            rows.strides = (8, 256 * 8) if order == "C" else (16, 8)
        assert not np.array_equal(rows, original)
        assert _project(parallel, job, original) == "incomplete"
        assert _run_one_mapped_projection(parallel, design, rows.copy(), True) == "worker_observed"
