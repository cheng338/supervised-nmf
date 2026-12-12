"""SPA worker ownership preserves customized Joblib factories and resource lifetime."""

from functools import partial
from inspect import getattr_static
import os
from pathlib import Path

from joblib import effective_n_jobs
from joblib.executor import MemmappingExecutor
from joblib.externals.loky.process_executor import ProcessPoolExecutor
from joblib.externals.loky.reusable_executor import _ReusablePoolExecutor
import pytest

from supervised_nmf import _projection_pool, evaluation
from tests.test_calibration_observed_spa_blocks import calibration_data, fresh_projection_workers, model


def _calibrate():
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(1024)
    result = evaluation.calibration_search(model(2), {}, X, y, cv=2, refit=False, threads=1)
    assert [fold["score"] for fold in result.report["candidates"][0]["folds"]] == [1., 1.]


def _record_worker_initialization(directory):
    (directory / str(os.getpid())).touch()


@pytest.mark.parametrize("source", ["reusable-factory", "memmapping-default"])
def test_custom_factory_initializer_runs_in_calibration(source, tmp_path, fresh_projection_workers, monkeypatch):
    initializer = partial(_record_worker_initialization, tmp_path)
    if source == "reusable-factory":
        native = getattr_static(_ReusablePoolExecutor, "get_reusable_executor").__func__

        def configure(cls, *args, **kwargs):
            kwargs["initializer"] = initializer
            return native(cls, *args, **kwargs)

        monkeypatch.setattr(_ReusablePoolExecutor, "get_reusable_executor", classmethod(configure))
    else:
        factory = getattr_static(MemmappingExecutor, "get_memmapping_executor").__func__
        defaults = list(factory.__defaults__)
        defaults[1] = initializer
        monkeypatch.setattr(factory, "__defaults__", tuple(defaults))
    _calibrate()
    pids = {int(path.name) for path in tmp_path.iterdir()}
    assert pids and os.getpid() not in pids


@pytest.mark.parametrize("owner", [_ReusablePoolExecutor, ProcessPoolExecutor])
def test_calibration_preserves_installed_submit_hook(owner, fresh_projection_workers, monkeypatch):
    submitted = []
    native = owner.submit

    def submit(self, *args, **kwargs):
        submitted.append(type(self))
        return native(self, *args, **kwargs)

    monkeypatch.setattr(owner, "submit", submit)
    _calibrate()
    assert submitted and all(kind is MemmappingExecutor for kind in submitted)


@pytest.mark.parametrize("name", ["TemporaryResourcesManager", "get_memmapping_reducers"])
def test_missing_memmapping_metadata_uses_original_factory(name, fresh_projection_workers, monkeypatch):
    # joblib.executor has its own imported aliases and can still dispatch.
    monkeypatch.delattr(_projection_pool._memmapping_reducer, name)
    _calibrate()


@pytest.mark.parametrize("eager_folder", [False, True], ids=["no-mapping", "shared-memory"])
def test_failed_owned_executor_releases_folder_and_registration(eager_folder, tmp_path, monkeypatch):
    module = _projection_pool._memmapping_reducer
    recorded = []
    native_manager = module.TemporaryResourcesManager

    def manager(*args):
        result = native_manager(*args)
        recorded.append(result)
        return result

    def folder(name, root):
        path = Path(root) / name
        if eager_folder:
            # Joblib can make this directory while selecting Linux /dev/shm.
            path.mkdir()
        return str(path), eager_folder

    failure = RuntimeError("Executor construction failed")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(module, "_get_temp_dir", folder)
    monkeypatch.setattr(module, "TemporaryResourcesManager", manager)
    monkeypatch.setattr(_projection_pool, "_SearchExecutor", fail)
    pool = _projection_pool._SearchPool()
    with pytest.raises(RuntimeError, match="Executor construction failed") as caught:
        pool.acquire(2, timeout=300, env={}, context_id="search", temp_folder=str(tmp_path))
    assert caught.value is failure
    assert pool.workers is None and list(tmp_path.iterdir()) == []
    assert len(recorded) == 1
    assert recorded[0]._cached_temp_folders == {} and recorded[0]._finalizers == {}
