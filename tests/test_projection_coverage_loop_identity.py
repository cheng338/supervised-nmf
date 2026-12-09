"""Projection diagnostics preserve callbacks running on custom asyncio loops."""

import asyncio
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest

from supervised_nmf import NMFClassifier, projection_warning_coverage
from supervised_nmf import _projection_coverage
from supervised_nmf.evaluation import evaluate_classifier


class UnhashableLoop(asyncio.SelectorEventLoop):
    __hash__ = None


class ReentrantHashLoop(asyncio.SelectorEventLoop):
    hash_calls = 0

    def __hash__(self):
        self.hash_calls += 1
        if self.hash_calls == 1:
            with projection_warning_coverage():
                pass
        return object.__hash__(self)


def run_callback(loop, callback):
    # run_forever supports ordinary callbacks without constructing a Task.
    outcome = []

    def invoke():
        try:
            outcome.append(callback())
        except BaseException as error:
            outcome.append(error)
        finally:
            loop.stop()

    try:
        loop.call_soon(invoke)
        loop.run_forever()
    finally:
        loop.close()
    result, = outcome
    if isinstance(result, BaseException):
        raise result
    return result


def check_python_task_registry():
    # Exercise the same serialization notification without starting a worker
    # runtime that might import a different asyncio implementation.
    def serialize(jobs):
        for func, _, _ in jobs:
            pickle.dumps(func)

    async def dispatch():
        with projection_warning_coverage() as own:
            _projection_coverage._run_projection_jobs(serialize, [(sum, (), {})])
        assert own.incomplete

    async def check(identified):
        with projection_warning_coverage() as quiet:
            pass
        assert not quiet.incomplete
        with projection_warning_coverage() as outer:
            await asyncio.create_task(dispatch())
            assert outer.incomplete is (not identified)
            await dispatch()
            assert outer.incomplete

    assert asyncio.Task is asyncio.tasks._PyTask
    asyncio.run(check(True))
    # Some asyncio versions call the saved entry point from the scheduler.
    # Delegate its work while making its identity unavailable to the recorder.
    saved = asyncio.tasks._py_enter_task

    def enter_task(loop, task):
        return saved(loop, task)

    try:
        asyncio.tasks._py_enter_task = enter_task
        asyncio.run(check(False))
    finally:
        asyncio.tasks._py_enter_task = saved


def test_projection_coverage_uses_pure_python_asyncio_registry():
    bootstrap = (
        "import runpy, sys; sys.modules['_asyncio'] = None; "
        "sys.path.insert(0, sys.argv[2]); "
        "runpy.run_path(sys.argv[1])['check_python_task_registry']()"
    )
    result = subprocess.run([sys.executable, "-B", "-c", bootstrap, __file__,
                             str(Path(_projection_coverage.__file__).resolve().parents[1])],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def projection():
    X = np.tile([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]], (8, 1))
    y = np.tile([0, 1, 0, 1], 8)
    model = NMFClassifier(solver="spa", classifier="logistic", screening="none",
                          n_components=2, projection_workers=2).fit(X, y)
    return model, X, y, np.tile(X, (16, 1)), np.tile(y, 16)


@pytest.mark.parametrize("loop_type", [UnhashableLoop, ReentrantHashLoop])
def test_projection_coverage_preserves_taskless_loop_callbacks(loop_type, projection):
    model, X, y, query, labels = projection
    loop = loop_type()
    initial_hash_calls = getattr(loop, "hash_calls", 0)

    def evaluate():
        quiet_report = evaluate_classifier(model, X, y)
        with projection_warning_coverage() as serial:
            model.transform(X)
        with projection_warning_coverage() as parallel:
            worker_report = evaluate_classifier(model, query, labels)
        assert not serial.incomplete
        assert quiet_report["status"] == "valid"
        assert "projection_worker_warning_coverage" not in quiet_report["diagnostics"]
        assert parallel.incomplete
        assert worker_report["status"] == "provisional_worker_warning_coverage"
        assert worker_report["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
        assert getattr(loop, "hash_calls", 0) == initial_hash_calls

    run_callback(loop, evaluate)


def test_projection_coverage_separates_tasks_on_custom_hashable_loop(projection):
    model, _, _, query, _ = projection
    loop = ReentrantHashLoop()

    async def dispatch():
        # The scheduler may hash its loop before and after running the task.
        # The synchronous projection and diagnostics have no such need.
        before = loop.hash_calls
        with projection_warning_coverage() as own:
            model.transform(query)
        assert own.incomplete and loop.hash_calls == before

    async def outer():
        with projection_warning_coverage() as ancestor:
            await asyncio.create_task(dispatch())
            if (sys.implementation.name == "cpython" and (3, 11) <= sys.version_info[:2] <= (3, 15)
                    and "_asyncio" in sys.modules):
                assert not ancestor.incomplete
            await dispatch()
            assert ancestor.incomplete

    try:
        loop.run_until_complete(outer())
    finally:
        loop.close()


@pytest.mark.parametrize("lose_identity", [True, False], ids=["lost", "restored"])
def test_projection_coverage_survives_loop_lookup_changes(projection, monkeypatch, lose_identity):
    model, _, _, query, labels = projection
    original = asyncio.events._get_running_loop
    nested_receipts = []

    def traced_lookup():
        return original()

    class Predictor:
        classes_ = model.classes_

        def predict(self, X):
            with monkeypatch.context() as during:
                during.setattr(asyncio.events, "_get_running_loop", traced_lookup if lose_identity else original)
                with projection_warning_coverage() as nested:
                    predicted = model.predict(X)
                nested_receipts.append(nested.incomplete)
                return predicted

    async def evaluate():
        # The application keeps running on this task while its loop getter is
        # instrumented or restored. Scope entry and dispatch see different getters.
        with monkeypatch.context() as before:
            before.setattr(asyncio.events, "_get_running_loop", original if lose_identity else traced_lookup)
            with projection_warning_coverage() as outer:
                report = evaluate_classifier(Predictor(), query, labels)
        assert nested_receipts == [True]
        assert report["status"] == "provisional_worker_warning_coverage"
        assert report["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
        assert outer.incomplete

    asyncio.run(evaluate())
