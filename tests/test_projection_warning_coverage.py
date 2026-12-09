"""Per-operation warning coverage for SPA projections sent to worker processes."""
import asyncio
from contextvars import Context, copy_context
import warnings

import numpy as np
import pytest

from supervised_nmf import FeatureSPA, NMFClassifier, projection_warning_coverage


class QuietSolver(str):
    pass


@pytest.fixture(params=["standalone", "classifier"])
def projection(request):
    X = np.tile([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]], (8, 1))
    options = dict(n_components=2, projection_solver=QuietSolver("scipy"), projection_workers=1)
    if request.param == "standalone":
        model = FeatureSPA(**options).fit(X)
    else:
        model = NMFClassifier(solver="spa", classifier="logistic", screening="none",
                              **options).fit(X, np.tile([0, 1, 0, 1], 8))
    return model, np.tile(X, (16, 1))


def test_projection_coverage_preserves_placement_results_and_quiet_calls(projection):
    model, query = projection
    with projection_warning_coverage() as serial:
        expected = model.transform(query)
    assert not serial.incomplete
    model.set_params(projection_workers=2)
    with warnings.catch_warnings(), projection_warning_coverage() as outer:
        warnings.simplefilter("error")
        with projection_warning_coverage() as small:
            model.transform(query[:-1])
        with projection_warning_coverage() as dispatched:
            result = model.transform(query)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, expected)
    assert outer.incomplete and dispatched.incomplete and not small.incomplete


def test_expired_context_preserves_failed_call_coverage(projection):
    model, query = projection
    model.set_params(projection_workers=2)
    with projection_warning_coverage() as before_dispatch:
        expired = copy_context()
        with pytest.raises(ValueError):
            model.transform(query[:, :-1])
    assert not before_dispatch.incomplete
    expired.run(model.transform, query)
    assert not before_dispatch.incomplete


def test_separate_async_tasks_do_not_share_call_receipts(projection):
    model, query = projection
    model.set_params(projection_workers=2)

    async def other_call():
        with projection_warning_coverage() as other:
            model.transform(query)
        return other.incomplete

    async def caller():
        with projection_warning_coverage() as own:
            assert await asyncio.create_task(other_call())
            model.transform(query[:-1])
        return own.incomplete

    assert not asyncio.run(caller())


def test_synchronous_scope_observes_inherited_loop_work(projection):
    model, query = projection
    model.set_params(projection_workers=2)

    async def side_call():
        with projection_warning_coverage() as nested:
            model.transform(query)
        return nested.incomplete

    async def run_pair(inherit):
        if inherit:
            task = asyncio.create_task(side_call())
        else:
            task = Context().run(asyncio.create_task, side_call())
        model.transform(query[:-1])
        assert await task

    with projection_warning_coverage() as inherited:
        asyncio.run(run_pair(True))
    with projection_warning_coverage() as independent:
        asyncio.run(run_pair(False))
    assert inherited.incomplete and not independent.incomplete
