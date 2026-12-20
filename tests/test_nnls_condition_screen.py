"""Regression tests for the optional bounded NNLS condition screen."""
import sys
from unittest.mock import patch

import numpy as np
import pytest

from supervised_nmf import _nnls as engine
from supervised_nmf import _projection, _projection_coverage


def _system(rank, exponent, count=1):
    scale = 2. ** exponent
    design = np.zeros((36, rank))
    design[:rank] = np.diag([scale] * (rank - 2) + [1., 1.])
    design[rank:rank + 2, -2:] = scale
    truth = np.random.default_rng(2712).integers(1, 9, (count, rank)) / 8
    return design, truth @ design.T, truth


@pytest.mark.parametrize("rank", [2, 15])
@pytest.mark.parametrize("exponent", [0, 12, 14, 17])
@pytest.mark.parametrize("count", [1, 16, 32])
def test_admission_and_refinement(rank, exponent, count):
    design, rhs, truth = _system(rank, exponent, count)
    with (patch.object(engine, "_well_conditioned", wraps=engine._well_conditioned) as screen,
          patch.object(engine, "refine_coefficients", wraps=engine.refine_coefficients) as refine):
        result = engine.project_nnls(design, rhs, maxiter=20000)
    assert screen.call_count == int(count < 32)
    if count == 32 and exponent <= 12:
        refine.assert_not_called()
    elif exponent or not engine._ordinary_context():
        refine.assert_called_once()
        assert "condition" not in refine.call_args.kwargs
    else:
        refine.assert_not_called()
    if exponent == 17:
        np.testing.assert_allclose(result, truth, rtol=1e-13, atol=0.)


def test_condition_and_size_boundaries():
    if not engine._ordinary_context():
        pytest.skip("The installed numerical providers disable the optional shortcut.")
    for m, r in ((2, 2), (96, 16)):
        assert engine._well_conditioned(np.eye(m, r))
    for m, r in ((2, 3), (96, 17), (97, 16), (32, 1)):
        assert not engine._well_conditioned(np.eye(m, r))
    for r in (2, 3, 15, 16):
        a = np.eye(36, r, order="F")
        a[:, -1] *= 1e-4
        assert not engine._well_conditioned(a)
        a[:, -1] = a[:, 0]
        assert not engine._well_conditioned(a)


@pytest.mark.parametrize("decision", [1e4, np.nextafter(1e4, np.inf), np.inf, np.nan, "failed"])
def test_batch_condition_failures_preserve_independent_diagnostic(decision):
    a, b, _ = _system(2, 0, 32)
    calls = []

    def condition(x):
        calls.append(x)
        if len(calls) == 1:
            if decision == "failed":
                raise np.linalg.LinAlgError("unavailable")
            return decision
        raise RuntimeError("independent diagnostic")

    with (patch.object(np.linalg, "cond", condition),
          patch.object(engine, "_well_conditioned", side_effect=AssertionError("redundant check"))):
        if decision == 1e4:
            engine.project_nnls(a, b)
            assert len(calls) == 1
        else:
            with pytest.raises(RuntimeError, match="independent diagnostic"):
                engine.project_nnls(a, b)
            assert len(calls) == 2


@pytest.mark.parametrize("solver,count,negative,cap", [
    ("auto", 31, False, 100), ("auto", 32, True, 100), ("scipy", 32, False, 100),
    ("batched", 1, True, 100), ("auto", 32, False, 5), ("qr", 1, False, 100),
])
def test_paths_without_batch_estimate_still_screen(solver, count, negative, cap):
    a, b, _ = _system(2, 0, count)
    if negative:
        a[0, 0] = -1.
    with patch.object(engine, "_well_conditioned", wraps=engine._well_conditioned) as screen:
        engine.project_nnls(a, b, maxiter=cap, solver=solver)
    screen.assert_called_once()


@pytest.mark.parametrize("error", [MemoryError, FloatingPointError, TypeError, ValueError, RuntimeError])
def test_optional_failure_restores_normal_decision(error):
    a, b, _ = _system(15, 0)
    with patch.object(engine, "_well_conditioned", return_value=False):
        expected = engine.project_nnls(a, b)
    with (patch.object(engine, "_ordinary_context", return_value=True),
          patch.object(engine, "_ORIGINAL_POTRF", side_effect=error) as potrf,
          patch.object(engine, "refine_coefficients", wraps=engine.refine_coefficients) as refine):
        got = engine.project_nnls(a, b)
    potrf.assert_called_once()
    refine.assert_called_once()
    np.testing.assert_array_equal(expected, got)


@pytest.mark.parametrize("name", ["_ordinary_context", "_well_conditioned", "_eligible_design",
                                  "_stable_batch_rows", "_weak_batch_coefficients", "_verify_scipy_rows",
                                  "_passive_solve", "_factor_group", "_solve_group", "_near_units"])
@pytest.mark.skipif(sys.implementation.name != "cpython" or not (3, 12) <= sys.version_info < (3, 14),
                    reason="Detached local interpreter monitoring requires CPython 3.12 or 3.13")
def test_released_local_event_does_not_certify_warning_coverage(name):
    monitor = sys.monitoring
    block = _projection._project_block
    f = getattr(engine, name)
    tool = next(i for i in reversed(range(6)) if monitor.get_tool(i) is None)
    seen = []
    monitor.use_tool_id(tool, "NNLS local event")
    event = monitor.events.PY_START
    try:
        monitor.register_callback(tool, event, lambda code, offset: seen.append(offset))
        monitor.set_local_events(tool, f.__code__, event)
        monitor.free_tool_id(tool)
        assert monitor.get_local_events(tool, f.__code__) == event
        assert not _projection_coverage._unmonitored_projection(block)
        direct = name in ("_ordinary_context", "_well_conditioned", "_verify_scipy_rows", "_near_units")
        a, b, _ = _system(2, 0, 1 if direct else 32)
        result, clean = _projection_coverage._worker_result(block, a, b, "auto", None, 256, 1)
        assert result.shape == (len(b), 2)
        assert seen and not clean
    finally:
        if monitor.get_tool(tool) is None:
            monitor.use_tool_id(tool, "NNLS local event cleanup")
        monitor.set_local_events(tool, f.__code__, 0)
        monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)


@pytest.mark.parametrize("bad", [None, (np.eye(2), 0), (np.eye(15, dtype="float32"), 0),
                                  (np.eye(15), 1), (np.full((15, 15), np.nan), 0)])
def test_bad_optional_output_falls_back(bad):
    a, _, _ = _system(15, 0)
    with (patch.object(engine, "_ordinary_context", return_value=True),
          patch.object(engine, "_ORIGINAL_POTRF", return_value=bad) as potrf):
        assert not engine._well_conditioned(a)
        potrf.assert_called_once()


@pytest.mark.parametrize("which", ["cond", "einsum", "dpotrf", "all"])
def test_simultaneous_observers_installed_before_import(which):
    from pathlib import Path
    import subprocess

    source = Path(engine.__file__).resolve().parents[1]
    script = """
from functools import wraps
import sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from scipy import linalg

which = sys.argv[1]
active = False
seen = []
def decorate(module, name):
    original = getattr(module, name)
    @wraps(original)
    def wrapper(*args, **kwargs):
        if active:
            seen.append(name)
            if name == "cond":
                raise RuntimeError("condition observer")
        return original(*args, **kwargs)
    setattr(module, name, wrapper)

for module, names in ((np.linalg, ("cond", "norm")), (np, ("einsum", "dot")),
                      (linalg.lapack, ("dpotrf", "dpotrs"))):
    if which in ("all", names[0]):
        for name in names:
            decorate(module, name)
from supervised_nmf import _nnls as impl
assert not impl._ordinary_context()
active = True
if which in ("cond", "all"):
    try:
        impl.project_nnls(np.eye(4), np.ones((1, 4)))
    except RuntimeError as error:
        assert str(error) == "condition observer"
    else:
        raise AssertionError("condition observer did not execute")
else:
    answer = impl.project_nnls(np.eye(4), np.ones((1, 4)))
    np.testing.assert_allclose(answer, np.ones((1, 4)))
assert "dpotrf" not in seen
"""
    subprocess.run([sys.executable, "-B", "-c", script, which, str(source)], check=True)


def test_unsupported_context_preserves_original_path():
    with np.errstate(under="raise"):
        assert not engine._well_conditioned(np.eye(2))
    with patch.object(engine.linalg.lapack, "dpotrf", engine.linalg.lapack.spotrf):
        assert not engine._well_conditioned(np.eye(4))
    with patch.object(engine.linalg.lapack, "dpotrf", None):
        assert not engine._well_conditioned(np.eye(4))
