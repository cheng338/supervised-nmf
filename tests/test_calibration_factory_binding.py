"""SPA calibration preserves Joblib's factory lookup and explicit worker settings."""

from hashlib import sha256
from unittest.mock import Mock

import joblib
from joblib import Parallel, _parallel_backends, executor
from joblib.externals.loky import reusable_executor
from joblib.externals.loky.process_executor import ProcessPoolExecutor
from joblib.externals.loky.reusable_executor import _ReusablePoolExecutor
import pytest

from supervised_nmf import _projection_pool as pool


@pytest.mark.parametrize("change", ["unchanged", "early", "late", "restore"])
def test_configure_selects_factory_before_preparing_environment(change, monkeypatch):
    parallel = Parallel(n_jobs=2, backend="loky")
    backend = parallel._backend
    original = _parallel_backends.get_memmapping_executor
    replacement = Mock()
    private = Mock()

    def effective_n_jobs(n_jobs):
        if change in ("early", "restore"):
            monkeypatch.setattr(_parallel_backends, "get_memmapping_executor", replacement)
        return n_jobs

    def prepare(n_jobs):
        if change == "late":
            monkeypatch.setattr(_parallel_backends, "get_memmapping_executor", replacement)
        if change == "restore":
            monkeypatch.setattr(_parallel_backends, "get_memmapping_executor", original)
        return {"OMP_NUM_THREADS": "1"}

    # Stop at the selected factory, independently of any previous test's workers.
    monkeypatch.setattr(reusable_executor, "_executor", None)
    monkeypatch.setattr(executor, "_executor_args", None)
    monkeypatch.setattr(executor.TemporaryResourcesManager, "__init__",
                        Mock(side_effect=AssertionError("Unexpected ordinary executor")))
    monkeypatch.setattr(pool._SearchPool, "acquire", private)
    monkeypatch.setattr(backend, "effective_n_jobs", effective_n_jobs)
    monkeypatch.setattr(backend, "_prepare_worker_env", prepare)
    with pool.calibration_projection_pool():
        assert pool.attach_projection_pool(parallel)
        try:
            backend.configure(n_jobs=2, parallel=parallel, idle_worker_timeout=73, **parallel._backend_kwargs)
        finally:
            pool.detach_projection_pool(parallel)

    selected, other = (replacement, private) if change in ("early", "restore") else (private, replacement)
    selected.assert_called_once()
    other.assert_not_called()
    assert backend._workers is selected.return_value
    assert selected.call_args.args == (2,)
    assert selected.call_args.kwargs["timeout"] == 73
    assert selected.call_args.kwargs["env"] == {"OMP_NUM_THREADS": "1"}


def test_private_construction_overrides_unrequested_startup_defaults(monkeypatch):
    # Intercept the base constructor before Loky creates queues or processes.
    base = Mock(return_value=None)
    monkeypatch.setattr(ProcessPoolExecutor, "__init__", base)
    monkeypatch.setattr(pool._memmapping_reducer, "TemporaryResourcesManager", Mock())
    monkeypatch.setattr(_ReusablePoolExecutor.__init__, "__defaults__",
                        (None, "other", None, 91, None, None, print, ("unexpected",), None))
    workers = pool._SearchPool().acquire(2, timeout=73, env={}, context_id="test")
    assert workers.executor_id == 0
    base.assert_called_once()
    options = base.call_args.kwargs
    assert options["timeout"] == 73 and options["context"] is None
    assert options["initializer"] is None and options["initargs"] == ()


@pytest.mark.skipif(joblib.__version__ != "1.6.0", reason="Requires the reviewed Joblib forwarding definitions")
def test_changed_integer_defaults_require_verified_explicit_timeout(monkeypatch):
    upper = executor.MemmappingExecutor.get_memmapping_executor.__func__
    lower = _ReusablePoolExecutor.get_reusable_executor.__func__
    monkeypatch.setattr(upper, "__defaults__", (301,) + upper.__defaults__[1:])
    monkeypatch.setattr(lower, "__defaults__", lower.__defaults__[:2] + (11,) + lower.__defaults__[3:])
    assert pool._stock_executor_factory({"timeout": 73})
    assert pool._stock_executor_factory({"timeout": 73, "idle_worker_timeout": 73})
    assert not pool._stock_executor_factory({"timeout": 73, "idle_worker_timeout": 74})
    assert not pool._stock_executor_factory({"timeout": 73.0})
    assert not pool._stock_executor_factory({})
    monkeypatch.setattr(upper, "__defaults__", (True,) + upper.__defaults__[1:])
    assert not pool._stock_executor_factory({"timeout": 73})


@pytest.mark.parametrize("suffix, accepted", [
    (b"301,  # seconds", True),
    (b"301 + 0,  # seconds", True),
    (b"300 + 1,  # seconds", True),
    (b"(2 * 150 + 1),", True),
    (b"(\n        (602 // 2)  # seconds\n    ),", True),
    (b"+(302 - 1),", True),
    (b"True + 300,", False),
    (b"301.0,", False),
    (b"602 / 2,", False),
    (b"get_timeout(),", False),
    (b"seconds + 0,", False),
    (b"(other := 301),", False),
    (b"301 + 0, initializer=None,", False),
    (b"(\n        301  # seconds\n    ), initializer=None,", False),
    (b"301, initializer=None,  # seconds", False),
])
def test_only_integer_timeout_expressions_can_vary(suffix, accepted, tmp_path):
    reviewed = b"def factory(\n    timeout=<timeout>,\n):\n    return timeout\n"
    source = tmp_path / "factory.py"
    source.write_bytes(reviewed.replace(b"<timeout>,", suffix))
    code = pool._reviewed_definition(str(source), "factory", 0, sha256(reviewed).hexdigest())
    assert (code is not None) is accepted


@pytest.mark.parametrize("header, value", [
    (b"\xef\xbb\xbf", b"301"),
    (b"# coding: latin-1\n", b"301"),
    (b"# coding: ascii\n", b"301"),
    (b"\xef\xbb\xbf", b"(300 + 1)"),
    (b"# coding: ascii\n", b"300 + 1"),
])
def test_timeout_declaration_preserves_encoded_sources(tmp_path, header, value):
    reviewed = b"def factory(\n    timeout=<timeout>,\n):\n    return timeout\n"
    source = tmp_path / "factory.py"
    # The module header precedes the Joblib definition being fingerprinted.
    source.write_bytes(header + b"\n" + reviewed.replace(b"<timeout>", value))
    assert pool._reviewed_definition(str(source), "factory", 0, sha256(reviewed).hexdigest()) is not None
