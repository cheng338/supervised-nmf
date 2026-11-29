"""Direct ownership contracts of the reusable warning and native scopes."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

if __name__ == "__main__":
    # The child loads only the module under test and has its own guard state.
    sys.path.insert(0, sys.argv[1])
    import _concurrency as guards
else:
    from supervised_nmf import _concurrency as guards


def _admitted(factory):
    try:
        with factory() as value:
            assert value is None
    except guards.ConcurrentOperationError:
        return False
    return True


def _check_reuse(factory):
    manager = factory()
    body_error = LookupError("inner body failed")
    with ThreadPoolExecutor(max_workers=1) as worker:
        with manager:
            with pytest.raises(LookupError) as caught, manager:
                raise body_error
            assert caught.value is body_error
            # A copied context on a different thread does not inherit the lock.
            assert not worker.submit(copy_context().run, _admitted, factory).result(timeout=5)
        assert worker.submit(_admitted, factory).result(timeout=5)
        with manager:
            assert not worker.submit(_admitted, factory).result(timeout=5)


def _check_partial_acquisition():
    with ThreadPoolExecutor(max_workers=1) as contender, ThreadPoolExecutor(max_workers=1) as observer:
        with guards.warning_state_guard():
            assert not contender.submit(_admitted, guards.shared_state_guard).result(timeout=5)
            # A distinct third thread can acquire native before the warning
            # owner exits. The rejected caller must have released its first lock.
            assert observer.submit(_admitted, guards.native_state_guard).result(timeout=5)
        assert observer.submit(_admitted, guards.shared_state_guard).result(timeout=5)


def _check_context_aware_branch():
    with ThreadPoolExecutor(max_workers=1) as worker:
        with guards.shared_state_guard():
            assert worker.submit(_admitted, guards.warning_state_guard).result(timeout=5)
            assert not worker.submit(_admitted, guards.native_state_guard).result(timeout=5)
        assert worker.submit(_admitted, guards.shared_state_guard).result(timeout=5)


@pytest.mark.parametrize("case", ["reuse_native", "reuse_warning", "partial_acquisition", "context_aware"])
def test_guard_ownership(case):
    # A broken same-thread acquisition or worker shutdown could otherwise
    # hang the pytest process, even with timeouts on the futures.
    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                    str(Path(guards.__file__).resolve().parent), case], check=True, timeout=25)


if __name__ == "__main__":
    case = sys.argv[2]
    # Simulate only the module's flag check, not interpreter warning behavior.
    guards.sys = SimpleNamespace(flags=SimpleNamespace(context_aware_warnings=case == "context_aware"))
    if case in ("reuse_native", "reuse_warning"):
        _check_reuse(guards.native_state_guard if case == "reuse_native" else guards.warning_state_guard)
    elif case == "partial_acquisition":
        _check_partial_acquisition()
    elif case == "context_aware":
        _check_context_aware_branch()
    else:
        raise ValueError(case)
