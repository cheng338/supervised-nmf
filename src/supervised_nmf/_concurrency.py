"""Ownership of package-managed warning and native thread-limit scopes."""

from contextlib import contextmanager, nullcontext
from functools import wraps
import os
import sys
from threading import RLock


class ConcurrentOperationError(RuntimeError):
    """Concurrent execution would conflict with warning or native-limit state."""


class _StateGuard:
    """A reusable scope. The reentrant lock tracks all holds per thread."""

    __slots__ = ("_lock",)

    def __init__(self):
        self._lock = RLock()

    def __enter__(self):
        # A warning hook can wait for a prediction in another thread.
        if not self._lock.acquire(blocking=False):
            raise ConcurrentOperationError(
                "Another thread is using supervised-nmf warning capture or native "
                "thread limits. Retry after that call finishes or use separate processes."
            )

    def __exit__(self, exc_type, exc, traceback):
        # Fork replaces both guards. Inherited outer exits in the child must
        # leave the new generation's locks and their nesting counts alone.
        if self is _warning_guard or self is _native_guard:
            self._lock.release()


_warning_guard = _StateGuard()
_native_guard = _StateGuard()


def _after_fork():
    global _warning_guard, _native_guard
    _warning_guard = _StateGuard()
    _native_guard = _StateGuard()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def warning_state_guard():
    # With context-aware warnings, capture is local to the calling context.
    if getattr(sys.flags, "context_aware_warnings", False):
        return nullcontext()
    return _warning_guard


def _guard_warning_state(method):
    """Own warning state through the complete delegated method call."""
    @wraps(method)
    def guarded(*args, **kwargs):
        with warning_state_guard():
            return method(*args, **kwargs)
    return guarded


def native_state_guard():
    return _native_guard


@contextmanager
def shared_state_guard():
    # A numerical call can use a native limiter and run code which captures
    # warnings. Acquire both before it starts, unwinding if either is busy.
    with native_state_guard(), warning_state_guard():
        yield
