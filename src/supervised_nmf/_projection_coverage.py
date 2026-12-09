"""Call-scoped evidence about SPA projection blocks sent to worker processes."""

from contextlib import contextmanager
from contextvars import ContextVar
from os import getpid
import sys
from threading import get_ident
from types import BuiltinFunctionType, FunctionType, ModuleType


_scopes = ContextVar("supervised_nmf_projection_warning_coverage", default=())
_UNKNOWN_TASK = object()


def _asyncio_builtin(module, name):
    function = vars(module).get(name)
    if (type(function) is BuiltinFunctionType and function.__self__ is module
            and function.__name__ == name):
        return function
    return None


def _registered_task(registry, loop):
    # A keyed lookup can execute equality on another thread's loop even
    # when this loop uses identity hashing. Only compare object identities.
    if type(registry) is not dict:
        return _UNKNOWN_TASK
    try:
        entries = tuple(dict.items(registry))
    except (MemoryError, RuntimeError):
        return _UNKNOWN_TASK
    for key, task in entries:
        if key is loop:
            return task
    return None


def _current_task(module, loop):
    version = sys.version_info[:2]
    if sys.implementation.name == "cpython" and (3, 11) <= version <= (3, 13):
        registry = vars(module).get("_current_tasks")
        tasks = sys.modules.get("asyncio.tasks")
        if type(tasks) is ModuleType and vars(tasks).get("_current_tasks") is registry:
            return _registered_task(registry, loop)
    if sys.implementation.name == "cpython" and (3, 14) <= version <= (3, 15):
        # These implementations read the task for the running loop from
        # thread state. The native function compares loop pointers directly.
        get_task = _asyncio_builtin(module, "current_task")
        if get_task is not None:
            return get_task(loop)
    return _UNKNOWN_TASK


def _python_asyncio_function(module, name, alias):
    function = vars(module).get(name)
    if (type(function) is FunctionType and function.__globals__ is vars(module)
            and function.__name__ == name and vars(module).get(alias) is function):
        return function
    return None


def _current_owner():
    location = (getpid(), get_ident())
    # Task context is copied by asyncio.create_task. The copy may run before
    # its creator exits, on exactly the same OS thread. Only consult asyncio
    # if the application has loaded it; synchronous users need no new import.
    module = sys.modules.get("_asyncio")
    events = sys.modules.get("asyncio.events")
    if type(events) is not ModuleType:
        return location, None, _UNKNOWN_TASK
    if type(module) is ModuleType:
        get_loop = _asyncio_builtin(module, "_get_running_loop")
        if get_loop is not None and vars(events).get("_get_running_loop") is get_loop:
            loop = get_loop()
            if loop is not None:
                return location, loop, _current_task(module, loop)
            return location, None, None
    # Without the native accelerator the standard event loop reads its
    # thread-local loop and its Python Task updates asyncio.tasks' dictionary.
    getter = _python_asyncio_function(events, "_get_running_loop", "_py__get_running_loop")
    if getter is not None:
        try:
            loop = getter()
        except Exception:
            return location, None, _UNKNOWN_TASK
        if loop is None:
            return location, None, None
        tasks = sys.modules.get("asyncio.tasks")
        if (type(tasks) is ModuleType
                and _python_asyncio_function(tasks, "_enter_task", "_py_enter_task") is not None):
            return location, loop, _registered_task(vars(tasks).get("_current_tasks"), loop)
        return location, loop, _UNKNOWN_TASK
    return location, None, _UNKNOWN_TASK


def _includes_owner(origin, current):
    # Custom task factories and event loops may implement their own equality.
    # A synchronous caller can drive a loop for the duration of its call.
    if origin is None or origin[0] != current[0]:
        return False
    # The loop getter may become unrecognizable after a scope opens. In that
    # case an inherited same-thread call can still belong to the original task.
    if origin[1] is None or (current[1] is None and current[2] is _UNKNOWN_TASK):
        return True
    return (origin[1] is current[1] and
            (origin[2] is current[2] or origin[2] is _UNKNOWN_TASK or current[2] is _UNKNOWN_TASK))


class _Coverage:
    __slots__ = ("_owner", "_incomplete")

    def __init__(self):
        self._owner = _current_owner()
        self._incomplete = False

    @property
    def incomplete(self):
        """Whether a dispatched SPA block could escape caller-local warning observation."""
        return self._incomplete


@contextmanager
def projection_warning_coverage():
    """Track warning coverage for SPA projection work called in this scope.

    After the call returns or raises, the yielded object's `incomplete` flag
    is true if the package handed a block to process serialization. A failed
    handoff can leave its execution uncertain. A true flag describes a gap
    in observation and makes no claim about whether any warnings occurred.

    A scope opened outside an asyncio loop includes same-thread work that
    inherits it, including projections run through `asyncio.run()`. A scope
    opened in a running loop follows its current task or taskless callback
    context. Direct awaits share a task's receipt. If task identity is
    unavailable, the receipt conservatively includes handoffs in inherited
    contexts on the same thread and identified loop. Without an identifiable
    loop, it includes inherited contexts on the same thread. Separately created
    tasks can open their own scopes. This evidence covers the SPA blocks
    the package dispatches in those contexts. Opaque application schedulers can
    place other work in an inherited context or run a projection elsewhere.
    The flag accumulates across calls until the scope exits. Wrap one call to
    obtain its individual result. The object remains readable after exit.
    """
    receipt = _Coverage()
    parents = tuple(scope for scope in _scopes.get() if _includes_owner(scope._owner, receipt._owner))
    token = _scopes.set((*parents, receipt))
    try:
        yield receipt
    finally:
        # Context copies may outlive the call. Revoke the original activation.
        receipt._owner = None
        _scopes.reset(token)


def _original_block(block):
    return block


class _DispatchedBlock:
    """An inline callable which reduces to the original block for loky."""

    def __init__(self, block, dispatch):
        self.block = block
        self.dispatch = dispatch

    def __call__(self, *args, **kwargs):
        # Joblib can downgrade a requested process pool to sequential execution.
        if not _includes_owner(self.dispatch.owner, _current_owner()):
            self.dispatch.incomplete = True
        return self.block(*args, **kwargs)

    def __reduce__(self):
        # Loky's feeder serializes the task before execution. Its numerical
        # callable, control objects, return value and exceptions cross the
        # process boundary normally. No diagnostic state enters the worker.
        self.dispatch.incomplete = True
        return _original_block, (self.block,)


class _Dispatch:
    def __init__(self, owner):
        self.owner = owner
        self.incomplete = False

    def jobs(self, jobs):
        dispatched = None
        for block, args, kwargs in jobs:
            # Joblib can pickle several numerical blocks together. Preserve
            # the shared callable reference and its usual pickle memoization.
            if dispatched is None or dispatched.block is not block:
                dispatched = _DispatchedBlock(block, self)
            yield dispatched, args, kwargs


def _run_projection_jobs(parallel, jobs):
    scopes = _scopes.get()
    if not scopes:
        return parallel(jobs)
    owner = _current_owner()
    active = tuple(scope for scope in scopes if _includes_owner(scope._owner, owner) and not scope.incomplete)
    if not active:
        return parallel(jobs)
    dispatch = _Dispatch(owner)
    try:
        return parallel(dispatch.jobs(jobs))
    finally:
        # Publish on the caller even if a later block fails. A feeder thread
        # cannot mutate a receipt after its invoking call has unwound.
        if dispatch.incomplete:
            for scope in active:
                scope._incomplete = True
