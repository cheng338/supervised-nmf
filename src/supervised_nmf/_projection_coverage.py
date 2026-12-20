"""Call-scoped evidence about SPA projection blocks sent to worker processes."""

from abc import ABCMeta
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from inspect import getattr_static
from os import getpid, urandom
from _pickle import Pickler
import sys
import _thread
import _warnings
import re
from threading import get_ident
from types import BuiltinFunctionType, FunctionType, GetSetDescriptorType, MemberDescriptorType, MethodType, ModuleType
import warnings
from weakref import WeakKeyDictionary, WeakValueDictionary, ref


_scopes = ContextVar("supervised_nmf_projection_warning_coverage", default=())
_UNKNOWN_TASK = object()
_PARALLEL_CLASS_CACHE = {}


def _module_builtin(module, name):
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
        get_task = _module_builtin(module, "current_task")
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
        get_loop = _module_builtin(module, "_get_running_loop")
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
    __slots__ = ("_owner", "_incomplete", "_observe_stock", "_worker_observed")

    def __init__(self, observe_stock):
        self._owner = _current_owner()
        self._incomplete = False
        self._observe_stock = observe_stock
        self._worker_observed = False

    @property
    def state(self):
        """Outcome of the projection blocks observed by this invocation."""
        if self._incomplete:
            return "incomplete"
        return "worker_observed" if self._worker_observed else "no_handoff_observed"

    @property
    def incomplete(self):
        """Whether a dispatched SPA block could escape caller-local warning observation."""
        return self._incomplete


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
    return _projection_warning_coverage(observe_stock=False)


@contextmanager
def _projection_warning_coverage(*, observe_stock=None):
    receipt = _Coverage(observe_stock)
    parents = tuple(scope for scope in _scopes.get() if _includes_owner(scope._owner, receipt._owner))
    if observe_stock is None:
        receipt._observe_stock = any(scope._observe_stock for scope in parents)
    token = _scopes.set((*parents, receipt))
    try:
        yield receipt
    finally:
        # Context copies may outlive the call. Revoke the original activation.
        receipt._owner = None
        _scopes.reset(token)


def _original_block(block):
    return block


def _observing_search_projection(parallel, *, queue=None):
    """Check the active numerical observation and the parent-side nested task type."""
    owner = _current_owner()
    if not any(scope._observe_stock and not scope.incomplete and _includes_owner(scope._owner, owner)
               for scope in _scopes.get()):
        return False
    backend = getattr_static(parallel, "_backend", None)
    source = "joblib._parallel_backends"
    if type(backend) is not _joblib_class(source, "LokyBackend"):
        return False
    level = getattr_static(backend, "nesting_level", None)
    if type(level) is not int or level < 0:
        return False
    nested = _joblib_class(source, "ThreadingBackend" if level == 0 else "SequentialBackend")
    if type(nested) is not ABCMeta:
        return False
    from ._neighbors import _stock_task_reducers
    watched = (nested, type(nested), _ProjectionBatchItems)
    return _stock_task_reducers(watched, (), queue=queue)


def _marked_worker_result(marker, block, *args, **kwargs):
    value, clean = _worker_result(block, *args, **kwargs)
    return marker, value, clean


def _previous_convergence(criterion):
    # At the default action Python can suppress a second warning without
    # calling the dispatcher. Read existing registry keys without creating,
    # clearing, or refreshing any registry; a stale entry is conservative.
    def has_convergence(registry):
        if registry is None:
            return False
        if type(registry) is not dict:
            return True
        for key in registry:
            if type(key) is str and key == "version":
                continue
            if type(key) is not tuple or len(key) < 2 or type(key[1]) is not type:
                return True
            if issubclass(key[1], criterion):
                return True
        return False

    try:
        if has_convergence(warnings.onceregistry):
            return True
        # Read the underlying namespace directly, including on module subclasses.
        module_namespace = ModuleType.__dict__["__dict__"].__get__
        for module in sys.modules.copy().values():
            module_type = type(module)
            if module_type is ModuleType or issubclass(module_type, ModuleType):
                registry = module_namespace(module).get("__warningregistry__")
                if registry is not None and has_convergence(registry):
                    return True
    except (RuntimeError, TypeError):
        return True
    return False


def _unmonitored_projection(block):
    # 3.11 predates interpreter monitoring. From 3.14, freeing a tool ID
    # clears its callbacks and events, including code-local subscriptions.
    if sys.version_info < (3, 12):
        return True
    from . import _nnls, _nnls_exact
    monitoring = vars(sys).get("monitoring")
    if type(monitoring) is not ModuleType:
        return False
    try:
        queries = []
        for name in ("get_tool", "get_events", "get_local_events"):
            query = vars(monitoring).get(name)
            if (type(query) is not BuiltinFunctionType or query.__name__ != name
                    or query.__self__ is not monitoring):
                return False
            queries.append(query)
        get_tool, get_events, get_local_events = queries
        tools = range(6)  # Public tool IDs reserved by CPython.
        if any(get_tool(i) is not None or get_events(i) for i in tools):
            return False
        if sys.version_info >= (3, 14):
            return True
        # Older runtimes retain local events after a tool releases its ID.
        # Check the dispatched block and named solver entries, including any
        # Python decorators on SciPy nnls. Other dependency code can retain
        # a detached callback outside this bounded, read-only observation.
        seen = set()
        for function in (block, _nnls.project_nnls, _nnls._project_unscaled, _nnls._project_qr,
                         _nnls._batched_block, _nnls._checked_scipy_rows, _nnls._scipy_optimal, _nnls._near_units,
                         _nnls._scipy_rows, _nnls._recover_scipy_row, _nnls._scaled_problem,
                         _nnls._exact_shift, _nnls._column_exponents, _nnls.nnls, _nnls.lsq_linear,
                         _nnls._ordinary_context, _nnls._well_conditioned, _nnls._eligible_design,
                         _nnls._stable_batch_rows, _nnls._weak_batch_coefficients,
                         _nnls._verify_scipy_rows, _nnls._recovery_rows, _nnls._passive_solve, _nnls._factor_group, _nnls._solve_group,
                         _nnls._pair_allowed, _nnls._pair_risk, _nnls._pair_mask, _nnls._basis_units,
                         _nnls._weak_mixture, _nnls._weak_weights, _nnls._anchor_identities,
                         _nnls._wide_projection, _nnls_exact._adjugate,
                         _nnls._pair_refine, _nnls._pair_exact, _nnls._qualified_rows,
                         _nnls.refine_coefficients, _nnls_exact._within_budget, _nnls_exact._sparse_rows,
                         _nnls_exact._active_columns, _nnls_exact._support_components,
                         _nnls_exact._sensitive_rows, _nnls_exact._packed_crosses,
                         _nnls_exact._exact_rows, _nnls_exact._active_set_rows, _nnls_exact._integers,
                         _nnls_exact._rounded_ratio, _nnls_exact._solve_pair, _nnls_exact._integer_pairs,
                         _nnls_exact._pack_limbs, _nnls_exact._limb_product,
                         _nnls_exact._pack_design, _nnls_exact._packed_pairs, _nnls_exact._binary_pairs,
                         _nnls_exact._binary_values, _nnls_exact._binary_products,
                         _nnls_exact._packed_group, _nnls_exact._pair_gram,
                         _nnls_exact._solve_products, _nnls_exact._packing_top, _nnls_exact._tiled_pairs,
                         _nnls_exact._factor, _nnls_exact._restricted, _nnls_exact._refine):
            while type(function) is FunctionType and function not in seen:
                seen.add(function)
                code = function.__code__
                if any(get_local_events(i, code) for i in tools):
                    return False
                function = vars(function).get("__wrapped__")
            if function is not None and type(function) not in (FunctionType, BuiltinFunctionType):
                return False
        return True
    except Exception:
        # A denied inspection cannot supply positive evidence.
        return False


def _worker_warning_policy(criterion, block):
    """Find the active, standard warning dispatch before observing its deliveries."""
    if (sys.implementation.name != "cpython" or sys.getprofile() is not None
            or sys.gettrace() is not None or getattr(_thread, "_count", lambda: 1)() != 0
            or getattr(sys.flags, "context_aware_warnings", False)
            or warnings.warn is not getattr(_warnings, "warn", None)
            or warnings.warn_explicit is not getattr(_warnings, "warn_explicit", None)
            or warnings.showwarning is not getattr(warnings, "_showwarning_orig", None)
            or warnings.formatwarning is not getattr(warnings, "_formatwarning_orig", None)
            or sys.stderr is None or sys.stderr is not sys.__stderr__
            or type(warnings.defaultaction) is not str or warnings.defaultaction != "default"):
        return None
    if not _unmonitored_projection(block):
        return None
    hook = getattr(warnings, "_showwarnmsg", None)
    if type(hook) is not FunctionType:
        return None
    namespace = hook.__globals__
    if namespace is not vars(warnings):
        private = sys.modules.get("_py_warnings")
        if type(private) is not ModuleType or namespace is not vars(private):
            return None
    for name in ("_showwarnmsg", "_showwarnmsg_impl", "_formatwarnmsg_impl"):
        method = namespace.get(name)
        if (type(method) is not FunctionType or method.__globals__ is not namespace
                or method.__name__ != name):
            return None
    filters = warnings.filters
    if type(filters) is not list:
        return None
    for entry in filters:
        if type(entry) is not tuple or len(entry) != 5:
            return None
        action, message, category, module, line = entry
        if (type(action) is not str or type(category) is not type or type(line) is not int
                or message is not None and type(message) is not re.Pattern
                or module is not None and type(module) not in (str, re.Pattern)):
            return None
        # Library import-time filters for binary-compatibility and matrix
        # warnings are disjoint from the stock NMF convergence diagnostic.
        # Arbitrary suppressors, even when restricted by message, module or
        # line, could hide a convergence warning on a custom numerical route.
        if action != "always" and (issubclass(category, criterion) or issubclass(criterion, category)):
            if not (category is Warning and action == "ignore" and module is None and line == 0
                    and message is not None and message.flags == (re.IGNORECASE | re.UNICODE)
                    and message.pattern in ("numpy.dtype size changed", "numpy.ufunc size changed",
                                            "numpy.ndarray size changed",
                                            "the matrix subclass is not the recommended way")):
                return None
    if _previous_convergence(criterion):
        return None
    try:
        # Include live Python threads started outside threading or _thread.
        return namespace if len(sys._current_frames()) == 1 else None
    except Exception:
        return None


def _worker_result(block, *args, **kwargs):
    """Run a plainly numerical block with convergence warnings observable locally."""
    from sklearn.exceptions import ConvergenceWarning
    from . import _projection
    from ._projection_providers import observable_native_providers
    if (not _projection._observable_projection_job(block, args, kwargs, in_worker=True)
            or not observable_native_providers(_projection._controller, _projection._controller_pid)):
        return block(*args, **kwargs), False
    namespace = _worker_warning_policy(ConvergenceWarning, block)
    if namespace is None:
        return block(*args, **kwargs), False
    clean = True
    sink = namespace["_showwarnmsg"]

    def display(message):
        nonlocal clean
        if issubclass(message.category, ConvergenceWarning):
            clean = False
        return sink(message)

    # No filter mutation: even entering catch_warnings would invalidate
    # unrelated once/default warning history in this reusable interpreter.
    filters = warnings.filters
    installed = tuple(filters)
    warnings._showwarnmsg = display
    try:
        result = block(*args, **kwargs)
        unchanged = (warnings._showwarnmsg is display and warnings.filters is filters
                     and len(filters) == len(installed)
                     and all(a is b for a, b in zip(filters, installed)))
    finally:
        if warnings._showwarnmsg is display:
            warnings._showwarnmsg = sink
    return result, (clean and unchanged and _thread._count() == 0
                    and observable_native_providers(_projection._controller, _projection._controller_pid))


class _DispatchedBlock:
    """An inline callable which reduces to the original block for loky."""

    def __init__(self, block, dispatch):
        self.block = block
        self.dispatch = dispatch

    def __call__(self, *args, **kwargs):
        # Joblib can downgrade a requested process pool to sequential execution.
        if not _includes_owner(self.dispatch.owner, _current_owner()):
            self.dispatch.incomplete = True
        value = self.block(*args, **kwargs)
        return (self.dispatch.marker, value, None) if self.dispatch.observe else value

    def __reduce__(self):
        # The feeder records the handoff before execution. The calibration
        # wrapper returns a boolean alongside each original result. The
        # general path transfers only the original numerical callable.
        self.dispatch.incomplete = True
        if self.dispatch.observe:
            return partial, (_marked_worker_result, self.dispatch.marker, self.block)
        return _original_block, (self.block,)


def _joblib_class(module_name, name):
    module = sys.modules.get(module_name)
    return vars(module).get(name) if type(module) is ModuleType else None


def _nested_projection_backend(backend):
    """Qualify the backend already stored in this batch, without invoking its hooks."""
    from ._knn_execution import _installed

    module = sys.modules.get("joblib._parallel_backends")
    if type(module) is not ModuleType:
        return None
    fields = vars(module)
    base = fields.get("ParallelBackendBase")
    nested = type(backend)
    if (type(base) is not ABCMeta or type(nested) is not ABCMeta or type(nested.__qualname__) is not str
            or not any(nested is fields.get(name) and nested is _joblib_class("joblib.parallel", name)
                       and nested.__qualname__ == name for name in ("ThreadingBackend", "SequentialBackend"))
            or type(nested.__module__) is not str or nested.__module__ != "joblib._parallel_backends"):
        return None
    init = getattr_static(nested, "__init__", None)
    if (init is not vars(base).get("__init__") or not _installed(init, module, "ParallelBackendBase.__init__")
            or type(init.__defaults__) is not tuple or len(init.__defaults__) != 2
            or any(value is not None for value in init.__defaults__) or fields.get("super", super) is not super):
        return None
    # Ordinary instances carry just the integer level, None and an empty
    # options dict. A replaced constructor, descriptor or pickle hook can
    # put application code before the numerical worker's warning observer.
    for hook in ("__new__", "__class__", "__getattribute__", "__getattr__", "__setattr__", "__getstate__",
                 "__setstate__", "__getnewargs__", "__getnewargs_ex__", "__reduce__", "__reduce_ex__", "__slots__"):
        if getattr_static(nested, hook, _UNKNOWN_TASK) is not vars(object).get(hook, _UNKNOWN_TASK):
            return None
    dictionary = getattr_static(nested, "__dict__", None)
    slots = vars(nested).get("__slotnames__")
    if (type(dictionary) is not GetSetDescriptorType or dictionary.__name__ != "__dict__"
            or slots is not None and (type(slots) is not list or len(slots) != 0)):
        return None
    state = dictionary.__get__(backend, nested)
    if (type(state) is not dict or any(type(k) is not str for k in state)
            or state.keys() != {"nesting_level", "inner_max_num_threads", "backend_kwargs"}
            or type(state["nesting_level"]) is not int or state["inner_max_num_threads"] is not None
            or type(state["backend_kwargs"]) is not dict or state["backend_kwargs"]):
        return None
    return nested


def _installed_method(instance, name, module_name, qualified_name):
    from ._knn_execution import _installed

    module = sys.modules.get(module_name)
    method = getattr_static(instance, name, None)
    return type(module) is ModuleType and _installed(method, module, qualified_name)


def _stock_temp_contexts(workers):
    manager = getattr_static(workers, "_temp_folder_manager", None)
    source = "joblib._memmapping_reducer"
    folders = getattr_static(manager, "_cached_temp_folders", None)
    if (type(manager) is _joblib_class(source, "TemporaryResourcesManager")
            and getattr_static(type(manager), "__getattribute__") is object.__getattribute__
            and getattr_static(type(manager), "__setattr__") is object.__setattr__
            and getattr_static(type(manager), "_current_context_id", _UNKNOWN_TASK) is _UNKNOWN_TASK
            and type(folders) is dict and all(type(key) is str for key in folders.copy())
            and all(_installed_method(manager, name, source, "TemporaryResourcesManager." + name)
                    for name in ("set_current_context", "register_new_context"))):
        return folders
    return None


def _stock_batch_callback(parallel, batch, workers):
    from ._knn_execution import _installed

    module = sys.modules.get("joblib.parallel")
    callback = getattr_static(batch, "_reducer_callback", None)
    if (type(module) is not ModuleType or callback is not getattr_static(parallel, "_reducer_callback", None)
            or not _installed(callback, module, "Parallel.__call__.<locals>._batched_calls_reducer_callback")
            or callback.__code__.co_freevars != ("self",) or callback.__closure__[0].cell_contents is not parallel):
        return False
    context = vars(parallel).get("_id")
    folders = _stock_temp_contexts(workers)
    return type(context) is str and folders is not None and context in folders


def _array_transport_reducer(queue):
    import numpy as np

    reducers = getattr_static(queue, "_reducers", None)
    if type(reducers) is dict:
        # Do not run a reducer key's equality against one of the array classes.
        entries = reducers.copy()
        if (len(entries) == 2 and all(key is np.ndarray or key is np.memmap for key in entries)
                and entries[np.ndarray] is entries[np.memmap]):
            return entries[np.ndarray]
    return None


def _memmapping_reuse(previous, *, timeout=300, initializer=None, initargs=(), env=None,
                      temp_folder=None, context_id=None, **options):
    """Match stock Joblib's reuse key without running application equality methods."""
    if type(env) is not dict or any(type(k) is not str or type(v) is not str for k, v in env.items()):
        return None
    requested = dict(options, **env)
    requested.update(timeout=timeout, initializer=initializer, initargs=initargs)
    if previous is None:
        return True
    if type(previous) is not dict or any(type(key) is not str for key in previous):
        return None
    if len(previous) != len(requested):
        return False
    for settings in (previous, requested):
        for key, value in settings.items():
            # This includes Joblib's usual shared multiprocessing context.
            # Dict equality skips comparison of identical objects.
            if previous.get(key) is requested.get(key):
                continue
            # An ordinary application initializer is distinct from the stock
            # factory's None. Comparing these exact types with None cannot
            # call the initializer or any of its argument or receiver hooks.
            if (key == "initializer" and initializer is None
                    and any(type(value) is cls for cls in (FunctionType, BuiltinFunctionType, MethodType, partial))):
                continue
            # Comparing any exact tuple to () never examines its elements.
            if key == "initargs" and type(value) is tuple and type(initargs) is tuple and not initargs:
                continue
            if (value is not None and type(value) is not str and type(value) is not int
                    and type(value) is not float and type(value) is not bool
                    and not (type(value) is tuple and len(value) == 0)):
                return None
    return previous == requested


def _owned_projection_arguments(parallel, n_jobs, arguments, *, factory):
    """Return effective private factory arguments, or None for ordinary dispatch."""
    from ._knn_execution import _installed

    reusable_name = "joblib.externals.loky.reusable_executor"
    process_name = "joblib.externals.loky.process_executor"
    mapping = "joblib._memmapping_reducer"
    reusable = sys.modules.get(reusable_name)
    cls = _joblib_class("joblib.executor", "MemmappingExecutor")
    select = getattr_static(cls, "get_reusable_executor", None)
    # Use the callable selected before Joblib prepared the worker environment.
    if (type(reusable) is not ModuleType or type(cls) is not type or type(select) is not classmethod
            or type(factory) is not FunctionType or factory.__globals__.get("MemmappingExecutor") is not cls
            or not _installed(select.__func__, reusable, "_ReusablePoolExecutor.get_reusable_executor")):
        return None
    reuse = _memmapping_reuse(factory.__globals__.get("_executor_args", _UNKNOWN_TASK), **arguments)
    if reuse is None:
        return None
    workers = vars(reusable).get("_executor", _UNKNOWN_TASK)
    if workers is None:
        return arguments
    if type(workers) is not cls and type(workers) is not cls.__base__:
        return None
    flags = getattr_static(workers, "_flags", None)
    if type(flags) is not _joblib_class(process_name, "_ExecutorFlags"):
        return None
    queue = getattr_static(workers, "_call_queue", _UNKNOWN_TASK)
    result_queue = getattr_static(workers, "_result_queue", _UNKNOWN_TASK)
    if getattr_static(flags, "shutdown", None) is True:
        # A completely terminated executor cannot supply the next call's queue.
        return arguments if queue is None and result_queue is None else None
    size = getattr_static(workers, "queue_size", None)
    if (type(size) is not int or type(n_jobs) is not int or getattr_static(flags, "shutdown", None) is not False
            or getattr_static(flags, "broken", _UNKNOWN_TASK) is not None):
        return None
    if not reuse or size < n_jobs:
        # Stock Joblib would stop these workers and make new reducers. Their
        # queue cannot supply this call; leave unrelated application jobs running.
        if ("shutdown" not in vars(workers)
                and _installed_method(workers, "shutdown", process_name, "ProcessPoolExecutor.shutdown")
                and vars(reusable).get("_executor") is workers):
            return arguments
        return None
    if (type(workers) is not cls or type(queue) is not _joblib_class(process_name, "_SafeQueue")
            or type(result_queue) is not _joblib_class(process_name, "SimpleQueue")
            or "submit" in vars(workers) or "put" in vars(queue)
            or not _installed_method(workers, "submit", reusable_name, "_ReusablePoolExecutor.submit")
            or not _installed_method(cls.__base__.__base__, "submit", process_name, "ProcessPoolExecutor.submit")
            or not _installed_method(queue, "put", "multiprocessing.queues", "Queue.put")
            or not _observing_search_projection(parallel, queue=queue)):
        return None
    thread = getattr_static(workers, "_executor_manager_thread", _UNKNOWN_TASK)
    if thread is not None and (type(thread) is not _joblib_class(process_name, "_ExecutorManagerThread")
                               or getattr_static(thread, "call_queue", None) is not queue
                               or getattr_static(thread, "result_queue", None) is not result_queue):
        return None
    forward = _array_transport_reducer(queue)
    backward = _array_transport_reducer(result_queue)
    manager = getattr_static(workers, "_temp_folder_manager", None)
    resolver = getattr_static(forward, "_temp_folder_resolver", None)
    options = vars(parallel).get("_backend_kwargs")
    memo = getattr_static(forward, "_memmaped_arrays", None)
    root = getattr_static(manager, "_temp_folder_root", _UNKNOWN_TASK)
    if (type(forward) is _joblib_class(mapping, "ArrayMemmapForwardReducer")
            and _installed_method(forward, "__call__", mapping, "ArrayMemmapForwardReducer.__call__")
            and backward is _joblib_class(mapping, "reduce_array_memmap_backward")
            and type(backward) is FunctionType and _installed(backward, sys.modules[mapping], "reduce_array_memmap_backward")
            and _stock_temp_contexts(workers) is not None
            and all(name not in vars(manager) and _installed_method(manager, name, mapping, "TemporaryResourcesManager." + name)
                    for name in ("resolve_temp_folder_name", "set_current_context", "register_new_context",
                                 "register_folder_finalizer", "_clean_temporary_resources"))
            and type(resolver) is MethodType and resolver.__self__ is manager
            and resolver.__func__ is getattr_static(manager, "resolve_temp_folder_name")
            and type(options) is dict and type(getattr_static(forward, "_max_nbytes", None)) is int
            and (root is None or type(root) is str)
            and type(getattr_static(manager, "_id", None)) is str
            and type(getattr_static(manager, "_finalizers", None)) is dict
            and type(options.get("max_nbytes")) is int and forward._max_nbytes == options["max_nbytes"]
            and type(getattr_static(forward, "_mmap_mode", None)) is str and forward._mmap_mode == "r"
            and getattr_static(forward, "_prewarm", None) is False
            and type(memo) is _joblib_class(mapping, "_WeakArrayKeyMap") and type(getattr_static(memo, "_data", None)) is dict
            and all(name not in vars(memo) and _installed_method(memo, name, mapping, "_WeakArrayKeyMap." + name)
                    for name in ("get", "set"))
            and type(getattr_static(forward, "_temporary_memmaped_filenames", None)) is set
            and getattr_static(forward, "_unlink_on_gc_collect", None) is True
            and vars(reusable).get("_executor") is workers):
        # Joblib omits temp_folder from its reuse key. A compatible executor
        # keeps its manager's root even if this Parallel requested a different
        # one. Use that root with our own manager and its unique subfolders.
        return dict(arguments, temp_folder=root)
    return None


def _prewarm_sources(parallel, backend):
    """Identify which of Joblib's two option dictionaries supplied False."""
    options = getattr_static(backend, "backend_kwargs", None)
    if (type(options) is not dict or any(type(k) is not str or k not in ("idle_worker_timeout", "prewarm")
                                        for k in options) or options.get("prewarm", False) is not False):
        return None
    timeout = options.get("idle_worker_timeout")
    if timeout is not None and type(timeout) is not int and type(timeout) is not float:
        return None
    if "prewarm" not in options:
        # Parallel-only arguments already use the ordinary observation path.
        # Preserve its handling of private writes to mapped arrays.
        return ()
    parameters = vars(parallel).get("_backend_kwargs")
    if (type(parameters) is not dict or any(type(k) is not str for k in parameters)
            or parameters.get("prewarm", False) is not False):
        return None
    return ("backend", "parallel") if "prewarm" in parameters else ("backend",)


def _standard_reducer_startup(reducer):
    """Loky can serialize the forward reducer itself when starting a worker."""
    from . import _projection_pool
    from ._neighbors import _stock_task_reducers

    cls = type(reducer)
    module = "joblib._memmapping_reducer"
    mode = getattr_static(reducer, "_mmap_mode", _UNKNOWN_TASK)
    limit = getattr_static(reducer, "_max_nbytes", _UNKNOWN_TASK)
    prewarm = getattr_static(reducer, "_prewarm", _UNKNOWN_TASK)
    return (cls is vars(_projection_pool).get("_forward_reducer")
            and cls is _joblib_class(module, "ArrayMemmapForwardReducer")
            and getattr_static(cls, "__new__", None) is object.__new__
            and _installed_method(cls, "__init__", module, "ArrayMemmapForwardReducer.__init__")
            and (mode is None or type(mode) is str)
            and (limit is None or type(limit) is int)
            and type(getattr_static(reducer, "_unlink_on_gc_collect", None)) is bool
            and type(getattr_static(reducer, "verbose", None)) is int
            and (type(prewarm) is bool or type(prewarm) is str)
            and getattr_static(reducer, "__reduce_ex__", None) is object.__reduce_ex__
            and _installed_method(reducer, "__reduce__", module, "ArrayMemmapForwardReducer.__reduce__")
            and _stock_task_reducers((cls,), ()))


def _standard_inline_function(mapping, name):
    pickle = sys.modules.get("_pickle")
    if type(pickle) is not ModuleType:
        return False
    function = _module_builtin(pickle, name)
    return function is not None and vars(mapping).get(name) is function


def _standard_file_function(mapping, name):
    from ._knn_execution import _installed

    storage = sys.modules.get("joblib.numpy_pickle")
    function = vars(mapping).get(name)
    if (type(storage) is not ModuleType or vars(storage).get(name) is not function
            or not _installed(function, storage, name)):
        return False
    if name == "dump":
        return True
    # The reader itself must travel by its ordinary module reference.
    from ._neighbors import _stock_task_reducers

    return (type(function.__module__) is str and function.__module__ == "joblib.numpy_pickle"
            and type(function.__qualname__) is str and function.__qualname__ == name
            and _stock_task_reducers((function,), ()))


def _verified_prewarm(origin, queue, reducer):
    """Recheck the originating private configuration on the actual feeder."""
    from ._projection_pool import is_owned_projection_executor

    call, owner, search, executor, binding = origin
    parallel, backend, pool, workers = call(), owner(), search(), executor()
    if (parallel is None or backend is None or pool is None or workers is None
            or getattr_static(parallel, "_backend", None) is not backend
            or getattr_static(backend, "_workers", None) is not workers
            or vars(backend).get("_snmf_search_pool") is not pool
            or not is_owned_projection_executor(backend, workers)):
        return False
    sources = _prewarm_sources(parallel, backend)
    parameters = vars(parallel).get("_backend_kwargs")
    limit = getattr_static(reducer, "_max_nbytes", _UNKNOWN_TASK)
    requested = parameters.get("max_nbytes", _UNKNOWN_TASK) if sources else _UNKNOWN_TASK
    mode = getattr_static(reducer, "_mmap_mode", None)
    mapping = "joblib._memmapping_reducer"
    return (bool(sources) and sources == binding[2] and pool.prewarm_transport is binding
            and binding[0] is queue and binding[1] is reducer and getattr_static(workers, "_call_queue", None) is queue
            and _array_transport_reducer(queue) is reducer
            and type(reducer) is _joblib_class(mapping, "ArrayMemmapForwardReducer")
            and getattr_static(type(reducer), "__getattribute__") is object.__getattribute__
            # Joblib sends the mode and unlink flag to the worker before
            # the numerical observer can collect a warning.
            and ((limit is None and requested is None)
                 or (type(limit) is int and type(requested) is int and requested == limit))
            and type(mode) is str and mode == "r" and type(parameters.get("mmap_mode")) is str
            and parameters["mmap_mode"] == mode and getattr_static(reducer, "_unlink_on_gc_collect", None) is True
            and getattr_static(reducer, "_prewarm", None) is False
            and _installed_method(type(reducer), "__call__", mapping, "ArrayMemmapForwardReducer.__call__")
            and pool.verified_prewarm_factory(reducer))


def _stock_projection_batch(parallel, batch):
    """Inspect the actual task envelope immediately before native dispatch."""
    from ._neighbors import _stock_task_reducers

    batch_type = _joblib_class("joblib.parallel", "BatchedCalls")
    call = _joblib_class("joblib.externals.loky.process_executor", "_CallItem")
    if (type(batch_type) is not type or type(batch) is not batch_type or type(call) is not type
            or getattr_static(batch_type, "__getattribute__") is not object.__getattribute__
            or getattr_static(batch_type, "__new__") is not object.__new__
            or getattr_static(batch_type, "__setattr__") is not object.__setattr__
            or not all(_installed_method(batch, name, "joblib.parallel", "BatchedCalls." + name)
                       for name in ("__init__", "__reduce__", "__call__", "__len__"))
            or getattr_static(batch_type, "__reduce_ex__") is not object.__reduce_ex__):
        return False
    if (not all(_installed_method(call, name, "joblib.externals.loky.process_executor", "_CallItem." + name)
                for name in ("__init__", "__call__"))
            or any(getattr_static(call, name, None) is not vars(object).get(name)
                   for name in ("__new__", "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"))):
        return False
    backend = getattr_static(parallel, "_backend", None)
    backend_module = "joblib._parallel_backends"
    if (type(backend) is not _joblib_class(backend_module, "LokyBackend")
            or not _installed_method(backend, "get_nested_backend", backend_module,
                                     "ParallelBackendBase.get_nested_backend")
            or not all(_installed_method(backend, name, backend_module, "LokyBackend." + name)
                       for name in ("submit", "retrieve_result_callback"))):
        return False
    workers = getattr_static(backend, "_workers", None)
    from ._projection_pool import is_owned_projection_executor
    owned = is_owned_projection_executor(backend, workers)
    if not owned and type(workers) is not _joblib_class("joblib.executor", "MemmappingExecutor"):
        return False
    queue = getattr_static(workers, "_call_queue", None)
    if type(queue) is not _joblib_class("joblib.externals.loky.process_executor", "_SafeQueue"):
        return False
    array_reducer = _array_transport_reducer(queue)
    reducer_class = _joblib_class("joblib._memmapping_reducer", "ArrayMemmapForwardReducer")
    if array_reducer is None or type(array_reducer) is not reducer_class:
        return False
    origin = None
    pool = vars(backend)["_snmf_search_pool"] if owned else None
    sources = _prewarm_sources(parallel, backend)
    if sources is None:
        return False
    if sources or (owned and pool.prewarm_transport is not None):
        if not owned or type(pool.prewarm_transport) is not tuple:
            return False
        origin = (ref(parallel), ref(backend), ref(pool), ref(workers), pool.prewarm_transport)
        if not _verified_prewarm(origin, queue, array_reducer):
            return False
    reusable = sys.modules.get("joblib.externals.loky.reusable_executor")
    executor_module = "joblib.externals.loky.process_executor"
    process_pool = _joblib_class(executor_module, "ProcessPoolExecutor")
    if (type(process_pool) is not type or not _installed_method(process_pool, "submit", executor_module,
                                                                 "ProcessPoolExecutor.submit")):
        return False
    if not owned and (type(reusable) is not ModuleType or vars(reusable).get("_executor") is not workers
                      or not _installed_method(workers, "submit", "joblib.externals.loky.reusable_executor",
                                               "_ReusablePoolExecutor.submit")):
        return False
    nested = _nested_projection_backend(getattr_static(batch, "_backend", None))
    items = getattr_static(batch, "items", None)
    cache = getattr_static(batch, "_pickle_cache", None)
    if (nested is None or getattr_static(batch, "_n_jobs", _UNKNOWN_TASK) is not None
            or type(items) is not list or not items or type(cache) is not dict or cache
            or not _stock_batch_callback(parallel, batch, workers)):
        return False
    watched = (_DispatchedBlock, batch_type, call, nested, type(nested), _ProjectionBatchItems)
    if _stock_task_reducers(watched, (), queue=queue):
        return queue, watched, array_reducer, origin
    return False


def _active_batch_table(frame, batch, transport):
    """Read the concrete C pickler's reducer snapshot on this queue's feeder."""
    import numpy as np
    from ._neighbors import _stock_task_reducers

    queue, watched, array_reducer, origin = transport
    if origin is not None and not _verified_prewarm(origin, queue, array_reducer):
        return None
    # Both the original batch and its prepared items must be reduced directly
    # by the actual pickler. Explicit delegation has an intervening caller.
    reduction = sys.modules.get("joblib.externals.loky.backend.reduction")
    if type(reduction) is not ModuleType:
        return None
    cls = vars(reduction).get("_LokyPickler")
    if type(cls) is not type:
        return None
    dump = getattr_static(cls.__base__, "dump", None)
    if type(dump) is not FunctionType or frame.f_code is not dump.__code__:
        return None
    instance = frame.f_locals.get("self")
    task = frame.f_locals.get("obj")
    if type(instance) is not cls or type(task) is not watched[2] or getattr_static(task, "fn", None) is not batch:
        return None
    # Loky's dump/dumps delegate directly to the selected pickler. Verify the
    # actual feeder's buffer and reducer dict, even when an executor was rotated.
    for name in ("dump", "dumps"):
        frame = frame.f_back
        fn = vars(reduction).get(name)
        if type(fn) is not FunctionType or frame.f_code is not fn.__code__:
            return None
    if (frame.f_locals.get("obj") is not task
            or frame.f_locals.get("reducers") is not getattr_static(queue, "_reducers", None)):
        return None
    # CPython 3.11/3.12 snapshot f_locals. Reading the persistent feeder's
    # locals would retain its last batch and mapped inputs after "del obj".
    # Its Thread owns the buffer and reducers for the life of the feeder.
    thread = getattr_static(queue, "_thread", None)
    ident = getattr_static(thread, "_ident", None)
    args = getattr_static(thread, "_args", None)
    feeder = getattr_static(type(queue), "_feed", None)
    if (type(feeder) is not staticmethod or type(feeder.__func__) is not FunctionType
            or frame.f_back.f_code is not feeder.__func__.__code__ or type(ident) is not int or ident != get_ident()
            or getattr_static(thread, "_target", None) is not feeder.__func__ or type(args) is not tuple
            or len(args) != 9 or args[0] is not getattr_static(queue, "_buffer", None)
            or args[5] is not getattr_static(queue, "_reducers", None)):
        return None
    slot = vars(Pickler).get("dispatch_table")
    if type(slot) is not MemberDescriptorType:
        return None
    table = slot.__get__(instance, cls)
    if type(table) is not dict:
        return None
    entries = tuple(table.items())
    if any(type(key) is not type and type(key) is not ABCMeta and type(key) is not FunctionType
           for key, _ in entries):
        return None
    ids = {id(k): value for k, value in entries}
    if (any(id(key) in ids for key in watched) or ids.get(id(np.ndarray)) is not array_reducer
            or ids.get(id(np.memmap)) is not array_reducer or not _stock_task_reducers(watched, (), queue=queue)):
        return None
    return ids


def _active_projection_arguments(args, table):
    """Account for argument reducers in Loky's already frozen table."""
    import numpy as np
    from . import _projection

    if _argument_reducers_allow(args, table, np, _projection):
        return np, _projection
    return None


def _argument_reducers_allow(args, table, np, projection):
    if type(args) is not tuple or len(args) not in (6, 7):
        return False
    watched = [type(args[2]), type(args[3])]
    if len(args) == 7:
        watched.append(type(np.dtype(np.uint8)))
    for array in args[:2]:
        if type(array) is not np.ndarray:
            return False
        watched.append(type(array.dtype))
        owner = projection._projection_storage(array)
        if owner is projection._UNKNOWN_BASE:
            return False
        if owner is not None:
            kinds = projection._mapped_transport_types(array, owner)
            if kinds is None:
                return False
            watched.extend(kinds)
    return all(id(kind) not in table for kind in watched)


def _same_batch_fields(fields, original_items, nested):
    cache = fields.get("_pickle_cache")
    return (fields.get("items") is original_items and type(fields.get("_size")) is int
            and fields["_size"] == len(original_items) and fields.get("_n_jobs", _UNKNOWN_TASK) is None
            and type(cache) is dict and not cache and _nested_projection_backend(fields.get("_backend")) is nested)


# A managed Parallel can read a temporary array more than once, even
# after its original serializer has been removed. Track verified inputs
# without keeping the caller, its arrays or private copies alive.
_verified_files = WeakKeyDictionary()


def _array_header_dispatch():
    """Return file pickler dispatch keys by identity, or None for an unverified header."""
    storage = sys.modules.get("joblib.numpy_pickle")
    pickle = sys.modules.get("pickle")
    if type(storage) is not ModuleType or type(pickle) is not ModuleType:
        return None
    wrapper = vars(storage).get("NumpyArrayWrapper")
    writer = vars(storage).get("NumpyPickler")
    base = vars(pickle).get("_Pickler")
    if (type(wrapper) is not type or type(writer) is not type or type(base) is not type
            or writer.__base__ is not base or vars(storage).get("Pickler") is not base
            or getattr_static(writer, "reducer_override", _UNKNOWN_TASK) is not _UNKNOWN_TASK
            or any(getattr_static(wrapper, name, None) is not vars(object).get(name)
                   for name in ("__reduce__", "__reduce_ex__", "__getstate__"))
            or not _installed_method(base, "save", "pickle", "_Pickler.save")
            or not all(_installed_method(writer, name, "joblib.numpy_pickle", "NumpyPickler." + name)
                       for name in ("__init__", "_create_array_wrapper", "save"))):
        return None
    # pickle._Pickler.save consults its own global table unless the
    # instance has one. The binding can outlive copyreg.dispatch_table.
    methods = getattr_static(writer, "dispatch", None)
    reducers = getattr_static(writer, "dispatch_table", vars(pickle).get("dispatch_table"))
    if type(methods) is not dict or type(reducers) is not dict:
        return None
    keys = {id(key) for table in (methods, reducers) for key in tuple(table)}
    return None if id(wrapper) in keys else keys


def _standard_array_pickler(pickler):
    """Cloudpickle can override a reader after the array reducer returns."""
    from ._knn_execution import _installed

    # The active batch check already verified the Loky and cloudpickle
    # classes. The override precedes the table and delegates functions to
    # _function_reduce, so checking the table alone misses both hooks.
    cls = type(pickler)
    parent = vars(cls.__base__)
    origin = parent.get("__module__")
    source = sys.modules.get(origin) if type(origin) is str else None
    concrete = vars(cls)
    if (type(source) is not ModuleType or "__getattribute__" in concrete
            or "__getattribute__" in parent):
        return False
    instance = vars(pickler)
    return all(name not in instance and name not in concrete
               and _installed(parent.get(name), source, "Pickler." + name)
               for name in ("reducer_override", "_function_reduce"))


def _array_transfer_observed(owner, reducer, prepared, table, pickler):
    """Verify the transfers the feeder will make using the prepared values."""
    module = "joblib._memmapping_reducer"
    mapping = sys.modules.get(module)
    cls = type(reducer)
    if (type(mapping) is not ModuleType or cls is not vars(mapping).get("ArrayMemmapForwardReducer")
            or getattr_static(cls, "__getattribute__") is not object.__getattribute__
            or not _installed_method(cls, "__call__", module, "ArrayMemmapForwardReducer.__call__")):
        return False
    limit = getattr_static(reducer, "_max_nbytes", _UNKNOWN_TASK)
    if limit is not None and type(limit) is not int:
        return False

    inline = False
    large = []
    for _, args, _ in prepared:
        arrays = args[:2]
        if len(args) == 7:
            # Shared QR factors are either plain bytes or NumPy byte views.
            arrays += tuple(a for a in args[6][1:4] if type(a) is not bytes)
        for array in arrays:
            if limit is not None and array.nbytes > limit:
                large.append(array)
            else:
                inline = True

    writers = _standard_reducer_startup(reducer) and _standard_array_pickler(pickler)
    readers = True
    if inline:
        writers &= (id(BuiltinFunctionType) not in table and _standard_inline_function(mapping, "dumps"))
        readers = _standard_inline_function(mapping, "loads")
    if not large:
        return writers and readers

    readers &= _standard_file_function(mapping, "load_temporary_memmap")
    header = _array_header_dispatch() if writers and _standard_file_function(mapping, "dump") else None
    observed = writers and readers
    # A reader's reduction may change the next header. Never certify a
    # write in this batch. Stage reader-only gaps separately for later use.
    retry = [] if not readers and header is not None and not owner.gap else None
    checks = []
    files_ok = _array_files_observed(owner.parallel(), reducer, large, header if observed else None,
                                     checks, retry, header)
    if retry:
        from ._projection_files import observe
        observe(owner, pickler, reducer, retry, writing=True)
    if checks and files_ok and observed:
        from ._projection_files import observe
        return observe(owner, pickler, reducer, checks, writing=False)
    return observed and files_ok


def _array_files_observed(parallel, reducer, large, dispatch, checks, retry, header):
    """Track the writer and header used when each temporary file was created."""
    from os import stat
    from os.path import join

    workers = getattr_static(getattr_static(parallel, "_backend"), "_workers")
    folders = _stock_temp_contexts(workers)
    context = vars(parallel).get("_id")
    manager = getattr_static(workers, "_temp_folder_manager")
    finalizers = getattr_static(manager, "_finalizers", None)
    memo = getattr_static(getattr_static(reducer, "_memmaped_arrays"), "_data")
    filenames = getattr_static(reducer, "_temporary_memmaped_filenames")
    if (folders is None or type(context) is not str or type(folders.get(context)) is not str
            or type(finalizers) is not dict or any(type(k) is not str for k in finalizers.copy())
            or type(finalizers.get(context)) is not FunctionType
            or type(memo) is not dict or type(filenames) is not set):
        return False

    # A new registration can have the same Parallel, folder name and array
    # identity. Its cleanup function, however, is unique to this lifetime.
    verified = _verified_files.setdefault(finalizers[context], WeakValueDictionary())
    observed = True
    for array in large:
        # The file writer also serializes the dtype in the header. Its
        # reducer can be different from the task pickler's dtype reducer.
        standard = dispatch is not None and id(type(array.dtype)) not in dispatch
        key = id(array)
        entry = memo.get(key)
        if entry is not None:
            if type(entry) is not tuple or len(entry) != 2:
                return False
            pointer, name = entry
            if type(pointer) is not ref or pointer() is not array or type(name) is not str:
                return False
            path = join(folders[context], name)
            if path in filenames:
                # Joblib remembers names even after cleanup. A reused file
                # retains its original header regardless of today's writer.
                known = verified.get(key) is array
                if known and standard:
                    continue
                try:
                    stat(path)
                except FileNotFoundError:
                    # Joblib will rewrite it, but does not hold a fresh
                    # context reference for an already registered filename.
                    verified.pop(key, None)
                    from ._projection_files import forget
                    was_pending = forget(finalizers[context], array)
                    observed &= standard and not was_pending
                else:
                    if not known and standard:
                        checks.append(array)
                    else:
                        observed &= known
                continue
            # A missing filename registration alone does not force a
            # rewrite. Joblib still reads an existing file at this path.
            from ._projection_files import forget
            was_pending = forget(finalizers[context], array)
            try:
                stat(path, follow_symlinks=False)
            except FileNotFoundError:
                if was_pending:
                    return False
            else:
                verified.pop(key, None)
                return False
        if retry is not None and id(type(array.dtype)) not in header:
            retry.append(array)
        if observed and standard:
            verified[key] = array
        else:
            verified.pop(key, None)
            observed = False
    return observed


class _ProjectionBatchItems:
    """Resolve Joblib's items after its native reducer callback has finished."""

    def __init__(self, batch, storage, dispatch, index, transport):
        self.batch = ref(batch)
        self.storage = storage
        self.dispatch = dispatch
        self.index = index
        self.transport = transport
        self.original = storage.__get__(batch)["items"]

    def restore(self):
        batch = self.batch()
        if batch is not None:
            fields = self.storage.__get__(batch)
            if fields.get("items") is self:
                fields["items"] = self.original
                return fields
        return None

    def __reduce__(self):
        from ._projection import _observable_projection_job

        # The native reduction tuple now holds this object. Restore the actual
        # batch immediately, preserving any replacement made by the provider.
        fields = self.restore()
        try:
            _, watched, reducer, origin = self.transport
            if fields is not None and _same_batch_fields(fields, self.original, watched[3]):
                frame = vars(sys).get("_getframe")
                if type(frame) is not BuiltinFunctionType or frame.__self__ is not sys or frame.__name__ != "_getframe":
                    return _original_block, (self.original,)
                table = _active_batch_table(frame(1), self.batch(), self.transport)
                if table is not None:
                    prepared = []
                    wrapped = None
                    jobs = []
                    for job in self.original:
                        if type(job) is not tuple or len(job) != 3:
                            break
                        block, args, kwargs = job
                        if type(kwargs) is not dict or kwargs:
                            break
                        modules = _active_projection_arguments(args, table)
                        if modules is None:
                            break
                        values = _observable_projection_job(block, args, kwargs, in_worker=False)
                        if values is False:
                            break
                        if wrapped is None or wrapped.block is not block:
                            wrapped = _DispatchedBlock(block, self.dispatch)
                        jobs.append(job)
                        prepared.append((wrapped, values, kwargs))
                    else:
                        # Preparing a later block can change a previously visited job.
                        # Check the originals against this pickler before substituting copies.
                        if origin is not None:
                            table = _active_batch_table(frame(1), self.batch(), self.transport)
                            if table is None:
                                return _original_block, (self.original,)
                        if (not jobs or len(jobs) != len(self.original)
                                or any(current is not job or job[2]
                                       or not _argument_reducers_allow(job[1], table, *modules)
                                       for current, job in zip(self.original, jobs))):
                            return _original_block, (self.original,)
                        # The worker can reconstruct arrays before its
                        # warning observer starts. Retain the prepared copies
                        # even when the file's coverage cannot be verified.
                        try:
                            self.dispatch.admitted[self.index] = _array_transfer_observed(
                                self.dispatch, reducer, prepared, table, frame(1).f_locals["self"])
                        except Exception:
                            pass  # The batch remains unverified.
                        return _original_block, (prepared,)
        except Exception:
            pass
        return _original_block, (self.original,)


def _observing_parallel_class(base):
    """Share one class for the verified Joblib base without retaining any call."""
    cached = _PARALLEL_CLASS_CACHE.get("class")
    if cached is None:
        class ObservedParallel(base):
            __slots__ = ()

            @property
            def _id(instance):
                fields = vars(instance)
                key = fields["_id"]
                try:
                    hook = fields.get("_dispatch")
                    reference = vars(hook).get("_snmf_observer") if type(hook) is FunctionType else None
                    observer = reference() if type(reference) is ref else None
                    frame = vars(sys).get("_getframe")
                    if (type(observer) is _Dispatch and observer.hook is hook and type(frame) is BuiltinFunctionType
                            and frame.__self__ is sys and frame.__name__ == "_getframe"):
                        observer.reading_id(instance, frame(1))
                except Exception:
                    pass
                return key

            @_id.setter
            def _id(instance, value):
                vars(instance)["_id"] = value

            @_id.deleter
            def _id(instance):
                del vars(instance)["_id"]

        # Joblib includes the class name in its ordinary progress messages.
        ObservedParallel.__name__ = base.__name__
        cached = _PARALLEL_CLASS_CACHE.setdefault("class", ObservedParallel)
    return cached if cached.__base__ is base else None


class _Dispatch:
    def __init__(self, owner, observe=False):
        self.owner = owner
        self.observe = observe
        self.count = 0
        self.incomplete = False
        self.gap = False
        self.admitted = []
        self.file_checks = []
        self.pending = {}
        self.replacements = []
        self.marker = None
        self.hook = None
        self.base = None
        self.observing_class = None

    def record_batch(self, parallel, batch):
        transport = _stock_projection_batch(parallel, batch)
        if not transport:
            return False
        # A startup callback could restore its binding before the feeder
        # checks it. Keep preparing mapped values even if coverage is lost.
        if not _standard_reducer_startup(transport[2]):
            self.gap = True
        cls = type(batch)
        storage = getattr_static(cls, "__dict__", None)
        if type(storage) is not GetSetDescriptorType or storage.__objclass__ is not cls:
            return False
        fields = storage.__get__(batch)
        if "__reduce_ex__" in fields or "__reduce__" in fields:
            return False
        if type(parallel) is self.base:
            object.__setattr__(parallel, "__class__", self.observing_class)
        if type(parallel) is not self.observing_class:
            return False
        if self.marker is None:
            self.parallel = ref(parallel)
            self.marker = urandom(16)
        index = len(self.admitted)
        self.admitted.append(False)
        self.pending[id(batch)] = ref(batch), index, storage, id(fields["items"]), transport
        return True

    def reading_id(self, parallel, caller):
        # This property returns the original string unchanged on every path.
        # The native callback is also callable from an arbitrary reducer. Only
        # the direct stock batch reduction on its real C pickler can qualify.
        from ._knn_execution import _installed

        callback = getattr_static(parallel, "_reducer_callback", None)
        module = sys.modules.get("joblib.parallel")
        if (type(module) is not ModuleType or type(callback) is not FunctionType or caller.f_code is not callback.__code__
                or not _installed(callback, module, "Parallel.__call__.<locals>._batched_calls_reducer_callback")):
            return
        reduction_frame = caller.f_back
        reduce = getattr_static(vars(module).get("BatchedCalls"), "__reduce__", None)
        if (type(reduce) is not FunctionType or reduction_frame.f_code is not reduce.__code__
                or not _installed(reduce, module, "BatchedCalls.__reduce__")):
            return
        batch = reduction_frame.f_locals.get("self")
        pending = self.pending.get(id(batch))
        if caller.f_locals.get("self") is not parallel or pending is None or pending[0]() is not batch:
            return
        _, index, storage, items_id, transport = pending
        _, watched, _, _ = transport
        fields = storage.__get__(batch)
        items = fields.get("items")
        if (type(items) is not list or id(items) != items_id or fields.get("_reducer_callback") is not callback
                or not _same_batch_fields(fields, items, watched[3])
                or _active_batch_table(reduction_frame.f_back, batch, transport) is None):
            return
        # Check the temp-folder manager again at the point the callback has
        # resolved its method and is about to pass the ID to it.
        backend = getattr_static(parallel, "_backend", None)
        workers = getattr_static(backend, "_workers", None)
        if not _stock_batch_callback(parallel, batch, workers):
            return
        replacement = _ProjectionBatchItems(batch, storage, self, index, transport)
        self.replacements.append(ref(replacement))
        fields["items"] = replacement

    def install_batch_observer(self, parallel):
        base = _joblib_class("joblib.parallel", "Parallel")
        if (type(parallel) is not base or type(base) is not type or base is not _joblib_class("joblib", "Parallel")
                or type(base.__module__) is not str or base.__module__ != "joblib.parallel"
                or type(base.__qualname__) is not str or base.__qualname__ != "Parallel"
                or getattr_static(base, "_id", _UNKNOWN_TASK) is not _UNKNOWN_TASK
                or getattr_static(base, "__getattribute__") is not object.__getattribute__
                or getattr_static(base, "__setattr__") is not object.__setattr__
                or type(vars(parallel).get("_id")) is not str
                or getattr_static(parallel, "return_generator", None) is not False
                or getattr_static(parallel, "return_ordered", None) is not True
                or "_dispatch" in vars(parallel)
                or not all(_installed_method(parallel, name, "joblib.parallel", "Parallel." + name)
                           for name in ("_dispatch", "dispatch_one_batch", "_register_new_job"))):
            return
        observing_class = _observing_parallel_class(base)
        if observing_class is None:
            return
        native = parallel._dispatch
        reference = ref(self)

        def dispatch(batch):
            observer = reference()
            if observer is not None and observer.owner is not None:
                try:
                    eligible = observer.record_batch(parallel, batch)
                except Exception:
                    eligible = False
                observer.incomplete = True
                if not eligible:
                    observer.gap = True
            return native(batch)

        dispatch._snmf_observer = reference
        self.base = base
        self.observing_class = observing_class
        self.hook = dispatch
        vars(parallel)["_dispatch"] = dispatch

    def jobs(self, jobs, parallel):
        if self.observe:
            # Joblib has already configured its backend when iteration starts.
            inline = (type(parallel) is _joblib_class("joblib.parallel", "Parallel")
                      and getattr_static(parallel, "_original_iterator", None) is self.submitted
                      and getattr_static(parallel, "_iterating", None) is True
                      and getattr_static(parallel, "_calling", False) is False)
            if not inline:
                try:
                    self.install_batch_observer(parallel)
                except Exception:
                    pass
            for job in jobs:
                self.count += 1
                if not inline and self.hook is None:
                    self.incomplete = self.gap = True
                yield job
            return
        wrapped = None
        for block, args, kwargs in jobs:
            if wrapped is None or wrapped.block is not block:
                wrapped = _DispatchedBlock(block, self)
            yield wrapped, args, kwargs


def _run_projection_jobs(parallel, jobs):
    scopes = _scopes.get()
    if not scopes:
        return parallel(jobs)
    owner = _current_owner()
    entered = tuple(scope for scope in scopes if _includes_owner(scope._owner, owner))
    active = tuple(scope for scope in entered if not scope.incomplete)
    if not active:
        return parallel(jobs)
    observe = any(scope._observe_stock for scope in active)
    dispatch = _Dispatch(owner, observe)
    observed = False
    try:
        dispatch.submitted = dispatch.jobs(jobs, parallel)
        results = parallel(dispatch.submitted)
        if not observe or dispatch.marker is None:
            return results
        # A custom reducer on a different batch can return arbitrary tuples or
        # a different number of results. Only unwrap this invocation's marker.
        clean_count = 0
        for index, result in enumerate(results):
            if (type(result) is tuple and len(result) == 3 and type(result[0]) is bytes
                    and result[0] == dispatch.marker):
                _, results[index], clean = result
                clean_count += clean is True
        complete = not dispatch.gap and 0 < clean_count == dispatch.count == len(results)
        if complete and dispatch.file_checks:
            try:
                complete = all(check.finish() for check in dispatch.file_checks)
            except Exception:
                complete = False
        observed = complete and all(dispatch.admitted)
        return results
    finally:
        # A provider can retain a submitted callable after the operation. Its
        # diagnostic state must stop owning the caller's asyncio task now.
        dispatch.owner = None
        for target in dispatch.replacements:
            replacement = target()
            if replacement is not None:
                try:
                    replacement.restore()
                except TypeError:
                    pass  # A provider can replace a retained batch's class.
        dispatch.pending.clear()
        if dispatch.observing_class is not None and type(parallel) is dispatch.observing_class:
            object.__setattr__(parallel, "__class__", dispatch.base)
        dispatch.observing_class = None
        if dispatch.hook is not None:
            if vars(parallel).get("_dispatch") is dispatch.hook:
                del vars(parallel)["_dispatch"]
            dispatch.hook = None
        dispatch.submitted = None
        # Publish on the caller even if a later block fails. A feeder thread
        # cannot mutate a receipt after its invoking call has unwound.
        if dispatch.incomplete:
            if observe and not observed:
                from ._projection_pool import mark_projection_pool_incomplete
                mark_projection_pool_incomplete(getattr_static(parallel, "_backend", None))
            for scope in active:
                if observed and scope._observe_stock:
                    scope._worker_observed = True
                else:
                    scope._incomplete = True
