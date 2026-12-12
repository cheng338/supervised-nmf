"""Search-owned Loky processes for stock SPA calibration projections."""

import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getattr_static
from os.path import lexists
from threading import RLock
from types import FunctionType, MethodType

from joblib import parallel as _parallel

try:
    from joblib import _memmapping_reducer, _parallel_backends, executor
    from joblib.executor import MemmappingExecutor
    from joblib.externals.loky import process_executor, reusable_executor
    from joblib.externals.loky.process_executor import ProcessPoolExecutor
    from joblib.externals.loky.reusable_executor import _ReusablePoolExecutor
except ImportError:
    _SearchExecutor = None
else:
    class _SearchExecutor(MemmappingExecutor):
        # The singleton implementation can forward a submission on a stopped
        # executor to its global replacement. This fixed-size executor submits
        # to its own queue, even if Joblib concurrently replaces its singleton.
        submit = ProcessPoolExecutor.submit


_pool = ContextVar("supervised_nmf_calibration_projection_pool", default=None)


def _release_unused_folders(manager):
    # Joblib leaves the atexit registration for a context with no on-disk
    # memmaps. End these registrations with their search, including on failure.
    for context, folder in tuple(manager._cached_temp_folders.items()):
        if not lexists(folder):
            finalizer = manager._finalizers.pop(context)
            finalizer()
            atexit.unregister(finalizer)
            manager._cached_temp_folders.pop(context)


class _SearchPool:
    def __init__(self):
        from ._projection_coverage import _current_owner

        self.owner = _current_owner()
        self.backend = None
        self.workers = None
        self.settings = None
        self.incomplete = False

    def close_workers(self):
        workers, self.workers = self.workers, None
        self.settings = None
        self.incomplete = False
        if workers is not None:
            try:
                workers.terminate(kill_workers=bool(workers._flags.broken))
            finally:
                _release_unused_folders(workers._temp_folder_manager)

    def acquire(self, n_jobs, *, timeout, env, context_id, temp_folder=None, **options):
        settings = (n_jobs, timeout, tuple(env.items()), temp_folder,
                    options.get("max_nbytes"), options.get("mmap_mode"), options.get("verbose"))
        if self.workers is not None and (self.settings != settings or
                                         self.workers._flags.shutdown or self.workers._flags.broken):
            self.close_workers()
        if self.workers is None:
            manager = _memmapping_reducer.TemporaryResourcesManager(temp_folder, context_id)
            try:
                forward, backward = _memmapping_reducer.get_memmapping_reducers(
                    temp_folder_resolver=manager.resolve_temp_folder_name,
                    unlink_on_gc_collect=True, **options)
                workers = _SearchExecutor(RLock(), max_workers=n_jobs, timeout=timeout,
                                          job_reducers=forward, result_reducers=backward, env=env)
            except BaseException as error:
                # Linux can create the shared-memory folder during manager
                # construction, before any executor is available to close it.
                try:
                    manager._clean_temporary_resources()
                    _release_unused_folders(manager)
                except Exception as cleanup_error:
                    error.add_note(f"Joblib temporary-resource cleanup failed: {cleanup_error}")
                raise
            workers._temp_folder_manager = manager
            self.workers, self.settings = workers, settings
        else:
            self.workers._temp_folder_manager.register_new_context(context_id)
        return self.workers


@contextmanager
def calibration_projection_pool():
    """Allocate workers on demand and release them when their search exits."""
    pool = _SearchPool()
    token = _pool.set(pool)
    try:
        yield
    finally:
        # Revoke copies of the context that outlive this search.
        pool.owner = None
        _pool.reset(token)
        pool.close_workers()


def projection_pool_active():
    from ._projection_coverage import _current_owner, _includes_owner

    pool = _pool.get()
    return (pool is not None and pool.owner is not None and pool.backend is None
            and _includes_owner(pool.owner, _current_owner()))


def _installed_function(function, module, name, defaults=None):
    from ._knn_execution import _installed

    if not _installed(function, module, name) or function.__kwdefaults__ is not None:
        return False
    values = function.__defaults__
    if defaults is None:
        return values is None
    # All expected defaults are builtin scalars or the empty tuple. Check
    # types first to avoid calling a user-defined default's equality method.
    return (type(values) is tuple and len(values) == len(defaults)
            and all(type(value) is type(expected) and value == expected
                    for value, expected in zip(values, defaults)))


def _stock_executor_factory():
    # The owned factory bypasses the shared factory chain and its reusable
    # submit method. A customized factory can install worker initialization
    # or serialization hooks, even with ordinary projection arguments.
    factory = vars(_parallel_backends).get("get_memmapping_executor")
    constructor = getattr_static(MemmappingExecutor, "get_memmapping_executor", None)
    reusable = getattr_static(MemmappingExecutor, "get_reusable_executor", None)
    submit = getattr_static(MemmappingExecutor, "submit", None)
    direct = getattr_static(ProcessPoolExecutor, "submit", None)
    manager = vars(_memmapping_reducer).get("TemporaryResourcesManager")
    reducers = vars(_memmapping_reducer).get("get_memmapping_reducers")
    return (factory is vars(executor).get("get_memmapping_executor")
            and _installed_function(factory, executor, "get_memmapping_executor")
            and vars(executor).get("MemmappingExecutor") is MemmappingExecutor
            and type(constructor) is classmethod
            and _installed_function(constructor.__func__, executor, "MemmappingExecutor.get_memmapping_executor",
                                    (300, None, (), None, None, None))
            and type(reusable) is classmethod
            and reusable is getattr_static(_ReusablePoolExecutor, "get_reusable_executor", None)
            and _installed_function(reusable.__func__, reusable_executor, "_ReusablePoolExecutor.get_reusable_executor",
                                    (None, None, 10, False, "auto", None, None, None, (), None))
            and submit is getattr_static(_ReusablePoolExecutor, "submit", None)
            and _installed_function(submit, reusable_executor, "_ReusablePoolExecutor.submit")
            and direct is getattr_static(_SearchExecutor, "submit", None)
            and _installed_function(direct, process_executor, "ProcessPoolExecutor.submit")
            and type(manager) is type and manager is vars(executor).get("TemporaryResourcesManager")
            and type(reducers) is FunctionType and reducers is vars(executor).get("get_memmapping_reducers"))


def _stock_configuration(parallel, backend):
    if (_SearchExecutor is None or type(parallel) is not _parallel.Parallel
            or type(backend) is not _parallel_backends.LokyBackend
            or _parallel.BACKENDS.get("loky") is not type(backend)):
        return False
    options = vars(backend).get("backend_kwargs")
    if (type(options) is not dict or options or any(name in vars(backend) for name in
                   ("configure", "_workers", "parallel", "get_nested_backend", "submit", "_snmf_search_pool"))):
        return False
    parameters = vars(parallel).get("_backend_kwargs")
    if (type(parameters) is not dict or any(type(k) is not str or k not in
            ("max_nbytes", "mmap_mode", "temp_folder", "prefer", "require", "verbose", "context")
            for k in parameters)
            or type(parameters.get("max_nbytes")) is not int or type(parameters.get("verbose")) is not int
            or type(parameters.get("mmap_mode")) is not str or parameters["mmap_mode"] != "r"
            or type(parameters.get("temp_folder")) not in (str, type(None))):
        return False
    configure = getattr_static(backend, "configure", None)
    return (_installed_function(configure, _parallel_backends, "LokyBackend.configure",
                                (1, None, None, None, None))
            and configure.__closure__ is None and "get_memmapping_executor" in configure.__code__.co_names
            and _installed_function(getattr_static(backend, "get_nested_backend", None), _parallel_backends,
                                    "ParallelBackendBase.get_nested_backend")
            and _installed_function(getattr_static(backend, "submit", None), _parallel_backends,
                                    "LokyBackend.submit", (None,))
            and _stock_executor_factory())


def attach_projection_pool(parallel):
    """Use the search's factory for this one stock backend configuration."""
    from ._projection_coverage import _owned_projection_arguments

    if not projection_pool_active() or type(parallel) is not _parallel.Parallel:
        return False
    backend = vars(parallel).get("_backend")
    if not _stock_configuration(parallel, backend):
        return False
    pool = _pool.get()
    original = type(backend).configure
    ordinary_factory = original.__globals__["get_memmapping_executor"]

    def acquire(n_jobs, **arguments):
        # The effective worker count, timeout and native environment are only
        # available here, after Joblib has resolved the caller's configuration.
        vars(backend).pop("_snmf_search_pool", None)
        try:
            private_arguments = _owned_projection_arguments(parallel, n_jobs, arguments)
        except (AttributeError, ImportError):
            private_arguments = None
        if private_arguments is None:
            return ordinary_factory(n_jobs, **arguments)
        workers = pool.acquire(n_jobs, **private_arguments)
        backend._snmf_search_pool = pool
        return workers

    # Keep Joblib's own effective_n_jobs, sequential downgrade, argument
    # handling and native-thread environment. Bind just its executor factory
    # on this call, without altering a Joblib module or the process-wide pool.
    namespace = dict(original.__globals__, get_memmapping_executor=acquire)
    configure = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
    configure.__kwdefaults__ = original.__kwdefaults__
    backend.configure = MethodType(configure, backend)
    pool.backend = backend
    return True


def detach_projection_pool(parallel):
    pool = _pool.get()
    # Parallel may have replaced its backend with a sequential backend.
    backend = pool.backend
    if backend is not None:
        del backend.configure
        vars(backend).pop("_snmf_search_pool", None)
        pool.backend = None


def is_owned_projection_executor(backend, workers):
    pool = vars(backend).get("_snmf_search_pool")
    return (type(pool) is _SearchPool and pool.owner is not None and pool.backend is backend
            and type(workers) is _SearchExecutor and workers is pool.workers
            and getattr_static(workers, "submit") is ProcessPoolExecutor.submit)


def mark_projection_pool_incomplete(backend):
    pool = _pool.get()
    if (pool is not None and backend is not None and pool.backend is backend
            and vars(backend).get("_snmf_search_pool") is pool):
        pool.incomplete = True


def next_projection_candidate():
    pool = _pool.get()
    if pool is not None and pool.incomplete and projection_pool_active():
        pool.close_workers()
