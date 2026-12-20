"""Search-owned Loky processes for stock SPA calibration projections."""

import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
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
    _forward_reducer = vars(_memmapping_reducer).get("ArrayMemmapForwardReducer")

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
        self.prewarm_transport = None
        self.backend = None
        self.workers = None
        self.settings = None
        self.reducer_state = None
        self.incomplete = False

    def close_workers(self):
        workers, self.workers = self.workers, None
        self.prewarm_transport = None
        self.settings = None
        self.reducer_state = None
        self.incomplete = False
        if workers is not None:
            try:
                workers.terminate(kill_workers=bool(workers._flags.broken))
            finally:
                _release_unused_folders(workers._temp_folder_manager)

    @staticmethod
    def _reducer_state(reducers):
        # Compare the objects themselves without calling application equality.
        if type(reducers) is FunctionType:
            try:
                return reducers, reducers.__code__, reducers.__defaults__, reducers.__kwdefaults__
            except Exception:
                pass  # Denied inspection prevents private queue reuse.
        return None

    def _same_reducer_factory(self):
        state = self._reducer_state(executor.get_memmapping_reducers)
        return (state is not None and self.reducer_state is not None
                and all(old is new for old, new in zip(self.reducer_state, state)))

    def _compatible_reducers(self, options):
        if not self._same_reducer_factory():
            return False
        if "prewarm" in options:
            from ._projection_coverage import _array_transport_reducer

            reducer = _array_transport_reducer(self.workers._call_queue)
            return (type(reducer) is _memmapping_reducer.ArrayMemmapForwardReducer
                    and getattr_static(reducer, "_prewarm", None) is False)
        return True

    def verified_prewarm_factory(self, reducer):
        """Match the reducer factory that actually created these workers."""
        return (vars(executor).get("get_memmapping_reducers") is vars(_memmapping_reducer).get("get_memmapping_reducers")
                and type(reducer) is _forward_reducer and _standard_reducers() and self._same_reducer_factory())

    def acquire(self, n_jobs, *, timeout, env, context_id, temp_folder=None, **options):
        settings = (n_jobs, timeout, tuple(env.items()), temp_folder,
                    options.get("max_nbytes"), options.get("mmap_mode"), options.get("verbose"))
        if self.workers is not None and (self.settings != settings or
                                         self.workers._flags.shutdown or self.workers._flags.broken or
                                         not self._compatible_reducers(options)):
            self.close_workers()
        if self.workers is None:
            manager = _memmapping_reducer.TemporaryResourcesManager(temp_folder, context_id)
            try:
                # Joblib resolves this factory after creating the manager.
                reducers = executor.get_memmapping_reducers
                state = self._reducer_state(reducers)
                forward, backward = reducers(
                    temp_folder_resolver=manager.resolve_temp_folder_name,
                    unlink_on_gc_collect=True, **options)
                # The shared factory passes these arguments explicitly. A
                # private executor keeps its own conventional ID of zero.
                workers = _SearchExecutor(
                    RLock(), max_workers=n_jobs, context=None, timeout=timeout, executor_id=0,
                    job_reducers=forward, result_reducers=backward,
                    initializer=None, initargs=(), env=env,
                )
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
            self.reducer_state = state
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


# The backend overrides both defaults, including during recursive executor
# replacement. Recognize that property only for the reviewed forwarding chain.
# Joblib 1.6.0 definitions, LF endings. To review new source, inspect the
# complete definitions including decorators, super() and replacement kwargs.
# Normalize only the two overridden integer timeout declarations.


@lru_cache(maxsize=8)
def _reviewed_module(filename):
    import ast
    from pathlib import Path

    source = Path(filename).read_bytes().replace(b"\r\n", b"\n")
    return (source.splitlines(keepends=True), ast.parse(source, filename),
            compile(source, filename, "exec", dont_inherit=True))


def _normalize_timeout(lines, node, slot):
    """Mask only a verified integer expression in the overridden parameter."""
    import ast
    from tokenize import detect_encoding

    defaults = node.args.defaults
    if slot >= len(defaults):
        return False
    positional = node.args.posonlyargs + node.args.args
    parameter = positional[slot - len(defaults)]
    if parameter.arg != "timeout" or parameter.annotation is not None:
        return False

    # The factory has already bound an exact int, and this call supplies
    # its own timeout. Inspect the syntax without evaluating the default.
    default = defaults[slot]
    # Keep the original byte-for-byte check for bare integer literals,
    # including modules with a different source encoding.
    line = lines[default.lineno - 1]
    if (isinstance(default, ast.Constant) and type(default.value) is int
            and default.lineno == default.end_lineno and line[:default.col_offset].endswith(b"timeout=")
            and line[default.end_col_offset:] == b",\n"):
        lines[default.lineno - 1] = line[:default.col_offset] + b"<timeout>,\n"
        return True

    # AST columns use UTF-8 offsets. A BOM precedes the first line only.
    encoding = detect_encoding(iter(lines).__next__)[0]
    if encoding not in ("utf-8", "ascii") and not (encoding == "utf-8-sig" and parameter.lineno > 1):
        return False
    for part in ast.walk(default):
        if isinstance(part, ast.Constant):
            if type(part.value) is not int:
                return False
        elif not isinstance(part, (ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod,
                                   ast.UAdd, ast.USub, ast.Invert, ast.LShift, ast.RShift,
                                   ast.BitOr, ast.BitAnd, ast.BitXor)):
            return False

    # The AST omits outer grouping parentheses. Only their closing tokens
    # and whitespace can precede the comma. Never hide another parameter.
    start = parameter.lineno - 1
    for index in range(default.end_lineno - 1, node.end_lineno):
        offset = default.end_col_offset if index == default.end_lineno - 1 else 0
        tail, _, comment = lines[index][offset:].removesuffix(b"\n").partition(b"#")
        if not comment.decode("utf-8").expandtabs().isprintable():
            return False
        tail = tail.rstrip(b" \t")
        if tail.removesuffix(b",").strip(b" \t)"):
            return False
        if tail.endswith(b","):
            prefix = lines[start][:parameter.end_col_offset]
            lines[start] = prefix + b"=<timeout>,\n"
            lines[start+1:index+1] = [b""] * (index - start)
            return True
    return False


@lru_cache(maxsize=8)
def _reviewed_definition(filename, qualname, slot, digest):
    import ast
    from hashlib import sha256
    from types import CodeType

    source_lines, node, code = _reviewed_module(filename)
    for part in qualname.split("."):
        node, = (n for n in node.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part)
    lines = list(source_lines)
    if slot is not None and not _normalize_timeout(lines, node, slot):
        return None
    start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    if sha256(b"".join(lines[start-1:node.end_lineno])).hexdigest() != digest:
        return None
    # Compare live code against a fresh compilation of the very same bytes.
    for part in qualname.split("."):
        code, = (c for c in code.co_consts if type(c) is CodeType and c.co_name == part)
    return code


def _forwarding_matches(function, module, name, slot, digest):
    path = vars(module).get("__file__")
    if type(path) is not str or type(function) is not FunctionType or function.__globals__ is not vars(module):
        return False
    reviewed = _reviewed_definition(path, name, slot, digest)
    code = function.__code__
    return code.co_qualname == name and code == reviewed


def _standard_reducers():
    # Only the reviewed reducer factory ignores a residual idle timeout.
    reducers = vars(_memmapping_reducer).get("get_memmapping_reducers")
    return (type(reducers) is FunctionType and reducers.__kwdefaults__ is None
            and _defaults_match(reducers.__defaults__, (None, None, None, 1e6, "r", 0, False, True))
            and _forwarding_matches(reducers, _memmapping_reducer, "get_memmapping_reducers", None,
                                    "8802066e156980cd42063b087f3fa83537d4ac7bae0ef51249ba5059b1d14a40"))


def _explicit_timeouts(factory, constructor, reusable, arguments):
    # Backend configuration can still supply an initializer, its arguments
    # or custom reducers after attachment. Only bypass the ordinary factory
    # for the reviewed arguments that the private pool can handle.
    if any(type(key) is not str or key not in
           ("timeout", "env", "context_id", "temp_folder", "max_nbytes",
            "mmap_mode", "verbose", "context", "idle_worker_timeout", "prewarm") for key in arguments):
        return False
    if "timeout" not in arguments:
        return False
    if "prewarm" in arguments and arguments["prewarm"] is not False:
        return False
    if ("prewarm" in arguments or "idle_worker_timeout" in arguments) and not _standard_reducers():
        return False
    if "idle_worker_timeout" in arguments:
        from math import isfinite

        idle = arguments["idle_worker_timeout"]
        if (type(idle) is not int and type(idle) is not float
                or type(idle) is not type(arguments["timeout"]) or idle != arguments["timeout"]
                or idle <= 0 or (type(idle) is float and not isfinite(idle))):
            return False
    mem, reuse = constructor.__defaults__, reusable.__defaults__
    if (not _defaults_match(mem, (300, None, (), None, None, None), 0)
            or not _defaults_match(reuse, (None, None, 10, False, "auto", None, None, None, (), None), 2)):
        return False
    if mem[0] == 300 and reuse[2] == 10:
        return True
    if type(arguments["timeout"]) is not int:
        return False
    # Changed timeout defaults still require the reviewed constructor.
    init = getattr_static(_SearchExecutor, "__init__", None)
    if (init is not getattr_static(_ReusablePoolExecutor, "__init__", None)
            or not _installed_function(init, reusable_executor, "_ReusablePoolExecutor.__init__",
                                       (None, None, None, 0, None, None, None, (), None))):
        return False
    import builtins
    configure = getattr_static(_parallel_backends.LokyBackend, "configure", None)
    closure = constructor.__closure__
    return (len(MemmappingExecutor.__bases__) == 1 and MemmappingExecutor.__bases__[0] is _ReusablePoolExecutor
            and vars(reusable_executor).get("_ReusablePoolExecutor") is _ReusablePoolExecutor
            and closure is not None and len(closure) == 1 and closure[0].cell_contents is MemmappingExecutor
            and constructor.__builtins__ is vars(builtins) and reusable.__builtins__ is vars(builtins)
            and "dict" not in vars(executor) and "super" not in vars(executor)
            and "dict" not in vars(reusable_executor)
            and _forwarding_matches(configure, _parallel_backends, "LokyBackend.configure", None,
                                    "f1402f95ceeba98e08dfe9223680f4c83f113d87997a0749bf41fc1d22d7ac37")
            and _forwarding_matches(factory, executor, "get_memmapping_executor", None,
                                    "d85ada20169b922a67df66ccb02009ee79173fe07732f7ed2364a9cf07571955")
            and _forwarding_matches(constructor, executor, "MemmappingExecutor.get_memmapping_executor", 0,
                                    "9293531c25ca10c76035805b3c92980bc0443a1879e03f2669f85df2a26eaca9")
            and _forwarding_matches(reusable, reusable_executor, "_ReusablePoolExecutor.get_reusable_executor", 2,
                                    "4f04da5dc0114125aa4cc087af4d26d345b540711765b070e056d1dc9111a26b"))


def _installed_function(function, module, name, defaults=None):
    from ._knn_execution import _installed

    return (_installed(function, module, name) and function.__kwdefaults__ is None
            and _defaults_match(function.__defaults__, defaults))


def _defaults_match(values, defaults, timeout_slot=None):
    if defaults is None:
        return values is None
    # All expected defaults are builtin scalars or the empty tuple. Check
    # types first to avoid calling a user-defined default's equality method.
    return (type(values) is tuple and len(values) == len(defaults)
            and all(type(value) is type(expected) and (i == timeout_slot or value == expected)
                    for i, (value, expected) in enumerate(zip(values, defaults))))


def _stock_executor_factory(arguments, factory=None):
    # Audit hooks can deny access to code, defaults, source or compilation.
    # Failure to inspect never authorizes bypassing the application's factory.
    try:
        return _inspect_executor_factory(arguments, factory)
    except Exception:
        return False


def _inspect_executor_factory(arguments, factory):
    from ._knn_execution import _installed

    # The owned factory bypasses the shared factory chain and its reusable
    # submit method. A customized factory can install worker initialization
    # or serialization hooks, even with ordinary projection arguments.
    if factory is None:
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
            and _installed(constructor.__func__, executor, "MemmappingExecutor.get_memmapping_executor")
            and constructor.__func__.__kwdefaults__ is None
            and type(reusable) is classmethod
            and reusable is getattr_static(_ReusablePoolExecutor, "get_reusable_executor", None)
            and _installed(reusable.__func__, reusable_executor, "_ReusablePoolExecutor.get_reusable_executor")
            and reusable.__func__.__kwdefaults__ is None
            and _explicit_timeouts(factory, constructor.__func__, reusable.__func__, arguments)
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
            and type(vars(_parallel_backends).get("get_memmapping_executor")) is FunctionType
            and vars(_parallel_backends)["get_memmapping_executor"] is vars(executor).get("get_memmapping_executor"))


class _ConfigurationGlobals(dict):
    """Resolve Joblib's factory before Python evaluates its arguments."""

    def __init__(self, original, factory, acquire):
        super().__init__(__builtins__=original.__builtins__)
        self.source = original.__globals__
        self.factory = factory
        self.acquire = acquire

    def __missing__(self, name):
        value = self.source[name]
        if name == "get_memmapping_executor" and value is self.factory:
            return self.acquire
        return value


def attach_projection_pool(parallel):
    """Use the search's factory for this one stock backend configuration."""
    from ._projection_coverage import _owned_projection_arguments

    if not projection_pool_active() or type(parallel) is not _parallel.Parallel:
        return False
    backend = vars(parallel).get("_backend")
    try:
        if not _stock_configuration(parallel, backend):
            return False
    except (AttributeError, ImportError, PermissionError):
        return False
    pool = _pool.get()
    original = type(backend).configure
    ordinary_factory = original.__globals__["get_memmapping_executor"]

    def acquire(n_jobs, **arguments):
        # The effective worker count, timeout and native environment are only
        # available here, after Joblib has resolved the caller's configuration.
        vars(backend).pop("_snmf_search_pool", None)
        pool.prewarm_transport = None
        # Decide at the intercepted call, once the timeout is explicit. Leave
        # application execution outside the boundary for inspection errors.
        private_arguments = None
        try:
            if (getattr_static(type(backend), "configure", None) is original
                    and _stock_executor_factory(arguments, ordinary_factory)):
                private_arguments = _owned_projection_arguments(parallel, n_jobs, arguments, factory=ordinary_factory)
        except (AttributeError, ImportError, PermissionError):
            pass
        if private_arguments is None:
            return ordinary_factory(n_jobs, **arguments)
        workers = pool.acquire(n_jobs, **private_arguments)
        if "prewarm" in private_arguments:
            # Bind the effective option to this configuration, even on reuse.
            # A later edit to backend_kwargs cannot establish this evidence.
            from ._projection_coverage import _array_transport_reducer, _prewarm_sources

            try:
                sources = _prewarm_sources(parallel, backend)
                if sources:
                    queue = getattr_static(workers, "_call_queue", None)
                    pool.prewarm_transport = (queue, _array_transport_reducer(queue), sources)
                elif sources is None:
                    pool.prewarm_transport = False
            except Exception:
                pool.prewarm_transport = False  # Preserve native dispatch without coverage.
        backend._snmf_search_pool = pool
        return workers

    # Keep Joblib's own effective_n_jobs, sequential downgrade, argument
    # handling and native-thread environment. Bind just its executor factory
    # on this call, without altering a Joblib module or the process-wide pool.
    namespace = _ConfigurationGlobals(original, ordinary_factory, acquire)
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
        pool.prewarm_transport = None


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
