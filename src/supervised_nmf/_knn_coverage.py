"""Call-scoped held-out warning coverage for sklearn BallTree distance callbacks."""

from contextlib import contextmanager
from contextvars import ContextVar
from dis import get_instructions
from functools import lru_cache
from importlib.machinery import ModuleSpec, SourcelessFileLoader
from inspect import getattr_static
import os
from pathlib import Path
import sys
import threading
from _thread import get_ident
from threading import local
from types import BuiltinFunctionType, CodeType, FunctionType, GetSetDescriptorType, MethodType, MethodWrapperType, ModuleType

from joblib import Parallel as JoblibParallel, _parallel_backends as backends, parallel
import numpy as np
from sklearn.metrics import _dist_metrics
from sklearn.neighbors import KNeighborsClassifier, _ball_tree, _base, _classification
from sklearn.utils.parallel import Parallel as SklearnParallel

from ._projection_coverage import _current_owner, _includes_owner


_scopes = ContextVar("supervised_nmf_knn_warning_coverage", default=())
_KNN_TAGS = getattr_static(KNeighborsClassifier, "__sklearn_tags__")
_CURRENT_THREAD = threading.current_thread
_QUERY_CODE = {}


def _observe(function, /, *args, fallback=None):
    """An unavailable diagnostic cannot change the operation being reported."""
    try:
        return function(*args)
    except Exception:
        return fallback


def _declaration_code(function):
    # Resolve installed declarations once. Failure reporting never reads a
    # live frame or a function's audited __code__ attribute.
    if type(function) is FunctionType:
        try:
            return function.__code__
        except Exception:
            return None
    return None


_PARALLEL_CALLS = tuple(_declaration_code(getattr_static(cls, "__call__"))
                        for cls in (SklearnParallel, JoblibParallel))


def _process_accessors():
    # Capture the accessors already loaded by Joblib. Reading __code__ during
    # prediction can invoke an application audit hook before the native vote.
    process = sys.modules.get("multiprocessing.process")
    if type(process) is not ModuleType:
        return None
    fields = vars(process)
    base = fields.get("BaseProcess")
    daemon = getattr_static(base, "daemon", None) if type(base) is type else None
    current = fields.get("current_process")
    if type(daemon) is not property or any(type(fn) is not FunctionType or fn.__globals__ is not fields
                                           for fn in (current, daemon.fget)):
        return None
    current_code = _declaration_code(current)
    daemon_code = _declaration_code(daemon.fget)
    if current_code is None or daemon_code is None:
        return None
    return current, current_code, daemon.fget, daemon_code


_PROCESS_ACCESSORS = _observe(_process_accessors)


def _scheduler_declarations():
    # Joblib has already imported the scheduler. Capture its Python functions
    # before prediction so an audit hook need not grant __code__ access while
    # an application is running. Optional psutil is never imported here.
    declarations = {}

    def remember(name, function):
        code = _declaration_code(function)
        if code is not None:
            declarations[name] = (function, code)

    context = sys.modules.get("joblib.externals.loky.backend.context")
    if type(context) is ModuleType:
        for name in ("cpu_count", "_cpu_count_user", "_cpu_count_affinity", "_cpu_count_cgroup"):
            remember(name, vars(context).get(name))
    method = getattr_static(backends.ParallelBackendBase, "in_main_thread", None)
    if type(method) is staticmethod:
        remember("ParallelBackendBase.in_main_thread", method.__func__)
    public = sys.modules.get("psutil")
    windows = sys.modules.get("psutil._pswindows")
    if type(public) is ModuleType and type(windows) is ModuleType:
        process, platform = vars(public).get("Process"), vars(windows).get("Process")
        if type(process) is type and type(platform) is type:
            remember("Process.cpu_affinity", getattr_static(process, "cpu_affinity", None))
            getter = getattr_static(platform, "cpu_affinity_get", None)
            remember("wrap_exceptions.<locals>.wrapper", getter)
            remember("Process.cpu_affinity_get", getattr_static(getter, "__wrapped__", None))
    return declarations


_SCHEDULER_DECLARATIONS = _observe(_scheduler_declarations, fallback={})


def _scheduler_function(function, module, name):
    from ._neighbors import _installed_query_code

    captured = _SCHEDULER_DECLARATIONS.get(name)
    return (captured is not None and function is captured[0] and function.__globals__ is vars(module)
            and captured[1] == _installed_query_code(module, all_definitions=True).get(name))


class _Coverage:
    __slots__ = ("owner", "potentially_incomplete", "unverified_attribution")

    def __init__(self, owner):
        self.owner = owner
        self.potentially_incomplete = False
        self.unverified_attribution = False

    def add_diagnostics(self, diagnostics):
        if self.potentially_incomplete:
            diagnostics.pop("knn_worker_warning_attribution", None)
            diagnostics["knn_worker_warning_coverage"] = "potentially_incomplete"
        elif self.unverified_attribution and "knn_worker_warning_coverage" not in diagnostics:
            diagnostics["knn_worker_warning_attribution"] = "unverified"


@contextmanager
def knn_warning_coverage(owner):
    """Observe reached stock KNN query operations in the evaluation's calling context."""
    receipt = _Coverage(owner)
    parents = tuple(scope for scope in _scopes.get() if _includes_owner(scope.owner, receipt.owner))
    token = _scopes.set((*parents, receipt))
    try:
        yield receipt
    finally:
        receipt.owner = None
        _scopes.reset(token)


def _distance_counter(tree):
    # The fitted tree owns the metric, including when fit adopted another index.
    # Calling the immutable extension descriptor directly reads four array
    # references, scalar metadata and the metric. It never calls the distance,
    # serializes the tree, or invokes an application-defined __getstate__.
    from ._knn_execution import _class_field

    cls = type(tree)
    if type(cls) is not type or _class_field(cls, "__getattribute__") is not object.__getattribute__:
        return None
    for suffix in ("64", "32"):
        binary = vars(_ball_tree).get("BinaryTree" + suffix)
        concrete = vars(_ball_tree).get("BallTree" + suffix)
        metric = vars(_dist_metrics).get("PyFuncDistance" + suffix)
        if (type(binary) is not type or type(concrete) is not type or type(metric) is not type
                or not all(t.__flags__ & (1 << 8) for t in (binary, concrete, metric))
                or concrete not in cls.__mro__
                or binary not in concrete.__mro__):
            continue
        query = vars(binary).get("query")
        read = vars(binary).get("__getstate__")
        if query is None or read is None or getattr_static(tree, "query", None) is not query:
            return None
        try:
            state = read(tree)
        except (AttributeError, BufferError, TypeError, ValueError):
            return None
        if type(state) is tuple and len(state) == 13 and type(state[10]) is int and type(state[11]) is metric:
            # The immutable state descriptor already supplies the counter.
            # Calling get_n_calls would add a diagnostic warning in sklearn 1.10.
            return read, state[10]
    return None


@lru_cache(maxsize=2)
def _bytecode_methods(module):
    # A bytecode-only installation can identify the same method bodies without
    # trusting mutable function names or invoking a registered loader's hooks.
    fields = vars(module)
    spec, path = fields.get("__spec__"), fields.get("__file__")
    if type(spec) is not ModuleSpec or type(path) is not str or not path.endswith(".pyc"):
        return {}
    loader = vars(spec).get("loader")
    origin = vars(spec).get("origin")
    if type(loader) is not SourcelessFileLoader or type(origin) is not str or origin != path:
        return {}
    loader_path = vars(loader).get("path")
    if type(loader_path) is not str or loader_path != path or not Path(path).is_absolute():
        return {}
    try:
        if not Path(path).is_file():
            return {}
        code = SourcelessFileLoader(module.__name__, path).get_code(module.__name__)
    except (ImportError, OSError, EOFError, TypeError, ValueError):
        return {}
    if type(code) is not CodeType:
        return {}
    return {item.co_qualname: item for cls in code.co_consts if type(cls) is CodeType
            for item in cls.co_consts if type(item) is CodeType}


def _stock_function(function, module, name):
    from ._neighbors import _capture_query_function

    captured = []
    if _capture_query_function(function, module, name, [], captured):
        _QUERY_CODE[name] = captured[0][1]
        return True
    if (type(function) is not FunctionType or function.__globals__ is not vars(module)
            or function.__code__ != _bytecode_methods(module).get(name) or function.__kwdefaults__ is not None):
        return False
    defaults = function.__defaults__
    if name == "KNeighborsMixin.kneighbors":
        valid = (type(defaults) is tuple and len(defaults) == 3
                 and defaults[0] is None and defaults[1] is None and defaults[2] is True)
    else:
        valid = defaults is None
    if valid:
        _QUERY_CODE[name] = _bytecode_methods(module)[name]
    return valid


def _stock_operation(head, operation, method, delegated):
    from ._knn_execution import _class_field, _INSTANCE_DICT

    if _class_field(type(head), "__getattribute__") is not object.__getattribute__:
        return False
    state = _INSTANCE_DICT.__get__(head, type(head))
    if operation in state or "kneighbors" in state:
        return False
    # Qualify just the public method that will run and its neighbor query.
    # An unrelated override can exist on the same otherwise ordinary head.
    if delegated:
        # The caller established this ordinary wrapper's delegation to the leaf.
        function = getattr_static(head, operation, None)
    elif type(method) is MethodType and method.__self__ is head:
        function = method.__func__
    else:
        return False
    if operation != "kneighbors":
        if not _stock_function(function, _classification, "KNeighborsClassifier." + operation):
            return False
        neighbors = getattr_static(head, "kneighbors", None)
    else:
        neighbors = function
    return _stock_function(neighbors, _base, "KNeighborsMixin.kneighbors")


def _process_backend(jobs):
    from ._knn_execution import _count, _stock_scheduler, _UNKNOWN

    defaults = parallel.default_parallel_config
    storage = parallel._backend
    if type(defaults) is not dict or type(storage) is not local:
        return None
    config = getattr(storage, "config", defaults)
    if type(config) is not dict or config is defaults:
        return None
    # sklearn's local prefer="threads" wins unless a process backend is
    # explicitly active. A shared-memory requirement still displaces it.
    backend = config.get("backend")
    cls = type(backend)
    if ((cls is not backends.LokyBackend and cls is not backends.MultiprocessingBackend)
            or not _stock_scheduler(cls) or backends.mp is None):
        return None
    if any(name in vars(backend) for name in (
            "effective_n_jobs", "configure", "submit", "in_main_thread", "supports_sharedmem", "uses_threads")):
        return None
    require = config.get("require")
    if require is not None and require is not defaults.get("require"):
        return None
    if jobs is None:
        jobs = _count(config.get("n_jobs"))
        if jobs is _UNKNOWN or jobs in (None, 0, 1):
            return None
    return backend, jobs


def _plain_feature_names(names):
    return (names is None or (type(names) is np.ndarray and names.ndim == 1
            and (names.dtype.kind == "U" or (names.dtype.kind == "O"
                 and all(type(name) is str or type(name) is np.str_ for name in names)))))


def _plain_instance_state(obj):
    # Native fittedness and feature checks can iterate these keys. A mapping
    # or key subclass can run application code even during an observer's get.
    from ._knn_execution import _class_field

    getter = _class_field(type(obj), "__dict__")
    if type(getter) is not GetSetDescriptorType or getter.__name__ != "__dict__":
        return None
    try:
        mapping = getter.__get__(obj, type(obj))
    except TypeError:
        return None
    return mapping if type(mapping) is dict and all(type(key) is str for key in mapping) else None


def _plain_frame_index(index, pandas, *, columns):
    if not columns and any(type(index) is vars(pandas).get(name) for name in (
            "RangeIndex", "DatetimeIndex", "TimedeltaIndex", "PeriodIndex",
            "MultiIndex", "CategoricalIndex", "IntervalIndex")):
        # Numeric validation reads the feature names. Stock pandas adapters
        # can carry this row index through by position without comparing labels.
        return True
    if type(index) is not vars(pandas).get("Index"):
        return False
    state = _plain_instance_state(index)
    if state is None:
        return False
    data = state.get("_data")
    if type(data) is np.ndarray:
        return not columns or _plain_feature_names(data)
    if not columns:
        arrays = vars(pandas).get("arrays")
        return arrays is not None and any(type(data) is vars(arrays).get(name) for name in (
            "ArrowExtensionArray", "ArrowStringArray", "BooleanArray", "Categorical", "DatetimeArray",
            "FloatingArray", "IntegerArray", "IntervalArray", "NumpyExtensionArray", "PeriodArray",
            "SparseArray", "StringArray", "TimedeltaArray"))
    return any(module is not None and type(data) is vars(module).get(name) for module, name in (
        (sys.modules.get("pandas.core.arrays.string_"), "StringArray"),
        (sys.modules.get("pandas.core.arrays.string_arrow"), "ArrowStringArray")))


def _stock_pandas_query_frame(cls):
    """Check the public numeric conversion path without constructing a frame."""
    from ._knn_execution import _class_field, _installed, _MISSING

    generic = sys.modules.get("pandas.core.generic")
    frame = sys.modules.get("pandas.core.frame")
    properties = sys.modules.get("pandas._libs.properties")
    if (any(type(module) is not ModuleType for module in (frame, generic, properties))
            or type(cls) is not type or cls is not vars(frame).get("DataFrame")
            or _class_field(cls, "__getattribute__") is not object.__getattribute__):
        return False
    for name, axis in (("columns", 0), ("index", 1)):
        field = _class_field(cls, name)
        if type(field) is not vars(properties).get("AxisProperty") or field.axis != axis:
            return False
    for name, module, owner in (("dtypes", generic, "NDFrame"), ("_values", frame, "DataFrame"),
                                ("values", frame, "DataFrame"), ("shape", frame, "DataFrame")):
        field = _class_field(cls, name)
        if type(field) is not property or not _installed(field.fget, module, owner + "." + name):
            return False
    return (all(_class_field(cls, name) is _MISSING for name in ("__array_interface__", "__array_struct__"))
            and _installed(_class_field(cls, "__array__"), generic, "NDFrame.__array__")
            and _installed(_class_field(cls, "__getattr__"), generic, "NDFrame.__getattr__")
            and _installed(_class_field(cls, "to_numpy"), frame, "DataFrame.to_numpy"))


def _plain_query_input(X):
    if type(X) is np.ndarray:
        return X.dtype.kind in "buif"
    # Exact pandas NumPy blocks and ordinary string column indexes. Inspect
    # the storage without requesting dtypes or converting extension arrays.
    pandas = sys.modules.get("pandas")
    if (type(pandas) is not ModuleType or type(X) is not vars(pandas).get("DataFrame")
            or not _stock_pandas_query_frame(type(X))):
        return False
    state = _plain_instance_state(X)
    if state is None or any(
            key not in ("_mgr", "_attrs", "_flags", "_item_cache", "_is_copy") for key in state):
        return False
    # DataFrame operations may propagate attrs by copying application objects.
    attrs = state.get("_attrs")
    flags_module = sys.modules.get("pandas.core.flags")
    if (type(attrs) is not dict or any(type(key) is not str or not any(
            type(value) is cls for cls in (type(None), bool, int, float, str, bytes))
            for key, value in attrs.items()) or flags_module is None
            or type(state.get("_flags")) is not vars(flags_module).get("Flags")):
        return False
    manager = state.get("_mgr")
    internals = sys.modules.get("pandas.core.internals.managers")
    blocks = sys.modules.get("pandas.core.internals.blocks")
    if internals is None or type(manager) is not vars(internals).get("BlockManager") or blocks is None:
        return False
    stored_blocks = manager.blocks
    if type(stored_blocks) is not tuple or any(
            type(block) is not vars(blocks).get("NumpyBlock") or type(block.values) is not np.ndarray
            or block.values.dtype.kind not in "buif" for block in stored_blocks):
        return False
    axes = manager.axes
    return ((type(axes) is list or type(axes) is tuple) and len(axes) == 2
            and _plain_frame_index(axes[0], pandas, columns=True)
            and _plain_frame_index(axes[1], pandas, columns=False))


def _plain_knn_string_comparison(value):
    from ._knn_execution import _class_field

    # These CPython method types decline string comparison before comparing
    # functions or owners. Check type identity without consulting a metaclass.
    return (any(type(value) is kind for kind in (str, np.str_, MethodType, BuiltinFunctionType, MethodWrapperType))
            or _class_field(type(value), "__eq__") is object.__eq__)


def _plain_query_fields(head, operation):
    from ._knn_execution import _count, _stored, _MISSING, _UNKNOWN

    # Stock predict compares the vote with "uniform" before the tree runs.
    # Tags and kneighbors also compare the metric and fitted counts. User
    # comparison hooks here can submit independent jobs, even on a failed call.
    for name in (("metric",) if operation == "kneighbors" else ("metric", "weights")):
        value = _stored(head, name)
        if value is _UNKNOWN or value is _MISSING:
            return False
        if not _plain_knn_string_comparison(value):
            return False
    if (getattr_static(head, "__sklearn_is_fitted__", None) is not None
            or getattr_static(head, "__sklearn_tags__", None) is not _KNN_TAGS
            or not _plain_feature_names(getattr_static(head, "feature_names_in_", None))
            or any(_count(_stored(head, name)) is _UNKNOWN for name in
                   ("n_features_in_", "n_neighbors", "n_samples_fit_"))):
        return False
    if operation == "predict_proba":
        params = _stored(head, "metric_params")
        if params is not None and type(params) is not dict:
            return False
        metric = _stored(head, "metric")
        if (type(metric) is str or type(metric) is np.str_) and metric == "minkowski":
            p = _stored(head, "p")
            if ((type(p) is not int and type(p) is not float)
                    or (params is not None and any(type(key) is not str for key in params))):
                return False
    return True


def _start_query(estimator, operation, method, qualify_delegation, X, qualify_input):
    from ._knn_execution import _count, _stored, _text, _UNKNOWN

    if (type(operation) is not str or operation not in ("predict", "predict_proba", "kneighbors")
            or _text(_stored(estimator, "_fit_method")) != "ball_tree"):
        return None
    jobs = _count(_stored(estimator, "n_jobs"))
    if jobs is _UNKNOWN or jobs in (0, 1):
        return None
    scheduling = _process_backend(jobs)
    if scheduling is None:
        return None
    tree = _stored(estimator, "_tree")
    counter = _distance_counter(tree)
    if counter is None:
        return None
    backend, jobs = scheduling
    previous = getattr_static(backend, "parallel", None)
    try:
        delegation = None if qualify_delegation is None else qualify_delegation()
        if delegation != "unverified" and not _stock_operation(estimator, operation, method, delegation is not None):
            if delegation is None:
                return None
            delegation = "unverified"
        if delegation != "unverified":
            plain_input = _plain_query_input(X) or (qualify_input is not None and qualify_input(X))
            if not plain_input or not _plain_query_fields(estimator, operation):
                delegation = "unverified"
        inline = None if delegation == "unverified" else _known_inline(backend, jobs)
    except Exception:
        # The stored Python-distance tree and its backend were observable.
        # A later nonempty assignment can still support the informational note.
        delegation, inline = "unverified", None
    observation = backend, previous, jobs, inline, tree, counter
    return observation, delegation


def _linux_quota_files_absent():
    # Stock Loky uses v2 cpu.max, or the v1 quota and period together. The
    # native CPython stat call can establish that those records are absent.
    # Opening a present record again would deliver an extra application
    # audit event; its contents and the effective width remain unknown.
    stat = vars(os).get("stat")
    if type(stat) is not BuiltinFunctionType or stat.__self__ is not sys.modules.get("posix") or stat.__name__ != "stat":
        return False

    def exists(path):
        try:
            stat(path)
        except FileNotFoundError:
            return False
        return True

    try:
        return (not exists("/sys/fs/cgroup/cpu.max")
                and not (exists("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
                         and exists("/sys/fs/cgroup/cpu/cpu.cfs_period_us")))
    except OSError:
        return False


def _windows_cpu_affinity():
    # Stock psutil supplies a 64-bit process mask on Windows. Do not import
    # it or invoke its application's Python-level process/affinity hooks.
    public = sys.modules.get("psutil")
    windows = sys.modules.get("psutil._pswindows")
    extension = sys.modules.get("psutil._psutil_windows")
    if any(type(module) is not ModuleType for module in (public, windows, extension)):
        return None
    process = vars(public).get("Process")
    platform_process = vars(windows).get("Process")
    if type(process) is not type or type(platform_process) is not type:
        return None
    getter = getattr_static(platform_process, "cpu_affinity_get", None)
    native = vars(extension).get("proc_cpu_affinity_get")
    getpid = vars(os).get("getpid")
    if (not _scheduler_function(getattr_static(process, "cpu_affinity", None), public, "Process.cpu_affinity")
            or not _scheduler_function(getter, windows, "wrap_exceptions.<locals>.wrapper")
            or not _scheduler_function(getattr_static(getter, "__wrapped__", None), windows, "Process.cpu_affinity_get")
            or type(native) is not BuiltinFunctionType or native.__self__ is not extension
            or native.__name__ != "proc_cpu_affinity_get"
            or type(getpid) is not BuiltinFunctionType or getpid.__self__ is not sys.modules.get("nt")
            or getpid.__name__ != "getpid"):
        return None
    try:
        return native(getpid()).bit_count()
    except OSError:
        return None


def _negative_width_capped(jobs):
    # Stock Loky resolves max(1, cpu_count() + 1 + jobs). An upper bound
    # can prove a serial query immediately. Proving a multiworker width
    # requires accounting for all three limits: user cap, affinity, quota.
    context = sys.modules.get("joblib.externals.loky.backend.context")
    if (type(context) is not ModuleType or vars(context).get("os") is not os
            or not _scheduler_function(vars(backends).get("cpu_count"), context, "cpu_count")
            or not all(_scheduler_function(vars(context).get(name), context, name) for name in
                       ("_cpu_count_user", "_cpu_count_affinity", "_cpu_count_cgroup"))):
        return None
    env = os.environ
    if type(env) is not os._Environ:
        return None
    data = getattr_static(env, "_data", None)
    if type(data) is not dict:
        return None
    cap = data.get("LOKY_MAX_CPU_COUNT" if os.name == "nt" else b"LOKY_MAX_CPU_COUNT")
    if cap is not None:
        if type(cap) not in (str, bytes):
            return None
        try:
            cap = max(int(cap), 1)
        except ValueError:
            return None
        if cap <= -jobs:
            return True
    native_os = sys.modules.get(os.name)
    count = vars(os).get("cpu_count")
    if type(count) is not BuiltinFunctionType or count.__self__ is not native_os or count.__name__ != "cpu_count":
        return None
    cpus = count() or 1
    if cap is not None:
        cpus = min(cpus, cap)
    if cpus <= -jobs:
        return True
    if sys.platform == "win32":
        maximum = vars(context).get("_MAX_WINDOWS_WORKERS")
        if type(maximum) is not int:
            return None
        cpus = min(cpus, maximum)
        if cpus <= -jobs:
            return True
        affinity = _windows_cpu_affinity()
        return None if affinity is None else min(cpus, affinity) <= -jobs
    if sys.platform != "linux":
        return None
    affinity = vars(os).get("sched_getaffinity")
    if (type(affinity) is not BuiltinFunctionType or affinity.__self__ is not native_os
            or affinity.__name__ != "sched_getaffinity"):
        return None
    try:
        cpus = min(cpus, len(affinity(0)))
    except (OSError, NotImplementedError):
        return None
    if cpus <= -jobs:
        return True
    return False if _linux_quota_files_absent() else None


def _process_forces_inline(backend):
    # Both Joblib backends consult multiprocessing's current process. Read
    # the fields used by the stock accessors without calling user hooks.
    from ._knn_execution import _class_field, _MISSING, _UNKNOWN
    from ._neighbors import _installed_query_code

    mp = sys.modules.get("multiprocessing")
    process = sys.modules.get("multiprocessing.process")
    if (_PROCESS_ACCESSORS is None or type(mp) is not ModuleType or type(process) is not ModuleType
            or vars(backends).get("mp") is not mp):
        return _UNKNOWN
    current_fn, current_code, getter, daemon_code = _PROCESS_ACCESSORS
    current = vars(process).get("_current_process")
    cls = type(current)
    if (current_fn is not vars(mp).get("current_process") or current_fn is not vars(process).get("current_process")
            or current_fn.__globals__ is not vars(process)
            or _class_field(cls, "__getattribute__") is not object.__getattribute__
            or _class_field(cls, "_config") is not _MISSING):
        return _UNKNOWN
    daemon = _class_field(cls, "daemon")
    if type(daemon) is not property or daemon.fget is not getter:
        return _UNKNOWN
    installed = _installed_query_code(process, all_definitions=True)
    if current_code != installed.get("current_process") or daemon_code != installed.get("BaseProcess.daemon"):
        return _UNKNOWN
    state = _plain_instance_state(current)
    config = None if state is None else state.get("_config")
    if type(config) is not dict or any(type(key) is not str for key in config):
        return _UNKNOWN
    flag = config.get("daemon", False)
    if type(flag) is not bool:
        return _UNKNOWN
    if flag or type(backend) is not backends.MultiprocessingBackend:
        return flag
    executor = sys.modules.get("joblib.externals.loky.process_executor")
    if type(executor) is not ModuleType or vars(backends).get("process_executor") is not executor:
        return _UNKNOWN
    depth = vars(executor).get("_CURRENT_DEPTH")
    return depth > 0 if type(depth) is int else _UNKNOWN


def _known_inline(backend, jobs):
    from ._knn_execution import _UNKNOWN

    process_fallback = _process_forces_inline(backend)
    if process_fallback is not False:
        return process_fallback
    width = _negative_width_capped(jobs) if jobs < 0 else False
    if width is True:
        return width
    # Both stock process backends fall back to the caller in a nested
    # worker thread. Read the thread registry without calling Joblib's
    # scheduling hooks a second time or emitting their fallback warning.
    level = getattr_static(backend, "nesting_level", None)
    if type(level) is int and level == 0:
        return width
    if type(level) is not int or vars(backends).get("threading") is not threading:
        return _UNKNOWN

    method = getattr_static(backend, "in_main_thread", None)
    active = vars(threading).get("_active")
    if (type(method) is not staticmethod
            or not _scheduler_function(method.__func__, backends, "ParallelBackendBase.in_main_thread")
            or vars(threading).get("current_thread") is not _CURRENT_THREAD or type(active) is not dict):
        return _UNKNOWN
    # Joblib tests the main-thread class. Timer and application Thread
    # subclasses receive the same fallback as a stock executor thread.
    active = active.copy()
    if all(type(key) is int for key in active):
        current = active.get(get_ident())
        main_class = vars(threading).get("_MainThread")
        if current is not None and type(main_class) is type:
            bases = type.__dict__["__mro__"].__get__(type(current))
            return width if any(base is main_class for base in bases) else True
    return _UNKNOWN


def _new_process_task_count(backend, previous):
    dispatch = getattr_static(backend, "parallel", None)
    kind = type(dispatch)
    if dispatch is previous or (kind is not SklearnParallel and kind is not JoblibParallel):
        return None
    width = getattr_static(dispatch, "_cached_effective_n_jobs", None)
    tasks = getattr_static(dispatch, "n_dispatched_tasks", None)
    if (getattr_static(dispatch, "_backend", None) is backend and type(width) is int and width >= 2
            and type(tasks) is int and tasks >= 0):
        return tasks
    return None


@lru_cache(maxsize=32)
def _call_sites(code):
    """Map source-positioned calls to the names in their expressions."""
    instructions = tuple(get_instructions(code))
    sites = {}
    for i, call in enumerate(instructions):
        if not call.opname.startswith("CALL") or call.positions is None:
            continue
        line, end_line, column, end_column = call.positions
        if None in (line, end_line, column, end_column):
            continue
        names = set()
        for load in instructions[:i]:
            if not load.opname.startswith("LOAD") or load.positions is None:
                continue
            start, stop, left, right = load.positions
            if (None in (start, stop, left, right) or (start, left) < (line, column)
                    or (stop, right) > (end_line, end_column)):
                continue
            if type(load.argval) is str and load.opname != "LOAD_CONST":
                names.add(load.argval)
            elif load.opname.startswith("LOAD_FAST") and type(load.argval) is tuple:
                # CPython 3.13+ can combine two local loads.
                names.update(name for name in load.argval if type(name) is str)
            if type(load.argval) is CodeType and load.argval.co_name == "<genexpr>":
                names.update(load.argval.co_names)
        # A traceback may point to one of the CALL's inline caches.
        end = instructions[i + 1].offset if i + 1 < len(instructions) else call.offset + 2
        for offset in range(call.offset, end, 2):
            sites[line, offset] = frozenset(names)
    vote = next((offset for (_, offset), names in sites.items() if "_get_weights" in names), None)
    launch = next((offset for (_, offset), names in sites.items() if "_get_outputs" in names), None)
    return sites, vote, launch


def _query_failure_stage(error, operation, route):
    # Propagation into run_knn_query anchors the next node at the known
    # callable. Advance only at an installed delegation call, never by
    # searching arbitrary application frames for a familiar line number.
    outer = BaseException.__traceback__.__get__(error)
    if outer is None:
        return None
    tb = outer.tb_next
    prefix = route() if route is not None else ()
    if operation != "kneighbors":
        prefix = (*prefix, (_QUERY_CODE.get("KNeighborsClassifier." + operation), "prediction"))
    chain = (*prefix, (_QUERY_CODE.get("KNeighborsMixin.kneighbors"), ("Parallel", "_tree", "query")),
             (_PARALLEL_CALLS[0], ("__call__",)), (_PARALLEL_CALLS[1], "dispatch"))
    for code, required in chain:
        if tb is None or code is None:
            return None
        sites, vote, launch = _call_sites(code)
        names = sites.get((tb.tb_lineno, tb.tb_lasti), ())
        if required == "prediction":
            # Both stock classification methods obtain neighbors before the
            # voting block. This includes errors in a later voting reduction.
            if vote is not None and tb.tb_lasti >= vote:
                return "vote"
            required = ("kneighbors",)
        elif required == "dispatch":
            # Joblib also calls list(output) in its inline branch, before
            # constructing the parallel result iterator with _get_outputs.
            return ("process" if launch is not None and tb.tb_lasti > launch
                    and "list" in names and "output" in names else None)
        if not all(name in names for name in required):
            return None
        tb = tb.tb_next
    return None


def _worker_evidence(observation, estimator, completed, delegation, error, operation, failure_route, tasks):
    from ._knn_execution import _stored, _UNKNOWN

    backend, _, jobs, inline_before, tree, (read_state, before) = observation
    if delegation == "unverified" or inline_before is _UNKNOWN:
        # A transform can change and restore the stored worker width. Only
        # the actual new assignment is described by this informational note.
        return "unverified" if tasks else None
    inline = inline_before
    if jobs < 0 or inline_before:
        inline_after = _known_inline(backend, jobs)
        if inline_after is _UNKNOWN:
            return "unverified" if tasks else None
        if inline_before is not inline_after:
            inline = None
    local_distance = read_state(tree)[10] != before
    if completed and inline is None:
        # A caller-side vote can reset and restore any prior tree count.
        # Its final value cannot locate a query of unresolved worker width.
        return "unverified" if tasks else None
    # A vote can replace the original job with an empty one. Its new
    # multiworker assignment still corroborates a completed, recognized
    # query. An unchanged zero alone also fits an inline query and reset.
    if (completed and not inline and not local_distance and (before != 0 or tasks is not None)
            and _stored(estimator, "_tree") is tree):
        return "potentially_incomplete"
    if not completed:
        # A parent vote can replace the real job with an empty assignment
        # before it raises. Inspect the actual failure path before discarding
        # that evidence. An empty job alone cannot support attribution.
        if inline:
            return None
        try:
            stage = _query_failure_stage(error, operation, failure_route)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            # Missing or unsupported interpreter metadata cannot replace
            # the original exception or establish distance ownership.
            stage = None
        if stage == "process":
            return "potentially_incomplete"
        if stage == "vote" and inline is False and (tasks is not None or (before != 0 and not local_distance)):
            return "potentially_incomplete"
        return "unverified" if tasks else None
    if not tasks:
        return None
    if delegation == "stock_with_upstream_workers":
        return "unverified" if not inline else None
    return None if inline else "potentially_incomplete"


def run_knn_query(estimator, operation, method, X, *, invoke=None, qualify_delegation=None, qualify_input=None,
                  failure_route=None):
    """Run the already-bound public operation once and qualify its worker evidence."""
    scopes = _scopes.get()
    prepared = None
    if (scopes and _observe(issubclass, type(estimator), KNeighborsClassifier)
            and not all(scope.potentially_incomplete for scope in scopes)):
        prepared = _observe(_start_query, estimator, operation, method, qualify_delegation, X, qualify_input)
    if prepared is None:
        return method(X) if invoke is None else invoke(method, X)
    observation, delegation = prepared
    owner = _observe(_current_owner)

    def record(completed, error=None):
        backend, previous = observation[:2]
        tasks = _observe(_new_process_task_count, backend, previous)
        evidence = _observe(_worker_evidence, observation, estimator, completed, delegation, error, operation,
                            failure_route, tasks, fallback="unverified" if tasks else None)
        if evidence is not None and owner is not None:
            for scope in scopes:
                if _includes_owner(scope.owner, owner):
                    if evidence == "unverified":
                        scope.unverified_attribution = True
                    else:
                        scope.potentially_incomplete = True

    try:
        result = method(X) if invoke is None else invoke(method, X)
    except Exception as error:
        _observe(record, False, error)
        raise
    _observe(record, True)
    return result
