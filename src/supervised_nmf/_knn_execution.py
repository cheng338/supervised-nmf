"""Preflight scikit-learn KNN dispatch on runtimes with global warning filters."""

import builtins
import copyreg
import os
import re
import site
import sys
import sysconfig
import warnings
from abc import ABCMeta
from functools import lru_cache
from importlib.machinery import (
    BYTECODE_SUFFIXES, EXTENSION_SUFFIXES, SOURCE_SUFFIXES, ExtensionFileLoader,
    FileFinder, FrozenImporter, ModuleSpec, SourceFileLoader, SourcelessFileLoader,
)
from inspect import getattr_static
from itertools import chain
from pathlib import Path
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType
from zipimport import ZipImportError, zipimporter

import numpy as np
from joblib import parallel
from joblib import _parallel_backends as backends
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.neighbors import KNeighborsClassifier, _base as neighbors_base
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ._concurrency import ConcurrentOperationError


_UNKNOWN = object()
_MISSING = object()
_USE_LOKY = object()
_INSTANCE_DICT = getattr_static(BaseEstimator, "__dict__", None)
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_NAMESPACE = type.__dict__["__dict__"]
_PROCESS = (backends.LokyBackend, backends.MultiprocessingBackend)
_BUILTINS = (*_PROCESS, backends.ThreadingBackend, backends.SequentialBackend)
_NUMPY_COUNTS = tuple(np.dtype(code).type for code in "bBhHiIlLqQpP")
_SCHEDULING_HOOKS = ("effective_n_jobs", "configure", "submit")
_SCHEDULER_META_FIELDS = (*_SCHEDULING_HOOKS, "__dict__", "__getattribute__")
_STOCK_SCHEDULING = {
    cls: tuple(getattr_static(cls, name, _UNKNOWN) for name in _SCHEDULING_HOOKS) for cls in _BUILTINS
}


def _class_field(cls, name):
    """Read the declaration used by instance lookup, bypassing metaclass accessors."""
    for base in _TYPE_MRO.__get__(cls):
        namespace = _TYPE_NAMESPACE.__get__(base)
        if name in namespace:
            return namespace[name]
    return _MISSING


def _stored(obj, name):
    """Read a fitted field with normal descriptor precedence, without calling Python accessors."""
    cls = type(obj)
    if (type(cls) not in (type, ABCMeta)
            or _class_field(cls, "__getattribute__") is not object.__getattribute__):
        return _UNKNOWN
    field = _class_field(cls, name)
    if type(field) is MemberDescriptorType:
        try:
            return field.__get__(obj, cls)
        except TypeError:
            return _UNKNOWN
        except AttributeError:
            pass
    elif field is not _MISSING and (
            _class_field(type(field), "__set__") is not _MISSING
            or _class_field(type(field), "__delete__") is not _MISSING):
        return _UNKNOWN
    else:
        # Static lookup on an instance can discard all stored fields when any
        # base re-exports or shadows __dict__. Read sklearn's native storage
        # directly, including when the subclass provides a dictionary view.
        if type(_INSTANCE_DICT) is not GetSetDescriptorType or _INSTANCE_DICT.__name__ != "__dict__":
            return _UNKNOWN
        try:
            values = _INSTANCE_DICT.__get__(obj, cls)
        except TypeError:
            return _UNKNOWN
        if type(values) is not dict:
            return _UNKNOWN
        if name in values:
            return values[name]
        if field is not _MISSING:
            return field if _class_field(type(field), "__get__") is _MISSING else _UNKNOWN
    return _MISSING if _class_field(cls, "__getattr__") is _MISSING else _UNKNOWN


def _text(value):
    if type(value) is str or type(value) is np.str_:
        return str.__str__(value)
    cls = type(value)
    if issubclass(cls, str) and all(_class_field(cls, name) is _class_field(str, name)
                                    for name in ("__eq__", "__ne__", "__hash__")):
        return str.__str__(value)
    return _UNKNOWN


def _plain_sequence(value):
    # namedtuple inherits all three tuple operations. A custom accessor can
    # expose a different terminal head than reading the underlying tuple/list.
    cls = type(value)
    for base in (tuple, list):
        if cls is base or (issubclass(cls, base) and all(
                _class_field(cls, name) is _class_field(base, name)
                for name in ("__getitem__", "__iter__", "__len__"))):
            return True
    return False


def _count(value):
    if value is None:
        return None
    if type(value) is int or type(value) is bool:
        return int(value)
    if any(type(value) is cls for cls in _NUMPY_COUNTS):
        return np.generic.item(value)
    return _UNKNOWN


def _stock_scheduler(owner):
    if not any(owner is cls for cls in _BUILTINS):
        return False
    # Stock Loky declares all three methods directly. Read that live class
    # namespace once. Keep static lookup for inherited hooks and any metaclass
    # that could alter access to the class dictionary or these declarations.
    namespace = None
    meta = type(owner)
    if meta is type or (meta is ABCMeta and ABCMeta.__bases__ == (type,)
                        and vars(ABCMeta).keys().isdisjoint(_SCHEDULER_META_FIELDS)):
        namespace = _TYPE_NAMESPACE.__get__(owner)
    for name, expected in zip(_SCHEDULING_HOOKS, _STOCK_SCHEDULING[owner]):
        if type(expected) is not FunctionType or expected.__globals__ is not vars(backends):
            return False
        if namespace is not None and namespace.get(name) is expected:
            continue
        if getattr_static(owner, name, _UNKNOWN) is not expected:
            return False
    return True


def _compiled_brute(head, X):
    # This check uses actual head coordinates. A whole pipeline may transform
    # dtype, layout or sklearn configuration before it reaches its terminal KNN.
    if type(head) is not KNeighborsClassifier or type(X) is not np.ndarray:
        return False
    state = vars(head)
    train = state.get("_fit_X")
    metric = state.get("effective_metric_")
    if (type(train) is not np.ndarray or type(metric) is not str
            or type(state.get("weights")) is not str or type(state.get("metric")) is not str
            or type(state.get("p")) not in (int, float) or state.get("metric_params") is not None
            or "feature_names_in_" in state or "__sklearn_tags__" in state
            or "__sklearn_is_fitted__" in state):
        return False
    # The existing neighbor adapter verifies the installed prediction,
    # validation and dispatcher bindings, including instance-level overrides.
    # Avoid invoking an application replacement for is_usable_for as a probe.
    from ._neighbors import _native_query_methods

    return (_native_query_methods(head, head)
            and not get_config().get("array_api_dispatch")
            and neighbors_base.ArgKmin.is_usable_for(X, train, metric))


def _query_allowed(head, X, method, *, select_process=False):
    jobs = _count(_stored(head, "n_jobs"))
    if jobs is _UNKNOWN:
        return False
    if jobs == 1:
        # effective_n_jobs(1) short-circuits before consulting a backend.
        # Preserve the selected head's one-worker public fallback, including
        # its own validation when it carries an unfamiliar backend name.
        return True
    if method not in ("brute", "kd_tree", "ball_tree"):
        return False
    defaults = getattr(parallel, "default_parallel_config", None)
    config = getattr(getattr(parallel, "_backend", None), "config", defaults)
    if type(defaults) is not dict or type(config) is not dict:
        return False

    def option(key):
        value = config.get(key, _UNKNOWN)
        return None if key in defaults and value is defaults[key] else value

    backend = option("backend")
    prefer, require = option("prefer"), option("require")
    prefer = None if prefer is None else _text(prefer)
    require = None if require is None else _text(require)
    if prefer is _UNKNOWN or require is _UNKNOWN:
        return False
    if (prefer not in (None, "threads", "processes") or require not in (None, "sharedmem")
            or (prefer == "processes" and require == "sharedmem")):
        # Joblib reports invalid ordinary hints before selecting any workers.
        return True
    owner = parallel.BACKENDS.get(parallel.DEFAULT_BACKEND) if backend is None else type(backend)
    # Never call a registered factory or effective_n_jobs hook to decide whether
    # to call it again. A custom resolver can supply two despite a requested one,
    # or change sklearn's configuration before kneighbors selects its kernel.
    if not _stock_scheduler(owner):
        return False
    if backend is not None and any(name in vars(backend) for name in (
            "effective_n_jobs", "uses_threads", "supports_sharedmem", "configure", "submit",
            "get_nested_backend", "apply_async", "_get_pool", "in_main_thread")):
        return False
    inherited = jobs is None
    if inherited:
        jobs = _count(option("n_jobs"))
        if jobs is _UNKNOWN:
            return False
    if method != "brute" and backend is not None and owner in _PROCESS and require is None:
        return True  # An explicitly selected stock process backend owns these tree tasks.
    if owner in _PROCESS and (require == "sharedmem" or (backend is None and prefer == "threads")):
        owner = parallel.BACKENDS.get(parallel.DEFAULT_THREAD_BACKEND)
        if owner is not backends.ThreadingBackend or not _stock_scheduler(owner):
            return False
        if inherited:
            jobs = 1  # Joblib's switch to a shared-memory backend resets the default width.
    elif backend is None and owner not in _PROCESS and prefer == "processes":
        owner = parallel.BACKENDS.get(parallel.DEFAULT_PROCESS_BACKEND)
        if not any(owner is cls for cls in _PROCESS) or not _stock_scheduler(owner):
            return False
    if owner is backends.SequentialBackend or jobs in (None, 0, 1):
        return True  # Preserve ordinary width-one dispatch and the native zero-width error.
    if jobs < 0 and backends.cpu_count() + 1 + jobs <= 1:
        return True
    if (select_process and inherited and method in ("kd_tree", "ball_tree")
            and backend is None and prefer is None and require is None
            and parallel.DEFAULT_BACKEND == "loky" and owner is backends.LokyBackend
            and parallel.BACKENDS.get(parallel.DEFAULT_THREAD_BACKEND) is backends.ThreadingBackend
            and _stock_scheduler(backends.ThreadingBackend)):
        return _USE_LOKY
    # Chunked brute explicitly requests "threading", even when a process backend
    # resolved its count. Compiled brute uses OpenMP without Python worker tasks.
    return method == "brute" and _compiled_brute(head, X)


def _unverified():
    raise ConcurrentOperationError(
        "This KNN query may run multiple Python workers with process-global warning "
        "filters. Set the fitted KNN head's n_jobs=1. If the head inherits its worker "
        "count, use joblib.parallel_config(backend='threading', n_jobs=1) around the "
        "call. A stock process backend also supports "
        "parallel KDTree and BallTree queries. The package must be able to inspect "
        "the fitted head and its scheduling parameters without running custom accessors."
    )


def _terminal_input(estimator, X):
    """Find the terminal head without running a transform or a user accessor."""
    seen = None
    while issubclass(type(estimator), Pipeline):
        if seen is None:
            seen = set()
        elif id(estimator) in seen:
            return _UNKNOWN, _UNKNOWN
        seen.add(id(estimator))
        steps = _stored(estimator, "steps")
        if not _plain_sequence(steps) or not len(steps):
            return _UNKNOWN, _UNKNOWN
        final = steps[-1]
        if not _plain_sequence(final) or len(final) < 2:
            return _UNKNOWN, _UNKNOWN
        # A pipeline can transform X even with one step (for example through
        # an instance prediction override). Only direct calls have a known
        # terminal input. Never run preprocessing twice to qualify a query.
        X = _UNKNOWN
        estimator = final[1]
    return estimator, X


def knn_may_set_native_limits(estimator):
    """Brute neighbor kernels can temporarily change process-wide BLAS limits."""
    head, _ = _terminal_input(estimator, _UNKNOWN)
    if head is _UNKNOWN:
        return True
    return (issubclass(type(head), KNeighborsClassifier)
            and _text(_stored(head, "_fit_method")) not in ("kd_tree", "ball_tree"))


def check_knn_query(estimator, X=_UNKNOWN, *, _select_process=False):
    """Preserve the requested native calculation or raise before unsafe workers start.

    Pass X for stock prediction and neighbor methods called on this input.
    Optional combined and margin callbacks choose their own terminal query.
    Custom operations control changes to the estimator or scheduler during delegation.
    """
    if getattr(sys.flags, "context_aware_warnings", False):
        return
    estimator, X = _terminal_input(estimator, X)
    if estimator is _UNKNOWN:
        raise ConcurrentOperationError(
            "The pipeline's final estimator cannot be inspected safely with global "
            "warning filters. Use a pipeline with inspectable fitted steps."
        )
    if not issubclass(type(estimator), KNeighborsClassifier):
        return
    stored = _stored(estimator, "_fit_method")
    if stored is _MISSING:
        return  # Preserve native unfitted-estimator validation.
    method = _text(stored)
    decision = False if method is _UNKNOWN else _query_allowed(
        estimator, X, method, select_process=_select_process)
    if not decision:
        _unverified()
    if decision is _USE_LOKY:
        return decision


def _installed(function, module, name):
    from ._neighbors import _installed_query_code

    return (type(function) is FunctionType and function.__globals__ is vars(module)
            and function.__code__ == _installed_query_code(module, all_definitions=True).get(name))


@lru_cache(maxsize=128)
def _installed_warning_file(module_name, filename, native):
    parts = module_name.split(".")
    if not all(part.isidentifier() for part in parts):
        return False
    module_path = Path(*parts)
    suffixes = EXTENSION_SUFFIXES if native else (".py",)
    relative_files = [candidate for suffix in suffixes for candidate in
                      (module_path.with_suffix(suffix), module_path / ("__init__" + suffix))]
    paths = sysconfig.get_paths()
    origin = Path(filename)
    return (origin.is_absolute()
            and any(origin == Path(paths[key]) / relative for key in ("stdlib", "platstdlib", "purelib", "platlib")
                    for relative in relative_files)
            and origin.is_file())


@lru_cache(maxsize=2)
def _base_package_dirs(prefix, exec_prefix):
    prefixes = (prefix, exec_prefix)
    # On Windows getsitepackages also includes the interpreter directories themselves.
    return {Path(path) for path in site.getsitepackages(prefixes) if path not in prefixes}


def _warning_path_spec(directory, name):
    # Use only standard file and zip lookup, without invoking application import hooks.
    if name in sys.builtin_module_names or FrozenImporter.find_spec(name) is not None:
        return None
    if os.path.isdir(directory):
        finder = FileFinder(directory, (ExtensionFileLoader, EXTENSION_SUFFIXES),
                            (SourceFileLoader, SOURCE_SUFFIXES), (SourcelessFileLoader, BYTECODE_SUFFIXES))
        return finder.find_spec(name)
    try:
        finder = zipimporter(directory)
        # ZIP find_spec can compile source to get its filename. Only a concrete
        # module or package can shadow the shared installation at this entry.
        is_package = finder.is_package(name)
    except ZipImportError:
        return None
    return ModuleSpec(name, finder, is_package=is_package)


def _first_warning_package(entries, name):
    for entry in entries:
        if type(entry) is not str:
            break
        if not entry:
            from multiprocessing.process import ORIGINAL_DIR
            # Loky replaces the interactive empty entry with its startup directory.
            if type(ORIGINAL_DIR) is not str:
                break
            entry = ORIGINAL_DIR
        # Inspect each entry as supplied. Loky transfers the parent's sys.path
        # literally, including '..' traversal through symlinks.
        spec = _warning_path_spec(entry, name)
        if spec is not None and spec.loader is not None:
            return Path(entry).absolute(), spec
    return None, None


@lru_cache(maxsize=4)
def _interpreter_core_paths(executable, cwd, environment):
    """Read this interpreter's pre-site search path, including platform configuration."""
    import subprocess

    if type(executable) is not str or not Path(executable).is_absolute():
        raise ValueError("Unknown interpreter executable")
    # -P excludes the working directory. Supply PYTHONPATH separately in the
    # caller. The helper uses only built-in sys and writes a bounded response.
    script = ("import sys\n"
              "data = '\\0'.join(sys.path).encode('utf-8', 'surrogatepass')\n"
              "if 0 < len(data) <= 65536: sys.stdout.buffer.write(b'PATH\\0' + data)")
    try:
        result = subprocess.run(
            [executable, "-B", "-P", "-S", "-c", script], cwd=cwd, env=dict(environment),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=5, check=True)
    except subprocess.SubprocessError as exc:
        raise ValueError("Interpreter startup paths unavailable") from exc
    data = result.stdout
    if not data.startswith(b"PATH\0") or len(data) > 65541:
        raise ValueError("Unexpected interpreter path response")
    paths = tuple(data[5:].decode("utf-8", "surrogatepass").split("\0"))
    if not all(Path(path).is_absolute() for path in paths):
        raise ValueError("Ambiguous interpreter path")
    return paths


def _worker_user_site():
    if sys.prefix != sys.base_prefix or site.ENABLE_USER_SITE is not True or os.environ.get("PYTHONNOUSERSITE"):
        return None
    # Compare site's startup cache with the user base a fresh worker would see.
    get_base = getattr(site, "_getuserbase", None)
    get_site = getattr(site, "_get_path", None)
    base = get_base() if get_base is not None else None
    if get_site is None or type(base) is not str or not Path(base).is_absolute():
        raise ValueError("Unknown user site")
    user_site = get_site(base)
    if user_site != site.USER_SITE:
        raise ValueError("User site changed")
    return os.path.abspath(user_site) if os.path.isdir(user_site) else None


def _worker_search_entries(entries, user_site):
    yield from entries
    # CPython also includes compiled-in and Windows registry paths. Ask the
    # interpreter only when the numerical packages weren't found on PYTHONPATH.
    keys = ("PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
    environment = tuple((key, os.environ[key]) for key in keys if key in os.environ)
    for path in _interpreter_core_paths(sys.executable, os.getcwd(), environment):
        yield os.path.abspath(path)
    sites = site.getsitepackages([sys.prefix, sys.exec_prefix])
    if user_site is not None:
        sites.insert(0, user_site)
    for directory in sites:
        if os.path.isdir(directory):
            yield os.path.abspath(directory)
            # A .pth can introduce a competing package before the next site.
            # Stop unless the packages already resolved inside this directory.
            if any(name.endswith(".pth") and not name.startswith(".") for name in os.listdir(directory)):
                raise ValueError("Unresolved numerical package before .pth processing")


def _worker_starts_from_root(package, root, package_spec):
    # Joblib imports NumPy before Loky installs the parent's sys.path, even
    # when the warning class belongs to an independently installed SciPy.
    if (sys.flags.isolated or sys.flags.ignore_environment or sys.flags.no_site or sys.flags.no_user_site
            or sys.flags.safe_path or any(os.environ.get(key) for key in (
                "PYTHONSAFEPATH", "PYTHONHOME", "PYTHONPLATLIBDIR", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"))):
        return False
    pythonpath = os.environ.get("PYTHONPATH")
    entries = pythonpath.split(os.pathsep) if pythonpath else []
    if any(not Path(entry).is_absolute() for entry in entries):
        return False
    # site.makepath normalizes startup entries, but the transferred path is
    # literal. Compare exact spellings even on case-sensitive Windows volumes.
    entries = [os.path.abspath(entry) for entry in entries]
    user_site = _worker_user_site()
    if (str(root) not in entries and str(root) != user_site) or sys.modules.get("numpy") is not np:
        return False
    expected = {package: package_spec.origin}
    if package != "numpy":
        _, spec = _first_warning_package(sys.path, "numpy")
        if spec is None or _warning_package_dir("numpy", spec, ordinary=True) is None:
            return False
        expected["numpy"] = spec.origin

    # Python prepends cwd after site has removed duplicate startup entries.
    # site uses normcase only for duplicate suppression; import origins and
    # eligibility above require exact equality.
    seen = set()
    for index, entry in enumerate(chain((os.getcwd(),), _worker_search_entries(entries, user_site))):
        key = os.path.normcase(entry)
        if index and key in seen:
            continue
        if index:
            seen.add(key)
        for name in tuple(expected):
            spec = _warning_path_spec(entry, name)
            if spec is not None and spec.loader is not None:
                if spec.origin != expected.pop(name):
                    return False
        if not expected:
            return True
    return False


def _warning_package_dir(name, spec, *, ordinary):
    parent = sys.modules.get(name)
    locations = spec.submodule_search_locations
    if type(parent) is not ModuleType or type(locations) is not list or len(locations) != 1:
        return None
    namespace = vars(parent)
    path = namespace.get("__path__")
    if (type(path) is not list or len(path) != 1 or type(path[0]) is not str
            or path[0] != locations[0] or type(namespace.get("__file__")) is not str
            or namespace["__file__"] != spec.origin):
        return None
    if ordinary and not _ordinary_warning_module(parent, name, spec.origin, type(spec.loader)):
        return None
    return path[0]


def _searched_warning_file(name, filename, loader_type):
    if type(sys.path) is not list:
        return False
    parts = name.split(".")
    if not all(part.isidentifier() for part in parts):
        return False
    origin = Path(filename)
    base_dirs = ()
    if (sys.prefix != sys.base_prefix and type(site.PREFIXES) is list
            and all(type(prefix) is str for prefix in site.PREFIXES)
            and sys.base_prefix in site.PREFIXES and sys.base_exec_prefix in site.PREFIXES):
        base_dirs = _base_package_dirs(sys.base_prefix, sys.base_exec_prefix)
    fullname = parts[0]
    shared = any(origin.is_relative_to(root) for root in base_dirs)
    if not shared and (fullname not in ("numpy", "scipy") or len(parts) < 2):
        return False
    try:
        # A loaded package can have a valid file even after an earlier entry
        # on the path transferred to the worker starts shadowing it.
        root, spec = _first_warning_package(sys.path, fullname)
        if spec is None or (shared and root not in base_dirs):
            return False
        if not shared and not _worker_starts_from_root(fullname, root, spec):
            return False
        for part in parts[1:]:
            directory = _warning_package_dir(fullname, spec, ordinary=not shared)
            if directory is None:
                return False
            fullname += "." + part
            spec = _warning_path_spec(directory, fullname)
            if spec is None:
                return False
        return type(spec.loader) is loader_type and spec.origin == filename
    except (OSError, ValueError):
        return False


def _ordinary_warning_module(module, name, filename, loader_type):
    namespace = vars(module)
    spec, loader = namespace.get("__spec__"), namespace.get("__loader__")
    if (type(spec) is not ModuleSpec or type(loader) is not loader_type
            or (loader_type is not SourceFileLoader and loader_type is not ExtensionFileLoader)):
        return False
    names = (namespace.get("__name__"), vars(spec).get("name"), vars(loader).get("name"))
    origins = (vars(spec).get("origin"), vars(loader).get("path"))
    return (vars(spec).get("loader") is loader and type(filename) is str
            and all(type(value) is str and value == name for value in names)
            and all(type(value) is str and value == filename for value in origins))


def _installed_warning_module(module, name):
    # A loaded plugin may have a genuine file and spec, yet be unreachable by
    # name in a fresh worker. Inspect the installation without invoking import hooks.
    filename = vars(module).get("__file__")
    loader_type = type(vars(module).get("__loader__"))
    return (_ordinary_warning_module(module, name, filename, loader_type)
            and (_installed_warning_file(name, filename, loader_type is ExtensionFileLoader)
                 or _searched_warning_file(name, filename, loader_type)))


def _portable_warning_class(category, by_value):
    if type(category) is not type or not issubclass(category, Warning):
        return False
    for owner in category.__mro__:
        if type(owner) is not type or type(owner.__name__) is not str:
            return False
        if vars(builtins).get(owner.__name__) is owner:
            continue
        fields = vars(owner)
        module_name = fields.get("__module__")
        module = sys.modules.get(module_name) if type(module_name) is str else None
        if (type(module) is not ModuleType or vars(module).get(owner.__name__) is not owner
                or type(owner.__qualname__) is not str or owner.__qualname__ != owner.__name__):
            return False
        if module_name != "__main__":
            if (not _installed_warning_module(module, module_name)
                    or any(module_name == name or module_name.startswith(name + ".") for name in by_value)):
                return False
            # Cloudpickle sends a module-level class by reference. Its methods
            # and class attributes never enter the task payload.
            if owner is category:
                return True
        # Cloudpickle sends __main__ classes by value. Require a plain marker
        # and plain bases before allowing it to reconstruct the class.
        if (any(type(key) is not str for key in fields)
                or not fields.keys() <= {"__module__", "__doc__", "__qualname__", "__dict__", "__weakref__",
                                         "__firstlineno__", "__static_attributes__", "__slotnames__"}
                or type(fields.get("__doc__")) not in (str, type(None))
                or ("__firstlineno__" in fields and type(fields["__firstlineno__"]) is not int)):
            return False
        for key, expected in (("__static_attributes__", tuple), ("__slotnames__", list)):
            if key in fields and (type(fields[key]) is not expected or len(fields[key]) != 0):
                return False
        for key in ("__dict__", "__weakref__"):
            if key in fields and (type(fields[key]) is not GetSetDescriptorType
                                  or fields[key].__objclass__ is not owner):
                return False
    return True


def _portable_filters():
    from joblib.externals.loky.backend import reduction

    filters = warnings.filters
    # sklearn emits a worker warning for an empty filter list. Loky would
    # deliver it in a child even when the caller is recording warnings.
    if type(filters) is not list or not filters:
        return False
    # _stock_process_tree already qualified Loky's active cloudpickle implementation.
    # Its registration applies to a module and all of that module's submodules.
    pickler = vars(reduction)["_LokyPickler"]
    provider = sys.modules[pickler.__base__.__module__]
    by_value = vars(provider)["_PICKLE_BY_VALUE_MODULES"].copy()
    if "builtins" in by_value:
        return False
    has_pattern = False
    for rule in filters:
        if type(rule) is not tuple or len(rule) != 5:
            return False
        action, message, category, module, line = rule
        if (type(action) is not str or action not in {"default", "ignore", "always", "error", "module", "once"}
                or type(line) is not int or line < 0 or not _portable_warning_class(category, by_value)):
            return False
        for pattern in (message, module):
            if pattern is None:
                continue
            if type(pattern) is str:
                # Raw strings can occur in a filter supplied directly by an
                # application. sklearn interprets them as regexes in the worker.
                if re.escape(pattern) != pattern:
                    return False
                continue
            if (type(pattern) is not re.Pattern or type(pattern.pattern) is not str
                    or pattern.flags & ~int(re.IGNORECASE | re.UNICODE)):
                return False
            # Pickle rebuilds the compiled pattern before sklearn installs
            # the caller's filters. Avoid syntax that can warn during parsing,
            # including ambiguous set operators and conditional group numbers.
            source = pattern.pattern
            if "\\" in source:
                # An escaped bracket next to a range is two distinct tokens.
                source = re.sub(r"\\.", "_", source, flags=re.DOTALL)
            if ("(?(" in source or ("[" in source and any(
                    token in source for token in ("[[", "--", "&&", "~~", "||")))):
                return False
            has_pattern = True
    if not has_pattern:
        return True
    # Loky merges cloudpickle's dispatch table with its own registrations.
    reducer = vars(re).get("_pickle")
    dispatch = vars(pickler.__base__)["dispatch_table"]
    return ("re" not in by_value and _installed(reducer, re, "_pickle")
            and copyreg.dispatch_table.get(re.Pattern) is reducer
            and getattr_static(pickler, "dispatch_table") is dispatch and dispatch.get(re.Pattern) is reducer
            and vars(reduction)["_dispatch_table"].get(re.Pattern, reducer) is reducer)


def _native_sd_pipeline(pipeline):
    from sklearn import pipeline as pipeline_module
    from sklearn.preprocessing import _data
    from sklearn.utils import _array_api, _available_if, _metadata_requests, _set_output, _tags, validation

    steps = _stored(pipeline, "steps")
    if (type(steps) is not list or len(steps) != 2
            or any(type(step) is not tuple or len(step) != 2 or type(step[0]) is not str for step in steps)
            or steps[0][0] != "scale" or steps[1][0] != "knn" or type(steps[0][1]) is not StandardScaler):
        return False
    scaler = steps[0][1]
    for obj in (pipeline, scaler):
        if (getattr_static(type(obj), "__getattribute__") is not object.__getattribute__
                or getattr_static(type(obj), "__getattr__", None) is not None):
            return False
    state = vars(scaler)
    output = state.get("_sklearn_output_config")
    if (state.get("copy") is not True or state.get("with_std") is not True or state.get("with_mean") is not False
            or type(state.get("scale_")) is not np.ndarray or state["scale_"].dtype.kind != "f"
            or type(state.get("n_features_in_")) is not int
            or "feature_names_in_" in state or "__sklearn_is_fitted__" in state or "__sklearn_tags__" in state
            or type(output) is not dict or any(type(key) is not str for key in output)
            or type(output.get("transform")) is not str or output["transform"] != "default"):
        return False
    descriptor = getattr_static(pipeline, "predict_proba")
    if type(descriptor) is not _available_if._AvailableIfDescriptor:
        return False
    final = getattr_static(pipeline, "_final_estimator")
    if type(final) is not property:
        return False
    descriptor_fields = vars(descriptor)
    predicate = descriptor_fields.get("check")
    transform = getattr_static(scaler, "transform")
    lookups = (
        (descriptor_fields.get("fn"), pipeline_module, "Pipeline.predict_proba"),
        (predicate, pipeline_module, "_final_estimator_has.<locals>.check"),
        (type(descriptor).__get__, _available_if, "_AvailableIfDescriptor.__get__"),
        (type(descriptor)._check, _available_if, "_AvailableIfDescriptor._check"),
        (final.fget, pipeline_module, "Pipeline._final_estimator"),
        (getattr_static(pipeline, "_iter"), pipeline_module, "Pipeline._iter"),
        (getattr_static(pipeline, "__sklearn_is_fitted__"), pipeline_module, "Pipeline.__sklearn_is_fitted__"),
        (getattr_static(pipeline, "__sklearn_tags__"), pipeline_module, "Pipeline.__sklearn_tags__"),
        (pipeline_module.check_is_fitted, validation, "check_is_fitted"),
        (pipeline_module.get_tags, _tags, "get_tags"),
        (pipeline_module.process_routing, _metadata_requests, "process_routing"),
        (pipeline_module._routing_enabled, _metadata_requests, "_routing_enabled"),
        (getattr_static(scaler, "__sklearn_tags__"), _data, "StandardScaler.__sklearn_tags__"),
        (transform, _set_output, "_wrap_method_output.<locals>.wrapped"),
        (_data.check_is_fitted, validation, "check_is_fitted"),
        (_data.validate_data, validation, "validate_data"),
        (_data.get_namespace_and_device, _array_api, "get_namespace_and_device"),
        (_data.supported_float_dtypes, _array_api, "supported_float_dtypes"),
        (_set_output._wrap_data_with_container, _set_output, "_wrap_data_with_container"),
        (_set_output._get_output_config, _set_output, "_get_output_config"),
    )
    if not all(_installed(fn, module, name) for fn, module, name in lookups):
        return False
    # The output wrapper calls the closure target; __wrapped__ is only metadata.
    try:
        target, method = (cell.cell_contents for cell in transform.__closure__)
        attr, = (cell.cell_contents for cell in predicate.__closure__)
    except (TypeError, ValueError):
        return False
    return (type(attr) is str and attr == "predict_proba" and type(method) is str and method == "transform"
            and _installed(target, _data, "StandardScaler.transform") and target is vars(transform).get("__wrapped__"))


def _process_config():
    # Inspect the configuration constructor before calling it. A substituted
    # factory could otherwise silently ignore the requested process backend.
    import joblib

    factory = parallel.parallel_config
    if (factory is not joblib.parallel_config or type(factory) is not type or factory.__bases__ != (object,)
            or any(name in vars(factory) for name in ("__new__", "__getattribute__", "__getattr__", "__setattr__"))
            or not all(_installed(vars(factory).get(name), parallel, "parallel_config." + name)
                       for name in ("__init__", "_check_backend", "__enter__", "__exit__", "unregister"))):
        _unverified()
    config = parallel._backend.config
    defaults = parallel.default_parallel_config
    ctor = vars(factory)["__init__"]
    options = ctor.__kwdefaults__
    if (type(config) is not dict or type(defaults) is not dict
            or any(type(key) is not str for values in (config, defaults) for key in values)
            or config.keys() != defaults.keys() or type(ctor.__defaults__) is not tuple
            or len(ctor.__defaults__) != 1 or ctor.__defaults__[0] is not defaults.get("backend")
            or type(options) is not dict or options.get("inner_max_num_threads", _MISSING) is not None
            or any(options.get(key, _MISSING) is not defaults[key] for key in defaults if key != "backend")
            or parallel.BACKENDS.get("loky") is not backends.LokyBackend):
        _unverified()
    for key in ("temp_folder", "max_nbytes", "mmap_mode", "verbose"):
        value = config[key]
        if value is not defaults[key] and type(value) not in (str, int, type(None)):
            _unverified()
    return factory, config


def call_nmf_knn_head(estimator, X, operation):
    """Run a package-owned head at its requested width on global-warning runtimes."""
    if check_knn_query(estimator, X, _select_process=True) is not _USE_LOKY:
        return getattr(estimator, operation)(X)

    from ._neighbors import _stock_process_tree

    head = estimator
    if type(estimator) is Pipeline:
        if operation != "predict_proba" or not _native_sd_pipeline(estimator):
            _unverified()
        head = _stored(estimator, "steps")[-1][1]
    if not _stock_process_tree(head, X) or not _portable_filters():
        _unverified()
    # An explicit backend wins over sklearn's local prefer="threads". Omitting
    # n_jobs preserves the caller's signed width and joblib's native resolution.
    factory, previous = _process_config()
    backend = backends.LokyBackend()
    with factory(backend=backend) as active:
        if (type(active) is not dict or parallel._backend.config is not active
                or active.get("backend") is not backend or type(backend) is not backends.LokyBackend
                or active.keys() != previous.keys()
                or any(active[key] is not value for key, value in previous.items() if key != "backend")):
            _unverified()
        check_knn_query(estimator, X)
        from ._tree_transport import transport_estimator

        query_estimator = transport_estimator(estimator, head, previous)
        return getattr(query_estimator, operation)(X)
