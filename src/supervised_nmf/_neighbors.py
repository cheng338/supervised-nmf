"""Guarded reuse of Euclidean KNN queries in explicit calibration grids.

Author: Chang Cheng. This private adapter preserves the public estimator's
decision on uncertain batches; it never moves a voting threshold to break a tie.
"""

import copyreg
import math
from heapq import nsmallest
from operator import mul
import pickle
import sys
import time
import warnings
from abc import ABCMeta
from collections import ChainMap
from enum import EnumType
from functools import lru_cache
from importlib.machinery import ModuleSpec, SourceFileLoader
from inspect import getattr_static
from numbers import Integral, Real
from pathlib import Path
from types import BuiltinFunctionType, CodeType, FunctionType, GetSetDescriptorType, ModuleType

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KDTree, BallTree, _classification
from sklearn import __version__ as _SKLEARN_VERSION, get_config

from ._concurrency import ConcurrentOperationError, warning_state_guard
from ._input_copy import _private_head_query
from ._knn_coverage import _plain_feature_names, _plain_instance_state, run_knn_query
from ._knn_execution import (
    _NUMPY_COUNTS, _column_extreme, _extra_peaks, _plain_query_array, _plain_query_storage,
    call_nmf_knn_head, check_knn_query,
)
from ._labels import _label_values

try:
    from sklearn.metrics._dist_metrics import EuclideanDistance64 as _FULL_MEMBERSHIP_EUCLIDEAN
except ImportError:
    # Unsupported sklearn layouts retain their ordinary native route.
    _FULL_MEMBERSHIP_EUCLIDEAN = None


_QUERY_METHODS = frozenset(("kneighbors", "predict", "predict_proba", "_kneighbors_reduce_func"))
_VOTE_FUNCTIONS = frozenset(("_mode", "weighted_mode", "_get_weights", "_adjusted_metric",
                             "check_is_fitted", "validate_data", "_num_samples", "_check_precomputed",
                             "get_tags"))
_QUERY_DEFAULTS = {
    "KNeighborsMixin.kneighbors": (None, None, True),
    "ArgKmin.compute": ("euclidean", None, None, None, False),
    "ArgKminClassMode.compute": ("euclidean", None, None, None),
    "_mode": (0,),
    "_adjusted_metric": (None,),
    "check_is_fitted": (None,),
    "validate_data": ("no_validation", "no_validation", True, False, False),
    "Logger.__init__": (3, None),
    "ParallelBackendBase.__init__": (None, None),
    "ParallelBackendBase.configure": (1, None, None, None),
    "ThreadingBackend.configure": (1, None),
}
_QUERY_KEYWORDS = {"weighted_mode": {"axis": 0}, "check_is_fitted": {"msg": None, "all_or_any": all},
                   "gen_even_slices": {"n_samples": None}}
_SLICE_WRAPPER = "validate_params.<locals>.decorator.<locals>.wrapper"
_TREE_JOBLIB_METHODS = ("__init__", "__call__", "_initialize_backend", "_reset_run_tracking",
                        "_get_sequential_output", "_get_batch_size", "print_progress")
_TREE_CLASS_METADATA = {"__module__", "__doc__", "__firstlineno__", "__static_attributes__"}
_SKLEARN_PARALLEL_FIELDS = _TREE_CLASS_METADATA | {"__call__"}
_PROCESS_TREE_FIELDS = _TREE_CLASS_METADATA | {"__qualname__", "__dict__", "__weakref__"}
_FULL_MEMBERSHIP_TREES = {
    "kd_tree": (KDTree, getattr_static(KDTree, "query"), getattr_static(KDTree, "__getstate__")),
    "ball_tree": (BallTree, getattr_static(BallTree, "query"), getattr_static(BallTree, "__getstate__")),
}


# Public Joblib contexts can execute user callbacks even with stock KNN.
# Inspect only native configuration and class dictionaries: do not resolve a
# backend by calling get_active_backend(), a factory, or a user descriptor.
from joblib import __version__ as _JOBLIB_CALLBACK_VERSION
from joblib import _parallel_backends as _callback_backends
from joblib import parallel as _callback_parallel
from sklearn.neighbors import _base as _callback_neighbors_base
from sklearn.utils import parallel as _tree_parallel

_CALLBACK_MISSING = object()


def _callback_static(owner, name):
    for base in owner.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return _CALLBACK_MISSING


_CALLBACK_JOBLIB_FUNCTIONS = ("effective_n_jobs", "get_active_backend", "_get_active_backend", "_get_config_param")
_CALLBACK_LOCAL = getattr(_callback_parallel, "_backend", None)
_CALLBACK_DEFAULTS = getattr(_callback_parallel, "default_parallel_config", None)
_CALLBACK_DEFAULT_KEYS = ("backend", "n_jobs", "prefer", "require", "verbose")
_CALLBACK_SENTINELS = ({key: _CALLBACK_DEFAULTS.get(key) for key in _CALLBACK_DEFAULT_KEYS}
                       if type(_CALLBACK_DEFAULTS) is dict else {})
_CALLBACK_CLASS_FIELDS = ("__init__", "__new__", "__getattribute__", "effective_n_jobs",
                          "in_main_thread", "uses_threads", "supports_sharedmem",
                          "__dict__", "nesting_level")
_CALLBACK_STOCK = {}
for _name in ("SequentialBackend", "ThreadingBackend", "LokyBackend", "MultiprocessingBackend"):
    _owner = getattr(_callback_parallel, _name, None)
    if isinstance(_owner, type):
        _CALLBACK_STOCK[_owner] = tuple(_callback_static(_owner, name) for name in _CALLBACK_CLASS_FIELDS)


def _plain_tree_dispatch():
    """Recognize stock Joblib tree dispatch without invoking backend factories."""
    if (vars(_callback_neighbors_base).get("Parallel") is not vars(_tree_parallel).get("Parallel", _CALLBACK_MISSING)
            or vars(_callback_neighbors_base).get("delayed") is not vars(_tree_parallel).get("delayed", _CALLBACK_MISSING)
            or _CALLBACK_LOCAL is None or type(_CALLBACK_DEFAULTS) is not dict
            or getattr(_callback_parallel, "_backend", None) is not _CALLBACK_LOCAL
            or getattr(_callback_parallel, "default_parallel_config", None) is not _CALLBACK_DEFAULTS
            or getattr(_CALLBACK_LOCAL, "config", _CALLBACK_DEFAULTS) is not _CALLBACK_DEFAULTS):
        return False
    # Parallel(prefer="threads") can construct both the default and threading
    # backends. A registered factory may have observable effects at construction.
    registry = getattr(_callback_parallel, "BACKENDS", None)
    default = getattr(_callback_parallel, "DEFAULT_BACKEND", None)
    threaded = getattr(_callback_parallel, "DEFAULT_THREAD_BACKEND", None)
    if (type(registry) is not dict or type(default) is not str or default not in {"loky", "threading"}
            or type(threaded) is not str or threaded != "threading"):
        return False
    # Another thread can register a backend while predictions are running.
    registry = registry.copy()
    if any(type(name) is not str for name in registry):
        return False
    providers = vars(_callback_parallel)
    threading_backend, loky_backend = registry.get("threading"), registry.get("loky")
    return (threading_backend is not None and threading_backend is providers.get("ThreadingBackend")
            and (default == "threading" or
                 (loky_backend is not None and loky_backend is providers.get("LokyBackend"))))


@lru_cache(maxsize=32)
def _installed_query_code(module, *, all_definitions=False):
    """Read installed query definitions without executing a module or a custom loader."""
    namespace = vars(module)
    spec = namespace.get("__spec__")
    filename = namespace.get("__file__")
    if type(spec) is not ModuleSpec or type(filename) is not str:
        return {}
    origin = vars(spec).get("origin")
    if type(origin) is not str or origin != filename:
        return {}
    try:
        path = Path(filename)
        if not path.is_absolute() or path.suffix != ".py" or not path.is_file():
            return {}
        loader = namespace.get("__loader__")
        loader_path = vars(loader).get("path") if type(loader) is SourceFileLoader else None
        if type(loader_path) is str and loader_path == filename:
            # A standard loader instance can also have per-instance hooks.
            # Reuse the normal bytecode cache without invoking those hooks.
            code = SourceFileLoader(module.__name__, filename).get_code(module.__name__)
        else:
            # Profilers and import hooks can wrap an ordinary source loader.
            # Read its declared file directly without calling the wrapper.
            code = compile(path.read_bytes(), filename, "exec", dont_inherit=True)
        definitions = [item for item in code.co_consts if type(item) is CodeType]
        if all_definitions:
            found = {}
            while definitions:
                item = definitions.pop()
                found[item.co_qualname] = item
                definitions.extend(child for child in item.co_consts if type(child) is CodeType)
            return found
        names = _QUERY_METHODS | {"compute", "valid_metrics", "is_usable_for", "__sklearn_tags__",
                                  *_TREE_JOBLIB_METHODS,
                                  "with_config", "with_config_and_warning_filters",
                                  "configure", "effective_n_jobs", "compute_batch_size"}
        methods = {method.co_qualname: method for owner in definitions for method in owner.co_consts
                   if type(method) is CodeType and method.co_name in names}
        functions = _VOTE_FUNCTIONS | {"effective_n_jobs", "get_active_backend", "_get_active_backend",
                                       "_get_config_param", "get_config", "delayed", "gen_even_slices",
                                       "validate_params", "_with_config", "_with_config_and_warning_filters",
                                       "_get_threadlocal_config", "config_context", "set_config", "memstr_to_bytes"}
        methods.update((item.co_name, item) for item in definitions if item.co_name in functions)
        # The slice dispatcher is decorated. Its public callable and its
        # underlying generator have separate installed definitions.
        nested = methods.get("validate_params")
        for name in ("decorator", "wrapper"):
            if nested is None:
                break
            nested = next((item for item in nested.co_consts
                           if type(item) is CodeType and item.co_name == name), None)
        if nested is not None:
            methods[nested.co_qualname] = nested
        return methods
    except (ImportError, OSError, EOFError, AttributeError, TypeError, ValueError, SyntaxError):
        return {}


_QUERY_BINDINGS = {}


def _capture_query_function(function, module, name, slots, functions):
    if (type(function) is not FunctionType or function.__globals__ is not vars(module)
            or function.__code__ != _installed_query_code(module).get(name)):
        return False
    defaults, expected = function.__defaults__, _QUERY_DEFAULTS.get(name)
    if name == "set_config":
        expected = (None,) * function.__code__.co_argcount
    if expected is None:
        if defaults is not None:
            return False
    elif (type(defaults) is not tuple or len(defaults) != len(expected)
          or any(type(value) is not type(want) or value != want for value, want in zip(defaults, expected))):
        return False
    keywords, expected = function.__kwdefaults__, _QUERY_KEYWORDS.get(name)
    if name == "config_context":
        code = function.__code__
        expected = dict.fromkeys(code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount])
    if expected is None:
        if keywords is not None:
            return False
    else:
        if (type(keywords) is not dict or len(keywords) != len(expected)
                or any(keywords.get(key, _CALLBACK_MISSING) is not value for key, value in expected.items())):
            return False
        slots.extend((keywords, key, value) for key, value in expected.items())
    functions.append((function, function.__code__, defaults, keywords))
    return True


def _stock_tree_state(state):
    classes, constraint_cell, wrapper, raw, interval_type = state
    wrapper_fields, raw_fields = vars(wrapper), vars(raw)
    for namespace, allowed in classes:
        if any(type(key) is not str for key in namespace):
            return False
        if not namespace.keys() <= allowed:
            # Reading class annotations can add an empty dictionary.
            # Copying or pickling either class can cache an empty slot list.
            extra = namespace.keys() - allowed
            if "__annotations__" in extra:
                annotations = namespace["__annotations__"]
                if type(annotations) is not dict or annotations:
                    return False
                extra.remove("__annotations__")
            if extra:
                cached = namespace.get("__slotnames__")
                if type(cached) is not list or cached or extra != {"__slotnames__"}:
                    return False
    if (type(wrapper_fields) is not dict or type(raw_fields) is not dict
            or any(type(key) is not str for ns in (wrapper_fields, raw_fields) for key in ns)
            or wrapper_fields.get("__wrapped__") is not raw
            or any(name in raw_fields for name in ("__signature__", "__wrapped__", "__text_signature__"))):
        return False
    constraints = constraint_cell.cell_contents
    if (type(constraints) is not dict or any(type(key) is not str for key in constraints)
            or constraints.keys() != {"n", "n_packs", "n_samples"}):
        return False
    for name, choices in constraints.items():
        optional = name == "n_samples"
        if (type(choices) is not list or len(choices) != 1 + optional
                or (optional and choices[1] is not None) or type(choices[0]) is not interval_type):
            return False
        fields = object.__getattribute__(choices[0], "__dict__")
        if (type(fields) is not dict or any(type(key) is not str for key in fields)
                or fields.keys() != {"type", "left", "right", "closed", "hidden"}
                or fields["type"] is not Integral or fields["hidden"] is not False
                or type(fields["left"]) is not int or fields["left"] != 1 or fields["right"] is not None
                or type(fields["closed"]) is not str or fields["closed"] != "left"):
            return False
    return True


def _capture_dispatch_methods(module, class_name, owner, names, slots, functions):
    """Capture a dispatcher class and its installed method definitions."""
    if type(owner) is not type or vars(module).get(class_name) is not owner:
        return False
    slots.append((vars(module), class_name, owner))
    namespace = vars(owner)
    for name in names:
        method = namespace.get(name)
        if not _capture_query_function(method, module, class_name + "." + name, slots, functions):
            return False
        slots.append((namespace, name, method))
    return True


def _capture_serial_backends(slots, functions, hierarchies, cells):
    """Recognize the backend methods called by an ordinary one-worker tree query."""
    from joblib import _parallel_backends as backends

    module = vars(backends)
    installed = _installed_query_code(backends)
    base, pool, auto = (module[name] for name in ("ParallelBackendBase", "PoolManagerMixin", "AutoBatchingMixin"))
    # Lookup on the concrete class and each mixin matters: a subclass can
    # override an inherited method before the adapter first sees the backend.
    route = (
        ("ParallelBackendBase", (object,), ("__init__", "configure", "compute_batch_size")),
        ("PoolManagerMixin", (object,), ("__init__", "effective_n_jobs")),
        ("AutoBatchingMixin", (object,), ("__init__",)),
        ("LokyBackend", (auto, base), ("__init__", "effective_n_jobs")),
        ("ThreadingBackend", (pool, base), ("__init__", "configure", "effective_n_jobs")),
        ("SequentialBackend", (base,), ("__init__", "configure", "effective_n_jobs", "compute_batch_size")),
        ("FallbackToBackend", (Exception,), ("__init__",)),
    )
    for class_name, bases, methods in route:
        owner = module[class_name]
        metaclass = ABCMeta if class_name == "ParallelBackendBase" or any(parent is base for parent in bases) else type
        if type(owner) is not metaclass or owner.__bases__ != bases:
            return False
        slots.append((module, class_name, owner))
        if class_name in ("LokyBackend", "ThreadingBackend", "SequentialBackend", "FallbackToBackend"):
            if vars(_callback_parallel).get(class_name) is not owner:
                return False
            slots.append((vars(_callback_parallel), class_name, owner))
        hierarchies.append((owner, owner.__mro__))
        namespace = vars(owner)
        for name in methods:
            descriptor = namespace.get(name, _CALLBACK_MISSING)
            key = class_name + "." + name
            if key in installed:
                if not _capture_query_function(descriptor, backends, key, slots, functions):
                    return False
                if descriptor.__code__.co_freevars == ("__class__",):
                    cells.append((descriptor.__closure__[0], owner))
            elif descriptor is not _CALLBACK_MISSING:
                return False
            slots.append((namespace, name, descriptor))
        # Construction, thread preference, and the fallback exception use
        # ordinary attribute access. A descriptor here could select a pool.
        for name in ("__new__", "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__del__",
                     "uses_threads", "supports_sharedmem", "nesting_level"):
            expected = _CALLBACK_MISSING
            if (name in ("uses_threads", "supports_sharedmem")
                    and class_name in ("ThreadingBackend", "SequentialBackend")):
                expected = True
            elif name == "nesting_level" and owner is base:
                expected = None
            if namespace.get(name, _CALLBACK_MISSING) is not expected:
                return False
            slots.append((namespace, name, expected))
    return True


def _capture_parallel_delegates(owner, slots, functions, hierarchies, cells):
    # These are the inherited constructor, the super().__call__ target and its
    # ordinary serial dispatch methods. Recognize their installed code before caching.
    from joblib import logger as joblib_logger

    config = vars(_callback_parallel).get("default_parallel_config")
    logger = vars(_callback_parallel).get("Logger")
    if (type(owner) is not type or type(config) is not dict or type(logger) is not type
            or len(owner.__mro__) != 3 or owner.__mro__[1] is not logger or owner.__mro__[2] is not object
            or not _capture_dispatch_methods(joblib_logger, "Logger", logger, ("__init__",), slots, functions)):
        return False
    hierarchies.append((owner, owner.__mro__))
    # Construction and assignment rely on object's native special methods.
    for ancestor in (owner, logger):
        for name in ("__new__", "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__del__"):
            if name in vars(ancestor):
                return False
            slots.append((vars(ancestor), name, _CALLBACK_MISSING))
    ns = vars(owner)
    for name in _TREE_JOBLIB_METHODS:
        fn = ns.get(name)
        key = "Parallel." + name
        if name != "__init__":
            if not _capture_query_function(fn, _callback_parallel, key, slots, functions):
                return False
        else:
            if (type(fn) is not FunctionType or fn.__globals__ is not vars(_callback_parallel)
                    or fn.__code__ != _installed_query_code(_callback_parallel).get(key)
                    or fn.__kwdefaults__ is not None or fn.__code__.co_freevars != ("__class__",)):
                return False
            parameters = fn.__code__.co_varnames[1:fn.__code__.co_argcount]
            literals = {"return_as": "list", "timeout": None, "pre_dispatch": "2 * n_jobs", "batch_size": "auto"}
            defaults = fn.__defaults__
            if type(defaults) is not tuple or len(defaults) != len(parameters):
                return False
            for field, value in zip(parameters, defaults):
                if field in literals:
                    if type(value) is not type(literals[field]) or value != literals[field]:
                        return False
                elif config.get(field, _CALLBACK_MISSING) is value:
                    slots.append((config, field, value))
                else:
                    return False
            cells.append((fn.__closure__[0], owner))
            functions.append((fn, fn.__code__, defaults, None))
        slots.append((ns, name, fn))
    return True


def _capture_tree_bindings(slots, functions, hierarchies, cells):
    """Recognize the three direct callables in the installed tree query expression."""
    import contextlib
    import joblib
    from joblib import disk
    from sklearn import _config, utils
    from sklearn.utils import _chunking, _param_validation

    caller = vars(_callback_neighbors_base)
    for provider, name, aliases in (
        (_tree_parallel, "delayed", (caller,)),
        (_tree_parallel, "Parallel", (caller,)),
        (_chunking, "gen_even_slices", (vars(utils), caller)),
    ):
        namespace = vars(provider)
        target = namespace.get(name)
        if target is None or any(alias.get(name) is not target for alias in aliases):
            return False
        slots.extend((owner, name, target) for owner in (namespace, *aliases))

    for source, name, aliases in (
        (_config, "get_config", (_tree_parallel, _param_validation)),
        (_config, "_get_threadlocal_config", ()), (_config, "set_config", ()),
        (disk, "memstr_to_bytes", (_callback_parallel,)),
    ):
        target = vars(source).get(name)
        if (not _capture_query_function(target, source, name, slots, functions)
                or any(vars(module).get(name) is not target for module in aliases)):
            return False
        slots.extend((vars(module), name, target) for module in (source, *aliases))
    # The emitted task and the slice validator enter the same sklearn context
    # through contextlib's ordinary wrapper, which calls its captured generator.
    context = vars(_config).get("config_context")
    helper = next((code for code in contextlib.contextmanager.__code__.co_consts
                   if type(code) is CodeType and code.co_name == "helper"), None)
    if (type(context) is not FunctionType or context.__globals__ is not vars(contextlib)
            or context.__code__ is not helper or context.__code__.co_freevars != ("func",)
            or context.__defaults__ is not None or context.__kwdefaults__ is not None):
        return False
    raw = context.__closure__[0].cell_contents
    if not _capture_query_function(raw, _config, "config_context", slots, functions):
        return False
    for module in (_config, _tree_parallel, _param_validation):
        if vars(module).get("config_context") is not context:
            return False
        slots.append((vars(module), "config_context", context))
    functions.append((context, helper, None, None))
    cells.append((context.__closure__[0], raw))
    if (not _capture_serial_backends(slots, functions, hierarchies, cells)
            or not _capture_query_function(caller["delayed"], _tree_parallel, "delayed", slots, functions)):
        return False
    # delayed emits a callable task. Parallel attaches configuration to it and
    # Joblib invokes it with the selected width and return_distance flag.
    provider = vars(_tree_parallel)
    task = provider.get("_FuncWrapper")
    # Earlier sklearn releases only propagated the configuration to the task.
    config_method = ("with_config_and_warning_filters"
                     if "_with_config_and_warning_filters" in _installed_query_code(_tree_parallel) else "with_config")
    task_methods = ("__init__", config_method, "__call__")
    helper_name = "_" + config_method
    attach = provider.get(helper_name)
    if (type(task) is not type or task.__base__ is not object
            or not _capture_dispatch_methods(_tree_parallel, "_FuncWrapper", task, task_methods, slots, functions)
            or not _capture_query_function(attach, _tree_parallel, helper_name, slots, functions)):
        return False
    slots.append((provider, helper_name, attach))
    hierarchies.append((task, task.__mro__))
    task_namespace = vars(task)
    for name in ("__dict__", "__weakref__"):
        descriptor = task_namespace.get(name)
        if (type(descriptor) is not GetSetDescriptorType or descriptor.__objclass__ is not task
                or descriptor.__name__ != name):
            return False
        slots.append((task_namespace, name, descriptor))
    parallel = caller["Parallel"]
    if (type(parallel) is not type or len(parallel.__bases__) != 1
            or parallel.__base__ is not vars(_callback_parallel).get("Parallel")
            or parallel.__base__ is not vars(joblib).get("Parallel")
            or not _capture_parallel_delegates(parallel.__base__, slots, functions, hierarchies, cells)):
        return False
    slots.extend((vars(module), "Parallel", parallel.__base__) for module in (joblib, _callback_parallel))
    namespace = vars(parallel)
    call = namespace.get("__call__")
    if not _capture_query_function(call, _tree_parallel, "Parallel.__call__", slots, functions):
        return False
    hierarchies.append((parallel, parallel.__mro__))
    slots.append((namespace, "__call__", call))
    cells.append((call.__closure__[call.__code__.co_freevars.index("__class__")], parallel))

    slices = caller["gen_even_slices"]
    if not _capture_query_function(slices, _param_validation, _SLICE_WRAPPER, slots, functions):
        return False
    wrapper_fields = vars(slices)
    if type(wrapper_fields) is not dict or any(type(key) is not str for key in wrapper_fields):
        return False
    raw = wrapper_fields.get("__wrapped__")
    if not _capture_query_function(raw, _chunking, "gen_even_slices", slots, functions):
        return False
    # functools.wraps exposes metadata; the actual call uses the closure.
    if slices.__code__.co_freevars != ("func", "parameter_constraints", "prefer_skip_nested_validation"):
        return False
    generator, constraints, prefer_skip = slices.__closure__
    cells.extend(((generator, raw), (prefer_skip, True)))
    task_fields = _TREE_CLASS_METADATA | {"__dict__", "__weakref__", *task_methods}
    classes = ((namespace, _SKLEARN_PARALLEL_FIELDS), (task_namespace, task_fields))
    state = classes, constraints, slices, raw, vars(_param_validation)["Interval"]
    if all(cell.cell_contents is value for cell, value in cells) and _stock_tree_state(state):
        return state
    return False


def _capture_callback_bindings(slots, functions):
    # Validate hooks against the installed definitions. An import-time snapshot
    # alone can capture a callback a profiler or application already installed.
    for owner in KNeighborsClassifier.__mro__:
        if not owner.__module__.startswith("sklearn."):
            continue
        module = sys.modules[owner.__module__]
        code = _installed_query_code(module)
        namespace = vars(owner)
        function = namespace.get("__sklearn_tags__", _CALLBACK_MISSING)
        key = owner.__name__ + ".__sklearn_tags__"
        if function is not _CALLBACK_MISSING or key in code:
            if not _capture_query_function(function, module, key, slots, functions):
                return False
        slots.append((namespace, "__sklearn_tags__", function))
        if "__sklearn_is_fitted__" in namespace:
            return False
        slots.append((namespace, "__sklearn_is_fitted__", _CALLBACK_MISSING))

    for name in _CALLBACK_JOBLIB_FUNCTIONS:
        namespace = vars(_callback_parallel)
        function = namespace.get(name)
        if (type(function) is not FunctionType or function.__globals__ is not namespace
                or function.__code__ != _installed_query_code(_callback_parallel).get(name)
                or function.__kwdefaults__ is not None):
            return False
        defaults = function.__defaults__
        if name == "effective_n_jobs":
            if (type(defaults) is not tuple or len(defaults) != 1
                    or type(defaults[0]) is not int or defaults[0] != -1
                    or vars(_callback_neighbors_base).get(name) is not function):
                return False
            slots.append((vars(_callback_neighbors_base), name, function))
        elif name == "_get_config_param":
            if defaults is not None:
                return False
        elif (type(defaults) is not tuple or len(defaults) != 3 or any(
                value is not _CALLBACK_SENTINELS.get(key)
                for value, key in zip(defaults, ("prefer", "require", "verbose")))):
            return False
        slots.append((namespace, name, function))
        functions.append((function, function.__code__, defaults, None))
    return True


_KNN_PREDICTION_METHODS = (
    (KNeighborsClassifier, _classification, "KNeighborsClassifier", "predict"),
    (KNeighborsClassifier, _classification, "KNeighborsClassifier", "predict_proba"),
    (KNeighborsClassifier, _callback_neighbors_base, "KNeighborsMixin", "kneighbors"),
)
_KNN_PREDICTION_BINDINGS = {}


def _capture_query_method(receiver, module, owner_name, name, slots, functions):
    owner = vars(module).get(owner_name)
    for ancestor in receiver.__mro__:
        namespace = vars(ancestor)
        descriptor = namespace.get(name, _CALLBACK_MISSING)
        slots.append((namespace, name, descriptor))
        if ancestor is owner:
            break
        if descriptor is not _CALLBACK_MISSING:
            return False
    else:
        return False
    function = descriptor
    if receiver is not KNeighborsClassifier:
        if type(descriptor) is not classmethod:
            return False
        function = descriptor.__func__
    return _capture_query_function(function, module, owner_name + "." + name, slots, functions)


def _unchanged_query_bindings(slots, functions):
    return (all(namespace.get(name, _CALLBACK_MISSING) is value for namespace, name, value in slots)
            and all(function.__code__ is code and function.__defaults__ is defaults
                    and function.__kwdefaults__ is keywords
                    for function, code, defaults, keywords in functions))


def _plain_knn_method_lookup():
    return (_callback_static(KNeighborsClassifier, "__getattribute__") is object.__getattribute__
            and _callback_static(KNeighborsClassifier, "__getattr__") is _CALLBACK_MISSING)


def _native_knn_prediction_methods(head, *, probability_only=False):
    """Qualify the instance and class bindings used for this KNN prediction."""
    if not _plain_knn_method_lookup():
        return False
    methods = _KNN_PREDICTION_METHODS[1:] if probability_only else _KNN_PREDICTION_METHODS
    state = vars(head)
    if any(name in state for _, _, _, name in methods):
        return False
    bindings = _KNN_PREDICTION_BINDINGS.get(probability_only)
    if bindings is None:
        # Verify the installed methods once. A pre-import replacement is never
        # captured as stock and the original can qualify after restoration.
        slots, functions = [], []
        for receiver, module, owner, name in methods:
            if not _capture_query_method(receiver, module, owner, name, slots, functions):
                return False
        bindings = KNeighborsClassifier.__mro__, slots, functions
        _KNN_PREDICTION_BINDINGS[probability_only] = bindings
    mro, slots, functions = bindings
    return KNeighborsClassifier.__mro__ is mro and _unchanged_query_bindings(slots, functions)


def _capture_scipy_mode(slots, functions, cells):
    """Qualify SciPy's public mode and the function its axis wrapper calls."""
    from ._knn_execution import _installed

    stats = sys.modules.get("scipy.stats")
    _axis_nan_policy = sys.modules.get("scipy.stats._axis_nan_policy")
    _stats_py = sys.modules.get("scipy.stats._stats_py")
    if any(type(module) is not ModuleType for module in (stats, _axis_nan_policy, _stats_py)):
        return False
    mode = vars(stats).get("mode")
    if (vars(_classification).get("stats") is not stats or vars(_stats_py).get("mode") is not mode
            or not _installed(mode, _axis_nan_policy,
                              "_axis_nan_policy_factory.<locals>.axis_nan_policy_decorator.<locals>.axis_nan_policy_wrapper")):
        return False
    raw = vars(mode).get("__wrapped__")
    if (not _installed(raw, _stats_py, "mode") or "hypotest_fun_in" not in mode.__code__.co_freevars
            or mode.__defaults__ is not None or type(mode.__kwdefaults__) is not dict
            or len(mode.__kwdefaults__) != 1 or mode.__kwdefaults__.get("_no_deco") is not False
            or type(raw.__defaults__) is not tuple or len(raw.__defaults__) != 3
            or type(raw.__defaults__[0]) is not int or raw.__defaults__[0] != 0
            or type(raw.__defaults__[1]) is not str or raw.__defaults__[1] != "propagate"
            or raw.__defaults__[2] is not False or raw.__kwdefaults__ is not None):
        return False
    # The wrapper inspects the undecorated signature and applies the factory's
    # result conversions even to ordinary, nonempty two-dimensional votes.
    signature_fields = ("__signature__", "__wrapped__", "__text_signature__")
    if any(key in vars(raw) for key in signature_fields):
        return False
    slots.extend((vars(raw), key, _CALLBACK_MISSING) for key in signature_fields)
    closure = dict(zip(mode.__code__.co_freevars, mode.__closure__, strict=True))
    constants = {"default_axis": 0, "kwd_samples": (), "n_outputs": 2, "n_samples": 1, "paired": False}
    helpers = {"is_too_small": (_axis_nan_policy, "_axis_nan_policy_factory.<locals>.is_too_small"),
               "result_to_tuple": (_axis_nan_policy, "_axis_nan_policy_factory.<locals>.result_to_tuple"),
               "tuple_to_result": (_stats_py, "_mode_result")}
    if closure.keys() != constants.keys() | helpers.keys() | {"hypotest_fun_in", "override"}:
        return False
    values = {key: cell.cell_contents for key, cell in closure.items()}
    if values["hypotest_fun_in"] is not raw or any(
            type(values[key]) is not type(expected) or values[key] != expected
            for key, expected in constants.items()):
        return False
    override = values["override"]
    if (type(override) is not dict or any(type(k) is not str for k in override)
            or any(override.get(k) is not False for k in ("vectorization", "nan_propagation"))):
        return False
    slots.extend((override, k, False) for k in ("vectorization", "nan_propagation"))
    for key, (module, name) in helpers.items():
        function = values[key]
        if not _installed(function, module, name) or function.__defaults__ is not None:
            return False
        if key == "is_too_small":
            threshold, = function.__closure__
            axis = function.__kwdefaults__
            if (type(threshold.cell_contents) is not int or threshold.cell_contents != 0
                    or type(axis) is not dict or type(axis.get("axis")) is not int or axis["axis"] != -1):
                return False
            cells.append((threshold, threshold.cell_contents))
            slots.append((axis, "axis", axis["axis"]))
        elif function.__kwdefaults__ is not None:
            return False
        functions.append((function, function.__code__, function.__defaults__, function.__kwdefaults__))
    cells.extend((cell, values[key]) for key, cell in closure.items())
    slots.extend(((vars(_classification), "stats", stats), (vars(stats), "mode", mode),
                  (vars(_stats_py), "mode", mode), (vars(mode), "__wrapped__", raw),
                  (mode.__kwdefaults__, "_no_deco", False)))
    functions.extend((f, f.__code__, f.__defaults__, f.__kwdefaults__) for f in (mode, raw))
    return True


def _capture_query_bindings(brute, unused_method, distance_vote):
    """Capture raw lookup slots only after comparing them with the installed definitions."""
    from sklearn.utils import _tags, arrayfuncs, extmath, fixes, validation

    if vars(_classification).get("KNeighborsClassifier") is not KNeighborsClassifier:
        return None
    methods = [entry for entry in _KNN_PREDICTION_METHODS if entry[-1] != unused_method]
    methods.append((KNeighborsClassifier, _callback_neighbors_base, "KNeighborsMixin", "_kneighbors_reduce_func"))
    slots, functions = [], []
    if not _capture_callback_bindings(slots, functions):
        return None
    hierarchies = [(KNeighborsClassifier, KNeighborsClassifier.__mro__)]
    cells = []
    tree_state = None if brute else _capture_tree_bindings(slots, functions, hierarchies, cells)
    if not brute and not tree_state:
        return None
    # These are the validation and voting functions that the public classifier
    # calls directly. Reuse can omit them even when its three methods are stock.
    neighbors_base = _callback_neighbors_base
    prediction = _installed_query_code(_classification).get("KNeighborsClassifier.predict")
    if prediction is None:
        return None
    if distance_vote:
        # This narrower check is used only to preserve a fitted input for
        # audited distance-weighted cosine calls. Neither method uses mode.
        voting_helpers = ()
    elif "_mode" in prediction.co_names:
        voting_helpers = ((fixes, ("_mode",), (_classification,)),)
    elif "stats" in prediction.co_names and "mode" in prediction.co_names:
        if not _capture_scipy_mode(slots, functions, cells):
            return None
        voting_helpers = ()
    else:
        return None
    for module, names, aliases in (*voting_helpers,
        (extmath, ("weighted_mode",), (_classification,)),
        (neighbors_base, ("_get_weights", "_check_precomputed"), (_classification,)),
        (_classification, ("_adjusted_metric",), ()),
        (validation, ("_num_samples",), (_classification,)),
        (validation, ("check_is_fitted", "validate_data"), (_classification, neighbors_base)),
        (_tags, ("get_tags",), (neighbors_base,)),
        (arrayfuncs, ("_all_with_any_reduction_axis_1",), (_classification,)),
    ):
        for name in names:
            function = vars(module).get(name)
            if module is arrayfuncs:
                if (type(function) is not type(vars(arrayfuncs).get("min_pos"))
                        or type(function).__name__ != "fused_cython_function"
                        or function.__name__ != name
                        or function.__module__ not in (module.__name__, type(function).__module__)):
                    return None
            elif not _capture_query_function(function, module, name, slots, functions):
                return None
            for owner in (module, *aliases):
                namespace = vars(owner)
                if namespace.get(name) is not function:
                    return None
                slots.append((namespace, name, function))
    if brute:
        from sklearn.metrics._pairwise_distances_reduction import _argkmin, _argkmin_classmode, _dispatcher
        from sklearn import _config

        if (vars(_dispatcher).get("get_config") is not get_config
                or not _capture_query_function(get_config, _config, "get_config", slots, functions)):
            return None
        slots.append((vars(_dispatcher), "get_config", get_config))

        base = vars(_dispatcher).get("BaseDistancesReductionDispatcher")
        if type(base) is not type:
            return None
        slots.append((vars(_dispatcher), "BaseDistancesReductionDispatcher", base))
        for host, name, extension in ((_callback_neighbors_base, "ArgKmin", _argkmin),
                                      (_classification, "ArgKminClassMode", _argkmin_classmode)):
            dispatch = vars(_dispatcher).get(name)
            if (type(dispatch) is not type or dispatch.__bases__ != (base,)
                    or vars(host).get(name) is not dispatch):
                return None
            hierarchies.append((dispatch, dispatch.__mro__))
            slots.extend(((vars(host), name, dispatch), (vars(_dispatcher), name, dispatch)))
            # The Python dispatcher calls these dtype-specific extension types
            # directly. Py_TPFLAGS_IMMUTABLETYPE guarantees their compute
            # descriptors cannot be rebound on the class.
            for suffix in ("32", "64"):
                kernel_name = name + suffix
                kernel = vars(extension).get(kernel_name)
                if (type(kernel) is not type or not (kernel.__flags__ & (1 << 8))
                        or kernel.__name__ != kernel_name or kernel.__module__ != extension.__name__
                        or type(vars(kernel).get("compute")) is not classmethod
                        or vars(_dispatcher).get(kernel_name) is not kernel):
                    return None
                slots.append((vars(_dispatcher), kernel_name, kernel))
            metrics_owner = name if name == "ArgKminClassMode" else "BaseDistancesReductionDispatcher"
            methods.extend(((dispatch, _dispatcher, name, "compute"),
                            (dispatch, _dispatcher, "BaseDistancesReductionDispatcher", "is_usable_for"),
                            (dispatch, _dispatcher, metrics_owner, "valid_metrics")))

    for receiver, module, owner_name, name in methods:
        if not _capture_query_method(receiver, module, owner_name, name, slots, functions):
            return None
    return slots, functions, hierarchies, cells, tree_state


def _native_query_methods(model, shared_model):
    """Recheck live public and dispatcher bindings before sharing any selected-k query."""
    if type(model) is not KNeighborsClassifier or type(shared_model) is not KNeighborsClassifier:
        return False
    return _native_query_bindings(vars(model), vars(shared_model))


def _native_query_bindings(state, shared_state, *, unused_method=None, distance_vote=False):
    """Check fitted instance overrides and the installed sklearn query implementation."""
    backend, shared_backend = state.get("_fit_method"), shared_state.get("_fit_method")
    required = _QUERY_METHODS if unused_method is None else _QUERY_METHODS - {unused_method}
    if (type(backend) is not str or type(shared_backend) is not str or backend != shared_backend
            or any(name in state or name in shared_state for name in required)):
        return False
    brute = backend == "brute"
    key = (brute, unused_method) if distance_vote else brute
    bindings = _QUERY_BINDINGS.get(key)
    if bindings is None:
        try:
            bindings = _capture_query_bindings(brute, unused_method, distance_vote)
        except (ImportError, AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
            return False
        if bindings is None:
            # A pre-import override may be restored between predictions.
            return False
        _QUERY_BINDINGS[key] = bindings
    slots, functions, hierarchies, cells, tree_state = bindings
    try:
        if (any(cell.cell_contents is not value for cell, value in cells)
                or (tree_state is not None and not _stock_tree_state(tree_state))):
            return False
    except (IndexError, KeyError, RuntimeError, ValueError):  # emptied cell or concurrently changed state
        return False
    return (all(owner.__mro__ is mro for owner, mro in hierarchies)
            and _unchanged_query_bindings(slots, functions))


def _queue_dumps(queues, queue):
    """Read the serializer through the feeder selected by the process executor."""
    executor = vars(_callback_backends).get("process_executor")
    safe_queue = vars(executor).get("_SafeQueue") if type(executor) is ModuleType else None
    if type(safe_queue) is not type or type(queues) is not ModuleType:
        return None
    base = safe_queue.__base__
    if base is not vars(queues).get("Queue"):
        return None
    feeder = vars(base).get("_feed")
    if type(feeder) is not staticmethod:
        return None
    feed = feeder.__func__
    if type(feed) is not FunctionType or feed.__globals__ is not vars(queues):
        return None
    if queue is not None:
        if type(queue) is not safe_queue:
            return None
        thread = vars(queue).get("_thread")
        if thread is not None:
            # Loky captures the reducer dict when it starts the feeder. A
            # later replacement on the queue does not change the live thread.
            args = getattr_static(thread, "_args", None)
            if (getattr_static(thread, "_target", None) is not feed
                    or type(args) is not tuple or len(args) != 9
                    or args[5] is not vars(queue).get("_reducers")):
                return None
    return feed.__globals__.get("dumps")


def _stock_task_reducers(classes, dtypes, *, queue=None):
    """Check both Loky's task serializer and the stdlib serializer used on small arrays."""
    # A warm queue already holds its serializer. Missing inspection metadata
    # can prevent warning observation even when the queue can still run jobs.
    backend = sys.modules.get("joblib.externals.loky.backend")
    reduction = sys.modules.get("joblib.externals.loky.backend.reduction")
    if (type(backend) is not ModuleType or type(reduction) is not ModuleType
            or vars(backend).get("reduction") is not reduction):
        return False
    module = vars(reduction)
    queues = sys.modules.get("joblib.externals.loky.backend.queues")
    dumps = _queue_dumps(queues, queue)
    if type(dumps) is not FunctionType or module.get("dumps") is not dumps or dumps.__globals__ is not module:
        return False
    dump = module.get("dump")
    if type(dump) is not FunctionType or dump.__globals__ is not module or type(copyreg) is not ModuleType:
        return False
    tables = [vars(copyreg).get("dispatch_table"), module.get("_dispatch_table")]
    pickler = module.get("_LokyPickler")
    name = module.get("_loky_pickler_name")
    if type(pickler) is not type or type(name) is not str or name != "cloudpickle":
        return False
    parent = pickler.__base__
    if len(pickler.__bases__) != 1 or type(parent) is not type or parent.__base__ is not pickle.Pickler:
        return False
    # Loky's constructor copies the table visible on its instance and then
    # merges its own module's reducers. Only inspect that verified layout.
    concrete = vars(pickler)
    init = concrete.get("__init__")
    if ("dispatch_table" in concrete or concrete.get("_loky_pickler_cls") is not parent
            or type(init) is not FunctionType or init.__globals__ is not module):
        return False
    namespace = vars(parent)
    origin = namespace.get("__module__")
    if type(origin) is not str or origin not in ("cloudpickle.cloudpickle", "joblib.externals.cloudpickle.cloudpickle"):
        return False
    source = sys.modules.get(origin)
    dump = namespace.get("dump")
    if (type(source) is not ModuleType or vars(source).get("Pickler") is not parent
            or type(dump) is not FunctionType or dump.__globals__ is not vars(source)):
        return False
    table = namespace.get("dispatch_table")
    maps = vars(table).get("maps") if type(table) is ChainMap else None
    if type(maps) is not list:
        return False
    tables.extend(maps)
    classes = (*classes, np.ndarray, *(type(dt) for dt in dtypes))
    by_value = vars(source).get("_PICKLE_BY_VALUE_MODULES")
    if type(by_value) is not set or any(type(name) is not str for name in by_value):
        return False
    if by_value:
        for cls in classes:
            origin = cls.__module__
            if type(origin) is not str or any(origin == name or origin.startswith(name + ".") for name in by_value):
                return False
    watched_ids = {id(cls) for cls in classes}
    for table in tables:
        if type(table) is not dict:
            return False
        # A keyed lookup can call an unrelated reducer key's equality method
        # on a hash collision. Inspect identities and decline unfamiliar keys.
        for key in tuple(table):
            kind = type(key)
            if (id(key) in watched_ids
                    or kind is not type and kind is not ABCMeta and kind is not FunctionType):
                return False
    return True


def _compiled_tree_base(tree, method):
    """Identify sklearn's immutable implementation behind the public tree class."""
    name = "KDTree" if method == "kd_tree" else "BallTree"
    module_name = "sklearn.neighbors._" + method
    module = sys.modules.get(module_name)
    cls = type(tree)
    if type(cls) is not type or module is None:
        return None, None
    exports = vars(module)
    concrete, binary = exports.get(name + "64"), exports.get("BinaryTree64")
    if (cls is not exports.get(name) or cls.__module__ != module_name or cls.__qualname__ != name
            or type(concrete) is not type or type(binary) is not type
            or cls.__mro__ != (cls, concrete, binary, object)
            or not all(base.__flags__ & (1 << 8) for base in (concrete, binary))):
        return None, None
    return binary, module


def _process_tree_storage(tree, method, count_type, query_dtype):
    """Qualify the mutable public wrapper before reading its compiled pickle state."""
    from sklearn.metrics import _dist_metrics

    cls = type(tree)
    binary, module = _compiled_tree_base(tree, method)
    if binary is None:
        return False
    # sklearn's Python class only supplies documentation. Any other method
    # can change attribute binding, serialization, or reconstruction. Inspect
    # raw fields so even a descriptor installed before import never runs here.
    namespace = vars(cls)
    if any(type(key) is not str or key not in _PROCESS_TREE_FIELDS for key in namespace):
        return False
    for field in ("__dict__", "__weakref__"):
        if field in namespace:
            descriptor = namespace[field]
            if (type(descriptor) is not GetSetDescriptorType
                    or descriptor.__objclass__ is not cls or descriptor.__name__ != field):
                return False
    if vars(tree):
        return False
    for field in ("query", "__getstate__", "__setstate__", "__reduce__"):
        if field not in vars(binary) or _callback_static(cls, field) is not vars(binary)[field]:
            return False
    if _callback_static(cls, "__reduce_ex__") is not object.__reduce_ex__:
        return False
    metric_class = _FULL_MEMBERSHIP_EUCLIDEAN
    if (metric_class is None or metric_class is not vars(_dist_metrics).get("EuclideanDistance64")
            or type(metric_class) is not type or not metric_class.__flags__ & (1 << 8)):
        return False
    # The installed Cython reducers return their module's newObj callable.
    # A replaced global can otherwise construct a different tree or metric.
    native_function_type = type(vars(_dist_metrics).get("get_valid_metric_ids"))
    for owner in (module, _dist_metrics):
        new_obj = vars(owner).get("newObj")
        if (type(new_obj) is not BuiltinFunctionType
                and (type(new_obj) is not native_function_type
                     or native_function_type.__name__ != "cython_function_or_method")):
            return False
        if new_obj.__module__ != owner.__name__ or new_obj.__qualname__ != "newObj":
            return False
    tree_state = vars(binary)["__getstate__"](tree)
    if (type(tree_state) is not tuple or len(tree_state) != 13
            or type(tree_state[11]) is not metric_class or tree_state[12] is not None
            or any(type(value) is not int for value in tree_state[4:11])
            or any(type(array) is not np.ndarray or array.dtype.hasobject
                   or array.dtype.metadata is not None for array in tree_state[:4])):
        return False
    dtypes = [query_dtype, np.dtype(count_type), *(array.dtype for array in tree_state[:4])]
    node_fields = tree_state[2].dtype.fields
    if node_fields is not None:
        dtypes.extend(field[0] for field in node_fields.values())
    return _stock_task_reducers((cls, metric_class, count_type, _tree_parallel._FuncWrapper), dtypes)


def _stock_process_tree(head, query):
    """Identify NMF's native Euclidean head before changing its private query backend."""
    if (type(head) is not KNeighborsClassifier or not _plain_knn_method_lookup()
            or type(query) is not np.ndarray or query.dtype.kind != "f" or query.dtype.metadata is not None):
        return False
    state = vars(head)
    method = state.get("_fit_method")
    tree = state.get("_tree")
    weights = state.get("weights")
    spec = _FULL_MEMBERSHIP_TREES.get(method) if type(method) is str else None
    count_type = type(state.get("n_neighbors"))
    if (spec is None or type(tree) is not spec[0]
            or (count_type is not int and not any(count_type is cls for cls in _NUMPY_COUNTS))
            or "weights" not in state
            or (weights is not None and (not _plain_knn_string(weights) or weights not in ("uniform", "distance")))
            or type(state.get("metric")) is not str or type(state.get("effective_metric_")) is not str
            or state["effective_metric_"] != "euclidean" or type(state.get("effective_metric_params_")) is not dict
            or state["effective_metric_params_"]
            or type(state.get("p")) not in (int, float) or state.get("metric_params") is not None
            or type(state.get("_fit_X")) is not np.ndarray
            or type(state.get("_y")) is not np.ndarray or type(state.get("classes_")) is not np.ndarray
            or "feature_names_in_" in state or "__sklearn_tags__" in state or "__sklearn_is_fitted__" in state
            or np.geterrcall() is not None or not _native_query_bindings(state, state)):
        return False
    config = _tree_parallel.get_config()
    if (type(config) is not dict or any(type(key) is not str or type(value) not in
            (str, bool, int, float, type(None)) for key, value in config.items())):
        return False
    return _process_tree_storage(tree, method, count_type, query.dtype)


def _numeric_distance_options(options):
    """Recognize ordinary distance parameters that do not write to the query."""
    if options is None:
        return True
    if type(options) is not dict:
        return False
    for key, value in options.items():
        if type(key) is not str:
            return False
        if key == "copy" and value is True:
            continue
        if key not in ("p", "w", "V", "VI", "base", "squared", "missing_values",
                       "X_norm_squared", "Y_norm_squared"):
            return False
        if (value is not None and type(value) not in (int, float, bool)
                and not (type(value) is np.ndarray and value.dtype.kind in "buif")
                and not (isinstance(value, np.generic) and type(value) is value.dtype.type
                         and value.dtype.kind in "buif")):
            return False
    return True


_FIT_ONLY_KNN_FIELDS = frozenset((
    "__module__", "__doc__", "__qualname__", "__firstlineno__", "__static_attributes__",
    "__abstractmethods__", "_abc_impl", "__annotations__", "__annotate__", "__type_params__",
    "__init__", "fit", "set_fit_request", "set_score_request",
))


def _native_knn_class(cls):
    """A fit-only subclass can inherit sklearn's identity-sensitive prediction intact."""
    if cls is KNeighborsClassifier:
        return True
    if type(cls) is not type(KNeighborsClassifier):
        return False
    native = KNeighborsClassifier.__mro__
    lineage = cls.__mro__
    # Keep the full native lookup order, and decline any added prediction
    # method, dynamic lookup, or descriptor that could receive a borrowed query.
    return (lineage[-len(native):] == native
            and all(vars(base).keys() <= _FIT_ONLY_KNN_FIELDS for base in lineage[:-len(native)]))


def _plain_knn_string(value):
    return type(value) is str or type(value) is np.str_


def _knn_needs_original(head, coordinates, method=None):
    """Retain fitted-query identity for stock brute neighbor self-distances."""
    if (type(coordinates) is not np.ndarray or not _native_knn_class(type(head))
            or not _plain_knn_method_lookup()):
        return False
    state = vars(head)
    train = state.get("_fit_X")
    if coordinates is not train:
        return False
    # A callable weight receives computed distances. A callable metric would
    # receive query rows, so isolate that case along with precomputed input.
    weights = state.get("weights")
    unused = None
    distance_vote = (_SKLEARN_VERSION in ("1.9.0", "1.9.1", "1.10.0")
                     and _plain_knn_string(weights) and weights == "distance"
                     and all(_plain_knn_string(state.get(key)) and state[key] == "cosine"
                             for key in ("metric", "effective_metric_")))
    if type(head) is KNeighborsClassifier and distance_vote:
        # In these versions each distance-weighted method calls kneighbors
        # directly. Uniform predict can delegate to predict_proba.
        if method == "predict":
            unused = "predict_proba"
        elif method == "predict_proba":
            unused = "predict"
    return (type(train) is np.ndarray and coordinates.dtype.kind in "buif"
            and type(state.get("_fit_method")) is str and state["_fit_method"] == "brute"
            and (weights is None or callable(weights)
                 or (_plain_knn_string(weights) and weights in ("uniform", "distance")))
            and all(_plain_knn_string(state.get(key)) and state[key] not in ("pyfunc", "precomputed")
                    for key in ("metric", "effective_metric_"))
            and _numeric_distance_options(state.get("metric_params"))
            and _numeric_distance_options(state.get("effective_metric_params_"))
            and "__sklearn_tags__" not in state and "__sklearn_is_fitted__" not in state
            and _native_query_bindings(state, state, unused_method=unused, distance_vote=distance_vote))


def _head_query_input(head, coordinates, method):
    if _knn_needs_original(head, coordinates, method):
        return coordinates
    return _private_head_query(coordinates)


def _native_callback_context(model, *, full_membership=True, verified_serial_tree=False):
    """Permit proof only when omitted native calls contain no user callbacks."""
    try:
        if (type(model) is not KNeighborsClassifier
                or vars(_callback_neighbors_base).get("effective_n_jobs") is not _callback_parallel.effective_n_jobs
                or "__sklearn_tags__" in model.__dict__
                or "__sklearn_is_fitted__" in model.__dict__):
            return False
        if full_membership and (_SKLEARN_VERSION not in ("1.9.1", "1.10.0") or _JOBLIB_CALLBACK_VERSION != "1.6.0"):
            return False
        jobs = model.n_jobs
        if type(jobs) is int and jobs == 1:
            # Original effective_n_jobs returns here without backend lookup.
            return True
        if not (jobs is None or (type(jobs) is int and jobs != 0)):
            return False
        if (_callback_parallel._backend is not _CALLBACK_LOCAL
                or _callback_parallel.default_parallel_config is not _CALLBACK_DEFAULTS
                or type(_CALLBACK_DEFAULTS) is not dict):
            return False
        config = getattr(_CALLBACK_LOCAL, "config", _CALLBACK_DEFAULTS)
        if type(config) is not dict:
            return False
        current = {}
        for key in _CALLBACK_DEFAULT_KEYS:
            sentinel = _CALLBACK_SENTINELS[key]
            if _CALLBACK_DEFAULTS.get(key, _CALLBACK_MISSING) is not sentinel:
                return False
            value = config.get(key, _CALLBACK_MISSING)
            if value is _CALLBACK_MISSING:
                return False
            current[key] = (0 if key == "verbose" else None) if value is sentinel else value
        # Non-default backend hints can choose another factory or inspect its
        # flags. Retain the original route rather than emulate that resolver.
        if current["prefer"] is not None or current["require"] is not None:
            return False
        if type(current["verbose"]) is not int:
            return False
        if jobs is None:
            jobs = current["n_jobs"]
            if not (jobs is None or (type(jobs) is int and jobs != 0)):
                return False
        backend = current["backend"]
        if verified_serial_tree and backend is None:
            # The tree binding check has positively identified the current
            # backend methods, including ones restored after package import.
            return True
        if backend is None:
            registry = _callback_parallel.BACKENDS
            name = _callback_parallel.DEFAULT_BACKEND
            if (type(registry) is not dict or type(name) is not str
                    or any(type(key) is not str for key in registry)):
                return False
            factory = registry.get(name)
            if not any(factory is owner for owner in _CALLBACK_STOCK):
                return False
            owner = factory
            state = None
        else:
            owner = type(backend)
            if not any(owner is known for known in _CALLBACK_STOCK):
                return False
        originals = _CALLBACK_STOCK[owner]
        if any(_callback_static(owner, name) is not original
               for name, original in zip(_CALLBACK_CLASS_FIELDS, originals)):
            return False
        if backend is not None:
            # Class descriptors are still the captured stock objects before
            # reading the plain instance dictionary. Unknown class hashing,
            # properties and custom factories are never invoked for admission.
            state = object.__getattribute__(backend, "__dict__")
            if type(state) is not dict:
                return False
            if any(name in state for name in ("effective_n_jobs", "in_main_thread", "__getattribute__")):
                return False
            nesting = state.get("nesting_level", None)
            if not (nesting is None or (type(nesting) is int and nesting >= 0)):
                return False
            for name in ("uses_threads", "supports_sharedmem"):
                if name in state and type(state[name]) is not bool:
                    return False
        return True
    except Exception:
        return False


def _is_integer_index(value):
    # NumPy durations register as Integral and can compare equal to integers.
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_, np.timedelta64))


def _has_euclidean_metric(model):
    metric = getattr(model, "effective_metric_", None)
    params = getattr(model, "effective_metric_params_", None)
    return type(metric) is str and metric == "euclidean" and type(params) is dict and not params


def _query_string(value):
    """Read a stock string value, including enums, without calling custom comparisons."""
    cls = type(value)
    if cls is str or cls is np.str_:
        return str(value)
    if ((type(cls) is type or type(cls) is EnumType) and issubclass(cls, str) and not callable(value)
            and all(getattr_static(cls, key) is vars(str)[key] for key in ("__eq__", "__ne__", "__hash__"))):
        return str.__str__(value)
    return None


def _distant_count(value):
    """Read an ordinary neighbor count without invoking custom operators."""
    kind = type(value)
    if kind is int:
        return value
    if any(kind is t for t in _NUMPY_COUNTS):
        return int(value)
    if ((type(kind) is type or type(kind) is EnumType) and kind is not bool and issubclass(kind, int)
            and all(getattr_static(kind, key) is vars(int)[key] for key in
                    ("__index__", "__int__", "__eq__", "__ne__", "__lt__", "__gt__", "__le__", "__ge__"))):
        return int.__index__(value)
    return None


_QUERY_NUMBERS = (int, float, *_NUMPY_COUNTS, np.float16, np.float32, np.float64, np.longdouble)


def _plain_distant_lookup():
    return (_plain_knn_method_lookup()
            and type(_callback_static(KNeighborsClassifier, "__dict__")) is GetSetDescriptorType)


def _plain_distant_options(head):
    # Estimator tags can compare the live metric even on a fitted
    # tree. A comparison hook can change state or raise an exception.
    if not _plain_distant_lookup():
        return False
    state = vars(head)
    if (type(state) is not dict or any(type(key) is not str for key in state)
            or not {"weights", "n_neighbors", "metric", "metric_params", "p"} <= state.keys()):
        return False
    weights = state["weights"]
    p = state["p"]
    jobs = state.get("n_jobs")
    # Uniform prediction can compare the exponent even on a tree.
    params = state.get("metric_params")
    if params is not None and (type(params) is not dict or any(
            type(key) is not str or key not in ("p", "w") or
            (value is not None and not any(type(value) is t for t in _QUERY_NUMBERS))
            for key, value in params.items())):
        return False
    return (_distant_count(state.get("n_neighbors")) is not None
            and (jobs is None or _distant_count(jobs) is not None)
            and (p is None or any(type(p) is t for t in _QUERY_NUMBERS))
            and _query_string(state.get("metric")) is not None
            and (weights is None or _query_string(weights) in ("uniform", "distance")))


def _plain_distant_head(head):
    if (type(head) is not KNeighborsClassifier or not _plain_knn_method_lookup()
            or not _plain_query_storage(head)):
        return False
    state = vars(head)
    # Native shape and feature checks can also delegate comparisons.
    if ("__sklearn_tags__" in state or "__sklearn_is_fitted__" in state
            or not _plain_distant_options(head) or state.get("outputs_2d_") is not False
            or not _plain_feature_names(state.get("feature_names_in_"))
            or any(_distant_count(state[key]) is None for key in ("n_samples_fit_", "n_features_in_")
                   if key in state)):
        return False
    return True


def _native_distant_methods(head):
    if not _plain_distant_head(head):
        return False
    state = vars(head)
    if type(state.get("_fit_method")) is not str:
        state = dict(state, _fit_method=_query_string(state.get("_fit_method")))
    return _native_query_bindings(state, state)


def _euclidean_query(state, method, weights):
    """Require the geometry used by the selected prediction path."""
    params = state.get("effective_metric_params_")
    if (_query_string(state.get("effective_metric_")) not in ("euclidean", "l2")
            or type(params) is not dict or params):
        return False
    # Uniform brute predictions can dispatch on the current metric
    # even if the fitted effective metric still says Euclidean.
    if method != "brute" or weights != "uniform" or state["weights"] is None:
        return True
    metric = _query_string(state.get("metric"))
    if metric not in ("euclidean", "l2", "minkowski"):
        return False
    params = state.get("metric_params")
    if params is not None and params.get("w") is not None:
        return False
    if metric == "minkowski":
        return state.get("p") == 2
    return True


def _distant_rows(train, query):
    """Screen for severe scale gaps in the actual KNN coordinates."""
    if type(train) is np.memmap:
        train = np.asarray(train)
    if type(query) is np.memmap:
        query = np.asarray(query)
    if (type(train) is not np.ndarray or type(query) is not np.ndarray
            or query.ndim != 2 or train.ndim != 2 or query.shape[1] != train.shape[1]
            or not query.size or not train.size or train.dtype.kind != "f"
            or query.dtype.kind != "f" or max(query.itemsize, train.itemsize) > 8):
        return None
    # Compare by coordinate so a large unrelated column cannot mask a
    # remote query. A short prefix gives a cheaper lower bound on the peaks.
    # A lower bound suffices for ordinary positive training projections.
    prefix = train[:8].max(axis=0)
    if max(float(query.max()), -float(query.min())) < 256. * float(prefix.min()):
        return None
    maxima = np.maximum(query.max(axis=0), -query.min(axis=0))
    # A few rows from across the fit can prove that all active
    # coordinates are ordinary, including on class-ordered inputs.
    step = max(1, len(train) // 64) | 1
    sample = train[::-step]
    with np.errstate(over="ignore"):
        if len(sample) < len(train):
            peaks = np.maximum(sample.max(axis=0), -sample.min(axis=0)).astype(float, copy=False)
            peaks = np.maximum(peaks, prefix)
            pending = (maxima > 0) & (maxima >= peaks * 256.)
            if not pending.any():
                return None
            for bound in _extra_peaks(train):
                pending &= ~(maxima < bound * 256.)
                if not pending.any():
                    return None
        high = _column_extreme(train).astype(float, copy=False)
        if not np.any((maxima > 0) & (maxima >= high * 256.)):
            return None
        peaks = np.maximum(high, -_column_extreme(train, high=False))
        threshold = peaks * 256.
        if not np.any((maxima > 0) & (maxima >= threshold)):
            return None
    # Full-column extrema propagate NaN and infinity. A second scan of
    # the original mapped training data can invoke custom array methods.
    if not np.isfinite(maxima).all() or not np.isfinite(peaks).all():
        return None
    # Unused coordinates contribute equally to every distance. A large
    # value there can still conceal distance differences in other columns.
    threshold[peaks == 0] = float(peaks.max()) * 256.
    mask = np.zeros(len(query), dtype=bool)
    for j in np.flatnonzero((maxima > 0) & (maxima >= threshold)):
        magnitude = np.abs(query[:, j])
        mask |= (magnitude > 0) & (magnitude >= threshold[j])
    return np.flatnonzero(mask) if mask.any() else None


def _square_key(d):
    """Filter impossible square products. Equal keys still need a proof."""
    # A rational square has an even power of every prime. After stripping
    # that prime, its numerator and denominator have the same quadratic
    # character. Collisions only trigger an exact product check.
    key = 0
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        n = d
        while n % p == 0:
            n //= p
        key = 2*key + (pow(n, p//2, p) == 1)
    return key


def _rational_votes(distances, labels, count, labels_only=False):
    """Identify equal votes and rational probabilities without factoring.

    Two reciprocal roots differ by a rational factor exactly when the
    product of their integer radicands is square. Distinct square classes
    give linearly independent radicals over the rationals.
    """
    from collections import Counter
    from fractions import Fraction

    signatures = [{} for _ in range(count)]
    totals = {}
    common = math.gcd(*distances)
    # After dividing by the GCD, distinct nearby a,b satisfy
    # 0 < a+b-2 sqrt(ab) < 1.
    # Their product cannot be a square. Group by distance directly.
    separate = ((distances[-1] - distances[0])**2 < 4 * distances[0] * common)
    known = {}
    buckets = {}
    # Repeated votes would otherwise add the same fractions to both
    # the class signature and the total for its square class.
    pairs = zip(distances, labels)
    if labels_only:
        entries = ((pair, 1) for pair in pairs)
    else:
        entries = Counter(pairs).items()
    for (d, y), copies in entries:
        if d not in known:
            if not separate:
                key = _square_key(d // common) if len(distances) >= 64 else 0
                bucket = buckets.setdefault(key, [])
                for a in bucket:
                    # Representatives are in ascending order. Once a is
                    # too close to d, every remaining one is too close too.
                    if (d - a)**2 < 4 * a * common:
                        break
                    r = math.isqrt(a*d)
                    if r*r == a*d:
                        # 1/sqrt(d) = (a/r) / sqrt(a).
                        known[d] = a, Fraction(a, r)
                        break
            if d not in known:
                if not separate:
                    bucket.append(d)
                if not labels_only:
                    totals[d] = 0
                known[d] = d, Fraction(1)
        group, multiplier = known[d]
        if copies > 1:
            multiplier *= copies
        if not labels_only:
            totals[group] += multiplier
        row = signatures[y]
        row[group] = row.get(group, 0) + multiplier
    probabilities = {}
    if labels_only:
        return signatures, probabilities
    for i, row in enumerate(signatures):
        if not row:
            probabilities[i] = 0.
        elif len(row) == len(totals):
            first = next(iter(totals))
            ratio = row[first] / totals[first]
            if all(row[k] == ratio*v for k, v in totals.items()):
                probabilities[i] = float(ratio)
    return signatures, probabilities


def _weighted_result(distances, labels, count, *, operation=None):
    """Prove the requested winner, rounded probabilities, or both."""
    labels_only = operation == "predict"
    # Equal class proportions at each distinct distance prove the
    # probabilities immediately. Stop on the first different group.
    if len(labels) >= 8:
        first = None
        start = 0
        while start < len(labels):
            end = start
            counts = {}
            while end < len(labels) and distances[end] == distances[start]:
                c = labels[end]
                counts[c] = counts.get(c, 0) + 1
                end += 1
            if first is None:
                first, size = counts, end
            elif (len(counts) != len(first) or any(
                    value * size != first.get(c, 0) * (end - start) for c, value in counts.items())):
                break
            start = end
        else:
            winner = min(first, key=lambda c: (-first[c], c))
            return winner, None if labels_only else [first.get(i, 0) / size for i in range(count)]
    certified = None
    bits = 80
    signatures = None
    rational = {}
    while True:
        lower = [0] * count
        upper = [0] * count
        top = distances[0] << (2*bits)
        previous = None
        for c, d in zip(labels, distances):
            if d != previous:
                previous = d
                w = math.isqrt(top // d)
                high = w + (w*w*d != top)
            lower[c] += w
            upper[c] += high
        if not labels_only:
            lo, hi = sum(lower), sum(upper)
        best = max(lower)
        candidates = [i for i, x in enumerate(upper) if x >= best]
        while True:
            probs = certified if labels_only or certified is not None else [
                rational.get(i, x / hi) for i, x in enumerate(lower)]
            rounded = labels_only or certified is not None or all(
                i in rational or probs[i] == x / lo for i, x in enumerate(upper))
            if rounded and operation == "predict_proba":
                return None, probs
            if rounded and (len(candidates) == 1 or (signatures is not None and
                    all(signatures[i] == signatures[candidates[0]] for i in candidates))):
                return candidates[0], probs
            # Near equal distances can hide strict second-order differences.
            # Allow one extra doubling there before resolving exact ties.
            # Apply proofs of equality to the current bounds immediately.
            limit = distances[-1].bit_length()
            if distances[-1] < 2 * distances[0]:
                limit *= 2
            if signatures is not None or bits < max(160, limit):
                break
            signatures, rational = _rational_votes(distances, labels, count, labels_only)
        if bits == 80 and rounded and len(labels) >= 8:
            # Only the order of the contenders is unresolved. Subtract
            # their common votes at each distance without changing that
            # order. Any requested scores already describe the full sample.
            certified = probs
            contenders = set(candidates)
            groups = {}
            for d, c in zip(distances, labels):
                if c in contenders:
                    counts = groups.setdefault(d, {})
                    counts[c] = counts.get(c, 0) + 1
            distances, labels = [], []
            for d, counts in groups.items():
                common = min(counts.values()) if len(counts) == len(contenders) else 0
                for c, n in counts.items():
                    if n > common:
                        distances.extend([d] * (n - common))
                        labels.extend([c] * (n - common))
            if not distances:
                return candidates[0], certified
        bits *= 2


def _coordinate_scale(train):
    """Find a common power of two that clears every dyadic denominator."""
    exponent = 0
    width = max(1, 65536 // train.shape[1])
    for start in range(0, len(train), width):
        tile = train[start:start + width]
        smallest = float(np.min(np.abs(tile), where=tile != 0, initial=np.inf))
        if math.isfinite(smallest):
            exponent = max(exponent, 53 - math.frexp(smallest)[1])
    return 1 << min(exponent, 1074)


def _integer_coordinates(row, scale):
    return [n * (scale // d) for n, d in map(float.as_integer_ratio, row.tolist())]


def _box_candidates(points, probe, candidates, k, *, split=True):
    """Bound the distance above the nearest point in the candidates' box."""
    subset = points if len(candidates) == len(points) else points[candidates]
    if not split:
        varying = subset.min(axis=0) != subset.max(axis=0)
        subset, probe = subset[:, varying], probe[varying]
    with np.errstate(under="ignore"):
        score = np.zeros(len(candidates))
        active = []
        different = False
        for j, col in enumerate(subset.T):
            low, high = float(col.min()), float(col.max())
            if low == high:
                continue
            different = True
            q = float(probe[j])
            nearest = min(max(q, low), high)
            delta = np.subtract(col, nearest, dtype=float)
            # Both terms have the same sign. The omitted squared
            # distance from q to the interval is common to all points.
            score += delta * (delta + 2*(nearest - q))
            if nearest != q:
                active.append((j, q - nearest))
        if not different:
            return candidates[:k]
        kth = np.partition(score, k-1)[k-1]
        # Nonnegative sums give a relative bound. For the screened
        # range (magnitudes <= 2**350, width <= 2**30) even flushing
        # binary64 subnormals in the differences costs < 2**-620.
        guard = 32 * np.finfo(float).eps * len(probe) * kth + 2.**-620
        kept = candidates[score <= kth + guard]
        if not split or len(active) < 2 or len(kept) <= max(32, 2*k):
            return kept
        # Partition once by the largest improvement over a far
        # endpoint. Each group gets its own tighter box.
        peak = np.zeros(len(kept))
        keys = np.full(len(kept), -1, dtype=np.intp)
        for j, factor in active:
            part = np.multiply(points[kept, j], factor, dtype=float)
            part -= part.min()
            keys[part > peak] = j
            np.maximum(peak, part, out=peak)
    # The grouping need not predict the winner. A point beaten by k
    # others within its group cannot be a global neighbor.
    values = np.unique(keys)
    if len(values) <= 1 or len(values) > len(kept) // max(k, 16):
        return kept
    groups = []
    for key in values:
        group = kept[keys == key]
        if len(group) > k:
            group = _box_candidates(points, probe, group, k, split=False)
        groups.append(group)
    return np.concatenate(groups)


def _distant_votes(train, query, k, labels, classes, weighted, *, operation=None):
    """Rank with exact squared distances. Input order breaks exact ties."""
    # Equal training points have equal distances from every query. For
    # 1-NN only the first occurrence of any given point can be selected.
    high, low = train.max(axis=0), train.min(axis=0)
    varying = high != low
    if not varying.any():
        votes = np.bincount(labels[:k], minlength=len(classes))
        result = int(votes.argmax()), None if operation == "predict" else votes / k
        for _ in query:
            yield result
        return
    if k == 1 and len(train) >= 32 and len(query) >= 4 and train.size <= 262144:
        if len(np.unique(train[:32], axis=0)) < 24:
            _, first = np.unique(train, axis=0, return_index=True)
            keep = np.sort(first)
            train = train[keep]
            labels = labels[keep]
    scale = None
    width = train.shape[1]
    cache = {}
    # Constant coordinates add the same term to every score. Omit them
    # only from the screen, retaining full distances for inverse weights.
    fixed = not varying.all()
    if fixed:
        high, low = high[varying], low[varying]
    peak = max(float(high.max()), -float(low.min()))
    norms = None
    if 2.**-350 <= peak <= 2.**350 and width <= 2**30 and k < len(train):
        points = train[:, varying] if fixed else train
        with np.errstate(under="ignore"):
            norms = np.einsum("ij,ij->i", points, points, dtype=float)

    def scores(indices):
        for j in indices:
            i = int(j)
            pair = cache.get(i)
            if pair is None:
                point = _integer_coordinates(train[i], scale)
                pair = (point, sum(v*v for v in point))
                if len(cache)*width < 65536:
                    cache[i] = pair
            point, norm = pair
            yield norm*d - 2*scale*sum(map(mul, q, point)), i

    for row in query:
        candidates = range(len(train))
        probe = row[varying] if fixed else row
        magnitude = max(peak, float(probe.max()), -float(probe.min()))
        # Bound both dot-product reductions and the subtraction. Widen the
        # kth score by twice the error before discarding any point.
        if norms is not None and magnitude <= 2.**350:
            with np.errstate(under="ignore"):
                reduced = norms - 2*np.einsum("ij,j->i", points, probe, dtype=float)
            guard = 32 * np.finfo(float).eps * width**2 * peak * magnitude
            cutoff = np.partition(reduced, k-1)[k-1] + guard
            candidates = np.flatnonzero(reduced <= cutoff)
            if len(candidates) > k and len(candidates) >= 32:
                candidates = _box_candidates(points, probe, candidates, k)
        if len(candidates) == k and (not weighted or k == 1):
            counts = np.bincount(labels[candidates], minlength=len(classes))
            yield int(counts.argmax()), None if operation == "predict" else counts / k
            continue
        if scale is None:
            scale = _coordinate_scale(train)
        d = _coordinate_scale(row[None, :])
        q = _integer_coordinates(row, d)
        selected = nsmallest(k, scores(candidates))
        y = [int(labels[i]) for _, i in selected]
        if weighted and k > 1:
            base = sum(v * v for v in q) * scale**2
            distances = [base + d*score for score, _ in selected]
            if distances[0] == 0:
                y = y[:distances.count(0)]
            else:
                yield _weighted_result(distances, y, len(classes), operation=operation)
                continue
        counts = [0] * len(classes)
        for c in y:
            counts[c] += 1
        yield counts.index(max(counts)), None if operation == "predict" else [v / len(y) for v in counts]


def _direct_tree_array(head, train):
    """Recognize the native data view retained when fitting directly from a tree."""
    from ._knn_execution import _stored

    method = _stored(head, "_fit_method")
    spec = _FULL_MEMBERSHIP_TREES.get(method) if type(method) is str else None
    tree = _stored(head, "_tree")
    if spec is None or type(tree) is not spec[0]:
        return None
    binary, _ = _compiled_tree_base(tree, method)
    data = getattr_static(spec[0], "data", None)
    if (binary is None or type(data) is not GetSetDescriptorType
            or data is not vars(binary).get("data")):
        return None
    view = data.__get__(tree, spec[0])
    if type(train) is not type(view) or train.base is not view.base:
        return None
    # The accessor creates a new memoryview. Require exactly the same
    # elements in the same order, including for sliced or reversed views.
    a, b = np.asarray(train), np.asarray(view)
    if (a.shape == b.shape and a.strides == b.strides and a.dtype == b.dtype
            and a.ctypes.data == b.ctypes.data):
        return a
    return None


def _distant_query(head, query):
    if type(head) is not KNeighborsClassifier or not _plain_distant_lookup():
        return None
    state = vars(head)
    if type(state) is not dict or any(type(key) is not str for key in state):
        return None
    train = state.get("_fit_X")
    if not _plain_query_array(train):
        train = _direct_tree_array(head, train)
    if train is None or not _plain_query_array(query):
        return None
    indices = _distant_rows(train, query)
    if indices is None:
        return None
    k = _distant_count(state.get("n_neighbors"))
    if (k is None or not _native_distant_methods(head)
            or not _plain_query_array(state.get("_y")) or not _plain_query_array(state.get("classes_"))
            or _KNNQueryReuse._unsupported(k, head, query, distant_train=train) is not None):
        return None
    backend = _query_string(state.get("_fit_method"))
    if backend in ("kd_tree", "ball_tree"):
        tree = state.get("_tree")
        # A fit from an existing neighbor estimator inherits its tree
        # even when the receiving estimator reports a different metric.
        owner = _FULL_MEMBERSHIP_TREES[backend][0]
        binary, _ = _compiled_tree_base(tree, backend)
        if binary is None or type(tree) is not owner:
            return None
        query_method = vars(binary).get("query")
        getstate = vars(binary).get("__getstate__")
        # Even a static search for a shadowing method can compare
        # a user-supplied dictionary key. Validate storage first.
        attributes = _plain_instance_state(tree)
        if (attributes is None or "query" in attributes or query_method is None or getstate is None
                or getattr_static(owner, "__getattribute__") is not object.__getattribute__
                or getattr_static(owner, "__getattr__", None) is not None
                or "query" in vars(owner)
                or getattr_static(owner, "query") is not query_method
                or getattr_static(owner, "__getstate__") is not getstate
                or _FULL_MEMBERSHIP_EUCLIDEAN is None):
            return None
        saved = getstate(tree)
        if (type(saved) is not tuple or len(saved) != 13
                or type(saved[11]) is not _FULL_MEMBERSHIP_EUCLIDEAN):
            return None
    return indices


def _correct_distant(head, query, operation, original, indices, joint=None):
    state = vars(head)
    train = np.asarray(state["_fit_X"])
    k = _distant_count(state["n_neighbors"])
    classes = np.asarray(state["classes_"])
    answer = original.copy()
    if operation == "predict" and joint and np.array_equal(joint["indices"], indices):
        # A combined prediction already proved the order of these votes
        # alongside their probabilities on this same projection.
        answer[indices] = joint["labels"]
        return answer
    if k == len(train) and head.weights != "distance":
        # Every point has one vote regardless of the query or neighbor order.
        counts = np.bincount(np.asarray(state["_y"]), minlength=len(classes))
        if operation == "predict":
            answer[indices] = classes[counts.argmax()]
        else:
            answer[indices] = counts / k
            if joint is not None:
                joint.update(indices=indices, labels=classes[counts.argmax()])
        return answer
    rows = np.asarray(query)[indices]
    if len(rows) > 1:
        distinct, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.ravel()
    else:
        distinct, inverse = rows, [0]
    paired = joint is not None and operation == "predict_proba" and head.weights != "uniform"
    votes = _distant_votes(train, distinct, k, np.asarray(state["_y"]), classes,
                           head.weights == "distance", operation=None if paired else operation)
    if operation == "predict":
        answer[indices] = classes[[winner for winner, _ in votes]][inverse]
    elif paired:
        winners, scores = zip(*votes)
        joint.update(indices=indices, labels=classes[list(winners)][inverse])
        answer[indices] = np.asarray(scores)[inverse]
    else:
        answer[indices] = np.array([prob for _, prob in votes])[inverse]
    return answer


class _KNNQueryReuse:
    """Share neighbor order only among fitted heads with identical training data.

    ``models`` contains successful, independently fitted heads indexed by k.
    Unknown sklearn state, sparse inputs, callable weights and other metrics use
    the public selected-k estimator. A query error or any uncertain row also
    falls back for the whole original query batch, preserving its kernel shape.
    Private fitted-state use is deliberately confined to this adapter.
    """

    def __init__(self, models, query, *, _study_call_contract=None, _head_fit_input=None,
                 _query_values=None, _native_input_validation=False, _nmf_head=False, _nmf_knn_jobs=None):
        self.models = models
        self._nmf_head = _nmf_head
        self._nmf_knn_jobs = _nmf_knn_jobs
        self.query = query
        # Only the study can identify the array it just passed to every head's fit.
        self._fresh_kd_coordinates = _head_fit_input if type(_head_fit_input) is np.ndarray else None
        # Sparse matrices deliberately reject len(); their unsupported path
        # must still reach the ordinary public estimator.
        values = query if _query_values is None else _query_values
        self.query_rows = values.shape[0] if hasattr(values, "shape") else len(values)
        self.groups = []
        self.by_k = {}
        self.query_seconds = 0.0
        for k, model in models.items():
            reason = ("native_pipeline_input_validation" if _native_input_validation
                      else self._unsupported(k, model, query))
            if reason is None and _nmf_head and _distant_rows(model._fit_X, query) is not None:
                reason = "extreme_query"
            if reason is not None:
                self.by_k[k] = (None, reason)
                continue
            group = next((group for group in self.groups
                          if self._same_geometry(group["model"], model)), None)
            if group is None:
                group = {"model": model, "ks": [], "queried": False,
                         "key": len(self.groups), "warnings": [],
                         "query_seconds": 0.0}
                self.groups.append(group)
            group["ks"].append(k)
            if k > group["model"].n_neighbors:
                group["model"] = model
            self.by_k[k] = (group, None)
        if _study_call_contract is not None:
            self._install_study_contract(_study_call_contract)

    @staticmethod
    def _unsupported(k, model, query, *, distant_train=None):
        distant = distant_train is not None
        if type(model) is not KNeighborsClassifier:
            return "unsupported_estimator"
        weights = getattr(model, "weights", None)
        if distant:
            weights = "uniform" if weights is None else _query_string(weights)
        if type(weights) is not str or weights not in {"uniform", "distance"}:
            return "callable_or_unsupported_weights"
        method = getattr(model, "_fit_method", None)
        if distant:
            method = _query_string(method)
        if type(method) is not str or method not in {"brute", "kd_tree", "ball_tree"}:
            return "unknown_neighbor_backend"
        if distant:
            if not _euclidean_query(vars(model), method, weights):
                return "non_euclidean_metric"
        elif not _has_euclidean_metric(model):
            return "non_euclidean_metric"
        train = distant_train if distant else getattr(model, "_fit_X", None)
        classes = getattr(model, "classes_", None)
        encoded = getattr(model, "_y", None)
        if distant:
            train, query, encoded = np.asarray(train), np.asarray(query), np.asarray(encoded)
        if (not isinstance(train, np.ndarray) or not isinstance(query, np.ndarray)
                or train.ndim != 2 or query.ndim != 2
                or train.dtype not in (np.dtype("float32"), np.dtype("float64"))
                or query.dtype not in (np.dtype("float32"), np.dtype("float64"))
                or not isinstance(classes, np.ndarray) or classes.ndim != 1
                or not isinstance(encoded, np.ndarray) or encoded.ndim != 1
                or len(encoded) != len(train) or query.shape[1] != train.shape[1]
                or not len(query)):
            return "unsupported_fitted_state_or_array"
        if distant:
            # This is the count from the fitted head itself, not a grid key.
            return None if type(k) is int and 1 <= k <= len(train) else "unsupported_neighbor_count"
        if not _is_integer_index(model.n_neighbors) or not 1 <= model.n_neighbors <= len(train):
            return "unsupported_neighbor_count"
        if not _is_integer_index(k) or k != model.n_neighbors:
            return "neighbor_key_mismatch"
        return None

    @staticmethod
    def _same_geometry(left, right):
        return (left._fit_X is right._fit_X
                and left._fit_method == right._fit_method
                and left.weights == right.weights
                and np.array_equal(_label_values(left.classes_), _label_values(right.classes_))
                and np.array_equal(left._y, right._y))

    def _query(self, group):
        if group["queried"]:
            return
        model = group["model"]
        start = time.perf_counter()
        with warning_state_guard(), warnings.catch_warnings(record=True) as caught:
            group["queried"] = True
            warnings.simplefilter("always")
            try:
                count = min(len(model._fit_X), max(group["ks"]) + 1)
                check_knn_query(model, self.query)
                group["distances"], group["indices"] = model.kneighbors(
                    self.query, n_neighbors=count)
            except ConcurrentOperationError:
                group["queried"] = False
                raise
            except Exception as error:
                # An optimization error must not suppress a valid smaller-k
                # candidate. Each public selected-k call is still attempted.
                group["error_type"] = type(error).__name__
                group["error"] = str(error)
            finally:
                group["query_seconds"] = time.perf_counter() - start
                self.query_seconds += group["query_seconds"]
        group["warnings"] = list(caught)

    def _prefix_votes(self, group):
        # The caller admits only ordinary policy and finite native distances.
        # Keep all per-head guards; this only avoids building unused prefixes.
        if "prefix_votes" not in group and not group.get("prefix_unavailable", False):
            try:
                model = group["model"]
                distances = group["distances"]
                epsilon = np.finfo(distances.dtype).eps
                ks = []
                selected_ks = group["ks"]
                if group.get("study_short_query_active", False):
                    selected_ks = [value for value in selected_ks
                                   if value < len(model._fit_X)]
                for selected_k in sorted(selected_ks):
                    if selected_k == len(model._fit_X):
                        ks.append(selected_k)
                    else:
                        left, right = distances[:, selected_k - 1], distances[:, selected_k]
                        radius = np.maximum(np.abs(left), np.abs(right))
                        near_boundary = np.abs(right - left) <= 64.0 * epsilon * radius
                        if not near_boundary.any():
                            ks.append(selected_k)
                if len(ks) < 2:
                    group["prefix_unavailable"] = True
                    group["prefix_skip_reason"] = "fewer_than_two_boundary_clean_heads"
                    return None
                maximum = ks[-1]
                distance = distances[:, :maximum]
                # Sorted native distances put zero neighbors first; this
                # max-prefix mask equals the original mask at every positive k.
                if model.weights == "uniform":
                    weights = np.ones_like(distance)
                else:
                    zero = distance == 0
                    with np.errstate(divide="ignore", over="ignore"):
                        weights = 1.0 / distance
                    zero_rows = zero.any(axis=1)
                    weights[zero_rows] = zero[zero_rows]
                encoded = model._y[group["indices"][:, :maximum]]
                all_votes = np.empty((len(ks), self.query_rows, len(model.classes_)),
                                     dtype=np.float64)
                starts = np.asarray([0] + ks[:-1], dtype=np.intp)
                # Sorted unique positive ks fill every prefix exactly when H=K.
                complete_prefix = len(ks) == maximum
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    for j in range(len(model.classes_)):
                        masked = weights * (encoded == j)
                        if complete_prefix:
                            prefix = np.cumsum(masked, axis=1, dtype=np.float64)
                        else:
                            intervals = np.add.reduceat(masked, starts, axis=1,
                                                        dtype=np.float64)
                            prefix = np.cumsum(intervals, axis=1, dtype=np.float64)
                        for position, selected_k in enumerate(ks):
                            all_votes[position, :, j] = prefix[:, position]
                # Publish only complete selected-k rows, after all classes.
                group["prefix_votes"] = {selected_k: all_votes[position]
                                         for position, selected_k in enumerate(ks)}
            except Exception as error:
                # Internal diagnostics only; optional failure uses the original
                # selected-k calculation and never exposes partial votes.
                group["prefix_unavailable"] = True
                group["prefix_error_type"] = type(error).__name__
                group["prefix_error"] = str(error)
        return group.get("prefix_votes")

    def predict(self, k, *, probabilities=False, decision_threshold=None, positive_index=None):
        """Return predictions (or probabilities), diagnostics and shared warnings."""
        model = self.models[k]
        group, reason = self.by_k[k]
        # Dictionary lookup can match integer keys to booleans or floats.
        # Such a lookup value cannot safely index a neighbor array.
        if type(k) is not int and not _is_integer_index(k):
            group, reason = None, "neighbor_key_mismatch"
        study_plan = self._study_plan_for_call(
            group, k, probabilities, decision_threshold, positive_index)
        metadata = {"accelerated": False, "shared_query_attempted": False,
                    "public_fallback_query_rows": self.query_rows}
        if group is None or (len(group["ks"]) == 1 and study_plan is None):
            metadata["reason"] = reason or "single_head_backend"
            return self._public(model, probabilities), metadata, []
        if decision_threshold is not None:
            if not _is_integer_index(positive_index) or not 0 <= positive_index < len(model.classes_):
                raise IndexError("decision_threshold requires a valid positive class index.")
            if not isinstance(decision_threshold, Real) or isinstance(decision_threshold, np.timedelta64):
                raise TypeError("decision_threshold must be a real scalar.")
        if model._fit_method == "ball_tree":
            # Rounded pruning can depend on query width. Even a one-leaf or
            # full-width search runs the selected head's Joblib callbacks.
            metadata["reason"] = "selected_width_ball_tree"
            return self._public(model, probabilities), metadata, []
        shared = group["model"]
        if model._fit_method == "kd_tree":
            # A worker pool can schedule batches and run completion callbacks
            # for each selected query. Only the serial path is qualified.
            jobs = (vars(model).get("n_jobs"), vars(shared).get("n_jobs"))
            if (any(value is not None and (type(value) is not int or value != 1) for value in jobs)
                    or not _plain_tree_dispatch() or "query" in vars(KDTree)
                    or any(type(getattr(head, "_tree", None)) is not KDTree or "query" in getattr(head._tree, "__dict__", {})
                           for head in (model, shared))):
                metadata["reason"] = "selected_width_kd_tree_dispatch"
                return self._public(model, probabilities), metadata, []
            # Group members share _fit_X by identity. A prebuilt index can use
            # a different metric or different pruning bounds for those coordinates.
            if self._fresh_kd_coordinates is not model._fit_X:
                metadata["reason"] = "unverified_kd_tree_geometry"
                return self._public(model, probabilities), metadata, []
        if not _native_query_methods(model, shared):
            metadata["reason"] = "changed_neighbor_method"
            return self._public(model, probabilities), metadata, []
        serial_tree = model._fit_method == "kd_tree"
        if (not _native_callback_context(model, full_membership=study_plan is not None, verified_serial_tree=serial_tree)
                or (shared is not model and not _native_callback_context(
                    shared, full_membership=study_plan is not None, verified_serial_tree=serial_tree))):
            metadata["reason"] = "changed_neighbor_callback_context"
            return self._public(model, probabilities), metadata, []
        if model._fit_method == "brute" and (
                get_config().get("enable_cython_pairwise_dist") is not True
                or self.query.dtype != model._fit_X.dtype or not model._fit_X.flags.c_contiguous):
            # Chunked brute can execute Joblib tasks and the selected head's
            # reduction callback at a different width, even with n_jobs=1.
            metadata["reason"] = "selected_width_chunked_brute"
            return self._public(model, probabilities), metadata, []
        planned_full_votes = None
        if study_plan is None:
            self._query(group)
        else:
            planned_full_votes = self._study_query(group, study_plan, k, probabilities)
        metadata.update(shared_query_attempted=True, shared_query_key=group["key"],
                        backend=model._fit_method)
        if (study_plan is not None and study_plan["sole_full_head"]
                and planned_full_votes is None):
            # Baseline sole-head behavior is one public prediction call. Do
            # not add a full shared retry or duplicate its visible warnings.
            metadata["reason"] = "single_head_backend"
            return self._public(model, probabilities), metadata, []
        if "error" in group:
            metadata["reason"] = "shared_query_failed"
            return self._public(model, probabilities), metadata, group["warnings"]
        distances, indices = group["distances"], group["indices"]
        # The shared query arrays are privately owned and immutable for this
        # adapter's lifetime. Qualify the complete max-k-plus-one matrix once.
        if "invalid_distance" not in group:
            group["invalid_distance"] = ~np.isfinite(distances).all(axis=1)
        invalid_distance = group["invalid_distance"]
        if invalid_distance.any():
            # Even finite input can overflow distance arithmetic. In particular
            # inf - inf is NaN and would evade the ordinary boundary-tie guard.
            # Do not qualify cached neighbor order in this state.
            metadata.update(reason="nonfinite_neighbor_distances",
                            invalid_distance_rows=int(invalid_distance.sum()))
            return self._public(model, probabilities), metadata, group["warnings"]
        # Reordering qualification is permitted only under the ordinary
        # NumPy policy: strict underflow/error paths retain their original order.
        # The public selected-k call still receives the entire original batch.
        early_boundary = None
        threshold_is_valid = (
            decision_threshold is None
            or (type(decision_threshold) is float
                and 0.0 <= decision_threshold <= 1.0))
        if (k < len(model._fit_X) and threshold_is_valid
                and np.geterr() == {"divide": "warn", "over": "warn",
                                    "under": "ignore", "invalid": "warn"}):
            cached_prefix = group.get("prefix_votes")
            if cached_prefix is not None and k in cached_prefix:
                # Successful publication already proved this exact k clean on
                # the same immutable distances. The earlier finite-distance
                # guard established this private mask is all false; the tail
                # only reads it, and creates a fresh uncertainty union.
                early_boundary = invalid_distance
            else:
                boundary_epsilon = np.finfo(distances.dtype).eps
                left, right = distances[:, k - 1], distances[:, k]
                radius = np.maximum(np.abs(left), np.abs(right))
                early_boundary = np.abs(right - left) <= 64.0 * boundary_epsilon * radius
            if early_boundary.any():
                boundary_rows = int(early_boundary.sum())
                metadata.update(reason="numerical_or_boundary_uncertainty",
                                near_boundary_rows=boundary_rows,
                                near_vote_rows=None, near_threshold_rows=None,
                                invalid_vote_rows=None, vote_guard=None,
                                uncertain_rows=None, vote_checks_performed=False,
                                uncertainty_lower_bound_rows=boundary_rows)
                return self._public(model, probabilities), metadata, group["warnings"]
        prefix_votes = None
        if (threshold_is_valid
                and np.geterr() == {"divide": "warn", "over": "warn",
                                    "under": "ignore", "invalid": "warn"}):
            prefix_votes = self._prefix_votes(group)
        early_votes = planned_full_votes
        if (early_votes is None and prefix_votes is None and "prefix_votes" not in group
                and group.get("prefix_skip_reason") == "fewer_than_two_boundary_clean_heads"
                and "prefix_error_type" not in group
                and type(k) is int and k == len(model._fit_X)
                and type(model.weights) is str and model.weights == "uniform"):
            early_votes = self._full_membership_row_votes(
                group, model, k, probabilities=probabilities,
                threshold_is_valid=threshold_is_valid)
        if early_votes is not None:
            votes = early_votes
            metadata["full_membership_vote_basis"] = (
                "short_query_training_histogram" if planned_full_votes is not None
                else "native_query_training_histogram")
        elif prefix_votes is None:
            distance = distances[:, :k]
            if model.weights == "uniform":
                vote_weights = np.ones_like(distance)
            else:
                zero = distance == 0
                with np.errstate(divide="ignore", over="ignore"):
                    vote_weights = 1.0 / distance
                zero_rows = zero.any(axis=1)
                vote_weights[zero_rows] = zero[zero_rows]
            encoded = model._y[indices[:, :k]]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                votes = np.column_stack([
                    np.sum(vote_weights * (encoded == j), axis=1, dtype=np.float64)
                    for j in range(len(model.classes_))
                ])
        else:
            votes = prefix_votes[k]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            totals = votes.sum(axis=1, keepdims=True)
            probability = votes / totals
        epsilon = np.finfo(distances.dtype).eps
        product = (k + len(model.classes_) + 4) * epsilon
        gamma = product / (1.0 - product) if product < .25 else np.inf
        # A conservative forward-error guard covers differing nonnegative vote
        # reductions. It selects the public calculation, never a new decision.
        guard = 32.0 * gamma
        invalid = (~np.isfinite(probability).all(axis=1)
                   | ~np.isfinite(votes).all(axis=1)
                   | ~np.isfinite(totals[:, 0]) | (totals[:, 0] <= 0))
        if len(model.classes_) > 1:
            largest = np.sort(probability, axis=1)[:, -2:]
            margin = largest[:, 1] - largest[:, 0]
            near_vote = ~np.isfinite(margin) | (margin <= guard)
        else:
            margin = np.ones(self.query_rows)
            near_vote = np.zeros(self.query_rows, dtype=bool)
        near_threshold = np.zeros(self.query_rows, dtype=bool)
        if decision_threshold is not None:
            near_threshold = np.abs(probability[:, positive_index] - decision_threshold) <= guard
        if early_boundary is not None:
            near_boundary = early_boundary
        elif k == len(model._fit_X):
            near_boundary = np.zeros(self.query_rows, dtype=bool)
        else:
            left, right = distances[:, k - 1], distances[:, k]
            radius = np.maximum(np.abs(left), np.abs(right))
            near_boundary = np.abs(right - left) <= 64.0 * epsilon * radius
        uncertain = invalid | near_vote | near_threshold | near_boundary
        metadata.update(near_boundary_rows=int(near_boundary.sum()),
                        near_vote_rows=int(near_vote.sum()),
                        near_threshold_rows=int(near_threshold.sum()),
                        invalid_vote_rows=int(invalid.sum()),
                        vote_guard=float(guard), uncertain_rows=int(uncertain.sum()))
        if uncertain.any():
            if (type(k) is int and k == len(model._fit_X)
                    and type(model.weights) is str and model.weights == "uniform"
                    and not invalid.any()
                    and (early_votes is not None or self._full_membership_certified(
                        group, model, k, votes=votes, probabilities=probabilities,
                        threshold_is_valid=threshold_is_valid))):
                metadata.update(full_membership_certified=True,
                                full_membership_basis="native_training_histogram",
                                reason="uniform_full_membership_certified")
            else:
                metadata["reason"] = "numerical_or_boundary_uncertainty"
                return self._public(model, probabilities), metadata, group["warnings"]
        metadata.update(accelerated=True, public_fallback_query_rows=0)
        result = probability if probabilities else model.classes_[probability.argmax(axis=1)]
        return result, metadata, group["warnings"]

    def _full_membership_row_votes(self, group, model, k, *, probabilities,
                                   threshold_is_valid):
        """Use the proved stock full-query histogram when prefixes are unavailable."""
        # The original shared query and finite-distance validation still run.
        # Under the common stock-method/magnitude gates, full-k native queries
        # contain every training row. Private query arrays remain immutable.
        # Unknown contexts and optional allocation failures retain native fallback.
        if (type(probabilities) is not bool or not threshold_is_valid
                or group["warnings"]
                or np.geterr() != {"divide": "warn", "over": "warn",
                                  "under": "ignore", "invalid": "warn"}
                or np.geterrcall() is not None):
            return None
        try:
            indices, encoded, classes = group["indices"], model._y, model.classes_
            if (type(indices) is not np.ndarray or indices.dtype != np.dtype(np.intp)
                    or indices.shape != (self.query_rows, k)
                    or type(encoded) is not np.ndarray or encoded.ndim != 1
                    or encoded.dtype != np.dtype(np.intp) or len(encoded) != k
                    or type(classes) is not np.ndarray or classes.ndim != 1
                    or not 1 <= len(classes) <= k <= 2**53
                    or (encoded < 0).any() or (encoded >= len(classes)).any()):
                return None
            context = self._full_membership_context(
                group, model, k, probabilities=probabilities,
                threshold_is_valid=threshold_is_valid)
            if context is None:
                return None
            encoded, classes = context
            expected = np.bincount(encoded, minlength=len(classes))
            cell_count = self.query_rows * len(classes)
            if cell_count > np.iinfo(np.intp).max:
                return None
            # Stock native full-k membership proves these counts for each
            # query row; n<=2**53 makes their float64 conversion exact. Keep a
            # fresh owned matrix so no fitted state or result aliases a cache.
            return np.broadcast_to(
                expected, (self.query_rows, len(classes))).astype(np.float64)
        except Exception:
            # No warning-policy change or partial publication accompanies a
            # failed optional histogram broadcast.
            pass
        return None

    def _full_membership_certified(self, group, model, k, *, votes, probabilities,
                                   threshold_is_valid):
        """Certify existing votes without changing their validation order."""
        context = self._full_membership_context(
            group, model, k, probabilities=probabilities,
            threshold_is_valid=threshold_is_valid)
        if context is None:
            return False
        encoded, classes = context
        try:
            if (type(votes) is not np.ndarray or votes.dtype != np.dtype(np.float64)
                    or votes.shape != (self.query_rows, len(classes))):
                return False
            # The bounded native all-n query visits every training row. Its
            # uniform float64 histogram is exact for n<=2**53. Certify the
            # already computed votes, not the identities of shared indices.
            expected = np.bincount(encoded, minlength=len(classes))
            return bool((votes == expected).all())
        except Exception:
            # This optional proof must not prevent the original selected-k call.
            return False

    def _full_membership_context(self, group, model, k, *, probabilities,
                                 threshold_is_valid):
        """Validate the unchanged native all-training-row context."""
        if not _native_callback_context(model):
            return None
        if (type(k) is not int or type(probabilities) is not bool
                or type(model.weights) is not str or model.weights != "uniform"
                or not threshold_is_valid
                or type(model.metric) is not str
                or model.metric not in {"euclidean", "l2", "minkowski"}
                or not (type(model.p) is int or type(model.p) is float)
                or model.p != 2
                or not (model.metric_params is None
                        or (type(model.metric_params) is dict and not model.metric_params))):
            return None
        try:
            train, query = model._fit_X, self.query
            if (type(train) is not np.ndarray or type(query) is not np.ndarray
                    or train.dtype != query.dtype or train.ndim != 2 or query.ndim != 2
                    or train.shape[1] < 1 or query.shape[1] != train.shape[1]
                    or model.outputs_2d_ is not False
                    or train.shape[1] * np.finfo(np.float64).eps >= 0.25
                    or group["model"] is not model or group["warnings"]
                    or type(model.n_neighbors) is not int
                    or type(model.n_samples_fit_) is not int
                    or not k == model.n_neighbors == model.n_samples_fit_ == len(train)
                    or not 1 <= k <= 2**53):
                return None
            if (np.geterr() != {"divide": "warn", "over": "warn",
                              "under": "ignore", "invalid": "warn"}
                    or np.geterrcall() is not None):
                return None
            if not _native_query_methods(model, model):
                return None
            backend = model._fit_method
            if type(backend) is not str:
                return None
            if backend == "brute":
                if model._tree is not None:
                    return None
            else:
                tree_spec = _FULL_MEMBERSHIP_TREES.get(backend)
                tree = model._tree
                if (tree_spec is None or type(tree) is not tree_spec[0]
                        or type(tree).query is not tree_spec[1]
                        or "query" in getattr(tree, "__dict__", {})
                        or _FULL_MEMBERSHIP_EUCLIDEAN is None
                        or type(tree).__getstate__ is not tree_spec[2]):
                    return None
                # A public fit from a prefit neighbor estimator can copy a
                # tree with a different hidden metric. Inspect the original
                # state descriptor without invoking a custom metric callback.
                tree_state = tree_spec[2](tree)
                if (type(tree_state) is not tuple or len(tree_state) != 13
                        or type(tree_state[11]) is not _FULL_MEMBERSHIP_EUCLIDEAN):
                    return None
            encoded, classes = model._y, model.classes_
            if (type(encoded) is not np.ndarray or encoded.ndim != 1
                    or encoded.dtype != np.dtype(np.intp) or len(encoded) != k
                    or type(classes) is not np.ndarray or classes.ndim != 1
                    or not 1 <= len(classes) <= k
                    or (encoded < 0).any() or (encoded >= len(classes)).any()):
                return None
            # Native ClassMode uses direct differences, unlike the shared
            # Euclidean GEMM route. Keep their squared sums well below the
            # input-dtype limit, including the float32 metric return type.
            bound = float(np.sqrt(float(np.finfo(train.dtype).max)
                                  / (16.0 * train.shape[1])))
            if not (np.max(np.abs(train)) <= bound and np.max(np.abs(query)) <= bound):
                return None
            return encoded, classes
        except Exception:
            # This optional proof must not prevent the original selected-k call.
            return None

    def _install_study_contract(self, contract):
        """Admit only the operation-owned study's fixed, callback-free call loop."""
        try:
            if (type(contract) is not tuple or len(contract) != len(self.models)
                    or len(contract) < 1 or len(self.groups) != 1
                    or len(self.groups[0]["ks"]) != len(self.models)
                    or np.geterr() != {"divide": "warn", "over": "warn",
                                      "under": "ignore", "invalid": "warn"}
                    or np.geterrcall() is not None):
                return
            for row in contract:
                if (type(row) is not tuple or len(row) != 4 or type(row[0]) is not int
                        or type(row[1]) is not bool
                        or not (row[2] is None or (type(row[2]) is float
                                and 0.0 <= row[2] <= 1.0))
                        or not (row[3] is None or type(row[3]) is int)):
                    return
            if (tuple(row[0] for row in contract) != tuple(self.models)
                    or any(row[1:] != contract[0][1:] for row in contract)):
                return
            group = self.groups[0]
            full = group["model"]
            # Brute query width changes selection, not distance computation.
            # Full-n tree membership alone does not prove rounded pruning
            # equivalence for a shorter query; retain full queries for both tree routes.
            if type(full._fit_method) is not str or full._fit_method != "brute":
                return
            n = len(full._fit_X)
            if n not in self.models or self.models[n] is not full:
                return
            smaller = [row[0] for row in contract if row[0] < n]
            count = max(smaller) + 1 if smaller else 1
            if count >= n:
                return
            if not _native_query_methods(full, full):
                return
            for key, model in self.models.items():
                if (type(model) is not KNeighborsClassifier
                        or type(model.n_neighbors) is not int or model.n_neighbors != key
                        or type(model.weights) is not str or model.weights != "uniform"
                        or type(model.metric) is not str
                        or model.metric not in {"euclidean", "l2", "minkowski"}
                        or not (type(model.p) is int or type(model.p) is float) or model.p != 2
                        or not (model.metric_params is None or
                                (type(model.metric_params) is dict and not model.metric_params))
                        or not (model.n_jobs is None or (type(model.n_jobs) is int and model.n_jobs != 0))
                        or type(model._fit_method) is not str
                        or type(model.classes_) is not np.ndarray
                        or model.classes_.dtype.kind not in "biufUS"
                        or not _QUERY_METHODS.isdisjoint(vars(model))
                        or not _native_callback_context(model)):
                    return
                if model._fit_method != "brute":
                    tree_spec = _FULL_MEMBERSHIP_TREES.get(model._fit_method)
                    tree = model._tree
                    if (tree_spec is None or type(tree) is not tree_spec[0]
                            or type(tree).query is not tree_spec[1]
                            or "query" in getattr(tree, "__dict__", {})
                            or _FULL_MEMBERSHIP_EUCLIDEAN is None
                            or type(tree).__getstate__ is not tree_spec[2]):
                        return
                    state = tree_spec[2](tree)
                    if (type(state) is not tuple or len(state) != 13
                            or type(state[11]) is not _FULL_MEMBERSHIP_EUCLIDEAN):
                        return
            _, probabilities, threshold, positive_index = contract[0]
            if threshold is not None and not (
                    type(positive_index) is int and 0 <= positive_index < len(full.classes_)):
                return
            context = self._full_membership_context(
                group, full, n, probabilities=probabilities, threshold_is_valid=True)
            if context is None:
                return
            self._study_contract = contract
            self._study_position = 0
            self._study_plan = {"group": group, "full_k": n, "count": count,
                                "sole_full_head": not smaller}
        except Exception:
            # Optional planning never changes ordinary constructor errors.
            return

    def _study_plan_for_call(self, group, k, probabilities, threshold, positive_index):
        plan = getattr(self, "_study_plan", None)
        if plan is None:
            return None
        position = self._study_position
        expected = self._study_contract[position] if position < len(self._study_contract) else None
        actual = (k, probabilities, threshold, positive_index)
        same = (expected is not None
                and all(type(a) is type(b) for a, b in zip(actual, expected))
                and actual == expected)
        ordinary = (np.geterr() == {"divide": "warn", "over": "warn",
                                   "under": "ignore", "invalid": "warn"}
                    and np.geterrcall() is None)
        if not same or not ordinary:
            if plan["group"].get("study_short_query_active", False):
                # This private mode is supplied only by the fixed study loop.
                # Generic varying-policy/request adapters never enable it.
                raise RuntimeError("The operation-owned KNN call contract changed after query planning.")
            self._study_plan = None
            return None
        self._study_position += 1
        return plan if group is plan["group"] else None

    def _study_query(self, group, plan, k, probabilities):
        """Retain a real native query and charge every attempted query once."""
        if not group["queried"]:
            model = group["model"]
            error = None
            start = time.perf_counter()
            with warning_state_guard(), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    check_knn_query(model, self.query)
                    distances, indices = model.kneighbors(self.query, n_neighbors=plan["count"])
                except ConcurrentOperationError:
                    raise
                except Exception as failure:
                    error = failure
                finally:
                    elapsed = time.perf_counter() - start
                    self.query_seconds += elapsed
            group["short_query_attempt_seconds"] = elapsed
            group["shared_query_neighbor_counts"] = [plan["count"]]
            if error is not None or caught:
                if error is not None:
                    group["short_query_error_type"] = type(error).__name__
                    group["short_query_error"] = str(error)
                group["short_query_warning_records"] = [
                    {"category": item.category.__name__, "message": str(item.message)}
                    for item in caught]
                if plan["sole_full_head"]:
                    group.update(queried=True, query_seconds=elapsed, warnings=[],
                                 study_short_query_active=False,
                                 short_query_upgrade_reason="single_head_query_public_fallback")
                else:
                    self._query(group)
                    group["query_seconds"] += elapsed
                    group["shared_query_neighbor_counts"].append(plan["full_k"])
                    group["study_short_query_active"] = False
                    group["short_query_upgrade_reason"] = "short_query_warning_or_error"
            else:
                group.update(queried=True, distances=distances, indices=indices,
                             query_seconds=elapsed, warnings=[], study_short_query_active=True)
        if not group.get("study_short_query_active", False) or k != plan["full_k"]:
            return None
        # Preserve the original complete matrix check before producing votes.
        if "invalid_distance" not in group:
            group["invalid_distance"] = ~np.isfinite(group["distances"]).all(axis=1)
        if group["invalid_distance"].any():
            if plan["sole_full_head"]:
                group["study_short_query_active"] = False
                group["short_query_upgrade_reason"] = "single_head_nonfinite_public_fallback"
            return None
        votes = self._study_full_votes(group, plan, probabilities)
        if votes is not None:
            return votes
        if plan["sole_full_head"]:
            group["study_short_query_active"] = False
            group["short_query_upgrade_reason"] = "single_head_histogram_public_fallback"
            return None
        previous = group["query_seconds"]
        for key in ("distances", "indices", "invalid_distance", "prefix_votes",
                    "prefix_unavailable", "prefix_skip_reason", "prefix_error_type", "prefix_error",
                    "error_type", "error"):
            group.pop(key, None)
        group["queried"] = False
        group["study_short_query_active"] = False
        self._query(group)
        group["query_seconds"] += previous
        group["shared_query_neighbor_counts"].append(plan["full_k"])
        group["short_query_upgrade_reason"] = "full_histogram_not_available"
        return None

    def _study_full_votes(self, group, plan, probabilities):
        try:
            context = self._full_membership_context(
                group, group["model"], plan["full_k"],
                probabilities=probabilities, threshold_is_valid=True)
            if context is None:
                return None
            encoded, classes = context
            if self.query_rows * len(classes) > np.iinfo(np.intp).max:
                return None
            expected = np.bincount(encoded, minlength=len(classes))
            return np.broadcast_to(expected, (self.query_rows, len(classes))).astype(np.float64)
        except Exception:
            return None

    def _public(self, model, probabilities):
        if self._nmf_head:
            return call_nmf_knn_head(model, self.query, "predict_proba" if probabilities else "predict",
                                     self._nmf_knn_jobs)
        check_knn_query(model, self.query)
        if probabilities:
            return run_knn_query(model, "predict_proba", model.predict_proba, self.query)
        return run_knn_query(model, "predict", model.predict, self.query)

    def query_records(self):
        """Return JSON-compatible shared-cost records, excluding query arrays."""
        records = []
        for group in self.groups:
            record = {key: value for key, value in group.items()
                      if key in {"key", "ks", "queried", "query_seconds", "error_type", "error",
                                 "study_short_query_active", "shared_query_neighbor_counts",
                                 "short_query_attempt_seconds", "short_query_warning_records",
                                 "short_query_error_type", "short_query_error",
                                 "short_query_upgrade_reason"}}
            record["warnings"] = [
                {"category": item.category.__name__, "message": str(item.message)}
                for item in group["warnings"]
            ]
            records.append(record)
        return records
