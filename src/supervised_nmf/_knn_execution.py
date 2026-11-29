"""Preflight scikit-learn KNN dispatch on runtimes with global warning filters."""

import sys
from abc import ABCMeta
from inspect import getattr_static
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType

import numpy as np
from joblib import parallel
from joblib import _parallel_backends as backends
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.neighbors import KNeighborsClassifier, _base as neighbors_base
from sklearn.pipeline import Pipeline

from ._concurrency import ConcurrentOperationError


_UNKNOWN = object()
_MISSING = object()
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


def _query_allowed(head, X, method):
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
    # Chunked brute explicitly requests "threading", even when a process backend
    # resolved its count. Compiled brute uses OpenMP without Python worker tasks.
    return method == "brute" and _compiled_brute(head, X)


def _unverified():
    raise ConcurrentOperationError(
        "This KNN query may run multiple Python workers with process-global warning "
        "filters. Set the fitted KNN head's n_jobs=1 or run independent one-worker "
        "predictions in separate processes. A stock process backend also supports "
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


def check_knn_query(estimator, X=_UNKNOWN):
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
    if method is _UNKNOWN or not _query_allowed(estimator, X, method):
        _unverified()
