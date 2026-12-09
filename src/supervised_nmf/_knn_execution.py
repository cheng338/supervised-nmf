"""Preflight scikit-learn KNN dispatch on runtimes with global warning filters."""

import sys
from abc import ABCMeta
from contextlib import nullcontext
from inspect import getattr_static
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType

import numpy as np
from joblib import parallel
from joblib import _parallel_backends as backends
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.neighbors import KNeighborsClassifier, _base as neighbors_base
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ._concurrency import ConcurrentOperationError
from ._knn_coverage import run_knn_query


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


def has_fitted_knn_jobs(head, fitted_jobs):
    """Recognize a package-created KNN that still uses its fitted worker count."""
    if type(head) is not KNeighborsClassifier or type(fitted_jobs) is not int or fitted_jobs == 0:
        return False
    jobs = _stored(head, "n_jobs")
    marker = _stored(head, "_snmf_knn_n_jobs")
    return type(jobs) is int and type(marker) is int and jobs == fitted_jobs == marker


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
        if namespace is None:
            actual = getattr_static(owner, name, _UNKNOWN)
        else:
            actual = namespace.get(name, _MISSING)
            if actual is _MISSING:
                actual = _class_field(owner, name)
        if actual is not expected:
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
    tree = method in ("kd_tree", "ball_tree")
    if jobs == 1 and (not tree or not has_fitted_knn_jobs(head, 1)):
        # Caller-owned and older unmarked heads keep their public one-worker
        # calculation, including native backend callbacks, warnings and errors.
        # A new package-owned tree promises one worker even inside outer CV.
        return True
    if not tree and method != "brute":
        return False
    defaults = getattr(parallel, "default_parallel_config", None)
    config = getattr(getattr(parallel, "_backend", None), "config", defaults)
    if type(defaults) is not dict or type(config) is not dict:
        return False
    if tree and jobs == 1 and config is defaults:
        # Normal prediction reaches stock Loky selection, sklearn's local
        # threads hint, and the one-worker sequential fallback, in that order.
        if parallel.BACKENDS.get(parallel.DEFAULT_BACKEND) is backends.LokyBackend:
            return (parallel.BACKENDS.get(parallel.DEFAULT_THREAD_BACKEND) is backends.ThreadingBackend
                    and _stock_scheduler(backends.LokyBackend) and _stock_scheduler(backends.ThreadingBackend)
                    and _stock_scheduler(backends.SequentialBackend))

    def option(key):
        value = config.get(key, _UNKNOWN)
        return None if key in defaults and value is defaults[key] else value

    backend = option("backend")
    # With an explicit one, effective_n_jobs(1) skips all backend lookup.
    # sklearn still calls Parallel(1, prefer="threads") for a tree. That
    # local hint then takes precedence even over an invalid ambient hint.
    prefer = "threads" if tree and jobs == 1 else option("prefer")
    require = option("require")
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
            "effective_n_jobs", "uses_threads", "supports_sharedmem", "configure",
            "get_nested_backend", "apply_async", "_get_pool", "in_main_thread")):
        return False
    if backend is not None and "submit" in vars(backend):
        from ._tree_transport import owns_submission

        if not owns_submission(backend):
            return False
    if tree:
        # Stock process and threading backends can fall back to this class
        # even when a nonserial width resolves to one in a nested call.
        if not _stock_scheduler(backends.SequentialBackend):
            return False
        if backend is None and owner in _PROCESS and prefer != "threads" and require is None:
            # The worker-count resolver uses the ambient hint, but the actual
            # tree Parallel call selects this registered backend with its own
            # threads hint. Verify both before either can run application code.
            thread_backend = parallel.BACKENDS.get(parallel.DEFAULT_THREAD_BACKEND)
            if thread_backend is not backends.ThreadingBackend or not _stock_scheduler(thread_backend):
                return False
    inherited = jobs is None
    if inherited:
        jobs = _count(option("n_jobs"))
        if jobs is _UNKNOWN:
            return False
    if method != "brute" and backend is not None and owner in _PROCESS and require is None:
        # An explicit process backend wins over sklearn's local prefer="threads".
        return True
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
        "filters. For parallel KDTree or BallTree queries, explicitly select a stock "
        "process backend with joblib.parallel_config(backend='loky'). For one worker, "
        "set the fitted KNN head's n_jobs=1. If it inherits its worker count, "
        "joblib.parallel_config(backend='threading', n_jobs=1) also selects one. "
        "If the head already uses one worker, select a stock backend for the call, "
        "for example joblib.parallel_config(backend='loky', n_jobs=1). "
        "The package must be able to inspect "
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
    decision = False if method is _UNKNOWN else _query_allowed(
        estimator, X, method)
    if not decision:
        _unverified()


def _installed(function, module, name):
    from ._neighbors import _installed_query_code

    return (type(function) is FunctionType and function.__globals__ is vars(module)
            and function.__code__ == _installed_query_code(module, all_definitions=True).get(name))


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


def _managed_process_config():
    """A caller-selected backend, execution hint or custom registry takes priority."""
    import joblib

    defaults = parallel.default_parallel_config
    active = getattr(parallel._backend, "config", defaults)
    if (type(active) is not dict or type(defaults) is not dict
            or "backend" not in defaults or active.get("backend") is not defaults["backend"]
            or any(key not in active or key not in defaults
                   or (active[key] is not None and active[key] is not defaults[key])
                   for key in ("prefer", "require"))
            or parallel.BACKENDS.get(parallel.DEFAULT_BACKEND) is not backends.LokyBackend
            or parallel.BACKENDS.get("loky") is not backends.LokyBackend
            or not _stock_scheduler(backends.LokyBackend)):
        return None
    factory = parallel.parallel_config
    if (factory is not joblib.parallel_config or type(factory) is not type or factory.__bases__ != (object,)
            or any(name in vars(factory) for name in ("__new__", "__getattribute__", "__getattr__", "__setattr__"))
            or not all(_installed(vars(factory).get(name), parallel, "parallel_config." + name)
                       for name in ("__init__", "_check_backend", "__enter__", "__exit__", "unregister"))):
        return None
    return active


def call_nmf_knn_head(estimator, X, operation, fitted_jobs=None):
    """A fitted nonserial KNN count opts into process queries on ordinary trees."""
    if type(fitted_jobs) is int and fitted_jobs not in (0, 1):
        config = _managed_process_config()
        if config is not None:
            head, _ = _terminal_input(estimator, X)
            if (has_fitted_knn_jobs(head, fitted_jobs)
                    and _text(_stored(head, "_fit_method")) in ("kd_tree", "ball_tree")
                    and (estimator is head or (type(estimator) is Pipeline
                         and operation == "predict_proba" and _native_sd_pipeline(estimator)))):
                from ._neighbors import _stock_process_tree

                # Voting callbacks and fitted-state accessors keep the caller's
                # execution context. Only the ordinary fitted tree selects Loky.
                if (all(_stored(head, name) is value for name, value in vars(head).items())
                        and _stock_process_tree(head, X)):
                    defaults = parallel.default_parallel_config
                    stock_transport = all(key in config and config[key] is defaults.get(key)
                                          for key in ("max_nbytes", "mmap_mode", "temp_folder"))
                    backend = backends.LokyBackend()
                    transport = nullcontext()
                    if stock_transport:
                        from ._tree_transport import tree_transport

                        transport = tree_transport(head, backend)
                    with parallel.parallel_config(backend=backend):
                        check_knn_query(estimator, X)
                        with transport:
                            return run_knn_query(estimator, operation, getattr(estimator, operation), X)
    check_knn_query(estimator, X)
    return run_knn_query(estimator, operation, getattr(estimator, operation), X)
