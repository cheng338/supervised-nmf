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
from ._knn_coverage import _plain_instance_state, run_knn_query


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


def _class_views(cls):
    # Keep live namespace views only. Recheck the resolution order on
    # every lookup so new descriptors and changed bases remain visible.
    order = _TYPE_MRO.__get__(cls)
    return order, tuple(_TYPE_NAMESPACE.__get__(base) for base in order)


_KNN_VIEWS = _class_views(KNeighborsClassifier)
_SCALE_VIEWS = _class_views(StandardScaler)
_PIPE_VIEWS = _class_views(Pipeline)


def _class_field(cls, name):
    """Look up the live declaration without invoking metaclass accessors."""
    order = _TYPE_MRO.__get__(cls)
    views = (_KNN_VIEWS if cls is KNeighborsClassifier else
             _SCALE_VIEWS if cls is StandardScaler else
             _PIPE_VIEWS if cls is Pipeline else None)
    if views is not None and views[0] is order:
        for namespace in views[1]:
            if name in namespace:
                return namespace[name]
    else:
        for base in order:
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
        # A plain two-object array exposes exactly the pair sklearn
        # unpacks. Never dispatch an ndarray subclass's accessors here.
        if type(final) is np.ndarray and final.shape == (2,) and final.dtype == np.dtype(object):
            final = (final[0], final[1])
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


# Some fitted trees have no n_features_in_. A missing optional field
# is safe only if normal lookup also sees it as missing.
_QUERY_FIELDS = {
    KNeighborsClassifier: (
        "n_neighbors", "weights", "metric", "p", "metric_params", "n_jobs",
        "algorithm", "leaf_size", "effective_metric_", "effective_metric_params_",
        "_fit_method", "_fit_X", "_tree", "_y", "classes_", "outputs_2d_",
        "n_features_in_", "n_samples_fit_", "feature_names_in_",
    ),
    StandardScaler: (
        "copy", "with_mean", "with_std", "mean_", "scale_", "var_", "n_samples_seen_",
        "n_features_in_", "feature_names_in_", "_sklearn_output_config",
    ),
    Pipeline: ("steps", "memory", "verbose", "transform_input"),
}


# A memory map has a writable class. Additional methods and descriptors
# can run during length checks, subclass conversion or in-place scaling.
_MEMMAP_FIELDS = {
    "__module__", "__doc__", "__new__", "__dict__", "__weakref__", "_module_source",
    "__firstlineno__", "__static_attributes__", "__annotations__", "__slotnames__",
    "__array_priority__", "__array_finalize__", "__array_wrap__", "__getitem__", "flush",
}


def _plain_query_array(value):
    """Check storage by identity without comparing application-defined types."""
    if type(value) is np.ndarray:
        return True
    if type(value) is not np.memmap:
        return False
    fields = vars(np.memmap)
    module = sys.modules.get("numpy._core.memmap") or sys.modules.get("numpy.core.memmap")
    return (module is not None and len(np.memmap.__bases__) == 1 and np.memmap.__bases__[0] is np.ndarray
            and all(type(name) is str and name in _MEMMAP_FIELDS for name in fields)
            and type(fields.get("__dict__")) is GetSetDescriptorType
            and fields["__dict__"].__objclass__ is np.memmap
            and type(vars(value)) is dict
            and all(type(key) is str and key not in vars(np.ndarray) and key not in fields for key in vars(value))
            and type(fields.get("__array_priority__")) is float and fields["__array_priority__"] == -100.
            and all(_installed(fields.get(key), module, f"memmap.{key}")
                    for key in ("__array_finalize__", "__array_wrap__", "__getitem__")))


def _plain_query_storage(obj):
    """Exclude data descriptors, including properties with separate backing fields."""
    if type(_class_field(type(obj), "__dict__")) is not GetSetDescriptorType:
        return False
    state = vars(obj)
    return (type(state) is dict and all(type(name) is str for name in state)
            and all(_stored(obj, name) is value for name, value in state.items())
            and all(_stored(obj, name) is _MISSING for name in _QUERY_FIELDS[type(obj)] if name not in state))


def _stock_sd_hooks(*, scaler_only=False):
    """Follow super() as well as the visible method on the fitted steps."""
    from ._neighbors import _installed_query_code

    classes = (StandardScaler,) if scaler_only else (Pipeline, StandardScaler, KNeighborsClassifier)
    for cls in classes:
        # Tag and fitted checks compare fitted steps with "passthrough".
        if (getattr_static(cls, "__eq__") is not object.__eq__
                or getattr_static(cls, "__ne__") is not object.__ne__):
            return False
        for base in cls.__mro__:
            if base is object:
                continue
            module = sys.modules.get(base.__module__)
            if module is None or not base.__module__.startswith("sklearn."):
                return False
            definitions = _installed_query_code(module, all_definitions=True)
            for hook in ("__sklearn_tags__", "__sklearn_is_fitted__"):
                name = f"{base.__qualname__}.{hook}"
                fn = vars(base).get(hook, _MISSING)
                if (fn is not _MISSING or name in definitions) and not _installed(fn, module, name):
                    return False
    return True


def _native_sd_pipeline(pipeline, *, correction=False):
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
    if correction and (not _plain_query_storage(pipeline) or not _plain_query_storage(scaler)):
        return False
    state = vars(scaler)
    output = state.get("_sklearn_output_config")
    scale = state.get("scale_")
    if correction:
        # A stock scaler can still transform in place or use different
        # centering and scaling flags. Inspect its actual output once.
        if any(type(state.get(key)) is not bool and type(state.get(key)) is not np.bool_
               for key in ("copy", "with_mean", "with_std")):
            return False
        # Both active arrays can supply their own conversion, even
        # through an instance method on a memory-mapped array.
        for flag, key in (("with_mean", "mean_"), ("with_std", "scale_")):
            if state[flag]:
                value = state.get(key)
                if (not _plain_query_array(value)
                        or value.dtype.kind != "f" or getattr_static(value, "astype", None) is not np.ndarray.astype):
                    return False
    elif (state.get("copy") is not True or state.get("with_std") is not True or state.get("with_mean") is not False
          or type(scale) is not np.ndarray or scale.dtype.kind != "f"):
        return False
    if (type(state.get("n_features_in_")) is not int
            or "feature_names_in_" in state or "__sklearn_tags__" in state
            or getattr_static(scaler, "__sklearn_is_fitted__", _MISSING) is not _MISSING
            or type(output) is not dict or any(type(key) is not str for key in output)):
        return False
    mode = output.get("transform")
    if type(mode) is not str:
        if not correction:
            return False
        from ._neighbors import _query_string

        mode = _query_string(mode)
    if correction:
        # sklearn reads supported_outputs even before returning the
        # default input unchanged. Any manager callback owns the decision.
        from .evaluation import _stock_knn_output_manager

        if mode not in ("default", "pandas", "polars") or not _stock_knn_output_manager(scaler, mode):
            return False
    elif mode != "default":
        return False
    descriptor = getattr_static(pipeline, "predict_proba")
    if type(descriptor) is not _available_if._AvailableIfDescriptor:
        return False
    final = getattr_static(pipeline, "_final_estimator")
    if type(final) is not property:
        return False
    if correction:
        # Labels and joint calls slice the pipeline. A custom slice or
        # transform can produce a different input from predict_proba.
        scale_step = getattr_static(pipeline, "transform", None)
        from copy import deepcopy

        if (not _stock_sd_hooks() or pipeline_module.deepcopy is not deepcopy
                or not _installed(validation.get_tags, _tags, "get_tags")
                or not _installed(validation._is_fitted, validation, "_is_fitted")
                or not _installed(validation._check_feature_names, validation, "_check_feature_names")
                or not _installed(validation._check_n_features, validation, "_check_n_features")
                or type(scale_step) is not _available_if._AvailableIfDescriptor
                or not _installed(vars(scale_step).get("fn"), pipeline_module, "Pipeline.transform")
                or not _installed(vars(scale_step).get("check"), pipeline_module, "Pipeline._can_transform")
                or not _installed(getattr_static(pipeline, "__init__", None), pipeline_module, "Pipeline.__init__")
                or not _installed(getattr_static(pipeline, "__getitem__", None), pipeline_module, "Pipeline.__getitem__")):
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


def call_nmf_knn_head(estimator, X, operation, fitted_jobs=None, *, joint=None, correct=True):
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
                            return _run_nmf_head(estimator, X, operation, joint, correct)
    check_knn_query(estimator, X)
    return _run_nmf_head(estimator, X, operation, joint, correct)


def _column_extreme(rows, *, high=True):
    """Reduce columns without a large temporary or a copy of strided input."""
    # Reduce several short rows at once, then merge the same column in
    # each position. Max/min require no arithmetic or rounding of entries.
    width = rows.shape[1]
    group = 512 // width
    if group < 2 or len(rows) < 2 * group or not rows.flags.c_contiguous:
        return rows.max(axis=0) if high else rows.min(axis=0)
    count = len(rows) // group * group
    blocks = rows[:count].reshape(-1, group * width)
    partial = blocks.max(axis=0) if high else blocks.min(axis=0)
    columns = partial.reshape(group, width)
    result = columns.max(axis=0) if high else columns.min(axis=0)
    if count < len(rows):
        tail = rows[count:]
        if high:
            return np.maximum(result, tail.max(axis=0))
        return np.minimum(result, tail.min(axis=0))
    return result


def _extra_peaks(train):
    """Read a contiguous tail and finer stride if the first stride misses peaks."""
    if len(train) >= 2048:
        for sample in (train[-64:], train[::-((len(train) // 512) | 1)]):
            yield sample.max(axis=0).astype(float, copy=False)


def _needs_scaled_check(maxima, lower, scale):
    # For normal float64 peaks and products, the relative margin 2**-48
    # covers rounding of the product, bound and fitted division. Retain
    # the factor-of-two margin where subnormal spacing can matter.
    normal = np.finfo(np.float64).tiny * np.maximum(1., scale)
    return not np.all((maxima == 0) | (maxima < 128. * lower)
                      | ((lower >= normal) & (maxima < (256. - 2.**-40) * lower)))


def _possible_missed_sd(train, maxima, scale, lower):
    inactive = maxima == 0
    for peaks in _extra_peaks(train):
        lower = np.maximum(lower, peaks * scale)
        if np.all(inactive | (maxima < 128. * lower)):
            return False
        if np.all(inactive | (maxima < 256. * lower)):
            return _needs_scaled_check(maxima, lower, scale)
    high = _column_extreme(train)
    lower = high * scale
    if np.all(inactive | (maxima < 128. * lower)):
        return False
    if np.all(inactive | (maxima < 256. * lower)):
        return _needs_scaled_check(maxima, lower, scale)
    peaks = np.maximum(high, -_column_extreme(train, high=False))
    return _possible_sd_from_peaks(maxima, peaks, scale)


def _possible_sd_from_peaks(maxima, peaks, scale):
    if not np.isfinite(peaks).all():
        return True
    # Only a column proven empty uses the global training peak.
    peaks[peaks == 0] = peaks.max()
    return _needs_scaled_check(maxima, peaks * scale, scale)


def _array_owned(values):
    owner = values if values.base is None else values.base
    return type(owner) is np.ndarray and owner.flags.owndata


def _possible_distant_sd(scaler, head, X):
    """Exclude ordinary rows cheaply before qualifying the SD pipeline."""
    if not _plain_query_array(X) or X.ndim != 2 or not X.size or X.dtype.kind != "f":
        return False
    if _stored(scaler, "with_mean") is not False or _stored(scaler, "with_std") is not True:
        return True
    scale = _stored(scaler, "scale_")
    train = _stored(head, "_fit_X")
    if not _plain_query_array(train):
        from ._neighbors import _direct_tree_array

        train = _direct_tree_array(head, train)
    if (not _plain_query_array(scale) or scale.dtype.kind != "f" or not scale.size
            or not _plain_query_array(train) or train.ndim != 2
            or train.dtype.kind != "f" or not train.size):
        return False
    # Half the threshold leaves headroom for the fitted division's rounding.
    train, scale = np.asarray(train), np.asarray(scale)
    prefix = train[:8].max(axis=0)
    lower = float(prefix.min()) * float(scale.min())
    data = np.asarray(X)
    # In-place scaling can overwrite training peaks through a query view.
    # Distinct mappings of the same file can also have disjoint addresses.
    if _stored(scaler, "copy") is not True:
        if (not (data.flags.c_contiguous or data.flags.f_contiguous)
                or np.may_share_memory(data, train) or np.may_share_memory(data, scale)
                or (not _array_owned(data) and not (_array_owned(train) and _array_owned(scale)))):
            return True
    maximum = max(float(data.max()), -float(data.min()))
    if maximum < 128. * lower:
        return False
    if data.shape[1] != train.shape[1] or scale.shape != (train.shape[1],):
        return True
    step = max(1, len(train) // 64) | 1
    sample = train[::-step]
    maxima = np.maximum(data.max(axis=0), -data.min(axis=0))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        high = sample.max(axis=0).astype(float, copy=False)
        lower = high * scale
        pending = (maxima > 0) & (maxima >= 128. * lower)
        if not pending.any():
            return False
        # Retain the transformed check for uncertain arithmetic and rounding.
        if (train.itemsize > 8 or maxima.itemsize > 8 or scale.itemsize > 8
                or not np.isfinite(scale).all() or not (scale > 0).all()):
            return True
        scale = scale.astype(float, copy=False)
        peak = np.maximum(prefix, -sample.min(axis=0)).astype(float, copy=False)
        if maxima.itemsize < 8:
            # The scaler may round its scale and its output to the input
            # dtype. Enlarge active bounds for both steps and one unit
            # of absolute error when the quotient is subnormal.
            info = np.finfo(maxima.dtype)
            if not np.all((scale >= float(info.tiny)) & (scale <= float(info.max))):
                return True
            upper = maxima.astype(float) * (1. + 8. * float(info.eps))
            upper += float(info.tiny) * float(info.eps) * scale
            maxima = np.where(maxima > 0, upper, 0.)
            pending = maxima > 0
        # If the sample already covers the query at the final threshold,
        # let the scaled check resolve the rounding margin. Scanning the
        # whole fit here would duplicate a cheaper check after scaling.
        if len(train) == len(sample):
            return _possible_sd_from_peaks(maxima, np.maximum(high, peak), scale)
        lower = np.maximum(lower, peak * scale)
        if np.all(~pending | (maxima < 128. * lower)):
            return False
        if np.all(~pending | (maxima < 256. * lower)):
            return _needs_scaled_check(maxima, lower, scale)
        return _possible_missed_sd(train, maxima, scale, lower)


def _query_coordinates(X):
    """Get numeric coordinates for the check without replacing the native input."""
    if not _plain_query_array(X):
        from ._knn_coverage import _plain_query_input

        if _plain_query_input(X):
            return np.asarray(X)
        if "polars" in sys.modules:
            from .evaluation import _plain_raw_polars_query

            if _plain_raw_polars_query(X):
                return np.asarray(X)
    return X


def stored_nmf_head(estimator):
    """Inspect the outer binding without an additional classifier_ lookup."""
    meta = type(type(estimator))
    if ((meta is not type and meta is not ABCMeta) or _plain_instance_state(estimator) is None):
        return _UNKNOWN
    return _stored(estimator, "classifier_")


def knn_correction_eligible(estimator, X):
    """Decide before a custom transform can change the head or restore itself."""
    from ._neighbors import _native_distant_methods, _plain_distant_options

    if type(estimator) is not Pipeline:
        return type(estimator) is KNeighborsClassifier and _plain_distant_options(estimator)

    # A dictionary lookup can itself invoke a custom key comparison.
    # Check each step's storage before any optional field inspection.
    if _plain_instance_state(estimator) is None:
        return False
    steps = _stored(estimator, "steps")
    if (type(steps) is not list or len(steps) != 2
            or any(type(step) is not tuple or len(step) != 2 for step in steps)):
        return False
    scaler, head = steps[0][1], steps[1][1]
    return (type(scaler) is StandardScaler and type(head) is KNeighborsClassifier
            and _plain_instance_state(scaler) is not None and _plain_instance_state(head) is not None
            and _possible_distant_sd(scaler, head, _query_coordinates(X))
            and _native_sd_pipeline(estimator, correction=True) and _native_distant_methods(head))


def _run_nmf_head(estimator, X, operation, joint, correct):
    """Retain the full stock query, then correct distant Euclidean votes."""
    from ._neighbors import _correct_distant, _distant_query, _native_distant_methods

    if not correct:
        return run_knn_query(estimator, operation, getattr(estimator, operation), X)
    if type(estimator) is Pipeline and operation == "predict_proba" and knn_correction_eligible(estimator, X):
        # Worker selection and preflight must see the intact pipeline.
        # Only now may the scaler change the input in place.
        from sklearn.pipeline import check_is_fitted

        check_is_fitted(estimator)
        X = estimator.steps[0][1].transform(X)
        estimator = estimator.steps[-1][1]
    query = _query_coordinates(X) if type(estimator) is KNeighborsClassifier else X
    indices = _distant_query(estimator, query)
    # Never reuse a decision about one fitted state after a callback
    # substitutes its tree, parameters or training observations.
    before = vars(estimator).copy() if indices is not None else None
    result = run_knn_query(estimator, operation, getattr(estimator, operation), X)
    if (indices is not None and type(result) is np.ndarray and _native_distant_methods(estimator)
            and len(vars(estimator)) == len(before)
            and all(vars(estimator).get(key, _MISSING) is value for key, value in before.items())):
        return _correct_distant(estimator, query, operation, result, indices, joint)
    return result
