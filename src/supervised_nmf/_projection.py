"""Execution controls for fixed-basis SPA projection.

Ordinary calls use Joblib's reusable Loky workers. Eligible projections in
calibration can use workers owned by the search. No fitted estimator owns a pool.
"""

from contextvars import ContextVar
from functools import wraps
from mmap import mmap
from numbers import Integral
import operator
import os
from pathlib import PosixPath, PurePath, WindowsPath
import threading
import weakref
import sys as _sys
from types import GetSetDescriptorType, MemberDescriptorType, MethodType, ModuleType as _ModuleType

from joblib import Parallel, delayed, parallel_config
import numpy as np
import scipy as _scipy
import threadpoolctl as _threadpoolctl
from threadpoolctl import ThreadpoolController

from ._concurrency import ConcurrentOperationError, shared_state_guard
from ._nnls import project_nnls, _QRPrepared, _QRFitCapture, _qr_context
from ._projection_coverage import _observing_search_projection, _run_projection_jobs
from ._projection_pool import attach_projection_pool, detach_projection_pool, projection_pool_active


_controller = None
_controller_pid = None
_STOCK_PARALLEL = Parallel
_STOCK_DELAYED = delayed


def _native_controller():
    # NumPy/SciPy are imported above before this lazy controller is created.
    # Reuse discovery of their numerical libraries: scanning loaded Windows
    # DLLs on every single-image query costs more than its NNLS solve. Forked
    # children get their own controller; no controller is stored in a model.
    global _controller, _controller_pid
    if _controller is None or _controller_pid != os.getpid():
        _controller = ThreadpoolController()
        _controller_pid = os.getpid()
    return _controller


_QR_CONTROLLER = ThreadpoolController
_QR_NATIVE_CONTROLLER = _native_controller


def _qr_runtime_versions():
    for module, expected in ((np, "2.5.4"), (_scipy, "1.18.1"), (_threadpoolctl, "3.7.0")):
        if type(module) is not _ModuleType:
            return False
        version = vars(module).get("__version__")
        if type(version) is not str or version != expected:
            return False
    return True


def _qr_build_allows_mkl():
    # Generic conda "blas"/"lapack" names are not positive provider evidence.
    # Refuse explicitly named incompatible builds before optional discovery;
    # the actual loaded-controller proof remains mandatory for every success.
    for module in (np, _scipy):
        config_module = vars(module).get("__config__")
        if type(config_module) is not _ModuleType:
            return False
        config = vars(config_module).get("CONFIG")
        if type(config) is not dict or any(type(key) is not str for key in config):
            return False
        dependencies = config.get("Build Dependencies")
        if type(dependencies) is not dict or any(type(key) is not str for key in dependencies):
            return False
        for kind in ("blas", "lapack"):
            dependency = dependencies.get(kind)
            if type(dependency) is not dict or any(type(key) is not str for key in dependency):
                return False
            name = dependency.get("name")
            if type(name) is not str or not name:
                return False
            if any(token in name.lower() for token in ("openblas", "blis", "aocl", "accelerate")):
                return False
    return True


def _qr_raw_class_attribute(cls, name):
    """Read a known class descriptor without calling a replacement property."""
    for base in type.__getattribute__(cls, "__mro__"):
        namespace = type.__getattribute__(base, "__dict__")
        if name in namespace:
            return namespace[name]
    return None


def _qr_bind_mkl_classes():
    # Optional acceleration must not make an older supported runtime fail import.
    if not _qr_runtime_versions():
        return None
    try:
        namespace = vars(_threadpoolctl)
        classes = tuple(namespace.get(name) for name in
                        ("OpenBLASController", "BLISController", "MKLController",
                         "OpenMPController", "FlexiBLASController"))
        if any(not isinstance(cls, type) for cls in classes):
            return None
        controller_methods = tuple(_qr_raw_class_attribute(_QR_CONTROLLER, name)
                                   for name in ("__init__", "info", "limit"))
        methods = tuple((cls,) + tuple(_qr_raw_class_attribute(cls, name) for name in
                        ("info", "get_num_threads", "set_num_threads", "num_threads"))
                        for cls in (classes[2], classes[3]))
        if (any(value is None for value in controller_methods)
                or any(value is None for entry in methods for value in entry)):
            return None
        cold_methods = tuple((name, _qr_raw_class_attribute(_QR_CONTROLLER, name)) for name in
                             ("__new__", "_from_controllers", "_find_libraries_with_linux",
                              "_make_controller_from_path", "_check_prefix",
                              "__getattribute__", "__getattr__", "__setattr__"))
        if (any(value is None for name, value in cold_methods if name != "__getattr__")
                or type(cold_methods[1][1]) is not classmethod):
            return None
        # Snapshot raw class namespaces, including inherited constructors and
        # attribute hooks. This also detects a newly installed property setter
        # on a constructor-assigned field; no descriptor is invoked by the check.
        cold_classes = []
        for cls in (_QR_CONTROLLER,) + classes:
            for base in type.__getattribute__(cls, "__mro__"):
                if base is not object and not any(base is old for old in cold_classes):
                    cold_classes.append(base)
        cold_libraries = tuple((cls, tuple(type.__getattribute__(cls, "__dict__").items()))
                               for cls in cold_classes)
        return controller_methods, methods, classes, cold_methods, cold_libraries
    except Exception:
        return None


_QR_MKL_BINDING = _qr_bind_mkl_classes()
if _QR_MKL_BINDING is None:
    _QR_CONTROLLER_INIT = _QR_CONTROLLER_INFO = _QR_CONTROLLER_LIMIT = None
    _QR_LIBRARY_METHODS = _QR_DISCOVERY_CLASSES = _QR_COLD_METHODS = _QR_COLD_LIBRARIES = ()
else:
    (_QR_CONTROLLER_INIT, _QR_CONTROLLER_INFO, _QR_CONTROLLER_LIMIT), _QR_LIBRARY_METHODS, _QR_DISCOVERY_CLASSES, _QR_COLD_METHODS, _QR_COLD_LIBRARIES = _QR_MKL_BINDING

_qr_mkl_negative = None


def _qr_mkl_controller():
    """Fail closed before optional work on unsupported provider compositions."""
    global _controller, _controller_pid, _qr_mkl_negative
    previous_negative = _qr_mkl_negative
    _qr_mkl_negative = None
    try:
        if _QR_MKL_BINDING is None or not _qr_runtime_versions() or not _qr_build_allows_mkl():
            return None
        registry = vars(_threadpoolctl).get("_ALL_CONTROLLERS")
        if (type(registry) is not list or len(registry) != len(_QR_DISCOVERY_CLASSES)
                or any(actual is not expected for actual, expected in zip(registry, _QR_DISCOVERY_CLASSES))):
            return None
        if (_native_controller is not _QR_NATIVE_CONTROLLER
                or ThreadpoolController is not _QR_CONTROLLER
                or _qr_raw_class_attribute(_QR_CONTROLLER, "__init__") is not _QR_CONTROLLER_INIT
                or _qr_raw_class_attribute(_QR_CONTROLLER, "info") is not _QR_CONTROLLER_INFO
                or _qr_raw_class_attribute(_QR_CONTROLLER, "limit") is not _QR_CONTROLLER_LIMIT
                or any(_qr_raw_class_attribute(_QR_CONTROLLER, name) is not value
                       for name, value in _QR_COLD_METHODS)):
            return None
        pid = os.getpid()
        fresh = _controller is None or _controller_pid != pid
        current = None if fresh else _controller
        if current is not None and type(current) is not _QR_CONTROLLER:
            return None
        current_libraries = None if current is None else vars(current).get("lib_controllers")
        if current is not None and type(current_libraries) is not list:
            return None
        fingerprint = (() if current_libraries is None else
                       (id(current_libraries), tuple((id(lib), id(type(lib))) for lib in current_libraries)))
        key = (pid, id(_controller), _controller_pid, id(_QR_MKL_BINDING), id(registry),
               tuple(id(cls) for cls in registry), fingerprint,
               tuple(vars(module).get("__version__") for module in (np, _scipy, _threadpoolctl)))
        # A memo can only select the original route. It never authorizes factors
        # or skips any fresh positive context/basis proof. No owner is retained.
        if previous_negative == key:
            _qr_mkl_negative = previous_negative
            return None
        if fresh:
            if _sys.platform != "linux":
                return None
            # Discovery may construct a stock non-MKL controller before the
            # composition is rejected. Guard every directly reached constructor,
            # helper and prefix/symbol descriptor before invoking that path.
            for cls, descriptors in _QR_COLD_LIBRARIES:
                namespace = type.__getattribute__(cls, "__dict__")
                if (len(namespace) != len(descriptors)
                        or any(namespace.get(name) is not expected for name, expected in descriptors)):
                    return None
            # The qualified Linux /proc discovery method and stock library
            # constructors do not emit Python warnings. Build locally, then
            # decline the separate incompatible-OpenMP warning condition before
            # publishing. No warning filters or global showwarning are changed.
            creator = _QR_COLD_METHODS[1][1]
            controller = creator.__func__(_QR_CONTROLLER, [])
            _QR_COLD_METHODS[2][1](controller)
        else:
            controller = current
        if type(controller) is not _QR_CONTROLLER:
            return None
        state = vars(controller)
        libraries = state.get("lib_controllers")
        if "info" in state or "limit" in state or type(libraries) is not list:
            return None
        has_mkl = False
        unsupported = False
        prefixes = []
        for library in libraries:
            if not any(type(library) is cls for cls in _QR_DISCOVERY_CLASSES):
                return None
            library_state = vars(library)
            if any(type(name) is not str for name in library_state):
                return None
            prefix = library_state.get("prefix")
            if type(prefix) is not str:
                return None
            prefixes.append(prefix)
            entry = next((row for row in _QR_LIBRARY_METHODS if type(library) is row[0]), None)
            if entry is None:
                unsupported = True
                continue
            cls, info, threads, setter, property_ = entry
            namespace = type.__getattribute__(cls, "__dict__")
            user_api, internal_api = namespace.get("user_api"), namespace.get("internal_api")
            api_pair = (("blas", "mkl") if cls is _QR_DISCOVERY_CLASSES[2]
                        else ("openmp", "openmp"))
            if (type(user_api) is not str or type(internal_api) is not str
                    or (user_api, internal_api) != api_pair):
                return None
            if (any(_qr_raw_class_attribute(cls, name) is not expected for name, expected in
                    (("dynlib", None), ("info", info), ("get_num_threads", threads),
                     ("set_num_threads", setter), ("num_threads", property_)))
                    or any(name in library_state for name in
                           ("info", "get_num_threads", "set_num_threads", "num_threads",
                            "user_api", "internal_api"))):
                return None
            has_mkl = has_mkl or cls is _QR_LIBRARY_METHODS[0][0]
        if "libomp" in prefixes and "libiomp" in prefixes:
            return None
        if unsupported or not has_mkl:
            # Only complete silent unsupported composition is memoized.
            # Exceptions, incompatible-warning state and failed proof are not.
            _qr_mkl_negative = key
            return None
        if fresh:
            _controller, _controller_pid = controller, pid
        return controller
    except Exception:
        return None


def _qr_native_context():
    """Read fresh qualified MKL/OpenMP state inside the numerical limit."""
    controller = _qr_mkl_controller()
    if controller is None:
        return None
    rows = controller.info()
    if type(rows) is not list or len(rows) != len(controller.lib_controllers):
        return None
    state = []
    for row in rows:
        if (type(row) is not dict or any(type(key) is not str for key in row)
                or any(type(value) not in (str, int, bool, type(None))
                       for value in row.values())
                or type(row.get("num_threads")) is not int
                or row["num_threads"] < 1):
            return None
        state.append(tuple(sorted(row.items())))
    # This live token is never serialized: _QRPrepared reduces to None.
    # The cached controller renews after fork; preparation stores no controller.
    # Discovery order is not native state. Preserve every field and
    # duplicate record while giving identical inventories one order.
    # Values were restricted to exact primitive types above.
    state.sort(key=repr)
    return os.getpid(), id(controller), tuple(state)


def _qr_call_buffer(value, size):
    if type(value) is bytes:
        if len(value) != size:
            raise ValueError("Unsupported prepared QR transport buffer.")
        return value
    if ((type(value) is not np.ndarray and type(value) is not np.memmap) or value.dtype != np.uint8
            or value.ndim != 1 or not value.flags.c_contiguous or value.nbytes != size):
        raise ValueError("Unsupported prepared QR transport buffer.")
    if (type(value) is np.memmap and type(value.mode) is str
            and value.mode == "r" and not value.flags.writeable):
        # This is an operation-owned Joblib temporary mapping, not persistent
        # authority or protection against an unrelated external file writer.
        return value
    if (type(value) is np.ndarray and type(value.base) is bytes
            and len(value.base) == size and not value.flags.writeable):
        return value.base
    # Pickled sub-threshold arrays can have writable owning storage. Rebind
    # those to immutable bytes; never trust flags alone on a mutable owner.
    return value.tobytes(order="C")


def _qr_call_bind(payload):
    try:
        if type(payload) is not tuple or len(payload) != 6:
            return None
        shape, basis, q, r, order, native_state = payload
        if (type(shape) is not tuple or len(shape) != 2
                or any(type(n) is not int or n < 1 for n in shape)
                or type(order) is not str or order not in ("C", "F")):
            return None
        context = _qr_context()
        if context is None or context[2] != native_state:
            return None
        basis = _qr_call_buffer(basis, 8 * shape[0] * shape[1])
        q = _qr_call_buffer(q, 8 * shape[0] * shape[1])
        r = _qr_call_buffer(r, 8 * shape[1] ** 2)
        # Existing matches/factors consume the read-only buffer protocol;
        # basis bit comparison and all required solver validation stay intact.
        return _QRPrepared._from_checked_transport(shape, basis, q, r, order, context)
    except Exception:
        return None


def _project_shared_block(design, rows, solver, maxiter, batch_size,
                          native_threads, payload):
    with shared_state_guard(), _native_controller().limit(limits=native_threads):
        prepared = _qr_call_bind(payload)
        return project_nnls(design, rows, solver=solver, maxiter=maxiter,
                            batch_size=batch_size, _qr_prepared=prepared)


def _qr_parent_payload(design, native_threads, prepared, allow_prepare):
    """Use only a fresh matching parent entry, or optional admitted cold work."""
    try:
        if _qr_native_context() is None:
            return None, None
        with shared_state_guard(), _native_controller().limit(limits=native_threads):
            from ._nnls import _prepare_qr_entry
            entry = _prepare_qr_entry(design, _prepared=prepared, _owned=True,
                                      _allow_prepare=allow_prepare)
        if type(entry) is not _QRPrepared:
            return None, None
        return entry, entry._transport_payload()
    except ConcurrentOperationError:
        raise
    except Exception:
        # Only optional parent context/matching/preparation and payload work.
        return None, None


# Process-local preparations follow weak basis ownership, outside model state.
_qr_registry = {}
_qr_registry_pid = os.getpid()
_qr_registry_lock = threading.RLock()


def _qr_registry_current():
    global _qr_registry, _qr_registry_pid, _qr_registry_lock
    if _qr_registry_pid != os.getpid():
        # Do not acquire an inherited lock in a child process.
        _qr_registry = {}
        _qr_registry_lock = threading.RLock()
        _qr_registry_pid = os.getpid()
    return _qr_registry, _qr_registry_lock


def _qr_registry_get(owner):
    if type(owner) is not np.ndarray:
        return None
    table, lock = _qr_registry_current()
    with lock:
        found = table.get(id(owner))
        return found[1] if found is not None and found[0]() is owner else None


def _qr_registry_publish(owner, entry):
    if type(owner) is not np.ndarray or type(entry) is not _QRPrepared:
        return
    key = id(owner)
    table, lock = _qr_registry_current()

    def remove(reference):
        current, current_lock = _qr_registry_current()
        with current_lock:
            found = current.get(key)
            if found is not None and found[0] is reference:
                del current[key]

    reference = weakref.ref(owner, remove)
    with lock:
        # One preparation per live weak owner; a cache hit introduces no write.
        table[key] = reference, entry


def _project_weak_block(design, rows, solver, maxiter, batch_size,
                        native_threads, owner, owned=False):
    with shared_state_guard(), _native_controller().limit(limits=native_threads):
        prepared = capture = None
        # Current public validation still runs inside project_nnls. These are
        # only cheap declines for new optional registry work.
        if (type(solver) is str and solver == "qr" and type(owner) is np.ndarray
                and type(design) is np.ndarray and design.ndim == 2
                and len(rows) >= 32 and design.shape[0] >= 2 * design.shape[1]
                and design.shape[1] >= 32
                and design.shape[0] * design.shape[1] ** 2 >= 1048576
                and (maxiter is None or (type(maxiter) is int
                                        and maxiter >= 3 * design.shape[1]))):
            try:
                prepared = _qr_registry_get(owner)
                capture = _QRFitCapture()
            except Exception:
                prepared = capture = None
        answer = project_nnls(design, rows, solver=solver, maxiter=maxiter,
                              batch_size=batch_size, _qr_prepared=prepared,
                              _qr_capture=capture, _qr_owned=owned)
        if (capture is not None and type(capture.entry) is _QRPrepared
                and capture.entry is not prepared):
            try:
                _qr_registry_publish(owner, capture.entry)
            except Exception:
                pass
        return answer


_MAX_NATIVE_THREADS = int(np.iinfo(np.intc).max)


_count_scope = ContextVar("supervised_nmf_projection_counts", default=None)


class _ProjectionScope:
    """An active method or a one-use handoff to a delegated method."""

    def __init__(self, owner, counts, pending=None, following=None):
        self.owner = owner
        self.counts = counts
        self.pending = pending
        self.following = following
        self.check_binding = following is not None

    def run(self, operation, /, *args, **kwargs):
        token = _count_scope.set(self)
        try:
            return operation(*args, **kwargs)
        finally:
            # User code can retain a copy of its execution context.
            self.owner = self.pending = self.following = self.counts = None
            _count_scope.reset(token)


def _projection_operation(method):
    """Consume an invited handoff and isolate reentrant public calls."""
    name = method.__name__

    @wraps(method)
    def operation(self, *args, **kwargs):
        parent = _count_scope.get()
        if parent is None:
            return method(self, *args, **kwargs)
        pending = parent.pending
        if (parent.owner is self and pending is not None and pending.__name__ == name
                and (not parent.check_binding or _stock_projection_method(self, name, pending))):
            counts = parent.counts
            following = parent.following
            parent.pending = parent.following = parent.counts = None
        else:
            counts = following = None
        result = _ProjectionScope(self, counts).run(method, self, *args, **kwargs)
        if (following is not None and result is self
                and _stock_projection_method(self, following.__name__, following)):
            parent.pending, parent.counts = following, counts
        return result

    return operation


def _stock_projection_method(owner, name, expected):
    """Check ordinary method lookup without running a replacement descriptor."""
    cls = type(owner)
    if (_qr_raw_class_attribute(cls, "__getattribute__") is not object.__getattribute__
            or _qr_raw_class_attribute(cls, "__getattr__") is not None
            or type(_qr_raw_class_attribute(cls, "__dict__")) is not GetSetDescriptorType):
        return False
    return (name not in object.__getattribute__(owner, "__dict__")
            and _qr_raw_class_attribute(cls, name) is expected)


def _with_projection_counts(counts, owner, expected, operation, /, *args, **kwargs):
    """Forward conversions only to the stock bound method actually called."""
    if (counts is None or type(operation) is not MethodType
            or operation.__self__ is not owner or operation.__func__ is not expected):
        return operation(*args, **kwargs)
    return _ProjectionScope(owner, counts, expected).run(operation, *args, **kwargs)


def _current_projection_counts(owner):
    current = _count_scope.get()
    if (current is not None and current.owner is owner
            and current.pending is None and current.counts is not None):
        return current.counts
    return {}


def _projection_count(value, name, counts=None):
    if type(value) is not int:
        message = f"{name} must be a positive integer."
        if counts:
            previous = counts.get(name)
            if previous is not None:
                original, kind, number = previous
                if original is value and kind is type(value):
                    # Native scalar storage is immutable. An opaque registered
                    # Integral can change its declared value in a user callback.
                    if issubclass(kind, (int, np.integer)) or not (number != value):
                        return number
        if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Integral):
            raise ValueError(message)
        try:
            count = operator.index(value)
        except TypeError:
            # Some registered Integral implementations provide only __int__.
            # With only __index__, int(value) would retry that failed callback.
            kind = type(value)
            if (_qr_raw_class_attribute(kind, "__index__") is not None
                    and _qr_raw_class_attribute(kind, "__int__") is None):
                raise
            count = int(value)
        # NumPy's reflected comparison can call the same __index__ again.
        # Compare with the scalar's stored magnitude independently of overrides.
        if issubclass(type(value), np.integer):
            declared = np.generic.item(value)
        elif issubclass(type(value), int):
            declared = int.__index__(value)
        else:
            declared = value
        if count != declared or count < 1:
            raise ValueError(message)
        if counts is not None:
            counts[name] = value, type(value), count
        return count
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    if counts:
        counts.pop(name, None)
    return value


def validate_projection_parameters(projection_solver, projection_workers,
                                   projection_batch_size, projection_native_threads, *, _counts=None):
    if (not isinstance(projection_solver, str)
            or projection_solver not in {"auto", "scipy", "batched", "qr"}):
        raise ValueError("projection_solver must be 'auto', 'scipy', 'batched', or 'qr'.")
    if (not _counts and type(projection_workers) is int and type(projection_batch_size) is int
            and type(projection_native_threads) is int and projection_workers >= 1
            and projection_batch_size >= 1 and 1 <= projection_native_threads <= _MAX_NATIVE_THREADS):
        return projection_workers, projection_batch_size, projection_native_threads
    workers = _projection_count(projection_workers, "projection_workers", _counts)
    batch = _projection_count(projection_batch_size, "projection_batch_size", _counts)
    native = _projection_count(projection_native_threads, "projection_native_threads", _counts)
    if native > _MAX_NATIVE_THREADS:
        raise ValueError(f"projection_native_threads must be no greater than {_MAX_NATIVE_THREADS}.")
    return workers, batch, native


def _project_block(design, rows, solver, maxiter, batch_size, native_threads):
    # The limiter sets native caps during construction, so acquire ownership first.
    with shared_state_guard(), _native_controller().limit(limits=native_threads):
        return project_nnls(design, rows, solver=solver, maxiter=maxiter,
                            batch_size=batch_size)


def _sensitive_pair_block(design, rows, solver, maxiter, batch_size, native_threads):
    with shared_state_guard(), _native_controller().limit(limits=native_threads):
        return project_nnls(design, rows, solver=solver, maxiter=maxiter,
                            batch_size=batch_size, _sensitive_pair=True)


_STANDARD_PAIR_BLOCK = _sensitive_pair_block
_QR_STANDARD_BLOCK = _project_block
_STANDARD_SHARED_BLOCK = _project_shared_block
_STANDARD_PROJECT_NNLS = project_nnls
_STANDARD_SCIPY_NNLS = _scipy.optimize.nnls
_STANDARD_SCIPY_LSQ_LINEAR = _scipy.optimize.lsq_linear
_STANDARD_INTEGERS = (int, np.int8, np.int16, np.int32, np.int64, np.uint8,
                      np.uint16, np.uint32, np.uint64, np.longlong, np.ulonglong)
_MAPPED_OFFSET_SCALARS = (np.bool_,) + tuple(np.dtype(code).type for code in np.typecodes["AllInteger"])
_PATH_REDUCE = PurePath.__reduce__
_UNKNOWN_BASE = object()


def _window_base(owner):
    """Read NumPy's stride-view holder without running replacement lookup hooks."""
    cls = type(owner)
    for name in ("numpy.lib._stride_tricks_impl", "numpy.lib.stride_tricks"):
        module = _sys.modules.get(name)
        if type(module) is _ModuleType and vars(module).get("DummyArray") is cls:
            break
    else:
        return _UNKNOWN_BASE
    if type(cls) is not type or len(cls.__bases__) != 1 or cls.__bases__[0] is not object:
        return _UNKNOWN_BASE
    fields = vars(cls)
    if any(name in fields for name in ("base", "__class__", "__getattr__", "__getattribute__")):
        return _UNKNOWN_BASE
    descriptor = fields.get("__dict__")
    if (type(descriptor) is not GetSetDescriptorType or descriptor.__objclass__ is not cls
            or descriptor.__name__ != "__dict__"):
        return _UNKNOWN_BASE
    state = descriptor.__get__(owner)
    if type(state) is not dict or any(type(key) is not str for key in state):
        return _UNKNOWN_BASE
    return state.get("base", _UNKNOWN_BASE)


def _mapped_offset_types(displacement, offset):
    """Identify the scalar Joblib would pickle without adding the real offset."""
    # In legacy NumPy, promotion of a Python int can depend on its value.
    # The view can begin beyond 2 GiB even if the root offset fits in 32 bits.
    # Using a zero scalar of the same class also preserves C integer aliases.
    try:
        scalar = displacement + type(offset)(0)
    except OverflowError:
        # NumPy cannot convert the displacement to this narrow scalar type.
        # The original addition would fail before it could pass a scalar to pickle.
        return ()
    return type(scalar), type(scalar.dtype)


def _low_byte_address(array):
    """Locate the lowest-addressed element of this exact ndarray."""
    return array.ctypes.data + sum((size - 1) * stride for size, stride in zip(array.shape, array.strides)
                                  if stride < 0)


def _mapped_transport_types(array, owner):
    """Identify the stock types whose serialization a block value copy would bypass."""
    metadata = vars(np.memmap)["__dict__"].__get__(owner)
    if type(metadata) is not dict or any(type(key) is not str for key in metadata):
        return None
    if "filename" not in metadata:
        return None
    offset = metadata.get("offset")
    offset_kind = type(offset)
    mode_kind = type(metadata.get("mode"))
    if offset_kind is int or offset_kind is bool:
        offset_types = ()
    elif any(offset_kind is cls for cls in _MAPPED_OFFSET_SCALARS):
        # Match Joblib's low byte bounds even when the view or its mapped
        # root has negative strides, without inspecting structured dtype fields.
        displacement = _low_byte_address(array) - _low_byte_address(np.asarray(owner))
        offset_types = _mapped_offset_types(displacement, offset)
    else:
        return None
    if mode_kind is str:
        mode_types = ()
    elif mode_kind is np.str_:
        mode_types = (np.str_, type(np.dtype(np.str_)))
    else:
        return None
    filename = metadata.get("filename")
    kind = type(filename)
    transport_types = (kind,) + offset_types + mode_types
    # NumPy stores None for some byte paths and file descriptors. The live
    # block still owns accessible values and does not need a reopenable name.
    if filename is None or kind is str or kind is bytes:
        return transport_types
    if (kind is not PosixPath and kind is not WindowsPath
            or _qr_raw_class_attribute(kind, "__reduce__") is not _PATH_REDUCE
            or _qr_raw_class_attribute(kind, "__reduce_ex__") is not object.__reduce_ex__):
        return None
    # Even an exact Path may retain a str subclass supplied at construction.
    # Ordinary Joblib dispatch must keep its parsing and reduction callbacks.
    storage = vars(PurePath)
    slot = storage.get("_raw_paths", storage.get("_parts"))
    if type(slot) is not MemberDescriptorType:
        return None
    try:
        parts = slot.__get__(filename)
    except AttributeError:
        return None
    return transport_types if type(parts) in (list, tuple) and all(type(part) is str for part in parts) else None


def _projection_storage(array):
    """Return the memmap Joblib would reopen, None for value transport, or an unknown base."""
    owner = array
    holders = None
    while True:
        kind = type(owner)
        if kind is np.ndarray:
            owner = owner.base
        elif kind is np.memmap:
            fields = vars(kind)
            descriptor = fields.get("__dict__")
            if (any(name in fields for name in ("__getattribute__", "__getattr__", "__class__", "base",
                                                "filename", "offset", "mode", "ndim", "size", "flags",
                                                "__array_interface__"))
                    or type(descriptor) is not GetSetDescriptorType or descriptor.__objclass__ is not kind
                    or descriptor.__name__ != "__dict__"):
                return _UNKNOWN_BASE
            base = np.ndarray.base.__get__(owner)
            if type(base) is mmap:
                return owner
            owner = base
        elif owner is None or kind is bytes or kind is bytearray or kind is mmap or kind is memoryview:
            # Joblib follows .base, not memoryview.obj. With no NumPy memmap
            # immediately above a real mmap it serializes the ndarray's values.
            return None
        else:
            base = _window_base(owner)
            if base is _UNKNOWN_BASE:
                return _UNKNOWN_BASE
            if holders is None:
                holders = set()
            if id(owner) in holders:
                return _UNKNOWN_BASE
            holders.add(id(owner))
            owner = base


def _observable_projection_job(block, args, kwargs, *, in_worker, prepare_mapped=True):
    """Return eligible numerical arguments, or False when transport is unverified."""
    if (not (block is _QR_STANDARD_BLOCK or block is _STANDARD_SHARED_BLOCK or block is _STANDARD_PAIR_BLOCK)
            or project_nnls is not _STANDARD_PROJECT_NNLS or kwargs
            or len(args) != (7 if block is _STANDARD_SHARED_BLOCK else 6)):
        return False
    design, rows, solver, maxiter, batch_size, native_threads = args[:6]
    # NumPy may invoke an application callback or logger on a floating-point
    # condition inside an otherwise ordinary numerical block. It can maintain
    # warning history outside the worker's standard registries.
    if in_worker and any(mode in ("call", "log") for mode in np.geterr().values()):
        return False
    from . import _nnls
    if (_nnls.nnls is not _STANDARD_SCIPY_NNLS or _nnls.lsq_linear is not _STANDARD_SCIPY_LSQ_LINEAR
            or _native_controller is not _QR_NATIVE_CONTROLLER
            or ThreadpoolController is not _QR_CONTROLLER):
        return False
    if (type(solver) is not str and type(solver) is not np.str_
            or (maxiter is not None and not any(type(maxiter) is kind for kind in _STANDARD_INTEGERS))
            or type(batch_size) is not int or type(native_threads) is not int):
        return False
    mapped = []
    for index, array in enumerate((design, rows)):
        if (type(array) is not np.ndarray and not (in_worker and type(array) is np.memmap)
                or array.dtype != np.float64 or array.dtype.metadata is not None):
            return False
        if not in_worker:
            owner = _projection_storage(array)
            if owner is _UNKNOWN_BASE:
                return False
            if owner is not None:
                # Joblib reopens external mappings by filename. This can lose
                # private writes or reconstruct a strided view in a different
                # order. Send the values of this block when transport is stock.
                transport_types = _mapped_transport_types(array, owner)
                if transport_types is None:
                    return False
                mapped.append((index, transport_types))
    # Shared QR uses a package-built tuple of immutable factors or byte views.
    # Unsupported custom payloads do not contribute a worker observation.
    if len(args) == 7:
        payload = args[6]
        if type(payload) is not tuple or len(payload) != 6:
            return False
        shape, basis, q, r, order, state = payload
        if (type(shape) is not tuple or not all(type(n) is int for n in shape)
                or type(order) is not str or type(state) is not tuple):
            return False
        for buffer in (basis, q, r):
            if type(buffer) is bytes:
                continue
            if (type(buffer) is not np.ndarray and not (in_worker and type(buffer) is np.memmap)
                    or buffer.dtype != np.uint8 or buffer.dtype.metadata is not None
                    or not in_worker and type(buffer.base) is not bytes):
                return False
        for library in state:
            if type(library) is not tuple:
                return False
            for pair in library:
                if (type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                        or type(pair[1]) not in (type(None), int, str, bool, float)):
                    return False
    if not in_worker:
        from ._projection_coverage import _DispatchedBlock
        # These Joblib implementation types qualify observation only. Inspect
        # loaded modules directly so a missing name never invokes a provider hook.
        parallel = _sys.modules.get("joblib.parallel")
        executor = _sys.modules.get("joblib.externals.loky.process_executor")
        backend = _sys.modules.get("joblib.externals.loky.backend")
        if (type(parallel) is not _ModuleType or type(executor) is not _ModuleType
                or type(backend) is not _ModuleType or type(vars(backend).get("reduction")) is not _ModuleType):
            return False
        batch_type = vars(parallel).get("BatchedCalls")
        call_type = vars(executor).get("_CallItem")
        if type(batch_type) is not type or type(call_type) is not type:
            return False
        # Small arrays may use the stdlib reducer inside Joblib's memmapping
        # reducer. Unpickling a replacement can execute provider code before
        # the numerical worker's warning observer has started.
        classes = (_DispatchedBlock, call_type, batch_type, type(solver), type(maxiter))
        if mapped:
            classes += (np.memmap, *(cls for _, types in mapped for cls in types))
        dtypes = (design.dtype, rows.dtype)
        if len(args) == 7:
            dtypes += (np.dtype(np.uint8),)
        try:
            from ._neighbors import _stock_task_reducers
            if not _stock_task_reducers(classes, dtypes):
                return False
        except (ImportError, AttributeError):
            # The shared probe also relies on private serializer bindings.
            return False
    if mapped and prepare_mapped:
        prepared = list(args)
        for index, _ in mapped:
            prepared[index] = args[index].copy(order="K")
        return tuple(prepared)
    return args


_STOCK_JOB_QUALIFICATION = _observable_projection_job


def _attach_search_pool(parallel, design, rows, solver, maxiter, batch_size, native_threads, payload, block):
    if (not projection_pool_active() or type(parallel) is not _STOCK_PARALLEL or delayed is not _STOCK_DELAYED
            or _observable_projection_job is not _STOCK_JOB_QUALIFICATION):
        return False
    args = (design, rows, solver, maxiter, batch_size, native_threads)
    if payload is not None:
        block = _project_shared_block
        args += (payload,)
    # Inspect whole arrays without copying mappings. Individual slices and their
    # actual serializers still have to qualify when Joblib sends each batch.
    try:
        eligible = (_observing_search_projection(parallel)
                    and _observable_projection_job(block, args, {}, in_worker=False, prepare_mapped=False) is not False)
    except (AttributeError, ImportError):
        return False
    return eligible and attach_projection_pool(parallel)


def _dispatch_batch_size(design, rows, solver, maxiter, block_size, n_blocks, workers, *, block=None):
    """Let Joblib group cheap tasks without changing their numerical blocks."""
    if (block_size > 16 or n_blocks < 8 * workers or _project_block is not _QR_STANDARD_BLOCK
            or (block is not None and block is not _QR_STANDARD_BLOCK and block is not _STANDARD_PAIR_BLOCK)
            or type(solver) is not str or solver == "qr"
            or (maxiter is not None and type(maxiter) is not int)):
        return 1
    # Grouped tasks share one pickle. Custom controls, object buffers and external
    # storage retain the original per-block serialization and failure behavior.
    for array in (design, rows):
        if (type(array) is not np.ndarray or array.ndim != 2
                or array.dtype != np.float64 or array.dtype.metadata is not None):
            return 1
        owner = array
        while type(owner) is np.ndarray:
            owner = owner.base
        if owner is not None:
            return 1
    # Keep large designs on their existing Joblib mapping route. Bound the
    # logical query and result size admitted to automatic dispatch grouping.
    if rows.shape[1] != design.shape[0] or min(design.shape) == 0:
        return 1
    result_bytes = len(rows) * design.shape[1] * rows.itemsize
    if design.nbytes > 1024**2 or rows.nbytes + result_bytes > 8 * 1024**2:
        return 1
    return "auto"


def project_rows(design, rows, *, solver, workers, batch_size, native_threads, maxiter,
                 _qr_owner=None, _qr_owned=False, _counts=None, _sensitive_pair=False):
    """Return ordered coordinates, using processes only for large batches.

Repeated calls with compatible controls reuse loky workers automatically.
Keeping pool objects outside model state also permits ordinary joblib/pickle
serialization. A first call still pays process startup cost.
"""
    # The original types distinguish the conservative QR preparation routes.
    worker_type, batch_type, native_type = type(workers), type(batch_size), type(native_threads)
    workers, batch_size, native_threads = validate_projection_parameters(
        solver, workers, batch_size, native_threads, _counts=_counts)
    block = _sensitive_pair_block if _sensitive_pair else _project_block
    if workers == 1 or len(rows) < max(512, 2 * batch_size):
        if (_project_block is _QR_STANDARD_BLOCK and type(solver) is str and solver == "qr"
                and type(_qr_owner) is np.ndarray
                and type(design) is np.ndarray and design.ndim == 2
                and type(rows) is np.ndarray and rows.ndim == 2 and len(rows) >= 32
                and design.shape[0] >= 2 * design.shape[1] and design.shape[1] >= 32
                and design.shape[0] * design.shape[1] ** 2 >= 1048576
                and (maxiter is None or (type(maxiter) is int and maxiter >= 3 * design.shape[1]))
                and _qr_mkl_controller() is not None):
            return _project_weak_block(design, rows, solver, maxiter, batch_size,
                                       native_threads, _qr_owner, _qr_owned)
        return block(design, rows, solver, maxiter, batch_size, native_threads)
    spans = range(0, len(rows), batch_size)
    count = min(workers, len(spans))
    payload = None
    parent_entry = previous_entry = parent_owner = None
    if (_project_block is _QR_STANDARD_BLOCK and type(solver) is str and solver == "qr"
            and batch_type is int and batch_size >= 32
            and native_type is int
            and type(design) is np.ndarray and design.dtype == np.float64 and design.ndim == 2
            and type(rows) is np.ndarray and rows.dtype == np.float64 and rows.ndim == 2
            and design.shape[0] >= 2 * design.shape[1]
            and (maxiter is None or (type(maxiter) is int and maxiter >= 3 * design.shape[1]))
            and type(_qr_owner) is np.ndarray and _qr_owned is True
            and design.flags.owndata and design.flags.c_contiguous
            and design.shape[1] >= 32
            and design.shape[0] * design.shape[1] ** 2 >= 1048576
            and _qr_mkl_controller() is not None):
        one_wave = worker_type is int and len(spans) <= workers
        parent_owner = _qr_owner
        try:
            previous_entry = _qr_registry_get(parent_owner)
        except Exception:
            previous_entry = None
        # A one-wave miss adds no parent context scan, copy or QR.
        if not one_wave or type(previous_entry) is _QRPrepared:
            parent_entry, payload = _qr_parent_payload(
                design, native_threads, previous_entry, not one_wave)
    with parallel_config(backend="loky", inner_max_num_threads=native_threads):
        dispatch_batch = _dispatch_batch_size(design, rows, solver, maxiter, batch_size, len(spans), count, block=block)
        parallel = Parallel(n_jobs=count, batch_size=dispatch_batch, max_nbytes="1M",
                            mmap_mode="r", pre_dispatch="2*n_jobs")
        jobs = (
            (delayed(_project_shared_block)(design, rows[start:start + batch_size],
                 solver, maxiter, batch_size, native_threads, payload)
             if payload is not None else
             delayed(block)(design, rows[start:start + batch_size],
                 solver, maxiter, batch_size, native_threads))
            for start in spans
        )
        attached = _attach_search_pool(parallel, design, rows, solver, maxiter, batch_size, native_threads, payload, block)
        try:
            chunks = _run_projection_jobs(parallel, jobs)
        finally:
            if attached:
                detach_projection_pool(parallel)
    answer = np.vstack(chunks)
    if (parent_owner is not None and type(parent_entry) is _QRPrepared
            and parent_entry is not previous_entry):
        try:
            _qr_registry_publish(parent_owner, parent_entry)
        except Exception:
            pass
    return answer
