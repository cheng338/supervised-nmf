"""Identify provider code used by an ordinary SPA worker's native limiter."""

from os import getpid
import sys
from types import FunctionType, ModuleType

import threadpoolctl

from ._knn_execution import _installed


_STOCK_NAMES = ("OpenBLASController", "BLISController", "MKLController",
                "OpenMPController", "FlexiBLASController")
_STOCK = tuple(vars(threadpoolctl).get(name) for name in _STOCK_NAMES)
_CONTROLLER = threadpoolctl.ThreadpoolController
_LIMITER = vars(threadpoolctl).get("_ThreadpoolLimiter")
_CACHE_CLASS = vars(threadpoolctl).get("_CDLLCache")
_CACHE = vars(threadpoolctl).get("_CDLL_CACHE")
_ADAPTER_MODULE = "_dwd_aocl_threadpoolctl"


def _installed_aocl_provider():
    # This adapter registers a locally defined class. Use the exact object
    # held by the installed module, without importing or registering an adapter.
    module = sys.modules.get(_ADAPTER_MODULE)
    if type(module) is not ModuleType:
        return None
    namespace = vars(module)
    cls = namespace.get("_CONTROLLER_CLASS")
    if (type(namespace.get("__version__")) is not str or namespace["__version__"] != "1.2.0"
            or type(cls) is not type(threadpoolctl.LibController)
            or cls.__bases__ != (threadpoolctl.LibController,)
            or cls.__module__ != _ADAPTER_MODULE
            or cls.__qualname__ != "_make_controller.<locals>.AOCLBLISController"):
        return None
    return cls


_AOCL = _installed_aocl_provider()
_PROVIDERS = tuple(cls for cls in (*_STOCK, _AOCL) if cls is not None)


def _provider_bindings():
    # Check the originating module of plain methods, then snapshot class
    # fields to detect replacements after worker observation begins.
    bindings = []
    for cls in (*_PROVIDERS, threadpoolctl.LibController, _CONTROLLER):
        namespace = vars(cls)
        owner = vars(sys.modules[_ADAPTER_MODULE]) if cls is _AOCL else vars(threadpoolctl)
        for value in namespace.values():
            method = value.__func__ if type(value) in (classmethod, staticmethod) else value
            if type(method) is FunctionType and method.__globals__ is not owner:
                return ()
        bindings.append((cls, tuple((name, value) for name, value in namespace.items()
                                    if cls is not _CONTROLLER or name != "_windows_module_apis_configured")))
    return tuple(bindings)


_BINDINGS = _provider_bindings()


def _discovery_bindings():
    """Recognize the two reviewed provider lookup paths once per interpreter."""
    # Both implementations walk the registry. In the cached implementation
    # that walk is the miss path of the cache, not the controller's own loop.
    registry_names = {
        "_realpath", "os", "path", "basename", "lower", "_ALL_CONTROLLERS",
        "_check_prefix", "filename_prefixes", "endswith", "ctypes", "CDLL",
        "_RTLD_NOLOAD", "any", "check_symbols", "hasattr",
    }
    inventory_names = {"lib_controllers", "append"}
    if _CACHE_CLASS is None:
        lookup = registry_names | inventory_names
        methods = [(_CONTROLLER, "_check_prefix", {"startswith"})]
    else:
        if type(_CACHE_CLASS) is not type or type(_CACHE) is not _CACHE_CLASS:
            return ()
        lookup = inventory_names | {"_CDLL_CACHE", "create_controller", "filepath"}
        methods = [
            (_CACHE_CLASS, "create_controller", registry_names | {"_controller_cache", "get", "_MISSING", "OSError"}),
            (_CACHE_CLASS, "_check_prefix", {"startswith"}),
            (_CACHE_CLASS, "get_cdll", {"_cdll_cache", "get", "_MISSING", "ctypes", "CDLL", "_RTLD_NOLOAD"}),
        ]
    methods.extend([
        (_CONTROLLER, "__init__", {"lib_controllers", "_load_libraries", "_warn_if_incompatible_openmp"}),
        (_CONTROLLER, "_load_libraries", None),
        (_CONTROLLER, "_make_controller_from_path", lookup),
    ])
    return _verified_methods(methods)


def _limiter_bindings():
    # The context manager must limit and restore the supplied inventory.
    # Even its entry and exit hooks can invoke code with private warning state.
    init = {"_controller", "_limits", "_user_api", "info", "_original_info", "_set_threadpool_limits"}
    setter = {"_limits", "_controller", "lib_controllers", "prefix", "user_api", "set_num_threads"}
    enter = set()
    exit_names = {"restore_original_limits"}
    if _CACHE_CLASS is None:
        init.update(("_check_params", "_prefixes"))
        parameters = (_LIMITER, "_check_params", None)
    else:
        init.add("_check_limiter_params")
        parameters = (threadpoolctl, "_check_limiter_params", None)
        setter.add("filepath")
        enter.update(("CONTROLLING_THREAD_OWNERSHIP", "increment"))
        exit_names.update(("CONTROLLING_THREAD_OWNERSHIP", "decrement"))
    return _verified_methods([
        (_CONTROLLER, "limit", {"_ThreadpoolLimiter"}),
        (_LIMITER, "__init__", init),
        (_LIMITER, "__enter__", enter),
        (_LIMITER, "__exit__", exit_names),
        parameters,
        (_LIMITER, "_set_threadpool_limits", setter),
        (_LIMITER, "restore_original_limits",
         {"zip", "_controller", "lib_controllers", "_original_info", "set_num_threads"}),
    ])


class _PrefixReference:
    def _check_prefix(self, library_basename, filename_prefixes):
        """Compile the reviewed prefix loop on the running interpreter."""
        for prefix in filename_prefixes:
            if library_basename.startswith(prefix):
                return prefix
        return None


def _prefix_with_unused_names(method, qualified, code):
    """Check the two prefix lookups once, before retaining their live bindings."""
    import __future__
    from ._neighbors import _installed_query_code

    if (type(method) is not FunctionType or method.__globals__ is not vars(threadpoolctl)
            or method.__defaults__ is not None or method.__kwdefaults__ is not None
            or method.__closure__ is not None):
        return False
    # Equality on subclasses can run application code during verification.
    if (type(code.co_name) is not str or type(code.co_qualname) is not str
            or type(code.co_filename) is not str or type(code.co_code) is not bytes
            or type(code.co_linetable) is not bytes or type(code.co_exceptiontable) is not bytes
            or type(code.co_consts) is not tuple or type(code.co_varnames) is not tuple
            or any(type(name) is not str for name in code.co_names + code.co_varnames)):
        return False
    installed = _installed_query_code(threadpoolctl, all_definitions=True).get(qualified)
    if installed is None or code.co_names[:len(installed.co_names)] != installed.co_names:
        return False
    # The executable instructions have the same operands as this reference.
    # They can use only the first name. The docstring is never loaded.
    ref = _PrefixReference._check_prefix.__code__
    if ref.co_names != ("startswith",) or not code.co_names or code.co_names[0] != "startswith":
        return False
    for candidate in (installed, code):
        if (candidate.co_name != "_check_prefix" or candidate.co_qualname != qualified
                or candidate.co_names[:1] != ref.co_names
                or candidate.co_code != ref.co_code
                or candidate.co_exceptiontable != ref.co_exceptiontable
                or candidate.co_varnames != ref.co_varnames
                or candidate.co_freevars or candidate.co_cellvars
                or candidate.co_argcount != ref.co_argcount or candidate.co_posonlyargcount
                or candidate.co_kwonlyargcount or candidate.co_stacksize != ref.co_stacksize
                or candidate.co_flags & ~__future__.annotations.compiler_flag != ref.co_flags
                or len(candidate.co_consts) != len(ref.co_consts)
                or any(type(a) is not type(b) for a, b in zip(candidate.co_consts, ref.co_consts))):
            return False
    return (code.co_filename == installed.co_filename and code.co_flags == installed.co_flags
            and code.co_consts == installed.co_consts
            and code.co_firstlineno == installed.co_firstlineno
            and code.co_linetable == installed.co_linetable)


def _verified_methods(methods):
    # A replacement can retain the same name or even refer to the registry
    # while consulting another provider store. Check the installed definition
    # and its dependencies, then retain the actual code for live checks.
    bindings = []
    try:
        for owner, name, dependencies in methods:
            if owner is not threadpoolctl and type(owner) is not type:
                return ()
            method = vars(owner).get(name)
            qualified = name if owner is threadpoolctl else f"{owner.__name__}.{name}"
            if type(method) is not FunctionType:
                return ()
            code = method.__code__
            if name == "_check_prefix" and type(code.co_names) is not tuple:
                return ()
            if (name == "_check_prefix" and dependencies == {"startswith"}
                    and owner is (_CONTROLLER if _CACHE_CLASS is None else _CACHE_CLASS)
                    and len(code.co_names) > 1):
                if not _prefix_with_unused_names(method, qualified, code):
                    return ()
            elif (not _installed(method, threadpoolctl, qualified)
                  or dependencies is not None and set(code.co_names) != dependencies):
                return ()
            bindings.append((owner, name, method, code))
    except Exception:
        # Reading code can be denied by the interpreter's audit policy.
        return ()
    return tuple(bindings)


_DISCOVERY = _discovery_bindings()
_LIMITS = _limiter_bindings()


def _intact(bindings):
    try:
        return bool(bindings) and all(vars(owner).get(name) is method and method.__code__ is code
                                      for owner, name, method, code in bindings)
    except Exception:
        return False


def _known_provider(cls):
    for known in _PROVIDERS:
        if cls is known:
            return True
    return False


def observable_native_providers(controller, controller_pid):
    """Inspect discovery inputs or the existing inventory without invoking providers."""
    namespace = vars(threadpoolctl)
    if (not _BINDINGS or namespace.get("ThreadpoolController") is not _CONTROLLER
            or namespace.get("_ThreadpoolLimiter") is not _LIMITER or not _intact(_LIMITS)):
        return False
    for cls, original in _BINDINGS:
        current = vars(cls)
        size = len(current)
        # threadpoolctl installs this ordinary boolean after the first Windows
        # module enumeration. The method doing the enumeration stays guarded.
        if cls is _CONTROLLER and "_windows_module_apis_configured" in current:
            if type(current["_windows_module_apis_configured"]) is not bool:
                return False
            size -= 1
        # Yield only changed fields. Keep each keyed read inside the
        # generator because a metaclass may supply a custom namespace.
        if size != len(original) or any(True for k, v in original if current.get(k) is not v):
            return False
    apis = namespace.get("_ALL_USER_APIS")
    if type(apis) is not list or any(type(api) is not str for api in apis):
        return False
    if controller is not None and controller_pid == getpid():
        if type(controller) is not _CONTROLLER:
            return False
        state = vars(controller)
        libraries = state.get("lib_controllers")
        if "info" in state or "limit" in state or type(libraries) is not list:
            return False
        for library in libraries:
            if not _known_provider(type(library)):
                return False
            # A provider can override a method on one cached instance.
            for key in vars(library):
                if type(key) is not str or any(True for base in type(library).__mro__ if key in vars(base)):
                    return False
        return True

    # Cold discovery constructs matching providers before it tests their
    # symbols. These callbacks may run even if the returned inventory is empty.
    registry = namespace.get("_ALL_CONTROLLERS")
    if (not _intact(_DISCOVERY) or type(registry) is not list
            or any(not _known_provider(cls) for cls in registry)):
        return False
    if _CACHE_CLASS is None:
        return "_CDLL_CACHE" not in namespace and "_CDLLCache" not in namespace
    # 3.8 caches the matched provider per path. Removing a registration
    # directly need not remove its prior class from this separate cache.
    if namespace.get("_CDLLCache") is not _CACHE_CLASS or namespace.get("_CDLL_CACHE") is not _CACHE:
        return False
    state = vars(_CACHE)
    if (type(state.get("_cdll_cache")) is not dict
            or any(name in state for name in ("create_controller", "_check_prefix", "get_cdll"))):
        return False
    matches = state.get("_controller_cache")
    return type(matches) is dict and all(
        type(path) is str and type(match) is tuple and len(match) == 3
        and (match[0] is None or _known_provider(match[0]))
        and type(match[1]) is str and type(match[2]) is str
        for path, match in matches.items()
    )
