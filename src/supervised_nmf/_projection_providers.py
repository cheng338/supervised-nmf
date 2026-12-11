"""Identify provider code used by an ordinary SPA worker's native limiter."""

from os import getpid
import sys
from types import FunctionType, ModuleType

import threadpoolctl


_STOCK_NAMES = ("OpenBLASController", "BLISController", "MKLController",
                "OpenMPController", "FlexiBLASController")
_STOCK = tuple(vars(threadpoolctl).get(name) for name in _STOCK_NAMES)
_CONTROLLER = threadpoolctl.ThreadpoolController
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


def _known_provider(cls):
    for known in _PROVIDERS:
        if cls is known:
            return True
    return False


def observable_native_providers(controller, controller_pid):
    """Inspect discovery inputs or the existing inventory without invoking providers."""
    namespace = vars(threadpoolctl)
    if not _BINDINGS:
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
    if type(registry) is not list or any(not _known_provider(cls) for cls in registry):
        return False
    if "_CDLL_CACHE" not in namespace:
        version = namespace.get("__version__")
        return type(version) is str and version == "3.7.0"
    # 3.8 caches the matched provider per path. Removing a registration
    # directly need not remove its prior class from this separate cache.
    cache = namespace["_CDLL_CACHE"]
    if type(cache) is not namespace.get("_CDLLCache"):
        return False
    matches = vars(cache).get("_controller_cache")
    return type(matches) is dict and all(
        type(match) is tuple and len(match) == 3 and (match[0] is None or _known_provider(match[0]))
        for match in matches.values()
    )
