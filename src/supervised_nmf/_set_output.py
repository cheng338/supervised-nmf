"""Warning ownership of sklearn's conditional output configuration entry."""

from functools import update_wrapper

from sklearn.utils._available_if import _AvailableIfDescriptor
from sklearn.utils._set_output import _SetOutputMixin

from ._concurrency import _guard_warning_state, warning_state_guard


_MRO = type.__dict__["__mro__"]
_NAMESPACE = type.__dict__["__dict__"]
_MISSING = object()


def _output_provider(owner):
    """Find the C3 provider after the package entry without binding descriptors."""
    after_entry = False
    for base in _MRO.__get__(owner):
        if after_entry:
            namespace = _NAMESPACE.__get__(base)
            if all(type(key) is str for key in namespace):
                provider = namespace.get("set_output", _MISSING)
            else:
                # An unusual class key can run user comparisons during dict lookup.
                with warning_state_guard():
                    provider = namespace.get("set_output", _MISSING)
            if provider is not _MISSING:
                return provider
        elif base is _OutputOwnership:
            after_entry = True
    return _MISSING


class _OwnedSetOutput:
    def __init__(self, native):
        self._native = native
        self._guarded = _guard_warning_state(self._native.__wrapped__)
        update_wrapper(self, self._native, updated=())

    def __get__(self, instance, owner):
        native = _output_provider(owner) is self._native
        if instance is None and native:
            # sklearn defers the availability check on an unbound method.
            return _guard_warning_state(self._native.__get__(None, owner))
        # available_if translates exceptions inside its predicate to
        # AttributeError. Acquire outside it so contention stays observable.
        with warning_state_guard():
            if not native:
                target = owner if instance is None else instance
                return super(_OutputOwnership, target).set_output
            self._native.__get__(instance, owner)
            # A cached native method never rechecks availability at call time.
            return self._guarded.__get__(instance, owner)


class _OutputOwnership(_SetOutputMixin):
    # Place immediately after TransformerMixin. Public TransformerMixin-derived
    # sibling overrides keep their native C3 precedence and descriptor kind.
    __slots__ = ()
    # A public TransformerMixin replacement is earlier in C3. A private
    # replacement already present at import keeps its native descriptor kind.
    if type(vars(_SetOutputMixin).get("set_output")) is _AvailableIfDescriptor:
        set_output = _OwnedSetOutput(vars(_SetOutputMixin)["set_output"])
