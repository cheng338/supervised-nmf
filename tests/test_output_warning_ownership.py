"""Conditional sklearn output configuration on the public estimators."""

from concurrent.futures import ThreadPoolExecutor
import inspect
from importlib.util import module_from_spec, spec_from_file_location
import pickle
import sys
import warnings
from functools import wraps

import pytest
from sklearn.base import TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils._set_output import _SetOutputMixin

from supervised_nmf import BinaryScreening, ConcurrentOperationError, FeatureSPA, NMFClassifier
from supervised_nmf._concurrency import warning_state_guard


class _EnabledClassifier(NMFClassifier, auto_wrap_output_keys=("transform",)):
    pass


class _Observer:
    armed = False

    @property
    def get_feature_names_out(self):
        if self.armed:
            warnings.warn("name provider reached", ConvergenceWarning)
        return super().get_feature_names_out

    def __getattribute__(self, name):
        if name == "_sklearn_output_config" and self.armed:
            warnings.warn("configuration read", ConvergenceWarning)
        return super().__getattribute__(name)


class _Classifier(_Observer, NMFClassifier):
    pass


class _Screen(_Observer, BinaryScreening):
    pass


class _SPA(_Observer, FeatureSPA):
    pass


@pytest.mark.parametrize("kind", [_EnabledClassifier, BinaryScreening, FeatureSPA])
def test_set_output_bound_method_keeps_native_call_contract(kind):
    model = kind()
    method = model.set_output
    assert inspect.ismethod(method) and method.__self__ is model
    assert method == model.set_output
    assert inspect.signature(kind.set_output) == inspect.signature(TransformerMixin.set_output)
    assert list(inspect.signature(method).parameters) == ["transform"]
    restored = pickle.loads(pickle.dumps(method))
    assert restored(transform="pandas") is restored.__self__
    assert restored.__self__._sklearn_output_config == {"transform": "pandas"}
    # available_if checks when a bound method is obtained or an unbound
    # method is called. Changing availability does not invalidate old bindings.
    model._sklearn_auto_wrap_output_keys = set()
    assert not hasattr(model, "set_output")
    with pytest.raises(AttributeError, match="set_output"):
        kind.set_output(model, transform="pandas")
    assert method(transform="default") is model
    assert model._sklearn_output_config == {"transform": "default"}
    assert not hasattr(NMFClassifier(), "set_output")


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="These interpreters isolate warnings by context")
@pytest.mark.parametrize("kind", [_Classifier, _Screen, _SPA])
def test_set_output_owns_availability_and_cached_call(kind):
    model = kind()
    bound, unbound = model.set_output, kind.set_output
    model.armed = True
    with warnings.catch_warnings(record=True) as caught, ThreadPoolExecutor(max_workers=1) as pool:
        warnings.simplefilter("always")
        with warning_state_guard():
            assert pool.submit(lambda: callable(kind.set_output)).result(timeout=10)
            for operation in (lambda: hasattr(model, "set_output"), lambda: model.set_output,
                              lambda: unbound(model, transform="pandas"),
                              lambda: bound(transform="pandas")):
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(operation).result(timeout=10)
        assert not caught and "_sklearn_output_config" not in vars(model)
        assert hasattr(model, "set_output")
        assert [str(w.message) for w in caught] == ["name provider reached"]
        caught.clear()
        assert bound(transform="pandas") is model
        assert caught and all(str(w.message) == "configuration read" for w in caught)


@pytest.mark.parametrize("public", [NMFClassifier, BinaryScreening, FeatureSPA])
def test_public_transformer_sibling_keeps_its_set_output_descriptor(public):
    class Branch(TransformerMixin):
        @property
        def set_output(self):
            return "branch"

    class Mixed(public, Branch):
        pass

    assert Mixed.set_output is Branch.set_output
    obj = Mixed()
    vars(obj)["set_output"] = "shadow"
    assert obj.set_output == "branch"
    with pytest.raises(AttributeError):
        obj.set_output = "changed"


def test_public_super_and_disabled_error_match_sklearn():
    class Child(_EnabledClassifier):
        pass

    model = Child()
    # A new classifier subclass can change its own output policy.
    model._sklearn_auto_wrap_output_keys = {"transform"}
    assert super(Child, model).set_output(transform="pandas") is model
    model._sklearn_auto_wrap_output_keys = set()
    with pytest.raises(AttributeError) as public_error:
        Child.set_output(model, transform="default")
    descriptor = inspect.getattr_static(TransformerMixin, "set_output")
    with pytest.raises(AttributeError) as native_error:
        descriptor.__get__(None, Child)(model, transform="default")
    assert public_error.value.args == native_error.value.args
    assert public_error.value.__cause__ is native_error.value.__cause__ is None
    assert model._sklearn_output_config == {"transform": "pandas"}


def test_routed_replacement_keeps_its_public_callable_and_guards_binding():
    seen = []
    native = inspect.getattr_static(TransformerMixin, "set_output").__wrapped__

    @wraps(native)
    def replacement(*args, **kwargs):
        return "custom"

    class Provider:
        def __get__(self, instance, owner):
            seen.append((instance, owner))
            return replacement

    class Branch(_SetOutputMixin):
        set_output = Provider()

    class Mixed(FeatureSPA, Branch):
        pass

    model = Mixed()
    assert Mixed.set_output is model.set_output is replacement
    assert seen == [(None, Mixed), (model, Mixed)]
    seen.clear()
    if not getattr(sys.flags, "context_aware_warnings", False):
        with warning_state_guard(), ThreadPoolExecutor(max_workers=1) as pool:
            for lookup in (lambda: Mixed.set_output, lambda: model.set_output):
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(lookup).result(timeout=10)
            assert not seen
            assert pool.submit(lambda: Branch.set_output).result(timeout=10) is replacement
            assert seen == [(None, Branch)]
    assert Mixed.set_output() == "custom"


def test_lookup_uses_real_mro_and_owns_availability_error_formatting():
    seen = []
    active = False

    class Observer(type(FeatureSPA)):
        def __getattribute__(cls, name):
            if active and name in {"__mro__", "__dict__", "__name__"}:
                seen.append(name)
            return super().__getattribute__(name)

    class Model(FeatureSPA, metaclass=Observer):
        pass

    model = Model()
    active = True
    assert callable(Model.set_output)
    assert not seen
    if not getattr(sys.flags, "context_aware_warnings", False):
        with warning_state_guard(), ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(ConcurrentOperationError):
                pool.submit(lambda: model.set_output).result(timeout=10)
        assert not seen
    assert callable(model.set_output)
    assert "__name__" in seen


@pytest.mark.parametrize("defining_class", [TransformerMixin, _SetOutputMixin])
def test_replacement_present_when_output_module_loads_keeps_data_priority(monkeypatch, defining_class):
    from supervised_nmf import _set_output

    replacement = property(lambda self: "replacement")
    monkeypatch.setattr(defining_class, "set_output", replacement)
    # Exercise the module-level class construction against this replacement
    # independently of already-created public estimator classes.
    spec = spec_from_file_location("supervised_nmf._output_import_probe", _set_output.__file__)
    fresh = module_from_spec(spec)
    spec.loader.exec_module(fresh)

    class Model(TransformerMixin, fresh._OutputOwnership):
        pass

    model = Model()
    assert Model.set_output is replacement
    vars(model)["set_output"] = "shadow"
    assert model.set_output == "replacement"
    with pytest.raises(AttributeError):
        model.set_output = "changed"
