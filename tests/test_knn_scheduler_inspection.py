"""KNN preflight must preserve static scheduler and fitted-field inspection."""

from abc import ABCMeta
from inspect import getattr_static
import sys
from types import FunctionType

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf import _knn_execution as knn


def r10_scheduler(owner):
    """Frozen R10's static admission rule, against the current live bindings."""
    if not any(owner is cls for cls in knn._BUILTINS):
        return False
    for name, expected in zip(knn._SCHEDULING_HOOKS, knn._STOCK_SCHEDULING[owner]):
        if (type(expected) is not FunctionType or expected.__globals__ is not vars(knn.backends)
                or getattr_static(owner, name, knn._UNKNOWN) is not expected):
            return False
    return True


class Unreadable:
    def __get__(self, instance, owner):
        raise AssertionError("Qualification executed a descriptor")


class DataDescriptor(Unreadable):
    def __delete__(self, instance):
        raise AssertionError("Qualification deleted a field")


@pytest.mark.parametrize("owner", knn._BUILTINS)
@pytest.mark.parametrize("name", knn._SCHEDULING_HOOKS)
def test_live_scheduler_replacements(owner, name, monkeypatch):
    # A future Joblib layout may already be outside the static admission rule.
    expected = r10_scheduler(owner)
    assert knn._stock_scheduler(owner) is expected
    # Save and restore the raw declaration. A non-data descriptor can raise on
    # ordinary class access, including the implicit getattr in monkeypatch.
    with monkeypatch.context() as edit:
        edit.setattr(owner, name, Unreadable(), raising=False)
        assert knn._stock_scheduler(owner) is r10_scheduler(owner) is False
    assert knn._stock_scheduler(owner) is r10_scheduler(owner) is expected


def install_scheduler_fixture(owner, monkeypatch):
    """Install inspectable methods with Joblib globals on a test-owned class."""
    def unexpected_call(self):
        raise AssertionError("Qualification called a scheduling method")

    methods = tuple(FunctionType(unexpected_call.__code__, vars(knn.backends), name)
                    for name in knn._SCHEDULING_HOOKS)
    for name, method in zip(knn._SCHEDULING_HOOKS, methods):
        setattr(owner, name, method)
    monkeypatch.setattr(knn, "_BUILTINS", (owner,))
    monkeypatch.setattr(knn, "_STOCK_SCHEDULING", {owner: methods})


def test_missing_and_restored_inherited_hook(monkeypatch):
    class Parent:
        pass

    class Owner(Parent, metaclass=ABCMeta):
        pass

    install_scheduler_fixture(Owner, monkeypatch)
    original = vars(Owner)["submit"]
    assert knn._stock_scheduler(Owner) is r10_scheduler(Owner) is True
    del Owner.submit
    assert knn._stock_scheduler(Owner) is r10_scheduler(Owner) is False
    Parent.submit = original
    assert knn._stock_scheduler(Owner) is r10_scheduler(Owner) is True


def test_shadowed_metaclass_dictionary_is_qualified_statically(monkeypatch):
    reads = []

    class Shadowed(ABCMeta):
        @property
        def __dict__(self):
            reads.append(self)
            return type.__dict__["__dict__"].__get__(self)

    owner = Shadowed("Provider", (), {})
    install_scheduler_fixture(owner, monkeypatch)
    # ABCMeta can read the class dictionary while constructing the provider.
    # Only accesses during the subsequent scheduler checks matter here.
    reads.clear()
    assert knn._stock_scheduler(owner) is r10_scheduler(owner) is False
    assert reads == []


def test_metaclass_hook_uses_original_static_precedence(monkeypatch):
    class Owner(metaclass=ABCMeta):
        pass

    install_scheduler_fixture(Owner, monkeypatch)
    with monkeypatch.context() as edit:
        edit.setattr(ABCMeta, "configure", DataDescriptor(), raising=False)
        assert knn._stock_scheduler(Owner) is r10_scheduler(Owner) is True


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Scheduling preflight applies to global warnings")
def test_inherited_default_rechecks_registered_factory(monkeypatch):
    head = KNeighborsClassifier(n_jobs=None)
    head._fit_method = "kd_tree"
    knn.check_knn_query(head)

    def factory(*args, **kwargs):
        raise AssertionError("Qualification called an application factory")

    with monkeypatch.context() as edit:
        edit.setitem(knn.parallel.BACKENDS, knn.parallel.DEFAULT_BACKEND, factory)
        with pytest.raises(knn.ConcurrentOperationError, match="n_jobs=1"):
            knn.check_knn_query(head)
        head.set_params(n_jobs=1)
        knn.check_knn_query(head)
    head.set_params(n_jobs=None)
    knn.check_knn_query(head)


def test_stored_fields_respect_descriptor_precedence():
    class Head(KNeighborsClassifier):
        nondata = Unreadable()
        data = DataDescriptor()
        __slots__ = ("slotted",)

    head = Head()
    marker = object()
    vars(head).update(ordinary=marker, nondata=marker, data=marker, slotted=None)
    head.slotted = marker
    assert knn._stored(head, "ordinary") is marker
    assert knn._stored(head, "nondata") is marker
    assert knn._stored(head, "data") is knn._UNKNOWN
    assert knn._stored(head, "slotted") is marker
    assert knn._stored(head, "absent") is knn._MISSING


def test_direct_and_nested_terminal_input_and_cycle():
    query = object()
    head = KNeighborsClassifier()
    assert knn._terminal_input(head, query) == (head, query)
    inner = Pipeline([("head", head)])
    outer = Pipeline([("nested", inner)])
    assert knn._terminal_input(outer, query) == (head, knn._UNKNOWN)
    inner.steps[-1] = ("cycle", outer)
    assert knn._terminal_input(outer, query) == (knn._UNKNOWN, knn._UNKNOWN)


def test_count_preserves_inherited_and_explicit_job_widths():
    class Opaque:
        def __int__(self):
            raise AssertionError("Qualification converted a custom job count")

    assert knn._count(None) is None
    assert knn._count(True) == 1
    assert knn._count(0) == 0
    assert knn._count(np.int32(-2)) == -2
    assert knn._count(Opaque()) is knn._UNKNOWN
