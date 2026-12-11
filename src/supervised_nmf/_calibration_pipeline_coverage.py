"""Warning coverage carried by training coordinates in fitted sklearn pipelines."""

from functools import wraps
from inspect import getattr_static
from types import FunctionType, GetSetDescriptorType
from weakref import WeakSet

import numpy as np

from ._projection_coverage import _projection_warning_coverage


_TRANSFORM_RECEIPT = "fit_transform_projection_worker_warning_coverage_"
_CUSTOM_RECEIPT = "_snmf_custom_fit_transform_warning_coverage_"
_OBSERVED_METHODS = WeakSet()
_MRO = type.__dict__["__mro__"]
_NAMESPACE = type.__dict__["__dict__"]
_MISSING = object()


class _InheritedReceipt(str):
    """Distinguish a package receipt from a subclass's own instance attribute."""


def _inherits_method(step, owner, name):
    return getattr_static(step, name, None) is getattr_static(owner, name)


def _inherited_receipt_state(step, owner, field):
    kind = type(step)
    if (getattr_static(kind, field, _MISSING) is not _MISSING
            or getattr_static(kind, "__getattribute__") is not object.__getattribute__
            or getattr_static(kind, "__delattr__") is not object.__delattr__
            or getattr_static(kind, "__setattr__") is not getattr_static(owner, "__setattr__")
            or type(getattr_static(kind, "__dict__", None)) is not GetSetDescriptorType):
        return None
    state = object.__getattribute__(step, "__dict__")
    if type(state) is not dict:
        return None
    entry = state.get(field, _MISSING)
    return state if entry is _MISSING or type(entry) is _InheritedReceipt else None


def record_training_transform(owner, method, *, spa_transformer=False, custom=False):
    """Attach the receipt to the transformer sklearn caches with its coordinates."""
    @wraps(method)
    def recorded(self, *args, **kwargs):
        inherited = type(self) is not owner
        custom_path = inherited and (custom or not _inherits_method(self, owner, "fit_transform"))
        field = _CUSTOM_RECEIPT if custom_path else _TRANSFORM_RECEIPT
        state = _inherited_receipt_state(self, owner, field) if inherited else vars(self)
        if state is None:
            return method(self, *args, **kwargs)
        state.pop(field, None)
        try:
            with _projection_warning_coverage() as receipt:
                result = method(self, *args, **kwargs)
        except BaseException:
            # A callback can finish another transform on this same object
            # before the enclosing operation fails to return its coordinates.
            if not inherited or type(state.get(field)) is _InheritedReceipt:
                state.pop(field, None)
            raise
        record_output = custom or spa_transformer or receipt.state != "no_handoff_observed" or "training_projection_worker_warning_coverage_" in state
        if inherited and not record_output:
            from .decomposition import FeatureSPA
            record_output = type(state.get("decomposition_")) is FeatureSPA
        if record_output:
            value = receipt.state
            if custom_path and not receipt.incomplete:
                entry = getattr_static(self, "fit_transform", None)
                if not custom or entry is not recorded:
                    # A later method replacement or a sibling mixin can delegate
                    # to the package after/before running its own unobserved work.
                    value = "unknown"
            if not inherited:
                state[field] = value
            elif _inherited_receipt_state(self, owner, field) is state:
                state[field] = _InheritedReceipt(value)
        return result

    return recorded


def declared_training_transform(cls):
    # Class namespaces can have an application-defined metaclass accessor
    # or a non-string key whose equality callback would run in a dict lookup.
    for name, value in _NAMESPACE.__get__(cls).items():
        if type(name) is str and name == "fit_transform":
            return value
    return None


def observe_subclass_training_transform(cls, owner, original, *, spa_transformer=False):
    # sklearn may decorate a newly declared instance method to wrap its output.
    # Observe the returned container as well. Leave application descriptors,
    # metaclass assignment hooks and unrelated method replacements alone.
    if type(original) is not FunctionType or type(cls) is not type(owner):
        return
    method = declared_training_transform(cls)
    if (type(method) is not FunctionType or method in _OBSERVED_METHODS
            or method is not original and vars(method).get("__wrapped__") is not original):
        return
    observed = record_training_transform(owner, method, spa_transformer=spa_transformer, custom=True)
    cls.fit_transform = observed
    _OBSERVED_METHODS.add(observed)


def _plain_sequence(value):
    return type(value) is list or type(value) is tuple


def _members(value, width):
    if _plain_sequence(value):
        for item in value:
            if _plain_sequence(item) and len(item) == width:
                yield item


def _fitted_composite_type(step, owners):
    # For subclasses, follow an inherited sklearn fit path. Ignore unrelated
    # classes and custom composite fitting implementations. Predictions can
    # still use a custom route; the receipt describes stored components.
    kind = type(step)
    for base in _MRO.__get__(kind):
        if not any(base is owner for owner in owners):
            continue
        if kind is base:
            return base
        for name in ("fit", "fit_transform", "_fit", "_iter", "_parallel_func",
                     "_call_func_on_transformers", "_update_transformer_list", "_update_fitted_transformers"):
            if getattr_static(step, name, _MISSING) is not getattr_static(base, name, _MISSING):
                return None
        return base
    return None


def supports_fitted_pipeline_coverage(estimator):
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.pipeline import Pipeline

    return _fitted_composite_type(estimator, (Pipeline, GridSearchCV, RandomizedSearchCV)) is not None


def fitted_pipeline_coverage(estimator, nmf_training_coverage, *, prefixes_only=False):
    """Read fitted representation receipts without calling a transformer or consulting its cache."""
    # The two package classes use the producer above when they are defined.
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.pipeline import FeatureUnion, Pipeline

    from .classifier import NMFClassifier
    from .decomposition import FeatureSPA

    states = set()
    seen = set()
    pending = [(estimator, False)]
    while pending:
        step, transformed = pending.pop()
        key = id(step), transformed
        if key in seen:
            continue
        seen.add(key)
        kind = type(step)
        composite = _fitted_composite_type(step, (Pipeline, GridSearchCV, RandomizedSearchCV,
                                                  FeatureUnion, ColumnTransformer))
        if composite is Pipeline:
            steps = getattr_static(step, "steps", None)
            if _plain_sequence(steps) and steps:
                pending.extend((child, True) for _, child in _members(steps[:-1], 2))
                pending.extend((child, transformed) for _, child in _members(steps[-1:], 2))
        elif composite is GridSearchCV or composite is RandomizedSearchCV:
            pending.append((getattr_static(step, "best_estimator_", None), transformed))
        elif transformed and composite is FeatureUnion:
            children = getattr_static(step, "transformer_list", None)
            pending.extend((child, True) for _, child in _members(children, 2))
        elif transformed and composite is ColumnTransformer:
            # sklearn retains the original, possibly pre-fitted transformer
            # for an empty selection. Its history did not produce these rows.
            indices = getattr_static(step, "_transformer_to_input_indices", None)
            children = getattr_static(step, "transformers_", None)
            if type(indices) is dict:
                by_id = {id(name): columns for name, columns in indices.items()}
                by_text = {str(name): columns for name, columns in indices.items()
                           if type(name) is str or type(name) is np.str_}
                for name, child, _ in _members(children, 3):
                    selected = by_id.get(id(name))
                    if selected is None and (type(name) is str or type(name) is np.str_):
                        selected = by_text.get(str(name))
                    if _plain_sequence(selected) and selected:
                        pending.append((child, True))
        elif transformed or not prefixes_only:
            # Outsider steps may expose a callable or raising __class__
            # property. Inspect the real MRO without touching the instance.
            bases = _MRO.__get__(kind)
            is_nmf = any(base is NMFClassifier for base in bases)
            stored = nmf_training_coverage(step) if is_nmf else None
            if stored is not None:
                states.add(stored)
            is_spa = any(base is FeatureSPA for base in bases)
            if transformed and (is_spa or is_nmf):
                owner = FeatureSPA if is_spa else NMFClassifier
                custom_receipt = getattr_static(step, _CUSTOM_RECEIPT, None) if kind is not owner else None
                if (type(custom_receipt) is _InheritedReceipt
                        and custom_receipt in ("no_handoff_observed", "worker_observed", "incomplete", "unknown")
                        and getattr_static(kind, _CUSTOM_RECEIPT, _MISSING) is _MISSING):
                    states.add(str(custom_receipt))
                    continue
                receipt = getattr_static(step, _TRANSFORM_RECEIPT, None)
                receipt_type = str if kind is owner else _InheritedReceipt
                if (type(receipt) is receipt_type and receipt in ("no_handoff_observed", "worker_observed", "incomplete")
                        and getattr_static(kind, _TRANSFORM_RECEIPT, _MISSING) is _MISSING):
                    states.add(str(receipt))
                elif (stored is not None or is_spa
                        or is_nmf and type(getattr_static(step, "decomposition_", None)) is FeatureSPA
                        and getattr_static(step, "classifier_", None) is not None):
                    # A fitted SPA stage supplied these rows. An older custom
                    # method may have returned projected or anchor coordinates.
                    # Before 0.5.0 an NMF head could use anchor
                    # coordinates while its inherited fit_transform projected
                    # the same training rows for the downstream estimator.
                    states.add("unknown")
    for state in ("incomplete", "unknown", "worker_observed", "no_handoff_observed"):
        if state in states:
            return state
    return None
