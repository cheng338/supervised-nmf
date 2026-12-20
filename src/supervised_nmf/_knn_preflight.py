"""Inspect effective sklearn wrapper choices before calibration or evaluation.

Follow replacements along each recipient's path. Avoid constructing a Cartesian
product of unrelated choices, sampling distributions or running column selectors.
"""

import numpy as np

# Distinguish an unresolved replacement from an explicit None (e.g. a
# disabled pipeline step). Only its effective recipients are uncertain.
_OPAQUE = object()
# Internal key tracking which inner grid supplied a set_params layer.
_GRID_SOURCE = object()


def _any_checked(branches):
    """A definite checked branch wins even when another branch is unresolved."""
    result = False
    for status in branches:
        if status is True:
            return True
        if status is None:
            result = None
    return result


def _policy(value):
    if value is _OPAQUE:
        return None
    if type(value) is np.str_:
        value = str.__str__(value)
    if type(value) is str:
        return value == "checked"
    # Do not dispatch an arbitrary equality method during preflight.
    return False if value is None else None


def _sequence(value):
    # sklearn accepts named pairs and list subclasses. Read their
    # underlying storage without dispatching user sequence methods.
    if type(value) is list or type(value) is tuple:
        return value
    if issubclass(type(value), tuple):
        return tuple.__getitem__(value, slice(None))
    if issubclass(type(value), list):
        return list.__getitem__(value, slice(None))
    return None


def _grid_sequence(value):
    # ParameterGrid iterates axes and ParameterSampler can index them.
    # A subclass may supply choices that differ from its stored elements.
    from inspect import getattr_static

    kind = type(value)
    if kind is list or kind is tuple:
        return value
    for base in (list, tuple):
        if issubclass(kind, base):
            if all(getattr_static(kind, op) is getattr_static(base, op)
                   for op in ("__iter__", "__getitem__", "__len__")):
                return _sequence(value)
    return None


def _grid_mapping(value):
    # A custom view can supply different options to the search.
    from collections import OrderedDict
    from inspect import getattr_static

    kind = type(value)
    if kind is dict:
        return True
    base = OrderedDict if issubclass(kind, OrderedDict) else dict
    return issubclass(kind, base) and all(
        getattr_static(value, op) is getattr_static(base, op)
        for op in ("items", "keys", "values", "__iter__", "__getitem__", "__len__", "__getattribute__"))


def _step_items(step):
    # Read plain name/estimator pairs and column triples. Keep subclasses
    # opaque and never consume a custom iterator.
    if type(step) is np.ndarray and step.shape in ((2,), (3,)) and step.dtype.kind in "OUT":
        return tuple(step)
    return _grid_sequence(step)


def _custom_steps(steps):
    if steps is None:
        return False
    items = _grid_sequence(steps)
    if items is None:
        return True
    return any(_step_items(item) is None for item in items)


def _empty_columns(columns):
    if type(columns) is np.ndarray:
        return columns.size == 0 or (columns.dtype.kind == "b" and not columns.any())
    items = _grid_sequence(columns)
    return items is not None and all(item is False for item in items)


def _pairs(steps, *, columns=False, indices=None):
    # ColumnTransformer retains unfitted templates for empty selections.
    # After fit, resolved indices also cover callable column selectors.
    resolved = {}
    if columns and type(indices) is dict:
        resolved = {str.__str__(key): value for key, value in indices.items()
                    if issubclass(type(key), str)}
    for item in _sequence(steps) or ():
        pair = _step_items(item)
        if pair is None or len(pair) < 2:
            continue
        key, child = pair[:2]
        if columns and len(pair) >= 3:
            selected = pair[2]
            if issubclass(type(key), str):
                selected = resolved.get(str.__str__(key), selected)
            if _empty_columns(selected):
                continue
        yield key, child


def _scalar(value):
    if issubclass(type(value), (np.integer, np.str_, np.bool_)):
        return np.generic.item(value)
    return value


def _select_columns(key, width, positions):
    # Return the positions in the order supplied to the child. Named
    # slices are inclusive. Unknown selectors never run during preflight.
    if type(key) is slice:
        start, stop, stride = map(_scalar, (key.start, key.stop, key.step))
        if type(start) is str or type(stop) is str:
            if stride is not None and (type(stride) is not int or stride != 1):
                return None
            if any(v is not None and (type(v) is not str or v not in positions)
                   for v in (start, stop)):
                return None
            if start is not None:
                start = positions[start]
            if stop is not None:
                stop = positions[stop] + 1
        if not all(v is None or type(v) is int for v in (start, stop, stride)) or stride == 0:
            return None
        if width is None:
            return None
        return range(*slice(start, stop, stride).indices(width))
    if type(key) is np.ndarray and key.ndim == 1 and key.dtype.kind in "biuUO":
        key = key.tolist()
    items = _grid_sequence(key)
    if items is None:
        # A scalar passes a one-dimensional column, not a subtable.
        items = (key,)
    values = tuple(map(_scalar, items))
    if all(type(x) is bool for x in values):
        if width is not None and len(values) != width:
            return None
        return [i for i, take in enumerate(values) if take]
    if all(type(x) is int for x in values):
        if width is None:
            return values
        if all(-width <= x < width for x in values):
            return [x % width for x in values]
    if all(type(x) is str and x in positions for x in values):
        return [positions[x] for x in values]
    return None


def _column_inputs(steps, schema, remainder):
    # Bagging validates arrays and drops names. Keep its reachable
    # widths together until a selector actually needs their positions.
    if type(schema) is frozenset:
        for width in schema:
            yield from _column_inputs(steps, (width, None), remainder)
        return
    width, names = schema if schema is not None else (None, None)
    positions = {name: i for i, name in enumerate(names)} if names is not None else {}

    def subset(indices):
        if indices is None:
            return None
        subnames = tuple(names[i] for i in indices) if names is not None else None
        return len(indices), subnames

    unknown, complete = False, False
    covered = set()
    for item in _sequence(steps) or ():
        step = _step_items(item)
        if step is None or len(step) != 3:
            continue
        name, child, key = step
        if not issubclass(type(name), str):
            continue
        # ColumnTransformer invokes callable selectors before reading
        # their contents, including callable subclasses of list or tuple.
        if callable(key):
            yield name, child, None
            unknown = True
            continue
        if _empty_columns(key):
            continue
        if width is None:
            values = _grid_sequence(key)
            if values and all(type(v) is bool or type(v) is np.bool_ for v in values):
                width = len(values)
            if type(key) is np.ndarray and key.ndim == 1 and key.dtype.kind == "b":
                width = len(key)
            if type(key) is slice and key.stop is None:
                start, stride = _scalar(key.start), _scalar(key.step)
                if ((start is None or type(start) is int and start == 0)
                        and (stride is None or type(stride) is int and stride == 1)):
                    complete = True
        indices = _select_columns(key, width, positions)
        yield name, child, subset(indices)
        if not remainder or complete:
            continue
        if indices is None or width is None:
            unknown = True
        elif isinstance(indices, range) and len(indices) == width:
            complete = True
        else:
            covered.update(indices)
    if remainder and not complete and (width is None or len(covered) < width):
        if width is None or unknown:
            yield None, None, None
        else:
            yield None, None, subset([i for i in range(width) if i not in covered])


def _input_width(X, feature_names):
    if feature_names is not None:
        return len(feature_names)
    if type(X) is np.ndarray or type(X) is np.memmap:
        return X.shape[1] if X.ndim == 2 else None
    # Comparison preflight also sees raw positional tables and lists.
    from sys import modules

    for module, cls in (("pandas", "DataFrame"), ("polars", "DataFrame"), ("pyarrow", "Table")):
        table = modules.get(module)
        if table is not None and type(X) is vars(table).get(cls):
            return X.shape[1]
    if type(X) is memoryview and X.ndim == 2:
        return X.shape[1]
    # Read the first row without converting a potentially stateful
    # array-like input. Normal input validation still checks every row.
    if (type(X) is list or type(X) is tuple) and X:
        row = X[0]
        if type(row) is np.ndarray or type(row) is np.memmap or type(row) is memoryview:
            return row.shape[0] if row.ndim == 1 else None
        if type(row) is range:
            return len(row)
        values = _grid_sequence(row)
        if values is not None:
            return len(values)
    return None


def _disabled(value):
    # ParameterGrid can yield a NumPy string from an array of choices.
    value = _scalar(value)
    return value is None or (type(value) is str and value == "passthrough")


def _resolve(key, default, layers):
    # Each dictionary represents one set_params call. A replacement
    # discards earlier overrides but retains those in the same call.
    for i in range(len(layers) - 1, -1, -1):
        if key in layers[i]:
            return layers[i][key], layers[i:]
    return (default,), layers


def _recipient(key, default, layers):
    choices, active = _resolve(key, default, layers)
    prefix = str.__str__(key) + "__"
    nested = tuple(
        {str.__str__(name)[len(prefix):]: value for name, value in params.items()
         if issubclass(type(name), str) and str.startswith(name, prefix)}
        for params in active
    )
    for source, child in zip(active, nested):
        if _OPAQUE in source:
            child[_OPAQUE] = ()
        if _GRID_SOURCE in source:
            child[_GRID_SOURCE] = source[_GRID_SOURCE]
    return choices, nested


def _imputation_enabled(state, layers):
    """Can a pending IterativeImputer fit its per-column estimator?"""
    iterations, active = _resolve("max_iter", state.get("max_iter"), layers)
    # A sampled resource name may replace a fixed zero. A later explicit
    # max_iter masks assignments from earlier layers.
    uncertain = any(_OPAQUE in layer for layer in active)
    for choice in iterations:
        count = _scalar(choice)
        if count is _OPAQUE or count is None:
            uncertain = True
        elif type(count) is not int or count != 0:
            return True
    return None if uncertain else False


def _estimator_schema(model, state, layers, schema):
    # Some meta-estimators split rows but leave the raw columns alone.
    # Others first validate an array or sample a known number of columns.
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
    from sklearn.semi_supervised import SelfTrainingClassifier
    from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
    from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier

    kind = type(model)
    if (kind is FixedThresholdClassifier or kind is TunedThresholdClassifierCV
            or kind is CalibratedClassifierCV or kind is OneVsRestClassifier):
        return schema
    widths = schema if type(schema) is frozenset else (schema[0] if schema is not None else None,)
    if (kind is OneVsOneClassifier or kind is OutputCodeClassifier
            or kind is SelfTrainingClassifier or kind is GradientBoostingClassifier):
        return schema if type(schema) is frozenset else (widths[0], None)
    if kind is BaggingClassifier:
        if any(_OPAQUE in layer for layer in layers):
            return None
        sizes, _ = _resolve("max_features", state.get("max_features"), layers)
        columns = set()
        for value in sizes:
            size = _scalar(value)
            if type(size) is int and size >= 1:
                # An absolute count replaces all upstream widths.
                columns.add(size)
            elif (type(size) is float or type(size) is np.float64) and 0 < size <= 1:
                if None in widths:
                    return None
                columns.update(max(1, int(size * width)) for width in widths)
            else:
                return None
        return frozenset(columns)
    return None


def _distribution(value):
    # ParameterSampler checks rvs before treating a value as a
    # sequence. Inspect the declaration without calling descriptors.
    if type(value) in (list, tuple, range, np.ndarray):
        return False
    from inspect import getattr_static

    kind = type(value)
    if getattr_static(kind, "__getattr__", _OPAQUE) is not _OPAQUE:
        return None
    lookup = getattr_static(kind, "__getattribute__")
    if not any(lookup is known for known in (
            object.__getattribute__, list.__getattribute__, tuple.__getattribute__,
            np.ndarray.__getattribute__)):
        return None
    method = getattr_static(value, "rvs", _OPAQUE)
    if method is _OPAQUE:
        return False
    # A descriptor such as sklearn's available_if may raise
    # AttributeError on this instance. Never resolve it here.
    from types import FunctionType

    if type(method) not in (FunctionType, staticmethod, classmethod) and (
            getattr_static(type(method), "__get__", _OPAQUE) is not _OPAQUE):
        return None
    return True


def _halving_resources(state, layers, grids):
    # A non-sample halving resource overrides the template at every
    # iteration. Mirror sklearn's schedule for ordinary finite grids.
    from itertools import product
    from math import floor, isfinite, log, prod

    # Each schedule groups the resource values reachable under one
    # sampling mode. Keep the two modes separate for conditional samplers.
    unknown = ((None,),)
    count = 0
    replacement = uncertain = unknown_size = False
    for grid in grids:
        if not _grid_mapping(grid):
            return unknown
        sizes = []
        for choices in dict.values(grid):
            sampled = "n_candidates" in state and _distribution(choices)
            if sampled is None:
                uncertain = True
            if sampled:
                # Sampling with replacement in any grid fixes the
                # number of draws for the entire search.
                replacement = True
            elif type(choices) in (list, tuple, range, np.ndarray):
                sizes.append(len(choices))
            elif issubclass(type(choices), (list, tuple)):
                from inspect import getattr_static

                length = getattr_static(type(choices), "__len__")
                if length is list.__len__ or length is tuple.__len__:
                    sizes.append(length(choices))
                else:
                    unknown_size = True
            else:
                unknown_size = True
        count += prod(sizes)
    if unknown_size and not replacement:
        return unknown
    # When a list might also be a sampler, cover both possible draw
    # counts. A definite distribution fixes replacement for all grids.
    modes = (False, True) if uncertain and not replacement else (replacement,)

    def integral(value):
        return type(value) is int or (
            issubclass(type(value), np.integer) and type(value) is value.dtype.type
        )

    def schedule(low, high, factor, aggressive, sampled, replace):
        # Keep all numeric operands in their declared types. With a
        # float32 factor, even converting an int64 minimum to a Python
        # integer can change the last feature included by sklearn.
        if not integral(high) or high < 1:
            return None
        # Even equal bounds go through factor ** 0 * low. NumPy can
        # round the product below the bound before integer conversion.
        if (not (integral(factor) or type(factor) is float or
                 issubclass(type(factor), np.floating) and type(factor) is factor.dtype.type)
                or not isfinite(factor) or factor <= 0 or factor == 1 or type(aggressive) is not bool):
            return None
        exhaust = type(low) is str and low == "exhaust"
        if exhaust or type(low) is str and low == "smallest":
            low = 1
        if not integral(low) or not 1 <= low <= high:
            return None
        candidates = count
        if "n_candidates" in state:
            if type(sampled) is str and sampled == "exhaust":
                sampled = high // low
            if not integral(sampled):
                return None
            candidates = sampled if replace else min(count, sampled)
        if candidates < 1:
            return None
        required = 1 + floor(log(candidates, factor))
        if exhaust:
            low = max(low, high // factor ** (required - 1))
        possible = 1 + floor(log(high // low, factor))
        start = max(0, possible - required) if aggressive else 0
        # With aggressive elimination sklearn clamps each power
        # to zero, even if a factor below one gives possible <= 0.
        stop = max(1, possible) if aggressive and required > 0 else min(possible, required)
        if stop <= start or stop - start > 4096:
            return None
        return (min(int(factor ** i * low), high) for i in range(start, stop))

    # Enumerate only settings that determine the halving schedule.
    # The estimator's other grid axes enter through their lengths.
    keys = ("min_resources", "max_resources", "factor", "aggressive_elimination", "n_candidates")
    choices = []
    for key in keys:
        values, active = _resolve(key, state.get(key), layers)
        # A sampled outer resource name can change this schedule. Carry
        # uncertainty into the computed counts, even when the inner
        # search replaces the estimator receiving those counts.
        if any(_OPAQUE in layer for layer in active):
            return unknown
        choices.append(values)
    if prod(map(len, choices)) * len(modes) > 4096:
        return unknown
    # A resource can itself feed another halving schedule. Numerically
    # equal Python and NumPy integers can promote differently there.
    widths = {mode: {} for mode in modes}
    for values in product(*choices, modes):
        steps = schedule(*(_scalar(v) if type(v) in (np.str_, np.bool_) else v for v in values))
        if steps is None:
            return unknown
        schedule_widths = widths[values[-1]]
        for step in steps:
            schedule_widths[type(step), step] = step
    if len(modes) == 2 and widths[False].keys() == widths[True].keys():
        del widths[True]
    return tuple(tuple(group.values()) for group in widths.values())


def _search_targets(state, layers):
    targets, overrides = _recipient("estimator", state.get("estimator"), layers)
    key = "param_grid" if "param_grid" in state else "param_distributions"
    spaces, _ = _resolve(key, state.get(key, ()), layers)
    # A checked recipient in any branch disqualifies a wrapper. Follow
    # choices along that path only. Unrelated sibling settings cannot
    # change it, even when a randomized search samples just one point.
    for space in spaces:
        if space is _OPAQUE:
            yield _OPAQUE, ((),)
            continue
        grids = [space] if issubclass(type(space), dict) else _grid_sequence(space)
        if grids is None:
            yield _OPAQUE, ((),)
            continue
        grids = grids or ({},)
        resources, _ = _resolve("resource", state.get("resource"), layers)
        schedules = {}
        for resource in resources:
            name = _scalar(resource)
            if name is _OPAQUE:
                # A resource can change a nested bagging count or enable
                # imputation. Pass that uncertainty to the recipient.
                schedules[_OPAQUE] = ((),)
            elif type(name) is str and name != "n_samples":
                # An outer halving search can set a resource of
                # another search, including its own schedule inputs.
                schedules[name] = _halving_resources(state, layers, grids)
            else:
                schedules[None] = ((),)
        for grid in grids:
            if not _grid_mapping(grid):
                yield _OPAQUE, ((),)
                continue
            layer = {_GRID_SOURCE: id(grid)}
            for name, values in dict.items(grid):
                if (issubclass(type(name), str) and key == "param_distributions"
                        and _distribution(values) is not False):
                    layer[name] = (_OPAQUE,)
                    continue
                if type(values) is np.ndarray and values.ndim == 1:
                    # ParameterGrid indexes the original array. Converting
                    # to Python scalars can change a wrapper's validation.
                    values = tuple(values)
                options = values if type(values) is range else _grid_sequence(values)
                if issubclass(type(name), str):
                    layer[name] = (_OPAQUE,) if options is None else options
            for name, alternatives in schedules.items():
                branches = tuple((*overrides, layer if name is None else {**layer, name: widths})
                                 for widths in alternatives)
                for target in targets:
                    yield target, branches


def _fitted_children(state):
    # Consult trained recipients only. A template may since have changed.
    for name in ("best_estimator_", "estimator_", "final_estimator_", "init_",
                 "estimators_", "calibrated_classifiers_", "transformers_"):
        # Bagging and boosting keep the training template in estimator_.
        # Prediction uses the fitted ensemble members.
        if name == "estimator_" and "estimators_" in state:
            continue
        value = state.get(name)
        if value is None:
            continue
        if name == "transformers_":
            indices = state.get("_transformer_to_input_indices")
            for _, child in _pairs(value, columns=True, indices=indices):
                yield child
            continue
        members = _sequence(value)
        for member in [value] if members is None else members:
            if name == "calibrated_classifiers_":
                member = vars(member).get("estimator")
            yield member


def _column_branches(state, layers, schema, checked_child):
    collections, active = _resolve("transformers", state.get("transformers"), layers)
    # sklearn applies named overrides to the previous children when
    # replacing this collection in the same set_params call.
    if active and "transformers" in active[0]:
        active = active[1:]
    rest = state.get("remainder")
    choices, _ = _resolve("remainder", rest, layers)
    inspect_rest = any(type(v) is not str and type(v) is not np.str_ for v in choices)
    for steps in collections:
        if steps is _OPAQUE or _custom_steps(steps):
            yield None
            continue
        for name, child, selected in _column_inputs(steps, schema, inspect_rest):
            if name is None:
                status = checked_child("remainder", rest, layers, selected)
            else:
                status = checked_child(name, child, active, selected)
            # An unresolved selector or input width may leave a checked
            # transformer unused. It cannot make a stock child checked.
            yield None if selected is None and status is True else status


def _wrapper_branches(key, model, state, layers, schema, checked_child):
    # A tuple-based composition can also carry attributes named after its
    # steps. Cloning and fitting use the collection only.
    collections, active = _resolve(key, state.get(key, ()), layers)
    for steps in collections:
        if steps is _OPAQUE or _custom_steps(steps):
            yield None
            continue
        child_schema = schema
        for name, obj in _pairs(steps):
            if not issubclass(type(name), str):
                continue
            applied = active
            if issubclass(type(steps), tuple):
                # sklearn replaces individual children only in a list.
                # With a tuple, the new attribute and its same-call
                # overrides leave the stored child alone.
                applied = tuple(layer for layer in active if name not in layer)
            yield checked_child(name, obj, applied, child_schema)
            if key == "steps" and child_schema is not None:
                choices, _ = _resolve(name, obj, applied)
                if not all(_disabled(v) for v in choices):
                    child_schema = None
    if key == "estimators":
        for name in ("estimator", "init"):
            if name in state:
                yield checked_child(name, state[name], layers, _estimator_schema(model, state, layers, schema))
        # A stacking head receives new columns from its fitted members.
        if "final_estimator" in state:
            yield checked_child("final_estimator", state["final_estimator"], layers)


def _nested_checked(estimator, candidates, *, fitted=False, X=None, feature_names=None,
                    observe_fits=False):
    """Return True for a reachable checked branch, False for none, None if uncertain."""
    from .classifier import NMFClassifier
    from sklearn.base import MetaEstimatorMixin
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.frozen import FrozenEstimator
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.model_selection._search import BaseSearchCV

    # Inspect already loaded experimental imputers without enabling an
    # experimental sklearn API on behalf of a caller.
    from sys import modules

    iterative = modules.get("sklearn.impute._iterative")
    imputer = vars(iterative).get("IterativeImputer") if iterative is not None else None

    def visit(model, layers, parents, *, fitted=False, schema=None, warn=False):
        if model is _OPAQUE:
            return None
        mro = type.__dict__["__mro__"].__get__(type(model))

        def is_a(cls):
            return any(base is cls for base in mro)

        if is_a(NMFClassifier):
            if fitted:
                state = vars(model)
                # A conditional selector may send the child to another
                # process. Ignore unused templates and non-KNN heads.
                if (observe_fits and state.get("knn_policy") is None
                        and state.get("knn_normalization_") is not None
                        and state.get("knn_policy_") == "stock"):
                    from ._knn_policy import _warn_transition
                    _warn_transition()
                return _policy(state.get("knn_policy_"))
            policies, _ = _resolve("knn_policy", vars(model).get("knn_policy"), layers)
            classifiers, _ = _resolve("classifier", vars(model).get("classifier"), layers)

            def checked(policy):
                if policy is None or (type(policy) in (str, np.str_) and str.__str__(policy) == "auto"):
                    status = _any_checked(
                        str.__str__(name) == "knn" if type(name) in (str, np.str_) else None
                        for name in classifiers)
                    if policy is None:
                        if status and warn:
                            from ._knn_policy import _warn_transition
                            _warn_transition()
                        return False
                    return status
                return _policy(policy)

            return _any_checked(checked(policy) for policy in policies)
        if not any(is_a(cls) for cls in (Pipeline, MetaEstimatorMixin, FeatureUnion,
                                          ColumnTransformer, FrozenEstimator, imputer,
                                          TransformedTargetRegressor)):
            return False
        # A parameter replacement can use the enclosing template itself.
        # Its clone sees a different set of overrides. Only stop when the
        # same template, source grids and paths recur. Never inspect or
        # compare arbitrary parameter values.
        paths = frozenset((layer.get(_GRID_SOURCE), str.__str__(name))
                          for layer in layers for name in layer if issubclass(type(name), str))
        node = (id(model), fitted, paths)
        if node in parents:
            return None
        parents = parents | {node}
        state = vars(model)
        if is_a(TransformedTargetRegressor):
            # StackingClassifier also accepts regressors. The target
            # transformer sees a single column. The regressor gets X.
            if fitted:
                return _any_checked(visit(state.get(field), (), parents, fitted=True)
                                    for field in ("regressor_", "transformer_"))

            def target_branches():
                for name, columns in (("regressor", schema), ("transformer", (1, None))):
                    targets, nested = _recipient(name, state.get(name), layers)
                    for target in targets:
                        yield visit(target, nested, parents, schema=columns, warn=warn)

            return _any_checked(target_branches())
        if is_a(imputer):
            if fitted:
                # Only fitted per-column estimators participate in transform.
                return _any_checked(visit(item.estimator, (), parents, fitted=True)
                                    for item in state.get("imputation_sequence_", ()))
            enabled = _imputation_enabled(state, layers)
            if enabled is False:
                return False
            widths = schema if type(schema) is frozenset else (schema[0] if schema is not None else None,)
            if all(width == 1 for width in widths):
                return False
            targets, nested = _recipient("estimator", state.get("estimator"), layers)
            status = _any_checked(visit(target, nested, parents) for target in targets)
            if status and (enabled is None or None in widths):
                return None
            return status
        if is_a(FrozenEstimator):
            if observe_fits:
                # A frozen child was not trained here. Validate its fitted
                # policy without announcing a new fit or old search draws.
                return _nested_checked(model, None, fitted=True)
            # FrozenEstimator delegates to the fitted child even on refit.
            targets, _ = _resolve("estimator", state.get("estimator"), layers)
            return _any_checked(visit(target, (), parents, fitted=True) for target in targets)
        if fitted:
            if observe_fits and is_a(BaseSearchCV) and "param_distributions" in state:
                # Do not replay sampling, consume random state or dispatch
                # custom distributions. Include draws that lost the search.
                results = state.get("cv_results_")
                draws = results.get("params") if type(results) is dict else None
                if type(draws) is list:
                    for params in draws:
                        if type(params) is dict:
                            layer = {name: (value,) for name, value in params.items()}
                            visit(state.get("estimator"), (layer,), parents, warn=True)
            if is_a(FixedThresholdClassifier):
                child = state.get("estimator_", state.get("estimator"))
                return visit(child, (), parents, fitted=True)
            if is_a(Pipeline) or is_a(FeatureUnion):
                # Fitted children are already resolved. Ignore names and
                # pending constructor replacements.
                key = "steps" if is_a(Pipeline) else "transformer_list"
                if _custom_steps(state.get(key)):
                    return None
                children = (child for _, child in _pairs(state.get(key)))
            else:
                children = _fitted_children(state)
            return _any_checked(visit(child, (), parents, fitted=True) for child in children)

        # Successive halving also uses BaseSearchCV, without inheriting
        # from GridSearchCV or RandomizedSearchCV.
        if is_a(BaseSearchCV):
            def search_status(target, branches):
                # Conditional rvs availability can change the draw count.
                # A checked path must be possible in both schedules to
                # report it as confirmed without invoking the descriptor.
                statuses = (visit(target, overrides, parents, schema=schema,
                                  warn=warn and "param_grid" in state) for overrides in branches)
                first = next(statuses)
                return first if all(status is first for status in statuses) else None

            return _any_checked(search_status(target, branches)
                                for target, branches in _search_targets(state, layers))

        def checked_child(name, default, active, child_schema=None):
            # A process worker cannot deliver the caller's warning. Announce
            # declared steps before dispatch. Defer conditional selectors
            # until the child actually fits, without relaxing eligibility.
            choices, nested = _recipient(name, default, active)
            return _any_checked(visit(child, nested, parents, schema=child_schema,
                                      warn=warn and (not is_a(ColumnTransformer) or child_schema is not None))
                                for child in choices)

        if is_a(ColumnTransformer):
            return _any_checked(_column_branches(state, layers, schema, checked_child))
        if is_a(Pipeline):
            key = "steps"
        elif is_a(FeatureUnion):
            key = "transformer_list"
        else:
            key = "estimators"
        return _any_checked(_wrapper_branches(key, model, state, layers, schema, checked_child))

    schema = (_input_width(X, feature_names), feature_names)
    layers = ({name: (value,) for name, value in params.items()} for params in candidates or [{}])
    return _any_checked(visit(estimator, (layer,), set(), fitted=fitted, schema=schema, warn=True) for layer in layers)
