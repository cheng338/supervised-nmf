"""Checked, deterministic voting on dense stored binary64 coordinates."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy

import numpy as np
from sklearn import config_context, get_config
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from . import _neighbors as nb
from ._checked_math import vote
from ._concurrency import ConcurrentOperationError
from ._knn_policy import CheckedKNNError, check_prediction_scope, diagnostic_settings, in_checked_search
from . import _knn_execution as exe

_observer = ContextVar("checked_route_recorder", default=None)


@contextmanager
def record_routes():
    """Observe calls without adding mutable fitted state or persisting handles."""
    events = []
    token = _observer.set(events)
    try:
        yield events
    finally:
        _observer.reset(token)


def _head_and_scaler(model, *, direct=False):
    from inspect import getattr_static
    from sklearn.preprocessing import StandardScaler, _data
    from sklearn.utils import _set_output, _tags, validation
    outer = model.classifier_
    if model.knn_normalization_ == "none":
        return outer, None
    if (model.knn_normalization_ != "sd" or type(outer) is not Pipeline
            or not exe._plain_query_storage(outer) or type(outer.steps) is not list
            or len(outer.steps) != 2 or any(type(step) is not tuple or len(step) != 2
                                           for step in outer.steps)
            or [s[0] for s in outer.steps] != ["scale", "knn"]
            or any(name in vars(outer) for name in ("transform", "predict", "predict_proba"))):
        raise ValueError("Checked KNN requires the fitted SD pipeline.")
    scale = outer.steps[0][1]
    if (type(scale) is not StandardScaler or not exe._plain_query_storage(scale)
            or "__sklearn_tags__" in vars(scale) or "__sklearn_is_fitted__" in vars(scale)
            or not exe._stock_sd_hooks(scaler_only=direct)
            or scale.copy is not True or scale.with_mean is not False or scale.with_std is not True
            or not exe._plain_query_array(scale.scale_)
            or vars(scale).get("_sklearn_output_config") != {"transform": "default"}):
        raise ValueError("Checked KNN requires the original SD scaler.")
    # Scaler validation shares these functions with sklearn neighbor
    # dispatch. Check the aliases actually used even on a direct vote.
    helpers = ((_data.check_is_fitted, validation, "check_is_fitted"),
               (_data.validate_data, validation, "validate_data"),
               (validation.get_tags, _tags, "get_tags"),
               (validation._num_samples, validation, "_num_samples"))
    if not all(nb._capture_query_function(fn, module, name, [], [])
               for fn, module, name in helpers):
        raise ValueError("Unexpected SD validation helper.")
    # This policy calls only the original fitted scaler, never the
    # pipeline's slicing, prediction or metadata-routing machinery.
    wrapper = getattr_static(scale, "transform")
    if not exe._installed(wrapper, _set_output, "_wrap_method_output.<locals>.wrapped"):
        raise ValueError("Nonstandard SD transform.")
    try:
        target, method = (cell.cell_contents for cell in wrapper.__closure__)
    except (TypeError, ValueError) as exc:
        raise ValueError("Unexpected SD wrapper.") from exc
    if (target is not vars(wrapper).get("__wrapped__") or method != "transform"
            or not exe._installed(target, _data, "StandardScaler.transform")):
        raise ValueError("Unexpected SD transform.")
    return outer.steps[-1][1], scale


def _verify(model, *, direct=False):
    head, scale = _head_and_scaler(model, direct=direct)
    # Direct array votes do not invoke sklearn's distance dispatcher.
    # Keep its complete binding check before and after any diagnostic call.
    if (type(head) is not KNeighborsClassifier
            or not (nb._plain_distant_head(head) if direct else nb._native_distant_methods(head))
            or "_kneighbors_reduce_func" in vars(head)
            or not nb._native_knn_prediction_methods(head)
            or head._fit_method != "brute" or head.n_jobs != 1 or model.knn_n_jobs_ != 1
            or head.metric != "minkowski" or head.p != 2 or head.metric_params is not None
            or head.effective_metric_ != "euclidean" or head.effective_metric_params_ != {}
            or len(head.classes_) != 2 or not np.array_equal(model.classes_, head.classes_)):
        raise ValueError("Checked KNN requires a standard dense serial binary Euclidean head.")
    return head, scale


def checked_predict(model, coordinates, operation, *, k=None, fold_order=None):
    """Use one projection for all outputs, with an optional shared-grid k."""
    check_prediction_scope()
    try:
        return _predict(model, coordinates, operation, k, fold_order)
    except (ConcurrentOperationError, CheckedKNNError):
        raise
    except Exception as exc:
        # Keep diagnostic exceptions intact for direct callers. In searches
        # a failed decision must never be scored as an unsuccessful fit.
        if not in_checked_search():
            raise
        raise CheckedKNNError(f"Checked KNN prediction failed: {exc}") from exc


def _predict(model, coordinates, operation, k, fold_order):
    try:
        direct = type(coordinates) is np.ndarray
        head, scale = _verify(model, direct=direct)
    except Exception as exc:
        raise CheckedKNNError(f"Could not verify the checked KNN head: {exc}") from exc
    scores_only = operation == "predict_proba"
    thresholded = not scores_only and model.decision_threshold_ is not None
    if thresholded and operation == "predict":
        operation = "predict_proba"
    fitted_head = head
    if k is not None and k != head.n_neighbors:
        # Diagnostics must use this candidate's actual neighborhood size.
        head = copy(head)
        head.n_neighbors = k
    original = model.classifier_
    z = coordinates if scale is None else scale.transform(coordinates)
    exe.check_knn_query(head, z)
    t = head._fit_X
    raw = get_config()
    cfg = diagnostic_settings(raw)
    if (not exe._plain_query_array(z) or not cfg.get("enable_cython_pairwise_dist")
            or cfg["working_memory"] * 2**20 < len(t) * 8
            or max(float(t.max()), -float(t.min()), float(z.max()), -float(z.min())) > 2.**350):
        # Keep the package's memory and exceptional-magnitude diagnostics.
        if (scale is not None and not exe._stock_sd_hooks()) or not nb._native_distant_methods(head):
            raise CheckedKNNError("Unverified KNN diagnostic call.")
        # sklearn's diagnostic chunker must see the same widened values.
        changed = any(raw[key] is not value for key, value in cfg.items())
        with config_context(**cfg) if changed else nullcontext():
            if operation == "joint":
                from .classifier import _knn_probabilities_preserve_labels
                joint = {} if model.decision_threshold_ is None else None
                probs = exe.call_nmf_knn_head(head, z, "predict_proba", 1, joint=joint)
                if joint is not None and not _knn_probabilities_preserve_labels(head, z, probs):
                    exe.call_nmf_knn_head(head, z, "predict", 1, joint=joint)
            else:
                exe.call_nmf_knn_head(head, z, operation, 1)
        try:
            verified = _verify(model)[0]
        except Exception as exc:
            raise CheckedKNNError("Invalid KNN head after diagnostics.") from exc
        if model.classifier_ is not original or verified._fit_X is not t or head._fit_X is not t:
            raise CheckedKNNError("Changed KNN head during diagnostics.")
    z = exe._query_coordinates(z)
    try:
        winner, probabilities, route = vote(
            t, head._y, z, head.n_neighbors, head.weights, model.knn_backend_,
            labels_only=operation == "predict", index=vars(model).get("_checked_index_"),
            fold_order=fold_order, fitted_head=fitted_head)
    except Exception as exc:
        raise CheckedKNNError(f"Checked KNN vote failed: {exc}") from exc
    events = _observer.get()
    if events is not None:
        # Keep the actual trained width and effective neighborhood independent
        # of the parameter display and the dimensions on the query route.
        route["fitted"] = {"d": model.training_coordinates_.shape[1], "k": int(head.n_neighbors)}
        route["request"] = {
            "n": len(t), "m": len(z), "d": t.shape[1], "k": int(head.n_neighbors),
            "weighted": head.weights == "distance",
        }
        events.append(route)
    if scores_only:
        return None, probabilities
    labels = (model._labels_from_probabilities(probabilities) if thresholded
              else model.classes_[winner])
    return labels, probabilities
