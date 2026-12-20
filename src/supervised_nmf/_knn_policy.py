"""Fit and search contracts for the checked KNN decision rule."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import sys
import warnings
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from ._concurrency import ConcurrentOperationError, warning_state_guard
from ._knn_preflight import _nested_checked

_RULE = "stored-euclidean-binary-v1"
_in_search = ContextVar("knn_search_decision", default=False)
_undeclared = ContextVar("undeclared_checked_prediction", default=None)


_evaluating = ContextVar("knn_evaluating", default=False)
_migration_scope = ContextVar("knn_migration_scope", default=None)


class _MigrationWarning:
    """Copies of the current context share delivery until the caller exits."""

    pending = False
    warned = False
    active = True


def migration_operation(fn):
    """Deliver at most one notice outside internal warning capture."""
    @wraps(fn)
    def run(*args, **kwargs):
        parent = _migration_scope.get()
        if parent is not None and parent.active:
            return fn(*args, **kwargs)
        notice = _MigrationWarning()
        token = _migration_scope.set(notice)
        try:
            result = fn(*args, **kwargs)
            # A callback or an unknown column selection can first reveal
            # an implicit fit inside a fold.
            if notice.pending and not notice.warned:
                _emit_migration_warning(notice)
            return result
        finally:
            notice.active = False
            _migration_scope.reset(token)
    return run


_fit_violation = ContextVar("undeclared_knn_fit", default=None)


def _reject_undeclared(message):
    failures = _fit_violation.get()
    if failures is not None:
        failures[:] = [message]
    raise CheckedKNNError(message)


def fit_rejected():
    """Whether any enclosing search saw an undeclared fit."""
    return bool(_fit_violation.get())


def check_fit_rejection():
    """Reject publication even if a callback intercepted the original error."""
    failures = _fit_violation.get()
    if failures:
        raise CheckedKNNError(failures[0])


@contextmanager
def fit_guard():
    """Preserve a rejected fit if a wrapper catches or translates the error."""
    # Nested calibration can raise an error that the outer estimator
    # catches. Share the rejection until the outer operation unwinds.
    failures = _fit_violation.get()
    if failures is None:
        failures = []
    elif failures:
        raise CheckedKNNError(failures[0])
    token = _fit_violation.set(failures)
    try:
        yield
    except Exception as exc:
        if not failures or isinstance(exc, (ConcurrentOperationError, CheckedKNNError)):
            raise
        raise CheckedKNNError(failures[0]) from exc
    finally:
        _fit_violation.reset(token)
    if failures:
        raise CheckedKNNError(failures[0])


def _warn_transition():
    notice = _migration_scope.get()
    if notice is not None and notice.active:
        if notice.warned:
            return
        if _in_search.get() is not False or _evaluating.get():
            notice.pending = True
            return
    else:
        notice = None
    _emit_migration_warning(notice)


def _migration_stacklevel():
    """Find the first caller outside the package for immediate and deferred notices."""
    try:
        frame = sys._getframe(1)
    except Exception:
        # Frame access is optional and can be denied by an interpreter audit hook.
        return 1
    package = __name__.partition(".")[0]
    level = 1
    while frame.f_back is not None:
        name = frame.f_globals.get("__name__")
        if type(name) is not str or not (name == package or name.startswith(package + ".")):
            break
        level += 1
        frame = frame.f_back
    return level


def _emit_migration_warning(notice):
    with warning_state_guard():
        if notice is not None:
            if notice.warned:
                return
            notice.warned = True
        warnings.warn(
            "Implicit stock KNN can misorder neighbors and miscalculate votes. "
            "A future release may default to checked KNN. Use knn_policy='checked' "
            "for supported direct KNN or knn_policy='auto' for mixed classifier grids. "
            "Recalibrate with fresh checkpoints and refit. Use knn_policy='stock' "
            "to retain stock voting, including for wrapped KNN in package calibration "
            "or evaluation, callable weights, or inherited or parallel KNN workers.",
            FutureWarning, stacklevel=_migration_stacklevel())


class CheckedKNNError(RuntimeError):
    """A required checked execution could not be completed."""


class _PendingKNNPolicy(dict):
    """Require the existing fitted-policy class when resolving pending choices."""

    def __reduce__(self):
        from operator import getitem

        # Resolving the existing _CheckedFit symbol requires a policy-aware
        # reader. The lookup restores a plain dict, so no marker survives
        # a subsequent change of policy, even in earlier compatible readers.
        return getitem, ({_CheckedFit: dict(self)}, _CheckedFit)


class _CheckedFit(NamedTuple):
    """Readers predating checked voting must fail to load a checked fit."""

    policy: str
    backend: str


def _settings(policy, backend):
    if type(policy) is not str or policy not in ("stock", "checked"):
        raise ValueError("Unknown knn_policy.")
    if type(backend) is not str or backend != "portable":
        raise ValueError("Invalid fitted KNN backend.")
    return policy, backend


@contextmanager
def evaluation_scope(decision):
    """Catch forwarding calls even when an unfamiliar wrapper hides its child."""
    if decision is not None and _undeclared.get() is not None:
        # A direct nested evaluation cannot override an opaque parent.
        check_prediction_scope()
    unknown = [] if decision is None else None
    token = _undeclared.set(unknown)
    evaluating = _evaluating.set(True)
    message = "Evaluate the fitted checked NMFClassifier directly."
    try:
        yield
    except Exception as exc:
        if not unknown or isinstance(exc, (ConcurrentOperationError, CheckedKNNError)):
            raise
        raise CheckedKNNError(message) from exc
    finally:
        _evaluating.reset(evaluating)
        _undeclared.reset(token)
    if unknown:
        # A wrapper can catch a prediction error and return another label.
        raise CheckedKNNError(message)


def check_prediction_scope():
    unknown = _undeclared.get()
    if unknown is not None:
        unknown[:] = [True]
        _reject_undeclared("Evaluate the fitted checked NMFClassifier directly.")


def fitted_checked(model):
    """Keep policy errors out of the calibration candidate failure path."""
    try:
        return _fitted_policy(model)
    except (AttributeError, ValueError) as exc:
        if not in_checked_search():
            raise
        raise CheckedKNNError(f"Could not verify the fitted KNN policy: {exc}") from exc


def _fitted_policy(model):
    """Never infer a checked fit from the pending constructor settings."""
    state = vars(model)
    if "_knn_state_version" not in state:
        # A manually composed head with an external transform has no package fit.
        if ("decomposition_" not in state and "knn_policy_" not in state
                and "knn_backend_" not in state):
            return False
        raise AttributeError("Missing fitted _knn_state_version.")
    if type(model._knn_state_version) is not int or model._knn_state_version != 1:
        raise ValueError("Unsupported fitted KNN policy version.")
    policy, backend = _settings(model.knn_policy_, model.knn_backend_)
    # Stock callers may supply a replacement factorization, e.g. a fixed MU
    # basis. Only a checked fit owns the independent marker on its basis.
    basis = state.get("decomposition_")
    marker = getattr(basis, "__dict__", {}).get("_classifier_knn_policy")
    if (policy == "checked" or marker is not None) and marker != (policy, backend):
        raise ValueError("Inconsistent fitted KNN policy or backend.")
    return policy == "checked"


def _check_runtime_fields(decision):
    from math import isfinite

    memory = decision.get("working_memory")
    if (type(memory) is not int and not (type(memory) is float and isfinite(memory))
            or type(decision.get("enable_cython_pairwise_dist")) is not bool):
        raise ValueError("Invalid checked KNN diagnostic settings.")


def diagnostic_settings(config):
    # Match the archived values even for narrow NumPy integers. Multiplying
    # an int16 or int32 memory limit by bytes per MiB can overflow.
    import numpy as np

    settings = {}
    for name in ("working_memory", "enable_cython_pairwise_dist"):
        value = config[name]
        settings[name] = np.generic.item(value) if issubclass(type(value), np.generic) else value
    _check_runtime_fields(settings)
    return settings


def _decision(backend):
    from ._checked_math import _fp_check

    try:
        _fp_check()
    except RuntimeError as exc:
        raise CheckedKNNError(str(exc)) from exc
    from sklearn import get_config

    decision = {"policy": "checked", "backend": backend, "rule": _RULE,
                **diagnostic_settings(get_config())}
    return decision


def decision_info(fitted):
    return _decision(fitted.knn_backend_) if fitted_checked(fitted) else None


def serial_projection(workers, native):
    """Read native integer storage without consuming an index conversion.

    Projection validates each index against this same declared magnitude.
    Other Integral implementations have no independent storage check.
    """
    def one(count):
        if type(count) is int:
            return count == 1
        if issubclass(type(count), int):
            return type(count) is not bool and int.__index__(count) == 1
        import numpy as np

        return issubclass(type(count), np.integer) and np.generic.item(count) == 1

    return one(workers) and one(native)


def option_text(value):
    """Unbox NumPy grid strings only when interpreting constructor choices."""
    if type(value) is str or value is None:
        return value
    import numpy as np

    return str.__str__(value) if type(value) is np.str_ else value


def _knn_head(value):
    """Use the classifier fit contract before comparing a grid choice."""
    return isinstance(value, str) and value == "knn"


def knn_worker_count(value):
    """Read stored integer values without invoking overridden conversions."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return int.__index__(value)
    import numpy as np

    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return np.generic.item(value)
    raise ValueError("knn_n_jobs must be None or a nonzero Python or NumPy integer.")


def _validate_options(model, params):
    def value(name):
        return params.get(name, vars(model)[name])

    requested = option_text(value("knn_policy"))
    if requested is None or (type(requested) is str and requested == "auto"):
        knn = _knn_head(value("classifier"))
        if knn and requested is None:
            _warn_transition()
        requested = "checked" if knn and requested == "auto" else "stock"
    policy, backend = _settings(requested, "portable")
    if policy == "checked":
        if _in_search.get() is None or _undeclared.get() is not None:
            _reject_undeclared("Undeclared checked KNN fit in calibration or evaluation. "
                                  "Use a direct estimator or set knn_policy='stock' explicitly.")
        weights = option_text(value("weights"))
        if not _knn_head(value("classifier")):
            raise ValueError("Checked prediction requires a KNN classifier. "
                             "Use knn_policy='auto' for mixed classifier grids.")
        if weights is not None and (type(weights) is not str or weights not in ("uniform", "distance")):
            raise ValueError("Checked prediction requires a KNN classifier with standard weights. "
                             "Use knn_policy='stock' explicitly for callable weights.")
        if knn_worker_count(value("knn_n_jobs")) != 1:
            raise ValueError("Checked prediction requires serial KNN. Set knn_n_jobs to "
                             "1, or explicitly choose knn_policy='stock'.")
    return policy, backend


def in_checked_search():
    return _in_search.get() == "portable"


def fit_policy(model):
    policy, backend = _validate_options(model, {})
    if policy == "checked":
        allowed = _in_search.get()
        if allowed is not False and allowed != backend:
            _reject_undeclared("Undeclared checked KNN fit in calibration.")
        _decision(backend)
    return policy, backend


@contextmanager
def search_scope(decision):
    token = _in_search.set(decision["backend"] if decision else None)
    try:
        # An opaque training callback can also predict with a prefit model.
        with fit_guard(), evaluation_scope(decision):
            yield
    finally:
        _in_search.reset(token)


def reject_wrapped_policy(message):
    """Propagate nested preflight rejection past candidate error handlers."""
    if _fit_violation.get() is not None:
        _reject_undeclared(message)
    raise ValueError(message)


def search_decision(estimator, candidates=None, *, source_hashes=None, X=None, feature_names=None):
    """Check actual candidate settings before building a checkpoint identity."""
    from .classifier import NMFClassifier

    candidates = candidates if candidates is not None else ()
    if type(estimator) is not NMFClassifier:
        reachable = _nested_checked(estimator, candidates, X=X, feature_names=feature_names)
        if reachable is None:
            reject_wrapped_policy("Cannot rule out a checked KNN branch in this wrapper. "
                             "Use finite estimator and policy choices and explicit column selections, "
                             "or pass a direct NMFClassifier.")
        if reachable:
            reject_wrapped_policy("Checked calibration requires a direct NMFClassifier. "
                             "Pass it directly or explicitly pin wrapped KNN to knn_policy='stock'.")
        return None
    # Check the actual keys on each call. Integer ranks and neighborhood
    # sizes cannot change the policy. Other grids use full validation.
    if (type(candidates) is list
            and all(type(k) is str and any(type(v) is cls for cls in (int, bool, str, float, type(None)))
                    for k, v in vars(estimator).items())
            and all(type(params) is dict and all(
                type(k) is str and k in ("n_components", "n_neighbors") and type(v) is int
                for k, v in params.items()) for params in candidates)):
        candidates = ()
    policies = set()
    checked = []
    size = 0
    for index, params in enumerate(candidates or [{}]):
        policy, backend = _validate_options(estimator, params)
        size += 1
        if _knn_head(params.get("classifier", estimator.classifier)):
            policies.add(policy)
        if policy == "checked":
            checked.append(index)
    if len(policies) > 1:
        raise ValueError("Use a single KNN decision policy in a search.")
    if not checked:
        return None
    decision = _decision(backend)
    if len(checked) != size:
        decision["checked_indices"] = checked
    files = ("_knn_policy.py", "_knn_preflight.py", "_checked.py", "_checked_math.py", "_checked_index.py", "_neighbors.py")
    if source_hashes is None:
        source_hashes = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in files}
    decision["implementation"] = {name: source_hashes[name] for name in files}
    return decision


def candidate_decision(decision, index):
    """Mixed classifier grids have a checked route only for KNN recipients."""
    if decision is None or "checked_indices" not in decision:
        return decision
    if index not in decision["checked_indices"]:
        return None
    return {k: v for k, v in decision.items() if k != "checked_indices"}


def _check_route_request(request):
    if (type(request) is not dict or type(request.get("weighted")) is not bool
            or any(type(request.get(key)) is not int or request[key] < 1
                   for key in ("n", "m", "d", "k")) or request["k"] > request["n"]):
        raise ValueError("Invalid checked KNN route dimensions.")


def validate_route(route, backend, *, decision=None, expected=None):
    """Bind a portable decision to its actual request and fitted dimensions."""
    if (type(route) is not dict or backend != "portable" or route.get("backend") != backend
            or route.get("route") != "portable" or "blocks" in route
            or "reason" not in route or route["reason"] is not None):
        raise ValueError("Invalid checked KNN route or fallback reason.")
    if decision is not None:
        request = route.get("request")
        _check_route_request(request)
        if expected is not None:
            fitted = route.get("fitted")
            if (type(fitted) is not dict or any(
                    type(fitted.get(k)) is not int or fitted[k] != request[k] for k in ("k", "d"))):
                raise ValueError("Checked KNN route disagrees with the fitted dimensions.")
            if any(request.get(k) != v for k, v in expected.items()):
                raise ValueError("Checked KNN route disagrees with the archived data.")


def checked_neighbor_count(value):
    """Resolve a checked neighborhood once before constructing the sklearn head."""
    from .validation import _rank_count
    from ._neighbors import _is_integer_index

    if not _is_integer_index(value):
        raise ValueError("n_neighbors must be a positive integer.")
    count = _rank_count(value)
    if count < 1 or count != value:
        raise ValueError("Inconsistent checked neighbor count.")
    return count


def _request_settings(identity, candidate, route):
    """Bind reversible declarations. Never parse an opaque display as a count."""
    from ._calibration_report import _check_display, _numpy_integer, _string_items, _text_choice

    index, parameters = candidate["index"], candidate["parameters"]
    config = _string_items(identity["structural_configuration"])
    base = _string_items(config["estimator"]["parameters"]) or {}
    overrides = _string_items(config["candidates"]["items"][index]) or {}
    request = route.get("request") if type(route) is dict else None
    if type(request) is not dict:
        raise ValueError("Missing checked KNN route or request.")
    fitted = candidate.get("knn_fitted")
    if (type(fitted) is not dict or type(fitted.get("index")) is not int
            or fitted["index"] != index
            or any(type(fitted.get(k)) is not int or fitted[k] < 1 for k in ("k", "d"))):
        raise ValueError("Invalid fitted candidate for checked KNN route.")
    settings = {k: fitted[k] for k in ("k", "d")}
    for key, name in (("k", "n_neighbors"), ("d", "n_components")):
        node = overrides.get(name, {}) if name in parameters else base.get(name, {})
        if node and (node.get("kind") == "int" or _numpy_integer(node)):
            _check_display(node, request.get(key))
        elif name in parameters and type(parameters[name]) is int and parameters[name] != settings[key]:
            raise ValueError("Checked KNN route disagrees with the candidate.")
    weight = parameters.get("weights")
    if "weights" not in parameters and "weights" in base:
        weight = _text_choice(base["weights"], ("uniform", "distance"))
    settings["weighted"] = weight == "distance"
    return settings


def _class_zero_threshold_allows(p, threshold, label):
    """Resolve only close calls where independently rounded scores matter."""
    import math
    from fractions import Fraction

    # Binary64 values exactly halfway between two outputs round to the
    # even one. At the threshold midpoint, rounding up selects class zero.
    def midpoint(a, b):
        return (Fraction(a) + Fraction(b)) / 2

    boundary = midpoint(threshold, math.nextafter(threshold, 1.0))
    neighbor = math.nextafter(p, 0.0 if label == 0 else 1.0)
    edge = midpoint(p, neighbor)
    complement = 1 - edge
    if complement == boundary:
        return float(edge) == p and (float(boundary) > threshold) == (label == 0)
    return (complement > boundary) == (label == 0)


def _check_saved_votes(indices, scores, request, fitted):
    """Check only decisions implied by the stored class-one probabilities."""
    import math

    k = request["k"]
    threshold = fitted["decision_threshold"]
    positive = fitted["positive_class_index"]
    for label, p in zip(indices, scores):
        if not request["weighted"] or k == 1:
            ones = round(p * k)
            if ones / k != p:
                raise ValueError("Incompatible saved comparison vote count.")
            if threshold is None:
                winner = int(2 * ones > k)
            else:
                score = p if positive else (k - ones) / k
                winner = positive if score > threshold else 1 - positive
        elif threshold is None:
            # Either strict winner may have rounded to the same probability.
            if p == 0.5:
                continue
            winner = int(p > 0.5)
        elif positive == 1:
            winner = int(p > threshold)
        else:
            # Class zero was rounded independently. Bound that result by
            # monotonicity using the adjacent class-one binary64 values.
            lower = max(0.0, 1.0 - math.nextafter(p, 1.0))
            upper = min(1.0, 1.0 - math.nextafter(p, 0.0))
            if lower <= threshold < upper:
                if not _class_zero_threshold_allows(p, threshold, label):
                    raise ValueError("Incompatible saved comparison vote and label.")
                continue
            winner = int(upper <= threshold)
        if label != winner:
            raise ValueError("Incompatible saved comparison vote and label.")


def validate_comparison(record, decision, calibration, n_train, n_valid, indices):
    """Match the recovered evaluation with the current search and CV outcome."""
    from ._calibration_report import _json_digest

    if (calibration["state"] != "completed" or any(
            key not in record or _json_digest(record[key]) != _json_digest(calibration[key])
            for key in ("selected_parameters", "selected_mean_score", "provisional_score_leader",
                        "coverage_selection_reason", "scoring"))):
        raise ValueError("Incompatible saved comparison selection.")
    if record.get("is_fallback") is not calibration["is_fallback"]:
        raise ValueError("Incompatible saved comparison fallback.")
    report = record["evaluation"]
    if report.get("refit_checkpoint_sha256") != calibration["checkpoint_sha256"]:
        raise ValueError("Incompatible saved comparison refit.")
    diagnostics = report.get("diagnostics", {})
    decision = candidate_decision(decision, calibration.get("selected_candidate_index"))
    actual = diagnostics.get("knn_decision")
    if "knn_policy" in diagnostics:
        if decision is None or record["is_fallback"] or diagnostics["knn_policy"] != "checked":
            raise ValueError("Incompatible saved comparison KNN policy.")
    if decision is None or record["is_fallback"]:
        if actual is not None:
            raise ValueError("Unexpected checked comparison result.")
        return
    if actual is None and report["status"] == "failed" and "predictions" not in report:
        return
    expected = {k: v for k, v in decision.items() if k != "implementation"}
    routes = actual.get("routes") if type(actual) is dict else None
    if (type(routes) is not list or (not routes and report["status"] != "failed")
            or _json_digest(actual) != _json_digest({**expected, "routes": routes})):
        raise ValueError("Incompatible saved comparison decision.")
    fitted = calibration["final_fit_attempts"][-1]["diagnostics"]
    for key in ("decision_threshold", "positive_label", "positive_class_index", "knn_normalization",
                "training_coordinates_mode", "n_features_in"):
        if key not in fitted or key not in diagnostics or _json_digest(fitted[key]) != _json_digest(diagnostics[key]):
            raise ValueError("Incompatible saved comparison fitted settings.")
    selected = calibration["candidates"][calibration["selected_candidate_index"]]
    for route in routes:
        settings = _request_settings(calibration["identity"], selected, route)
        settings.update(n=n_train, m=n_valid)
        validate_route(route, decision["backend"], decision=decision, expected=settings)
    if indices is not None:
        _check_saved_votes(indices, report["predictions"]["positive_class_probability"],
                           routes[0]["request"], fitted)


def decision_matcher(expected):
    """Compare archived settings with JSON type fidelity, excluding verified routes."""
    from ._calibration_report import _json_digest

    digest = _json_digest(expected) if expected is not None else None

    def matches(actual, *, route=False):
        if route:
            if type(actual) is not dict:
                return False
            actual = {k: v for k, v in actual.items() if k != "route"}
        return actual is expected or (expected is not None and _json_digest(actual) == digest)

    return matches


def check_decision_records(report):
    """Reject missing or substituted checked routes on replay and inspection."""
    pending = report.get("pending_final_fit")
    # The serial receipt is written before fitting. Only a completed
    # attempt can publish the fitted decision, even after interruption.
    if pending is not None and "knn_decision" in pending:
        raise ValueError("Unexpected KNN decision on a pending final fit.")
    expected = report["identity"].get("knn_decision")
    if expected is not None and (type(expected) is not dict or expected.get("rule") != _RULE
                                 or expected.get("policy") != "checked"
                                 or expected.get("backend") != "portable"):
        raise ValueError("Unsupported checked KNN decision.")
    if expected is not None:
        _check_runtime_fields(expected)
    plan = expected
    for attempt in report["final_fit_attempts"]:
        expected = candidate_decision(plan, attempt.get("candidate_index"))
        matches = decision_matcher(expected)
        status = attempt["status"]
        # A failed fit may stop on either side of the decision check.
        # Training must have begun. Fitted diagnostics follow the check.
        entered = attempt.get("projection_warning_coverage", {}).get("training") not in (None, "not_run")
        completed = status in ("valid", "nonconverged", "provisional_worker_warning_coverage")
        diagnosed = any(key in attempt for key in (
            "fitted_training_projection_worker_warning_coverage", "diagnostics", "convergence_check"))
        if "knn_decision" in attempt:
            if expected is None or not (completed or status == "failed" and entered):
                raise ValueError("Unexpected refitted KNN decision.")
            if not matches(attempt["knn_decision"]):
                raise ValueError("Incompatible refitted KNN decision.")
        elif expected is not None and (completed or status == "failed" and diagnosed):
            raise ValueError("Missing refitted KNN decision.")
    for candidate in report["candidates"]:
        expected = candidate_decision(plan, candidate["index"])
        matches = decision_matcher(expected)
        for fold in candidate["folds"]:
            observed = fold.get("knn_decision")
            if expected is None:
                if observed is not None:
                    raise ValueError("Unexpected checked KNN decision.")
                continue
            # Scoring publishes only after the checked route. A later
            # convergence failure cannot remove that observation.
            if fold.get("status") == "failed" and "score" not in fold and matches(observed):
                continue
            route = observed.get("route") if type(observed) is dict else None
            train, valid = report["identity"]["folds"][fold["fold"]]
            settings = _request_settings(report["identity"], candidate, route)
            validate_route(route, expected["backend"], decision=expected,
                           expected={**settings, "n": len(train), "m": len(valid)})
            if (type(route) is not dict or route.get("backend") != expected["backend"]
                    or not matches(observed, route=True)):
                raise ValueError("Missing or inconsistent checked KNN route.")
