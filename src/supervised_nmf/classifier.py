"""Screening and NMF classification, based on Chang Cheng's original scripts."""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from functools import update_wrapper
from inspect import getattr_static
import math
from numbers import Integral, Real
from operator import index
import sys
from threading import local
from types import FunctionType, GetSetDescriptorType, MethodType, SimpleNamespace
import time
import warnings

import numpy as np
from sklearn import get_config
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils import _metadata_requests
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import _generate_get_feature_names_out, check_consistent_length, check_is_fitted

from ._knn_policy import CheckedKNNError, _CheckedFit, fit_policy, fitted_checked, knn_worker_count, option_text
from .decomposition import FeatureSPA, _SPA_FIT
from ._concurrency import _guard_warning_state, shared_state_guard, warning_state_guard
from ._feature_names import _check_input_features
from ._input_units import convert_units, original_error, training_mean
from ._knn_coverage import _observe, run_knn_query
from ._knn_execution import (
    call_nmf_knn_head, check_knn_query, knn_may_set_native_limits, knn_correction_eligible,
    stored_nmf_head,
)
from ._labels import _label_values, _validate_class_label, _validate_class_labels
from ._mu import transform_mu
from ._mu_dispatch import _REALS
from ._mu_rowwise import _STOCK_ROWWISE_MU, transform_mu_rowwise
from ._projection import (
    _ProjectionScope, _current_projection_counts, _projection_operation,
    _qr_raw_class_attribute, _stock_projection_method, _with_projection_counts,
    validate_projection_parameters,
)
from ._calibration_pipeline_coverage import (
    declared_training_transform, observe_subclass_training_transform, record_training_transform,
)
from ._projection_coverage import _current_owner, _UNKNOWN_TASK, _projection_warning_coverage
from ._residual import reconstruction_error, recover_overflowed_norm
from ._set_output import _OutputOwnership
from ._svm_quality import check_svm
from .screening import BinaryScreening, _binary_data, _clear_fitted_attributes, _nonnegative_array


_projection_record = ContextVar("supervised_nmf_projection_record", default=None)
_NO_COMPLETED_PROJECTION = object()
_NMF_UNIT_FIELDS = frozenset(("nmf_input_scaling", "nmf_input_scaling_", "nmf_input_scale_"))
_PUBLIC_PROJECTION_FIELDS = frozenset((
    "last_transform_converged_", "last_transform_warnings_", "last_transform_seconds_", "last_transform_error_",
))


class _ProjectionSettings(dict):
    """Raw SPA constructor parameters with their operation-local conversions."""

    __slots__ = ("counts",)


def _nmf_rank_error(rank, n_samples, n_features, *, before_screening=False):
    """Describe the dimensional bound without formatting a user-supplied object."""
    reason = "n_components must be an integer in the range"
    if type(rank) is int or any(type(rank) is np.dtype(code).type for code in np.typecodes["AllInteger"]):
        value = int(rank)
        # Even Python's lowest decimal conversion limit permits a 2048-bit integer.
        if value.bit_length() <= 2048:
            reason = f"n_components={value} is outside the valid range"
    sample = "sample" if n_samples == 1 else "samples"
    feature = "feature" if n_features == 1 else "features"
    stage = "input" if before_screening else "selected"
    return ValueError(f"{reason} [1, {min(n_samples, n_features)}] for "
                      f"{n_samples} training {sample} and {n_features} {stage} {feature}.")


_STOCK_TRANSFORM_MU = transform_mu


_MISSING_FIT_RECEIPT = object()


def _project_coordinates(project, decomposition, X, counts, *, _projection_diagnostics=None):
    if _projection_diagnostics is not None and project is _STOCK_ROWWISE_MU:
        return project(decomposition, X, _projection_diagnostics=_projection_diagnostics)
    if counts is not None and project is _STOCK_TRANSFORM_MU:
        return project(decomposition, X, _spa_counts=counts)
    return project(decomposition, X)


_STOCK_PROJECT_COORDINATES = _project_coordinates


def _is_own_transform(estimator, transform):
    return (type(transform) is MethodType and transform.__self__ is estimator
            and transform.__func__ is _CLASSIFIER_TRANSFORM)


def _transform_for_prediction(estimator, transform, X):
    coordinates = transform(X)
    if not _is_own_transform(estimator, transform):
        # Standard transform already checks saved labels after X validation.
        estimator._validate_fitted_labels()
    return coordinates


def _has_own_transform(estimator):
    """Recognize the stock transform without invoking a replacement descriptor."""
    # A fitted-only descriptor must not be evaluated before fit.
    raw = getattr_static(estimator, "transform", None)
    if raw is _CLASSIFIER_TRANSFORM:
        return "transform" not in vars(estimator)
    return _is_own_transform(estimator, raw)


class _PublicProjectionRecord(dict):
    """A saved custom report retains the public convergence flag's truth semantics."""


def _snapshot_public_projection(estimator):
    # A custom getter can choose both its value and when it is observable.
    # Retain its ordinary live-report path instead of calling it at the head.
    cls = type(estimator)
    if (_qr_raw_class_attribute(cls, "__getattribute__") is not object.__getattribute__
            or _qr_raw_class_attribute(cls, "__getattr__") is not None
            or type(_qr_raw_class_attribute(cls, "__dict__")) is not GetSetDescriptorType):
        return None
    snapshot = _PublicProjectionRecord()
    missing = object()
    for name in _PUBLIC_PROJECTION_FIELDS:
        value = getattr_static(estimator, name, missing)
        if value is missing:
            continue
        if getattr_static(type(value), "__get__", None) is not None:
            return None
        # Keep later in-place edits to an ordinary warning list or array
        # from changing a completed report. Avoid custom copy hooks.
        if type(value) is list or type(value) is dict or type(value) is np.ndarray:
            value = value.copy()
        snapshot[name[:-1]] = value
    return snapshot


class _CalibrationMUQuery:
    """Replay positions observed in this fold while a stock MU query is active."""

    def __init__(self, diagnostics, outer_warnings, *, returned_output_only=False):
        self.diagnostics = diagnostics
        self.outer_warnings = outer_warnings
        self.returned_output_only = returned_output_only
        self.replayed = []
        self.replay_windows = []
        self.start = len(outer_warnings)
        self.stop = self.start

    def observe_replay(self, warning, offset, position):
        # warn() reuses an existing Warning instance. A same-text message from
        # another emitter cannot identify this replay. A replaced dispatcher
        # or another warning handler can legitimately leave no such witness.
        stop = len(self.outer_warnings)
        if offset == stop:
            return
        self.replay_windows.append((position, offset, stop))
        if position is None:
            return
        for i in range(offset, stop):
            observed = self.outer_warnings[i]
            if observed.message is warning.message and observed.category is warning.category:
                self.replayed[position] = i
                break

    def capture_warnings(self, caught):
        positions = {}
        messages = []
        for i, warning in enumerate(caught):
            if issubclass(warning.category, ConvergenceWarning):
                positions[i] = len(positions)
                if not self.returned_output_only:
                    messages.append(str(warning.message))
        self.replayed = [None] * len(positions)
        self.diagnostics["last_transform_warnings"] = tuple(messages)
        return positions

    def finish(self):
        self.stop = len(self.outer_warnings)
        if len(self.replayed) != len(self.diagnostics["last_transform_warnings"]):
            # A deferred projection raised before the ordinary transform
            # rendered its messages. Retain actual outer replay windows
            # without rendering a warning while its exception propagates.
            self.replayed.clear()
            self.replay_windows = [(None, lo, hi) for _, lo, hi in self.replay_windows]

    def archive(self, reported, outer_records):
        record = self.diagnostics
        entry = dict(reported=reported is record, warnings=list(record["last_transform_warnings"]),
                     replayed=self.replayed, warning_start=self.start, warning_stop=self.stop)
        windows = []
        for position, start, stop in self.replay_windows:
            if position is None:
                # A dispatcher can emit a convergence warning when forwarding
                # any input category. Use the caller's existing classification.
                if not any(outer_records[i]["is_convergence_warning"] for i in range(start, stop)):
                    continue
            elif (stop == start + 1 and self.replayed[position] == start
                  and str.__eq__(outer_records[start]["message"], entry["warnings"][position]) is True):
                continue
            # Reuse the evaluator's actual displays. Rendering a Warning a
            # third time could run arbitrary code and produce different text.
            windows.append(dict(position=position, start=start,
                                observed=[record.copy() for record in outer_records[start:stop]]))
        if windows:
            entry["replay_windows"] = windows
        if "last_transform_mu_rowwise_capped_rows" in record:
            entry["capped_rows"] = record["last_transform_mu_rowwise_capped_rows"]
            entry["query_rows"] = record["last_transform_mu_rowwise_query_rows"]
        if windows or entry["warnings"] or "capped_rows" in entry:
            return entry
        return None


def _wrapped_mu_owner(owner):
    if owner is not None and owner[2] is _UNKNOWN_TASK:
        # No imported asyncio runtime means synchronous execution here. With
        # an active or partially available runtime, unknown task/loop identity
        # cannot separate a copied context on the same thread.
        if owner[1] is not None or any(name in sys.modules for name in ("asyncio", "asyncio.events", "_asyncio")):
            return None
        return owner[0], None, None
    return owner


_wrapper_dispatches = local()


def _owns_current_mu_context(owner):
    current = _wrapped_mu_owner(_observe(_current_owner))
    return (current is not None and owner is not None and owner[0] == current[0]
            and owner[1] is current[1] and owner[2] is current[2])


class _WrappedMUCap:
    """Observe the stored recipient without assigning a projection to an output."""

    observed = False
    suspended = 0

    def __init__(self, recipient, owner):
        self.recipient = recipient
        self.owner = _wrapped_mu_owner(owner)

    def owns_current(self):
        return _owns_current_mu_context(self.owner)

    @contextmanager
    def dispatch(self):
        parents = getattr(_wrapper_dispatches, "active", ())
        _wrapper_dispatches.active = (*parents, self)
        try:
            with self.scope():
                yield
        finally:
            _wrapper_dispatches.active = parents

    @contextmanager
    def scope(self):
        # A public method can run inside the surrounding availability and
        # dispatch scope. Expire that earlier phase before entering the method.
        previous = _projection_record.get()
        nested = getattr(previous, "wrapped_mu", None) is self
        if nested:
            previous.wrapped_mu = None
        binding = SimpleNamespace(capture=None, wrapped_mu=self)
        token = _projection_record.set(binding)
        try:
            yield
        finally:
            # A nested method may have installed a fresh dispatch binding.
            # A saved context from either phase must not rejoin a later call.
            _projection_record.get().wrapped_mu = None
            _projection_record.reset(token)
            if nested:
                _projection_record.set(SimpleNamespace(capture=None, wrapped_mu=self))

    def call(self, method, X):
        with self.scope():
            return method(X)

    def project(self, binding, operation, project, decomposition, rows, counts):
        record = {}
        try:
            return operation(project, decomposition, rows, counts, _projection_diagnostics=record)
        finally:
            if (binding.wrapped_mu is self and not self.suspended
                    and "last_transform_mu_rowwise_capped_rows" in record and self.owns_current()):
                self.observed = True


class _FoldProjectionBinding:
    """Only the active projection scope can record work for a calibration fold."""

    def __init__(self, scope, observer, single_transform):
        self.scope = scope
        self.token = None
        self.observer = observer
        self.single_transform = single_transform

    @property
    def capture(self):
        # A foreign thread holding a copied context can still be checking its
        # owner when the originating call expires and releases this binding.
        scope, token = self.scope, self.token
        if scope is None or self.observer is None or scope.suspended or scope.active_binding is not self:
            return None
        if not _owns_current_mu_context(scope.owner):
            if scope.returned_output_only or _projection_record.get() is not self or token is None:
                return None
            # The public method still runs in its original Python context
            # when a nonstandard asyncio runtime cannot identify the task.
            # Reset succeeds only there, even if another context copied us.
            try:
                _projection_record.reset(token)
            except (ValueError, RuntimeError):
                return None
            self.token = _projection_record.set(self)
        if scope.active_binding is self and not scope.suspended:
            return self.observer
        return None

    @capture.setter
    def capture(self, value):
        self.observer = value


class _ProjectionCapture:
    """Collect projection evidence separately for each requested method call."""

    # One held-out evaluation can make several public calls on this capture.
    mu_rowwise_cap_observed = False
    returned_output_only = False
    custom_fold_predict = False
    custom_predict_raised = False
    custom_transform_observed = False
    predict_lookup_failed = False
    predict_warning_interval = None
    score_warning_interval = None
    output_warning_interval = None
    output_projection_replay = None
    nonrowwise_replays = None
    suspended = False
    active_binding = None

    def __init__(self, estimator, *, fold_warnings=None):
        self.estimator = estimator
        self.record = None
        self.last_completed = _NO_COMPLETED_PROJECTION
        self._selected = False
        self._direct_wrapper = False
        self._completed_attempt = False
        self._published_before = False
        self.public_diagnostics_written = False
        self.fold_warnings = fold_warnings if type(estimator) is NMFClassifier else None
        self.mu_queries = [] if self.fold_warnings is not None else ()

    def _use_stock(self, stock):
        if not stock:
            self.record = None
        elif self.record is None or self.fold_warnings is not None:
            self.record = dict(last_transform_performed=False, last_transform_converged=None,
                               last_transform_warnings=(), last_transform_error=None,
                               last_transform_seconds=0.0)

    def archive_mu_queries(self, outer_records):
        reported = self.reported_record()
        return [entry for query in self.mu_queries if (entry := query.archive(reported, outer_records)) is not None]

    def add_fold_query_evidence(self, fold):
        from ._calibration_report import _phase_warning_records

        warnings_ = fold["warnings"]
        if self.mu_queries:
            entries = self.archive_mu_queries(warnings_)
            if entries:
                fold["mu_rowwise_query_evidence"] = entries
        if (self.custom_fold_predict and "score" in fold
                and fold["diagnostics"].get("last_transform_performed") is False):
            fold["nmf_custom_predict_without_projection"] = True
        if (self.custom_fold_predict and type(self.record) is dict and self.record.get("last_transform_error") is not None
                and self.reported_record() is self.record):
            # The callback can handle a failed recipient projection, translate
            # its exception or return labels whose validation fails later. Use
            # the two existing error displays without formatting either again.
            error = self.record["last_transform_error"]
            if not self.custom_predict_raised:
                fold["nmf_custom_predict_projection_error"] = {"outcome": "returned", "projection_error": error}
            elif error != f"{fold['error_type']}: {fold['error']}":
                fold["nmf_custom_predict_projection_error"] = {
                    "outcome": "raised", "projection_error": error, "warning_stop": self.predict_warning_interval[1],
                    "error_type": fold["error_type"], "error": fold["error"]}
        if (self.fold_warnings is not None
                and (self.custom_transform_observed or self.custom_fold_predict or self.predict_lookup_failed)
                and "last_transform_performed" not in fold["diagnostics"]):
            fields = sorted(name for name in fold["diagnostics"] if name.startswith("last_transform_"))
            dispatch = "transform" if self.custom_transform_observed else "predict"
            fold["nmf_custom_projection_report"] = {
                "dispatch": "predict_lookup" if self.predict_lookup_failed else dispatch, "fields": fields}
        if self.output_projection_replay is not None:
            replay = self.output_projection_replay.archive(self.record, warnings_)
            if replay is not None:
                fold["nmf_output_projection_replay"] = replay
        if self.predict_warning_interval is not None:
            start, stop = self.predict_warning_interval
            replays = [entry for query in self.nonrowwise_replays or ()
                       if (entry := query.archive(self.reported_record(), warnings_)) is not None]
            observed = _phase_warning_records(fold, start, stop, replays)
            # A stock call's ordinary reported projection is already checked
            # against its forwarded warnings. Additional receipts matter for
            # callbacks, discarded projections or altered/suppressed replays.
            exceptional = any(not q["reported"] or "replay_windows" in q or None in q["replayed"] for q in replays)
            if observed or replays and (self.custom_fold_predict or exceptional):
                observation = dict(warning_start=start, warning_stop=stop, records=observed)
                if replays:
                    observation["projection_replays"] = replays
                fold["nmf_predict_warning_observation"] = observation
        if self.output_warning_interval is not None:
            start, stop, reported = self.output_warning_interval
            observed = _phase_warning_records(fold, start, stop)
            if observed:
                fold["nmf_output_warning_observation"] = {
                    "warning_start": start, "warning_stop": stop, "reported_projection": reported,
                    "records": observed}
        if self.score_warning_interval is not None:
            start, stop = self.score_warning_interval
            output = self.output_warning_interval
            labels = output[:2] if output is not None else None
            observed = _phase_warning_records(fold, start, stop, exclude=labels)
            if observed:
                observation = dict(warning_start=start, warning_stop=stop, records=observed)
                if labels is not None:
                    observation["output_interval"] = list(labels)
                fold["nmf_score_warning_observation"] = observation

    @contextmanager
    def predict_dispatch_warnings(self):
        if self.fold_warnings is None:
            yield
            return
        # Both lookup and a fitted head can run user code, even when the
        # resolved outer method is the original NMFClassifier.predict.
        start = len(self.fold_warnings)
        try:
            yield
        finally:
            if self.custom_predict_raised or start < len(self.fold_warnings) or self.nonrowwise_replays:
                self.predict_warning_interval = start, len(self.fold_warnings)

    @contextmanager
    def score_warnings(self):
        if self.fold_warnings is None:
            yield
            return
        start = len(self.fold_warnings)
        try:
            yield
        finally:
            if start < len(self.fold_warnings):
                self.score_warning_interval = start, len(self.fold_warnings)

    @contextmanager
    def deferred_label_queries(self):
        """Collect fold MU replays without replacing the public prediction's diagnostics."""
        output = _ProjectionCapture(self.estimator, fold_warnings=self.fold_warnings)
        output.returned_output_only = True
        output.owner = _wrapped_mu_owner(_observe(_current_owner))
        if type(self.record) is dict and self.record.get("last_transform_performed") is False:
            output.nonrowwise_replays = []
        start = len(self.fold_warnings)
        try:
            with output.scope():
                yield
        finally:
            stop = len(self.fold_warnings)
            self.mu_queries.extend(output.mu_queries)
            # A deferred result may perform the fold's only projection.
            # Keep the public call's selected diagnostics whenever it had
            # a projection or a custom report. A completed conversion-time
            # projection can fill the stock unperformed record otherwise.
            completed = output.last_completed
            reported = (type(self.record) is dict and self.record.get("last_transform_performed") is False
                        and self.reported_record() is self.record and type(completed) is dict
                        and completed.get("last_transform_performed") is True)
            if reported:
                self.record = completed
                self.output_projection_replay = next(
                    (query for query in reversed(output.nonrowwise_replays or ()) if query.diagnostics is completed), None)
            self.output_warning_interval = start, stop, reported

    def _begin_attempt(self):
        self._selected = True
        self._direct_wrapper = False
        self._completed_attempt = False
        self._published_before = self.public_diagnostics_written
        self.public_diagnostics_written = False

    def failed_predict_lookup(self):
        # Lookup may already have replaced the recipient's transform. Select
        # its report without invoking that descriptor after prediction failed.
        self.predict_lookup_failed = True
        self._selected = True
        self._use_stock(_observe(_has_own_transform, self.estimator, fallback=False))

    def resolve_transform(self):
        # A getter can run unrelated predictions before returning or raising.
        # Its work cannot complete the prediction that requested the callable.
        token = _projection_record.set(None)
        observing_fold = self.fold_warnings is not None
        if observing_fold:
            self.suspended = True
        try:
            return self.estimator.transform
        except Exception:
            self._begin_attempt()
            self.record = None
            self.custom_transform_observed = True
            raise
        finally:
            if observing_fold:
                self.suspended = False
            _projection_record.reset(token)

    @contextmanager
    def transform_scope(self, transform):
        # Prediction overrides can replace the method after capture starts.
        self._begin_attempt()
        stock = _is_own_transform(self.estimator, transform)
        if not stock:
            self.custom_transform_observed = True
        self._use_stock(stock)
        with self.scope(single_transform=True):
            yield

    def direct_transform_record(self):
        # The stock implementation is executing on this recipient. A saved
        # method can still do so after a donor is installed. A forwarding
        # descriptor has already run and must not be resolved a second time.
        raw = getattr_static(self.estimator, "transform", None)
        foreign_method = type(raw) is MethodType and raw.__self__ is not self.estimator
        if type(raw) in (MethodType, staticmethod, classmethod):
            raw = raw.__func__
        # An ordinary custom transform can enter here through super() and
        # supply its own public diagnostics after the stock work returns.
        self._begin_attempt()
        self._direct_wrapper = foreign_method or (
            type(raw) is not FunctionType and getattr_static(type(raw), "__get__", None) is not None
            and getattr_static(type(self.estimator), "transform", None) is raw)
        self._use_stock(raw is _CLASSIFIER_TRANSFORM or self._direct_wrapper or not callable(raw))
        return self.record

    def complete(self):
        self._completed_attempt = True
        if self.record is None or (self._direct_wrapper and self._published_before):
            self.last_completed = _snapshot_public_projection(self.estimator)
        else:
            self.last_completed = self.record

    def foreign_transform_failed(self):
        # A qualifier can publish fields and then call a donor. Its failure
        # starts a distinct attempt even though the recipient did not project.
        if self._direct_wrapper and self.public_diagnostics_written:
            self._begin_attempt()
            self.record = None

    def reported_record(self):
        # A fit-only report has no prediction dispatch to observe.
        if not self._selected and isinstance(self.estimator, NMFClassifier):
            self._selected = True
            self._use_stock(_is_own_transform(self.estimator, getattr(self.estimator, "transform", None)))
        # A descriptor or borrowed method may wrap the recipient's stock call
        # and publish a custom qualification around it.
        if self._direct_wrapper and (self._published_before or self.public_diagnostics_written):
            return None
        return self.record

    @contextmanager
    def scope(self, *, single_transform=False):
        if not isinstance(self.estimator, NMFClassifier):
            yield None
            return
        observer = None if single_transform and self.record is None else self
        fold = self.fold_warnings is not None
        previous = self.active_binding
        binding = (_FoldProjectionBinding(self, observer, single_transform) if fold
                   else SimpleNamespace(capture=observer, single_transform=single_transform))
        token = _projection_record.set(binding)
        if fold:
            self.active_binding = binding
            binding.token = token
        try:
            yield self.record
        finally:
            # A saved copy of the context must not acquire the report later.
            binding.capture = None
            if fold:
                self.active_binding = previous
                token = binding.token
                binding.token = binding.scope = None
            _projection_record.reset(token)

    def call(self, method, X):
        if not isinstance(self.estimator, NMFClassifier):
            return method(X)
        if self.fold_warnings is not None:
            self.owner = _wrapped_mu_owner(_observe(_current_owner))
            self.custom_fold_predict = not (
                type(method) is MethodType and method.__self__ is self.estimator
                and method.__func__ is _CLASSIFIER_PREDICT)
            self.nonrowwise_replays = []
        self._selected = False
        if self.mu_queries:
            self.mu_queries.clear()
        self.record = None
        self._direct_wrapper = self._completed_attempt = False
        self._published_before = self.public_diagnostics_written = False
        with self.scope():
            self.last_completed = _NO_COMPLETED_PROJECTION
            try:
                result = method(X)
            except Exception:
                self.custom_predict_raised = self.custom_fold_predict
                raise
            finally:
                if not self._selected:
                    # No recipient projection or stock prediction dispatch.
                    # The custom predictor may already have read a descriptor.
                    self._selected = True
                    self._use_stock(_has_own_transform(self.estimator))
            # An override can return a saved result after a later transform
            # or head failed. Propagated errors retain the active attempt.
            if not self._completed_attempt and self.last_completed is not _NO_COMPLETED_PROJECTION:
                self.record = self.last_completed
                self._direct_wrapper = False
            return result


def _capture_projection(estimator, *, single_transform=False):
    capture = _ProjectionCapture(estimator)
    capture.reported_record()
    return capture.scope(single_transform=single_transform)


def _record_warnings(operation, *, diagnostics=None, mu_query=None):
    caught = []
    succeeded = False
    # Replay belongs to the same scope: another projection could otherwise
    # capture these messages and report the wrong model as nonconverged.
    with warning_state_guard():
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                result = operation()
            succeeded = True
        finally:
            positions = None
            if mu_query is not None:
                positions = mu_query.capture_warnings(caught)
            elif diagnostics is not None:
                diagnostics["last_transform_warnings"] = tuple(
                    str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning))
            for i, warning in enumerate(caught):
                position = positions.get(i) if positions is not None else None
                if mu_query is not None:
                    offset = len(mu_query.outer_warnings)
                try:
                    warnings.warn(warning.message, warning.category, stacklevel=3)
                except Warning:
                    # A promoted warning must not replace a pending solver error.
                    if succeeded:
                        raise
                finally:
                    if mu_query is not None:
                        mu_query.observe_replay(warning, offset, position)
    messages = tuple(str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning))
    return result, messages


def _check_nmf_output(values, quantity, stage, decomposition, dtype, units):
    """Check returned CD/MU results independently of sklearn's input checks."""
    array = np.asarray(values)
    if array.size >= 8192 and array.flags.forc:
        # For nonnegative native IEEE floats, unsigned bits sort in value
        # order. A maximum below +inf certifies the whole array in one pass.
        # Any sign bit (even -0) goes through the ordinary check below.
        if array.dtype == np.float32 and array.view(np.uint32).max() < 0x7f800000:
            return
        if array.dtype == np.float64 and array.view(np.uint64).max() < 0x7ff0000000000000:
            return
    if np.logical_and.reduce(np.isfinite(array), axis=None):
        return
    if stage == "query projection":
        advice = ("Try a float64 query in the original input units." if dtype == np.float32
                  else "Check that query and training units agree.")
    else:
        options = []
        if dtype == np.float32:
            options.append("float64 inputs")
        if units == "raw":
            options.append("nmf_input_scaling='training_mean'")
        advice = "Check the range of the training data."
        if options:
            advice += " Consider refitting and recalibrating with " + " or ".join(options) + "."
    raise FloatingPointError(
        f"{decomposition.solver.upper()} {stage} produced nonfinite {quantity} "
        f"(solver input dtype {dtype}, nmf_input_scaling='{units}'). {advice}"
    )


def _checked_training_error(error, X, W, decomposition, units, stage, recovery):
    kind = type(error)
    if kind is float or kind is np.float32 or kind is np.float64:
        finite = math.isfinite(error)
    else:
        finite = np.isfinite(error)
    if finite:
        return error
    # A final norm cannot repair earlier MU stopping comparisons. With
    # tol=0 the iteration budget is fixed. CD uses coordinate violations.
    projected = stage == "training projection"
    report_only = projected
    if not projected and type(decomposition.solver) is str:
        report_only = decomposition.solver == "cd"
        if decomposition.solver == "mu":
            # Caller-defined comparisons cannot establish a fixed budget.
            tol = decomposition.tol
            report_only = any(type(tol) is t for t in _REALS) and tol == 0
    if error == np.inf and report_only:
        corrected = recover_overflowed_norm(X, W, decomposition.components_)
        if corrected is not None:
            key = "training_projection" if projected else "factorization"
            recovery[key] = dict(original="+inf", method="scaled_float64",
                                 dtype=np.result_type(X, W, decomposition.components_).name,
                                 value=corrected)
            return corrected
    _check_nmf_output(error, "reconstruction error", stage, decomposition, X.dtype, units)


def _validated_svm_policy(value):
    policy = str.__str__(value) if isinstance(value, str) else None
    if policy not in ("direct", "recover"):
        raise ValueError("svm_policy must be 'direct' or 'recover'.")
    return policy


def _head_supports(method):
    """Use fitted capabilities until refit, including after set_params."""
    def check(estimator):
        if hasattr(estimator, "classifier_"):
            return hasattr(estimator.classifier_, method)
        classifier = estimator.classifier
        if not isinstance(classifier, str):
            return False
        if method == "predict_proba":
            return classifier in {"knn", "logistic"}
        return classifier in {"logistic", "linear_svm"}
    return check


class _AvailablePrediction:
    """Keep sklearn's fitted-head capability check inside warning ownership."""

    def __init__(self, method, capability):
        self._available = available_if(_head_supports(capability))(_guard_warning_state(method))
        update_wrapper(self, method)

    def __get__(self, instance, owner=None):
        if instance is None:
            # sklearn defers the capability check until the unbound call.
            return _guard_warning_state(self._available.__get__(None, owner))
        # Guard outside available_if, which translates predicate errors to
        # AttributeError. Contention must remain distinguishable from absence.
        with warning_state_guard():
            return self._available.__get__(instance, owner)


def _available_prediction(capability):
    return lambda method: _AvailablePrediction(method, capability)


_FITTED_HEAD = object()


def _head_guard(estimator, head):
    if head is _FITTED_HEAD:
        head = estimator.classifier_
    # sklearn validates dense inputs inside a warning context. Brute-force
    # neighbor reductions also set BLAS limits inside the query.
    return shared_state_guard() if knn_may_set_native_limits(head) else warning_state_guard()


@contextmanager
def _head_without_projection_capture(estimator, head, capture):
    token = _projection_record.set(None)
    output = capture if type(capture) is _ProjectionCapture and capture.fold_warnings is not None else None
    if output is not None:
        output.suspended = True
    try:
        with _head_guard(estimator, head):
            yield
        # Only a completed head consumed these coordinates successfully.
        if capture is not None and capture.estimator is estimator:
            capture.complete()
    finally:
        if output is not None:
            output.suspended = False
        _projection_record.reset(token)


def _head_query_scope(estimator, head=_FITTED_HEAD):
    binding = _projection_record.get()
    if binding is None or getattr(binding, "wrapped_mu", None) is not None:
        # A head can call this same NMF again. The wrapper receipt only
        # describes work during dispatch, including such an incidental query.
        return _head_guard(estimator, head)
    return _head_without_projection_capture(estimator, head, binding.capture)


def _knn_probabilities_preserve_labels(head, coordinates, probabilities):
    """Reuse stock KNN scores only away from uncertain weighted-vote ties.

    Callers own head-method qualification and their native fallback operation.
    Probability accumulation and native weighted voting can round differently.
    The conservative nonnegative-summation bound admits separated votes;
    uncertain votes require native prediction on the whole original batch.
    Float32 query or training geometry uses a float32 error bound.
    """
    if head.weights == "uniform":
        return True
    if head.weights != "distance" or not isinstance(coordinates, np.ndarray):
        return False
    train_dtype = getattr(getattr(head, "_fit_X", None), "dtype", None)
    single = coordinates.dtype == np.float32 or train_dtype == np.float32
    epsilon = np.finfo(np.float32 if single else np.float64).eps
    # Count in Python integers so the bound also covers narrow NumPy counts.
    product = (index(head.n_neighbors) + len(head.classes_) + 4) * epsilon
    guard = 32.0 * product / (1.0 - product) if product < .25 else np.inf
    largest = np.sort(probabilities, axis=1)[:, -2:]
    return (np.isfinite(probabilities).all()
            and not (probabilities < 0).any() and not (probabilities > 1).any()
            and not (largest[:, -1] - largest[:, 0] <= guard).any())


def _custom_attribute_lookup(owner):
    return (owner.__getattribute__ is not object.__getattribute__
            or any("__getattr__" in vars(base) for base in owner.__mro__))


_NAME_MISSING = object()


def _type_attribute(obj, name):
    """Find a special method in the type hierarchy, bypassing instance attributes."""
    for base in type(obj).__mro__:
        if name in vars(base):
            return vars(base)[name]
    return _NAME_MISSING


def _bind_attribute(attribute, instance):
    getter = _type_attribute(attribute, "__get__")
    if getter is _NAME_MISSING:
        return attribute
    return getter(attribute, instance, type(instance))


def _component_name_provider(owner):
    for base in owner.__mro__:
        namespace = vars(base)
        provider = namespace.get("get_feature_names_out", _NAME_MISSING)
        if (provider is not _NAME_MISSING and base is not _ClassifierComponentNames
                and not isinstance(provider, _InheritedNameRoute)
                and provider is not namespace.get("_snmf_mirrored_name_provider", _NAME_MISSING)):
            return provider
    return _NAME_MISSING


class _FallbackNameMethod:
    """Let Python handle instance shadowing and super() lookup."""

    def __init__(self, method):
        self.method = method

    @_guard_warning_state
    def __get__(self, instance, owner):
        mro = owner.__mro__
        if any("get_feature_names_out" in vars(base) for base in mro[mro.index(_ClassifierComponentNames) + 1:]):
            target = owner if instance is None else instance
            return super(_ClassifierComponentNames, target).get_feature_names_out
        if (instance is not None and _custom_attribute_lookup(owner)
                and _component_name_provider(owner) is _NAME_MISSING):
            # Let normal lookup finish, including a subclass that handles a
            # miss inside __getattribute__ before Python calls __getattr__.
            raise AttributeError("get_feature_names_out")
        return self.method.__get__(instance, owner)


class _InheritedNameRoute:
    """Continue at the next C3 entry, including when called via super()."""

    def __init__(self, declaring_class):
        self.declaring_class = declaring_class

    @_guard_warning_state
    def __get__(self, instance, owner):
        target = owner if instance is None else instance
        return super(self.declaring_class, target).get_feature_names_out


class _DataNameRoute(_InheritedNameRoute):
    """Give a trailing data provider native priority over instance attributes."""

    @staticmethod
    def _mutation(instance, name):
        provider = _component_name_provider(type(instance))
        operation = _type_attribute(provider, name)
        if operation is _NAME_MISSING:
            raise AttributeError(name)
        return _bind_attribute(operation, provider)

    def __set__(self, instance, value):
        self._mutation(instance, "__set__")(instance, value)

    def __delete__(self, instance):
        self._mutation(instance, "__delete__")(instance)


def _preserve_name_descriptor_precedence(cls):
    # An earlier stock fallback or inherited route can hide a trailing
    # provider's descriptor kind. Change only its instance-attribute priority.
    namespace = next(vars(base) for base in cls.__mro__ if "get_feature_names_out" in vars(base))
    first = namespace["get_feature_names_out"]
    mirrored = first is namespace.get("_snmf_mirrored_name_provider", _NAME_MISSING)
    if not mirrored and not isinstance(first, (_FallbackNameMethod, _InheritedNameRoute)):
        return
    provider = _component_name_provider(cls)
    data_provider = (_type_attribute(provider, "__set__") is not _NAME_MISSING
                     or _type_attribute(provider, "__delete__") is not _NAME_MISSING)
    if mirrored or (data_provider and _type_attribute(provider, "__get__") is _NAME_MISSING):
        # A setter/deleter without __get__ leaves direct reads to the instance
        # dictionary, while super() returns the provider itself. Expose the
        # actual object so both operations use Python's native lookup. On a
        # descendant, resolve the genuine C3 provider past any earlier mirror.
        if provider is _NAME_MISSING:
            provider = vars(_ClassifierComponentNames)["get_feature_names_out"]
        if first is not provider:
            cls.get_feature_names_out = provider
            cls._snmf_mirrored_name_provider = provider
        return
    if data_provider != isinstance(first, _DataNameRoute):
        route = _DataNameRoute if data_provider else _InheritedNameRoute
        cls.get_feature_names_out = route(cls)


class _ProviderOutputKeys:
    """Enable sklearn's native wrapping only for an independently supplied name provider."""

    def __init__(self, keys):
        self.keys = keys

    def __get__(self, instance, owner):
        if instance is None:
            return ()
        with warning_state_guard():
            if ("get_feature_names_out" in object.__getattribute__(instance, "__dict__")
                    or _component_name_provider(owner) is not _NAME_MISSING
                    or _custom_attribute_lookup(owner)):
                # sklearn checks availability on this instance before wrapping.
                return self.keys
            return ()


def _last_lookup_hook(cls):
    if any("__getattr__" in vars(base) for base in cls.__mro__):
        return "__getattr__"
    return "__getattribute__"


def _enable_stock_name_fallback(cls):
    """Offer stock names only after the final user-defined lookup declines."""
    if "transform" not in cls._sklearn_auto_wrap_output_keys or not _custom_attribute_lookup(cls):
        return
    hook_name = _last_lookup_hook(cls)
    current_hook = getattr(cls, hook_name)
    if getattr(current_hook, "_snmf_stock_name_fallback", None) is current_hook:
        return
    local_hook = vars(cls).get(hook_name, _NAME_MISSING)
    if local_hook is _NAME_MISSING:
        def call_user(self, name):
            return getattr(super(cls, self), hook_name)(name)
    elif type(local_hook) is FunctionType:
        call_user = local_hook
    else:
        def call_user(self, name):
            return _bind_attribute(local_hook, self)(name)

    def fallback(self, name):
        if type(name) is str and name != "get_feature_names_out":
            return call_user(self, name)
        # Inspect the spelling without invoking a str subclass's comparison.
        is_feature_name = str.__eq__("get_feature_names_out", name) is True
        with ExitStack() as ownership:
            if is_feature_name:
                ownership.enter_context(warning_state_guard())
            try:
                return call_user(self, name)
            except AttributeError:
                if not is_feature_name:
                    # Even a different spelling may run user code here.
                    ownership.enter_context(warning_state_guard())
                if name != "get_feature_names_out":
                    raise
                owner = type(self)
                # Let a more-derived hook see the miss. With no __getattr__,
                # re-raising also preserves the primary hook's original exception.
                if (getattr(owner, _last_lookup_hook(owner)) is not fallback
                        or "transform" not in owner._sklearn_auto_wrap_output_keys
                        or name in object.__getattribute__(self, "__dict__")
                        or _component_name_provider(owner) is not _NAME_MISSING):
                    raise
            return _ClassifierComponentNames.get_feature_names_out.__get__(self, owner)

    fallback._snmf_stock_name_fallback = fallback
    setattr(cls, hook_name, fallback)


class _ClassifierComponentNames:
    # The stock classifier publishes names but returns positional arrays.
    _sklearn_auto_wrap_output_keys = frozenset()

    def __init_subclass__(cls, **kwargs):
        use_provider_policy = (
            "auto_wrap_output_keys" not in kwargs and not cls._sklearn_auto_wrap_output_keys
        )
        # sklearn wraps only methods defined on the class being created. Keep
        # those wrappers available to subclasses that opt in or supply names
        # of their own, even when they inherit our transform methods.
        super().__init_subclass__(**kwargs)
        _preserve_name_descriptor_precedence(cls)
        if use_provider_policy:
            cls._sklearn_auto_wrap_output_keys = _ProviderOutputKeys(cls._sklearn_auto_wrap_output_keys)
        else:
            _enable_stock_name_fallback(cls)

    def __setstate__(self, state):
        # A decorator may install its hook after __init_subclass__ has run.
        if type(self) is not NMFClassifier:
            _enable_stock_name_fallback(type(self))
        return super().__setstate__(state)

    @_FallbackNameMethod
    @_guard_warning_state
    def get_feature_names_out(self, input_features=None):
        """Return the fitted coordinate names, validating any supplied input names."""
        check_is_fitted(self, "n_components_")
        return _generate_get_feature_names_out(self, self.n_components_, input_features)


class NMFClassifier(ClassifierMixin, _ClassifierComponentNames, TransformerMixin, _OutputOwnership, BaseEstimator):
    """Binary supervised NMF classifier with an overridable practical default.

    The default ``knn_policy=None`` retains stock KNN with a migration warning.
    Select ``"checked"`` for checked KNN or ``"auto"`` to apply checked voting
    only to KNN in a mixed classifier grid. Checked KNN accepts parallel projection
    and requires a serial Euclidean head with uniform or distance weights. Explicit
    ``"stock"`` retains legacy behavior, including possible distance errors.
    See the API guide for migration, tied distances and fitted policy.

    ``solver='spa'`` and ``screening='absolute'`` are practical starting defaults
    supported by the method, numerical and workload reassessment. They are not
    universal accuracy or timing winners. Choose ``solver='cd'``
    or ``solver='mu'``, or screening ``'percentile'``/``'none'``, explicitly to use
    another method.
    Rank, screening level and final classifier parameters still require
    data-specific tuning.
    Percentile screening expresses a relative feature budget; absolute
    screening uses a pooled-t cutoff with a data-dependent retained count.
    Use ``screening='none'`` for an unscreened comparison or to retain every
    supplied feature, including constants. Screening cutoffs are then unused;
    data, binary-label and factorization validation still apply. More features
    can increase downstream work and retain irrelevant information. Tune the
    unscreened representation independently using training data.
    Coordinate descent uses sklearn NMF with NNDSVDa initialization and Frobenius
    loss, matching the original scripts. Multiplicative updates use the same
    initialization and loss with sklearn's MU solver. New CD/MU fits default
    to ``nmf_input_scaling='training_mean'``. Fitting learns one mean from all
    entries of the screened training matrix, then fitting and projection divide
    their screened inputs by this mean. A common positive change in input units
    gives the same dimensionless solver inputs in exact arithmetic when the
    screen selects the same columns. All heads use the resulting coordinates.
    The classifier reports its basis and errors in the original feature units.
    Its nested sklearn ``decomposition_`` uses the fitted solver units, including
    its components, reconstruction error and direct transform/inverse transform.
    When a squared residual overflows during reporting, a verified replacement
    norm is used in those same units. Only recovered fits have
    ``reconstruction_error_recovery_``, with the original and corrected
    diagnostics by stage. Joint MU recovery requires ``tol=0``.
    Set ``nmf_input_scaling='raw'`` for the earlier input convention. SPA uses
    raw units with either setting.
    A fixed ``random_state`` does not guarantee identical CD/MU factors or
    predictions across numerical-library builds, backends or thread settings.
    CD/MU keep float32 for ordinary float32 training data. Their unit conversion
    uses float64 for a scale outside the normal float32 range and retries in
    float64 if conversion overflows or rounds a positive value to zero or a
    subnormal float32 value. Subnormal float64 results are checked against a
    reference computed in normal float64 units. A discrepancy above eight
    times float64 machine epsilon relative to the reference raises
    ``FloatingPointError``. This check covers the training mean, converted
    solver inputs, restored classifier basis and reconstruction errors. Using float64
    for both training and prediction can improve agreement at additional cost, without
    guaranteeing identical results or better classification accuracy.
    When query and fitted-basis dtypes differ, projection uses float64 without
    narrowing either array. A temporary estimator holds any widened basis;
    the fitted basis and training coordinates retain their original values and
    dtypes. Matching dtypes retain their output dtype when the unit conversion
    fits that precision. Mixed-dtype
    coordinates can differ from those obtained by explicitly downcasting a query.

    ``classifier='knn'`` retains the original final classifier.
    ``knn_normalization='none'`` preserves its original metric. Optional ``'sd'``
    divides each coordinate by its training-fitted standard deviation without
    centering, using ``StandardScaler(with_mean=False)``. Constant/nearconstant
    coordinates follow sklearn's scale fallback. This changes the KNN metric;
    it does not change ``transform`` or ``training_coordinates_``. The fitted
    scaler and KNN are stored in a ``classifier_`` pipeline with steps ``'scale'``
    and ``'knn'``. This option is validated but unused by the other heads.

    ``knn_n_jobs=1`` gives each newly fitted KNN one query worker, including
    inside a parallel cross-validation call. For other values, including ``None``,
    pin ``knn_policy="stock"`` to keep stock behavior without a warning. With ``knn_n_jobs=2`` and
    ordinary Joblib settings, a stock tree uses two Loky workers. With
    ``knn_n_jobs=None``, the head inherits Joblib's worker count. Use
    ``joblib.parallel_config(backend="loky", n_jobs=2)`` to select two
    process workers for such a head. Changes take effect on the next fit.

    KNN ``weights='uniform'`` gives selected neighbors equal votes; optional
    ``'distance'`` uses inverse distances when nearer observations should have
    more influence. If selected neighbors include zero-distance matches, those
    matches vote equally and other selected neighbors have zero weight.
    This can change probabilities and labels and emphasize very close noisy
    points; compare weighting and coordinate metrics on training-only CV.
    ``None`` also means uniform weighting. For callable weights, pin ``knn_policy="stock"`` to avoid the warning.
    It receives distances and returns same-shaped weights. It can forgo shared-neighbor acceleration
    and must be serializable when saving the model. These choices affect KNN
    only and take effect on refit.

    The optional
    ``classifier='logistic'`` extension standardizes the NMF coordinates using
    training means and standard deviations, then fits L2-regularized logistic
    regression with sklearn's LBFGS solver. ``logistic_C`` is the inverse
    regularization strength; ``logistic_class_weight`` accepts ``None``,
    ``'balanced'``, or a dictionary of class weights. These parameters affect
    only logistic regression. ``n_neighbors`` and ``weights`` affect only KNN.
    The scaler and final estimator are stored in ``classifier_`` as a pipeline
    with steps ``'scale'`` and ``'logistic'`` when logistic regression is used.

    ``classifier='linear_svm'`` fits a linear SVM on the unscaled coordinates,
    using ``LinearSVC(penalty='l2', loss='squared_hinge', dual=False)``.
    ``svm_C``, ``svm_max_iter``, ``svm_tol`` and ``svm_class_weight`` affect only
    this head. C interacts with the coordinate units; no hidden scaler or
    probability calibration is fitted. ``decision_function`` returns real
    margins oriented toward ``classes_[1]``; an exact zero predicts
    ``classes_[0]``. ``predict_with_decision_function`` shares one projection
    between labels and margins. Probability methods are unavailable for SVM,
    and a non-None ``decision_threshold`` is rejected before factorization.

    ``svm_policy='direct'`` checks the native fit and keeps its coefficients.
    The default ``'recover'`` also attempts bounded refinement of flagged
    fits under the same weighted loss and penalized intercept. A verified
    correction can change margins and predictions. ``svm_diagnostics_`` on the
    fitted model and its head records the coefficient source, triggers, native
    iterations and any additional steps at fit time. For a repair attempt,
    ``repair_shape`` gives positive-weight rows and the number of parameters
    including the penalized intercept. Manually editing or
    refitting the exposed head can make this record stale. Native warnings
    and unresolved checks exclude the fit from selection. Passing a check
    does not certify optimality or guarantee labels at near ties. Fix the
    policy before CV, use consistent training and prediction units and
    recalibrate C on training data whenever those units change.

    ``decision_threshold=None`` uses the fitted classifier's decision rule.
    For extreme queries the stock Euclidean KNN path checks neighbor
    order on the stored coordinates. Exact distance ties on checked rows
    use training order. A strict weighted majority can have a probability
    that rounds to 0.5. An explicit threshold predicts ``positive_label`` when its
    probability is strictly greater than the threshold; equality is negative.
    ``positive_label=None`` uses the second class in ``classes_``. Thresholds
    lie in [0, 1], with the exact ``np.nextafter(0.0, -np.inf)`` sentinel also
    accepted for an all-positive rule. A threshold of 1 is all-negative.
    Probabilities are unchanged. No threshold is learned by this estimator:
    choose it on training/calibration data, never on test data. The fitted
    policy is stored in ``decision_threshold_`` and ``positive_label_``;
    changing constructor parameters takes effect on the next fit.
    ``positive_label`` affects probability-threshold decisions only. In
    particular, it does not reverse SVM margins or its zero-threshold rule.

    ``projection_solver``, ``projection_workers``, ``projection_batch_size``
    and ``projection_native_threads`` configure SPA's fixed-basis prediction
    projection (and training reprojection when requested). The default ``'auto'``
    uses guarded batching. Optional ``'qr'`` shares a QR reduction and solves
    the reduced NNLS problems with public SciPy, preserving the original
    objective and leaving SPA basis fitting unchanged. It retains range,
    conditioning and original-space qualification guards with public fallback;
    its cost depends on the workload. SPA checks SciPy NNLS results in
    basis fitting and projection. Selected problems receive bounded exact
    refinement. Outside exact refinement a failed check permits one
    checked BVLS retry. See ``FeatureSPA`` for the numerical
    limits, iteration-cap semantics and process-pool behavior. These controls are
    validated but unused by CD and MU. Unlike the fitted decision policy,
    projection execution settings may be changed without refitting.

    All other constructor parameter changes take effect on the next fit,
    including ``max_iter``, ``tol``, head settings and KNN normalization.
    Prediction uses the saved feature mask, decomposition and classifier;
    ``get_params()`` can describe settings queued for a future fit. Saving and
    loading with the same implementation and dependencies preserves both the
    constructor settings and fitted objects and
    does not perform a pending refit. This excludes direct mutation of fitted
    internals or stateful custom callables. Standalone ``FeatureSPA`` differs:
    its ``nnls_max_iter`` also affects subsequent transforms without refitting.

    ``mu_projection='auto'`` (the default) resolves to ``'rowwise'`` for MU
    and no MU projection policy for SPA/CD. Explicit ``'batch'`` retains MU's
    shared query-batch stopping rule. ``'rowwise'`` gives each observation its own initialization and
    stopping decision, with float64 working arithmetic for ordinary projection and guarded numerical
    recovery. It preserves the fixed-basis Frobenius objective and projection
    output dtype, but changes numerical coordinates and can cost more time.
    Choose it when observations may be predicted individually or in different
    batches. It removes shared stopping, not every possible floating-point
    difference across batch shapes. ``mu_projection_`` records the fitted
    policy for MU and is ``None`` for other solvers; ``'rowwise'`` requires MU.
    This policy changes only on refit. Current-format persistence retains the
    fitted policy. Joint factorization is unchanged. Explicitly combine rowwise
    projection with ``training_coordinates='transform'`` to use the same
    projection policy for classifier-training and query coordinates.

    ``training_coordinates='auto'`` uses fixed-basis ``'transform'`` coordinates
    for SPA and the historical ``'fit_transform'`` coordinates for CD and MU.
    Explicit ``'fit_transform'`` also uses fixed-basis coordinates for SPA;
    CD and MU retain their factorization coordinates in that mode.
    ``'transform'`` reprojects training data against the fitted basis using the
    same operation as prediction. ``training_coordinates_mode_`` records the
    resolved fitted choice; ``training_coordinates_`` holds the actual array.
    Changing this parameter takes effect on the next fit, not prediction.

    ``fit_transform(X, y)`` fits the complete classifier and returns projected
    training coordinates. For the standard SPA classifier it returns an
    independent copy of the coordinates already computed during fit, avoiding
    a second NNLS projection. Other solvers and custom transform implementations
    call ``transform(X)`` after fitting. Labels are required. These coordinates can
    differ from ``training_coordinates_`` when the head uses CD/MU factorization
    coordinates. The method does not change the training-coordinate
    policy. Only paths that call ``transform`` perform an additional projection.

    No operation on test data refits
    the screening or basis. ``components_`` is padded with zeros to the original
    feature count; ``selected_components_`` contains only retained columns.
    Fit times exclude tuning; callers must separately record search costs.
    The default iteration cap is 20,000 for CD/MU and SPA's public NNLS solves.
    SPA may first make a bounded batched attempt, then pass the original cap
    to SciPy fallback; this is not a shared total-work budget. Batched pivot
    rounds and SciPy iterations are different units. Converged routines can
    terminate earlier. CD uses sklearn's stopping criterion for fitting and
    projection. MU uses sklearn's shared stopping criterion for fitting and
    explicit batch projection; default rowwise MU projection checks residual
    improvement per observation.
    Identical tolerances do not imply identical
    numerical accuracy. SPA's NNLS routine does not use ``tol``. Increasing the
    cap can change a previously truncated fit without changing its objective
    or stopping tolerance.

    ``n_iter_`` records CD/MU factorization iterations or SPA's anchor count,
    not prediction or NNLS iterations. ``classifier_n_iter_`` records
    logistic regression/SVM iterations, or is ``None`` for KNN. ``converged_`` and
    ``convergence_warnings_`` include factorization, training projection, and
    classifier fitting; classifier-specific diagnostics are also available as
    ``classifier_converged_`` and ``classifier_convergence_warnings_``.
    For stages that return successfully, these flags indicate the absence of
    a captured sklearn ``ConvergenceWarning``; other warning categories do not
    determine them. They do not independently certify stationarity, KKT
    conditions, global optimality or agreement across environments. A skipped
    training projection has ``training_projection_converged_=None``. For an
    already fitted estimator, prediction leaves learned parameters and
    model-owned inference state unchanged. Explicit QR calls and batched
    checked KNN predictions can use external weak caches for basis factors,
    spatial indexes and retained row positions. These caches are omitted when saving
    the estimator. Evaluation reports contain call-local
    projection diagnostics; ``last_transform_*`` attributes are no longer written
    on the model. A failed prediction does not change the fit's ``converged_``.
    Third-party query counters may still change. If another thread owns shared
    warning or native-limit state needed by this call, the call raises
    ``ConcurrentOperationError``. Nested calls on the owning
    thread are supported. Use separate processes for concurrent evaluations.
    """

    def __init_subclass__(cls, **kwargs):
        original = declared_training_transform(cls)
        super().__init_subclass__(**kwargs)
        observe_subclass_training_transform(cls, NMFClassifier, original)

    def __init__(self, n_components=2, *, solver="spa", screening="absolute", percentile=10.0,
                 score_threshold=2.0, n_neighbors=5, weights="uniform", max_iter=20000,
                 tol=1e-4, random_state=None, training_coordinates="auto",
                 mu_projection="auto", nmf_input_scaling="training_mean",
                 classifier="knn", knn_normalization="none", knn_n_jobs=1,
                 knn_policy=None,
                 logistic_C=1.0, logistic_max_iter=1000,
                 logistic_tol=1e-4, logistic_class_weight=None,
                 svm_C=1.0, svm_max_iter=20000, svm_tol=1e-5,
                 svm_class_weight=None, svm_policy="recover",
                 decision_threshold=None, positive_label=None,
                 projection_solver="auto", projection_workers=1,
                 projection_batch_size=256, projection_native_threads=1):
        if type(self) is not NMFClassifier:
            _enable_stock_name_fallback(type(self))
        self.n_components = n_components
        self.solver = solver
        self.screening = screening
        self.percentile = percentile
        self.score_threshold = score_threshold
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.training_coordinates = training_coordinates
        self.mu_projection = mu_projection
        self.nmf_input_scaling = nmf_input_scaling
        self.classifier = classifier
        self.knn_normalization = knn_normalization
        self.knn_n_jobs = knn_n_jobs
        self.knn_policy = knn_policy
        self.logistic_C = logistic_C
        self.logistic_max_iter = logistic_max_iter
        self.logistic_tol = logistic_tol
        self.logistic_class_weight = logistic_class_weight
        self.svm_C = svm_C
        self.svm_max_iter = svm_max_iter
        self.svm_tol = svm_tol
        self.svm_class_weight = svm_class_weight
        self.svm_policy = svm_policy
        self.decision_threshold = decision_threshold
        self.positive_label = positive_label
        self.projection_solver = projection_solver
        self.projection_workers = projection_workers
        self.projection_batch_size = projection_batch_size
        self.projection_native_threads = projection_native_threads

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        # Observe ordinary diagnostic publications, including repeated writes
        # of the same value. The capture is masked inside stock work and heads.
        if type(name) is str and name in _PUBLIC_PROJECTION_FIELDS:
            binding = _projection_record.get()
            capture = binding.capture if binding is not None else None
            if capture is not None and capture.estimator is self:
                capture.public_diagnostics_written = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        tags.classifier_tags.multi_class = False
        return tags

    @_guard_warning_state
    @_projection_operation
    def fit(self, X, y):
        return self._fit(X, y)

    @_projection_operation
    def fit_transform(self, X, y=None, **fit_params):
        """Fit the classifier and return its fixed-basis training representation.

        Standard SPA fits already compute that representation. Return a copy
        without projecting again; preserve fit/transform delegation for other
        solvers, subclasses and overridden transform methods.
        """
        if (type(self) is not NMFClassifier or self.solver != "spa"
                or not _has_own_transform(self)):
            delegate = super().fit_transform
            if not fit_params and _stock_classifier_delegation(self, delegate):
                scope = _ProjectionScope(self, {}, _CLASSIFIER_FIT, _CLASSIFIER_TRANSFORM)
                return scope.run(delegate, X, y)
            return delegate(X, y, **fit_params)
        # Match TransformerMixin's label and fit-parameter delegation, including
        # the existing TypeError for missing labels or unsupported parameters.
        counts = {}
        inputs = (X,) if y is None else (X, y)
        fitted = _with_projection_counts(counts, self, _CLASSIFIER_FIT, self.fit, *inputs, **fit_params)
        transform = fitted.transform
        if (fitted is self and type(self) is NMFClassifier and _is_own_transform(self, transform)
                and type(self.decomposition_) is FeatureSPA
                and self.training_coordinates_mode_ == "transform"):
            return self.training_coordinates_.copy()
        return _with_projection_counts(counts, self, _CLASSIFIER_TRANSFORM, transform, X)

    def __getstate__(self):
        state = super().__getstate__()
        if type(state) is not dict:
            return state
        # A checked fit already carries its own marker. Otherwise a reader
        # predating KNN policies could silently lose the next fit's choice.
        active = state.get("knn_policy_")
        if type(active) is str and active == "checked":
            return state
        pending = option_text(state.get("knn_policy"))
        if type(pending) is str and pending in ("checked", "auto"):
            from ._knn_policy import _PendingKNNPolicy
            return _PendingKNNPolicy(state)
        return state

    def __setstate__(self, state):
        policy_fields = ("knn_policy", "knn_backend", "knn_policy_", "knn_backend_", "_knn_state_version")
        if isinstance(state, dict) and not any(name in state for name in policy_fields):
            # Only states predating both policy parameters receive legacy defaults.
            basis = state.get("decomposition_")
            if basis is not None and "_classifier_knn_policy" in vars(basis):
                raise ValueError("Current fit is missing its fitted KNN policy.")
            state = {**state, "knn_policy": "stock"}
            if "classifier_" in state:
                state.update(knn_policy_="stock", knn_backend_="portable", _knn_state_version=1)
        # Earlier constructors always fitted heads with n_jobs=None. Preserve
        # that setting on clone/refit and leave any edited fitted head intact.
        if isinstance(state, dict) and "knn_n_jobs" not in state:
            state = {**state, "knn_n_jobs": None}
        # A pre-qualification fit has no diagnostic evidence. Preserve its
        # coefficients and require an explicit opt-in to repair on refit.
        if isinstance(state, dict) and "svm_policy" not in state:
            state = {**state, "svm_policy": "direct"}
        # States written before the unit policy fitted every CD/MU in raw
        # units. Preserve both that fit and the historical choice on refit.
        if isinstance(state, dict) and _NMF_UNIT_FIELDS.isdisjoint(state):
            state = {**state, "nmf_input_scaling": "raw"}
            if "classifier_" in state:
                state.update(nmf_input_scaling_="raw", nmf_input_scale_=1.0)
        super().__setstate__(state)

    def _fit_with_screening(self, X, y, selector):
        """Reuse a selector fitted on this training fold by the study runner.

        This private entry point does not fit or select features globally. The
        caller owns the fold/data binding and counts screening computation once.
        """
        # A study fit starts a fresh projection operation for this fold.
        with warning_state_guard():
            return _ProjectionScope(self, None).run(
                lambda: self._fit(X, y, prepared_selector=selector))

    def _fit(self, X, y, prepared_selector=None):
        _clear_fitted_attributes(self)
        try:
            return self._fit_impl(X, y, prepared_selector)
        except Exception:
            _clear_fitted_attributes(self)
            raise

    def _fit_impl(self, X, y, prepared_selector=None):
        start = time.perf_counter()
        threshold = self.decision_threshold
        if threshold is not None and (
                isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
                or not np.isfinite(threshold)
                or (threshold < 0 and threshold != np.nextafter(0.0, -np.inf))
                or threshold > 1.0):
            raise ValueError("decision_threshold must be None, finite in [0, 1], or np.nextafter(0.0, -np.inf).")
        projection_settings = self._projection_settings()
        projection_counts = getattr(projection_settings, "counts", None)
        if self.solver not in {"cd", "spa", "mu"}:
            raise ValueError("solver must be 'cd', 'spa', or 'mu'.")
        option = self.nmf_input_scaling
        input_scaling = str.__str__(option) if isinstance(option, str) else None
        if input_scaling not in {"raw", "training_mean"}:
            raise ValueError("nmf_input_scaling must be 'raw' or 'training_mean'.")
        if self.solver == "spa":
            input_scaling = "raw"
        if not isinstance(self.mu_projection, str) or self.mu_projection not in {"auto", "batch", "rowwise"}:
            raise ValueError("mu_projection must be 'auto', 'batch', or 'rowwise'.")
        if self.mu_projection == "rowwise" and self.solver != "mu":
            raise ValueError("mu_projection='rowwise' requires solver='mu'.")
        mu_projection_mode = None
        if self.solver == "mu":
            mu_projection_mode = "rowwise" if self.mu_projection == "auto" else self.mu_projection
        if self.screening not in {"percentile", "absolute", "none"}:
            raise ValueError("screening must be 'percentile', 'absolute', or 'none'.")
        if (not isinstance(self.training_coordinates, str)
                or self.training_coordinates not in {"auto", "fit_transform", "transform"}):
            raise ValueError("training_coordinates must be 'auto', 'fit_transform', or 'transform'.")
        training_coordinates_mode = self.training_coordinates
        if self.solver == "spa":
            # FeatureSPA.fit_transform uses the same fixed-basis NNLS map.
            # Resolve all public SPA modes to that map and account for its
            # one training projection separately from anchor/basis fitting.
            training_coordinates_mode = "transform"
        elif training_coordinates_mode == "auto":
            training_coordinates_mode = "fit_transform"
        if not isinstance(self.classifier, str) or self.classifier not in {"knn", "logistic", "linear_svm"}:
            raise ValueError("classifier must be 'knn', 'logistic', or 'linear_svm'.")
        if (not isinstance(self.knn_normalization, str)
                or self.knn_normalization not in {"none", "sd"}):
            raise ValueError("knn_normalization must be 'none' or 'sd'.")
        policy, backend = fit_policy(self)
        knn_n_jobs = self.knn_n_jobs
        if self.classifier == "knn" and knn_n_jobs is not None:
            knn_n_jobs = knn_worker_count(knn_n_jobs)
            if knn_n_jobs == 0:
                raise ValueError("knn_n_jobs must be None or a nonzero integer.")
        if self.classifier == "linear_svm" and threshold is not None:
            raise ValueError("decision_threshold requires probabilities and is unavailable for linear_svm.")
        if self.classifier == "linear_svm":
            svm_policy = _validated_svm_policy(self.svm_policy)
        if self.classifier in {"logistic", "linear_svm"}:
            prefix = "logistic" if self.classifier == "logistic" else "svm"
            for name in (f"{prefix}_C", f"{prefix}_tol"):
                value = getattr(self, name)
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive.")
            iterations = getattr(self, f"{prefix}_max_iter")
            if (isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Integral)
                    or iterations < 1):
                raise ValueError(f"{prefix}_max_iter must be a positive integer.")
            class_weight = getattr(self, f"{prefix}_class_weight")
            if isinstance(class_weight, dict):
                for value in class_weight.values():
                    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                        raise ValueError(f"{prefix}_class_weight values must be finite and nonnegative.")
            elif class_weight is not None and not (
                    isinstance(class_weight, str) and class_weight == "balanced"):
                raise ValueError(f"{prefix}_class_weight must be None, 'balanced', or a dictionary.")
        _check_input_features(self, X, reset=True)
        # A caller-supplied selector can carry its own named training schema.
        # Give that selector the actual columns when it validates this fold.
        named_selector_X = (X if type(prepared_selector) is BinaryScreening
                            and hasattr(prepared_selector, "feature_names_in_") else None)
        X, y, classes, counts = _binary_data(X, y)
        positive_label = self.positive_label
        positive_index = 1
        if positive_label is not None:
            if not np.isscalar(positive_label):
                raise ValueError("positive_label must be one of the two training classes.")
            _validate_class_label(positive_label)
            matches = [i for i, label in enumerate(classes) if label == positive_label]
            if len(matches) != 1:
                raise ValueError("positive_label must be one of the two training classes.")
            positive_index = matches[0]
        if self.classifier == "knn":
            neighbors = self.n_neighbors
            if policy == "checked":
                from ._knn_policy import checked_neighbor_count

                neighbors = checked_neighbor_count(neighbors)
            if isinstance(neighbors, bool) or not isinstance(neighbors, Integral) or not 1 <= neighbors <= X.shape[0]:
                raise ValueError("n_neighbors must be a positive integer no larger than the training sample count.")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        if not isinstance(self.tol, Real) or not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be finite and nonnegative.")
        stage = time.perf_counter()
        if self.screening == "none":
            if prepared_selector is not None:
                raise ValueError("A prepared selector requires screening to be enabled.")
            selector = None
            selected_features = np.arange(X.shape[1])
            X_selected = X
        else:
            if prepared_selector is None:
                selector = BinaryScreening(self.screening, self.percentile, self.score_threshold)
                X_selected = selector.fit_transform(X, y)
            else:
                selector = prepared_selector
                if type(selector) is not BinaryScreening:
                    raise TypeError("The prepared selector must be a fitted BinaryScreening instance.")
                check_is_fitted(selector, "support_")
                if (selector.screening != self.screening or selector.percentile != self.percentile
                        or selector.score_threshold != self.score_threshold
                        or selector.n_samples_seen_ != len(y)
                        or not np.array_equal(_label_values(selector.classes_), _label_values(classes))
                        or not np.array_equal(selector.class_counts_, counts)):
                    raise ValueError("Prepared screening does not match this training fold or estimator.")
                X_selected = selector.transform(X if named_selector_X is None else named_selector_X)
            # Global pandas output can wrap the selector result. The internal
            # factorization and subsequent projections use positional values.
            X_selected = np.asarray(X_selected)
            selected_features = selector.get_support(indices=True)
        screen_seconds = time.perf_counter() - stage
        if isinstance(self.n_components, bool) or not isinstance(self.n_components, Integral):
            raise _nmf_rank_error(None, *X_selected.shape)
        rank = self.n_components
        if not 1 <= rank <= min(X_selected.shape):
            raise _nmf_rank_error(rank, *X_selected.shape)
        if not np.any(X_selected):
            raise ValueError("Factorization requires at least one positive training value.")
        if self.solver in {"cd", "mu"}:
            decomposition = NMF(n_components=self.n_components, init="nndsvda", solver=self.solver,
                                beta_loss="frobenius",
                                max_iter=self.max_iter, tol=self.tol, random_state=self.random_state)
        else:
            decomposition = FeatureSPA(
                n_components=self.n_components, nnls_max_iter=self.max_iter,
                **projection_settings)
        # The head is fitted and queried on positional component coordinates.
        decomposition.set_output(transform="default")
        stage = time.perf_counter()
        input_scale = 1.0
        if input_scaling == "training_mean":
            input_scale = training_mean(X_selected)
            X_selected = convert_units(X_selected, input_scale)
        recovery = {}
        if self.solver == "spa":
            # Calling fit_transform here would already project training data.
            # Fit only the anchors/basis, then project once in the stage below.
            _, fitting_warnings = _record_warnings(lambda: _with_projection_counts(
                projection_counts or None, decomposition, _SPA_FIT, decomposition.fit, X_selected))
        else:
            def factorize():
                # Check the joint W even when a training projection will replace it.
                # A norm can overflow independently of either factor.
                joint = decomposition.fit_transform(X_selected)
                _check_nmf_output(joint, "coordinates (W)", "factorization", decomposition,
                                  X_selected.dtype, input_scaling)
                _check_nmf_output(decomposition.components_, "basis entries (H)", "factorization",
                                  decomposition, X_selected.dtype, input_scaling)
                decomposition.reconstruction_err_ = _checked_training_error(
                    decomposition.reconstruction_err_, X_selected, joint, decomposition, input_scaling,
                    "factorization", recovery)
                return joint

            W, fitting_warnings = _record_warnings(factorize)
        factorization_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        projection_warnings = ()
        training_coverage = None
        if training_coordinates_mode == "transform":
            projection_transform = transform_mu_rowwise if mu_projection_mode == "rowwise" else transform_mu

            def project_training():
                nonlocal training_coverage
                scope = _projection_warning_coverage() if type(decomposition) is FeatureSPA else nullcontext()
                with scope as training_coverage:
                    coordinates = _project_coordinates(projection_transform, decomposition, X_selected,
                                                       projection_counts or None)
                    if type(decomposition) is NMF:
                        _check_nmf_output(coordinates, "coordinates", "training projection",
                                          decomposition, X_selected.dtype, input_scaling)
                    return coordinates

            W, projection_warnings = _record_warnings(project_training)
        training_projection_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        y = _label_values(y)
        if self.classifier == "knn":
            weights = option_text(self.weights) if policy == "checked" else self.weights
            classifier = KNeighborsClassifier(n_neighbors=neighbors, weights=weights, n_jobs=knn_n_jobs,
                                               algorithm="brute" if policy == "checked" else "auto")
            if knn_n_jobs is not None:
                classifier._snmf_knn_n_jobs = knn_n_jobs
            if self.knn_normalization == "sd":
                classifier = Pipeline([
                    ("scale", StandardScaler(with_mean=False).set_output(transform="default")),
                    ("knn", classifier),
                ])
            classifier.fit(W, y)
            if (policy == "checked" and W.shape[1] == 2 and
                    8192 <= len(X) <= 65536 and neighbors <= 64):
                from ._checked_index import Boxes

                head = classifier if self.knn_normalization == "none" else classifier[-1]
                try:
                    self._checked_index_ = Boxes.build(head._fit_X)
                except Exception as exc:
                    raise CheckedKNNError("Could not build the checked KNN index.") from exc
            classifier_warnings = ()
            classifier_n_iter = None
        elif self.classifier == "logistic":
            # Both sklearn parameterizations default to unit regularization.
            # Keep the native C arithmetic for every other strength.
            logistic_c = self.logistic_C
            strength = {"C": logistic_c}
            if (type(logistic_c) is float or type(logistic_c) is int) and logistic_c == 1:
                strength = {}
            classifier = Pipeline([
                ("scale", StandardScaler().set_output(transform="default")),
                ("logistic", LogisticRegression(
                    **strength, solver="lbfgs", max_iter=self.logistic_max_iter,
                    tol=self.logistic_tol, class_weight=self.logistic_class_weight,
                    random_state=self.random_state)),
            ])
            _, classifier_warnings = _record_warnings(lambda: classifier.fit(W, y))
            classifier_n_iter = classifier.named_steps["logistic"].n_iter_.copy()
        else:
            classifier = LinearSVC(
                C=self.svm_C, penalty="l2", loss="squared_hinge", dual=False,
                max_iter=self.svm_max_iter, tol=self.svm_tol,
                class_weight=self.svm_class_weight, random_state=self.random_state)

            _, native = _record_warnings(lambda: classifier.fit(W, y))
            _, checks = _record_warnings(
                lambda: check_svm(classifier, W, y, policy=svm_policy, warned=bool(native)))
            classifier_warnings = native + checks
            classifier_n_iter = int(classifier.n_iter_)
            if hasattr(classifier, "svm_diagnostics_"):
                self.svm_diagnostics_ = classifier.svm_diagnostics_
        classifier_seconds = time.perf_counter() - stage
        selected_basis = decomposition.components_
        if input_scaling == "training_mean":
            selected_basis = convert_units(selected_basis, input_scale, restore=True)
        components = np.zeros((self.n_components, X.shape[1]), dtype=np.float64)
        components[:, selected_features] = selected_basis
        self.n_features_in_ = X.shape[1]
        self.n_samples_seen_ = X.shape[0]
        self.classes_ = classes
        self.class_counts_ = counts
        self.decision_threshold_ = None if threshold is None else float(threshold)
        self.positive_label_ = classes[positive_index]
        self.positive_class_index_ = positive_index
        self.selector_ = selector
        if selector is not None and hasattr(self, "feature_names_in_"):
            # The public selector consumes the same raw columns as this model.
            # A fold cache may retain the supplied selector for another fit.
            if selector is prepared_selector:
                self.selector_ = copy(selector)
            self.selector_.feature_names_in_ = self.feature_names_in_.copy()
        self.decomposition_ = decomposition
        self.nmf_input_scaling_ = input_scaling
        self.nmf_input_scale_ = input_scale
        self.classifier_ = classifier
        self.knn_n_jobs_ = knn_n_jobs if self.classifier == "knn" else None
        if policy == "checked":
            decomposition._classifier_knn_policy = _CheckedFit(policy, backend)
        self._knn_state_version = 1
        self.knn_policy_ = policy
        self.knn_backend_ = backend
        self.knn_normalization_ = self.knn_normalization if self.classifier == "knn" else None
        self.selected_features_ = selected_features
        self.n_features_selected_ = selected_features.size
        self.selected_components_ = (selected_basis.copy() if selected_basis is decomposition.components_
                                     else selected_basis)
        self.components_ = components
        self.n_components_ = int(self.n_components)
        self.n_iter_ = decomposition.n_iter_
        self.factorization_reconstruction_err_ = decomposition.reconstruction_err_
        self.reconstruction_err_ = (reconstruction_error(X_selected, W, decomposition.components_)
                                    if training_coordinates_mode == "transform"
                                    else decomposition.reconstruction_err_)
        if training_coordinates_mode == "transform" and type(decomposition) is NMF:
            self.reconstruction_err_ = _checked_training_error(
                self.reconstruction_err_, X_selected, W, decomposition, input_scaling,
                "training projection", recovery)
        if recovery:
            self.reconstruction_error_recovery_ = recovery
        if input_scaling == "training_mean":
            self.factorization_reconstruction_err_ = original_error(self.factorization_reconstruction_err_, input_scale)
            self.reconstruction_err_ = original_error(self.reconstruction_err_, input_scale)
        self.classifier_convergence_warnings_ = classifier_warnings
        self.classifier_converged_ = not classifier_warnings
        self.classifier_n_iter_ = classifier_n_iter
        self.factorization_convergence_warnings_ = fitting_warnings
        self.factorization_converged_ = not fitting_warnings
        if training_coverage is not None:
            receipt = training_coverage.state
            field = "training_projection_worker_warning_coverage_"
            if type(self) is not NMFClassifier:
                # A subclass can publish its own diagnostic after super().fit.
                # Retain the package observation with the basis that produced it.
                decomposition._classifier_training_warning_coverage = receipt
            if type(self) is NMFClassifier or (
                    getattr_static(type(self), field, _MISSING_FIT_RECEIPT) is _MISSING_FIT_RECEIPT
                    and getattr_static(type(self), "__setattr__") is NMFClassifier.__setattr__
                    and getattr_static(type(self), "__delattr__") is object.__delattr__
                    and type(getattr_static(type(self), "__dict__", None)) is GetSetDescriptorType
                    and field not in object.__getattribute__(self, "__dict__")):
                self.training_projection_worker_warning_coverage_ = receipt
        self.training_projection_convergence_warnings_ = projection_warnings
        self.training_coordinates_mode_ = training_coordinates_mode
        self.mu_projection_ = mu_projection_mode
        self.training_projection_performed_ = training_coordinates_mode == "transform"
        self.training_projection_converged_ = (not projection_warnings
                                              if self.training_projection_performed_ else None)
        self.convergence_warnings_ = fitting_warnings + projection_warnings + classifier_warnings
        self.converged_ = not self.convergence_warnings_
        self.training_coordinates_ = W.copy()
        self.fit_times_ = {"screening": screen_seconds, "factorization": factorization_seconds,
                           "training_projection": training_projection_seconds, "classifier": classifier_seconds,
                           "total": time.perf_counter() - start}
        return self

    def _projection_settings(self):
        settings = dict(
            projection_solver=self.projection_solver,
            projection_workers=self.projection_workers,
            projection_batch_size=self.projection_batch_size,
            projection_native_threads=self.projection_native_threads)
        counts = _current_projection_counts(self)
        validate_projection_parameters(**settings, _counts=counts)
        if counts:
            settings = _ProjectionSettings(settings)
            settings.counts = counts
        return settings

    def _validate_fitted_labels(self):
        """Check saved label values without consulting queued constructor policy."""
        for classes in (getattr(self, "classes_", None),
                        getattr(self.classifier_, "classes_", None)):
            if classes is not None:
                _validate_class_labels(classes)
        _validate_class_label(getattr(self, "positive_label_", None))

    @_projection_operation
    def transform(self, X):
        binding = _projection_record.get()
        capture = binding.capture if binding is not None else None
        returned_output_only = capture is not None and capture.returned_output_only
        diagnostics = token = None
        if capture is not None and capture.estimator is self:
            if binding.single_transform:
                # Claim before fitted-state hooks; output-name callbacks can
                # also run after this method returns.
                binding.capture = None
            token = _projection_record.set(None)
        # The live transform masks its binding, including during warning
        # replay. A saved copy of the public prediction or conversion context must respect
        # that same mask. The local capture still receives this operation.
        output = capture if token is not None and type(binding) is _FoldProjectionBinding else None
        if output is not None:
            output.suspended = True
        start = None
        try:
            if token is not None:
                diagnostics = capture.record if binding.single_transform else capture.direct_transform_record()
            check_is_fitted(self, "classifier_")
            if diagnostics is not None:
                # Snapshot only when a later attempt would overwrite a
                # transform completed in this same public method call.
                if capture.last_completed is diagnostics:
                    capture.last_completed = diagnostics.copy()
                start = time.perf_counter()
                diagnostics.update(last_transform_performed=True, last_transform_converged=False,
                                   last_transform_warnings=(), last_transform_error=None)
                diagnostics.pop("last_transform_mu_rowwise_capped_rows", None)
                diagnostics.pop("last_transform_mu_rowwise_query_rows", None)
            projection_settings = self._projection_settings()
            projection_counts = getattr(projection_settings, "counts", None)
            decomposition = self.decomposition_
            # SPA execution controls and sklearn NMF bookkeeping are call-local.
            # Fitted arrays stay shared unless the existing dtype path widens them.
            if isinstance(decomposition, (FeatureSPA, NMF)):
                decomposition = copy(decomposition)
            if isinstance(decomposition, FeatureSPA):
                decomposition.set_params(**projection_settings)
            _check_input_features(self, X, reset=False)
            X = _nonnegative_array(X)
            if X.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X has {X.shape[1]} features, but {type(self).__name__} is expecting "
                    f"{self.n_features_in_} features as input."
                )
            self._validate_fitted_labels()
            X_selected = X[:, self.selected_features_]
            basis = None
            if type(decomposition) is NMF and "transform" not in vars(decomposition):
                fitted = decomposition.components_
                if type(fitted) in (np.ndarray, np.memmap) and fitted.dtype in (np.float32, np.float64):
                    basis = fitted
                    if basis.dtype == np.float64 and X_selected.dtype != basis.dtype:
                        X_selected = X_selected.astype(np.float64)
            state = vars(self)
            has_fitted_policy = type(state) is dict and "nmf_input_scaling_" in state
            if has_fitted_policy or not _NMF_UNIT_FIELDS.isdisjoint(state):
                input_scaling = self.nmf_input_scaling_
            else:
                # Only the historical layout with all three unit fields absent used raw units implicitly.
                input_scaling = "raw"
            if input_scaling == "training_mean":
                X_selected = convert_units(X_selected, self.nmf_input_scale_)
            elif input_scaling != "raw":
                raise ValueError("The fitted nmf_input_scaling_ must be 'raw' or 'training_mean'.")
            if basis is not None and X_selected.dtype == np.float64 and basis.dtype == np.float32:
                # Mixed inputs and a unit conversion beyond float32's range
                # widen the operation-local basis, leaving fitted arrays intact.
                decomposition.components_ = basis.astype(np.float64)
            projection_transform = (transform_mu_rowwise
                                    if self.mu_projection_ == "rowwise"
                                    else transform_mu)

            def project_coordinates():
                operation = _project_coordinates
                if projection_transform is _STOCK_ROWWISE_MU and operation is _STOCK_PROJECT_COORDINATES:
                    if diagnostics is not None:
                        return operation(projection_transform, decomposition, X_selected,
                                         projection_counts or None, _projection_diagnostics=diagnostics)
                    receipt = getattr(binding, "wrapped_mu", None)
                    if receipt is not None and receipt.recipient is self and not receipt.observed and not receipt.suspended:
                        return receipt.project(binding, operation, projection_transform, decomposition,
                                               X_selected, projection_counts or None)
                return operation(projection_transform, decomposition, X_selected, projection_counts or None)

            def project():
                coordinates = project_coordinates()
                # The stock NMF path may already have widened or retried a projection.
                # Keep custom dispatch and SPA outside this check.
                if basis is not None:
                    _check_nmf_output(coordinates, "coordinates", "query projection",
                                      decomposition, X_selected.dtype, input_scaling)
                return coordinates

            rowwise = projection_transform is _STOCK_ROWWISE_MU and _project_coordinates is _STOCK_PROJECT_COORDINATES
            if (diagnostics is not None and capture.fold_warnings is not None
                    and (rowwise or capture.nonrowwise_replays is not None)):
                query = _CalibrationMUQuery(diagnostics, capture.fold_warnings, returned_output_only=returned_output_only)
                try:
                    W, messages = _record_warnings(project, diagnostics=diagnostics, mu_query=query)
                    if returned_output_only:
                        diagnostics["last_transform_warnings"] = tuple(str.__str__(message) for message in messages)
                finally:
                    query.finish()
                    if (query.replay_windows or diagnostics["last_transform_warnings"]
                            or "last_transform_mu_rowwise_capped_rows" in diagnostics):
                        if rowwise:
                            capture.mu_queries.append(query)
                        else:
                            capture.nonrowwise_replays.append(query)
            elif diagnostics is not None and returned_output_only:
                # The public call renders its messages after warning replay.
                # Reuse that text without retaining a user-defined str subclass.
                W, messages = _record_warnings(project)
                diagnostics["last_transform_warnings"] = tuple(str.__str__(message) for message in messages)
            else:
                W, messages = _record_warnings(project, diagnostics=diagnostics)
            if diagnostics is not None:
                diagnostics["last_transform_converged"] = (
                    not messages and "last_transform_mu_rowwise_capped_rows" not in diagnostics)
                if not binding.single_transform:
                    capture.complete()
            return W
        except Exception as error:
            if start is not None and not returned_output_only:
                # A failed wrapped projection has no returned output to match.
                diagnostics["last_transform_error"] = f"{type(error).__name__}: {error}"
            elif capture is not None and capture.estimator is not self:
                capture.foreign_transform_failed()
            raise
        finally:
            if output is not None:
                output.suspended = False
            if token is not None:
                _projection_record.reset(token)
            if start is not None:
                diagnostics["last_transform_seconds"] = time.perf_counter() - start
                if "last_transform_mu_rowwise_capped_rows" in diagnostics:
                    capture.mu_rowwise_cap_observed = True

    @_guard_warning_state
    def predict(self, X):
        return _run_prediction(NMFClassifier._predict_labels, self, X)

    def _predict_labels(self, X, capture=None):
        check_is_fitted(self, "classifier_")
        coordinates = self._prediction_coordinates(X) if capture is None else _terminal_coordinates(self, X, capture)
        with _head_query_scope(self):
            if fitted_checked(self):
                from ._checked import checked_predict
                return checked_predict(self, coordinates, "predict")[0]
            correct = knn_correction_eligible(stored_nmf_head(self), coordinates)
            head, coordinates = self._head_input(coordinates)
            fitted_jobs = vars(self).get("knn_n_jobs_")
            if self.decision_threshold_ is None:
                return call_nmf_knn_head(head, coordinates, "predict", fitted_jobs, correct=correct)
            probabilities = call_nmf_knn_head(head, coordinates, "predict_proba", fitted_jobs, correct=correct)
            return self._labels_from_probabilities(probabilities)

    @_guard_warning_state
    def score(self, X, y, sample_weight=None):
        """Return sklearn accuracy while rejecting unsupported target labels."""
        from sklearn.metrics import accuracy_score

        predicted = self.predict(X)
        check_consistent_length(y, predicted, sample_weight)
        y = _validate_class_labels(y)
        return accuracy_score(_label_values(y), _label_values(predicted), sample_weight=sample_weight)

    def _prediction_coordinates(self, X):
        binding = _projection_record.get()
        capture = binding.capture if binding is not None else None
        if capture is not None and capture.estimator is self:
            # The stock prediction consumes these coordinates. Capture the
            # complete bound transform, including sklearn's output wrapping.
            transform = capture.resolve_transform()
            with capture.transform_scope(transform):
                return _transform_for_prediction(self, transform, X)
        return _transform_for_prediction(self, self.transform, X)

    def _head_input(self, coordinates):
        """Apply a fitted head scaler once, without changing the NMF map."""
        if isinstance(self.classifier_, Pipeline):
            return self.classifier_.steps[-1][1], self.classifier_[:-1].transform(coordinates)
        return self.classifier_, coordinates

    def _labels_from_probabilities(self, probabilities):
        """Apply an explicit fitted threshold, including to shared KNN scores."""
        positive_index = self.positive_class_index_
        indices = np.where(probabilities[:, positive_index] > self.decision_threshold_,
                           positive_index, 1 - positive_index)
        return self.classes_[indices]

    @_available_prediction("predict_proba")
    def predict_proba(self, X):
        return _run_prediction(NMFClassifier._predict_probabilities, self, X)

    def _predict_probabilities(self, X, capture=None):
        check_is_fitted(self, "classifier_")
        head = self.classifier_
        coordinates = self._prediction_coordinates(X) if capture is None else _terminal_coordinates(self, X, capture)
        with _head_query_scope(self, head):
            if fitted_checked(self):
                from ._checked import checked_predict
                return checked_predict(self, coordinates, "predict_proba")[1]
            return call_nmf_knn_head(head, coordinates, "predict_proba", vars(self).get("knn_n_jobs_"),
                                     correct=stored_nmf_head(self) is head)

    @_available_prediction("predict_proba")
    def predict_with_probabilities(self, X):
        """Return labels and class probabilities with one fixed-basis projection.

        With no explicit threshold, KNN ties use the first class in ``classes_``
        and logistic labels use sklearn's decision rule, including when a small
        nonzero decision rounds to a probability of one half. An explicit
        fitted threshold uses the same strict probability rule as ``predict``.
        This avoids repeating expensive projection and normally reuses KNN
        probabilities for labels. The fitted
        checked policy uses stored coordinates for every row. Training order
        resolves exact neighbor ties. Inverse weights prioritize exact hits.
        The strict winner may have a rounded score of 0.5. Explicit thresholds
        compare the returned positive score using strict greater-than.

        The following describes the stock policy. Near weighted-vote ties require a separate
        label decision. On checked extreme queries, a strict winner can
        have probability 0.5 after rounding. Other rows and callable
        weights retain the native decision.
        """
        check_is_fitted(self, "classifier_")
        coordinates = self._prediction_coordinates(X)
        with _head_query_scope(self):
            if fitted_checked(self):
                from ._checked import checked_predict
                return checked_predict(self, coordinates, "joint")
            correct = knn_correction_eligible(stored_nmf_head(self), coordinates)
            head, coordinates = self._head_input(coordinates)
            joint = None
            if type(head) is KNeighborsClassifier:
                from ._neighbors import _head_query_input, _knn_needs_original, _native_knn_prediction_methods

                thresholded = self.decision_threshold_ is not None
                if not _native_knn_prediction_methods(head, probability_only=thresholded):
                    from ._input_copy import _private_head_query

                    # A replacement can mutate even a transformer-owned array.
                    # Native labels and scores each start from the same projection.
                    score_input = _private_head_query(coordinates)
                    if self.decision_threshold_ is None:
                        label_input = _head_query_input(head, coordinates, "predict")
                        check_knn_query(head, label_input)
                        labels = run_knn_query(head, "predict", head.predict, label_input)
                        # A custom label method may rebind the scoring method.
                        if _knn_needs_original(head, coordinates, "predict_proba"):
                            score_input = coordinates
                        check_knn_query(head, score_input)
                        return labels, run_knn_query(head, "predict_proba", head.predict_proba, score_input)
                    coordinates = score_input
                elif not thresholded:
                    # Keep checked votes local to this call. Preserve the
                    # native label query when the score margin requires it.
                    joint = {}
            fitted_jobs = vars(self).get("knn_n_jobs_")
            probabilities = call_nmf_knn_head(head, coordinates, "predict_proba", fitted_jobs, joint=joint, correct=correct)
            if self.decision_threshold_ is not None:
                labels = self._labels_from_probabilities(probabilities)
            elif (type(head) is KNeighborsClassifier
                  and _knn_probabilities_preserve_labels(head, coordinates, probabilities)):
                labels = self.classes_[probabilities.argmax(axis=1)]
            else:
                labels = call_nmf_knn_head(head, coordinates, "predict", fitted_jobs, joint=joint, correct=correct)
        return labels, probabilities

    @_available_prediction("decision_function")
    def decision_function(self, X):
        """Return genuine margins toward classes_[1], with one projection."""
        return _run_prediction(NMFClassifier._predict_margin, self, X)

    def _predict_margin(self, X, capture=None):
        check_is_fitted(self, "classifier_")
        coordinates = self._prediction_coordinates(X) if capture is None else _terminal_coordinates(self, X, capture)
        with _head_query_scope(self):
            head, coordinates = self._head_input(coordinates)
            check_knn_query(head)
            return head.decision_function(coordinates)

    @_available_prediction("decision_function")
    def predict_with_decision_function(self, X):
        """Return labels and real margins with one projection and head scaling.

        Logistic labels still obey an explicit fitted probability threshold;
        the margin retains sklearn's classes_[1] orientation independently.
        Linear SVM uses its strict positive-margin rule; exact zero selects
        ``classes_[0]``.
        """
        check_is_fitted(self, "classifier_")
        coordinates = self._prediction_coordinates(X)
        with _head_query_scope(self):
            head, coordinates = self._head_input(coordinates)
            check_knn_query(head)
            margins = head.decision_function(coordinates)
            if self.decision_threshold_ is not None:
                check_knn_query(head, coordinates)
                probabilities = run_knn_query(head, "predict_proba", head.predict_proba, coordinates)
                labels = self._labels_from_probabilities(probabilities)
            else:
                # Both supported binary margin heads use sklearn's strict > 0
                # rule. Reuse this score instead of multiplying by the head twice.
                labels = self.classes_[(margins > 0).astype(np.intp)]
        return labels, margins

    @_guard_warning_state
    def get_support(self, indices=False):
        check_is_fitted(self, "classifier_")
        self._validate_fitted_labels()
        if indices:
            return self.selected_features_.copy()
        support = np.zeros(self.n_features_in_, dtype=bool)
        support[self.selected_features_] = True
        return support


# sklearn wraps both methods at class creation. Output configuration and
# feature-name callbacks run after the method body, under the same ownership.
NMFClassifier.transform = _guard_warning_state(NMFClassifier.transform)
NMFClassifier.fit_transform = _guard_warning_state(
    record_training_transform(NMFClassifier, NMFClassifier.fit_transform))

_CLASSIFIER_FIT = NMFClassifier.fit
_CLASSIFIER_TRANSFORM = NMFClassifier.transform
_CLASSIFIER_PREDICT = NMFClassifier.predict
_PREDICTION_COORDINATES = NMFClassifier._prediction_coordinates
_TERMINAL_OPERATIONS = (NMFClassifier._predict_labels, NMFClassifier._predict_probabilities,
                        NMFClassifier._predict_margin)


def _terminal_coordinates(estimator, X, capture):
    # Fittedness checks already ran. Only the actual stock bound transform
    # receives this projection record. Forwarding overrides and incidental
    # work stay in the enclosing wrapper's ordinary MU warning scope.
    coordinates = estimator._prediction_coordinates
    if (type(coordinates) is not MethodType or coordinates.__self__ is not estimator
            or coordinates.__func__ is not _PREDICTION_COORDINATES):
        return coordinates(X)
    transform = estimator.transform
    if not _is_own_transform(estimator, transform):
        return _transform_for_prediction(estimator, transform, X)
    # The default sklearn output wrapper forwards its input to this method
    # without calling output-container hooks. A custom output adapter can
    # reenter prediction before or after the wrapped transform runs.
    output_config = getattr_static(estimator, "_sklearn_output_config", {})
    if (type(output_config) is not dict or any(type(key) is not str for key in output_config)
            or type(mode := output_config.get("transform", get_config()["transform_output"])) is not str
            or mode != "default"):
        return _transform_for_prediction(estimator, transform, X)
    capture.returned_output_only = True
    with capture.transform_scope(transform):
        return _transform_for_prediction(estimator, transform, X)


def _run_prediction(operation, estimator, X):
    binding = _projection_record.get()
    witness = getattr(binding, "wrapped_mu", None)
    if (witness is not None and witness.recipient is estimator and not witness.suspended
            and getattr(witness, "pending", None) is not None and witness.owns_current()
            and any(operation is known for known in _TERMINAL_OPERATIONS)):
        return witness.predict(operation, estimator, X)
    return operation(estimator, X)


_MIXIN_FIT_TRANSFORM = TransformerMixin.fit_transform
_REQUEST_CLASS = vars(_metadata_requests).get("MetadataRequest")
_METHOD_REQUEST_CLASS = vars(_metadata_requests).get("MethodMetadataRequest")
_HAS_AUTO_REQUESTS = _REQUEST_CLASS is not None and "_actualize_auto_requests" in vars(_REQUEST_CLASS)
_ROUTED_METHOD_NAMES = (
    "fit", "partial_fit", "predict", "predict_proba", "predict_log_proba", "decision_function",
    "score", "split", "transform", "inverse_transform",
)
if _HAS_AUTO_REQUESTS:
    _ROUTED_METHOD_NAMES += ("on_fit_task_begin", "on_fit_task_end")
_ROUTING_METHODS = tuple(
    (name, _qr_raw_class_attribute(NMFClassifier, name)) for name in
    ("get_metadata_routing", "_get_metadata_request", "_get_class_level_metadata_request_values")
    + _ROUTED_METHOD_NAMES
    + (("_auto_request_sample_weight",) if _HAS_AUTO_REQUESTS else ())
)
# Pickling can add __slotnames__ to a class on another thread. Snapshot each
# class dictionary before iterating its fields, including the initial bindings.
_ROUTING_CLASS_FIELDS = tuple(
    (cls, vars(cls).copy()) for cls in (_REQUEST_CLASS, _METHOD_REQUEST_CLASS) if type(cls) is type
)
_ROUTING_CLONE_GLOBALS = tuple((name, vars(_metadata_requests).get(name)) for name in
                               ("MetadataRequest", "MethodMetadataRequest", "get_routing_for_object"))


def _plain_request_fields(state, expected):
    return (type(state) is dict and all(type(key) is str for key in state)
            and state.keys() == expected)


def _stock_method_request(node, owner, name):
    if type(node) is not _METHOD_REQUEST_CLASS:
        return False
    fields = object.__getattribute__(node, "__dict__")
    expected = {"owner", "method", "_requests"}
    if _HAS_AUTO_REQUESTS:
        expected.update(("_explicit_requests", "_auto_requests"))
    if (not _plain_request_fields(fields, expected) or fields["owner"] is not owner
            or type(fields["method"]) is not str or fields["method"] != name):
        return False
    if _HAS_AUTO_REQUESTS:
        # sklearn copies both sets during routing. A subclass or a custom
        # element could run application code while the outer fit is pending.
        for field in ("_explicit_requests", "_auto_requests"):
            keys = fields[field]
            if type(keys) is not set or any(type(key) is not str for key in keys):
                return False
    requests = fields["_requests"]
    return type(requests) is dict and all(
        type(key) is str and (alias is None or type(alias) is bool
                             or type(alias) is str or type(alias) is np.str_)
        for key, alias in requests.items()
    )


def _stock_stored_request(request):
    """Recognize the passive state produced by sklearn's public request setters."""
    if (type(request) is not _REQUEST_CLASS or len(_ROUTING_CLASS_FIELDS) != 2
            or vars(_metadata_requests).get("deepcopy") is not deepcopy
            or any(vars(_metadata_requests).get(name) is not value for name, value in _ROUTING_CLONE_GLOBALS)):
        return False
    for cls, original in _ROUTING_CLASS_FIELDS:
        current = vars(cls).copy()
        clone = original.get("__sklearn_clone__")
        if (type(clone) is not FunctionType or clone.__globals__ is not vars(_metadata_requests)
                or len(cls.__bases__) != 1 or cls.__base__ is not object
                or any(type(k) is not str for k in current)
                or any(k not in current or current[k] is not v
                       for k, v in original.items() if k != "__slotnames__")
                or any(k not in original and k != "__slotnames__" for k in current)):
            return False
    methods = vars(_metadata_requests).get("SIMPLE_METHODS")
    composites = vars(_metadata_requests).get("COMPOSITE_METHODS")
    if (type(methods) is not list or any(type(name) is not str for name in methods)
            or tuple(methods) != _ROUTED_METHOD_NAMES or type(composites) is not dict
            or any(type(name) is not str for name in composites) or "get_metadata_routing" in composites):
        return False
    root = object.__getattribute__(request, "__dict__")
    expected = {"owner", *_ROUTED_METHOD_NAMES}
    if _HAS_AUTO_REQUESTS:
        expected.add("_composite_requests")
    if not _plain_request_fields(root, expected):
        return False
    # An sklearn clone passes owner by reference, cloning each stored
    # request, including composite-method requests from 1.10 onwards.
    if _HAS_AUTO_REQUESTS:
        children = root["_composite_requests"]
        if (type(children) is not dict or vars(_metadata_requests).get("set", set) is not set
                or any(type(name) is not str or name not in ("fit_transform", "fit_predict")
                       or not _stock_method_request(node, root["owner"], name)
                       for name, node in children.items())):
            return False
    return all(_stock_method_request(root[name], root["owner"], name) for name in _ROUTED_METHOD_NAMES)


def _stock_classifier_delegation(owner, delegate):
    # Cooperative mixins retain their own control flow. Standard sklearn
    # fit_transform calls the two stock methods in order, on the same receiver.
    if (type(delegate) is not MethodType or delegate.__self__ is not owner
            or delegate.__func__ is not _MIXIN_FIT_TRANSFORM
            or not _stock_projection_method(owner, "fit", _CLASSIFIER_FIT)
            or not _stock_projection_method(owner, "transform", _CLASSIFIER_TRANSFORM)):
        return False
    if not get_config()["enable_metadata_routing"]:
        return True
    # Custom routing callbacks may themselves fit or query the same estimator
    # before sklearn enters fit. Leave the entire delegation to sklearn then.
    cls = type(owner)
    state = object.__getattribute__(owner, "__dict__")
    return (type(cls) is type(NMFClassifier)
            and _qr_raw_class_attribute(cls, "_metadata_request") is None
            and all(name not in state and _qr_raw_class_attribute(cls, name) is expected
                    for name, expected in _ROUTING_METHODS)
            and not any("__metadata_request__" in key for base in cls.__mro__ for key in vars(base).copy())
            and ("_metadata_request" not in state or _stock_stored_request(state["_metadata_request"])))
