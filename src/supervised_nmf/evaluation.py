"""Auditable classification comparisons derived from Chang Cheng's scripts.

Model selection uses only training folds. A candidate with even one failed or
nonconverged fold has no aggregate score and cannot win by averaging successes.
The reports deliberately leave refinement and package-default decisions open.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial, wraps
import errno
import fnmatch
import hashlib
import importlib.metadata
from importlib.machinery import SOURCE_SUFFIXES
from inspect import getattr_static
import json
import math
from numbers import Integral
import os
from pathlib import Path
import platform
import re
import sys
import time
from types import (BuiltinFunctionType, CodeType, FunctionType, GetSetDescriptorType, MemberDescriptorType,
                   MethodDescriptorType, MethodType, ModuleType)
from weakref import ref
import uuid
import warnings

import numpy as np
from joblib import effective_n_jobs, parallel_config
from joblib.parallel import get_active_backend
from sklearn import __version__ as _sklearn_version, base as _sklearn_base, get_config
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, PCA, _base as _pca_base
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import MissingIndicator, SimpleImputer, _base as _imputer_base
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    Binarizer, FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler,
    _data as _preprocessing_data, _function_transformer, binarize, normalize,
)
from sklearn.svm import LinearSVC
from sklearn.utils import (_array_api as _sklearn_array_api, _mask as _sklearn_mask, _set_output as _sklearn_set_output,
                           validation as _sklearn_validation)
from sklearn.utils.extmath import row_norms
from sklearn.utils.validation import check_array, check_is_fitted, check_random_state, validate_data
from threadpoolctl import threadpool_info, threadpool_limits

from ._knn_policy import migration_operation, candidate_decision, serial_projection, fit_guard
from ._knn_policy import fit_rejected, check_fit_rejection, reject_wrapped_policy
from ._knn_policy import (CheckedKNNError, _nested_checked, check_decision_records, decision_info,
                          evaluation_scope, search_decision, search_scope)
from ._concurrency import ConcurrentOperationError, shared_state_guard, warning_state_guard

from .classifier import (NMFClassifier, _ProjectionCapture, _PublicProjectionRecord, _WrappedMUCap,
                         _knn_probabilities_preserve_labels, _projection_record, _record_warnings,
                         _validated_svm_policy, _wrapper_dispatches)
from . import decomposition as _decomposition, screening as _screening
from .decomposition import FeatureSPA
from ._calibration import _score_fields, _score_label_values, _score_predictions, _validate_scoring
from ._calibration_coverage import (_KNN_WARNING_POLICY, _PROJECTION_WARNING_POLICY, _PROJECTION_WARNING_POLICIES,
                                    coverage_gap, coverage_state, fold_coverage_gap, merged_phase_state,
                                    knn_fold_coverage, set_coverage_leader)
from ._calibration_pipeline_coverage import fitted_pipeline_coverage, supports_fitted_pipeline_coverage
from ._calibration_report import (
    _AUDITED_SOLVER_VERSIONS, _AUDITED_TARGET_VERSIONS, _BALANCED_SUPPORT_METHOD, _EXTRA_LABEL_WARNING,
    _FLOAT_BOUNDARY, _FLOAT_BOUNDARY_FAILED,
    _FLOAT_BOUNDARY_PASSED, _FLOAT_OUTSIDE, _FLOAT_SCORE_ERROR, _MU_CAP_POLICY, _check_calibration_coverage_checkpoint,
    _check_completed_cv_report, _check_original_float_scores, _check_svm_head,
    _check_screening_evidence, _decode_calibration_report, _float_label_domain, _json_digest, _may_need_balanced_hits,
    _SVM_EVIDENCE_VERSION, _scalar_rows_required, _svm_grid, load_calibration_report,
)
from ._feature_names import _input_feature_names, _named_frame_backend, _named_matrix
from ._knn_coverage import (_declaration_code, _observe, _plain_feature_names, _plain_instance_state, _plain_knn_string_comparison, _plain_query_input,
                            _process_backend, _stock_pandas_query_frame, knn_warning_coverage, run_knn_query)
from ._knn_execution import _class_field, _count, _installed, _MISSING, check_knn_query
from ._input_copy import _private_input, _private_query
from ._identity import (
    _extended_float_json, _share_calibration_observation, _source_bytes, configuration_identity, implementation_sources,
)
from ._labels import _check_labeled_data, _label_values, _validate_class_label, _validate_class_labels
from ._neighbors import (_head_query_input, _installed_query_code, _is_integer_index, _knn_needs_original,
                         _native_knn_prediction_methods)
from ._projection_coverage import _projection_warning_coverage, projection_warning_coverage
from ._projection_pool import calibration_projection_pool, next_projection_candidate
from ._search_diagnostics import mark_inactive_refinement, screening_grid_diagnostics
from ._svm_quality import check_svm
from .screening import BinaryScreening, _clear_fitted_attributes
from .validation import (
    _CVDefault, _NATIVE_ID_TYPES, _exact_metadata_promotion, _native_float_key_set, _metadata_keys, _metadata_overlap,
    _rank_count, _validate_metadata_snapshot, _validated_unique_metadata,
    _validate_refit, _validate_threads, build_cv_folds, validate_metadata,
)


# Capture the stock scalar class independently of the mutable public alias.
_LONGDOUBLE_SCALAR_TYPE = np.dtype("longdouble").type

class _TrackedLogisticRegression(LogisticRegression):
    """Retain fit convergence evidence for later standalone evaluation."""

    def fit(self, X, y, sample_weight=None, **params):
        for attribute in ("convergence_warnings_", "converged_"):
            if hasattr(self, attribute):
                delattr(self, attribute)
        fit = super().fit
        try:
            result, messages = _record_warnings(lambda: fit(X, y, sample_weight=sample_weight, **params))
        except BaseException:
            _clear_fitted_attributes(self)
            raise
        self.convergence_warnings_ = messages
        self.converged_ = not messages
        return result


class _TrackedLinearSVC(LinearSVC):
    """Retain linear-SVM convergence evidence for standalone evaluation."""

    def __init__(self, penalty="l2", loss="squared_hinge", *, dual="auto", tol=1e-4, C=1.0,
                 multi_class="ovr", fit_intercept=True, intercept_scaling=1, class_weight=None,
                 verbose=0, random_state=None, max_iter=1000, svm_policy="recover"):
        super().__init__(penalty=penalty, loss=loss, dual=dual, tol=tol, C=C, multi_class=multi_class,
                         fit_intercept=fit_intercept, intercept_scaling=intercept_scaling,
                         class_weight=class_weight, verbose=verbose, random_state=random_state,
                         max_iter=max_iter)
        self.svm_policy = svm_policy

    def __setstate__(self, state):
        if isinstance(state, dict) and "svm_policy" not in state:
            state = {**state, "svm_policy": "direct"}
        super().__setstate__(state)

    def fit(self, X, y, sample_weight=None):
        _clear_fitted_attributes(self)
        fit = super().fit

        try:
            if type(self) is _TrackedLinearSVC:
                policy = _validated_svm_policy(self.svm_policy)
            result, messages = _record_warnings(lambda: fit(X, y, sample_weight=sample_weight))
            if type(self) is _TrackedLinearSVC:
                _, checks = _record_warnings(lambda: check_svm(
                    self, X, y, policy=policy, sample_weight=sample_weight, warned=bool(messages)))
                messages += checks
        except BaseException:
            _clear_fitted_attributes(self)
            raise
        self.convergence_warnings_ = messages
        self.converged_ = not messages
        return result


def _jsonable(value):
    value_type = type(value)
    if value is None or value_type is str or value_type is int or value_type is bool:
        return value
    if value_type is float:
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        item = value if value_type is _LONGDOUBLE_SCALAR_TYPE else value.item()
        if not isinstance(item, np.generic):
            return _jsonable(item)
        # longdouble/clongdouble cannot always unbox to a Python scalar.
        # Recursing through .item() again would never terminate.
        if isinstance(item, np.floating):
            return _extended_float_json(item)
        if isinstance(item, np.complexfloating):
            return {"__supervised_nmf_scalar__": "clongdouble-v1",
                    "real": _extended_float_json(item.real),
                    "imag": _extended_float_json(item.imag)}
        return repr(item)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if value_type is list and len(value) >= 16 and type(next(iter(value), None)) is int:
        return [v if type(v) is int else _jsonable(v) for v in value]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"
    return repr(value)


@contextmanager
def _file_lock(marker_path, busy_message):
    """Own a persistent marker through its OS lock, never through its existence."""
    with Path(marker_path).open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise RuntimeError(busy_message) from error
            raise
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def _checkpoint_file(path):
    """Own one checkpoint destination for its complete read/modify/write cycle."""
    if path is None:
        yield None
        return
    path = Path(path)
    # Normalize parent aliases without changing final-symlink replace semantics.
    path = path.parent.resolve() / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = path.with_name(f".{path.name}.lock")
    with _file_lock(marker, f"Another process or thread is writing this checkpoint: {path}"):
        yield path


def write_json(path, report):
    """Atomically replace a complete report; concurrent replacements are not merged."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_jsonable(report), indent=2, sort_keys=True,
                         allow_nan=False) + "\n"
    temporary = None
    try:
        for _ in range(10):
            candidate = path.parent / f".snmf-{uuid.uuid4().hex}.tmp"
            try:
                stream = candidate.open("x", encoding="utf-8")
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise FileExistsError(f"Could not create a unique temporary file for {path}")
        with stream:
            stream.write(payload)
        # Close before replacement, retaining the existing bounded Windows retries.
        # Never delete the old valid checkpoint first.
        for attempt in range(6):
            try:
                temporary.replace(path)
                temporary = None
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2 ** attempt)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Preserve the original I/O error if cleanup is also denied.
                pass


def _digest(value):
    return _json_digest(_jsonable(value))


def save_data_manifest(path, manifest):
    """Create or verify a manifest while rejecting a competing writer promptly."""
    path = Path(path)
    with _checkpoint_file(path) as path:
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved != _jsonable(manifest):
                raise ValueError("Existing data manifest is incompatible; create a new run directory.")
        else:
            write_json(path, manifest)


def data_fingerprint(X, y):
    """Hash values, ordering, shape, dtype and recognized ordered column names."""
    feature_names = _input_feature_names(X)
    return _data_fingerprint(X, y, feature_names)


def _data_fingerprint(X, y, feature_names):
    arrays = np.asarray(X), np.asarray(y)
    _validate_class_labels(y, arrays[1])
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        if array.dtype.hasobject or array.dtype.kind == "T":
            digest.update(json.dumps(_jsonable(array), sort_keys=True).encode())
        else:
            contiguous = np.ascontiguousarray(array)
            digest.update(memoryview(contiguous).cast("B"))
    value_digest = digest.hexdigest()
    if feature_names is None:
        return value_digest
    return _digest(["ordered-feature-names-v2", value_digest, _schema_digest(feature_names)])


def _schema_digest(names):
    if names is None:
        return None
    # JSON escaping alone conflates an astral code point with the two literal
    # Python surrogate code points that spell its UTF-16 encoding.
    digest = hashlib.sha256()
    for name in names:
        encoded = str.encode(name, "utf-8", errors="surrogatepass")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _check_matching_columns(expected, observed):
    # NumPy can strip trailing NULs when it infers a string dtype for a tuple.
    if expected is not None and observed is not None and tuple(expected) != tuple(observed):
        raise ValueError("Feature names must match the training columns in the same order.")


def _active_steps(model):
    # ParameterGrid preserves NumPy strings when the choices are an array.
    return [step for _, step in model.steps if step is not None
            and not ((type(step) is str or type(step) is np.str_) and step == "passthrough")]


def _has_input_override(model):
    return any(name in getattr(model, "__dict__", {}) for name in (
        "fit", "fit_transform", "transform", "predict", "predict_proba",
        "decision_function", "predict_with_probabilities", "predict_with_decision_function",
        "kneighbors"))


def _numeric_schema_estimator(model, *, fitted=False):
    """Can the raw consumer accept a canonical numeric table without changing callbacks?"""
    if model is None:
        return True
    if type(model) is str or type(model) is np.str_:
        return model in ("drop", "passthrough")
    if _has_input_override(model):
        return False
    if type(model) is SimpleImputer:
        strategy = model.strategy
        return type(strategy) is str or type(strategy) is np.str_
    if type(model) is Pipeline:
        steps = _active_steps(model)
        if not steps or not _numeric_schema_estimator(steps[0], fitted=fitted):
            return False
        # An ordinary numeric transform returns the same positional matrix to
        # downstream estimators and callbacks, including unlisted stock heads.
        # A named output can expose its changed column labels to a callback.
        if len(steps) == 1:
            return True
        first = steps[0]
        output = getattr(first, "_sklearn_output_config", {}).get("transform", get_config()["transform_output"])
        return ((type(first) is not Pipeline and output == "default")
                or all(_numeric_schema_estimator(step, fitted=fitted) for step in steps[1:]))
    if type(model) is ColumnTransformer:
        # ColumnTransformer resolves a callable to its chosen columns during
        # fit. Transform uses those stored columns and does not call it again.
        if fitted and any(_has_pipeline_input_override(step) for _, step, _ in getattr(model, "transformers_", ())):
            return False
        return (_numeric_schema_estimator(model.remainder, fitted=fitted)
                and all((fitted or not callable(columns)) and _numeric_schema_estimator(step, fitted=fitted)
                        for _, step, columns in model.transformers))
    return type(model) in (NMFClassifier, BinaryScreening, FeatureSPA, NMF, PCA, StandardScaler, MinMaxScaler,
                           KNeighborsClassifier, LogisticRegression, LinearSVC,
                           _TrackedLogisticRegression, _TrackedLinearSVC, DummyClassifier)


def _fitted_input_names(model):
    # Pipeline's public property proxies steps[0], which may simply pass
    # through X. The first active stage owns the raw input's actual schema.
    while isinstance(model, Pipeline):
        model = next(iter(_active_steps(model)), None)
    return getattr(model, "feature_names_in_", None)


def _has_named_pipeline_stage(model):
    if isinstance(model, ColumnTransformer):
        # A fitted selector can require a DataFrame even when all its output
        # and the downstream classifier's input are positional.
        return getattr(model, "feature_names_in_", None) is not None
    if not isinstance(model, Pipeline):
        return False
    steps = _active_steps(model)
    # A schema on the first raw consumer is checked explicitly. Look for
    # additional names that can only be checked after actual transformation.
    return bool(steps) and (_has_named_pipeline_stage(steps[0]) or any(
        _fitted_input_names(step) is not None or _has_named_pipeline_stage(step) for step in steps[1:]))


def _has_pipeline_input_override(model):
    if _has_input_override(model):
        return True
    if type(model) is ColumnTransformer:
        return any(_has_pipeline_input_override(step) for _, step, _ in getattr(model, "transformers_", ()))
    if not isinstance(model, Pipeline):
        return False
    if any(getattr_static(type(model), name, None) is not getattr_static(Pipeline, name, None)
           for name in ("predict", "predict_proba", "decision_function")):
        return True
    return any(_has_pipeline_input_override(step) for step in _active_steps(model))


def provenance(threads=1):
    """Record software, hardware, package code, and requested native thread limits.

    The source digest map includes adjacent bytecode modules when their
    Python source is absent. Ordinary interpreter cache directories are ignored.
    """
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "threadpoolctl", "joblib", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    # Path.glob suppresses directory errors, which could admit an empty source identity.
    module_file = Path(__file__)
    package_dir = module_file.parent
    entries = os.listdir(package_dir)
    names = [name for suffix in SOURCE_SUFFIXES for name in fnmatch.filter(entries, "*" + suffix)]
    bytecode = fnmatch.filter(entries, "*.pyc")
    if bytecode:
        # Only an exact source spelling establishes shadowing on a
        # case-sensitive directory, including such directories on Windows.
        source_names = set(names)
        names.extend(name for name in bytecode
                     if package_dir / name == module_file
                     or not any(name[:-4] + suffix in source_names for suffix in SOURCE_SUFFIXES))
    sources = sorted(package_dir / name for name in names)
    suffix = os.path.normcase(module_file.suffix)
    if (suffix in SOURCE_SUFFIXES or suffix == ".pyc") and module_file.name not in names:
        if not any(module_file.samefile(path) for path in sources):
            raise FileNotFoundError(errno.ENOENT, "Running module is missing from the package source manifest", module_file)
    source_hashes = {p.name: hashlib.sha256(_source_bytes(p)).hexdigest() for p in sources}
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            "versions": versions, "source_sha256": source_hashes,
            "native_threads_requested": threads}
    # Discovering incompatible OpenMP runtimes can emit a warning on this thread.
    with warning_state_guard():
        info["threadpools"] = threadpool_info()
    return info


def _initialized_provenance(threads):
    # A first BLAS operation can load a previously unseen OpenMP library.
    # Stabilize that inventory before freezing it, without using study data.
    with shared_state_guard(), threadpool_limits(limits=threads):
        probe = np.eye(4)
        probe @ probe
        return provenance(threads)


def new_run_directory(root, prefix="development"):
    """Create a unique run directory; historical runs are never overwritten."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(root) / f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _warning_records(caught, *, classify_convergence=False):
    records = []
    for w in caught:
        item = {"category": w.category.__name__, "message": str(w.message)}
        if classify_convergence:
            item["is_convergence_warning"] = issubclass(w.category, ConvergenceWarning)
        records.append(item)
    return records


def _record_balanced_hits(score, truth, predictions, classes, counts, record):
    """Save a direct scorer witness when reverse rounding may be indeterminate."""
    if counts is None or not _may_need_balanced_hits(score, *counts):
        return
    if any(type(array) is not np.ndarray for array in (truth, predictions, classes)):
        return
    kinds = {truth.dtype.kind, predictions.dtype.kind}
    # The caller has already ruled out a lossy numeric label lookup.
    # Object-dtype comparison could re-enter user code.
    if kinds != {"U"} and not kinds <= {"b", "i", "u", "f"}:
        return
    correct = truth == predictions.reshape(-1)
    first = int(np.count_nonzero(correct & (truth == classes[0])))
    second = int(np.count_nonzero(correct)) - first
    if (first / counts[0] + second / counts[1]) / 2 == score:
        record["balanced_accuracy_hits"] = [first, second]


def _native_text_dtype(dtype):
    return dtype.kind == "U" and dtype.type is np.str_ or dtype.kind == "S" and dtype.type is np.bytes_


_NUMPY_SCALAR_TYPES = tuple(np.dtype(code).type for code in np.typecodes["All"])
_CUSTOM_SCALAR_INPUTS = {(False, False): "none", (True, False): "target",
                         (False, True): "prediction", (True, True): "both"}


def _custom_scorer_scalar(dtype):
    if dtype.isbuiltin == 1 or dtype.kind == "O":
        return False
    if dtype.kind in "US":
        return not _native_text_dtype(dtype)
    # A descriptor with metadata or a nonnative byte order can still use a
    # stock scalar. Identity comparisons cannot call a custom metaclass.
    return all(dtype.type is not scalar for scalar in _NUMPY_SCALAR_TYPES)


def _original_float_target_policy(classes):
    if classes.dtype.kind != "f" or _custom_scorer_scalar(classes.dtype):
        return None
    if not np.isfinite(classes).all():
        raise ValueError("Calibration requires finite original floating class labels.")
    domain = _float_label_domain(classes)
    if domain != _FLOAT_BOUNDARY:
        return domain
    # Mirror type_of_target for the sole platform-sensitive endpoint, in
    # the original dtype and before any estimator can change the target.
    with np.errstate(invalid="ignore", over="ignore"):
        roundtrips = np.array_equal(classes, classes.astype(np.int64).astype(classes.dtype))
    return _FLOAT_BOUNDARY_PASSED if roundtrips else _FLOAT_BOUNDARY_FAILED


def _plain_object_strings(values):
    return values.dtype.type is np.object_ and all(type(v) is str or type(v) is np.str_ for v in values.flat)


def _unique_cache_state(dtype):
    metadata = dtype.metadata
    if metadata is None:
        return None
    # Looking up "unique" directly could invoke an opaque key's equality.
    state = None
    for key, value in metadata.items():
        if type(key) is not str:
            return "opaque"
        if key == "unique":
            if type(value) is not np.ndarray or not (
                value.dtype.kind in "biuf" and value.dtype.isbuiltin == 1 or _native_text_dtype(value.dtype)
            ):
                return "opaque"
            state = "native"
    return state


def _score_confusion_rows(truth, predictions, caught, record, *, prediction_cache=...):
    # This is sklearn's NumPy balanced_accuracy_score calculation on the
    # observed unweighted matrix. Re-entering the cache to assign these rows
    # to the original classes can change the answer or a subsequent fold.
    # A label-cache callback or warning hook can change the original array's
    # dtype while sklearn scores a flattened view. Observe the normalized
    # input before calling sklearn, without invoking any cache key.
    dtype = predictions.dtype
    if prediction_cache is ...:
        prediction_cache = _unique_cache_state(dtype)
    prediction = {"dtype_kind": dtype.kind, "has_unique_cache": prediction_cache is not None,
                  "opaque_unique_cache": prediction_cache == "opaque"}
    if dtype.kind in "US":
        prediction["native_text"] = _native_text_dtype(dtype)
    elif dtype.kind == "O":
        # A string subclass can replace the array's dtype/cache when sklearn
        # probes the scalar. Type identity observes the input without calling
        # string methods, equality, or a user-defined metaclass.
        prediction["plain_string_values"] = _plain_object_strings(predictions)
    matrix = confusion_matrix(truth, predictions)
    counts, hits = matrix.sum(axis=1), matrix.diagonal()
    present = counts != 0
    warning_index = None
    if not np.all(present):
        # The public scorer must issue its own warning: filters may match
        # sklearn's module or source line and may turn it into a fold error.
        # Each populated row needs only its hits and misses to preserve its
        # recall. The extra prediction label has empty true support even
        # if all the off-diagonal weights are zero.
        row = np.arange(np.count_nonzero(present))
        correct = hits[present]
        incorrect = counts[present] - correct
        start = len(caught)
        if len(row):
            score = float(balanced_accuracy_score(
                np.tile(row, 2), np.concatenate((row, np.full_like(row, len(row)))),
                sample_weight=np.concatenate((correct, incorrect)),
            ))
        else:
            # sklearn rejects all-zero sample weights. Opposite weights in
            # the same cell reproduce its empty matrix and nonfinite score.
            score = float(balanced_accuracy_score([0, 0], [1, 1], sample_weight=[1, -1]))
        if (len(caught) > start and caught[start].category is UserWarning
                and str(caught[start].message) == _EXTRA_LABEL_WARNING):
            warning_index = start
    else:
        score = float(np.mean(hits / counts))
    if not math.isfinite(score):
        raise ValueError("Nonfinite calibration score.")
    record["balanced_accuracy_confusion_rows"] = {
        "rows": [[int(count), int(hit)] for count, hit in zip(counts[present], hits[present])],
        "matrix_size": matrix.shape[0],
        "warning_index": warning_index,
        "prediction": prediction,
    }
    return score


def _integer_promotion_can_lose_labels(truth_dtype, pred_dtype, classes):
    if (truth_dtype == pred_dtype or truth_dtype.kind not in "biuf" or pred_dtype.kind not in "biuf"
            or truth_dtype.kind not in "iu" and pred_dtype.kind not in "iu"):
        return False
    joint = np.result_type(truth_dtype, pred_dtype)
    if joint.kind != "f":
        return False
    precision = np.finfo(joint).nmant + 1
    if pred_dtype.kind in "iu" and 8 * pred_dtype.itemsize - (pred_dtype.kind == "i") > precision:
        return True
    if truth_dtype.kind in "iu" and 8 * truth_dtype.itemsize - (truth_dtype.kind == "i") > precision:
        # Only two actual target labels need checking, even for a large fold.
        return any(abs(int(label)) > 1 << precision for label in classes)
    return False


def _calibration_prediction_labels(row, projection, predictions):
    # An exact array already owns its labels. Its validation examines NumPy
    # storage directly, without calling a prediction producer.
    if type(predictions) is np.ndarray:
        return _validate_class_labels(predictions)
    # Start fresh activations. A context saved inside predict must expire
    # before the returned object can run work in that context.
    with (_calibration_phase(row, "validation"), knn_fold_coverage(row),
          projection.deferred_label_queries() if projection.fold_warnings is not None else nullcontext()):
        return _validate_class_labels(predictions)


def _score_calibration_fold(scoring, truth, predictions, classes, caught, record, validation_counts=None,
                            validate_predictions=_validate_class_labels):
    if record is None or scoring != "balanced_accuracy":
        predictions = validate_predictions(predictions)
        return _score_label_values(scoring, _label_values(truth), _label_values(predictions))
    truth = _label_values(truth)
    predictions = _label_values(validate_predictions(predictions))
    truth_dtype, pred_dtype = truth.dtype, predictions.dtype
    truth_kind, pred_kind = truth_dtype.kind, pred_dtype.kind
    truth_cache = _unique_cache_state(truth_dtype) if truth_dtype.metadata is not None else None
    prediction_cache = _unique_cache_state(pred_dtype) if pred_dtype.metadata is not None else None
    has_unique_cache = truth_cache is not None or prediction_cache is not None
    custom = _CUSTOM_SCALAR_INPUTS[_custom_scorer_scalar(truth_dtype), _custom_scorer_scalar(pred_dtype)]
    # Object, record and custom scalar operations can run user code and change
    # a label lookup during the metric, even when both caches start empty.
    observe_rows = (_scalar_rows_required(truth_kind, pred_kind, custom)
                    or truth_cache == "opaque" or prediction_cache == "opaque"
                    or has_unique_cache and (truth_kind not in "biuf" or pred_kind not in "biuf"))
    if truth_kind == "O":
        plain_truth = _plain_object_strings(truth)
    start = len(caught)
    if observe_rows:
        score = _score_confusion_rows(truth, predictions, caught, record, prediction_cache=prediction_cache)
    else:
        score = _score_label_values(scoring, truth, predictions)
    # Training slices share the dtype's metadata values with validation.
    # The fold's pre-score observation can differ from the request identity.
    record["balanced_accuracy_target_cache"] = truth_cache or "none"
    record["balanced_accuracy_prediction_kind"] = pred_kind
    record["balanced_accuracy_custom_scalar_inputs"] = custom
    if truth_kind == "O":
        record["balanced_accuracy_target_plain_strings"] = plain_truth
    if observe_rows:
        return score
    if not has_unique_cache and not _integer_promotion_can_lose_labels(truth.dtype, predictions.dtype, classes):
        _record_balanced_hits(score, truth, predictions, classes, validation_counts, record)
        return score
    warning_index = None
    for index in range(start, len(caught)):
        w = caught[index]
        if (w.category is UserWarning and w.filename.replace("\\", "/").endswith("/sklearn/metrics/_classification.py")
                and str(w.message) == _EXTRA_LABEL_WARNING):
            warning_index = index
            break
    # The scorer warns about an empty confusion row. A missing prediction
    # can drop an observation while leaving both class rows populated.
    with warning_state_guard(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matrix = confusion_matrix(truth, predictions)
        retained, correct = int(matrix.sum()), int(matrix.trace())
        if retained == len(truth) and (validation_counts is None
                                       or not _may_need_balanced_hits(score, *validation_counts)):
            return score
        del matrix
        # Weight the original first class to identify it even if the scorer
        # omitted that class or inserted extra label rows.
        first = confusion_matrix(truth, predictions, sample_weight=(truth == classes[0]).astype(np.int64))
    first_count, first_hits = int(first.sum()), int(first.trace())
    counts = [first_count, retained - first_count]
    hits = [first_hits, correct - first_hits]
    if 0 < retained < len(truth):
        record["balanced_accuracy_support"] = {"warning_index": warning_index, "class_counts": counts}
        record["balanced_accuracy_hits"] = hits
    elif validation_counts is not None and min(counts) > 0 and _may_need_balanced_hits(score, *counts):
        if (hits[0] / counts[0] + hits[1] / counts[1]) / 2 == score:
            record["balanced_accuracy_hits"] = hits
    return score


def _report_projection(estimator, projection):
    # Read after prediction, when the bound transform and its result are known.
    if isinstance(projection, _ProjectionCapture):
        return projection.reported_record()
    if projection is None:
        # Fit-only records have no prediction to qualify.
        return _ProjectionCapture(estimator).reported_record()
    return projection


def _selection_diagnostics(selector):
    indices = np.flatnonzero(selector.get_support())
    result = {"n_selected_features": len(indices), "selected_feature_indices": indices.tolist()}
    for name in ("n_constant_features_", "n_infinite_scores_"):
        if hasattr(selector, name):
            result[name.rstrip("_")] = int(getattr(selector, name))
    return result


_READ_INPUT_WIDTH = object()
_INFER_SELECTOR = object()


def _stored_training_coverage(estimator):
    if any(base is NMFClassifier for base in type.__dict__["__mro__"].__get__(type(estimator))):
        basis = getattr_static(estimator, "decomposition_", None)
        if type(estimator) is not NMFClassifier and type(basis) is FeatureSPA:
            inherited = vars(basis).get("_classifier_training_warning_coverage")
            if type(inherited) is str and inherited in ("no_handoff_observed", "worker_observed", "incomplete"):
                return inherited
        if type(estimator) is NMFClassifier:
            receipt = getattr_static(estimator, "training_projection_worker_warning_coverage_", None)
            if type(receipt) is str and receipt in ("no_handoff_observed", "worker_observed", "incomplete"):
                return receipt
        if (type(basis) is FeatureSPA
                and getattr_static(estimator, "classifier_", None) is not None
                and getattr_static(estimator, "training_projection_performed_", None) is not False):
            # A saved SPA fit may predate the receipt. Current worker settings
            # and the absence of a warning cannot reconstruct the training call.
            return "unknown"
    return None


def _record_entry_training_coverage(diagnostics, entry):
    fitted = diagnostics.get("refitted_estimator", diagnostics.get("final_estimator", diagnostics))
    if entry is not None and fitted.get("training_projection_worker_warning_coverage") != entry:
        diagnostics["training_projection_worker_warning_coverage_at_entry"] = entry


@contextmanager
def _calibration_phase(row, phase):
    with _projection_warning_coverage(observe_stock=True) as receipt:
        try:
            yield
        finally:
            phases = row["projection_warning_coverage"]
            phases[phase] = merged_phase_state(phases[phase], coverage_state(receipt))


def _record_fitted_coverage(row, estimator):
    # A worker may fit an implicit child or a losing search candidate.
    # Inspect retained children and sampled parameters in the caller.
    if type(estimator) is not NMFClassifier:
        if _nested_checked(estimator, None, fitted=True, observe_fits=True):
            reject_wrapped_policy("Unexpected fitted checked KNN in a calibration wrapper. "
                                  "Calibrate the checked NMFClassifier directly.")
    # Snapshot a stored model as soon as fit returns. Prediction and report
    # callbacks may later replace the terminal estimator or change its state.
    stored = fitted_pipeline_coverage(estimator, _stored_training_coverage)
    if stored is not None:
        row["fitted_training_projection_worker_warning_coverage"] = stored
        phases = row["projection_warning_coverage"]
        phases["training"] = merged_phase_state(phases["training"], stored)


def _svm_owner(estimator):
    if type(estimator) is NMFClassifier or type(estimator) is _TrackedLinearSVC:
        return estimator
    if type(estimator) is not Pipeline:
        return None
    wrappers, terminal = _stored_query_path(estimator)
    if ((type(terminal) is NMFClassifier or type(terminal) is _TrackedLinearSVC)
            and all(type(w) is Pipeline for w in wrappers)):
        return terminal
    return None


def _add_svm_diagnostics(result, owner):
    # Only the package-owned fit publishes this record. In particular, never
    # probe a user estimator's property of the same name.
    if type(owner) in (NMFClassifier, _TrackedLinearSVC):
        evidence = getattr_static(owner, "svm_diagnostics_", None)
        if type(evidence) is dict:
            result["svm_diagnostics"] = _jsonable(evidence)


def _svm_fit_snapshot(estimator, path):
    owner = estimator
    if path:
        for segment in path[1:].split("/"):
            name = segment.replace("~1", "/").replace("~0", "~")
            steps = getattr_static(owner, "steps", None) if type(owner) is Pipeline else None
            if not _plain_sequence(steps):
                return {}
            owner = next((pair[1] for pair in steps if _plain_sequence(pair) and len(pair) == 2
                          and type(pair[0]) in (str, np.str_) and pair[0] == name), None)
    else:
        owner = _svm_owner(estimator)
    if type(owner) not in (NMFClassifier, _TrackedLinearSVC):
        return {}
    head = getattr_static(owner, "classifier_", None) if type(owner) is NMFClassifier else owner
    result = {}
    _add_svm_diagnostics(result, owner)
    if (type(head) not in (LinearSVC, _TrackedLinearSVC)
            or getattr_static(head, "svm_diagnostics_", None) is not getattr_static(owner, "svm_diagnostics_", None)):
        return result
    result["fitted_classifier_type"] = f"{type(head).__module__}.{type(head).__qualname__}"
    result["svm_input_width"] = _jsonable(getattr_static(head, "n_features_in_", None))
    limit = _jsonable(getattr_static(head, "max_iter", None))
    result["svm_max_iter"] = int(limit) if type(limit) is bool else limit
    # Freeze the number actually retained separately from the repair.
    # Some class-weight keys cannot be reconstructed from their JSON display.
    shape = result.get("svm_diagnostics", {}).get("repair_shape")
    if type(shape) is list and len(shape) == 2:
        result["svm_positive_rows"] = shape[0]
    source = "classifier_" if type(owner) is NMFClassifier else ""
    target = "" if type(estimator) is _TrackedLinearSVC else "classifier_"
    for name in ("n_iter", "converged", "convergence_warnings"):
        result[target + name] = _jsonable(getattr_static(owner, source + name + "_", None))
    return result


def _record_svm_fit(row, estimator, report, expected, caught):
    if not expected:
        return
    # Freeze the evidence before prediction, scoring or diagnostic getters
    # can mutate a fitted owner. Check cached Pipeline transformers as well.
    snapshots = {path: _svm_fit_snapshot(estimator, path) for path in expected}
    stop = len(caught)
    forwarded = (str(w.message) for w in caught[:stop] if issubclass(w.category, ConvergenceWarning))
    identity = report["identity"]
    counts = report["class_counts"]
    if "fold" in row:
        validation = identity["validation_class_counts"][row["fold"]]
        counts = tuple(n - v for n, v in zip(counts, validation))
    try:
        for path, declaration in expected.items():
            messages = _check_svm_head(snapshots[path], identity, declaration, sum(counts), counts, report["class_labels"])
            if any(message not in forwarded for message in messages):
                raise ValueError("SVM classifier warnings were not observed during training.")
    except Exception:
        row["rejected_svm_fit"] = snapshots
        raise
    row["svm_fit_warning_stop"] = stop
    if "" in snapshots:
        row["diagnostics"] = snapshots.pop("")
    if snapshots:
        row["svm_prefix_fits"] = snapshots


def _record_interrupted_svm(row, estimator, expected):
    """Keep a completed head from a failed enclosing fit as evidence only."""
    if (not expected or estimator is None or "svm_fit_warning_stop" in row
            or "rejected_svm_fit" in row):
        return
    snapshots = {path: _svm_fit_snapshot(estimator, path) for path in expected}
    if any("svm_diagnostics" in item for item in snapshots.values()):
        row["rejected_svm_fit"] = snapshots


def _record_fit_diagnostics(row, estimator, projection=None):
    diagnostics = _diagnostics(estimator, projection)
    if "rejected_svm_fit" in row:
        diagnostics.pop("svm_diagnostics", None)
    diagnostics.update(row.get("diagnostics", {}))
    row["diagnostics"] = diagnostics


def _add_terminal_fit_phases(result, terminal):
    """Read stored NMF phases without invoking callbacks after prediction."""
    for flag, messages in (("converged", "convergence_warnings"),
                           ("factorization_converged", "factorization_convergence_warnings"),
                           ("training_projection_converged", "training_projection_convergence_warnings"),
                           ("classifier_converged", "classifier_convergence_warnings")):
        if flag == "converged" and flag in result:
            continue
        # A phase and its warnings describe one fit, even when the wrapper
        # also publishes attributes with these names.
        result.pop(flag, None)
        result.pop(messages, None)
        value = getattr_static(terminal, flag + "_", None)
        if type(value) is not bool:
            continue
        result[flag] = value
        warnings_ = getattr_static(terminal, messages + "_", None)
        if type(warnings_) is tuple and all(type(message) is str for message in warnings_):
            result[messages] = list(warnings_)
    coverage = _stored_training_coverage(terminal)
    if coverage is not None:
        result["training_projection_worker_warning_coverage"] = coverage
    result.pop("training_projection_performed", None)
    performed = getattr_static(terminal, "training_projection_performed_", None)
    if type(performed) is bool:
        result["training_projection_performed"] = performed
    result.pop("classifier_n_iter", None)
    iterations = getattr_static(terminal, "classifier_n_iter_", False)
    if iterations is None or type(iterations) is int:
        result["classifier_n_iter"] = iterations
    elif type(iterations) is np.ndarray and iterations.dtype.kind in "iu":
        result["classifier_n_iter"] = iterations.tolist()
    _add_svm_diagnostics(result, terminal)


def _diagnostics(estimator, projection=None, *, input_width=_READ_INPUT_WIDTH, classes_checked=False,
                 selector=_INFER_SELECTOR, fit_terminal=None):
    result = {}
    projection = _report_projection(estimator, projection)
    training_coverage = _stored_training_coverage(estimator)
    if training_coverage is not None:
        result["training_projection_worker_warning_coverage"] = training_coverage
    for attribute in ("n_iter_", "converged_", "convergence_warnings_",
                      "last_transform_converged_", "last_transform_warnings_", "last_transform_seconds_", "last_transform_error_",
                      "factorization_converged_", "factorization_convergence_warnings_",
                      "training_projection_converged_", "training_projection_convergence_warnings_", "training_projection_performed_",
                      "classifier_n_iter_", "classifier_converged_", "classifier_convergence_warnings_",
                      "knn_normalization_", "training_coordinates_mode_",
                      "decision_threshold_", "positive_label_", "positive_class_index_", "mu_projection_",
                      "fit_times_"):
        if attribute.startswith("last_transform_") and projection is not None:
            continue
        if hasattr(estimator, attribute):
            result[attribute.rstrip("_")] = _jsonable(getattr(estimator, attribute))
    if input_width is _READ_INPUT_WIDTH:
        input_width = getattr(estimator, "n_features_in_", None)
    if input_width is not None:
        result["n_features_in"] = _jsonable(input_width)
    if projection is not None:
        result.update(_jsonable(projection))
    # Constructor settings may have changed since fit. Identify the actual
    # fitted head, including an NMF head's optional scaler pipeline.
    head = estimator.steps[-1][1] if isinstance(estimator, Pipeline) and estimator.steps else estimator
    svm_owner = _svm_owner(estimator)
    _add_svm_diagnostics(result, svm_owner)
    if "svm_diagnostics" in result:
        head = svm_owner
    head = getattr(head, "classifier_", head)
    if isinstance(head, Pipeline) and head.steps:
        head = head.steps[-1][1]
    if (classes_checked and type(head) in (GridSearchCV, RandomizedSearchCV)) or hasattr(head, "classes_"):
        result["fitted_classifier_type"] = f"{type(head).__module__}.{type(head).__qualname__}"
    # Estimators and comparison Pipelines expose their selectors differently.
    infer_selector = selector is _INFER_SELECTOR
    if infer_selector:
        selector = getattr(estimator, "selector_", None)
        if selector is None:
            selector = getattr(estimator, "screening_", None)
        if hasattr(estimator, "named_steps"):
            selector = estimator.named_steps.get("screen", selector)
    if isinstance(estimator, Pipeline) and estimator.steps:
        final_classifier = svm_owner if "svm_diagnostics" in result else estimator.steps[-1][1]
        if (type(estimator) is Pipeline and type(final_classifier) is NMFClassifier
                and (final_classifier is fit_terminal or "svm_diagnostics" in result)):
            _add_terminal_fit_phases(result, final_classifier)
        else:
            if hasattr(final_classifier, "n_iter_"):
                result["classifier_n_iter"] = _jsonable(final_classifier.n_iter_)
            if hasattr(final_classifier, "converged_"):
                result["classifier_converged"] = bool(final_classifier.converged_)
            if hasattr(final_classifier, "convergence_warnings_"):
                result["classifier_convergence_warnings"] = _jsonable(final_classifier.convergence_warnings_)
    if selector is not None and hasattr(selector, "support_"):
        result.update(_selection_diagnostics(selector))
    elif infer_selector and input_width is not None:
        result["n_selected_features"] = int(input_width)
    decomposition = getattr(estimator, "decomposition_", None)
    if decomposition is not None:
        result["decomposition"] = {
            attribute.rstrip("_"): _jsonable(getattr(decomposition, attribute))
            for attribute in ("n_iter_", "reconstruction_err_", "converged_",
                              "anchor_condition_", "original_anchor_condition_", "basis_condition_")
            if hasattr(decomposition, attribute)
        }
        # The nested NMF residual uses the units supplied to the solver.
        # Capture its fitted conversion even when a refit option is pending.
        if isinstance(estimator, NMFClassifier):
            policy = getattr_static(estimator, "nmf_input_scaling_", None)
            scale = getattr_static(estimator, "nmf_input_scale_", None)
            if type(policy) is str and type(scale) is float:
                result["decomposition"].update(nmf_input_scaling=policy, nmf_input_scale=scale)
            recovery = getattr_static(estimator, "reconstruction_error_recovery_", None)
            if type(recovery) is dict:
                result["decomposition"]["reconstruction_error_recovery"] = _jsonable(recovery)
    return result


def _nonconverged(estimator, caught, projection=None, *, fold_record=None):
    flag_checks = {}

    def passed(name, value, *, literal_false=False):
        result = value is not False if literal_false else bool(value)
        if fold_record is not None:
            kind = type(value)
            exact = kind is bool or (not literal_false and (kind is int or kind is float))
            flag_checks[name] = {"passed": result, "exact_scalar": exact}
        return result

    final_classifier = estimator.steps[-1][1] if isinstance(estimator, Pipeline) and estimator.steps else None

    def final_passed():
        # Keep the immediate child's independent veto. For a nested stock
        # SVM the classifier also owns its own convergence evidence.
        flag = "final_classifier_converged"
        if not passed(flag, getattr(final_classifier, "converged_", True)):
            return False
        if type(final_classifier) is Pipeline:
            leaf = _svm_owner(estimator)
            if type(leaf) is _TrackedLinearSVC and type(getattr_static(leaf, "svm_diagnostics_", None)) is dict:
                child_check = flag_checks.get(flag)
                result = passed(flag, getattr_static(leaf, "converged_", True))
                if child_check is not None:
                    flag_checks[flag]["exact_scalar"] &= child_check["exact_scalar"]
                return result
        return True

    mu_cap = (fold_record is not None and isinstance(projection, _ProjectionCapture)
              and any("last_transform_mu_rowwise_capped_rows" in query.diagnostics
                      for query in projection.mu_queries))
    projection = _report_projection(estimator, projection)
    if isinstance(projection, _PublicProjectionRecord):
        projection_failed = not passed("last_transform_converged", projection.get("last_transform_converged", True))
    elif projection is not None:
        projection_failed = not passed("last_transform_converged",
                                       projection.get("last_transform_converged"),
                                       literal_false=True)
    else:
        projection_failed = not passed("last_transform_converged", getattr(estimator, "last_transform_converged_", True))
    # Estimator properties evaluated below can emit new warnings. Only this
    # prefix was available when sklearn warning types decided the outcome.
    if fold_record is not None:
        checked = len(caught)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    failed = (warned or not passed("converged", getattr(estimator, "converged_", True))
              or not passed("classifier_converged", getattr(estimator, "classifier_converged_", True))
              or not final_passed()
              or projection_failed)
    if fold_record is not None:
        fold_record["convergence_check"] = {
            "warnings_checked": checked,
            "reason": "warning" if warned else "estimator" if failed else "mu_rowwise_cap" if mu_cap else None,
            "flag_checks": flag_checks,
        }
    return failed or mu_cap


def support_recovery(estimator, signal_support):
    """Keep empirical signal-selection recovery distinct from classification.

    No separability or population-support guarantee follows from these counts.
    For an unscreened method every input feature is retained; this is explicitly
    labeled and has no interpretation as successful feature identification.
    """
    truth = np.asarray(signal_support)
    if truth.dtype != np.bool_ or truth.ndim != 1:
        raise ValueError("signal_support must be a one-dimensional boolean mask.")
    selector = getattr(estimator, "selector_", None)
    if hasattr(estimator, "named_steps"):
        selector = estimator.named_steps.get("screen", selector)
    if selector is not None and hasattr(selector, "support_"):
        retained = np.asarray(selector.get_support(), dtype=bool)
    else:
        retained = np.ones(int(estimator.n_features_in_), dtype=bool)
    if len(retained) != len(truth):
        raise ValueError("signal_support does not match the fitted input feature count.")
    true_selected = int(np.sum(retained & truth))
    false_selected = int(np.sum(retained & ~truth))
    total_signal = int(np.sum(truth))
    total_selected = int(np.sum(retained))
    return {"screening_applied": selector is not None,
            "true_signal_features": total_signal, "selected_features": total_selected,
            "true_selections": true_selected, "false_selections": false_selected,
            "missed_signal_features": total_signal - true_selected,
            "support_precision": true_selected / total_selected if total_selected else None,
            "support_recall": true_selected / total_signal if total_signal else None,
            "full_support_retained": bool(np.all(retained[truth])),
            "exact_support_recovered": bool(np.array_equal(retained, truth))}


def _stock_split_rng(rng):
    return (type(rng) is np.random.RandomState and any(type(rng._bit_generator) is stock for stock in
            (np.random.MT19937, np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.SFC64)))


def _private_split_rng(seed):
    return _stock_split_rng(seed) and seed._bit_generator is not np.random.get_bit_generator()


def _uses_global_rng(estimator, candidates, limits):
    if "ambient fit RNG" in limits:
        # Even if cloning isolates each fitted estimator, it copies the state
        # at that fold's position in the process stream. Callbacks can retain
        # the original object and advance it directly.
        return True
    if "implicit RNG" not in limits:
        return False
    cls = type(estimator)
    if cls is not DummyClassifier and cls is not NMFClassifier:
        # Recognize the exact public class if it was already imported.
        tree = sys.modules.get("sklearn.tree")
        if tree is None or cls is not vars(tree).get("ExtraTreeClassifier"):
            return True
    # Exempt only ordinary configurations whose stock fit and prediction paths
    # do not consult the ambient RNG. A grid can replace individual settings.
    parameters = vars(estimator)
    for options in (parameters, *candidates):
        if any(type(key) is not str or key not in parameters or
               (value is not None and not any(type(value) is kind for kind in (int, float, bool, str)))
               for key, value in options.items()):
            return True
    if all(type(p.get("random_state", estimator.random_state)) is int for p in candidates):
        return False
    if cls is not DummyClassifier and cls is not NMFClassifier:
        return True
    if type(estimator) is DummyClassifier:
        return any(p.get("strategy", estimator.strategy) not in ("most_frequent", "prior", "constant")
                   for p in candidates)
    return any(p.get("solver", estimator.solver) != "spa" or
               p.get("classifier", estimator.classifier) != "knn" for p in candidates)


def _ambient_mt_token():
    """Identify the legacy, nonspawning NumPy singleton without advancing it."""
    engine = np.random.get_bit_generator()
    if type(engine) is not np.random.MT19937:
        return None
    if getattr(engine, "seed_seq", getattr(engine, "_seed_seq", 1)) is not None:
        return None
    _, keys, position, cached, gaussian = np.random.get_state()
    token = hashlib.sha256(keys.astype("<u4", copy=False).tobytes())
    token.update(position.to_bytes(4, "little"))
    token.update(bytes([cached]))
    token.update(np.asarray(gaussian, dtype="<f8").tobytes())
    return token.hexdigest()


def _output_library_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _named_input_identity():
    backend = _named_frame_backend()
    return {"container": backend.__name__, "version": backend.__version__}


def _check_transform_output(expected):
    if get_config()["transform_output"] != expected:
        raise ValueError("Scikit-learn transform output changed during the search or comparison.")


def _search_identity(estimator, candidates, X, y, cv, seed, threads, refit=True,
                     *, groups=None, folds=None, data_ids=None, scoring="accuracy",
                     _environment=None, _observation=None, _split_limits=None, _fit_rng_dependencies=None,
                     _feature_names=None):
    environment = _initialized_provenance(threads) if _environment is None else _environment(threads)
    runtime_keys = ("user_api", "internal_api", "prefix", "filepath", "version", "threading_layer", "architecture")
    numerical_runtime = sorted([{key: library.get(key) for key in runtime_keys}
                                for library in environment["threadpools"]],
                               key=lambda library: library.get("filepath") or "")
    nonstandard_text = [] if _observation is not None else None
    feature_names = _input_feature_names(X) if _feature_names is None else _feature_names
    transform_output = get_config()["transform_output"]
    output_libraries = {transform_output} if transform_output in ("pandas", "polars") else set()
    fit_callbacks = set()
    decision = search_decision(estimator, candidates, X=X, feature_names=feature_names)
    identity = {"identity_schema": 2,
            "estimator": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
            # Candidate reports retain display descriptions. Keep those out of
            # identity: repr may omit parameters or contain process addresses.
            "data_sha256": _data_fingerprint(X, y, feature_names),
            "structural_configuration": configuration_identity({"estimator": estimator, "candidates": candidates},
                                                              _nonstandard_text=nonstandard_text,
                                                              _split_limits=_split_limits, _split_seed=seed,
                                                              _fit_rng_dependencies=_fit_rng_dependencies,
                                                              _output_libraries=output_libraries,
                                                              _fit_callbacks=fit_callbacks),
            "implementation_source": implementation_sources(estimator, candidates, _observation=_observation,
                                                             _nonstandard_text=nonstandard_text, _split_seed=seed),
            "cv": cv, "seed": seed, "threads": threads, "refit": refit,
            "projection_warning_policy": _PROJECTION_WARNING_POLICY,
            "knn_warning_policy": _KNN_WARNING_POLICY,
            "sklearn_skip_parameter_validation": get_config()["skip_parameter_validation"],
            "sklearn_transform_output": transform_output,
            "scoring": _validate_scoring(scoring),
            "groups": _jsonable(groups), "folds": _jsonable(folds), "data_ids": _jsonable(data_ids),
            "python": environment["python"], "platform": environment["platform"],
            "numerical_runtime": numerical_runtime,
            "software": environment["versions"],
            "source_sha256": environment["source_sha256"]}
    if type(estimator) is NMFClassifier:
        identity["mu_rowwise_cap_policy"] = _MU_CAP_POLICY
    svm_policy, _ = _svm_grid(identity)
    if svm_policy is not None:
        identity["svm_policy"] = svm_policy
        identity["svm_evidence_version"] = _SVM_EVIDENCE_VERSION
        identity["svm_raw_input_width"] = int(np.shape(X)[1])
    if fit_callbacks:
        identity["registered_fit_callbacks"] = True
    if _sklearn_version in _AUDITED_SOLVER_VERSIONS and type(estimator) is LogisticRegression:
        # A registered callback can change the live clone's solver settings
        # and fitted diagnostics, independently of the original declaration.
        identity["lbfgs_fit_callbacks"] = "_skl_callbacks" in vars(estimator)
    if feature_names is not None:
        identity["named_input"] = _named_input_identity()
    if output_libraries:
        identity["output_library_versions"] = {name: _output_library_version(name)
                                              for name in sorted(output_libraries)}
    if _observation is not None and not nonstandard_text:
        _share_calibration_observation(identity["structural_configuration"], _observation)
    if decision is not None:
        identity["knn_decision"] = decision
    return identity


def _rank_coordinate(value):
    """Return an exact comparable coordinate when the setting supplies one."""
    if type(value) is _LONGDOUBLE_SCALAR_TYPE:
        return _metadata_keys([value])[0] if np.isfinite(value) else None
    try:
        if _is_integer_index(value):
            return _rank_count(value)
        if isinstance(value, (float, np.floating)):
            number = float(value)
            return number if math.isfinite(number) else None
    except (MemoryError, RecursionError, ConcurrentOperationError):
        raise
    except Exception:
        # Advisory bounds must not discard a completed fit when the parameter's
        # own conversion method refuses to provide a numerical coordinate.
        return None
    return None


def _wide_builtin_integer(value):
    """Recognize stock integers outside binary64's consecutive integer range."""
    cls = type(value)
    return ((cls is int or cls is np.int64 or cls is np.uint64 or cls is np.longlong or cls is np.ulonglong)
            and int(value).bit_length() > 53)


def refinement_diagnostics(candidates, selected_params, *, _rank_coordinates=None, _archive_axes=None):
    """Flag range boundaries and interior intervals; this is not completed tuning."""
    if selected_params is None:
        return {"status": "pending_valid_candidate", "parameters": {}}
    numeric_types = (int, float, np.number)
    boolean_types = (bool, np.bool_)
    output = {}
    for parameter, selected in selected_params.items():
        if _rank_coordinates and parameter in _rank_coordinates:
            axis = _rank_coordinates[parameter]
            if axis is None or (coordinate := _rank_coordinate(axis[1])) is None:
                output[parameter] = {"status": "categorical", "selected": selected}
                continue
            declared, chosen = axis
            selected = coordinate if _is_integer_index(chosen) else chosen
            includes_none = any(value is None for value in declared)
            bounds = {}
            for value in declared:
                point = coordinate if value is chosen else _rank_coordinate(value)
                if point is None:
                    continue
                if type(value) is _LONGDOUBLE_SCALAR_TYPE and type(point) is not float:
                    # Keep wide integers and fractions in the compact extended-float encoding.
                    display = value
                elif type(point) is int:
                    display = point if point.bit_length() > 53 else float(point)
                else:
                    display = point
                bounds.setdefault(point, display)
            points = sorted(bounds)
            values = [bounds[p] for p in points]
            if len(values) > 1:
                location = points.index(coordinate)
        else:
            values = [c[parameter] for c in candidates if parameter in c]
            if not isinstance(selected, numeric_types) or isinstance(selected, boolean_types):
                output[parameter] = {"status": "categorical", "selected": selected}
                continue
            includes_none = any(value is None for value in values)
            values = sorted(set(int(v) if _wide_builtin_integer(v) else float(v) for v in values
                                if isinstance(v, numeric_types) and not isinstance(v, boolean_types)))
            if _archive_axes is not None:
                # Report JSON renders NaN and both infinities as null. Record
                # the actual coordinates before that conversion, including
                # the order chosen by this run for incomparable NaNs.
                coordinates = []
                for point in values:
                    if type(point) is float and not math.isfinite(point):
                        point = "nan" if math.isnan(point) else ("+inf" if point > 0 else "-inf")
                    coordinates.append(point)
                _archive_axes[parameter] = {"coordinates": coordinates, "includes_none": includes_none}
            if len(values) > 1:
                location = values.index(int(selected) if _wide_builtin_integer(selected) else float(selected))
        if len(values) < 2:
            output[parameter] = {"status": "single_value_requires_exploration", "selected": selected}
        else:
            status = ("lower_boundary_requires_expansion_or_constraint" if location == 0
                      else "upper_boundary_requires_expansion_or_constraint" if location == len(values) - 1
                      else "interior_interval_requires_refinement")
            output[parameter] = {"status": status, "selected": selected, "values": values}
        if includes_none:
            output[parameter]["includes_none"] = True
    return {"status": "pending_refinement_and_replication", "parameters": output}


class CalibrationFallbackWarning(UserWarning):
    """A calibration search substituted a training-majority classifier."""


@dataclass
class CalibrationResult:
    estimator: object
    report: dict
    # Positional fits keep their source labels, or an empty tuple for unnamed input.
    _positional_input_columns: tuple | None = field(default=None, repr=False, compare=False)


@dataclass
class _ComparisonRecovery:
    unverified_prefix: bool
    loaded_checkpoint: bool = False
    serial_final: bool = False
    batch: _ComparisonBatch | None = None
    refit: Callable[[], CalibrationResult] | None = None


@dataclass
class _ComparisonBatch:
    locks: ExitStack
    pending: deque[Callable[[], None]]
    root: Path | None = None
    studies: dict = field(default_factory=dict)
    evaluations: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)
    closed: bool = False

    def declare(self, root, directories):
        self.root = Path(root).resolve()
        self.studies = {Path(d).resolve().relative_to(self.root).as_posix(): {} for d in directories}
        seal = self.root / "comparison-cv-closed.json"
        if not seal.exists():
            if (self.root / "replications.json").exists() or any(
                    _has_serial_finals(self.root / key) for key in self.studies):
                raise ValueError("Existing comparison folds are incompatible or lack their closed CV record.")
            return
        envelope = json.loads(seal.read_bytes())
        saved = envelope["studies"]
        if envelope.get("sha256") != _digest(saved) or set(saved) != set(self.studies):
            raise ValueError("The serial comparison CV seal is incompatible with these study directories.")
        # Inspect all replications, including those processed later in the
        # launcher, before any partition, CV checkpoint or evaluation write.
        for key, pins in saved.items():
            directory = self.root / key
            evaluations = self.evaluations[key] = {}
            if pins:
                _check_sealed_partition(directory, pins)
            for name, pin in pins.items():
                path = directory / f"{name}-cv.json"
                if not path.is_file():
                    raise ValueError(f"Missing or changed CV checkpoint for {name} after final admission.")
                self.locks.enter_context(_checkpoint_file(path))
                report = json.loads(path.read_bytes())
                if _cv_pin(report) != pin["cv"]:
                    raise ValueError(f"Missing or changed CV checkpoint for {name} after final admission.")
                evaluation_path = directory / f"{name}-evaluation.json"
                if evaluation_path.exists():
                    record = json.loads(evaluation_path.read_bytes())
                    if (not isinstance(record, dict) or report["state"] != "completed"
                            or record.get("model") != name or record.get("fold_plan_sha256") != pin["partition"]
                            or record.get("cv_checkpoint_sha256") != report["checkpoint_sha256"]
                            or record.get("evaluation_sha256") != _digest({
                                k: v for k, v in record.items() if k != "evaluation_sha256"})):
                        raise ValueError(f"Serial evaluation failed its checkpoint or integrity check: {evaluation_path}")
                    evaluations[name] = record
        self.studies = saved
        self.closed = True

    def register(self, directory, models):
        if self.root is None:
            self.declare(directory, [directory])
        key = directory.resolve().relative_to(self.root).as_posix()
        if key not in self.studies or (self.closed and set(models) != set(self.studies[key])):
            raise ValueError("Existing comparison folds are incompatible with these methods or directories.")
        return self.studies[key], self.evaluations.get(key, {})

def _cv_pin(report):
    if report.get("checkpoint_sha256") != _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"}):
        raise ValueError("The sealed CV checkpoint failed its integrity check.")
    _check_calibration_coverage_checkpoint(report)
    folds = set(range(len(report["folds"])))
    if not folds or any(len(c["folds"]) != len(folds) or {f["fold"] for f in c["folds"]} != folds
                        for c in report["candidates"]):
        raise ValueError("The sealed CV checkpoint has incomplete folds.")
    pinned = {key: report.get(key) for key in (
        "fingerprint", "folds", "candidates", "cv_timing", "tuning_seconds", "tuning_seconds_complete",
        "active_threadpools", "global_rng_prefix_changed", "resume_eligible")}
    if report["identity"].get("projection_warning_policy") in _PROJECTION_WARNING_POLICIES:
        # A final attempt can change the deployed winner and coverage reason.
        # The CV seal records only what the folds established before any refit.
        set_coverage_leader(pinned)
    return _digest(pinned)


def _check_sealed_partition(directory, pins):
    plan = directory / "comparison-folds.json"
    receipt = directory / "comparison-folds-receipt.json"
    if plan.is_file() and receipt.is_file():
        payload = json.loads(plan.read_bytes())
        checksum = payload.pop("sha256", None)
        if (checksum == _digest(payload) and json.loads(receipt.read_bytes()) == {"fold_plan_sha256": checksum}
                and all(pin["partition"] == checksum for pin in pins.values())):
            return
    raise ValueError("The sealed comparison fold plan or its receipt is missing or changed.")


def _has_serial_finals(directory):
    if ((directory / "comparison.json").exists() or (directory / "comparison-cv-closed.json").exists()
            or any(directory.glob("*-evaluation.json"))):
        return True
    for path in directory.glob("*-cv.json"):
        report = json.loads(path.read_bytes())
        if report.get("final_fit_attempts") or report.get("state") in {"refitting", "completed"}:
            return True
    return False


@contextmanager
def _serial_comparison_batch(*, _host_reserved=False, root=None, directories=()):
    """Finish CV for every submitted comparison before consuming its final calls."""
    with ExitStack() as locks:
        if not _host_reserved:
            locks.enter_context(_timing_study_lock())
        batch = _ComparisonBatch(locks, deque())
        if root is not None:
            batch.declare(root, directories)
        yield batch
        for check in batch.checks:
            check()
        if not batch.closed and batch.pending:
            write_json(batch.root / "comparison-cv-closed.json",
                       {"studies": batch.studies, "sha256": _digest(batch.studies)})
        while batch.pending:
            batch.pending.popleft()()


def _cv_joblib_settings():
    backend, jobs = get_active_backend()
    return {"backend": f"{type(backend).__module__}.{type(backend).__qualname__}",
            "requested_n_jobs": jobs, "effective_n_jobs": effective_n_jobs(None),
            "inner_max_num_threads": getattr(backend, "inner_max_num_threads", None)}


class _SerialTimingError(RuntimeError):
    """The requested serial measurements cannot be established."""


@contextmanager
def _serial_timing_phase(record):
    """Record the process, effective numerical limits and measured call interval."""
    record["verified"] = False
    with shared_state_guard(), ExitStack() as limits:
        try:
            limits.enter_context(parallel_config(n_jobs=1))
            limits.enter_context(threadpool_limits(limits=1))
            pools = threadpool_info()
            workers = effective_n_jobs(None)
        except (ConcurrentOperationError, CheckedKNNError):
            raise
        except Exception as error:
            raise _SerialTimingError("Could not establish the serial timing limits.") from error
        if not pools:
            raise _SerialTimingError("No native thread pool was visible for the serial timing check.")
        if any(pool["num_threads"] != 1 for pool in pools):
            raise _SerialTimingError("A native thread pool did not accept the serial timing limit.")
        if workers != 1:
            raise _SerialTimingError("Joblib did not accept the serial timing limit.")
        record.update(application_workers=workers, native_threads=1, threadpools=pools,
                      host=platform.node(), pid=os.getpid(),
                      started_utc=datetime.now(timezone.utc).isoformat())
        elapsed = None

        def finish():
            nonlocal elapsed
            if elapsed is None:
                elapsed = time.perf_counter() - start
                record.update(seconds=elapsed, finished_utc=datetime.now(timezone.utc).isoformat())
            return elapsed

        start = time.perf_counter()
        try:
            yield finish
        finally:
            finish()
            # Failed attempts are published too. Check late-loaded libraries
            # before a model exception can be treated as a scientific failure.
            try:
                final_pools = threadpool_info()
            except (ConcurrentOperationError, CheckedKNNError):
                raise
            except Exception as error:
                raise _SerialTimingError("Could not verify the final native thread limits.") from error
            if final_pools != pools:
                record["final_threadpools"] = final_pools
            if not final_pools or any(pool["num_threads"] != 1 for pool in final_pools):
                raise _SerialTimingError("The final native thread limits could not be confirmed.")
            record["verified"] = True


def _serial_worker_overrides(model):
    # Pin the KNN head created by the final NMF fit. Other estimators can
    # inherit the serial Joblib context or expose a deprecated string sentinel.
    try:
        overrides = {}
        for name, value in model.get_params().items():
            parameter = name.rsplit("__", 1)[-1]
            if parameter == "knn_n_jobs" and (type(value) is not int or value != 1):
                overrides[name] = 1
            elif parameter in {"projection_workers", "projection_native_threads"}:
                if not serial_projection(value, 1):
                    overrides[name] = 1
            elif parameter == "n_jobs" and isinstance(value, Integral) and value != 1:
                overrides[name] = 1
        return overrides
    except (ConcurrentOperationError, CheckedKNNError):
        raise
    except Exception as error:
        raise _SerialTimingError("Could not inspect the estimator's worker settings.") from error


def _check_serial_workers(model):
    overrides = _serial_worker_overrides(model)
    if overrides:
        raise _SerialTimingError(f"Serial timing requires one worker and one native thread for {', '.join(overrides)}.")


def _serial_comparison_fit(model, X, y, attempt):
    # Change only the final clone. Explicit worker options take precedence
    # over an outer Joblib context and the native threadpool controller.
    overrides = _serial_worker_overrides(model)
    if overrides:
        try:
            model = model.set_params(**overrides)
        except (ConcurrentOperationError, CheckedKNNError):
            raise
        except Exception as error:
            raise _SerialTimingError("Could not set the estimator's serial timing parameters.") from error
        _check_serial_workers(model)
    # A transformer can change its input even on a failed fit. Every retry
    # and subsequent method starts with the same training values as its CV.
    X, y = _private_input(X), _private_input(y)
    attempt["fit_timing"] = {"worker_parameter_overrides": overrides}
    attempt.setdefault("projection_warning_coverage", {"training": "not_run"})
    with _serial_timing_phase(attempt["fit_timing"]) as finish:
        with fit_guard(), _calibration_phase(attempt, "training"):
            try:
                return model.fit(X, y)
            finally:
                finish()


def _check_registered_callback_reuse(identity):
    if identity.get("registered_fit_callbacks") is True:
        raise ValueError(
            "Checkpoint is ineligible for resume. The checkpoint records fit callback enrollment "
            "but cannot identify the registered callbacks or their state. Use a new checkpoint path "
            "or comparison output directory."
        )


@migration_operation
def calibration_search(estimator, param_grid, X, y, *, cv=_CVDefault.OMITTED, seed=0,
                       threads=1, checkpoint_path=None, refit=True,
                       groups=None, folds=None, data_ids=None, scoring="accuracy",
                       _comparison_recovery=None):
    """Calibrate on training data with complete, resumable per-fold records.

    Fix one ``svm_policy`` across the search and its refit for package-owned
    primal SVMs. Use separate searches to compare policies. Unqualified
    SVM fits cannot win a fold or a refit. The report records the native
    iterations, coefficient source and any refinement separately.

    By default, generate five folds using seed zero and one native numerical
    thread. Supplied folds determine the count unless an explicit ``cv`` is
    given, in which case it must match.
    Candidate/fold loops are serial: ``threads`` limits supported native pools,
    not CV workers. Separate SPA projection controls can override that limit
    or launch processes, so it is not a global concurrency ceiling. ``seed``
    controls generated folds; fix estimator random states separately.

    ``threads`` accepts positive Python/NumPy integer scalars representable by
    the native C-int interface; Boolean and temporal scalars are not counts.
    ``refit`` accepts Python/NumPy Boolean scalars, not numeric 0/1 or arrays.
    These controls are checked before fold generation or checkpoint activity.
    For generated folds, ``seed`` retains sklearn's random-state contract,
    including None and RandomState. Use a fixed integer for reproducible runs.
    With explicit folds, seed does not generate splits but remains in identity;
    changing it can therefore prevent resume even when the folds are unchanged.

    Both fit and held-out-fold prediction warnings are retained. Convergence
    warnings invalidate that candidate. An otherwise successful fold with
    incomplete or unknown SPA worker warning coverage keeps its score as
    provisional. Only candidates with qualified folds enter the refit ranking.
    If that refit fails or lacks qualified coverage, try the next candidate
    and retain every attempt.
    If no candidate qualifies, a standalone search emits
    ``CalibrationFallbackWarning`` and returns a training-majority classifier
    with ``report["is_fallback"]`` set to True.
    With ``refit=False``, only CV is performed and the returned estimator is
    None. This supports staged tuning without intermediate full-data fits.
    Supply one subject ID per row in ``groups`` for group-disjoint CV, or pass
    exhaustive custom ``folds`` accepted by :func:`build_cv_folds`. Optional
    unique ``data_ids``, groups and the exact folds are bound to checkpoints.
    ``scoring`` is ``'accuracy'`` (the default) or ``'balanced_accuracy'``.
    The latter preserves the historical selection objective. Choose the
    objective before tuning; it never switches automatically with class
    proportions and does not change the estimator's decision rule.
    For named tables, the selected refit reports its input container. Known
    numeric estimators and stock pipelines receive validated numeric values
    with the ordered column names. Custom estimators and nonstandard pipelines
    receive positional arrays, as in an array-based search. Supply columns
    in training order when predicting with those returned estimators.
    Explicitly gridded inactive screening parameters produce a warning and
    report diagnostics; selection modes and candidate grids remain unchanged.

    A checkpoint destination has one cooperating writer for the entire call,
    including refit. A concurrent call using the same destination raises
    ``RuntimeError``. Each checkpoint file has its own writer lock. Searches
    in the same process can still raise ``ConcurrentOperationError`` when
    they contend for warning capture or native thread limits. The adjacent
    ``.<filename>.lock`` marker persists after release and must not be removed
    or replaced. Its presence alone does not mean the checkpoint is busy.
    With ``checkpoint_path=None``, no checkpoint files or locks are created.

    Keep callable parameters fixed across fits. For a random transformation,
    give its estimator an integer seed, learn the map in fit, and reuse that
    map in transform. A restart skips the draws belonging to completed folds.
    At fold publication, a checkpoint records the first observed change to
    configuration structure or a captured NumPy RNG. The current run can
    finish. Reusing marked folds for fitting requires a fresh search, even
    for a bookkeeping-only change. To inspect a completed CV-only checkpoint,
    use load_calibration_report(path). Reopening it through calibration_search
    requires the estimator and grid as they were at entry. A callback
    instance mutated by an earlier call can fail the fingerprint check. A change
    confined to the final refit leaves clean folds available for another refit
    from the original configuration.

    An estimator, nested step or grid replacement with registered scikit-learn
    fit callbacks needs a fresh checkpoint path. Its enrollment record cannot
    identify the callback objects or their state. Completed CV-only
    reports can be inspected with load_calibration_report(path).

    The entry fingerprint includes the contents of ordinary NumPy arrays and
    scalars. The fold check also observes supported RNG states, captured record
    scalar flags and the contents of their supported backing arrays. For other
    non-object arrays it observes dtype and shape. Same-dtype edits
    to numbers, fixed-width strings, dates and non-object structured values
    can escape detection when array shape is preserved. The check can also miss
    equal-length byte replacements, mutable globals and state shared across models.
    """
    threads = _validate_threads(threads)
    refit = _validate_refit(refit)
    scoring = _validate_scoring(scoring)
    raw_y = y
    feature_names = _input_feature_names(X)
    X, y, original_y = _check_labeled_data(X, y)
    plain_object_target = _plain_object_strings(y) if scoring == "balanced_accuracy" and y.dtype.kind == "O" else None
    classes, counts = np.unique(y, return_counts=True)
    _validate_class_labels(raw_y, y, classes=classes)
    float_policy = _original_float_target_policy(classes)
    groups = validate_metadata(groups, len(y), name="groups")
    data_ids = validate_metadata(data_ids, len(y), name="data_ids", unique=True)
    split_state = None
    if _private_split_rng(seed):
        split_state = _digest(configuration_identity(seed.get_state(legacy=False)))
    validation_class_counts = []
    folds = build_cv_folds(X, y, cv=cv, seed=seed, groups=groups, folds=folds,
                           _validation_class_counts=validation_class_counts)
    cv = len(folds)
    candidates = list(ParameterGrid(param_grid))
    if not candidates:
        raise ValueError("At least one parameter candidate is required.")
    entry_observation = [] if checkpoint_path is not None else None
    split_limits = []
    identity = _search_identity(estimator, candidates, X, original_y, cv, seed, threads, refit=refit,
                                groups=groups, folds=folds, data_ids=data_ids, scoring=scoring,
                                _observation=entry_observation, _split_limits=split_limits,
                                _feature_names=feature_names)
    svm_heads = _svm_grid(identity)[1] if "svm_policy" in identity else {}
    if identity["software"].get("scikit-learn") not in _AUDITED_TARGET_VERSIONS:
        float_policy = None
    if float_policy is not None:
        identity["original_float_target_policy"] = float_policy
    disqualified_target = float_policy in (_FLOAT_OUTSIDE, _FLOAT_BOUNDARY_FAILED)
    if scoring == "balanced_accuracy":
        identity["balanced_accuracy_support_method"] = _BALANCED_SUPPORT_METHOD
    class_labels = _jsonable(classes)
    identity.update(fold_evidence_version=6, validation_class_counts=validation_class_counts,
                    class_label_evidence={"dtype_kind": classes.dtype.kind,
                                          "labels": json.loads(json.dumps(class_labels, allow_nan=False))})
    if scoring == "balanced_accuracy":
        # sklearn may consult a "unique" cache supplied by the input dtype.
        # Observe its possible presence without invoking user metadata objects.
        identity["class_label_evidence"]["dtype_has_metadata"] = y.dtype.metadata is not None
        cache = _unique_cache_state(y.dtype)
        identity["class_label_evidence"]["has_unique_cache"] = cache is not None
        identity["class_label_evidence"]["opaque_unique_cache"] = cache == "opaque"
        if y.dtype.kind in "US":
            identity["class_label_evidence"]["native_text"] = _native_text_dtype(y.dtype)
        if plain_object_target is not None:
            identity["class_label_evidence"]["plain_string_values"] = plain_object_target
    if type(estimator) is NMFClassifier:
        y = original_y
    # Identity must validate custom cloning before diagnostics clone anything.
    screening_diagnostics = _jsonable(screening_grid_diagnostics(estimator, candidates))
    identity["screening_diagnostics_sha256"] = _json_digest(screening_diagnostics)
    uses_global = _uses_global_rng(estimator, candidates, split_limits)
    ambient_entry = _ambient_mt_token() if uses_global else None
    if uses_global:
        identity["global_rng_entry"] = ambient_entry
    if (split_state is not None and "unverified fit RNG" not in split_limits
            and (not uses_global or ambient_entry is not None)):
        identity["seed"] = split_state
        identity["split_seed_kind"] = "numpy.random.RandomState"
    if _comparison_recovery is not None and _comparison_recovery.unverified_prefix:
        identity["unverified_comparison_prefix"] = True
    serial_final = _comparison_recovery is not None and _comparison_recovery.serial_final
    if serial_final:
        identity["serial_final"] = True
        identity["cv_joblib"] = _cv_joblib_settings()
    fingerprint = _digest(identity)
    request_fields = {
        "scoring": scoring, "class_labels": class_labels, "class_counts": counts.tolist(),
        "folds": [{"training_indices": training.tolist(), "validation_indices": validation.tolist()}
                  for training, validation in folds],
    }
    writer = _checkpoint_file(checkpoint_path)
    closed_cv = serial_final and _comparison_recovery.batch.closed
    if serial_final:
        # Retain writer ownership over the gap between this CV and its refit.
        writer = nullcontext(Path(checkpoint_path) if closed_cv else _comparison_recovery.batch.locks.enter_context(writer))
    decision = identity.get("knn_decision")
    if decision is not None:
        from ._checked import record_routes
    with writer as path, calibration_projection_pool(), search_scope(decision):
        loaded_checkpoint = path is not None and path.exists()
        if closed_cv and not loaded_checkpoint:
            raise ValueError("Missing CV checkpoint after final admission.")
        if _comparison_recovery is not None:
            _comparison_recovery.loaded_checkpoint = loaded_checkpoint
        if loaded_checkpoint:
            if _comparison_recovery is not None and _comparison_recovery.unverified_prefix:
                raise ValueError("Cannot reuse folds after an unverifiable comparison RNG prefix.")
            report = _decode_calibration_report(path.read_bytes())
            if report.get("fingerprint") != fingerprint:
                raise ValueError("Checkpoint is incompatible with these data, settings, software, or source.")
            saved_digest = report.get("checkpoint_sha256")
            if saved_digest != _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"}):
                raise ValueError("Checkpoint content failed its integrity check.")
            _check_screening_evidence(report)
            if _json_digest(report["identity"]) != fingerprint:
                raise ValueError("Checkpoint identity disagrees with the requested calibration.")
            # These fields are displayed separately from the hashed identity.
            # Use the writer's JSON types: e.g. [False, True] equals [0., 1.] in Python.
            for key, expected in request_fields.items():
                if _json_digest(report.get(key)) != _json_digest(expected):
                    raise ValueError(f"Checkpoint {key} disagrees with the requested calibration.")
            if disqualified_target:
                _check_original_float_scores(report)
            _check_calibration_coverage_checkpoint(report)
            check_decision_records(report)
            _check_registered_callback_reuse(identity)
            if "unverified scalar owner" in split_limits:
                raise ValueError("Cannot verify the backing storage of a captured NumPy scalar in this checkpoint.")
            if "unverified fit RNG" in split_limits:
                raise ValueError(
                    "Checkpoint reuse requires an estimator random state with verifiable clone behavior. "
                    "For restartable fits, use integer seeds in the estimator and its callbacks. "
                    "To keep a live RNG, start a fresh search with a new checkpoint path."
                )
            if uses_global and ambient_entry is None:
                raise ValueError("Checkpoint cannot identify the estimator's global random state; use an integer estimator seed.")
            prefix_changed = uses_global and report.get("global_rng_prefix_changed")
            if not refit and report.get("state") == "cv_completed":
                _check_completed_cv_report(report, report["identity"])
                return CalibrationResult(None, report)
            if prefix_changed:
                # After the last saved fold, a scalar grid needs only score aggregation.
                complete = set(range(cv))
                if (refit or any({f["fold"] for f in c["folds"]} != complete for c in report["candidates"])
                        or any(type(k) is not str or
                               (v is not None and not any(type(v) is t for t in (int, float, bool, str)))
                               for p in candidates for k,v in p.items())):
                    raise ValueError("Checkpoint cannot reproduce the estimator's global random state; use an integer estimator seed.")
            if report.get("resume_eligible") is False:
                raise ValueError("Checkpoint is ineligible for resume. " + report["resume_ineligibility_reason"])
        else:
            report = {"schema_version": 2, "author": "Chang Cheng", "fingerprint": fingerprint,
                      **request_fields, "screening_diagnostics": screening_diagnostics,
                      "identity": identity, "provenance": provenance(threads),
                      "candidates": [{"index": i, "parameters": _jsonable(p), "folds": []}
                                     for i, p in enumerate(candidates)],
                      "tuning_seconds": 0.0, "final_fit_seconds": 0.0, "final_fit_attempts": []}
        previous_seconds = report["tuning_seconds"]
        start = time.perf_counter()
        cv_interval = None
        if serial_final and not closed_cv:
            report.setdefault("tuning_seconds_complete", True)
            for interval in report.get("cv_timing", []):
                if interval.get("state") == "running":
                    interval["state"] = "unknown_after_last_checkpoint"
                    report["tuning_seconds_complete"] = False

        def checkpoint():
            # Cleanup may run during unwinding. Preserve the last clean
            # checkpoint and let the enclosing guard raise the rejection.
            if path is not None and not fit_rejected():
                report["checkpoint_sha256"] = _digest({k: v for k, v in report.items() if k != "checkpoint_sha256"})
                write_json(path, report)

        def record_cv_elapsed():
            elapsed = time.perf_counter() - start
            report["tuning_seconds"] = previous_seconds + elapsed
            if cv_interval is not None:
                cv_interval.update(seconds=elapsed, finished_utc=datetime.now(timezone.utc).isoformat())

        def callback_enrollment_changed(record=None):
            initial = identity.get("lbfgs_fit_callbacks")
            return initial is not None and (
                ("_skl_callbacks" in vars(estimator)) is not initial
                or record is not None and record.get("lbfgs_fit_callbacks", initial) is not initial)

        @contextmanager
        def cv_work():
            if cv_interval is None:
                yield
                return
            checkpoint()  # A process death may leave only the measured subtotal at this boundary.
            try:
                yield
            except BaseException as error:
                cv_interval.update(state="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                                   error_type=type(error).__name__)
                # Interrupted user code can advance RNGs or captured parameters
                # even though this fold did not produce a reusable score.
                if ambient_entry is not None and _ambient_mt_token() != ambient_entry:
                    report["global_rng_prefix_changed"] = True
                if (entry_observation is not None and check_configuration(after_fold=True)
                        or callback_enrollment_changed()):
                    report.update(resume_eligible=False, resume_ineligibility_reason=(
                        "Estimator or candidate configuration changed during interrupted calibration."))
                raise
            else:
                cv_interval["state"] = "completed"
            finally:
                record_cv_elapsed()
                checkpoint()

        previous_files = {}

        def check_configuration(*, after_fold=False):
            """Check source on every call and report observed drift at fold publication."""
            if decision is not None and search_decision(estimator, candidates) != decision:
                raise CheckedKNNError("Checked KNN runtime changed during calibration.")
            if path is not None:
                _check_transform_output(identity["sklearn_transform_output"])
            if (path is not None and
                    get_config()["skip_parameter_validation"] != identity["sklearn_skip_parameter_validation"]):
                raise ValueError("Scikit-learn parameter validation changed during calibration.")
            observation = [] if after_fold and entry_observation is not None else None
            sources = implementation_sources(estimator, candidates, _previous_files=previous_files,
                                             _observation=observation, _split_seed=seed)
            if sources != identity["implementation_source"]:
                raise ValueError("Estimator implementation source changed during calibration.")
            return observation is not None and observation != entry_observation

        if not closed_cv:
            report["state"] = "calibrating"
            report.pop("provisional_score_leader", None)
            report.pop("coverage_selection_reason", None)
            checkpoint()
        with shared_state_guard(), threadpool_limits(limits=threads):
            remaining_folds = any(len(c["folds"]) < cv for c in report["candidates"])
            if closed_cv and remaining_folds:
                raise ValueError("The closed serial comparison requires all original CV folds.")
            if not serial_final or remaining_folds:
                report["active_threadpools"] = threadpool_info()
            if serial_final and remaining_folds:
                cv_interval = {"state": "running", "seconds": 0.0, "joblib": identity["cv_joblib"], "native_threads": threads,
                               "threadpools": report["active_threadpools"], "host": platform.node(),
                               "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}
                report.setdefault("cv_timing", []).append(cv_interval)
                cv_interval["finished_utc"] = cv_interval["started_utc"]
                start = time.perf_counter()
            with cv_work():
                for params, candidate in zip(candidates, report["candidates"], strict=True):
                    active_decision = candidate_decision(decision, candidate["index"])
                    next_projection_candidate()
                    completed = {f["fold"] for f in candidate["folds"]}
                    for fold, (training, validation) in enumerate(folds):
                        if fold in completed:
                            continue
                        check_configuration()
                        record = {"fold": fold, "fit_seconds": 0.0, "prediction_seconds": 0.0,
                                  "projection_warning_coverage": {"training": "not_run", "validation": "not_run"}}
                        if active_decision is not None:
                            record["knn_decision"] = active_decision
                        fitted = None
                        projection = None
                        # Include cloning and parameter setup. Estimators may
                        # translate a rejected fit into a candidate failure.
                        with fit_guard(), warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            try:
                                # Grid entries may themselves be estimators. Clone them
                                # too so replacement steps cannot retain another fold's
                                # fitted state or mutate the caller's candidate objects.
                                fitted = clone(estimator).set_params(**clone(params, safe=False))
                                names = feature_names if feature_names is not None and _numeric_schema_estimator(fitted) else None
                                fit_start = time.perf_counter()
                                try:
                                    training_X, training_y = _named_matrix(X[training], names), y[training]
                                    with fit_guard(), _calibration_phase(record, "training"):
                                        if "lbfgs_fit_callbacks" in identity:
                                            record["lbfgs_fit_callbacks"] = "_skl_callbacks" in vars(fitted)
                                        fitted.fit(training_X, training_y)
                                finally:
                                    record["fit_seconds"] = time.perf_counter() - fit_start
                                _record_fitted_coverage(record, fitted)
                                _record_svm_fit(record, fitted, report, svm_heads.get(candidate["index"]), caught)
                                # A deferred label array can carry the prediction context
                                # into scoring. Observe both operations in the same scope.
                                with fit_guard(), evaluation_scope(active_decision):
                                    inference_start = time.perf_counter()
                                    try:
                                        fold_X = _named_matrix(X[validation], names)
                                        check_knn_query(fitted, fold_X)
                                        projection = _ProjectionCapture(fitted, fold_warnings=caught)
                                        with (_calibration_phase(record, "validation"), knn_fold_coverage(record),
                                              projection.predict_dispatch_warnings()):
                                            if active_decision is None:
                                                predictions = _call_public_knn_query(fitted, "predict", fold_X, projection)
                                            else:
                                                with record_routes() as routes:
                                                    predictions = _call_public_knn_query(fitted, "predict", fold_X, projection)
                                                if len(routes) != 1 or routes[0]["backend"] != active_decision["backend"]:
                                                    raise CheckedKNNError("Unexpected checked KNN route during validation.")
                                                # Keep the first observed dimensions with the candidate.
                                                # An opaque integral display need not identify its value.
                                                observed = {"index": candidate["index"], **routes[0]["fitted"]}
                                                if candidate.setdefault("knn_fitted", observed) != observed:
                                                    raise CheckedKNNError("Checked candidate dimensions changed between folds.")
                                                record["knn_decision"] = {**active_decision, "route": routes[0]}
                                    finally:
                                        record["prediction_seconds"] = time.perf_counter() - inference_start
                                    # Scoring can be interrupted after it observes class counts.
                                    # Publish the score and its supporting evidence together.
                                    with projection.score_warnings():
                                        score_record = None if disqualified_target else {}
                                        score = _score_calibration_fold(
                                            scoring, y[validation], predictions, classes, caught, score_record,
                                            validation_class_counts[fold],
                                            partial(_calibration_prediction_labels, record, projection))
                                        if disqualified_target:
                                            # Preserve native scorer errors and warnings before rejecting this score.
                                            raise ValueError(_FLOAT_SCORE_ERROR)
                                        score_record.update(_score_fields(scoring, score))
                                        record.update(score_record)
                                nonconverged = _nonconverged(fitted, caught, projection, fold_record=record)
                                record["status"] = "nonconverged" if nonconverged else "valid"
                                if not nonconverged and fold_coverage_gap(record):
                                    record["status"] = "provisional_worker_warning_coverage"
                            except (ConcurrentOperationError, CheckedKNNError):
                                raise
                            except Exception as error:
                                error_start = len(caught)
                                record.update(status="failed", error_type=type(error).__name__, error=str(error))
                                _record_interrupted_svm(record, fitted, svm_heads.get(candidate["index"]))
                        record["warnings"] = _warning_records(caught, classify_convergence=True)
                        if (record["status"] == "failed" and type(estimator) is NMFClassifier
                                and any(w["is_convergence_warning"] for w in record["warnings"][error_start:])):
                            record["nmf_error_display_warning_start"] = error_start
                        if entry_observation is None:
                            check_configuration()
                        if fitted is not None:
                            _record_fit_diagnostics(record, fitted, projection)
                        if projection is not None:
                            projection.add_fold_query_evidence(record)
                        # Diagnostics may call user code. Observe after they finish,
                        # immediately before publishing this fold and its marker.
                        if (entry_observation is not None and check_configuration(after_fold=True)
                                or report.get("resume_eligible") is not False and callback_enrollment_changed(record)):
                            index = candidate["index"]
                            report.update(
                                resume_eligible=False,
                                resume_ineligibility_candidate_index=index,
                                resume_ineligibility_fold=fold,
                                resume_ineligibility_reason=(
                                    "Estimator or candidate configuration changed during calibration "
                                    f"(candidate {index}, fold {fold}). Repeat the entire search using a new "
                                    "checkpoint path or comparison output directory."
                                ),
                            )
                            entry_observation = None
                        if (path is not None and ambient_entry is not None and not report.get("global_rng_prefix_changed")
                                and _ambient_mt_token() != ambient_entry):
                            report["global_rng_prefix_changed"] = True
                        # Diagnostics and configuration checks can run
                        # estimator code after prediction has returned.
                        check_fit_rejection()
                        candidate["folds"].append(record)
                        record_cv_elapsed()
                        checkpoint()
                    valid = len(candidate["folds"]) == cv and all(f["status"] == "valid" for f in candidate["folds"])
                    scores = [f["score"] for f in candidate["folds"]] if valid else []
                    candidate["valid"] = valid
                    candidate.update(_score_fields(scoring, float(np.mean(scores)) if valid else None, mean=True))
                    candidate["fold_score_std"] = float(np.std(scores, ddof=1)) if valid else None
                    candidate["invalid_fold_count"] = sum(f["status"] != "valid" for f in candidate["folds"])
                    if not closed_cv:
                        checkpoint()
            if not serial_final:
                record_cv_elapsed()
            ranked = sorted((c for c in report["candidates"] if c["valid"]),
                            key=lambda c: (-c["mean_score"], c["index"]))
            if not refit:
                selected = ranked[0] if ranked else None
                axes = {}
                refinement = refinement_diagnostics(candidates, None if selected is None else selected["parameters"],
                                                    _archive_axes=axes)
                report.update(state="cv_completed", is_fallback=False, refit_performed=False,
                              selected_candidate_index=None if selected is None else selected["index"],
                              selected_parameters=None if selected is None else selected["parameters"],
                              selected_mean_score=None if selected is None else selected["mean_score"],
                              tuning_complete=False, defaults_frozen=False,
                              refinement_axis_inputs=axes, refinement=mark_inactive_refinement(
                                  refinement, screening_diagnostics, None if selected is None else selected["index"]))
                set_coverage_leader(report)
                checkpoint()
                return CalibrationResult(None, report)

            def fit_selected():
                cost_field = "cumulative_final_fit_seconds" if serial_final else "final_fit_seconds"
                if serial_final:
                    report.setdefault(cost_field, 0.0)
                    report.setdefault("cumulative_final_fit_seconds_complete", True)
                    pending = report.pop("pending_final_fit", None)
                    if pending is not None:
                        if (pending["projection_warning_coverage"]["training"] == "not_run"
                                and not pending.get("fit_timing", {}).get("verified")):
                            # A terminated process may have entered fit after its
                            # last durable checkpoint and before publishing a receipt.
                            pending["projection_warning_coverage"]["training"] = "unknown"
                        pending.update(status="interrupted_before_publication",
                                       seconds=pending.get("fit_timing", {}).get("seconds"))
                        if pending["seconds"] is None:
                            report["cumulative_final_fit_seconds_complete"] = False
                        else:
                            report[cost_field] += pending["seconds"]
                        report["final_fit_attempts"].append(pending)
                report["final_fit_attempt_start_index"] = len(report["final_fit_attempts"])

                def measured_fit(model, labels, attempt, names):
                    pending = report["pending_final_fit"] = dict(attempt, entered_utc=datetime.now(timezone.utc).isoformat())
                    checkpoint()
                    try:
                        return _serial_comparison_fit(model, _named_matrix(X, names), labels, attempt)
                    except BaseException as error:
                        if isinstance(error, (_SerialTimingError, ConcurrentOperationError)) or not isinstance(error, Exception):
                            receipt = attempt.get("fit_timing", {})
                            if "started_utc" in receipt:
                                status = "timing_verification_failed" if isinstance(error, _SerialTimingError) else "interrupted"
                                seconds = receipt.get("seconds")
                                attempt.update(status=status, error_type=type(error).__name__, error=str(error), seconds=seconds)
                                if seconds is None:
                                    report["cumulative_final_fit_seconds_complete"] = False
                                else:
                                    report[cost_field] += seconds
                                report["final_fit_attempts"].append(attempt)
                            elif isinstance(error, ConcurrentOperationError) or not isinstance(error, Exception):
                                attempt.update(status="interrupted_before_fit", error_type=type(error).__name__, seconds=None)
                                report["final_fit_attempts"].append(attempt)
                            report.pop("pending_final_fit")
                        raise
                    finally:
                        # Preserve a completed measured call even if the worker
                        # dies while collecting diagnostics before publishing it.
                        if attempt.get("fit_timing", {}).get("verified"):
                            pending["fit_timing"] = attempt["fit_timing"]
                        checkpoint()

                selected = None
                fitted = None
                report["state"] = "refitting"
                report.pop("provisional_score_leader", None)
                report.pop("coverage_selection_reason", None)
                checkpoint()
                for candidate in ranked:
                    next_projection_candidate()
                    check_configuration()
                    attempt = {"candidate_index": candidate["index"], "parameters": candidate["parameters"],
                               "projection_warning_coverage": {"training": "not_run"}}
                    attempt_start = time.perf_counter()
                    model = None
                    # Deferred comparison refits run after the CV limit has exited.
                    with fit_guard(), warning_state_guard(), warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        try:
                            parameters = clone(candidates[candidate["index"]], safe=False)
                            model = clone(estimator).set_params(**parameters)
                            names = feature_names if feature_names is not None and _numeric_schema_estimator(model) else None
                            if feature_names is not None:
                                attempt["input_container"] = "named_numeric_frame" if names is not None else "positional_array"
                            if serial_final:
                                model = measured_fit(model, y, attempt, names)
                            else:
                                training_X = _named_matrix(X, names)
                                with fit_guard(), _calibration_phase(attempt, "training"):
                                    model = model.fit(training_X, y)
                            active_decision = candidate_decision(decision, candidate["index"])
                            if active_decision is not None:
                                expected = {k: v for k, v in active_decision.items() if k != "implementation"}
                                if type(model) is not NMFClassifier or decision_info(model) != expected:
                                    raise CheckedKNNError("The refitted KNN differs from the search decision.")
                                attempt["knn_decision"] = active_decision
                            elif type(model) is NMFClassifier and decision_info(model) is not None:
                                raise CheckedKNNError("Unexpected checked KNN refit.")
                            _record_fitted_coverage(attempt, model)
                            _record_svm_fit(attempt, model, report, svm_heads.get(candidate["index"]), caught)
                            _record_fit_diagnostics(attempt, model)
                            nonconverged = _nonconverged(model, caught, fold_record=attempt)
                            attempt["status"] = "nonconverged" if nonconverged else "valid"
                            if not nonconverged and coverage_gap(attempt["projection_warning_coverage"]):
                                attempt["status"] = "provisional_worker_warning_coverage"
                            if attempt["status"] == "valid":
                                fitted, selected = model, candidate
                        except (ConcurrentOperationError, CheckedKNNError):
                            raise
                        except Exception as error:
                            if serial_final and isinstance(error, _SerialTimingError):
                                raise
                            attempt.update(status="failed", error_type=type(error).__name__, error=str(error))
                            _record_interrupted_svm(attempt, model, svm_heads.get(candidate["index"]))
                    attempt["warnings"] = _warning_records(caught, classify_convergence=True)
                    check_configuration()
                    attempt["seconds"] = (attempt.get("fit_timing", {}).get("seconds") if serial_final
                                          else time.perf_counter() - attempt_start)
                    if attempt["seconds"] is not None:
                        report[cost_field] += attempt["seconds"]
                    check_fit_rejection()
                    report["final_fit_attempts"].append(attempt)
                    report.pop("pending_final_fit", None)
                    checkpoint()
                    if fitted is not None:
                        break
                if fitted is None:
                    fallback_start = time.perf_counter()
                    fitted = DummyClassifier(strategy="most_frequent")
                    attempt = {"status": "fallback", "reason": "No candidate passed all folds and final refit.",
                               "projection_warning_coverage": {"training": "not_run"}}
                    if feature_names is not None:
                        attempt["input_container"] = "named_numeric_frame"
                    # DummyClassifier only needs the original class frequencies.
                    # A fitting callback can have changed the caller's y in place.
                    fallback_y = np.repeat(classes, counts) if disqualified_target else _label_values(y)
                    if serial_final:
                        measured_fit(fitted, fallback_y, attempt, feature_names)
                        attempt["seconds"] = attempt["fit_timing"]["seconds"]
                    else:
                        training_X = _named_matrix(X, feature_names)
                        with fit_guard(), _calibration_phase(attempt, "training"):
                            fitted = fitted.fit(training_X, fallback_y)
                        attempt["seconds"] = time.perf_counter() - fallback_start
                    report[cost_field] += attempt["seconds"]
                    check_fit_rejection()
                    report["final_fit_attempts"].append(attempt)
                    report.pop("pending_final_fit", None)
                if serial_final:
                    report["final_fit_seconds"] = attempt["seconds"]
                return fitted, selected

            def complete(fitted, selected):
                check_fit_rejection()
                positional_columns = () if feature_names is None else None
                if feature_names is not None:
                    container = report["final_fit_attempts"][-1]["input_container"]
                    report["refit_input_container"] = container
                    if container == "positional_array":
                        positional_columns = tuple(feature_names)
                        report["refit_evaluation_schema"] = "calibration"
                    else:
                        report["refit_evaluation_schema"] = "native"
                report.update(state="completed", is_fallback=selected is None,
                              selected_candidate_index=None if selected is None else selected["index"],
                              selected_parameters=None if selected is None else selected["parameters"],
                              selected_mean_score=None if selected is None else selected["mean_score"],
                              tuning_complete=False, defaults_frozen=False,
                              refinement=mark_inactive_refinement(
                                  refinement_diagnostics(candidates, None if selected is None else selected["parameters"]),
                                  screening_diagnostics, None if selected is None else selected["index"]))
                set_coverage_leader(report)
                checkpoint()
                return CalibrationResult(fitted, report, positional_columns)

            if serial_final:
                def deferred_refit():
                    with search_scope(decision):
                        return complete(*fit_selected())

                _comparison_recovery.refit = deferred_refit
                if not closed_cv:
                    report["state"] = "cv_completed"
                    set_coverage_leader(report)
                    checkpoint()
                return CalibrationResult(None, report)
            fitted, selected = fit_selected()
        result = complete(fitted, selected)
    if _comparison_recovery is None and result.report["is_fallback"]:
        reason = result.report["coverage_selection_reason"]
        coverage_note = f" The recorded coverage selection reason is {reason}." if reason is not None else ""
        with warning_state_guard():
            warnings.warn(
                "No calibration candidate passed every fold and the full-training refit. "
                "Using a training-majority fallback (DummyClassifier). "
                "See report['candidates'] and report['final_fit_attempts'] for details." + coverage_note,
                CalibrationFallbackWarning, stacklevel=3,
            )
    return result


def _unique_native_groups(values, *, return_inverse=False):
    """Reuse exact uniform finite native groups without a sort.

    Only already validated owned numeric arrays reach this private helper.
    Nonuniform and empty arrays retain NumPy's original unique operation.
    Zero inverse codes preserve the original indexing/counting semantics.
    """
    if values.size and values[0] == values[-1] and np.all(values == values[0]):
        unique = values[:1].copy()
        if return_inverse:
            return unique, np.zeros(values.size, dtype=np.intp)
        return unique
    return np.unique(values, return_inverse=return_inverse)


def _evaluation_metadata(y, classes, *, sample_ids, groups, train_sample_ids,
                         train_groups, train_y, min_class_support, min_groups):
    """Validate supplied split metadata before any held-out prediction."""
    for name, value in (("min_class_support", min_class_support), ("min_groups", min_groups)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    sample_ids, sample_id_identity = _validated_unique_metadata(sample_ids, len(y), name="sample_ids")
    groups, group_native = _validate_metadata_snapshot(groups, len(y), name="groups")
    train_count = None
    if train_y is not None:
        raw_train_y = train_y
        train_y = np.asarray(train_y)
        if train_y.ndim != 1 or not len(train_y):
            raise ValueError("train_y must contain both fitted binary classes in a one-dimensional array.")
        _validate_class_labels(raw_train_y, train_y)
        train_y = _label_values(train_y)
        if not np.all(np.isin(train_y, classes)) or len(np.unique(train_y)) != 2:
            raise ValueError("train_y must contain both fitted binary classes in a one-dimensional array.")
        train_count = len(train_y)
    for name, values in (("train_sample_ids", train_sample_ids), ("train_groups", train_groups)):
        if values is not None:
            array = np.asarray(values, dtype=object)
            if array.ndim != 1:
                raise ValueError(f"{name} must match rows as a one-dimensional array.")
            if train_count is None:
                train_count = len(array)
    if train_count == 0:
        raise ValueError("Training metadata must not be empty.")
    train_sample_ids, train_sample_id_identity = _validated_unique_metadata(train_sample_ids, train_count, name="train_sample_ids")
    train_groups, train_group_native = _validate_metadata_snapshot(train_groups, train_count, name="train_groups")
    if train_sample_ids is not None:
        if sample_ids is None:
            raise ValueError("sample_ids are required when train_sample_ids are supplied.")
        # Each validated array has one ID family. Compare without coercing IDs.
        if isinstance(train_sample_ids[0], str) != isinstance(sample_ids[0], str):
            raise ValueError("Training and evaluation sample IDs must use the same identifier type (numeric or string).")
        if _metadata_overlap(train_sample_ids, train_sample_id_identity,
                             sample_ids, sample_id_identity):
            raise ValueError("Training and evaluation sample IDs must not overlap.")
    # Preserve the original point of group work: sample-ID rejection has
    # already completed. All grouping uses the snapshots validated above.
    group_unique = train_group_unique = None
    group_inverse = None
    mixed_group_disjoint = False
    mixed_group_overlap = None
    native_groups = (group_native is not None
                     and group_native.dtype.type in _NATIVE_ID_TYPES
                     and (train_groups is None
                          or (train_group_native is not None
                              and train_group_native.dtype.type in _NATIVE_ID_TYPES)))
    # Bound the complete canonical workload; pure primitive fast sets stay.
    if (native_groups
            and (group_native.dtype.type is np.longdouble
                 or (train_group_native is not None
                     and train_group_native.dtype.type is np.longdouble))
            and len(group_native) + (0 if train_group_native is None
                                     else len(train_group_native)) <= 8
            and type(y) is np.ndarray and y.ndim == 1 and y.dtype.kind in "biufUS"
            and type(classes) is np.ndarray and classes.ndim == 1
            and classes.dtype.kind in "biufUS"):
        native_groups = False
    if native_groups and group_native.dtype.type is np.longdouble:
        group_unique, group_inverse = _unique_native_groups(group_native, return_inverse=True)
        if (train_groups is not None
                and (group_native.dtype == train_group_native.dtype
                     or train_group_native.dtype.type is np.longdouble)):
            train_group_unique = _unique_native_groups(train_group_native)
        group_keys = group_set = train_group_set = None
        if train_groups is not None and train_group_unique is None:
            train_group_set = set(train_groups.tolist())
    elif native_groups:
        # Exact primitive snapshots convert to Python int/float objects.
        group_keys = groups
        group_set = set(group_keys.tolist())
        if (train_groups is not None
                and group_native.dtype != train_group_native.dtype
                and train_group_native.dtype.type is np.longdouble):
            train_group_unique = _unique_native_groups(train_group_native)
            train_group_set = None
        else:
            train_group_set = None if train_groups is None else set(train_groups.tolist())
    else:
        # Keep the complete original key order for mixed types and subclasses.
        group_keys = None if groups is None else _metadata_keys(groups)
        group_set = None if group_keys is None else set(group_keys.tolist())
        train_group_set = None if train_groups is None else set(_metadata_keys(train_groups).tolist())
    if (native_groups and train_groups is not None
            and group_native.dtype != train_group_native.dtype
            and (group_unique is not None or train_group_unique is not None)):
        # Canonicalize only endpoints first. Python numeric keys compare
        # exactly across formats; native arrays never undergo mixed coercion.
        query_bounds = (None if not group_unique.size else
                        _metadata_keys(np.asarray(group_unique[[0, -1]], dtype=object))) if group_unique is not None else (
                            None if not group_set else (min(group_set), max(group_set)))
        training_bounds = (None if not train_group_unique.size else
                           _metadata_keys(np.asarray(train_group_unique[[0, -1]], dtype=object))) if train_group_unique is not None else (
                               None if not train_group_set else (min(train_group_set), max(train_group_set)))
        if query_bounds is not None and training_bounds is not None:
            mixed_group_disjoint = bool(query_bounds[1] < training_bounds[0]
                                        or training_bounds[1] < query_bounds[0])
        if not mixed_group_disjoint:
            comparison_dtype = _exact_metadata_promotion(
                group_native.dtype, train_group_native.dtype,
                query_bounds, training_bounds)
            if comparison_dtype is not None:
                # Only comparison values widen. Native counts, inverse codes,
                # original report objects and caller storage remain unchanged.
                query_comparison = (group_unique if group_unique is not None
                                    else np.unique(group_native))
                training_comparison = (train_group_unique if train_group_unique is not None
                                       else np.unique(train_group_native))
                query_comparison = query_comparison.astype(comparison_dtype, copy=False)
                training_comparison = training_comparison.astype(comparison_dtype, copy=False)
                # Group promotion is complete here; two-field identities
                # deliberately bypass the sample-only promotion route.
                mixed_group_overlap = _metadata_overlap(
                    groups, (query_comparison, None),
                    train_groups, (training_comparison, None))
                del query_comparison, training_comparison
            else:
                if group_set is None:
                    group_set = _native_float_key_set(group_unique)
                    if group_set is None:
                        group_set = set(_metadata_keys(np.asarray(group_unique, dtype=object)).tolist())
                if train_group_set is None:
                    train_group_set = _native_float_key_set(train_group_unique)
                    if train_group_set is None:
                        train_group_set = set(_metadata_keys(np.asarray(train_group_unique, dtype=object)).tolist())
    if train_groups is not None:
        if groups is None:
            raise ValueError("groups are required when train_groups are supplied.")
        if isinstance(train_groups[0], str) != isinstance(groups[0], str):
            raise ValueError("Training and evaluation groups must use the same identifier type (numeric or string).")
        if (mixed_group_overlap if mixed_group_overlap is not None else
                not mixed_group_disjoint and (_metadata_overlap(train_groups, (train_group_unique, train_group_set),
                                      groups, (group_unique, group_set))
                    if group_unique is not None else train_group_set & group_set)):
            raise ValueError("Training and evaluation groups must not overlap.")
    counts = [int(np.sum(y == label)) for label in classes]
    group_count = (len(group_unique) if group_unique is not None
                   else None if group_set is None else len(group_set))
    low_class_support = min(counts) < min_class_support
    low_group_support = group_count is not None and group_count < min_groups
    metadata = {
        "sample_count": len(y), "class_labels": _jsonable(classes), "class_counts": counts,
        "min_class_support": int(min_class_support), "low_class_support": bool(low_class_support),
        "group_count": group_count, "min_groups": int(min_groups),
        "low_group_support": bool(low_group_support),
        "meets_support_criteria": not (low_class_support or low_group_support),
        "support_criteria_note": "Descriptive reporting thresholds, not a test of statistical independence or significance.",
        "sample_overlap_checked": train_sample_ids is not None,
        "group_overlap_checked": train_groups is not None,
        "training_sample_count": train_count,
        "training_group_count": (None if train_groups is None else
                                 len(train_group_unique) if train_group_unique is not None
                                 else len(train_group_set)),
    }
    if groups is not None:
        if group_unique is not None:
            metadata["per_class_group_count"] = [
                int(np.count_nonzero(np.bincount(group_inverse[y == label],
                                                minlength=len(group_unique))))
                for label in classes]
        else:
            metadata["per_class_group_count"] = [len(set(group_keys[y == label].tolist())) for label in classes]
    if train_y is None:
        baseline = {"available": False, "reason": "Training labels were not supplied; majority class was not inferred from evaluation labels."}
    else:
        training_counts = [int(np.sum(train_y == label)) for label in classes]
        majority = classes[int(np.argmax(training_counts))]
        baseline = {"available": True, "label": _jsonable(majority),
                    "training_class_counts": training_counts, "class_labels": _jsonable(classes),
                    "tie_rule": "First fitted class when training class counts tie.",
                    "accuracy": float(np.mean(y == majority)),
                    "balanced_accuracy": 0.5 if min(counts) > 0 else None}
    return sample_ids, groups, metadata, baseline


def _evaluation_pipeline_can_share(estimator):
    """Also admit subclasses inheriting Pipeline's public prediction methods."""
    if Pipeline not in type(estimator).__mro__:
        return False
    missing = object()
    for name in ("predict", "predict_proba", "decision_function",
                 "__getattribute__", "__getattr__", "__dict__"):
        if getattr_static(estimator, name, missing) is not getattr_static(Pipeline, name, missing):
            return False
    return _evaluation_head_has_plain_prediction_access(estimator.steps[-1][1])


def _evaluation_head_has_plain_prediction_access(head):
    """Decline dynamic lookup/descriptor policies without evaluating them.

    Existing adapter families' custom methods/callables delegate directly.
    Dynamic score descriptors retain the whole Pipeline lookup/call sequence.
    """
    if not any(base in type(head).__mro__
               for base in (KNeighborsClassifier, LogisticRegression, LinearSVC)):
        return False
    if (getattr_static(type(head), "__getattribute__", object.__getattribute__)
            is not object.__getattribute__
            or getattr_static(type(head), "__getattr__", None) is not None):
        return False
    for name in ("predict", "predict_proba", "decision_function"):
        member = getattr_static(head, name, None)
        if (member is not None and type(member) not in (FunctionType, MethodType)
                and getattr_static(type(member), "__get__", None) is not None):
            return False
    return True


def _evaluation_ordinary_numpy_error_policy():
    """Retain native operations for explicit error and callback policies."""
    return (np.geterr() == {"divide": "warn", "over": "warn",
                            "under": "ignore", "invalid": "warn"}
            and np.geterrcall() is None)


def _evaluation_knn_can_reuse(head, coordinates):
    """A narrow stock KNN boundary; callbacks keep native call order."""
    return (type(head) is KNeighborsClassifier
            and type(coordinates) in (np.ndarray, np.memmap)
            and _evaluation_ordinary_numpy_error_policy()
            and _native_knn_prediction_methods(head)
            and type(head.weights) is str and head.weights in ("uniform", "distance")
            and type(head.metric) is str and head.metric != "pyfunc")


_PUBLIC_DELEGATES = {
    cls: {name: getattr_static(cls, name, None) for name in (
        "predict", "predict_proba", "__sklearn_is_fitted__", "__sklearn_tags__",
        "__getattribute__", "__getattr__", *internal)}
    for cls, internal in ((Pipeline, ("_iter", "_final_estimator")),
                          (GridSearchCV, ("_wrap_namespace_error",)),
                          (RandomizedSearchCV, ("_wrap_namespace_error",)))
}
_IDENTITY_TRANSFORM_METHODS = {name: getattr_static(FunctionTransformer, name, None) for name in (
    "transform", "_transform", "get_feature_names_out", "__sklearn_tags__", "__getattribute__",
    "__getattr__", "__ne__", "__eq__")}
_TRANSFORM_IDENTITY = getattr(_function_transformer, "_identity", None)
_KNN_TAGS = getattr_static(KNeighborsClassifier, "__sklearn_tags__")


def _identity_output_mode(step):
    output = getattr_static(step, "_sklearn_output_config", {})
    if type(output) is not dict or any(type(key) is not str for key in output):
        return None
    mode = output["transform"] if "transform" in output else get_config()["transform_output"]
    return mode if type(mode) is str else None


def _plain_identity_step(step, *, purpose="knn"):
    """Qualify a stock identity for KNN input reuse, reporting, or template tags."""
    if step is None or (type(step) is str and step == "passthrough"):
        return True
    if (type(step) is not FunctionTransformer or _TRANSFORM_IDENTITY is None
            or getattr(_function_transformer, "_identity", None) is not _TRANSFORM_IDENTITY
            or any(getattr_static(step, name, None) is not method
                   for name, method in _IDENTITY_TRANSFORM_METHODS.items())):
        return False
    names = getattr_static(step, "feature_names_out", False)
    if (getattr_static(step, "func", False) is not None or getattr_static(step, "validate", None) is not False
            or getattr_static(step, "kw_args", False) is not None
            or (names is not None and not (purpose in ("report", "template")
                                           and type(names) is str and names == "one-to-one"))):
        return False
    mode = _identity_output_mode(step)
    if mode not in ("pandas", "polars"):
        return mode == "default"
    # The search template supplies only tags. A fitted plain transformer
    # can warn in these modes, but still returns the input columns.
    return purpose == "template" or (purpose == "report" and names is None)


def _plain_sequence(value):
    return type(value) is tuple or type(value) is list


def _stored_query_path(estimator):
    """Peek at the terminal object without invoking a public method or a transformer."""
    wrappers = {}
    while type(estimator) is Pipeline or type(estimator) is GridSearchCV or type(estimator) is RandomizedSearchCV:
        if id(estimator) in wrappers:
            return (), None
        wrappers[id(estimator)] = estimator
        if type(estimator) is Pipeline:
            steps = getattr_static(estimator, "steps", None)
            if not _plain_sequence(steps) or not steps:
                return (), None
            last = steps[-1]
            if not _plain_sequence(last) or len(last) != 2:
                return (), None
            estimator = last[1]
        else:
            estimator = getattr_static(estimator, "best_estimator_", None)
    return wrappers.values(), estimator


def _stock_public_delegate(wrapper, *, operation=None):
    return all(getattr_static(wrapper, name, None) is method
               for name, method in _PUBLIC_DELEGATES[type(wrapper)].items()
               if operation is None or name not in ("predict", "predict_proba") or name == operation)


_REPORT_DECISION_METHODS = {cls: getattr_static(cls, "decision_function") for cls in _PUBLIC_DELEGATES}
_REPORT_NMF_TAGS = NMFClassifier.__sklearn_tags__


_REPORT_STEP_HOOKS = {cls: {name: getattr_static(cls, name, None) for name in (
    "__sklearn_tags__", "__sklearn_is_fitted__", "__eq__", "__ne__", "__hash__")} for cls in (
    BinaryScreening, StandardScaler, MinMaxScaler, SimpleImputer, PCA, ColumnTransformer, FunctionTransformer)}


def _stock_report_hooks(step):
    return all(getattr_static(step, name, None) is method for name, method in _REPORT_STEP_HOOKS[type(step)].items())


def _report_numeric_step(step):
    return (type(step) in (BinaryScreening, StandardScaler, MinMaxScaler, SimpleImputer, PCA)
            and _stock_report_hooks(step) and _numeric_schema_estimator(step, fitted=True))


def _report_column_member(step, parents, *, fitted=False):
    if type(step) is str:
        return step in ("drop", "passthrough")
    if fitted and type(step) is FunctionTransformer:
        # ColumnTransformer replaces a fitted passthrough with this transformer.
        return (not _has_input_override(step) and step.func is None
                and type(step.feature_names_out) is str and step.feature_names_out == "one-to-one"
                and _stock_report_hooks(step))
    if not fitted and type(step) is Pipeline:
        return _report_preprocessing_steps((("member", step),), parents, purpose="template") is not None
    return _report_numeric_step(step)


def _report_column_step(step, parents):
    if (type(step) is not ColumnTransformer or _has_input_override(step)
            or not _stock_report_hooks(step) or id(step) in parents):
        return False
    parents = (*parents, id(step))
    for attr in ("transformers", "transformers_"):
        members = getattr_static(step, attr, ())
        if type(members) not in (list, tuple):
            return False
        for item in members:
            if type(item) not in (list, tuple) or len(item) != 3 or type(item[0]) is not str:
                return False
            if not _report_column_member(item[1], parents, fitted=attr == "transformers_"):
                return False
            # The fitted list includes a remainder only if columns were left
            # over. Template tags inspect the explicitly listed transformers.
            if (attr == "transformers_" and item[0] == "remainder"
                    and not _report_column_member(getattr_static(step, "remainder", None), parents)):
                return False
    return True


_REPORT_PREPROCESSOR_METHODS = {name: getattr_static(Pipeline, name, None) for name in (
    "transform", "_can_transform", "get_metadata_routing", "__eq__", "__ne__")}


def _report_preprocessing_steps(steps, parents=(), *, purpose="report"):
    """Qualify preprocessing, or locate the first step changing the input columns."""
    transformed = []
    for pair in steps:
        if not _plain_sequence(pair) or len(pair) != 2 or type(pair[0]) is not str:
            return None
        name, step = pair
        if _plain_identity_step(step, purpose="report" if purpose == "first_change" else purpose):
            if type(step) is FunctionTransformer:
                if not _stock_report_hooks(step):
                    return None
                if purpose != "first_change":
                    transformed.append((name, step))
            continue
        if type(step) is Pipeline:
            children = getattr_static(step, "steps", None)
            if (id(step) in parents or not _plain_sequence(children) or not children
                    or not _stock_public_delegate(step)
                    or any(getattr_static(step, method, None) is not original
                           for method, original in _REPORT_PREPROCESSOR_METHODS.items())):
                return None
            nested = _report_preprocessing_steps(children, (*parents, id(step)), purpose=purpose)
            if nested is None:
                return None
            if purpose == "first_change" and nested:
                return nested
            transformed.extend(nested)
        elif purpose == "first_change":
            return [(name, step)]
        elif _report_numeric_step(step) or _report_column_step(step, parents):
            transformed.append((name, step))
        else:
            return None
    return transformed


_TEMPLATE_TAG_METHODS = {
    cls: (getattr_static(cls, "__sklearn_tags__"),
          tuple((base, vars(base).get("__sklearn_tags__")) for base in cls.__mro__)) for cls in (
        Pipeline, ColumnTransformer, FunctionTransformer, BinaryScreening,
        StandardScaler, MinMaxScaler, SimpleImputer, PCA, NMFClassifier, LogisticRegression,
        KNeighborsClassifier, FeatureSPA, Normalizer, Binarizer)
}


def _template_string(value):
    return type(value) is str or type(value) is np.str_


def _report_template_tags(step, parents=(), *, knn=False, numeric_templates=None):
    """Qualify only the code reached while the search reads its template's tags."""
    kind = type(step)
    if not knn and (kind is KNeighborsClassifier or kind is FeatureSPA):
        return False
    if kind is Normalizer or kind is Binarizer:
        if numeric_templates is None:
            return False
        numeric_templates.append(step)
    if not any(kind is cls for cls in _TEMPLATE_TAG_METHODS):
        return False
    if knn and _plain_instance_state(step) is None:
        return False
    method, bases = _TEMPLATE_TAG_METHODS[kind]
    if (getattr_static(step, "__sklearn_tags__", None) is not method
            or any(vars(base).get("__sklearn_tags__") is not original for base, original in bases)
            or getattr_static(kind, "__getattribute__") is not object.__getattribute__
            or getattr_static(kind, "__getattr__", None) is not None
            or any(getattr_static(kind, name, None) is not getattr(object, name)
                   for name in ("__eq__", "__ne__", "__hash__"))):
        return False

    # Pipeline compares members with "passthrough". ColumnTransformer hashes
    # the declared transformers for its drop/passthrough test. Neither runs
    # transforms, evaluates column selectors or follows fitted clones here.
    if kind is Pipeline or kind is ColumnTransformer:
        if id(step) in parents:
            return False
        parents = (*parents, id(step))
        pipeline = kind is Pipeline
        members = getattr_static(step, "steps" if pipeline else "transformers", None)
        if type(members) is not list and type(members) is not tuple:
            return False
        for item in members:
            if (type(item) is not list and type(item) is not tuple) or len(item) != (2 if pipeline else 3):
                return False
            child = item[1]
            if child is None and pipeline:
                continue
            if type(child) is str and (child == "passthrough" or (not pipeline and child == "drop")):
                continue
            if not _report_template_tags(child, parents, knn=knn, numeric_templates=numeric_templates):
                return False
        return True

    # Only parameters consumed by stock tags need a callback-free scalar.
    # For example the template's transform function and output mode are unused.
    if kind is FunctionTransformer:
        validate = getattr_static(step, "validate", None)
        if type(validate) is not bool and type(validate) is not np.bool_:
            return False
        if not validate:
            return True
        sparse = getattr_static(step, "accept_sparse", None)
        return type(sparse) is bool or type(sparse) is np.bool_
    if kind is StandardScaler:
        with_mean = getattr_static(step, "with_mean", None)
        return type(with_mean) is bool or type(with_mean) is np.bool_
    if kind is SimpleImputer:
        missing = getattr_static(step, "missing_values", object())
        pandas = sys.modules.get("pandas")
        if pandas is not None and missing is getattr_static(pandas, "NA", object()):
            return True
        return any(type(missing) is cls for cls in (
            type(None), bool, int, float, str, np.bool_, np.str_, *_NATIVE_ID_TYPES))
    if kind is PCA:
        solver = getattr_static(step, "svd_solver", None)
        effective = getattr_static(step, "_fit_svd_solver", solver)
        return (_template_string(solver) and _template_string(effective)
                and (effective != "randomized"
                     or _template_string(getattr_static(step, "power_iteration_normalizer", None))))
    if kind is LogisticRegression:
        return _template_string(getattr_static(step, "solver", None))
    if kind is KNeighborsClassifier:
        # sklearn compares the metric with strings while reading the template's
        # tags. A callable metric can inherit ordinary identity comparison.
        return _plain_knn_string_comparison(getattr_static(step, "metric", None))
    return True


def _report_search_template(search, *, knn=False, numeric_templates=None):
    refit = getattr_static(search, "refit", None)
    if refit is not True and type(refit) is not np.bool_ and not _template_string(refit):
        # Public method availability truth-tests refit. Plain callable policies
        # only execute during fitting, but a custom truth hook can run now.
        if not callable(refit) or any(_class_field(type(refit), name) is not _MISSING
                                      for name in ("__bool__", "__len__")):
            return False
    return _report_template_tags(getattr_static(search, "estimator", None), knn=knn,
                                 numeric_templates=numeric_templates)


def _stock_heldout_delegate(wrapper):
    return (_stock_public_delegate(wrapper)
            and getattr_static(wrapper, "decision_function", None) is _REPORT_DECISION_METHODS[type(wrapper)]
            and all(getattr_static(wrapper, name, None) is None for name in
                    ("predict_with_probabilities", "predict_with_decision_function")))


def _heldout_report_target(estimator, *, forwards_user_table=False, stored_path=None):
    """Locate fitted facts, raw column selection and attributable projection evidence."""
    outer = estimator, True, None, True
    if type(estimator) not in _PUBLIC_DELEGATES:
        return outer
    wrappers, leaf = _stored_query_path(estimator) if stored_path is None else stored_path
    if (type(leaf) is not NMFClassifier or getattr_static(leaf, "__sklearn_tags__", None) is not _REPORT_NMF_TAGS
            or getattr_static(leaf, "__sklearn_is_fitted__", None) is not None):
        return outer
    # The wrapper's prediction owns validation of stored labels. Preserve its
    # failure report (and the order of any earlier preprocessing error).
    try:
        _validate_class_label(getattr_static(leaf, "positive_label_", None))
    except ValueError:
        return outer
    same_columns = True
    input_screen = None
    capture_terminal = True
    opaque_template = False
    for wrapper in wrappers:
        if not _stock_heldout_delegate(wrapper):
            return outer
        if type(wrapper) is Pipeline:
            steps = getattr_static(wrapper, "steps")
            if not all(_plain_sequence(pair) and len(pair) == 2 for pair in steps):
                return outer
            transformed = _report_preprocessing_steps(steps[:-1])
            if transformed is None:
                return outer
            if same_columns:
                for name, step in transformed:
                    if type(step) is FunctionTransformer:
                        # A table accessor or an output warning can run user
                        # code before the wrapper reaches its terminal step.
                        if forwards_user_table or _identity_output_mode(step) != "default":
                            capture_terminal = False
                        continue
                    if name == "screen" and type(step) is BinaryScreening:
                        input_screen = step
                    same_columns = False
                    break
        elif not _report_search_template(wrapper):
            opaque_template = True
    if opaque_template:
        # The stored winner supplies fit evidence only. Its original template
        # can run user code before the search dispatches a prediction.
        return leaf, same_columns, input_screen, None
    return leaf, same_columns, input_screen, same_columns and capture_terminal


_SCREEN_TRANSFORM = getattr_static(BinaryScreening, "transform")
_SCREEN_SUPPORT = getattr_static(BinaryScreening, "get_support")


def _stored_raw_selection(wrappers, screen):
    """Snapshot a fitted screen only while its mask still describes the raw input."""
    for wrapper in wrappers:
        if not _stock_heldout_delegate(wrapper):
            return None
        if type(wrapper) is not Pipeline:
            continue
        steps = getattr_static(wrapper, "steps")
        first = _report_preprocessing_steps(steps[:-1], purpose="first_change")
        if first is None:
            return None
        if not first:
            continue
        name, step = first[0]
        if (name != "screen" or type(step) is not BinaryScreening or step is not screen
                or getattr_static(screen, "transform", None) is not _SCREEN_TRANSFORM
                or getattr_static(screen, "get_support", None) is not _SCREEN_SUPPORT
                or not _stock_report_hooks(screen)):
            return None
        mask = getattr_static(screen, "support_", None)
        if type(mask) is not np.ndarray or mask.ndim != 1 or mask.dtype.type is not np.bool_:
            return None
        counts = []
        for attr in ("n_constant_features_", "n_infinite_scores_"):
            count = getattr_static(screen, attr, None)
            if type(count) is int or (any(type(count) is cls for cls in _NATIVE_ID_TYPES)
                                      and isinstance(count, np.integer)):
                counts.append((attr[:-1], int(count)))
        return mask.tobytes(), tuple(counts)
    return None


class _StoredSearchWinner(_WrappedMUCap):
    """Observe the stored refit between public calls without running template tags."""

    def __init__(self, estimator, input_screen, recipient, owner):
        super().__init__(recipient, owner)
        self.estimator = estimator
        wrappers, leaf = _stored_query_path(estimator)
        self.path = (*wrappers, leaf)
        self.changed = False
        self.screen = input_screen
        self.selection = _stored_raw_selection(wrappers, input_screen) if input_screen is not None else None

    def observe(self):
        wrappers, leaf = _stored_query_path(self.estimator)
        path = (*wrappers, leaf)
        if len(path) != len(self.path) or any(a is not b for a, b in zip(self.path, path)):
            self.changed = True
            self.selection = None
        elif self.selection is not None:
            try:
                current = _stored_raw_selection(wrappers, self.screen)
            except RecursionError:
                # A callback can replace the original prefix with a deeper tree.
                current = None
            if current != self.selection:
                self.selection = None

    def call(self, method, X):
        self.observe()
        with self.scope():
            result = method(X)
        self.observe()
        return result

    def add_raw_selection(self, diagnostics):
        if self.selection is not None:
            mask, counts = self.selection
            indices = np.flatnonzero(np.frombuffer(mask, dtype=np.bool_))
            diagnostics.update(n_selected_features=len(indices), selected_feature_indices=indices.tolist(),
                               raw_selection_scope="stored_at_public_call_boundaries")
            diagnostics.update(counts)


class _WrappedPrediction(_StoredSearchWinner):
    """Link a stock NMF return to the unchanged array provided by the wrapper."""

    record = None
    nonconverged = False
    mu_rowwise_cap_observed = False
    all_terminal_outputs = True
    pending = None

    def __init__(self, estimator, input_screen, recipient, owner):
        super().__init__(estimator, input_screen, recipient, owner)
        self.outputs = []

    def predict(self, operation, estimator, X):
        # A per-invocation capture is passed directly to the stock method.
        # Fittedness hooks and head callbacks can start independent predictions.
        attempt = _ProjectionCapture(estimator)
        try:
            result = operation(estimator, X, attempt)
            record = attempt.record
            if type(result) is np.ndarray:
                stamp = _observe(_prediction_array_stamp, result)
                if stamp is not None:
                    self.pending.append((ref(result), stamp, record))
                    attempt.mu_rowwise_cap_observed = False
            return result
        finally:
            self.observed |= attempt.mu_rowwise_cap_observed

    def call(self, method, X):
        matched = None
        self.observe()
        self.pending = []
        try:
            with self.scope():
                result = method(X)
            matching = [row for row in self.pending if row[0]() is result]
            if len(matching) == 1 and matching[0][1] == _observe(_prediction_array_stamp, result):
                matched = matching[0]
            return result
        finally:
            # Retain only matched plain outputs. String-label validation and a
            # sliced probability view can otherwise release the original array.
            self.outputs.append(None if matched is None else (result, matched[1], matched[2]))
            self.observed |= any(row is not matched and row[2] is not None
                                 and "last_transform_mu_rowwise_capped_rows" in row[2] for row in self.pending)
            self.pending = None
            self.observe()

    def finish(self):
        # A later score callback or deferred output can overwrite an earlier
        # label array after its public wrapper already returned it.
        for matched in self.outputs:
            self.record = None
            if matched is None:
                self.all_terminal_outputs = False
                continue
            array, stamp, record = matched
            if stamp != _observe(_prediction_array_stamp, array):
                self.all_terminal_outputs = False
                self.observed |= record is not None and "last_transform_mu_rowwise_capped_rows" in record
                continue
            if record and record.get("last_transform_performed"):
                self.record = record
                self.nonconverged |= record["last_transform_converged"] is False
                self.mu_rowwise_cap_observed |= "last_transform_mu_rowwise_capped_rows" in record
        self.observe()


def _prediction_array_stamp(array):
    if type(array) is not np.ndarray:
        return None
    kind = array.dtype.kind
    if kind in "biufSU":
        data = memoryview(array).cast("B") if array.flags.c_contiguous else array.tobytes()
        return array.shape, array.dtype.str, hashlib.sha256(data).digest()
    if kind in "OT":
        # Object and variable-width string arrays contain references or offsets.
        # Hash string contents, preserving embedded NULs and element boundaries.
        digest = hashlib.sha256()
        for value in array.flat:
            if type(value) is not str and type(value) is not np.str_:
                return None
            data = str.encode(value, "utf-8", "surrogatepass")
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
        return array.shape, kind, digest.digest()
    return None


_MASKED_TOLIST = getattr_static(np.ma.MaskedArray, "tolist")


def _plain_probability_storage(score):
    """Return numeric storage only when NumPy supplies the list representation."""
    cls = type(score)
    if (type(cls) is not type or not issubclass(cls, np.ndarray)
            or _class_field(cls, "__getattribute__") is not np.ndarray.__getattribute__):
        return None
    state = _plain_instance_state(score) if _class_field(cls, "__dict__") is not _MISSING else {}
    if state is None or "tolist" in state:
        return None
    method = _class_field(cls, "tolist")
    mask = None
    if issubclass(cls, np.ma.MaskedArray):
        if (method is not _MASKED_TOLIST or type(method) is not FunctionType
                or method.__globals__ is not vars(np.ma.core) or method.__qualname__ != "MaskedArray.tolist"
                or state.get("_baseclass") is not np.ndarray
                or any(_class_field(cls, name) is not _class_field(np.ma.MaskedArray, name)
                       for name in ("_mask", "_baseclass", "_data", "dtype", "shape"))):
            return None
        mask = state.get("_mask")
        if mask is not np.ma.nomask and (type(mask) is not np.ndarray or mask.dtype != np.bool_):
            return None
    elif method is not np.ndarray.tolist:
        return None
    data = np.ndarray.view(score, type=np.ndarray)
    return (data, mask) if data.dtype.kind in "biuf" else None


def _snapshot_probability(score):
    storage = _plain_probability_storage(score)
    if storage is None:
        return None
    data, mask = storage
    return data.copy() if mask is None else np.ma.array(data, mask=mask, copy=True)


def _heldout_input_width(estimator, *, failed=False):
    """Read the fitted input width without calling a search template's tags again."""
    seen = set()
    opaque_failure = False
    while any(type(estimator) is cls for cls in (Pipeline, FeatureUnion, GridSearchCV, RandomizedSearchCV)):
        if id(estimator) in seen:
            return None
        seen.add(id(estimator))
        if type(estimator) in (Pipeline, FeatureUnion):
            steps = getattr_static(estimator, "steps" if type(estimator) is Pipeline else "transformer_list", None)
            if not _plain_sequence(steps) or not steps:
                return None
            first = steps[0]
            if not _plain_sequence(first) or len(first) != 2:
                return None
            estimator = first[1]
        else:
            if failed and not _report_search_template(estimator):
                opaque_failure = True
            estimator = getattr_static(estimator, "best_estimator_", None)
    if opaque_failure:
        width = getattr_static(estimator, "n_features_in_", None)
        if type(width) is int or (any(type(width) is cls for cls in _NATIVE_ID_TYPES)
                                  and isinstance(width, np.integer)):
            return width
        return None
    return getattr(estimator, "n_features_in_", None)


def _heldout_diagnostics(estimator, target, same_columns, capture, input_screen, *, failed=False, fit_terminal=None):
    if same_columns:
        if type(target) in _PUBLIC_DELEGATES:
            return _diagnostics(target, capture, input_width=_heldout_input_width(target, failed=failed),
                                classes_checked=True, fit_terminal=fit_terminal)
        return _diagnostics(target, capture)
    # An upstream transform can reorder, remove, or create columns. Keep the
    # terminal selector and fit measurements in that estimator's coordinates.
    # A prefix can itself call the NMF, so only publish its fitted facts here.
    terminal = _diagnostics(target, {})
    result = {"final_estimator": terminal}
    for key in ("fitted_classifier_type", "classifier_n_iter", "classifier_converged",
                "classifier_convergence_warnings", "svm_diagnostics"):
        if key in terminal:
            result[key] = terminal[key]
    width = _heldout_input_width(estimator, failed=failed)
    if width is not None:
        result["n_features_in"] = int(width)
    if input_screen is not None and hasattr(input_screen, "support_"):
        result.update(_selection_diagnostics(input_screen))
    return result


def _plain_pipeline(wrapper):
    config = get_config()
    steps = getattr_static(wrapper, "steps")
    return (not config["enable_metadata_routing"] and config["transform_output"] == "default"
            and _stock_public_delegate(wrapper)
            and all(_plain_sequence(pair) and len(pair) == 2 and type(pair[0]) is str for pair in steps)
            and all(_plain_identity_step(step) for _, step in steps[:-1]))


_KNN_PREFIX_METHODS = {
    cls: {name: getattr_static(cls, name, None) for name in (
        "transform", "__getattribute__", "__getattr__", "__sklearn_is_fitted__",
        "__sklearn_tags__", "__eq__", "__ne__", *internal)}
    for cls, internal in ((StandardScaler, ()), (MinMaxScaler, ()), (BinaryScreening, ()),
                          (FeatureSPA, ("_projection_options",)), (PCA, ("_transform",)),
                          (SimpleImputer, ("_validate_input",)), (Normalizer, ()), (Binarizer, ()))
}

# Direct preprocessing-module bindings used on dense numeric input. An
# unrecognized sklearn implementation or a rebound helper leaves attribution
# unresolved. Do not traverse an application's call graph or invoke its hooks.
_KNN_NUMERIC_HELPERS = {
    StandardScaler: (("validate_data", validate_data), ("check_is_fitted", check_is_fitted)),
    MinMaxScaler: (("validate_data", validate_data), ("check_is_fitted", check_is_fitted),
                   ("_array_api", _sklearn_array_api)),
    Normalizer: (("validate_data", validate_data), ("normalize", normalize), ("check_array", check_array),
                 ("_array_api", _sklearn_array_api),
                 ("_handle_zeros_in_scale", vars(_preprocessing_data).get("_handle_zeros_in_scale"))),
    Binarizer: (("validate_data", validate_data), ("binarize", binarize), ("check_array", check_array)),
}


def _preprocessing_declaration(function, name):
    code = _declaration_code(function)
    if code is not None and code.co_qualname == name and function.__globals__ is vars(_preprocessing_data):
        return function
    return None


_KNN_TRANSFORM_BODIES = {
    cls: _preprocessing_declaration(getattr_static(declaration["transform"], "__wrapped__", None),
                                    cls.__name__ + ".transform")
    for cls, declaration in _KNN_PREFIX_METHODS.items() if cls in _KNN_NUMERIC_HELPERS
}
_KNN_HANDLE_ZEROS = _preprocessing_declaration(vars(_preprocessing_data).get("_handle_zeros_in_scale"),
                                              "_handle_zeros_in_scale")


_KNN_ARRAY_DEVICE = "array_device" if _sklearn_version == "1.10.0" else "device"
for _kind, _names in ((StandardScaler, ("get_namespace_and_device", "supported_float_dtypes")),
                      (MinMaxScaler, ("get_namespace", _KNN_ARRAY_DEVICE)),
                      (Normalizer, ("get_namespace", _KNN_ARRAY_DEVICE)),
                      (Binarizer, ("get_namespace_and_device", "_find_matching_floating_dtype"))):
    _KNN_NUMERIC_HELPERS[_kind] += tuple((name, vars(_sklearn_array_api).get(name)) for name in _names)


_KNN_NUMERIC_SCALARS = (bool, int, float, np.bool_, *_NATIVE_ID_TYPES)
_KNN_NUMERIC_DTYPES = tuple(type(np.dtype(cls)) for cls in _KNN_NUMERIC_SCALARS)
_KNN_SUPPORTED_FLOAT_DTYPES = vars(_sklearn_array_api).get("supported_float_dtypes")
_KNN_MODIFY_IN_PLACE = vars(_preprocessing_data).get("_modify_in_place_if_numpy")
_KNN_IMPUTER_BASE = SimpleImputer.__mro__[1]
_KNN_IMPUTER_INDICATOR = {name: getattr_static(_KNN_IMPUTER_BASE, name, None) for name in
                         ("_transform_indicator", "_concatenate_indicator")}
_KNN_INDICATOR_METHODS = {name: getattr_static(MissingIndicator, name, None) for name in (
    "transform", "_get_missing_features_info", "__getattribute__", "__getattr__",
    "__sklearn_tags__", "__sklearn_is_fitted__")}
_KNN_SCREEN_NAMES = getattr_static(BinaryScreening, "get_feature_names_out")


def _plain_imputer_indicator(indicator):
    # SimpleImputer fits its own MissingIndicator on a dense boolean mask.
    # Only the precomputed route with its stock dense output is needed here.
    if (type(indicator) is not MissingIndicator or _plain_instance_state(indicator) is None
            or any(getattr_static(indicator, name, None) is not method
                   for name, method in _KNN_INDICATOR_METHODS.items())
            or not _plain_knn_transform_output(indicator)):
        return False
    features = getattr_static(indicator, "features", None)
    sparse = getattr_static(indicator, "sparse", None)
    indices = getattr_static(indicator, "features_", None)
    return (getattr_static(indicator, "_precomputed", None) is True
            and getattr_static(indicator, "error_on_new", None) is False
            and _template_string(features) and features == "missing-only"
            and _template_string(sparse) and sparse == "auto"
            and type(getattr_static(indicator, "_n_features", None)) is int
            and type(indices) is np.ndarray and indices.ndim == 1 and indices.dtype.kind in "iu")


def _plain_imputer_strategy(strategy, keep_empty):
    if _template_string(strategy):
        return True
    # A callable computes statistics only at fit. Transform compares it
    # against strings and may format it in a warning about an empty column.
    if not callable(strategy) or _class_field(type(strategy), "__eq__") is not object.__eq__:
        return False
    if keep_empty or type(strategy) is FunctionType or all(
            _class_field(type(strategy), name) is getattr(object, name)
            for name in ("__format__", "__str__", "__repr__")):
        return True
    # NumPy's array-function reducers format their stored implementation.
    # Inspect the extension's own descriptor without calling a Python hook.
    if type(strategy) is type(np.mean):
        getter = _class_field(type(strategy), "_implementation")
        if type(getter) is GetSetDescriptorType or type(getter) is MemberDescriptorType:
            return type(getter.__get__(strategy, type(strategy))) is FunctionType
    return False


def _stock_knn_output_names(step):
    # Container conversion calls this method before the final pipeline head
    # is looked up. Qualify the name source and any delegated name lookup
    # without invoking a descriptor or formatting application values.
    kind = type(step)
    names = getattr_static(step, "get_feature_names_out", None)
    if kind is BinaryScreening:
        # This package method is wrapped by its warning-state guard. Its
        # support mask, labels and fitted input names are checked with the
        # rest of the transform state.
        return (names is _KNN_SCREEN_NAMES and vars(_screening).get("check_is_fitted") is check_is_fitted
                and vars(_screening).get("_validate_class_labels") is _validate_class_labels)
    if (type(names) is not FunctionType or type(names.__defaults__) is not tuple
            or len(names.__defaults__) != 1 or names.__defaults__[0] is not None):
        return False
    if kind in (SimpleImputer, MissingIndicator):
        namespace = vars(_imputer_base)
        if (not _installed(names, _imputer_base, kind.__name__ + ".get_feature_names_out")
                or namespace.get("check_is_fitted") is not check_is_fitted
                or not _installed(namespace.get("_check_feature_names_in"), _sklearn_validation, "_check_feature_names_in")):
            return False
        if kind is MissingIndicator:
            return (type(getattr_static(step, "n_features_in_", None)) is int
                    and _plain_feature_names(getattr_static(step, "feature_names_in_", None)))
        concatenate = getattr_static(step, "_concatenate_indicator_feature_names_out", None)
        if (not _installed(concatenate, _imputer_base, "_BaseImputer._concatenate_indicator_feature_names_out")
                or not _installed(namespace.get("_get_mask"), _sklearn_mask, "_get_mask")):
            return False
        add = getattr_static(step, "add_indicator", None)
        if type(add) is not bool and type(add) is not np.bool_:
            return False
        if not add:
            return True
        indicator = getattr_static(step, "indicator_", None)
        return (type(indicator) is MissingIndicator and _plain_instance_state(indicator) is not None
                and _stock_knn_output_names(indicator))
    base = vars(_sklearn_base)
    if base.get("check_is_fitted") is not check_is_fitted:
        return False
    if kind in _KNN_NUMERIC_HELPERS:
        return (_installed(names, _sklearn_base, "OneToOneFeatureMixin.get_feature_names_out")
                and _installed(base.get("_check_feature_names_in"), _sklearn_validation, "_check_feature_names_in"))
    if kind in (PCA, FeatureSPA):
        if (not _installed(names, _sklearn_base, "ClassNamePrefixFeaturesOutMixin.get_feature_names_out")
                or not _installed(base.get("_generate_get_feature_names_out"), _sklearn_validation,
                                  "_generate_get_feature_names_out")
                or not _installed(vars(_sklearn_validation).get("_check_feature_names_in"),
                                  _sklearn_validation, "_check_feature_names_in")):
            return False
        width = getattr_static(step, "_n_features_out", None)
        if type(width) is not property:
            return False
        if kind is PCA:
            return _installed(width.fget, _pca_base, "_BasePCA._n_features_out")
        return (_installed(width.fget, _decomposition, "FeatureSPA._n_features_out")
                and type(getattr_static(step, "n_components_", None)) is int)
    return False


def _plain_knn_transform_output(step):
    mode = _identity_output_mode(step)
    if mode == "default":
        return True
    if mode not in ("pandas", "polars") or sys.modules.get(mode) is None:
        return False
    return _stock_knn_output_manager(step, mode)


def _stock_knn_output_manager(step, mode):
    """Check hooks on the output manager, including its default-mode lookup."""
    output = vars(_sklearn_set_output)
    manager = output.get("ADAPTERS_MANAGER")
    if (type(manager) is not output.get("ContainerAdaptersManager")
            or _class_field(type(manager), "__getattribute__") is not object.__getattribute__):
        return False
    if _plain_instance_state(manager) is None:
        return False
    adapters = getattr_static(manager, "adapters", None)
    supported = getattr_static(manager, "supported_outputs", None)
    if type(adapters) is not dict or any(type(key) is not str for key in adapters):
        return False
    if (type(supported) is not property
            or not _installed(supported.fget, _sklearn_set_output, "ContainerAdaptersManager.supported_outputs")):
        return False
    if mode == "default":
        return True
    adapter_class = "PandasAdapter" if mode == "pandas" else "PolarsAdapter"
    adapter = adapters.get(mode)
    keys = getattr_static(step, "_sklearn_auto_wrap_output_keys", None)
    if (type(adapter) is not output.get(adapter_class) or _plain_instance_state(adapter) is None
            or _class_field(type(adapter), "__getattribute__") is not object.__getattribute__
            or type(keys) is not set or any(type(key) is not str for key in keys) or "transform" not in keys):
        return False
    methods = ("create_container", "rename_columns")
    helpers = ("_wrap_data_with_container", "_get_output_config", "_auto_wrap_is_configured",
               "check_library_installed")
    # In 1.10 the output wrapper calls get_feature_names_out directly before
    # handing the names to the adapter. Earlier adapters call get_columns.
    if _sklearn_version != "1.10.0":
        helpers += ("get_columns",)
    return (_stock_knn_output_names(step)
            and all(_installed(getattr_static(adapter, name, None), _sklearn_set_output, adapter_class + "." + name)
                    for name in methods)
            and all(_installed(output.get(name), _sklearn_set_output, name) for name in helpers))


def _plain_knn_transform_state(step):
    # Restrict inspection to the fields used by the dense transform. An RNG
    # used to fit PCA or a user's attached fit records need no inspection.
    def field(name):
        return getattr_static(step, name, _MISSING)

    def flag(name):
        value = field(name)
        return bool(value) if type(value) is bool or type(value) is np.bool_ else None

    def array(name, kinds="buif"):
        value = field(name)
        return (type(value) is np.ndarray or type(value) is np.memmap) and value.dtype.kind in kinds

    kind = type(step)
    if (type(field("n_features_in_")) is not int
            or not _plain_feature_names(getattr_static(step, "feature_names_in_", None))
            or not _plain_knn_transform_output(step)):
        return False
    if kind in _KNN_NUMERIC_HELPERS and flag("copy") is None:
        return False
    if kind is StandardScaler:
        center, scale = flag("with_mean"), flag("with_std")
        return (center is not None and (not center or array("mean_"))
                and scale is not None and (not scale or array("scale_")))
    if kind is MinMaxScaler:
        clip = flag("clip")
        if clip is None or not (array("min_") and array("scale_")):
            return False
        if not clip:
            return True
        bounds = field("feature_range")
        return (type(bounds) is tuple and len(bounds) == 2
                and all(any(type(value) is cls for cls in _KNN_NUMERIC_SCALARS) for value in bounds))
    if kind is Normalizer:
        norm = field("norm")
        return _template_string(norm) and norm in ("l1", "l2", "max")
    if kind is Binarizer:
        threshold = field("threshold")
        return any(type(threshold) is cls for cls in (int, float, *_NATIVE_ID_TYPES))
    if kind is PCA:
        whiten = flag("whiten")
        return (array("components_") and array("mean_") and whiten is not None
                and (not whiten or array("explained_variance_")))
    if kind is SimpleImputer:
        dtypes = (field("_fit_dtype"), field("_fill_dtype"))
        indicator = flag("add_indicator")
        keep_empty = flag("keep_empty_features")
        return (flag("copy") is not None and indicator is not None
                and (not indicator or _plain_imputer_indicator(field("indicator_")))
                and keep_empty is not None and array("statistics_")
                and _plain_imputer_strategy(field("strategy"), keep_empty)
                and all(any(type(value) is cls for cls in _KNN_NUMERIC_DTYPES) for value in dtypes)
                and all(method is not None and getattr_static(_KNN_IMPUTER_BASE, name, None) is method
                        for name, method in _KNN_IMPUTER_INDICATOR.items()))
    if kind is BinaryScreening:
        labels = field("classes_")
        return (array("support_", "biu") and (array("classes_", "buifUS")
                or (type(labels) is np.ndarray and labels.shape == (2,) and labels.dtype.kind in "OT"
                    and all(type(value) is str or type(value) is np.str_ for value in labels))))
    counts = (field("projection_workers"), field("projection_batch_size"), field("projection_native_threads"))
    maxiter = field("nnls_max_iter")
    return (kind is FeatureSPA
            and array("components_") and _template_string(field("projection_solver"))
            and all(type(value) is not bool and type(_count(value)) is int for value in counts)
            and (maxiter is None or (type(maxiter) is not bool and type(_count(maxiter)) is int)))


def _plain_knn_numeric_transform(step):
    """Qualify every numeric transformer in a newly observed delegation."""
    kind = type(step)
    if not _plain_knn_transform_state(step) or not _report_template_tags(step, knn=True, numeric_templates=[]):
        return False
    if kind not in _KNN_NUMERIC_HELPERS:
        return True
    # These transforms resolve their helpers through the live preprocessing
    # module. A replaced helper may redirect the pipeline's terminal step.
    namespace = vars(_preprocessing_data)
    transform = getattr_static(step, "transform", None)
    state = _plain_instance_state(transform) if type(transform) is FunctionType else None
    if state is None:
        return False
    raw = state.get("__wrapped__")
    if raw is None or raw is not _KNN_TRANSFORM_BODIES[kind]:
        return False
    if any(original is None or namespace.get(name) is not original for name, original in _KNN_NUMERIC_HELPERS[kind]):
        return False
    if kind is MinMaxScaler:
        clip = getattr_static(step, "clip", None)
        if type(clip) is not bool and type(clip) is not np.bool_:
            return False
        if clip and (_KNN_MODIFY_IN_PLACE is None or namespace.get("_modify_in_place_if_numpy") is not _KNN_MODIFY_IN_PLACE):
            return False
    if kind is Normalizer:
        norm = getattr_static(step, "norm", None)
        if not _template_string(norm) or (norm == "l2" and namespace.get("row_norms") is not row_norms):
            return False
    if kind is Normalizer or kind is MinMaxScaler:
        device = namespace[_KNN_ARRAY_DEVICE]
        if (vars(_sklearn_array_api).get("supported_float_dtypes") is not _KNN_SUPPORTED_FLOAT_DTYPES
                or not _installed(device, _sklearn_array_api, _KNN_ARRAY_DEVICE)
                or device.__defaults__ is not None or type(device.__kwdefaults__) is not dict
                or device.__kwdefaults__.get("remove_none") is not True):
            return False
        ignored = device.__kwdefaults__.get("remove_types")
        if (type(ignored) is not tuple or len(ignored) != 3
                or any(actual is not expected for actual, expected in zip(ignored, (str, list, tuple)))):
            return False
    if (kind is Normalizer
            and (_KNN_HANDLE_ZEROS is None or namespace["_handle_zeros_in_scale"] is not _KNN_HANDLE_ZEROS)):
        return False
    return True


def _stock_polars_to_numpy(function, module, expired):
    # Polars 2 wraps the implementation with its removed-parameter check.
    # The class also defines several overloads under the same qualified name.
    if expired is not None and _installed(function, expired, "removed_parameters.<locals>.decorate.<locals>.wrapper"):
        cells = function.__closure__
        if not cells or function.__code__.co_freevars != ("function", "params_dict"):
            return False
        try:
            function, removed = (cell.cell_contents for cell in cells)
        except ValueError:
            return False
        if type(removed) is not dict or any(type(key) is not str for key in removed) or (
                "writable" in removed or "allow_copy" in removed):
            return False
    if type(function) is not FunctionType or function.__globals__ is not vars(module):
        return False
    body = _installed_query_code(module, all_definitions=True).get("DataFrame")
    if body is None:
        return False
    code = next((item for item in reversed(body.co_consts)
                 if type(item) is CodeType and item.co_name == "to_numpy"), None)
    defaults = function.__kwdefaults__
    return (function.__code__ == code and type(defaults) is dict and all(type(key) is str for key in defaults)
            and type(defaults.get("order")) is str and defaults["order"] == "fortran"
            and defaults.get("structured") is False and defaults.get("masked", False) is False
            and defaults.get("use_pyarrow") is None)


def _stock_polars_query_frame(cls):
    module = sys.modules.get("polars.dataframe.frame")
    if (type(module) is not ModuleType or type(cls) is not type or cls is not vars(module).get("DataFrame")
            or _class_field(cls, "__getattribute__") is not object.__getattribute__
            or any(_class_field(cls, name) is not _MISSING for name in (
                "_df", "dtype", "iloc", "fit", "__array_interface__", "__array_struct__", "__array_namespace__",
                "__narwhals_dataframe__", "__narwhals_lazyframe__", "__narwhals_series__"))):
        return False
    expired = sys.modules.get("polars._utils.expired")
    if type(expired) is not ModuleType:
        expired = None
    fallback = _class_field(cls, "__getattr__")
    if fallback is not _MISSING and (expired is None or not _installed(fallback, module, "DataFrame.__getattr__")
            or any(not _installed(vars(module).get(name), expired, name)
                   for name in ("raise_for_removed_attributes", "getattr_fallback"))):
        return False
    for name in ("columns", "shape"):
        field = _class_field(cls, name)
        if type(field) is not property or not _installed(field.fget, module, "DataFrame." + name):
            return False
    factory = _class_field(cls, "_from_pydf")
    return (type(factory) is classmethod and _installed(factory.__func__, module, "DataFrame._from_pydf")
            and _class_field(cls, "__new__") is object.__new__
            and _class_field(cls, "__setattr__") is object.__setattr__
            and all(_installed(_class_field(cls, name), module, "DataFrame." + name)
                    for name in ("__array__", "__deepcopy__", "clone"))
            and _stock_polars_to_numpy(_class_field(cls, "to_numpy"), module, expired))


def _plain_polars_projection(X):
    # Numeric provenance comes from observed stock transforms. Reading dtypes
    # or formatting their names here could call a registered Polars extension.
    if not _stock_polars_query_frame(type(X)):
        return False
    runtime = sys.modules.get("polars._plr")
    module = sys.modules["polars.dataframe.frame"]
    state = _plain_instance_state(X)
    return (type(runtime) is ModuleType and state is not None and state.keys() == {"_df"}
            and type(state["_df"]) is vars(runtime).get("PyDataFrame")
            and type(state["_df"]) is vars(module).get("PyDataFrame"))


def _plain_raw_polars_query(X):
    """Recognize built-in integer and floating columns without converting a user dtype."""
    if not _plain_polars_projection(X):
        return False
    runtime = vars(sys.modules["polars._plr"])
    frame = _plain_instance_state(X)["_df"]
    selector, expr, lazy = (runtime.get(name) for name in ("PySelector", "PyExpr", "PyLazyFrame"))
    if not all(type(cls) is type and _class_field(cls, "__getattribute__") is object.__getattribute__
               for cls in (type(frame), selector, expr, lazy)):
        return False
    for cls, names in ((type(frame), ("lazy", "width")), (selector, ("union",)), (lazy, ("select", "collect_schema"))):
        for name in names:
            method = _class_field(cls, name)
            if (type(method) is not MethodDescriptorType or method.__objclass__ is not cls
                    or method.__name__ != name):
                return False
    for cls, name in ((selector, "integer"), (selector, "float"), (expr, "new_selector")):
        method = _class_field(cls, name)
        if (type(method) is not staticmethod or type(method.__func__) is not BuiltinFunctionType
                or method.__func__.__name__ != name):
            return False
    # Select on the native schema before materializing Python dtype objects.
    # Reading the input schema directly can construct or format registered
    # extension types. No rows or array conversions are needed here.
    try:
        numeric = selector.integer().union(selector.float())
        schema = frame.lazy().select([expr.new_selector(numeric)]).collect_schema()
        return type(schema) is dict and len(schema) == frame.width()
    except BaseException as error:
        # An unavailable native schema contributes no evidence about the
        # public conversion. PyO3 also exposes a separate native panic type.
        if isinstance(error, Exception) or type(error) is runtime.get("PanicException"):
            return False
        raise


def _polars_numeric_producer(step, X, previous):
    # Inspect each producer before its public call. An application hook may
    # restore the original binding while producing an unrelated table.
    kind = type(step)
    if kind is FunctionTransformer:
        return (previous and _plain_instance_state(step) is not None and _plain_identity_step(step)
                and _plain_polars_projection(X))
    return (any(kind is cls for cls in _KNN_PREFIX_METHODS) and _plain_instance_state(step) is not None
            and _identity_output_mode(step) == "polars"
            and (_plain_query_input(X) or (previous and _plain_polars_projection(X)))
            and all(getattr_static(step, name, None) is method for name, method in _KNN_PREFIX_METHODS[kind].items())
            and _plain_knn_numeric_transform(step))


def _knn_delegation(wrappers, head, operation):
    """Qualify the public path only when its tree and backend need observation."""
    if (_plain_instance_state(head) is None or getattr_static(head, "__sklearn_is_fitted__", None) is not None
            or not _report_template_tags(head, knn=True)):
        return "unverified"
    # A newly admitted fitted or template transformer requires qualification
    # of the complete fitted prefix. Search templates can differ from winners.
    numeric_templates = []
    transformed = []
    for wrapper in wrappers:
        if _plain_instance_state(wrapper) is None or not _stock_public_delegate(wrapper, operation=operation):
            return "unverified"
        if type(wrapper) is not Pipeline:
            if not _report_search_template(wrapper, knn=True, numeric_templates=numeric_templates):
                return "unverified"
            continue
        steps = getattr_static(wrapper, "steps", None)
        if not _plain_sequence(steps) or not all(
                _plain_sequence(pair) and len(pair) == 2 and type(pair[0]) is str for pair in steps):
            return "unverified"
        # Evaluation sends no metadata. With either boolean routing setting,
        # sklearn forwards empty parameters to the same steps.
        if type(get_config()["enable_metadata_routing"]) is not bool:
            return "unverified"
        for _, step in steps[:-1]:
            if type(step) is FunctionTransformer and _plain_instance_state(step) is None:
                return "unverified"
            if _plain_identity_step(step):
                continue
            kind = type(step)
            if (not any(kind is cls for cls in _KNN_PREFIX_METHODS)
                    or _plain_instance_state(step) is None
                    or any(getattr_static(step, name, None) is not method
                           for name, method in _KNN_PREFIX_METHODS[kind].items())):
                return "unverified"
            transformed.append(step)
    if not transformed:
        return "stock"
    config = get_config()
    if (config["array_api_dispatch"] is not False
            or type(config["skip_parameter_validation"]) is not bool or type(config["assume_finite"]) is not bool
            or any(mode in ("call", "log") for mode in np.geterr().values())):
        return "unverified"
    extended = numeric_templates or any(type(step) is Normalizer or type(step) is Binarizer for step in transformed)
    if extended and any(type(step) not in _KNN_NUMERIC_HELPERS for step in transformed):
        return "unverified"
    if not all(_plain_knn_numeric_transform(step) for step in transformed):
        return "unverified"
    # A public search owns the intermediate tables. Check how each can be
    # converted before a later step or the tree consumes it.
    for step in transformed:
        mode = _identity_output_mode(step)
        if mode in ("pandas", "polars"):
            library = sys.modules.get(mode)
            if type(library) is not ModuleType:
                return "unverified"
            cls = vars(library).get("DataFrame")
            qualifies = _stock_pandas_query_frame if mode == "pandas" else _stock_polars_query_frame
            if not qualifies(cls):
                return "unverified"
    if any(type(step) is FeatureSPA and _count(getattr_static(step, "projection_workers")) > 1
           for step in transformed):
        # Upstream process submissions cannot locate a failed neighbor query.
        # A successful stock query still has its independent tree-counter proof.
        return "stock_with_upstream_workers"
    return "stock"


_CAPTURE_FAILURE_CODE = {kind: _declaration_code(getattr_static(kind, "call"))
                         for kind in (_ProjectionCapture, _StoredSearchWinner)}
_DELEGATE_FAILURE_CODE = {
    (kind, name): _declaration_code(getattr_static(method, "fn", None))
    for kind, declarations in _PUBLIC_DELEGATES.items()
    for name, method in declarations.items() if name in ("predict", "predict_proba")
}
_SEARCH_FAILURE_CODE = _declaration_code(getattr_static(GridSearchCV, "_wrap_namespace_error", None))


def _knn_failure_route(capture, wrappers, operation):
    # This chain is used only after the complete public route qualified.
    # Access to a search's fittedness or a pipeline's prefix is a different
    # call site in the same frame and does not advance the chain.
    route = [(_CAPTURE_FAILURE_CODE.get(type(capture)), ("method",))]
    for wrapper in wrappers:
        kind = type(wrapper)
        code = _DELEGATE_FAILURE_CODE.get((kind, operation))
        if kind is Pipeline:
            route.append((code, (operation,)))
        elif code is not None and "_wrap_namespace_error" in code.co_names:
            route.extend(((code, ("best_estimator_", "_wrap_namespace_error")),
                          (_SEARCH_FAILURE_CODE, ("call",))))
        else:
            route.append((code, ("best_estimator_", operation)))
    return route


def _call_public_knn_query(estimator, operation, X, capture):
    try:
        method = getattr(estimator, operation)
    except Exception:
        if type(capture) is _ProjectionCapture and capture.fold_warnings is not None:
            capture.failed_predict_lookup()
        raise
    if any(type(estimator) is kind for kind in _PUBLIC_DELEGATES):
        wrappers, head = _observe(_stored_query_path, estimator, fallback=((), None))
        if type(head) is KNeighborsClassifier:
            return run_knn_query(head, operation, method, X, invoke=capture.call,
                                 qualify_delegation=partial(_knn_delegation, wrappers, head, operation),
                                 qualify_input=_plain_raw_polars_query,
                                 failure_route=partial(_knn_failure_route, capture, wrappers, operation))
    return run_knn_query(estimator, operation, method, X, invoke=capture.call,
                         failure_route=partial(_knn_failure_route, capture, (), operation))


def _public_query_needs_original(estimator, raw, method=None):
    """Borrow the fitted array only through unchanged, transparent public delegation."""
    if type(raw) is not np.ndarray:
        return False
    if type(estimator) not in (Pipeline, GridSearchCV, RandomizedSearchCV):
        return _knn_needs_original(estimator, raw, method)
    # Ordinary held-out data stop at the identity check, before the full
    # audit of all public methods, no-op steps and search template tags.
    wrappers, leaf = _stored_query_path(estimator)
    if not _knn_needs_original(leaf, raw, method):
        return False
    via_search = False
    for wrapper in wrappers:
        if type(wrapper) is Pipeline:
            if not _plain_pipeline(wrapper):
                return False
            continue
        via_search = True
        if not _stock_public_delegate(wrapper):
            return False
        refit = getattr_static(wrapper, "refit", False)
        if refit is not True and not (type(refit) is str and refit):
            return False
        # The public method checks fittedness, which reads the original
        # search template's tags before delegating to the refitted estimator.
        prefixes, template = _stored_query_path(getattr_static(wrapper, "estimator", None))
        if (type(template) is not KNeighborsClassifier
                or getattr_static(template, "__sklearn_tags__") is not _KNN_TAGS
                or type(getattr_static(template, "metric", None)) not in (str, np.str_)
                or not all(type(prefix) is Pipeline and _plain_pipeline(prefix) for prefix in prefixes)):
            return False
    if via_search:
        # The ordinary outer guard cannot inspect a search wrapper's leaf.
        check_knn_query(leaf, raw)
    return True


def _unchanged_knn_training_query(head, raw, projected):
    # Recover the source only as a candidate. Each head operation separately
    # qualifies its current bindings before receiving a borrowed array.
    if (type(raw) is not np.ndarray or raw.dtype.kind not in "buif"
            or raw is not getattr_static(head, "_fit_X", None)
            or projected.shape != raw.shape or projected.dtype != raw.dtype
            or projected.strides != raw.strides or projected.flags.writeable != raw.flags.writeable
            or projected.flags.aligned != raw.flags.aligned):
        return False
    # A transform can overwrite its input and return it. Compare element
    # bytes to distinguish a genuine identity, including signed zeros.
    element_bytes = np.dtype((np.void, raw.itemsize))
    return np.array_equal(projected.view(element_bytes), raw.view(element_bytes))


def _evaluation_svc_can_reuse(head):
    """Keep native binary SVC thresholding only for inherited stock methods."""
    if LinearSVC not in type(head).__mro__:
        return False
    missing = object()
    return (all(getattr_static(head, name, missing) is getattr_static(LinearSVC, name, missing)
                for name in ("predict", "decision_function", "predict_proba"))
            and _evaluation_ordinary_numpy_error_policy())


def _independent_projection_report(method):
    @wraps(method)
    def evaluate(*args, **kwargs):
        parents = getattr(_wrapper_dispatches, "active", ())
        if not parents and _projection_record.get() is None:
            return method(*args, **kwargs)
        # These synchronous dispatches are already on this thread's call stack.
        # A task getter can be unavailable at entry and restored by an inner
        # callback before it re-enters a saved parent context.
        for receipt in parents:
            receipt.suspended += 1
        token = _projection_record.set(None)
        try:
            return method(*args, **kwargs)
        finally:
            _projection_record.reset(token)
            for receipt in parents:
                receipt.suspended -= 1
    return evaluate


def _returned_output(result, stack, output_capture):
    # Begin observation after the public call. Leave unpacking/indexing in the
    # caller's expression: a failing helper frame would hold its argument via
    # the traceback and postpone destruction of an otherwise temporary result.
    if output_capture is not None:
        stack.enter_context(output_capture.dispatch())
    return result


def _evaluation_metrics(y, predicted, classes, probability, margin):
    """Use the same class order and scores for evaluation and checked replay."""
    positive = classes[1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=classes, average=None, zero_division=0)
    both_classes = len(np.unique(y)) == 2
    auc = ap = None
    ranking_score = probability if probability is not None else margin
    score_type = "probability" if probability is not None else "decision_margin" if margin is not None else None
    if ranking_score is not None and both_classes:
        auc = float(roc_auc_score(y == positive, ranking_score))
        ap = float(average_precision_score(y == positive, ranking_score))
    metrics = {"accuracy": float(accuracy_score(y, predicted)),
               "balanced_accuracy": float(balanced_accuracy_score(y, predicted)) if both_classes else None,
               "roc_auc": auc, "average_precision": ap,
               "precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]),
               "positive_class": _jsonable(positive),
               "confusion_matrix": confusion_matrix(y, predicted, labels=classes).tolist(),
               "confusion_matrix_labels": _jsonable(classes),
               "per_class": [{"label": _jsonable(label), "precision": float(precision[i]),
                              "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
                             for i, label in enumerate(classes)]}
    if not both_classes:
        metrics["undefined_reason"] = "Evaluation split contains only one class; balanced accuracy and ranking metrics omitted."
    return metrics, score_type


@migration_operation
@_independent_projection_report
def evaluate_classifier(estimator, X, y, *, threads=1, sample_ids=None,
                        groups=None, train_sample_ids=None, train_groups=None,
                        train_y=None, min_class_support=10, min_groups=5, _serial_timing=None):
    """Evaluate a fitted classifier or the fitted model in a CalibrationResult.

    Passing the result retains the input column order for custom classifiers
    fitted on positional arrays. With unnamed training input, evaluation uses
    validation columns by position. Use that result with its original fit.
    If its calibration report flags a majority fallback, the evaluation report
    carries ``is_fallback=True``. A bare fitted estimator has no such provenance.

    Optional ``train_y`` defines a training-only majority reference. Subject IDs
    in ``groups`` provide subject counts; with ``train_groups`` they also enforce
    disjoint training/evaluation subjects. Likewise, ``train_sample_ids`` require
    explicit evaluation ``sample_ids`` and reject shared rows. Each paired
    training/evaluation ID array must use the same numeric or string identifier
    type; integer and floating-point IDs are compatible. Metadata is checked
    before prediction. Support thresholds add descriptive flags only;
    they do not alter predictions, scores, numerical status or model selection.
    Ranking metrics use probabilities when available, otherwise genuine binary
    decision margins oriented toward ``classes_[1]``. Margins are recorded
    separately and are never converted into purported probabilities.

    Explicit combined prediction methods keep their own contract. Eligible
    pipelines share preprocessing once; custom outer prediction methods use
    the supplied pipeline APIs. Stock KNN and linear-SVM score reuse preserves
    native decisions, with native calls for uncertain weighted votes, custom
    prediction behavior and explicit NumPy error/handler policies. Warnings
    describe operations actually performed; invalid scores still fail, but
    their default-warning order or duplication may differ from two calls.
    When prediction dispatches a process-parallel SPA projection, diagnostics
    record incomplete worker warning coverage. An otherwise valid evaluation
    then has status ``provisional_worker_warning_coverage``. Observed warnings,
    failures and their existing statuses remain available.

    A recognized BallTree prediction using a Python distance that may run in
    another process also qualifies an otherwise valid result. Its diagnostic
    is ``knn_worker_warning_coverage="potentially_incomplete"``.

    ``threads`` accepts positive Python/NumPy integer scalars within the native
    C-int range. Boolean, temporal, floating-point and array values are rejected
    before prediction or native-runtime initialization.
    """
    # Metadata can invoke user properties before prediction starts.
    wrapped = False
    with fit_guard(), evaluation_scope(None):
        threads = _validate_threads(threads)
        positional_names = None
        calibration_metadata = {}
        if isinstance(estimator, CalibrationResult):
            if estimator.report.get("is_fallback") is True:
                calibration_metadata["is_fallback"] = True
            for key in ("provisional_score_leader", "coverage_selection_reason"):
                if estimator.report.get(key) is not None:
                    calibration_metadata[key] = estimator.report[key]
            positional_names = estimator._positional_input_columns
            estimator = estimator.estimator
            if estimator is None:
                raise ValueError("The calibration result has no fitted estimator.")
        feature_names = _input_feature_names(X)
        forwards_user_table = False
        if feature_names is not None:
            if positional_names is None:
                original_table = X
                expected_names = _fitted_input_names(estimator)
                _check_matching_columns(expected_names, feature_names)
            elif positional_names:
                _check_matching_columns(positional_names, feature_names)
        raw_y = y
        X, y, original_y = _check_labeled_data(X, y)
        _validate_class_labels(raw_y, y)
        raw_classes = estimator.classes_
        classes = np.asarray(raw_classes)
        _validate_class_labels(raw_classes, classes)
        classes = _label_values(classes)
        _validate_class_label(getattr(estimator, "positive_label_", None))
        if len(classes) != 2 or not np.all(np.isin(y, classes)):
            raise ValueError("Evaluation labels must belong to the fitted binary classes.")
        sample_ids, groups, support_diagnostics, majority_reference = _evaluation_metadata(
            y, classes, sample_ids=sample_ids, groups=groups, train_sample_ids=train_sample_ids,
            train_groups=train_groups, train_y=train_y, min_class_support=min_class_support,
            min_groups=min_groups)
        data_sha256 = _data_fingerprint(X, original_y, feature_names)
        if feature_names is not None and positional_names is None:
            if _numeric_schema_estimator(estimator, fitted=True):
                X = _named_matrix(X, feature_names)
            elif expected_names is not None or _has_named_pipeline_stage(estimator):
                # Custom consumers can observe the original index and dtypes,
                # including through a transformer configured for table output.
                # A downstream stage may also own names created by a transform.
                if not _has_pipeline_input_override(estimator):
                    X = original_table
                    forwards_user_table = True
                elif expected_names is None:
                    raise ValueError("Cannot validate raw feature names for this overridden pipeline.")
            else:
                raise ValueError("Cannot verify feature names for a positional estimator. "
                                 "Pass its CalibrationResult or an array in training order.")
        if _serial_timing is not None:
            _check_serial_workers(estimator)
        # A transformer can modify even a plain NumPy query in place. Keep the
        # validated source for the fingerprint and start each raw call from it.
        raw_query = X
        X = _private_query(raw_query)
        stored_path = _stored_query_path(estimator) if any(type(estimator) is cls for cls in _PUBLIC_DELEGATES) else None
        report_target, same_columns, input_screen, capture_terminal = _heldout_report_target(
            estimator, forwards_user_table=forwards_user_table, stored_path=stored_path)
        fit_terminal = None if stored_path is None else stored_path[1]
        recipient = estimator if stored_path is None else fit_terminal
        decision = None
        fitted_knn_policy = None
        if type(estimator) is NMFClassifier and "classifier_" in vars(estimator):
            decision = decision_info(estimator)
            if vars(estimator).get("knn_normalization_") is not None:
                fitted_knn_policy = vars(estimator).get("knn_policy_")
        else:
            checked_terminal = (any(cls is NMFClassifier for cls in type.__dict__["__mro__"].__get__(type(recipient)))
                                and vars(recipient).get("knn_policy_") == "checked")
            wrapped = True if checked_terminal else _nested_checked(estimator, None, fitted=True)
    if wrapped is None:
        reject_wrapped_policy("Cannot rule out a checked KNN branch in the fitted wrapper. "
                         "Use ordinary step lists and pairs or evaluate the fitted classifier directly.")
    if wrapped:
        reject_wrapped_policy("Evaluate the fitted checked NMFClassifier directly.")
    with fit_guard(), evaluation_scope(decision), ExitStack() as report_ownership:
        # Resolve the actual bound terminal method after each public prefix.
        # Earlier callbacks can run a different projection on this same NMF.
        wrapped_recipient = None
        if (stored_path is not None and type(recipient) is NMFClassifier
                and ((capture_terminal is False and not same_columns) or report_target is estimator)
                and all(_stock_heldout_delegate(wrapper) for wrapper in stored_path[0])):
            wrapped_recipient = recipient
            capture_terminal = False
        del stored_path
        # Only an NMF identifiable from the caller or the stored wrapper chain
        # can supply an output witness. Avoid a dynamic __class__ lookup.
        if not capture_terminal or not any(
                cls is NMFClassifier for cls in type.__dict__["__mro__"].__get__(type(recipient))):
            recipient = None
        entry_training_coverage = _stored_training_coverage(report_target)
        # On an opaque delegation path, this describes the stored components at
        # entry. It does not attribute a particular prediction to the stored head.
        prefix_coverage = (fitted_pipeline_coverage(estimator, _stored_training_coverage,
                                                    prefixes_only=report_target is not estimator)
                           if supports_fitted_pipeline_coverage(estimator) else None)
        score_X = None
        if _serial_timing is not None or feature_names is not None:
            # Keep existing copy preparation outside measured prediction intervals.
            if not (_evaluation_pipeline_can_share(estimator) or
                    (type(estimator) is NMFClassifier and
                     (hasattr(estimator, "predict_with_probabilities") or
                      hasattr(estimator, "predict_with_decision_function")))):
                score_X = _private_query(raw_query)
        start = time.perf_counter()
        if decision is not None:
            from ._checked import record_routes
            checked_routes = report_ownership.enter_context(record_routes())
        with (shared_state_guard(),
              (threadpool_limits(limits=threads) if _serial_timing is None
               else _serial_timing_phase(_serial_timing)) as finish_serial_timing,
              warnings.catch_warnings(record=True) as caught,
              projection_warning_coverage() as coverage, knn_warning_coverage(coverage._owner) as knn_coverage):
            # Preserve native-first admission. Retain a warning hold through metrics
            # and diagnostic getters, after a prediction may have changed caller state.
            report_ownership.enter_context(warning_state_guard())
            output_capture = None
            if capture_terminal is None:
                capture = _StoredSearchWinner(estimator, input_screen, report_target, coverage._owner)
            elif wrapped_recipient is not None:
                capture = _WrappedPrediction(estimator, input_screen, wrapped_recipient, coverage._owner)
            elif capture_terminal:
                capture = _ProjectionCapture(report_target)
                if recipient is not None:
                    output_capture = _WrappedMUCap(recipient, coverage._owner)
            else:
                capture = _WrappedMUCap(report_target, coverage._owner)
            projection = capture if capture_terminal else {}
            warnings.simplefilter("always")
            try:
                with (nullcontext() if capture_terminal else capture.dispatch()):
                    probability = margin = None
                    if hasattr(estimator, "predict_with_probabilities"):
                        check_knn_query(estimator)
                        with ExitStack() as output:
                            predicted, all_probabilities = _returned_output(
                                capture.call(estimator.predict_with_probabilities, X), output, output_capture)
                        with (output_capture.dispatch() if output_capture is not None else nullcontext()):
                            probability = all_probabilities[:, 1]
                        prediction_operation = "predict_with_probabilities_call"
                    elif (hasattr(estimator, "predict_with_decision_function")
                          and not hasattr(estimator, "predict_proba")):
                        check_knn_query(estimator)
                        with ExitStack() as output:
                            predicted, margin = _returned_output(
                                capture.call(estimator.predict_with_decision_function, X), output, output_capture)
                        prediction_operation = "predict_with_decision_function_call"
                    elif _evaluation_pipeline_can_share(estimator):
                        check_is_fitted(estimator)
                        projected = X
                        transformed = False
                        polars = sys.modules.get("polars")
                        observe_polars = type(polars) is ModuleType and _observe(_process_backend, 2) is not None
                        numeric_polars = False
                        for _, _, transform in estimator._iter(with_final=False):
                            transformed = True
                            if observe_polars:
                                numeric_polars = _observe(_polars_numeric_producer, transform, projected, numeric_polars)
                            projected = transform.transform(projected)
                        preprocessing = "one_projection" if transformed else "no_projection"
                        head = estimator.steps[-1][1]
                        if (KNeighborsClassifier in type(head).__mro__ and (not transformed or
                                (projected is X and _unchanged_knn_training_query(head, raw_query, projected)))):
                            projected = raw_query
                        if _evaluation_knn_can_reuse(head, projected):
                            score_input = _head_query_input(head, projected, "predict_proba")
                            check_knn_query(head, score_input)
                            all_probabilities = run_knn_query(head, "predict_proba", head.predict_proba, score_input)
                            if _knn_probabilities_preserve_labels(head, score_input, all_probabilities):
                                predicted = head.classes_[all_probabilities.argmax(axis=1)]
                            else:
                                labels_input = _head_query_input(head, projected, "predict")
                                check_knn_query(head, labels_input)
                                predicted = run_knn_query(head, "predict", head.predict, labels_input)
                            with (output_capture.dispatch() if output_capture is not None else nullcontext()):
                                probability = all_probabilities[:, 1]
                            prediction_operation = f"joint_label_and_probability_prediction_{preprocessing}"
                        elif _evaluation_svc_can_reuse(head):
                            margin = head.decision_function(_head_query_input(head, projected, "decision_function"))
                            predicted = head.classes_[(margin > 0).astype(np.intp)]
                            prediction_operation = f"joint_label_and_margin_prediction_{preprocessing}"
                        else:
                            # A transformer may return its own buffer. Derive both
                            # head inputs from the one projection before any edits.
                            qualify_input = (_plain_polars_projection if numeric_polars
                                             and _observe(_plain_polars_projection, projected) else None)
                            labels_input = _head_query_input(head, projected, "predict")
                            check_knn_query(head, labels_input)
                            predicted = run_knn_query(head, "predict", head.predict, labels_input, qualify_input=qualify_input)
                            if hasattr(estimator, "predict_proba"):
                                score_input = _head_query_input(head, projected, "predict_proba")
                                check_knn_query(head, score_input)
                                with ExitStack() as output:
                                    probability = _returned_output(
                                        run_knn_query(head, "predict_proba", head.predict_proba, score_input,
                                                      qualify_input=qualify_input), output, output_capture)[:, 1]
                                prediction_operation = f"joint_label_and_probability_prediction_{preprocessing}"
                            elif hasattr(estimator, "decision_function"):
                                check_knn_query(head)
                                margin = head.decision_function(_head_query_input(head, projected, "decision_function"))
                                prediction_operation = f"joint_label_and_margin_prediction_{preprocessing}"
                            else:
                                prediction_operation = "predict_only"
                    elif _evaluation_knn_can_reuse(estimator, X):
                        if _knn_needs_original(estimator, raw_query, "predict_proba"):
                            X = raw_query
                        check_knn_query(estimator, X)
                        all_probabilities = run_knn_query(estimator, "predict_proba", estimator.predict_proba, X)
                        if _knn_probabilities_preserve_labels(estimator, X, all_probabilities):
                            predicted = estimator.classes_[all_probabilities.argmax(axis=1)]
                        else:
                            labels_input = _head_query_input(estimator, raw_query, "predict")
                            check_knn_query(estimator, labels_input)
                            predicted = run_knn_query(estimator, "predict", estimator.predict, labels_input)
                        with (output_capture.dispatch() if output_capture is not None else nullcontext()):
                            probability = all_probabilities[:, 1]
                        prediction_operation = "joint_label_and_probability_prediction_no_projection"
                    else:
                        if _public_query_needs_original(estimator, raw_query, "predict"):
                            X = raw_query
                        check_knn_query(estimator, X)
                        predicted = _call_public_knn_query(estimator, "predict", X, capture)
                        if hasattr(estimator, "predict_proba"):
                            if _public_query_needs_original(estimator, raw_query, "predict_proba"):
                                score_X = raw_query
                            elif score_X is None:
                                score_X = _private_query(raw_query)
                            check_knn_query(estimator, score_X)
                            with ExitStack() as output:
                                probability = _returned_output(
                                    _call_public_knn_query(estimator, "predict_proba", score_X, capture),
                                    output, output_capture)[:, 1]
                            prediction_operation = "predict_plus_predict_proba_calls"
                        elif hasattr(estimator, "decision_function"):
                            check_knn_query(estimator)
                            if score_X is None:
                                score_X = _private_query(raw_query)
                            margin = capture.call(estimator.decision_function, score_X)
                            prediction_operation = "predict_plus_decision_function_calls"
                        else:
                            prediction_operation = "predict_only"
                if _serial_timing is not None:
                    finish_serial_timing()
                # Deferred outputs can project while their values are checked.
                # Give validation its own activation after the timed public calls.
                validation_capture = output_capture if capture_terminal else capture
                with (validation_capture.dispatch() if validation_capture is not None else nullcontext()):
                    if probability is not None and (not np.all(np.isfinite(probability))
                                                    or np.any((probability < 0) | (probability > 1))):
                        raise ValueError("Nonfinite or invalid predicted probabilities.")
                    if margin is not None:
                        margin = np.asarray(margin)
                        if margin.shape != (len(y),) or not np.all(np.isfinite(margin)):
                            raise ValueError("Decision margins must be a finite one-dimensional binary score.")
                    predicted = _label_values(_validate_class_labels(predicted))
            except (ConcurrentOperationError, CheckedKNNError):
                raise
            except Exception as error:
                incomplete = coverage.incomplete
                if wrapped_recipient is not None:
                    capture.finish()
                # Diagnostic getters can start separate KNN queries after prediction fails.
                prediction_knn_diagnostics = {}
                knn_coverage.add_diagnostics(prediction_knn_diagnostics)
                if _serial_timing is not None:
                    finish_serial_timing()
                if wrapped_recipient is not None and capture.changed:
                    diagnostics = {"prediction_estimator_changed": True}
                elif capture_terminal is None:
                    diagnostics = _diagnostics(estimator, {}, input_width=_heldout_input_width(estimator, failed=True),
                                               classes_checked=True, selector=None)
                else:
                    diagnostics = _heldout_diagnostics(estimator, report_target, same_columns, projection, input_screen,
                                                       failed=True, fit_terminal=fit_terminal)
                if wrapped_recipient is not None:
                    if capture.record is not None:
                        diagnostics.update(_jsonable(capture.record))
                    if capture.mu_rowwise_cap_observed:
                        diagnostics["prediction_mu_rowwise_cap_observed"] = True
                if not capture_terminal and capture.observed:
                    diagnostics["wrapped_mu_rowwise_cap_attribution"] = "unresolved"
                if output_capture is not None and output_capture.observed:
                    diagnostics["output_mu_rowwise_cap_attribution"] = "unresolved"
                if incomplete:
                    diagnostics["projection_worker_warning_coverage"] = "incomplete"
                diagnostics.update(prediction_knn_diagnostics)
                if fitted_knn_policy is not None:
                    diagnostics["knn_policy"] = fitted_knn_policy
                if decision is not None:
                    diagnostics["knn_decision"] = {**decision, "routes": checked_routes}
                if prefix_coverage is not None:
                    diagnostics["training_representation_worker_warning_coverage"] = prefix_coverage
                _record_entry_training_coverage(diagnostics, entry_training_coverage)
                return {**calibration_metadata, "status": "failed", "error_type": type(error).__name__, "error": str(error),
                        "prediction_seconds": (time.perf_counter() - start if _serial_timing is None
                                               else _serial_timing["seconds"]),
                        "warnings": _warning_records(caught),
                        "diagnostics": diagnostics,
                        "support_diagnostics": support_diagnostics, "training_majority_reference": majority_reference,
                        "data_sha256": data_sha256}
        elapsed = time.perf_counter() - start if _serial_timing is None else _serial_timing["seconds"]
        if wrapped_recipient is not None:
            # Callbacks can retain arrays and edit them when later fit
            # diagnostics are read. Metrics and serialized predictions must
            # describe the values observed at the same point as convergence.
            capture.finish()
            predicted = predicted.copy()
            if type(probability) is np.ndarray:
                probability = probability.copy()
            if type(margin) is np.ndarray:
                margin = margin.copy()
        metrics, score_type = _evaluation_metrics(y, predicted, classes, probability, margin)
        probability_snapshot = None
        if wrapped_recipient is not None:
            # An exact ndarray already owns its copy. Freeze passive subclass
            # storage after ranking, without invoking a public serializer.
            if probability is not None and type(probability) is not np.ndarray:
                probability_snapshot = _snapshot_probability(probability)
            capture.observe()
        changed_refit = capture_terminal is None and capture.changed
        changed_prediction_estimator = wrapped_recipient is not None and capture.changed
        if changed_refit or changed_prediction_estimator:
            report_target, same_columns, input_screen = estimator, True, None
        nonconverged = _nonconverged(report_target, caught, projection)
        if not nonconverged and report_target is not estimator:
            # An outer estimator can publish its own independent convergence veto.
            nonconverged = _nonconverged(estimator, caught)
        status = "provisional_nonconvergence" if nonconverged else "valid"
        if changed_prediction_estimator:
            diagnostics = {"prediction_estimator_changed": True}
        elif capture_terminal is None:
            diagnostics = _diagnostics(estimator, {}, input_width=_heldout_input_width(estimator),
                                       classes_checked=True, selector=None)
            if changed_refit:
                diagnostics["refitted_estimator_changed"] = True
                status = "provisional_refit_changed"
            else:
                diagnostics["refitted_estimator"] = _diagnostics(report_target, {})
                capture.add_raw_selection(diagnostics)
        else:
            diagnostics = _heldout_diagnostics(estimator, report_target, same_columns, projection, input_screen,
                                               fit_terminal=fit_terminal)
        if wrapped_recipient is not None:
            if (report_target is estimator and not changed_prediction_estimator and capture.all_terminal_outputs):
                # A nested wrapper need not publish its final NMF's fit flags.
                # Use the stored fit only after this recipient supplied all
                # returned prediction outputs. Preserve any outer fit veto.
                _add_terminal_fit_phases(diagnostics, wrapped_recipient)
                if getattr_static(wrapped_recipient, "converged_", None) is False:
                    status = "provisional_nonconvergence"
            if capture.record is not None:
                diagnostics.update(_jsonable(capture.record))
            if capture.nonconverged:
                status = "provisional_nonconvergence"
            if capture.mu_rowwise_cap_observed:
                diagnostics["prediction_mu_rowwise_cap_observed"] = True
        if changed_prediction_estimator:
            status = "provisional_estimator_changed"
        if capture_terminal and capture.mu_rowwise_cap_observed:
            diagnostics["prediction_mu_rowwise_cap_observed"] = True
            status = "provisional_nonconvergence"
        if coverage.incomplete:
            diagnostics["projection_worker_warning_coverage"] = "incomplete"
        knn_coverage.add_diagnostics(diagnostics)
        if fitted_knn_policy is not None:
            diagnostics["knn_policy"] = fitted_knn_policy
        if decision is not None:
            if not checked_routes or any(r["backend"] != decision["backend"] for r in checked_routes):
                raise CheckedKNNError("Unexpected checked KNN route during evaluation.")
            diagnostics["knn_decision"] = {**decision, "routes": checked_routes}
        if prefix_coverage is not None:
            diagnostics["training_representation_worker_warning_coverage"] = prefix_coverage
        _record_entry_training_coverage(diagnostics, entry_training_coverage)
        fit_diagnostics = diagnostics.get("refitted_estimator", diagnostics.get("final_estimator", diagnostics))
        training_coverage = fit_diagnostics.get("training_projection_worker_warning_coverage")
        if status == "valid" and (coverage.incomplete or knn_coverage.potentially_incomplete
                                  or coverage_gap((entry_training_coverage, training_coverage, prefix_coverage))):
            status = "provisional_worker_warning_coverage"
        if not capture_terminal and capture.observed:
            diagnostics["wrapped_mu_rowwise_cap_attribution"] = "unresolved"
            if status == "valid":
                status = "provisional_projection_attribution"
        if output_capture is not None and output_capture.observed:
            diagnostics["output_mu_rowwise_cap_attribution"] = "unresolved"
            if status == "valid":
                status = "provisional_projection_attribution"
        return {**calibration_metadata,
                "status": status,
                "metrics": metrics, "prediction_seconds": elapsed, "prediction_operation": prediction_operation,
                "ranking_score_type": score_type,
                "warnings": _warning_records(caught),
                "diagnostics": diagnostics,
                "data_sha256": data_sha256,
                "support_diagnostics": support_diagnostics, "training_majority_reference": majority_reference,
                "evaluation_groups": _jsonable(groups),
                "predictions": {"sample_ids": _jsonable(np.arange(len(y)) if sample_ids is None else sample_ids),
                                "true_labels": _jsonable(y), "predicted_labels": _jsonable(predicted),
                                "positive_class_probability": _jsonable(
                                    probability_snapshot if probability_snapshot is not None
                                    and _plain_probability_storage(probability) is not None else probability),
                                "positive_class_decision_margin": _jsonable(margin)}}


def format_evaluation_summary(report):
    """Format class balance, metrics, stage timings and convergence.

    Accept an evaluation report, or a comparison record containing ``evaluation``
    and its tuning/final-fit times. Missing diagnostics remain explicitly absent.
    Timing totals are reported as recorded, never inferred by adding components.
    """
    evaluation = report.get("evaluation", report)
    lines = [f"Evaluation status: {evaluation.get('status', 'unavailable')}."]
    if report.get("is_fallback", evaluation.get("is_fallback")):
        lines.insert(0, "Calibration used a training-majority fallback (DummyClassifier).")
    coverage_reason = report.get("coverage_selection_reason", evaluation.get("coverage_selection_reason"))
    if coverage_reason:
        lines.append(f"Calibration recorded the selection reason {coverage_reason}.")
    leader = report.get("provisional_score_leader", evaluation.get("provisional_score_leader"))
    if leader is not None:
        lines.append(f"Candidate {leader['index']} led the coverage-disqualified candidates "
                     f"with a mean CV score of {leader['mean_score']:.6g}.")
    if "error" in evaluation:
        lines.append(f"Error: {evaluation['error']}")

    def number(value):
        return "unavailable" if value is None else f"{value:.6g}"

    def count(value):
        return "unavailable" if value is None else str(value)

    metrics = evaluation.get("metrics", {})
    diagnostics = evaluation.get("diagnostics", {})
    incomplete = diagnostics.get("projection_worker_warning_coverage") == "incomplete"
    knn_gap = diagnostics.get("knn_worker_warning_coverage") == "potentially_incomplete"
    if incomplete:
        lines.append("Warning coverage is incomplete for SPA projection workers requested during prediction.")
    if knn_gap:
        lines.append("The KNN distance callback may have run in a worker process. Its warnings may be missing.")
    elif diagnostics.get("knn_worker_warning_attribution") == "unverified":
        lines.append("The active process backend recorded work during prediction. "
                     "Whether it ran the stored KNN distance is unknown.")
    if incomplete or knn_gap:
        for warning in evaluation.get("warnings", ()):
            lines.append(f"Observed {warning['category']}: {warning['message']}")
    # A preprocessing pipeline records its terminal fit separately. A stored
    # search winner can supply fit facts without establishing the decision rule.
    decision_diagnostics = diagnostics.get("final_estimator", diagnostics)
    fit_diagnostics = diagnostics.get("refitted_estimator", decision_diagnostics)
    training_coverage = fit_diagnostics.get("training_projection_worker_warning_coverage")
    if training_coverage == "incomplete":
        lines.append("Warning coverage was incomplete during the fitted model's SPA training projection.")
    elif training_coverage == "unknown":
        lines.append("The fitted model has no recorded worker warning coverage for its SPA training projection.")
    prefix_coverage = diagnostics.get("training_representation_worker_warning_coverage")
    entry_coverage = diagnostics.get("training_projection_worker_warning_coverage_at_entry")
    if entry_coverage is not None:
        lines.append(f"SPA training warning coverage at the start of evaluation was {entry_coverage}.")
    if prefix_coverage in ("incomplete", "unknown"):
        lines.append(f"Worker warning coverage for the stored training representation was {prefix_coverage}.")
    support = evaluation.get("support_diagnostics", {})
    reference = evaluation.get("training_majority_reference", {})
    if metrics:
        lines += ["", "| Metric | Value |", "| --- | --- |"]
        for key in ("accuracy", "balanced_accuracy", "roc_auc", "average_precision"):
            lines.append(f"| {key.replace('_', ' ').capitalize()} | {number(metrics.get(key))} |")
        ranking_class = metrics.get("positive_class")
        if ranking_class is not None:
            lines += ["", f"Ranking metrics use {ranking_class!r} as the positive class."]
            threshold = decision_diagnostics.get("decision_threshold")
            threshold_class = decision_diagnostics.get("positive_label")
            if threshold is not None and threshold_class is not None and threshold_class != ranking_class:
                lines.append(f"The fitted decision threshold is {threshold} for {threshold_class!r}.")
        if evaluation.get("ranking_score_type") == "decision_margin":
            lines += ["", "Ranking metrics use decision margins; probabilities are unavailable."]
        if metrics.get("undefined_reason"):
            lines += ["", metrics["undefined_reason"]]
    class_rows = metrics.get("per_class", [])
    if not class_rows:
        class_rows = [{"label": label, "support": count} for label, count in
                      zip(support.get("class_labels", []), support.get("class_counts", []))]
    if class_rows:
        training_counts = dict(zip(reference.get("class_labels", []),
                                   reference.get("training_class_counts", []))) if reference.get("available") else {}
        lines += ["", "| Class | Precision | Recall | Evaluation count | Training count |",
                  "| --- | --- | --- | --- | --- |"]
        for row in class_rows:
            label = str(row["label"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {label} | {number(row.get('precision'))} | {number(row.get('recall'))} | "
                         f"{count(row.get('support'))} | {count(training_counts.get(row['label']))} |")
    if reference.get("available"):
        lines += ["", f"Training-majority reference (class {reference['label']}): "
                  f"accuracy {number(reference['accuracy'])}; balanced accuracy {number(reference['balanced_accuracy'])}."]
    else:
        lines += ["", "Training-majority reference: unavailable; training labels were not supplied."]
    if support:
        groups = support.get("group_count")
        lines.append(f"Evaluation support: {support['sample_count']} rows; "
                     f"{'subject count unavailable' if groups is None else str(groups) + ' distinct subjects'}.")
        if support.get("low_class_support"):
            lines.append(f"Low class support: at least one class has fewer than {support['min_class_support']} rows.")
        if support.get("low_group_support"):
            lines.append(f"Low subject support: fewer than {support['min_groups']} distinct subjects.")
        if not support.get("group_overlap_checked"):
            lines.append("Training/evaluation subject overlap was not checked: paired subject metadata was not supplied.")
    if "refitted_estimator" in diagnostics:
        lines += ["", "Fit results describe the stored refitted NMF. Its call-local projection is unavailable."]
    elif diagnostics.get("refitted_estimator_changed"):
        lines += ["", "The stored winner changed during prediction. These metrics combine the public outputs."]
    elif diagnostics.get("prediction_estimator_changed"):
        lines += ["", "The pipeline's stored estimator changed during evaluation. A single fit cannot describe these outputs."]
    elif "final_estimator" in diagnostics:
        lines += ["", "Fit convergence and rows labeled `Fit:` describe the final NMF estimator after preprocessing."]
    phases = (("Overall fit", "converged", "convergence_warnings"),
              ("Factorization", "factorization_converged", "factorization_convergence_warnings"),
              ("Training projection", "training_projection_converged", "training_projection_convergence_warnings"),
              ("Classifier fit", "classifier_converged", "classifier_convergence_warnings"),
              ("Latest projection", "last_transform_converged", "last_transform_warnings"))
    lines += ["", "| Numerical phase | Convergence |", "| --- | --- |"]
    phase_warnings = []
    for label, flag, warning_key in phases:
        source = diagnostics if flag == "last_transform_converged" else fit_diagnostics
        value = source.get(flag)
        state = "unavailable" if value is None else "passed" if value else "failed"
        if state == "passed" and flag in ("converged", "training_projection_converged"):
            if training_coverage == "incomplete":
                state = "no convergence warning observed (incomplete training worker coverage)"
            elif training_coverage == "unknown":
                state = "no convergence warning recorded (training worker coverage unknown)"
        if flag == "training_projection_converged" and source.get("training_projection_performed") is False:
            state = "not performed"
        if flag == "last_transform_converged" and diagnostics.get("last_transform_performed") is False:
            state = "not performed"
        elif flag == "last_transform_converged" and state == "passed" and incomplete:
            state = "no convergence warning observed (incomplete worker coverage)"
        lines.append(f"| {label} | {state} |")
        for message in source.get(warning_key, ()):
            phase_warnings.append(f"{label} warning: {message}")
    if phase_warnings:
        lines += ["", *phase_warnings]
    svm = fit_diagnostics.get("svm_diagnostics")
    if svm is not None:
        lines += ["", f"The SVM used the `{svm['policy']}` policy. Its status was `{svm['status']}`. "
                      f"LIBLINEAR ran {svm['native_iterations']} iterations. "
                      f"The coefficient source was `{svm['source']}`."]
        if svm["triggers"]:
            lines.append("The checks recorded " + ", ".join(f"`{key}`" for key in svm["triggers"]) + ".")
        repair = svm["repair"]
        if repair is not None:
            lines.append(f"The `{repair['method']}` repair took {repair['steps']} steps "
                         f"with outcome `{repair['outcome']}`.")
            if repair["method"] == "active_set_lsqr":
                iterations = sum(r[1] for r in repair["rounds"])
                lines.append(f"The repair used {iterations} inner iterations and {repair['work']} work units.")
            elif repair["method"] == "tall_active_set_svd":
                lines.append(f"The repair charged {repair['work']} work units including reserved checks.")
    capped_rows = diagnostics.get("last_transform_mu_rowwise_capped_rows")
    if capped_rows:
        noun = "row" if capped_rows == 1 else "rows"
        lines += ["", f"The rowwise MU solver recorded {capped_rows} {noun} at the iteration limit "
                      "during the latest projection."]
    elif diagnostics.get("prediction_mu_rowwise_cap_observed"):
        lines += ["", "A rowwise MU projection reached its iteration limit during prediction."]
    if diagnostics.get("wrapped_mu_rowwise_cap_attribution") == "unresolved":
        lines += ["", "The NMF stored at evaluation entry reached a rowwise MU iteration limit during "
                      "wrapper prediction dispatch or output validation. Its contribution to the prediction is unresolved."]
    if diagnostics.get("output_mu_rowwise_cap_attribution") == "unresolved":
        lines += ["", "The NMF reached a rowwise MU iteration limit while the evaluator read its prediction "
                      "outputs. Its contribution to the returned labels or scores is unresolved."]
    if diagnostics.get("last_transform_error"):
        lines += ["", f"Latest projection error: {diagnostics['last_transform_error']}"]
    lines += ["", "| Timed stage | Seconds |", "| --- | --- |"]
    if "cumulative_final_fit_seconds" in report:
        cumulative_label = ("Final fitting (measured subtotal, incomplete)"
                            if report.get("cumulative_final_fit_seconds_complete") is False
                            else "Final fitting (all recorded attempts)")
        fits = [("Final fitting (evaluated model)", report.get("final_fit_seconds")),
                (cumulative_label, report["cumulative_final_fit_seconds"])]
        fit_note = "The cumulative fit time includes measured durations for the evaluated fit, earlier refits and unsuccessful attempts."
    else:
        fits = [("Final fitting (recorded attempts)", report.get("final_fit_seconds"))]
        fit_note = "Final fitting can include unsuccessful refit attempts."
    tuning_label = "Tuning (measured subtotal, incomplete)" if report.get("tuning_seconds_complete") is False else "Tuning"
    for label, value in [(tuning_label, report.get("tuning_seconds")), *fits,
                         ("Prediction", evaluation.get("prediction_seconds"))]:
        lines.append(f"| {label} | {number(value)} |")
    fit_times = fit_diagnostics.get("fit_times", {})
    stages = ("screening", "factorization", "training_projection", "classifier", "total")
    for label in stages:
        lines.append(f"| Fit: {label.replace('_', ' ')} | {number(fit_times.get(label))} |")
    for label, value in fit_times.items():
        if label in stages:
            continue
        lines.append(f"| Fit: {label.replace('_', ' ')} | {number(value)} |")
    lines += ["", fit_note + " Fit rows describe the "
              "fitted estimator; its total includes its component stages. Prediction is the measured "
              "evaluation operation. Do not add these overlapping totals or infer total time by "
              "summing stage medians or concurrent worker times. Individual-operation latency "
              "and batch throughput are separate measurements."]
    return "\n".join(lines) + "\n"


@contextmanager
def _timing_study_lock():
    """Reserve this user and host for one participating timing study, including CV."""
    # A shared home can span machines. Different environments and output
    # directories on the same machine must still contend for the same lock.
    configured = os.environ.get("SUPERVISED_NMF_TIMING_LOCK")
    if configured is None:
        marker = Path.home() / f".supervised-nmf-timing-{platform.node().lower()}.lock"
    else:
        marker = Path(configured)
        if not marker.is_absolute():
            raise ValueError("SUPERVISED_NMF_TIMING_LOCK requires an absolute lock-file path.")
    with _file_lock(marker, f"Another timing study is active on this host ({marker})."):
        yield


def comparison_models(*, random_state=0, quick=False, max_iter=20000, tol=1e-4,
                      classifier="knn", knn_policy=None, logistic_max_iter=1000,
                      logistic_tol=1e-4, logistic_class_weight=None,
                      svm_max_iter=20000, svm_tol=1e-5, svm_class_weight=None, svm_policy="recover"):
    """Create independent CD/SPA/MU, PCA, screening-only and original baseline grids.

    Grids are deliberately modest starting grids. Caller-supplied JSON can expand
    them, and diagnostics identify unfinished boundaries/interior refinement.
    Absolute screening thresholds the computed |t|. Percentile screening ranks it.
    ``classifier='knn'`` preserves the historical method names and grids.
    In this family, ``knn_policy`` controls only the NMF classifiers. Omission
    keeps stock voting and warns at fit or search time. Use ``'stock'`` to
    retain it explicitly, ``'checked'`` for checked KNN, or ``'auto'`` to
    apply checked voting only to KNN candidates in mixed classifier grids.
    Raw, PCA and screening-only KNN baselines use scikit-learn throughout.
    Other classifier families ignore the option. When switching one of their
    NMF estimators to KNN through a grid, set the policy in that grid.
    ``classifier='logistic'`` uses standardized representations and L2 logistic
    regression, with distinct names so both mappings can be combined. Scaling,
    screening and decompositions are fitted independently within each CV fold.
    ``classifier='linear_svm'`` uses primal squared-hinge L2 linear SVMs and
    genuine margins. It introduces no implicit coordinate scaling.
    The default ``svm_policy='recover'`` permits bounded, verified refinement
    of flagged fits under the same objective. Use ``'direct'`` to retain native
    coefficients with the same training checks. The policy applies to NMF
    and comparison heads. Unrelated classifiers ignore this setting.
    """
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from .classifier import NMFClassifier
    from ._knn_policy import option_text
    from .screening import BinaryScreening

    if classifier not in {"knn", "logistic", "linear_svm"}:
        raise ValueError("classifier must be 'knn', 'logistic', or 'linear_svm'.")
    knn_policy = option_text(knn_policy)
    if knn_policy is not None and (type(knn_policy) is not str or knn_policy not in ("stock", "checked", "auto")):
        raise ValueError("knn_policy must be None, 'stock', 'checked', or 'auto'.")
    ranks = [2] if quick else [2, 4]
    neighbors = [3] if quick else [3, 5, 7]
    percentages = [25.0] if quick else [10.0, 25.0]
    thresholds = [1.0] if quick else [1.0, 2.0]
    regularization = [1.0] if quick else [0.01, 0.1, 1.0, 10.0, 100.0]
    suffix = "" if classifier == "knn" else f"_{classifier}"
    if classifier == "logistic":
        nmf_options = {"classifier": classifier, "logistic_max_iter": logistic_max_iter,
                       "logistic_tol": logistic_tol, "logistic_class_weight": logistic_class_weight}
    elif classifier == "linear_svm":
        svm_policy = _validated_svm_policy(svm_policy)
        nmf_options = {"classifier": classifier, "svm_max_iter": svm_max_iter,
                       "svm_tol": svm_tol, "svm_class_weight": svm_class_weight, "svm_policy": svm_policy}
    else:
        nmf_options = {"knn_policy": knn_policy}
    regularization_parameter = "logistic_C" if classifier == "logistic" else "svm_C"
    nmf_classifier_grid = ({"n_neighbors": neighbors} if classifier == "knn"
                           else {regularization_parameter: regularization})
    pipeline_classifier_grid = ({"knn__n_neighbors": neighbors} if classifier == "knn"
                                else {f"{classifier}__C": regularization})

    def classifier_steps():
        if classifier == "knn":
            return [("knn", KNeighborsClassifier(n_jobs=1))]
        if classifier == "linear_svm":
            return [("linear_svm", _TrackedLinearSVC(
                loss="squared_hinge", penalty="l2", dual=False, max_iter=svm_max_iter,
                tol=svm_tol, class_weight=svm_class_weight, random_state=random_state, svm_policy=svm_policy))]
        return [("scale", StandardScaler()),
                ("logistic", _TrackedLogisticRegression(solver="lbfgs", max_iter=logistic_max_iter,
                                                         tol=logistic_tol, class_weight=logistic_class_weight,
                                                         random_state=random_state))]

    models = {}
    for screening in ("percentile", "absolute"):
        screen_parameter = "percentile" if screening == "percentile" else "score_threshold"
        screen_values = percentages if screening == "percentile" else thresholds
        for solver in ("cd", "spa", "mu"):
            models[f"screened_{solver}_{screening}{suffix}"] = (
                NMFClassifier(solver=solver, screening=screening, random_state=random_state,
                              max_iter=max_iter, tol=tol, **nmf_options),
                {screen_parameter: screen_values, "n_components": ranks, **nmf_classifier_grid})
        screen = BinaryScreening(screening=screening)
        models[f"screened_pca_{screening}{suffix}"] = (
            Pipeline([("screen", screen), ("pca", PCA(svd_solver="full", random_state=random_state))]
                     + classifier_steps()),
            {f"screen__{screen_parameter}": screen_values, "pca__n_components": ranks,
             **pipeline_classifier_grid})
        models[f"screening_only_{screening}{suffix}"] = (
            Pipeline([("screen", clone(screen))] + classifier_steps()),
            {f"screen__{screen_parameter}": screen_values, **pipeline_classifier_grid})
    if classifier == "knn":
        models["raw_knn"] = (KNeighborsClassifier(n_jobs=1), {"n_neighbors": neighbors})
    elif classifier == "logistic":
        models["raw_logistic"] = (Pipeline(classifier_steps()), {"logistic__C": regularization})
    else:
        models["raw_linear_svm"] = (Pipeline(classifier_steps()), {"linear_svm__C": regularization})
    models[f"majority_class{suffix}"] = (DummyClassifier(strategy="most_frequent"), {})
    models[f"unscreened_cd_nmf{suffix}"] = (
        NMFClassifier(solver="cd", screening="none", random_state=random_state,
                      max_iter=max_iter, tol=tol, **nmf_options),
        {"n_components": ranks, **nmf_classifier_grid})
    return models


_COMPARISON_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _uses_skipped_rng(dependencies, skipped):
    """Identify streams or overlapping buffers retained by a skipped callback."""
    for value, _ in dependencies:
        if id(value) in skipped:
            return True
        if type(value) is np.ndarray and any(
            type(previous) is np.ndarray and np.may_share_memory(value, previous)
            for previous in skipped.values()
        ):
            return True
    return False


def _comparison_has_mutable_parameters(configuration):
    """Check actual estimator and grid values in the already captured identity."""
    def immutable(value):
        kind = value["kind"]
        if kind == "estimator":
            return all(immutable(setting) for _, setting in value["parameters"]["items"])
        if kind == "tuple":
            return all(immutable(item) for item in value["items"])
        if kind == "numpy_scalar":
            # A structured scalar can be a writable view into an RNG's pool.
            dtype = value["dtype"]
            return dtype["str"][1] not in ("V", "O") and not dtype.get("metadata")
        return kind in ("none", "bool", "int", "float", "complex", "str", "bytes")

    # The outer dictionaries and candidate list were synthesized for this
    # search. Only their parameter values can belong to the caller's RNG.
    entries = {key["value"]: value for key, value in configuration["items"]}
    return not immutable(entries["estimator"]) or any(
        not immutable(setting) for candidate in entries["candidates"]["items"]
        for _, setting in candidate["items"])


def _comparison_has_results(directory):
    # Only files whose names the comparison writer can produce are evidence.
    for suffix in ("-cv.json", "-evaluation.json"):
        for path in directory.glob("*" + suffix):
            if _COMPARISON_NAME.fullmatch(path.name[:-len(suffix)]) and path.is_file():
                return True
    summary = directory / "comparison.json"
    if not summary.exists():
        return False
    saved = json.loads(summary.read_text(encoding="utf-8"))
    return not (isinstance(saved, dict) and saved.get("models") == {}
                and saved.get("phase") == "development_comparison"
                and saved.get("fold_plan_sha256") is None)


def _comparison_folds(directory, requested, X, y, seed):
    """Commit a single partition before any model starts calibrating."""
    path = directory / "comparison-folds.json"
    receipt = directory / "comparison-folds-receipt.json"
    # Calibration accepts a one-column target. Leave its usual warning to
    # calibration itself rather than issuing it once more during split setup.
    labels = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    with _checkpoint_file(path) as path:
        if path.exists():
            plan = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
                    or plan["schema_version"] != 1):
                raise ValueError("Invalid comparison fold plan.")
            checksum = plan.pop("sha256", None)
            if checksum != _digest(plan):
                raise ValueError("Comparison fold plan failed its integrity check.")
            if _digest(plan.get("identity")) != _digest(requested):
                raise ValueError("Existing comparison folds are incompatible; create a new run directory.")
            validation = plan.get("validation_indices")
            if not isinstance(validation, list) or len(validation) != requested["cv"]:
                raise ValueError("Invalid comparison fold plan.")
            folds = None
        else:
            if receipt.exists() or _comparison_has_results(directory):
                raise ValueError("Existing comparison records lack their fold plan; create a new run directory.")
            checked_X, checked_y, _ = _check_labeled_data(X, labels)
            folds = build_cv_folds(checked_X, checked_y, cv=requested["cv"], seed=seed)
            validation = [valid.tolist() for _, valid in folds]
            plan = {"schema_version": 1, "identity": requested,
                    "validation_indices": validation}
            checksum = _digest(plan)
            write_json(path, dict(plan, sha256=checksum))
        # A valid plan copied from another run has a valid *internal* checksum.
        # Record the committed digest independently, including for partial runs
        # and callers appending new model names before loading older results.
        expected_receipt = {"fold_plan_sha256": checksum}
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != expected_receipt:
                raise ValueError("Comparison fold plan does not match its original receipt.")
        else:
            if folds is None and _comparison_has_results(directory):
                raise ValueError("Existing comparison records lack their fold receipt; create a new run directory.")
            # A prior call may have committed its plan and stopped here. No
            # model can start before the receipt is published under this lock.
            write_json(receipt, expected_receipt)
    return folds, validation, checksum


def _comparison_data_digest(X, y, raw_digest):
    # Calibration and evaluation hash the validated matrix and flattened
    # target. Dense numeric arrays normally already have that representation.
    if type(X) is np.ndarray and X.dtype.kind in "biuf" and y.ndim == 1:
        return raw_digest
    labels = y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y
    values, _, original = _check_labeled_data(X, labels)
    return _data_fingerprint(values, original, _input_feature_names(X))


def _check_comparison_partition(archive, held_out, n_rows):
    # Training order resolves exact distance ties. Both CV records must
    # match the original row-ordered complement of each validation split.
    pairs, splits = archive["identity"]["folds"], archive["folds"]
    if len(pairs) != len(held_out) or len(splits) != len(held_out):
        raise ValueError("Incompatible saved checked comparison partition.")
    rows = np.arange(n_rows)
    for pair, split, valid in zip(pairs, splits, held_out):
        expected = _digest([np.setdiff1d(rows, valid), valid])
        if (_json_digest(pair) != expected
                or _json_digest([split.get("training_indices"), split.get("validation_indices")]) != expected):
            raise ValueError("Incompatible saved checked comparison row order.")


def _check_comparison_evaluation(report, X, y, sample_ids, raw_digest, train_y, *, svm=False):
    failed = report.get("status") == "failed"
    if (report.get("status") not in ("valid", "failed", "provisional_nonconvergence",
                                    "provisional_worker_warning_coverage", "provisional_refit_changed",
                                    "provisional_estimator_changed", "provisional_projection_attribution")
            or failed == ("predictions" in report)
            or failed and ("metrics" in report or "error_type" not in report)):
        raise ValueError("Incompatible saved comparison prediction status.")
    if failed and "data_sha256" not in report:
        # Input validation itself can fail before a digest is available.
        if "diagnostics" in report or "error_type" not in report:
            raise ValueError("Incompatible saved comparison failure.")
        return
    if report.get("data_sha256") != _comparison_data_digest(X, y, raw_digest):
        raise ValueError("Incompatible saved comparison validation data.")
    if failed:
        return
    predictions = report["predictions"]
    ids, _ = _validated_unique_metadata(sample_ids, len(y), name="sample_ids")
    if (type(predictions) is not dict
            or _json_digest(predictions.get("sample_ids")) != _digest(np.arange(len(y)) if ids is None else ids)
            or _json_digest(predictions.get("true_labels")) != _digest(_label_values(y).reshape(-1))
            or type(predictions.get("predicted_labels")) is not list
            or len(predictions["predicted_labels"]) != len(y)):
        raise ValueError("Incompatible saved comparison prediction rows.")
    probability = predictions.get("positive_class_probability")
    margin = predictions.get("positive_class_decision_margin")
    if svm:
        if (report.get("ranking_score_type") != "decision_margin" or probability is not None
                or type(margin) is not list or len(margin) != len(y)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in margin)):
            raise ValueError("Incompatible saved comparison margins.")
    elif (report.get("ranking_score_type") != "probability"
            or margin is not None
            or type(probability) is not list or len(probability) != len(y)
            or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probability)):
        raise ValueError("Incompatible saved comparison probabilities.")
    classes = np.unique(_label_values(train_y))
    # Preserve label dtypes, including extended precision. Never infer
    # predicted classes from independently rounded probabilities.
    keys = {_json_digest(_jsonable(label)): i for i, label in enumerate(classes)}
    try:
        indices = [keys[_json_digest(label)] for label in predictions["predicted_labels"]]
    except KeyError as exc:
        raise ValueError("Incompatible saved comparison labels.") from exc
    metrics, _ = _evaluation_metrics(_label_values(y).reshape(-1), classes[indices], classes,
                                     None if svm else np.asarray(probability),
                                     np.asarray(margin) if svm else None)
    if _json_digest(report.get("metrics")) != _digest(metrics):
        raise ValueError("Incompatible saved comparison metrics.")
    return indices


def _preflight_comparison(estimator, grid, X, feature_names):
    """Check every policy before writing results. Re-read grids at model entry."""
    axes = ParameterGrid(grid)
    # Of these axes, only the weight choices need decision validation.
    # Check each without expanding the product with ranking and screening.
    if type(estimator) is NMFClassifier and type(grid) is dict and all(
            type(name) is str and name in (
                "n_components", "n_neighbors", "screening", "score_threshold",
                "percentile", "knn_normalization", "random_state", "weights")
            and type(values) in (list, tuple, range, np.ndarray)
            for name, values in grid.items()):
        candidates = (None if "weights" not in grid else
                      ({"weights": weight} for weight in grid["weights"]))
    else:
        candidates = list(axes)
        if not candidates:
            raise ValueError("At least one parameter candidate is required.")
    search_decision(estimator, candidates, X=X, feature_names=feature_names)


@migration_operation
def run_comparison(models, X_train, y_train, X_validation, y_validation, *,
                   output_dir, seed=0, threads=1, validation_ids=None, signal_support=None,
                   scoring="accuracy", serial_final=False, _batch=None):
    """Save each model independently; resume only exactly compatible results.

    Validation is development data, never evidence that defaults are finalized.
    No test-set loading, default selection, or claimed reproduction occurs here.
    ``scoring`` chooses the common training-CV objective for all methods;
    development evaluation still reports its full set of classification metrics.

    Each model entry supplies an estimator and its grid. Preflight unpacks
    streams once. At model entry, sequences and NumPy arrays are read again
    and the grid is expanded from its current contents. Keep the model
    definitions stable during comparison, including in callbacks.

    With ``serial_final=True``, all models finish CV before any final fit.
    CV uses the requested ``threads`` and ambient Joblib configuration, and final
    fits and held-out predictions run with one Joblib worker and one native
    thread. The final estimator clone uses one for ``knn_n_jobs``, explicit ``n_jobs``,
    ``projection_workers`` and ``projection_native_threads`` settings. Other
    estimators must respect these controls for a comparable timing. Keep
    competing jobs off the host. The CV checkpoint records the settings,
    process, native pools and wall-clock interval of each final fit. The
    evaluation record includes the corresponding prediction evidence.
    The selected fit time excludes unsuccessful attempts and earlier refits
    after interruption. The cumulative final fit time includes all attempts.
    Resume a serial study with its original ordered methods and CV settings.

    ``threads`` follows the same integer-count contract as calibration and
    evaluation. The generated-fold ``seed`` follows sklearn's random-state
    contract, including None and RandomState; both controls are checked before
    output creation. Seed preflight does not draw random numbers. Completed
    compatible results retain the existing reuse policy; use a fixed integer
    seed for reproducible new comparisons. Each nonempty comparison saves one
    common partition in comparison-folds.json for all models. Ordinary
    comparisons also support new models appended on resume. With a split seed of None or a mutable
    RandomState, later models can produce different results from earlier
    releases, which drew folds for each model. Keep the partition, its receipt,
    and the per-model records together. The directory reserves comparison.json
    and files named <model>-cv.json or <model>-evaluation.json for legal model
    names. Each call writes comparison.json for the models supplied in that
    call. Appending only B preserves A's per-model files and lists only B in
    the summary. Supply both A and B for a combined summary. Finish older
    jobs with their original source and environment, or start a new comparison
    in a fresh directory after upgrading.

    Give each model an independent integer seed. Loading an archived model
    skips its fits and predictions, including any external RNG draws. Models
    depending on NumPy's global RNG cannot follow a skipped model that
    may have advanced it. Restoring the partition also skips the splitter's
    draws, so a model sharing its mutable RNG requires a fresh comparison.
    A custom RandomState subclass or bit generator can change other inputs
    during splitting. Comparisons using one must run in a fresh directory.
    A later model using a stream or overlapping buffer captured by a skipped
    callback also requires a fresh comparison. A view with an unknown backing
    object, dtype metadata, and other opaque retained state can hide a shared
    RNG or buffer on either side of a model boundary. When an earlier model
    or a mutable splitter could affect that state, the later model's folds
    and evaluation require a fresh comparison, even if read on their own.
    Other mutable callback state shared across models can still affect results
    when appended.
    A model with unverifiable RNG clone or child-stream behavior can run
    only when the comparison has executed the split and every preceding model
    from scratch.
    An existing compatible evaluation remains readable when
    its calibration observed a change during a fold. To load it, reconstruct
    the estimator and grid as they were at calibration entry. A callback
    instance mutated by an earlier call can fail the fingerprint check.
    To recreate the fitted estimator after a marked fold, repeat the search
    in a new comparison output directory.
    """
    threads = _validate_threads(threads)
    if not isinstance(serial_final, (bool, np.bool_)):
        raise ValueError("serial_final must be a Boolean.")
    if serial_final and _batch is None:
        with _serial_comparison_batch() as batch:
            return run_comparison(models, X_train, y_train, X_validation, y_validation,
                                  output_dir=output_dir, seed=seed, threads=threads,
                                  validation_ids=validation_ids, signal_support=signal_support,
                                  scoring=scoring, serial_final=True, _batch=batch)
    # Validate the consumed generic seed without drawing from mutable/global RNGs.
    # Keep sklearn's existing None/RandomState contract and the original identity.
    custom_split = not _stock_split_rng(check_random_state(seed))
    scoring = _validate_scoring(scoring)
    y_train = _validate_class_labels(y_train)
    y_validation = _validate_class_labels(y_validation)
    transform_output = get_config()["transform_output"]
    train_names = _input_feature_names(X_train)
    validation_names = _input_feature_names(X_validation)
    _check_matching_columns(train_names, validation_names)
    named_input = _named_input_identity() if train_names is not None or validation_names is not None else None
    output_dir = Path(output_dir)
    # A model entry can be a single-use iterable. Keep its two references
    # but never an early expansion of the mutable parameter grid.
    pairs = []
    for name, entry in models.items():
        estimator, grid = entry
        if not _COMPARISON_NAME.fullmatch(name):
            raise ValueError("Model names must contain only letters, digits, underscore or hyphen.")
        _preflight_comparison(estimator, grid, X_train, train_names)
        pairs.append((name, entry, (estimator, grid)))
    if serial_final:
        model_pins, saved_evaluations = _batch.register(output_dir, models)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    fold_digest = None
    restored_plan = False
    independent_split = isinstance(seed, (int, np.integer)) or _private_split_rng(seed)
    skipped_global_model = False
    skipped_captures = {}
    # A noninteger splitter advances an RNG that later opaque state may retain.
    earlier_retained_state = not isinstance(seed, (int, np.integer))
    earlier_unverified_state = False
    loaded_model_checkpoint = False
    skipped_cv = []

    def publish(name, comparison_fingerprint, result_path, skip_validation, calibrated, recovery):
        _check_transform_output(transform_output)
        if serial_final:
            calibrated = recovery.refit()
        record = {"model": name, "comparison_fingerprint": comparison_fingerprint,
                  "fold_plan_sha256": fold_digest,
                  "scoring": scoring,
                  "selected_mean_score": calibrated.report["selected_mean_score"],
                  "provisional_score_leader": calibrated.report["provisional_score_leader"],
                  "coverage_selection_reason": calibrated.report["coverage_selection_reason"],
                  "is_fallback": calibrated.report["is_fallback"],
                  "selected_parameters": calibrated.report["selected_parameters"],
                  "tuning_seconds": calibrated.report["tuning_seconds"],
                  "final_fit_seconds": calibrated.report["final_fit_seconds"],
                  "tuning_complete": False, "defaults_frozen": False,
                  "evaluation_role": "development_validation",
                  "refinement": calibrated.report["refinement"]}
        if serial_final:
            record["cumulative_final_fit_seconds"] = calibrated.report["cumulative_final_fit_seconds"]
            record["cumulative_final_fit_seconds_complete"] = calibrated.report["cumulative_final_fit_seconds_complete"]
            record["tuning_seconds_complete"] = calibrated.report["tuning_seconds_complete"]
            record["cv_timing"] = calibrated.report["cv_timing"]
            attempts = calibrated.report["final_fit_attempts"]
            record["fit_timing"] = attempts[-1]["fit_timing"]
            # A killed process may have started fitting before it could save its clock.
            record["first_final_fit_started_utc"] = next(
                (a.get("fit_timing", {}).get("started_utc") for a in attempts
                 if "started_utc" in a.get("fit_timing", {}) or a["status"] == "interrupted_before_publication"), None)
        if calibrated.report.get("resume_eligible") is False:
            for field in ("resume_eligible", "resume_ineligibility_candidate_index",
                          "resume_ineligibility_fold", "resume_ineligibility_reason"):
                record["calibration_" + field] = calibrated.report[field]
        if signal_support is not None and not record["is_fallback"]:
            record["support_recovery"] = support_recovery(calibrated.estimator, signal_support)
        if "refit_input_container" in calibrated.report:
            record["refit_input_container"] = calibrated.report["refit_input_container"]
            record["refit_evaluation_schema"] = calibrated.report["refit_evaluation_schema"]
        prediction_options = {}
        if serial_final:
            record["prediction_timing"] = {}
            prediction_options["_serial_timing"] = record["prediction_timing"]
        try:
            evaluation_model = (calibrated if validation_names is not None and calibrated._positional_input_columns is not None
                                else calibrated.estimator)
            record["evaluation"] = evaluate_classifier(evaluation_model, X_validation, y_validation,
                                                        threads=1 if serial_final else threads,
                                                        sample_ids=validation_ids, train_y=y_train,
                                                        **prediction_options)
        except (ConcurrentOperationError, CheckedKNNError):
            raise
        except Exception as error:
            if serial_final and isinstance(error, _SerialTimingError):
                raise
            record["evaluation"] = {"status": "failed", "error_type": type(error).__name__, "error": str(error)}
            if serial_final and record["prediction_timing"].get("verified"):
                record["evaluation"]["prediction_seconds"] = record["prediction_timing"]["seconds"]
        else:
            evaluation = record["evaluation"]
            if evaluation_model is calibrated:
                # The comparison record carries its calibration decisions at the top level.
                record["evaluation"] = {key: value for key, value in evaluation.items()
                                        if key not in ("is_fallback", "provisional_score_leader", "coverage_selection_reason")}
        if get_config()["skip_parameter_validation"] != skip_validation:
            raise ValueError("Scikit-learn parameter validation changed during comparison.")
        _check_transform_output(transform_output)
        if serial_final or "knn_decision" in calibrated.report["identity"]:
            record["cv_checkpoint_sha256"] = calibrated.report["checkpoint_sha256"]
            if "knn_decision" in calibrated.report["identity"]:
                # Bind the evaluation itself to the refit, even when another
                # run used the same validation rows and neighborhood size.
                record["evaluation"]["refit_checkpoint_sha256"] = record["cv_checkpoint_sha256"]
            record["evaluation_sha256"] = _digest(record)
        write_json(result_path, record)
        results[name] = record

    def verify_skipped_cv(name, uses_global, retains_state, unverified_state, mutable, rng_dependencies):
        # A later method's CV also precedes this refit. Its skipped callbacks
        # or RNG draws can therefore matter in either direction on recovery.
        for other_name, global_rng, retained, unverified, captures in skipped_cv:
            if name == other_name:
                continue
            if ((global_rng and uses_global) or _uses_skipped_rng(rng_dependencies, captures)
                    or (unverified and (retains_state or mutable)) or (unverified_state and retained)):
                raise ValueError("Cannot reproduce a final fit after skipping another model's CV RNG or callback.")

    for name, entry, saved in pairs:
        # A stream can return a new generator over the same consumed input.
        # Read it once. Revisit replaced entries and indexed sequences so
        # earlier callbacks cannot leave a stale estimator or grid here.
        current = models[name] if isinstance(models, Mapping) else entry
        if current is not entry or isinstance(current, (Sequence, np.ndarray)):
            estimator, grid = current
        else:
            estimator, grid = saved
        candidates = list(ParameterGrid(grid))
        rng_limits = []
        rng_dependencies = []
        identity = _search_identity(estimator, candidates, X_train, y_train, 5, seed, threads,
                                    scoring=scoring, _split_limits=rng_limits,
                                    _fit_rng_dependencies=rng_dependencies)
        if serial_final:
            identity["serial_final"] = True
            identity["cv_joblib"] = _cv_joblib_settings()
        uses_global = _uses_global_rng(estimator, candidates, rng_limits)
        # A hidden owner can occur on either side (or both). A bare captured
        # array, for example, can be a seed pool with no visible Generator.
        # Record uncertainty during fresh execution as well: a later reader
        # can omit the predecessor when requesting the saved model alone.
        unverified_state = ("unverified captured state" in rng_limits or
                            "unverified fit RNG" in rng_limits)
        retains_state = unverified_state or uses_global or any(captured for _, captured in rng_dependencies)
        unverified_prefix = custom_split or (earlier_retained_state and unverified_state)
        if earlier_unverified_state:
            unverified_prefix |= retains_state or _comparison_has_mutable_parameters(
                identity["structural_configuration"])
        if unverified_prefix:
            identity["unverified_comparison_prefix"] = True
        shares_split = "shared split RNG" in rng_limits
        if shares_split:
            identity["comparison_shares_split_rng"] = True
        if uses_global:
            identity["comparison_global_rng_entry"] = _ambient_mt_token()
            if not independent_split:
                # The first model's entry precedes the split. Later entries
                # follow it, and an equal token at a different boundary does
                # not establish the same RNG position at the first fit.
                identity["comparison_first_model"] = not results
        validation_data = data_fingerprint(X_validation, y_validation)
        partition_request = _jsonable({key: identity[key] for key in
                                       ("cv", "seed", "data_sha256", "software", "source_sha256",
                                        "sklearn_skip_parameter_validation", "sklearn_transform_output")})
        if named_input is not None:
            partition_request["validation_feature_names_sha256"] = _schema_digest(validation_names)
            partition_request["named_input"] = named_input
        _check_transform_output(transform_output)
        if serial_final:
            partition_request["serial_final"] = True
            partition_request["ordered_models"] = list(models)
            partition_request["cv_joblib"] = identity["cv_joblib"]
            partition_request["threads"] = threads
        if custom_split:
            partition_request["custom_split_rng"] = True
        created_plan = False
        if fold_digest is None:
            first_request_digest = _digest(partition_request)
            folds, held_out, fold_digest = _comparison_folds(output_dir, partition_request, X_train, y_train, seed)
            created_plan = folds is not None
            restored_plan = folds is None
        elif _digest(partition_request) != first_request_digest:
            raise ValueError("Training data or software changed during comparison.")
        configuration = identity.pop("structural_configuration")
        comparison_context = _digest({"calibration": identity, "fold_plan_sha256": fold_digest,
                                      "validation": validation_data, "validation_ids": validation_ids,
                                      "signal_support": signal_support})
        result_path = output_dir / f"{name}-evaluation.json"
        reuse = name in saved_evaluations if serial_final else result_path.exists()
        cv_path = output_dir / f"{name}-cv.json"
        saved_model = reuse or cv_path.is_file()
        if reuse:
            _check_registered_callback_reuse(identity)
        if custom_split and (restored_plan or saved_model):
            raise ValueError("Cannot replay the effects of a custom split RNG from a saved comparison.")
        if (restored_plan or saved_model or loaded_model_checkpoint) and "unverified scalar owner" in rng_limits:
            raise ValueError("Cannot verify the backing storage of a captured NumPy scalar in this saved comparison.")
        if (restored_plan or saved_model or loaded_model_checkpoint) and "unverified fit RNG" in rng_limits:
            raise ValueError(
                "Cannot verify the fit generator in this saved comparison. "
                "For restartable fits, use integer seeds in the estimator and its callbacks. "
                "To keep a live RNG, start a fresh comparison in a new output directory."
            )
        if uses_global and saved_model and identity["comparison_global_rng_entry"] is None:
            raise ValueError("Cannot verify NumPy global randomness in this comparison.")
        if restored_plan and shares_split:
            raise ValueError("Restoring the fold plan skips draws from the model's shared split RNG. "
                             "Start a new comparison or use independent integer seeds.")
        if skipped_global_model and uses_global:
            raise ValueError("An earlier archived model may have advanced the global RNG. "
                             "Start a new comparison or use an explicit estimator seed.")
        if skipped_captures and _uses_skipped_rng(rng_dependencies, skipped_captures):
            raise ValueError("An earlier archived callback may have changed this model's RNG or buffer. "
                             "Start a new comparison or use independent model seeds.")
        if unverified_prefix and (restored_plan or saved_model or loaded_model_checkpoint):
            raise ValueError("Cannot verify the independence of captured state and another model's RNG.")
        if restored_plan and uses_global:
            if not independent_split and (not reuse or results):
                raise ValueError("Restoring the fold plan skips draws that may advance the global RNG. "
                                 "Start a new comparison or use an independent split seed.")
            if not saved_model and not results:
                raise ValueError("Cannot verify global RNG state for a new model appended to a saved comparison. "
                                 "Start a new comparison or use an explicit estimator seed.")
        if reuse:
            if created_plan:
                # A concurrent caller published this model after our initial
                # directory check. Compare its configuration after our split.
                configuration = configuration_identity({"estimator": estimator, "candidates": candidates})
        else:
            if folds is None:
                # The released splitter orders training rows by original index.
                rows = np.arange(len(y_train))
                folds = [(np.setdiff1d(rows, valid), valid) for valid in held_out]
            cv_seed = repr(seed) if _private_split_rng(seed) else seed
            if shares_split:
                # Explicit folds bypass the splitter in calibration. Bind the
                # original ownership to the CV record for a later partial read.
                cv_seed = {"shared_split_rng": repr(seed)}
            recovery = _ComparisonRecovery(unverified_prefix, serial_final=serial_final, batch=_batch)
            calibrated = calibration_search(estimator, grid, X_train, y_train, cv=5, seed=cv_seed,
                                            threads=threads, checkpoint_path=cv_path,
                                            scoring=scoring, folds=folds,
                                            _comparison_recovery=recovery)
            if serial_final and not _batch.closed:
                model_pins[name] = {"partition": fold_digest, "cv": _cv_pin(calibrated.report)}
            # Calibration captures estimator and grid state after fold selection
            # and before fitting. Its generator may also be the split generator.
            configuration = calibrated.report["identity"]["structural_configuration"]
        comparison_fingerprint = _digest([comparison_context, configuration])
        earlier_retained_state |= retains_state
        earlier_unverified_state |= unverified_state
        # A competing caller can publish partial CV after our path check.
        # Calibration reports what it actually loaded under its writer lock.
        if reuse or recovery.loaded_checkpoint:
            loaded_model_checkpoint = True
            skipped_global_model |= uses_global
            skipped_captures.update((id(value), value) for value, captured in rng_dependencies if captured)
            if serial_final:
                skipped_cv.append((name, uses_global, retains_state, unverified_state,
                                   {id(value): value for value, captured in rng_dependencies if captured}))
        if reuse:
            _check_transform_output(transform_output)
            existing = saved_evaluations[name] if serial_final else json.loads(result_path.read_text(encoding="utf-8"))
            if (existing.get("comparison_fingerprint") != comparison_fingerprint
                    or existing.get("fold_plan_sha256") != fold_digest):
                raise ValueError(f"Existing {name} results are incompatible; create a new run directory.")
            from ._knn_policy import validate_comparison
            if "knn_decision" in identity:
                if existing.get("evaluation_sha256") != _digest(
                        {k: v for k, v in existing.items() if k != "evaluation_sha256"}):
                    raise ValueError("Incompatible saved checked evaluation checksum.")
                archived = _decode_calibration_report(cv_path.read_bytes())
                # The evaluation and CV files can be internally consistent
                # yet refer to a different estimator or parameter grid.
                saved = archived["identity"]
                if (existing.get("cv_checkpoint_sha256") != archived.get("checkpoint_sha256")
                        or archived.get("checkpoint_sha256") != _digest(
                            {k: v for k, v in archived.items() if k != "checkpoint_sha256"})
                        or archived.get("fingerprint") != _json_digest(saved)
                        or _json_digest(saved.get("knn_decision")) != _json_digest(identity["knn_decision"])):
                    raise ValueError("Incompatible saved checked comparison calibration.")
                _check_calibration_coverage_checkpoint(archived)
                _check_comparison_partition(archived, held_out, len(y_train))
                if (existing.get("model") != name or saved.get("scoring") != scoring
                        or saved.get("data_sha256") != _comparison_data_digest(
                            X_train, y_train, identity["data_sha256"])
                        or _digest([comparison_context, saved.get("structural_configuration")])
                        != comparison_fingerprint):
                    raise ValueError("Incompatible saved checked comparison inputs.")
                check_decision_records(archived)
                svm = (not archived["is_fallback"] and
                       candidates[archived["selected_candidate_index"]].get(
                           "classifier", estimator.classifier) == "linear_svm")
                indices = _check_comparison_evaluation(existing["evaluation"], X_validation, y_validation,
                                                       validation_ids, validation_data, y_train, svm=svm)
                validate_comparison(existing, identity["knn_decision"], archived,
                                    len(y_train), len(y_validation), indices)
            else:
                diagnostics = existing.get("evaluation", {}).get("diagnostics", {})
                if "knn_decision" in diagnostics:
                    raise ValueError("Unexpected saved checked evaluation.")
                if "knn_policy" in diagnostics and diagnostics["knn_policy"] != "stock":
                    raise ValueError("Incompatible saved comparison KNN policy.")
            results[name] = existing
            continue
        publish_model = partial(publish, name, comparison_fingerprint, result_path,
                                identity["sklearn_skip_parameter_validation"], calibrated, recovery)
        if serial_final:
            results[name] = None  # Preserve model order while waiting for the remaining CV.
            _batch.checks.append(partial(verify_skipped_cv, name, uses_global, retains_state,
                                          unverified_state, _comparison_has_mutable_parameters(configuration),
                                          rng_dependencies))
            _batch.pending.append(publish_model)
        else:
            publish_model()
    summary = {"author": "Chang Cheng", "phase": "development_comparison",
               "scoring": scoring,
               "fold_plan_sha256": fold_digest,
               "defaults_frozen": False, "tuning_complete": False,
               "remaining_work": ["Expand unconstrained boundary optima and refine interior intervals.",
                                  "Repeat experiments and verify numerical convergence.",
                                  "Compare empirical data before deciding package defaults.",
                                  "Freeze settings before a separate final-test evaluation."],
               "models": results}
    if serial_final:
        _batch.pending.append(partial(write_json, output_dir / "comparison.json", summary))
    else:
        write_json(output_dir / "comparison.json", summary)
    return summary
