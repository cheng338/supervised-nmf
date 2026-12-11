"""Package-owned KNN heads, caller-selected Joblib scheduling and native votes."""

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from numbers import Integral
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, get_ident
import time
from unittest.mock import patch
import warnings
from weakref import WeakKeyDictionary

import joblib
from joblib._parallel_backends import LokyBackend, ThreadingBackend
import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

import supervised_nmf
from supervised_nmf import ConcurrentOperationError, NMFClassifier
from supervised_nmf.evaluation import calibration_search, evaluate_classifier
from supervised_nmf.study import calibration_knn_grid


def samples():
    rng = np.random.default_rng(932)
    y = np.arange(48) % 2
    X = rng.uniform(.1, 1.5, (len(y), 6))
    X[:, :3] += .6 * y[:, None]
    X[0] = X[1]  # An exact duplicate with opposing class labels.
    return X, y


def fitted_knn(model):
    return (model.classifier_.named_steps["knn"] if model.knn_normalization == "sd"
            else model.classifier_)


@contextmanager
def observe_scheduling(*, watch_popen=False):
    """Observe actual Joblib submissions without replacing a qualified binding."""
    submitted, process_checks = [], []
    submit_process = LokyBackend.submit.__code__
    submit_thread = ThreadingBackend.submit.__code__
    popen_init = subprocess.Popen.__init__.__code__ if watch_popen else None
    # Profiling also detects process-only tree/warning checks on a serial query,
    # including releases where the obsolete automatic admission code is present.
    checks = {"_portable_filters", "_worker_starts_from_root", "_stock_process_tree",
              "_process_tree_storage", "transport_estimator"}

    def observe(frame, event, result):
        code = frame.f_code
        if event == "return" and result is not None:
            if code is submit_process:
                submitted.append(("process", tuple(frame.f_locals["self"]._workers._processes)))
            elif code is submit_thread:
                submitted.append(("thread", ()))
        elif event == "call" and code is popen_init:
            process_checks.append("subprocess.Popen")
        elif (event == "call" and code.co_name in checks
              and frame.f_globals.get("__name__", "").startswith("supervised_nmf.")):
            process_checks.append(code.co_name)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield submitted, process_checks
    finally:
        sys.setprofile(previous)


def assert_two_processes(submitted):
    assert len(submitted) >= 2, submitted
    assert all(kind == "process" and len(set(pids)) == 2 and os.getpid() not in pids
               for kind, pids in submitted), submitted


@contextmanager
def caller_state(**settings):
    with joblib.parallel_config(**settings), warnings.catch_warnings():
        warnings.filterwarnings("error", message="^caller marker$", category=UserWarning)
        original, rules = warnings.filters, list(warnings.filters)
        config = joblib.parallel._backend.config
        try:
            yield
        finally:
            assert joblib.parallel._backend.config is config
            assert warnings.filters is original and warnings.filters == rules
            with pytest.raises(UserWarning, match="caller marker"):
                warnings.warn_explicit("caller marker", UserWarning, "knn-test", 1, registry={})


@pytest.mark.parametrize("ambient", [{"n_jobs": -1}, {"backend": "threading", "n_jobs": 2},
                                     {"backend": "loky", "n_jobs": 2}])
@pytest.mark.parametrize("normalization, weights, threshold", [
    ("none", "uniform", None), ("sd", "distance", .5),
])
def test_default_public_methods_keep_serial_votes_and_caller_state(ambient, normalization, weights, threshold):
    X, y = samples()
    model = NMFClassifier(screening="none", n_neighbors=2, knn_normalization=normalization,
                          weights=weights, decision_threshold=threshold, random_state=9).fit(X, y)
    model = pickle.loads(pickle.dumps(model))
    head = fitted_knn(model)
    assert model.knn_n_jobs == head.n_jobs == 1 and head._fit_method == "kd_tree"
    rows = X[:12].copy()
    rows[2:] *= 1.07
    original = rows.copy()
    coordinates = model.transform(rows)
    probabilities = model.classifier_.predict_proba(coordinates)
    labels = (model.classifier_.predict(coordinates) if threshold is None
              else model.classes_[(probabilities[:, 1] > threshold).astype(int)])
    np.testing.assert_array_equal(probabilities[0], [.5, .5])
    with caller_state(**ambient), observe_scheduling(watch_popen=True) as observed:
        np.testing.assert_array_equal(model.predict(rows), labels)
        np.testing.assert_array_equal(model.predict_proba(rows), probabilities)
        with config_context(enable_metadata_routing=True):
            np.testing.assert_array_equal(model.predict_proba(rows), probabilities)
        result = model.predict_with_probabilities(rows)
        np.testing.assert_array_equal(result[0], labels)
        np.testing.assert_array_equal(result[1], probabilities)
        assert model.score(rows, y[:len(rows)]) == np.mean(labels == y[:len(rows)])
        report = evaluate_classifier(model, rows, y[:len(rows)])
        assert report["status"] == "valid", report
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])
    assert observed == ([], [])
    assert fitted_knn(model) is head and head.n_jobs == 1
    np.testing.assert_array_equal(rows, original)


def test_default_preserves_warning_and_callback_errors_without_process_probes(monkeypatch):
    X, y = samples()
    model = NMFClassifier(knn_normalization="sd").fit(X, y)

    class ApplicationWarning(UserWarning):
        lock = Lock()  # The category cannot be serialized by value for Loky.

    calls = []

    def callback(rows):
        calls.append(len(rows))
        warnings.warn("application scoring", ApplicationWarning)
        raise LookupError("scoring failed")

    monkeypatch.setattr(model.classifier_, "predict_proba", callback)
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        with pytest.warns(ApplicationWarning, match="application scoring"):
            with pytest.raises(LookupError, match="scoring failed"):
                model.predict_proba(X[:8])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ApplicationWarning)
            with pytest.raises(ApplicationWarning, match="application scoring"):
                model.predict_proba(X[:8])
    assert calls == [8, 8] and observed == ([], [])


def test_default_calibration_matches_native_folds_without_worker_submissions(tmp_path):
    X, y = samples()
    first, second = np.split(np.arange(len(y)), 2)
    folds = [(first, second), (second, first)]
    model = NMFClassifier(screening="none", knn_normalization="sd", weights="distance", random_state=9)
    grid = {"n_neighbors": [1, 5]}
    reference = []
    for k in grid["n_neighbors"]:
        scores = []
        for train, validation in folds:
            fitted = clone(model).set_params(n_neighbors=k).fit(X[train], y[train])
            assert fitted_knn(fitted).n_jobs == 1
            labels = fitted.classifier_.predict(fitted.transform(X[validation]))
            scores.append(np.mean(labels == y[validation]))
        reference.append(scores)
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        ordinary = calibration_search(model, grid, X, y, cv=2, folds=folds, refit=False).report
        shared = calibration_knn_grid(model, grid, X, y, cv=2, folds=folds, checkpoint_dir=tmp_path)
    assert observed == ([], [])
    winner = int(np.argmax(np.mean(reference, axis=1)))
    assert ordinary["selected_candidate_index"] == shared["ranked_candidate_indices"][0] == winner
    for report in (ordinary, shared):
        assert report["selected_parameters"] == {"n_neighbors": grid["n_neighbors"][winner]}
        for candidate, expected in zip(report["candidates"], reference, strict=True):
            assert candidate["valid"] and [fold["score"] for fold in candidate["folds"]] == expected


@pytest.mark.parametrize("width", [None, 2, -1, np.int32(-2)])
def test_job_count_clones_and_applies_at_next_fit(width):
    X, y = samples()
    model = NMFClassifier().fit(X, y)
    original = model.classifier_
    model.set_params(knn_n_jobs=width)
    assert original.n_jobs == 1 and clone(model).get_params()["knn_n_jobs"] == width
    assert model.fit(X, y).classifier_.n_jobs == width


@pytest.mark.parametrize("width", [0, True, np.bool_(True), 1.5, "2", np.timedelta64(1, "D")])
def test_invalid_knn_worker_count_rejected_at_fit(width):
    X, y = samples()
    with pytest.raises(ValueError, match="knn_n_jobs"):
        NMFClassifier(knn_n_jobs=width).fit(X, y)


@pytest.mark.parametrize("head", ["logistic", "linear_svm"])
def test_knn_worker_count_is_validated_when_refitting_with_knn(head):
    X, y = samples()
    model = NMFClassifier(classifier=head, screening="none", random_state=9)
    control = clone(model).fit(X[8:], y[8:])
    expected = control.predict(X[:8])

    model.set_params(knn_n_jobs="x").fit(X[8:], y[8:])
    assert model.knn_n_jobs_ is None
    np.testing.assert_array_equal(model.predict(X[:8]), expected)

    model.set_params(classifier="knn")
    np.testing.assert_array_equal(model.predict(X[:8]), expected)
    with pytest.raises(ValueError, match="knn_n_jobs"):
        model.fit(X[8:], y[8:])
    model.set_params(knn_n_jobs=1).fit(X[8:], y[8:])
    assert model.classifier_.n_jobs == 1


def test_knn_worker_index_contract():
    class MisleadingInt(int):
        def __int__(self):
            return 2

    @Integral.register
    class Indexed:
        def __index__(self):
            return -2

        def __int__(self):
            raise AssertionError("fit used a general integer conversion")

    X, y = samples()
    for parameter, expected in [(MisleadingInt(1), 1), (np.int64(-3), -3)]:
        fitted = NMFClassifier(knn_n_jobs=parameter, screening="none").fit(X, y)
        assert fitted.knn_n_jobs is parameter
        assert type(fitted.classifier_.n_jobs) is int and fitted.classifier_.n_jobs == expected
    with pytest.raises(ValueError, match="knn_n_jobs"):
        NMFClassifier(knn_n_jobs=Indexed(), screening="none").fit(X, y)


def test_knn_worker_rejects_registered_nonindex_integral():
    @Integral.register
    class Truncating(Fraction):
        pass

    X, y = samples()
    with pytest.raises(ValueError, match="knn_n_jobs"):
        NMFClassifier(knn_n_jobs=Truncating(3, 2)).fit(X, y)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Exercises dispatch with process-global warning filters")
@pytest.mark.parametrize("selection", ["explicit", "default_thread", "require_sharedmem"])
def test_default_rejects_width_expanding_backend_before_submit(selection, monkeypatch):
    submitted = []

    class ExpandingBackend(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return 2 if n_jobs == 1 else super().effective_n_jobs(n_jobs)

        def submit(self, func, callback=None):
            future = super().submit(func, callback)
            submitted.append(future)
            return future

    X, y = samples()
    model = NMFClassifier(screening="none").fit(X, y)
    rows = X[:8]
    coords = model.transform(rows)
    head = model.classifier_
    assert head._fit_method == "kd_tree" and head.n_jobs == 1
    options = {"n_jobs": 2}
    if selection == "explicit":
        options["backend"] = ExpandingBackend()
    else:
        monkeypatch.setitem(joblib.parallel.BACKENDS, joblib.parallel.DEFAULT_THREAD_BACKEND, ExpandingBackend)
        if selection == "require_sharedmem":
            options["require"] = "sharedmem"
    with joblib.parallel_config(**options):
        # sklearn first short-circuits effective_n_jobs(1). Its KDTree query
        # then constructs Parallel(1), which asks the active backend again.
        for name in ("predict", "predict_proba"):
            expected = getattr(head, name)(coords)
            assert submitted, "the native control did not submit its width-one query"
            submitted.clear()
            try:
                actual = getattr(model, name)(rows)
            except ConcurrentOperationError:
                pass
            else:
                np.testing.assert_array_equal(actual, expected)
            assert not submitted and head.n_jobs == 1


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Only global-warning runtimes require this preflight")
def test_raw_knn_keeps_requested_inheritance_and_refuses_unsafe_threads():
    X, y = samples()
    head = KNeighborsClassifier(algorithm="kd_tree", n_jobs=None).fit(X, y)
    with caller_state(backend="threading", n_jobs=2), observe_scheduling() as observed:
        with pytest.raises(ConcurrentOperationError, match="n_jobs=1"):
            evaluate_classifier(head, X[:8], y[:8])
    assert observed == ([], []) and head.n_jobs is None


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Exercises dispatch with process-global warning filters")
def test_shared_calibration_preserves_who_selected_one_worker(tmp_path):
    configured = []

    class ReportingBackend(ThreadingBackend):
        def configure(self, n_jobs=1, **kwargs):
            configured.append(n_jobs)
            return super().configure(n_jobs=n_jobs, **kwargs)

    X, y = samples()
    grid = {"n_neighbors": [1, 3]}
    with joblib.parallel_config(backend=ReportingBackend(), n_jobs=2):
        explicit = KNeighborsClassifier(algorithm="kd_tree", n_jobs=1)
        report = calibration_knn_grid(explicit, grid, X, y, cv=2, checkpoint_dir=tmp_path / "raw")
        assert all(candidate["valid"] for candidate in report["candidates"])
        assert configured and set(configured) == {1}

        configured.clear()
        package = NMFClassifier(screening="none", knn_normalization="sd", random_state=9)
        with pytest.raises(ConcurrentOperationError):
            calibration_knn_grid(package, grid, X, y, cv=2, checkpoint_dir=tmp_path / "nmf")
        assert not configured


@pytest.mark.parametrize("prior_width", [None, 2])
def test_legacy_pickle_preserves_separately_configured_fitted_head(prior_width):
    X, y = samples()
    original = NMFClassifier(knn_normalization="sd").fit(X, y)
    del original.knn_n_jobs  # Pre-parameter constructor state of a v0.6.5 pickle.
    vars(original).pop("knn_n_jobs_", None)
    old_head = fitted_knn(original)
    vars(old_head).pop("_snmf_knn_n_jobs", None)
    old_head.set_params(n_jobs=prior_width)
    model = pickle.loads(pickle.dumps(original))
    assert model.get_params()["knn_n_jobs"] is None and clone(model).knn_n_jobs is None
    assert fitted_knn(model).n_jobs == prior_width
    if not getattr(sys.flags, "context_aware_warnings", False):
        with caller_state(n_jobs=2), observe_scheduling() as observed:
            with pytest.raises(ConcurrentOperationError, match="n_jobs=1"):
                model.predict(X[:8])
        assert observed == ([], []) and fitted_knn(model).n_jobs == prior_width
    assert fitted_knn(model.fit(X, y)).n_jobs is None


def test_shared_grid_keeps_worker_policy_in_checkpoint_identity(tmp_path):
    X, y = samples()
    model = NMFClassifier(knn_n_jobs=1, random_state=9)
    grid = {"n_neighbors": [1]}
    with pytest.raises(ValueError, match="Only n_neighbors"):
        calibration_knn_grid(model, {"knn_n_jobs": [1, -1]}, X, y, cv=2, checkpoint_dir=tmp_path)
    calibration_knn_grid(model, grid, X, y, cv=2, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="Study checkpoint is incompatible"):
        calibration_knn_grid(model.set_params(knn_n_jobs=-1), grid, X, y, cv=2, checkpoint_dir=tmp_path)


def explicit_process_controls():
    X, y = samples()
    rows = X[:12].copy()
    for width, normalization in [(2, "none"), (None, "sd")]:
        model = NMFClassifier(knn_n_jobs=width, knn_normalization=normalization).fit(X, y)
        coordinates = model.transform(rows)
        head = fitted_knn(model)
        with caller_state(backend="loky", n_jobs=2):
            labels = model.classifier_.predict(coordinates)
            probabilities = model.classifier_.predict_proba(coordinates)
            with observe_scheduling() as (submitted, checks):
                actual, scores = model.predict_with_probabilities(rows)
            assert_two_processes(submitted)
            assert not checks
            np.testing.assert_array_equal(actual, labels)
            np.testing.assert_array_equal(scores, probabilities)
        assert head.n_jobs == width


def large_tree_samples():
    rng = np.random.default_rng(729)
    X = rng.random((65_537, 2)) + .125
    y = (X[:, 0] > X[:, 1]).astype(np.int64)
    return X, y


def cleared_joblib_hints():
    X, y = samples()
    model = NMFClassifier(screening="none", knn_n_jobs=2).fit(X, y)
    rows = X[:12].copy()
    head = model.classifier_
    with caller_state(backend="loky"):
        expected = head.predict(model.transform(rows))
    for outer, cleared in (({}, {"prefer": None}), ({}, {"require": None}),
                           ({"prefer": "threads", "require": "sharedmem"}, {"prefer": None, "require": None})):
        with caller_state(**outer), caller_state(**cleared), observe_scheduling() as (submitted, _):
            np.testing.assert_array_equal(model.predict(rows), expected)
        assert_two_processes(submitted)
    if not getattr(sys.flags, "context_aware_warnings", False):
        for hint in ({"prefer": "threads"}, {"require": "sharedmem"}):
            with caller_state(**hint), observe_scheduling() as (submitted, _):
                with pytest.raises(ConcurrentOperationError):
                    model.predict(rows)
            assert not submitted


def large_tree_transport():
    from joblib.externals.loky.backend import reduction
    from supervised_nmf import _tree_transport

    X, y = large_tree_samples()
    model = NMFClassifier(screening="none").fit(X, y)
    rows = X[:24].copy()
    coordinates = model.transform(rows)
    head = model.classifier_
    tree = head._tree
    reference = head.predict(coordinates)
    with caller_state(backend="loky", n_jobs=2), observe_scheduling() as observed:
        np.testing.assert_array_equal(model.predict(rows), reference)
    assert observed == ([], []) and tree not in _tree_transport._SNAPSHOTS
    model.set_params(knn_n_jobs=2).fit(X, y)
    head, tree = model.classifier_, model.classifier_._tree
    coordinates = model.transform(rows)
    with caller_state():
        with observe_scheduling() as (submitted, _):
            np.testing.assert_array_equal(model.predict(rows), reference)
            first = _tree_transport._SNAPSHOTS[tree]
            np.testing.assert_array_equal(model.predict(rows), reference)
        assert_two_processes(submitted)
        assert len({frozenset(pids) for _, pids in submitted}) == 1
        assert _tree_transport._SNAPSHOTS[tree] is first
        # A fitted tree exposes its index buffer. The next prediction must use
        # new contents even though the identity of the index array is unchanged.
        tree.get_arrays()[1].fill(int(np.flatnonzero(y == 1)[0]))
        with caller_state(backend="loky", n_jobs=2):
            expected = head.predict_proba(coordinates)
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
        assert _tree_transport._SNAPSHOTS[tree] is not first
    assert np.unique(reference).size == 2 and np.all(expected[:, 1] == 1)
    _tree_transport._SNAPSHOTS.pop(tree)
    with caller_state(max_nbytes=None):
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
    assert tree not in _tree_transport._SNAPSHOTS
    method_type = type(tree.query)
    native_reducer = reduction._dispatch_table[method_type]
    reduced = []

    def record(method):
        if method.__self__ is tree and method.__name__ == "query":
            reduced.append(method.__self__)
        return native_reducer(method)

    with patch.dict(reduction._dispatch_table, {method_type: record}), caller_state(backend="loky", n_jobs=2):
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
        assert len(reduced) >= 2 and tree not in _tree_transport._SNAPSHOTS


def large_tree_prediction_inputs():
    X, y = large_tree_samples()
    model = NMFClassifier(screening="none", knn_n_jobs=2).fit(X, y)
    head = model.classifier_
    assert head._fit_method == "kd_tree" and head._fit_X.nbytes > 1 << 20
    rows = X[:24].copy()
    return model, rows, model.transform(rows)


def large_tree_batch_reducer():
    from joblib.externals.loky.backend import reduction
    from joblib.parallel import BatchedCalls

    model, rows, coords = large_tree_prediction_inputs()
    head = model.classifier_
    owners = []

    def inspect_batch(batch):
        # Joblib lets its registered reducer inspect the task before the
        # individual bound tree query is serialized by a second reducer.
        owners.extend(getattr(wrapper.function, "__self__", None)
                      for wrapper, _, _ in batch.items)
        return batch.__reduce__()

    with patch.dict(reduction._dispatch_table, {BatchedCalls: inspect_batch}), caller_state(backend="loky"):
        expected = head.predict(coords)
        assert len(owners) >= 2 and all(owner is head._tree for owner in owners)
        owners.clear()
        actual = model.predict(rows)
        assert len(owners) >= 2 and all(owner is head._tree for owner in owners)
    np.testing.assert_array_equal(actual, expected)


def large_tree_nested_warning():
    model, rows, coords = large_tree_prediction_inputs()
    head = model.classifier_
    original = head.classes_.copy()
    changed = original + 17

    def predict(call, query):
        head.classes_ = original.copy()
        caller = get_ident()
        seen = []

        def change_labels(message, category, filename, lineno, file=None, line=None):
            if "Loky-backed parallel loops cannot be nested below threads" in str(message):
                seen.append((category, str(message), get_ident()))
                head.classes_ = changed.copy()

        # A nested process backend on a thread issues a real warning before
        # voting. sklearn then reads the live classes_ from its fitted head.
        backend = LokyBackend(nesting_level=1)
        with joblib.parallel_config(backend=backend), warnings.catch_warnings():
            warnings.simplefilter("always")
            with patch.object(warnings, "showwarning", change_labels):
                predictions = call(query)
        assert seen and all(row[2] == caller for row in seen)
        return predictions, seen

    with ThreadPoolExecutor(max_workers=1) as executor:
        expected, native_warnings = executor.submit(predict, head.predict, coords).result(timeout=60)
        actual, package_warnings = executor.submit(predict, model.predict, rows).result(timeout=60)
    np.testing.assert_array_equal(np.unique(expected), changed)
    assert package_warnings == native_warnings
    np.testing.assert_array_equal(actual, expected)


def large_tree_identity_descriptor():
    model, rows, coords = large_tree_prediction_inputs()
    head = model.classifier_
    sample_counts = WeakKeyDictionary({head: head.n_samples_fit_})
    # Only the original fitted instance owns this state. Native sklearn
    # prediction observes the property in kneighbors before scheduling slices.
    with patch.object(KNeighborsClassifier, "n_samples_fit_", property(sample_counts.__getitem__), create=True):
        with caller_state(backend="loky"):
            expected = head.predict(coords)
            actual = model.predict(rows)
    np.testing.assert_array_equal(actual, expected)


def large_tree_daemon_warning_reentry():
    from multiprocessing import current_process

    model, rows, coords = large_tree_prediction_inputs()
    X, y = samples()
    serial = NMFClassifier(screening="none").fit(X, y)
    query = X[:8]
    expected_inner = serial.classifier_.predict(serial.transform(query))
    with patch.object(model.classifier_, "n_jobs", 1):
        expected_outer = model.classifier_.predict(coords)
    caller = get_ident()
    reentries = []

    def on_warning(message, category, filename, lineno, file=None, line=None):
        if "Loky-backed parallel loops cannot be called in a multiprocessing" in str(message):
            assert category is UserWarning and get_ident() == caller
            reentries.append(serial.predict(query))

    # Joblib's ordinary daemon fallback warns synchronously before voting.
    # Its warning hook may enter another model on the still-active backend.
    with patch.dict(current_process()._config, daemon=True), warnings.catch_warnings():
        warnings.simplefilter("always")
        with patch.object(warnings, "showwarning", on_warning), observe_scheduling() as (submitted, _):
            actual = model.predict(rows)
    assert reentries and not submitted
    for prediction in reentries:
        np.testing.assert_array_equal(prediction, expected_inner)
    np.testing.assert_array_equal(actual, expected_outer)


def fork_while_tree_transport_locked():
    from supervised_nmf import _tree_transport

    parent_lock = _tree_transport._LOCK
    with parent_lock:
        child = os.fork()
        if child == 0:
            status = 1
            try:
                if _tree_transport._LOCK.acquire(blocking=False):
                    _tree_transport._LOCK.release()
                    status = 0
            finally:
                os._exit(status)
        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0, "child inherited a locked transport mutex"
        assert _tree_transport._LOCK is parent_lock and parent_lock.locked()
    assert parent_lock.acquire(blocking=False)
    parent_lock.release()


def worker_stamp(directory, initialize):
    import builtins

    pid = os.getpid()
    if initialize:
        builtins._snmf_test_worker_stamp = os.urandom(16).hex()
    # Both concurrent tasks must reach their own worker before either returns.
    folder = Path(directory)
    (folder / str(pid)).touch()
    deadline = time.monotonic() + 45
    while len(list(folder.iterdir())) != 2:
        if time.monotonic() >= deadline:
            raise AssertionError("Two separate workers did not reach the rendezvous")
        time.sleep(.01)
    return pid, getattr(builtins, "_snmf_test_worker_stamp", None)


def large_tree_preserves_live_executor():
    model, rows, coords = large_tree_prediction_inputs()
    head = model.classifier_
    with patch.object(head, "n_jobs", 1):
        expected = head.predict(coords)
    with TemporaryDirectory() as directory, joblib.Parallel(
        n_jobs=2, backend="loky", prefer="threads", batch_size=1
    ) as application:
        before, after = (Path(directory) / phase for phase in ("before", "after"))
        before.mkdir()
        after.mkdir()
        original = dict(application(joblib.delayed(worker_stamp)(before, True) for _ in range(2)))
        assert len(original) == 2 and all(original.values())
        with observe_scheduling() as (submitted, _):
            np.testing.assert_array_equal(model.predict(rows), expected)
        assert_two_processes(submitted)
        assert all(set(pids) == set(original) for _, pids in submitted)
        remaining = dict(application(joblib.delayed(worker_stamp)(after, False) for _ in range(2)))
        assert remaining == original


def managed_passive_weight_options():
    X, y = samples()
    rows = X[:12].copy()
    rows[2:] *= 1.07
    original = rows.copy()
    for normalization in ("none", "sd"):
        for weights in (None, np.str_("uniform"), np.str_("distance")):
            model = NMFClassifier(screening="none", random_state=9, n_neighbors=2, knn_n_jobs=2,
                                  knn_normalization=normalization, weights=weights).fit(X, y)
            head = fitted_knn(model)
            assert head.n_jobs == 2 and head._fit_method == "kd_tree"
            coords = model.transform(rows)
            original_coords = coords.copy()
            for name in ("predict", "predict_proba"):
                with caller_state(backend="loky"), observe_scheduling() as (native, _):
                    expected = getattr(model.classifier_, name)(coords)
                with caller_state(), observe_scheduling() as (managed, _):
                    actual = getattr(model, name)(rows)
                assert_two_processes(native)
                assert_two_processes(managed)
                assert {frozenset(pids) for _, pids in native} == {frozenset(pids) for _, pids in managed}
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(rows, original)
                np.testing.assert_array_equal(coords, original_coords)
            assert fitted_knn(model) is head and type(head.weights) is type(weights) and head.weights == weights


def callable_weights_keep_caller_backend():
    X, y = samples()
    seen = []

    def weight_by_backend(distances):
        backend, _ = joblib.parallel.get_active_backend(prefer="threads")
        seen.append(type(backend))
        result = np.zeros_like(distances)
        result[:, 0 if type(backend) is ThreadingBackend else -1] = 1
        return result

    # A string subclass can observe which context compares its value.
    class WeightName(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            seen.append(type(joblib.parallel.get_active_backend(prefer="threads")[0]))
            return str.__eq__(self, other)

    rows = X[:12].copy()
    for weights in (weight_by_backend, WeightName("distance")):
        model = NMFClassifier(screening="none", knn_n_jobs=2, weights=weights).fit(X, y)
        coordinates = model.transform(rows)
        head = model.classifier_
        seen.clear()
        with patch.object(head, "n_jobs", 1):
            caller_scores = head.predict_proba(coordinates)
        caller_seen = seen.copy()
        assert caller_seen and set(caller_seen) == {ThreadingBackend}
        seen.clear()
        with caller_state(), observe_scheduling() as (submitted, _):
            try:
                actual = model.predict_proba(rows)
            except ConcurrentOperationError:
                assert not seen and not submitted
            else:
                assert seen == caller_seen
                np.testing.assert_array_equal(actual, caller_scores)
        seen.clear()
        with caller_state(backend="loky"):
            native = head.predict_proba(coordinates)
            native_seen = seen.copy()
            assert native_seen and set(native_seen) == {LokyBackend}
            seen.clear()
            with observe_scheduling() as (submitted, _):
                np.testing.assert_array_equal(model.predict_proba(rows), native)
            assert seen == native_seen
            assert_two_processes(submitted)


def managed_calibration_matches_explicit_native_reference():
    X, y = samples()
    first, second = np.split(np.arange(len(y)), 2)
    folds = [(first, second), (second, first)]
    grid = {"n_neighbors": [1, 5]}
    model = NMFClassifier(screening="none", knn_n_jobs=2, random_state=9)
    expected = []
    with caller_state(backend="loky"):
        for k in grid["n_neighbors"]:
            scores = []
            for train, valid in folds:
                fitted = clone(model).set_params(n_neighbors=k).fit(X[train], y[train])
                head = fitted.classifier_
                assert head._fit_method == "kd_tree" and head.n_jobs == 2
                labels = head.predict(fitted.transform(X[valid]))
                scores.append(np.mean(labels == y[valid]))
            expected.append(scores)
    with TemporaryDirectory() as directory, caller_state():
        with observe_scheduling() as (submitted, _):
            ordinary = calibration_search(model, grid, X, y, cv=2, folds=folds, refit=False).report
        assert_two_processes(submitted)
        with observe_scheduling() as (submitted, _):
            shared = calibration_knn_grid(model, grid, X, y, cv=2, folds=folds, checkpoint_dir=directory)
        assert_two_processes(submitted)
    winner = int(np.argmax(np.mean(expected, axis=1)))
    for report in (ordinary, shared):
        assert report["selected_parameters"] == {"n_neighbors": grid["n_neighbors"][winner]}
        for candidate, scores in zip(report["candidates"], expected, strict=True):
            assert candidate["valid"] and [fold["score"] for fold in candidate["folds"]] == scores


@pytest.mark.parametrize("case", ["explicit_process_controls", "cleared_joblib_hints", "large_tree_transport",
                                  "large_tree_batch_reducer", "large_tree_nested_warning",
                                  "large_tree_identity_descriptor", "large_tree_preserves_live_executor",
                                  "large_tree_daemon_warning_reentry", "managed_passive_weight_options",
                                  "callable_weights_keep_caller_backend",
                                  pytest.param("fork_while_tree_transport_locked", marks=pytest.mark.skipif(
                                      not hasattr(os, "fork"), reason="requires POSIX fork")),
                                  "managed_calibration_matches_explicit_native_reference"])
def test_explicit_tree_workers(case):
    # Pickling sklearn's methods populates global class caches. Preserve the
    # unmodified class bindings for the rest of the suite.
    script = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); "
              "runpy.run_path(sys.argv[2])[sys.argv[3]]()")
    env = dict(os.environ, LOKY_MAX_CPU_COUNT="2")
    env.pop("JOBLIB_TEMP_FOLDER", None)
    src = Path(supervised_nmf.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(src), str(Path(__file__).resolve()), case],
                   env=env, check=True, timeout=180)
