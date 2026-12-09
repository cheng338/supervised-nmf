"""Prediction state, diagnostic ownership and direct warning contracts."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import pickle
from pathlib import Path
import os
import subprocess
import sys
from threading import Event
import warnings

import numpy as np
import pytest
from joblib import Parallel, delayed, parallel_config
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import ConcurrentOperationError, NMFClassifier
from supervised_nmf.classifier import _capture_projection


shared_warnings = not getattr(sys.flags, "context_aware_warnings", False)


@pytest.fixture
def data():
    rng = np.random.default_rng(932)
    weights = rng.uniform(.1, 2, (48, 3))
    basis = np.column_stack((np.eye(3), rng.uniform(.1, .5, (3, 9))))
    X = weights @ basis + rng.uniform(0, .001, (48, 12))
    y = np.where(weights[:, 0] > np.median(weights[:, 0]), "yes", "no")
    return X, y


def fitted(data, policy="spa", head="knn", dtype=np.float64, *, model_type=NMFClassifier):
    X, y = data
    return model_type(
        solver="mu" if policy == "rowwise" else policy,
        mu_projection="rowwise" if policy == "rowwise" else "batch",
        classifier=head, screening="none", n_components=3, n_neighbors=3,
        random_state=21, max_iter=150, tol=0,
        logistic_max_iter=2000, svm_max_iter=5000,
    ).fit(X.astype(dtype), y)


@pytest.mark.parametrize("policy", ["spa", "cd", "mu", "rowwise"])
@pytest.mark.parametrize("head", ["knn", "logistic", "linear_svm"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_public_inference_preserves_model_and_decomposition(data, policy, head, dtype):
    model = fitted(data, policy, head, dtype)
    state = dict(vars(model))
    decomposition = pickle.dumps(model.decomposition_)
    arrays = {key: value.copy() for key, value in vars(model).items()
              if isinstance(value, np.ndarray)}
    X, y = data
    queries = (X[:8].astype(dtype), X[:8].astype(np.float64 if dtype == np.float32 else np.float32),
               np.zeros((8, X.shape[1]), dtype=dtype))
    methods = ("transform", "predict", "predict_proba", "decision_function",
               "predict_with_probabilities", "predict_with_decision_function")
    for query in queries:
        for method in methods:
            if hasattr(model, method):
                with _capture_projection(model) as record:
                    getattr(model, method)(query)
                assert record["last_transform_performed"] is True
                assert record["last_transform_converged"] is True
                assert record["last_transform_error"] is None
        model.score(query, y[:8])
    assert vars(model).keys() == state.keys()
    assert all(vars(model)[key] is value for key, value in state.items())
    assert pickle.dumps(model.decomposition_) == decomposition
    for key, value in arrays.items():
        np.testing.assert_array_equal(getattr(model, key), value)
    assert not any(key.startswith("last_transform_") for key in vars(model))


def test_nested_records_restore_outer_owner_and_do_not_leak(data):
    model = fitted(data)
    other = deepcopy(model)
    X, _ = data
    with _capture_projection(model) as outer:
        with _capture_projection(model) as inner:
            with pytest.raises(ValueError):
                model.transform(X[:, :-1])
        assert inner["last_transform_converged"] is False
        assert outer["last_transform_performed"] is False
        other.transform(X)
        assert outer["last_transform_performed"] is False
        model.transform(X)
    assert outer["last_transform_converged"] is True
    saved = dict(outer)
    with pytest.raises(ValueError):
        model.transform(X[:, :-1])
    assert outer == saved
    with _capture_projection(model) as empty:
        pass
    assert empty["last_transform_performed"] is False
    assert empty["last_transform_converged"] is None


@pytest.mark.parametrize("method", ["predict", "transform"])
def test_concurrent_success_and_error_have_separate_records(data, method):
    model = fitted(data)
    X, _ = data
    entered, failed = Event(), Event()
    original = model.decomposition_.transform

    def controlled(query):
        entered.set()
        assert failed.wait(10)
        return original(query)

    model.decomposition_.transform = controlled

    def success():
        with _capture_projection(model) as record:
            model.predict(X[:6])
        return record

    def failure():
        assert entered.wait(10)
        try:
            with _capture_projection(model) as record:
                with pytest.raises(ConcurrentOperationError if shared_warnings else ValueError):
                    getattr(model, method)(X[:6, :-1])
            return record
        finally:
            failed.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        good, bad = pool.submit(success), pool.submit(failure)
        good, bad = good.result(timeout=20), bad.result(timeout=20)
    assert good["last_transform_converged"] is True
    assert good["last_transform_error"] is None
    if shared_warnings:
        assert bad == dict(last_transform_performed=False, last_transform_converged=None,
                           last_transform_warnings=(), last_transform_error=None, last_transform_seconds=0.0)
    else:
        assert bad["last_transform_performed"] is True
        assert bad["last_transform_converged"] is False
        assert "expecting" in bad["last_transform_error"]
    with _capture_projection(model) as retry:
        with pytest.raises(ValueError, match="expecting"):
            getattr(model, method)(X[:6, :-1])
    assert retry["last_transform_performed"] is True
    assert retry["last_transform_converged"] is False
    assert "expecting" in retry["last_transform_error"]
    assert not any(key.startswith("last_transform_") for key in vars(model))


@pytest.mark.parametrize("category", [ConvergenceWarning, RuntimeWarning])
@pytest.mark.parametrize("action", ["always", "ignore", "error"])
@pytest.mark.parametrize("solver_error", [False, True])
def test_direct_warning_and_exception_precedence(data, category, action, solver_error):
    model = fitted(data)
    X, _ = data

    def operation(query):
        warnings.warn("projection warning", category)
        if solver_error:
            raise ValueError("original solver failure")
        return np.zeros((len(query), 3))

    model.decomposition_.transform = operation
    expected_error = None
    if action == "error" and category is RuntimeWarning:
        expected_error = RuntimeWarning
    elif solver_error:
        expected_error = ValueError
    elif action == "error":
        expected_error = category
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        with _capture_projection(model) as record:
            if expected_error is None:
                model.transform(X)
            else:
                with pytest.raises(expected_error):
                    model.transform(X)
    assert bool(record["last_transform_error"]) == (expected_error is not None)
    assert record["last_transform_converged"] == (
        expected_error is None and category is not ConvergenceWarning)
    assert record["last_transform_warnings"] == (
        ("projection warning",) if category is ConvergenceWarning else ())
    assert len(caught) == (1 if action == "always" else 0)


@pytest.mark.skipif(not shared_warnings, reason="Requires process-wide Python warning capture")
@pytest.mark.parametrize("same_model", [False, True])
def test_competing_predictions_restore_warning_delivery(data, same_model):
    from supervised_nmf.evaluation import CalibrationFallbackWarning, calibration_search

    X, y = data
    first = fitted(data, head="logistic")
    other = first if same_model else fitted(data, head="logistic")
    expected = first.predict(X[:6])
    entered, release = Event(), Event()
    original = first.decomposition_.transform

    def controlled(query):
        entered.set()
        assert release.wait(10)
        return original(query)

    first.decomposition_.transform = controlled
    with warnings.catch_warnings(record=True) as seen, ThreadPoolExecutor(max_workers=1) as pool:
        warnings.simplefilter("always")
        owner = pool.submit(first.predict, X[:6])
        try:
            assert entered.wait(10)
            with pytest.raises(ConcurrentOperationError):
                other.predict(X[:6])
        finally:
            release.set()
        np.testing.assert_array_equal(owner.result(timeout=10), expected)
        np.testing.assert_array_equal(other.predict(X[:6]), expected)
        warnings.warn("warning after prediction", UserWarning)
        fallback = calibration_search(NMFClassifier(screening="none"), {"n_components": [0]},
                                      X, y, cv=2, threads=1)
    assert fallback.report["is_fallback"]
    assert sum(str(w.message) == "warning after prediction" for w in seen) == 1
    assert sum(w.category is CalibrationFallbackWarning for w in seen) == 1


class _ObservedTransformer(NMFClassifier, auto_wrap_output_keys=("transform",)):
    """Inherit each public operation and observe hooks called on its behalf."""

    def observe(self, hook):
        pass

    def __sklearn_tags__(self):
        self.observe("tags")
        return super().__sklearn_tags__()

    def get_metadata_routing(self):
        self.observe("routing")
        return super().get_metadata_routing()

    def _fit(self, X, y, prepared_selector=None):
        self.observe("fit dispatch")
        return super()._fit(X, y, prepared_selector=prepared_selector)

    def get_feature_names_out(self, input_features=None):
        self.observe("output names")
        return ["left", "middle", "right"]


def _call_transformer(model, method, X, y):
    with config_context(enable_metadata_routing=True):
        if method == "transform":
            return model.transform(X)
        return getattr(model, method)(X, y)


@pytest.mark.parametrize(("method", "hook"), [
    ("transform", "tags"), ("fit_transform", "routing"), ("fit", "fit dispatch"),
])
@pytest.mark.parametrize("owner_warns", [False, True])
def test_direct_transformer_rejects_before_callbacks_in_foreign_evaluation(data, monkeypatch, method, hook, owner_warns):
    from supervised_nmf.evaluation import evaluate_classifier

    X, y = data
    owner = fitted(data, head="logistic")
    contender = fitted(data, head="logistic", model_type=_ObservedTransformer)
    expected_coordinates = contender.transform(X)
    original_head = contender.classifier_
    expected_labels = owner.predict(X)
    project = owner.decomposition_.transform
    entered, release = Event(), Event()
    calls = []

    def pause_owner(query):
        entered.set()
        assert release.wait(10)
        if owner_warns:
            warnings.warn("evaluated projection", ConvergenceWarning)
        return project(query)

    def warn_on_callback(name):
        if name == hook:
            calls.append(name)
            warnings.warn(name, ConvergenceWarning)

    monkeypatch.setattr(owner.decomposition_, "transform", pause_owner)
    monkeypatch.setattr(contender, "observe", warn_on_callback)
    with warnings.catch_warnings(), ThreadPoolExecutor(max_workers=1) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        pending = pool.submit(evaluate_classifier, owner, X, y, threads=1)
        try:
            assert entered.wait(10)
            with _capture_projection(contender) as record:
                with pytest.raises(ConcurrentOperationError if shared_warnings else ConvergenceWarning):
                    _call_transformer(contender, method, X, y)
            assert calls == ([] if shared_warnings else [hook])
            assert record["last_transform_performed"] is False
            assert record["last_transform_error"] is None
        finally:
            release.set()
        report = pending.result(timeout=10)
        with pytest.raises(ConvergenceWarning, match=hook):
            _call_transformer(contender, method, X, y)
    assert contender.classifier_ is original_head
    messages = ["evaluated projection"] if owner_warns else []
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": m} for m in messages]
    assert report["diagnostics"]["last_transform_converged"] is (not owner_warns)
    assert report["status"] == ("provisional_nonconvergence" if owner_warns else "valid")
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)

    calls.clear()
    with pytest.warns(ConvergenceWarning) as seen:
        result = _call_transformer(contender, method, X, y)
    assert [str(item.message) for item in seen] == calls
    if method == "fit":
        assert result is contender
        result = contender.transform(X)
    np.testing.assert_array_equal(result, expected_coordinates)


@pytest.mark.parametrize(("method", "hook"), [
    ("transform", "tags"), ("fit_transform", "routing"), ("fit", "fit dispatch"),
    ("transform", "output names"), ("fit_transform", "output names"),
])
def test_direct_transformer_owns_callback_until_output_is_returned(data, method, hook):
    from supervised_nmf.evaluation import evaluate_classifier

    X, y = data
    evaluator = fitted(data, head="logistic")
    model = fitted(data, head="logistic", model_type=_ObservedTransformer)
    query = X
    if hook == "output names":
        pd = pytest.importorskip("pandas")
        query = pd.DataFrame(X, index=np.arange(len(X))[::-1])
        model.set_output(transform="pandas")

    # A delegated fit_transform can wrap several intermediate results. Pause
    # its final name callback, after all nested fit/transform calls returned.
    calls = []
    model.observe = calls.append
    expected = _call_transformer(model, method, query, y)
    quiet_count = calls.count(hook)
    assert quiet_count > 0
    pause_at = quiet_count if hook == "output names" else 1
    entered, release = Event(), Event()
    calls.clear()

    def pause(name):
        if name == hook:
            calls.append(name)
            if len(calls) == pause_at:
                entered.set()
                assert release.wait(10)
                warnings.warn(name, ConvergenceWarning)

    def run_owner():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            result = _call_transformer(model, method, query, y)
        return result, [str(item.message) for item in seen]

    model.observe = pause
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(run_owner)
        try:
            assert entered.wait(10)
            if shared_warnings:
                with pytest.raises(ConcurrentOperationError):
                    evaluate_classifier(evaluator, X, y, threads=1)
            else:
                assert evaluate_classifier(evaluator, X, y, threads=1)["status"] == "valid"
        finally:
            release.set()
        result, messages = pending.result(timeout=10)
    assert messages == [hook]
    if hook == "output names":
        assert list(result.columns) == ["left", "middle", "right"]
        assert result.index.equals(query.index)
    if method == "fit":
        assert result is model
    else:
        np.testing.assert_array_equal(result, expected)
    retry = evaluate_classifier(evaluator, X, y, threads=1)
    assert retry["status"] == "valid" and retry["warnings"] == []


@pytest.mark.parametrize("owner_warns", [False, True])
def test_prediction_rejects_before_resolving_transform_in_another_evaluation(data, monkeypatch, owner_warns):
    from supervised_nmf.evaluation import evaluate_classifier

    class Contender(NMFClassifier):
        pass

    X, y = data
    owner = fitted(data, head="logistic")
    contender = Contender(**owner.get_params()).fit(X, y)
    expected = owner.predict(X)
    project = owner.decomposition_.transform
    ready, release = Event(), Event()
    resolutions = []

    def controlled(query):
        ready.set()
        assert release.wait(10)
        if owner_warns:
            warnings.warn("evaluated projection", ConvergenceWarning)
        return project(query)

    def resolve_transform(model):
        resolutions.append(model)
        warnings.warn("competing transform", ConvergenceWarning)
        return super(Contender, model).transform

    monkeypatch.setattr(owner.decomposition_, "transform", controlled)
    monkeypatch.setattr(Contender, "transform", property(resolve_transform))
    methods = ("predict", "predict_proba", "decision_function", "predict_with_probabilities",
               "predict_with_decision_function", "score")
    # Establish the caller's filter before the evaluator opens its warning scope.
    with warnings.catch_warnings(), ThreadPoolExecutor(max_workers=1) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        pending = pool.submit(evaluate_classifier, owner, X, y, threads=1)
        try:
            assert ready.wait(10)
            for method in methods:
                args = (X, y) if method == "score" else (X,)
                with pytest.raises(ConcurrentOperationError if shared_warnings else ConvergenceWarning):
                    getattr(contender, method)(*args)
        finally:
            release.set()
        report = pending.result(timeout=10)
        assert resolutions == ([] if shared_warnings else [contender] * len(methods))
        with pytest.raises(ConvergenceWarning, match="competing transform"):
            contender.predict(X)

    assert report["status"] == ("provisional_nonconvergence" if owner_warns else "valid")
    assert report["warnings"] == ([{"category": "ConvergenceWarning", "message": "evaluated projection"}]
                                  if owner_warns else [])
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected)
    with pytest.warns(ConvergenceWarning, match="competing transform") as seen:
        np.testing.assert_array_equal(contender.predict(X), expected)
    assert len(seen) == 1


@pytest.mark.parametrize("method", ["score", "predict"])
def test_prediction_owns_overridden_callback_before_foreign_evaluation(data, method):
    from supervised_nmf.evaluation import evaluate_classifier

    ready, release = Event(), Event()

    def pause():
        ready.set()
        assert release.wait(10)
        warnings.warn("owner callback", ConvergenceWarning)

    class CustomPredict(NMFClassifier):
        def predict(self, X):
            pause()
            return super().predict(X)

    class CustomTransform(NMFClassifier):
        def transform(self, X):
            pause()
            return super().transform(X)

    X, y = data
    other = fitted(data, head="logistic")
    model_type = CustomPredict if method == "score" else CustomTransform
    owner = fitted(data, head="logistic", model_type=model_type)
    args = (X, y) if method == "score" else (X,)
    expected = getattr(other, method)(*args)

    def run_owner():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            result = getattr(owner, method)(*args)
        return result, [str(item.message) for item in seen]

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(run_owner)
        try:
            assert ready.wait(10)
            if shared_warnings:
                with pytest.raises(ConcurrentOperationError):
                    evaluate_classifier(other, X, y, threads=1)
            else:
                assert evaluate_classifier(other, X, y, threads=1)["status"] == "valid"
        finally:
            release.set()
        result, messages = pending.result(timeout=10)
    np.testing.assert_array_equal(result, expected)
    assert messages == ["owner callback"]
    assert evaluate_classifier(other, X, y, threads=1)["status"] == "valid"


@pytest.mark.parametrize("entry", ["predict", "bound", "saved", "unbound", "exposed", "hidden"])
def test_prediction_tags_and_head_capabilities_respect_warning_ownership(data, entry):
    from inspect import signature
    from sklearn.linear_model import LogisticRegression
    from sklearn.utils.metaestimators import available_if
    from supervised_nmf._concurrency import warning_state_guard

    observed = False
    callbacks = []

    def notify(message):
        if observed:
            callbacks.append(message)
            warnings.warn(message, ConvergenceWarning)

    class Tagged(NMFClassifier):
        def __sklearn_tags__(self):
            notify("estimator tags")
            return super().__sklearn_tags__()

    class ConditionalHead(LogisticRegression):
        exposed = True

        def offers_probability(self):
            notify("head capability")
            return self.exposed

        @available_if(offers_probability)
        def predict_proba(self, X):
            return super().predict_proba(X)

    X, y = data
    model = fitted(data, head="logistic", model_type=Tagged)
    pipeline = model.classifier_
    head = ConditionalHead(**pipeline.named_steps["logistic"].get_params())
    head.fit(pipeline[:-1].transform(model.transform(X)), y)
    pipeline.set_params(logistic=head)
    saved, unbound = model.predict_proba, NMFClassifier.predict_proba
    assert tuple(signature(saved).parameters) == ("X",)
    assert tuple(signature(unbound).parameters) == ("self", "X")
    head.exposed = entry != "hidden"
    assert hasattr(model, "predict_proba") is head.exposed
    if not head.exposed:
        with pytest.raises(AttributeError):
            unbound(model, X)
    operation = {"predict": lambda: model.predict(X), "bound": lambda: model.predict_proba(X),
                 "saved": lambda: saved(X), "unbound": lambda: unbound(model, X),
                 "exposed": lambda: hasattr(model, "predict_proba"),
                 "hidden": lambda: hasattr(model, "predict_proba")}[entry]
    expected = operation()
    observed = True

    def assert_caller_result():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            np.testing.assert_array_equal(operation(), expected)
        marker = "estimator tags" if entry in ("predict", "saved") else "head capability"
        assert marker in [str(item.message) for item in seen]

    with ThreadPoolExecutor(max_workers=1) as pool:
        with warning_state_guard(), warnings.catch_warnings(record=True) as owner:
            warnings.simplefilter("always")
            if shared_warnings:
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(operation).result(timeout=10)
                assert callbacks == []
            else:
                pool.submit(assert_caller_result).result(timeout=10)
        assert not owner
    assert_caller_result()


def test_prediction_callback_can_reenter_without_waiting_on_another_thread(data, monkeypatch):
    X, y = data
    quiet = fitted(data, head="logistic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warns = NMFClassifier(solver="cd", screening="none", n_components=3,
                              classifier="logistic", tol=1e-4, max_iter=1,
                              random_state=21).fit(X, y)
    expected = quiet.predict(X[:6])
    delivered = []
    with ThreadPoolExecutor(max_workers=1) as pool, warnings.catch_warnings(), monkeypatch.context() as patch:
        warnings.simplefilter("always", ConvergenceWarning)

        def show(message, category, *args, **kwargs):
            assert category is ConvergenceWarning
            delivered.append(str(message))
            np.testing.assert_array_equal(quiet.predict(X[:6]), expected)
            worker = pool.submit(quiet.predict, X[:6])
            if shared_warnings:
                with pytest.raises(ConcurrentOperationError):
                    worker.result(timeout=5)
            else:
                np.testing.assert_array_equal(worker.result(timeout=5), expected)

        patch.setattr(warnings, "showwarning", show)
        warns.predict(X[:6])
    assert len(delivered) == 1
    np.testing.assert_array_equal(quiet.predict(X[:6]), expected)


def test_plain_transform_preserves_solver_error_after_convergence_warning(data):
    model = fitted(data, head="logistic")

    def fail(query):
        warnings.warn("about to fail", ConvergenceWarning)
        raise ValueError("solver failed")

    model.decomposition_.transform = fail
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ValueError, match="solver failed"):
            model.transform(data[0][:6])


@pytest.mark.parametrize("method", ["predict", "predict_proba", "predict_with_probabilities"])
def test_brute_knn_head_protects_native_query_after_projection(data, monkeypatch, method):
    X, y = data
    model = NMFClassifier(screening="none", n_components=3, n_neighbors=len(y) // 2 + 1,
                          knn_normalization="sd", random_state=11).fit(X, y)
    head = model.classifier_.named_steps["knn"]
    assert head._fit_method == "brute"
    entry = "predict" if method == "predict" else "predict_proba"
    query = getattr(head, entry)
    entered, release = Event(), Event()

    def controlled(coords):
        entered.set()
        assert release.wait(10)
        return query(coords)

    monkeypatch.setattr(head, entry, controlled)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(getattr(model, method), X[:6])
        try:
            assert entered.wait(10)
            with pytest.raises(ConcurrentOperationError):
                model.decomposition_.transform(X[:6, model.selected_features_])
        finally:
            release.set()
        first.result(timeout=10)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX fork")
def test_forked_child_guards_survive_inherited_outer_exit():
    from supervised_nmf import _concurrency
    # Only the guard and stdlib are loaded in the subprocess that forks.
    code = """
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os, signal, sys
sys.path.insert(0, sys.argv[1])
from _concurrency import ConcurrentOperationError, native_state_guard, shared_state_guard, warning_state_guard
def admitted(factory):
    try:
        with factory():
            return True
    except ConcurrentOperationError:
        return False
with ExitStack() as inherited:
    inherited.enter_context(shared_state_guard())
    pid = os.fork()
    if pid == 0:
        # Bound the child independently if a broken guard blocks a worker.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(20)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(admitted, shared_state_guard).result(timeout=5)
            with shared_state_guard():
                inherited.close()
                assert not pool.submit(admitted, native_state_guard).result(timeout=5)
                aware = bool(getattr(sys.flags, "context_aware_warnings", False))
                assert pool.submit(admitted, warning_state_guard).result(timeout=5) is aware
            assert pool.submit(admitted, shared_state_guard).result(timeout=5)
    else:
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(admitted, native_state_guard).result(timeout=5)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(_concurrency.__file__).parent)],
                   check=True, timeout=30)


def _process_prediction(model, X):
    with _capture_projection(model) as record:
        result = model.predict_with_probabilities(X)
    return result, record, any(key.startswith("last_transform_") for key in vars(model))


@pytest.mark.parametrize("policy", ["spa", "cd", "mu", "rowwise"])
def test_pickle_clone_and_process_calls_do_not_carry_diagnostic_context(data, policy):
    model = fitted(data, policy)
    X, _ = data
    with _capture_projection(model) as parent:
        restored = pickle.loads(pickle.dumps(model))
        assert clone(model).get_params() == model.get_params()
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=2)(delayed(_process_prediction)(restored, X[:8]) for _ in range(2))
    assert parent["last_transform_performed"] is False
    expected = model.predict_with_probabilities(X[:8])
    for actual, record, has_model_diagnostics in results:
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        assert record["last_transform_converged"] is True
        assert not has_model_diagnostics
