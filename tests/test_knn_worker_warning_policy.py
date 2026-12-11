"""Keep requested KNN decisions or reject an unsafe warning schedule before dispatch."""
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from enum import Enum
from pathlib import Path
import subprocess
import sys
import threading
from types import MethodType
import warnings

import joblib
from joblib._parallel_backends import LokyBackend
import numpy as np
import pytest
import sklearn
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.metrics._pairwise_distances_reduction import ArgKmin
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.parallel import _FuncWrapper

import supervised_nmf
from supervised_nmf import ConcurrentOperationError, NMFClassifier
from supervised_nmf._concurrency import native_state_guard
from supervised_nmf._knn_execution import check_knn_query
from supervised_nmf._neighbors import _KNNQueryReuse
from supervised_nmf.evaluation import calibration_search, data_fingerprint, evaluate_classifier


GLOBAL_FILTERS = not getattr(sys.flags, "context_aware_warnings", False)
global_filters_only = pytest.mark.skipif(not GLOBAL_FILTERS, reason="Requires process-global warning filters")


def data():
    X = np.random.default_rng(932).uniform(.1, 1, (36, 5))
    y = np.arange(len(X)) % 2
    X[:, 0] += y
    return X, y


class FitOnlyPipeline(Pipeline):
    def fit(self, X, y=None, **params):
        self.fit_observed_ = True
        return super().fit(X, y, **params)


class InheritedProcessBackend(LokyBackend):
    pass


@contextmanager
def reject_before_workers(*, show_brute_input=False):
    initialize = joblib.Parallel._initialize_backend.__code__
    wrapper = _FuncWrapper.__call__.__code__
    dispatches, tasks, input_dtypes = [], [], []
    neighbors = KNeighborsClassifier.kneighbors.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is initialize:
            dispatches.append(type(frame.f_locals["self"]._backend).__name__)
        elif event == "call" and frame.f_code is wrapper:
            func = frame.f_locals["self"].function
            if func.__name__ in ("query", "_transposed_dist_wrapper"):
                tasks.append((func.__name__, threading.get_ident()))
        elif show_brute_input and event == "call" and frame.f_code is neighbors:
            head, rows = frame.f_locals["self"], frame.f_locals["X"]
            input_dtypes.append((str(rows.dtype), str(head._fit_X.dtype)))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="^caller KNN marker$", category=UserWarning)
        original, rules = warnings.filters, list(warnings.filters)
        previous, future = sys.getprofile(), threading.getprofile()
        try:
            threading.setprofile(observe)
            sys.setprofile(observe)
            try:
                yield
            except ConcurrentOperationError:
                pass
            else:
                pytest.fail(f"Unsafe query returned; observed dispatches={dispatches}, tasks={tasks}, "
                            f"query/train dtypes={input_dtypes}")
        finally:
            sys.setprofile(previous)
            threading.setprofile(future)
        assert not dispatches and not tasks
        assert warnings.filters is original and warnings.filters == rules
        with pytest.raises(UserWarning, match="caller KNN marker"):
            warnings.warn_explicit("caller KNN marker", UserWarning, "worker-policy", 1, registry={})


@global_filters_only
@pytest.mark.parametrize("metric", ["chebyshev", "cosine"])
def test_chunked_brute_with_worker_sensitive_decisions_requires_explicit_retry(metric):
    y = np.array([0, 1])
    if metric == "chebyshev":
        X = np.array([[0], [2**-26]], dtype=np.float32)
        Q = np.ones((1, 1), dtype=np.float32)
    else:
        X = Q = np.array([[1., 0.], [0., 0.]])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance", metric=metric).fit(X, y)
    with config_context(enable_cython_pairwise_dist=False), joblib.parallel_config(backend="threading", n_jobs=2):
        reference = {}
        for jobs in (1, 2):
            head.set_params(n_jobs=jobs)
            # Only the direct dependency control uses the unsafe native width.
            with warnings.catch_warnings():
                reference[jobs] = head.predict(Q), head.predict_proba(Q)[:, 1]
        if sklearn.__version__ == "1.9.1":
            # These are the actual two-worker outputs of the reviewed release.
            expected = ([0], [.5]) if metric == "chebyshev" else ([0, 0], [0., .5])
            np.testing.assert_array_equal(reference[2][0], expected[0])
            np.testing.assert_array_equal(reference[2][1], expected[1])
            assert not np.array_equal(reference[1][0], reference[2][0])
            assert not np.array_equal(reference[1][1], reference[2][1])
        assert head._fit_X is X
        with reject_before_workers():
            evaluate_classifier(head, Q, y[-len(Q):])
        assert head.n_jobs == 2
        head.set_params(n_jobs=1)
        report = evaluate_classifier(head, Q, y[-len(Q):])
        assert report["status"] == "valid"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], reference[1][0])
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], reference[1][1])


@global_filters_only
@pytest.mark.parametrize("explicit", [False, True])
def test_nmf_tree_public_methods_propagate_rejection_then_retry(explicit):
    X, y = data()
    model = NMFClassifier(screening="none", n_components=2, n_neighbors=3, random_state=35).fit(X, y)
    head = model.classifier_
    assert type(head) is KNeighborsClassifier and head._fit_method == "kd_tree"
    Q = X[:8] * 1.07
    coords = model.transform(Q)
    labels, proba = head.predict(coords), head.predict_proba(coords)
    score = np.mean(labels == y[:len(Q)])
    jobs = 2 if explicit else None
    head.set_params(n_jobs=jobs)
    # An explicit count outside a context also uses sklearn's preference for threads.
    context = nullcontext() if explicit else joblib.parallel_config(
        backend=np.str_("threading"), prefer=np.str_("threads"), n_jobs=2)
    with context:
        for name, args in [("predict", (Q,)), ("predict_proba", (Q,)),
                           ("predict_with_probabilities", (Q,)), ("score", (Q, y[:len(Q)]))]:
            with reject_before_workers():
                getattr(model, name)(*args)
            assert model.classifier_ is head and head.n_jobs == jobs
        head.set_params(n_jobs=1)
        np.testing.assert_array_equal(model.predict(Q), labels)
        np.testing.assert_array_equal(model.predict_proba(Q), proba)
        combined = model.predict_with_probabilities(Q)
        np.testing.assert_array_equal(combined[0], labels)
        np.testing.assert_array_equal(combined[1], proba)
        assert model.score(Q, y[:len(Q)]) == score


@global_filters_only
@pytest.mark.parametrize("case", ["inherited_pipeline", "custom_process_brute"])
def test_evaluation_and_grouped_calibration_propagate_scheduling_errors(case):
    X, y = data()
    Q = X[:8] * 1.04
    raw = case == "custom_process_brute"
    head = KNeighborsClassifier(n_neighbors=3, algorithm="brute" if raw else "kd_tree", n_jobs=2)
    model = head if raw else FitOnlyPipeline([("scale", StandardScaler()), ("knn", head)])
    model.fit(X, y)
    groups = np.repeat(np.arange(18), 2)
    first, second = np.split(np.arange(len(X)), 2)
    folds = [(first, second), (second, first)]
    backend = InheritedProcessBackend() if raw else "threading"
    with config_context(enable_cython_pairwise_dist=False), joblib.parallel_config(backend=backend, n_jobs=2):
        with reject_before_workers():
            evaluate_classifier(model, Q, y[:len(Q)])
        with reject_before_workers():
            calibration_search(model, {}, X, y, cv=2, folds=folds, groups=groups, refit=False)
        assert head.n_jobs == 2
        head.set_params(n_jobs=1)
        result = evaluate_classifier(model, Q, y[:len(Q)])
        assert result["status"] == "valid"
        np.testing.assert_array_equal(result["predictions"]["predicted_labels"], model.predict(Q))
        report = calibration_search(model, {}, X, y, cv=2, folds=folds, groups=groups, refit=False).report
        assert report["candidates"][0]["valid"] and report["selected_candidate_index"] == 0


@global_filters_only
def test_combined_callback_on_original_head_cannot_bypass_preflight():
    X, y = data()
    head = KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree", n_jobs=2).fit(X, y)
    calls = []

    def combined(Q):
        calls.append(head.n_jobs)
        return head.predict(Q), head.predict_proba(Q)

    head.predict_with_probabilities = combined
    Q = X[:8]
    with joblib.parallel_config(backend="threading", n_jobs=2):
        with reject_before_workers():
            evaluate_classifier(head, Q, y[:len(Q)])
        assert head.n_jobs == 2
        calls.clear()
        head.set_params(n_jobs=1)
        report = evaluate_classifier(head, Q, y[:len(Q)])
        assert report["status"] == "valid" and calls == [1]
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], head.predict(Q))


@global_filters_only
def test_grouped_study_fallback_propagates_rejection_and_retries():
    X, y = data()
    Q = X[:8] * 1.02
    heads = {k: KNeighborsClassifier(n_neighbors=k, algorithm="kd_tree", n_jobs=2).fit(X, y) for k in (3, 5)}
    contract = tuple((k, True, 0.5, 1) for k in heads)
    reuse = _KNNQueryReuse(heads, Q, _head_fit_input=X, _study_call_contract=contract)
    with joblib.parallel_config(backend="threading", n_jobs=2):
        with reject_before_workers():
            reuse.predict(3, probabilities=True, decision_threshold=0.5, positive_index=1)
        assert all(head.n_jobs == 2 for head in heads.values())
        for head in heads.values():
            head.set_params(n_jobs=1)
        actual, _, warnings_seen = reuse.predict(3, probabilities=True, decision_threshold=0.5, positive_index=1)
        np.testing.assert_array_equal(actual, heads[3].predict_proba(Q))
        assert not warnings_seen


def test_compiled_brute_preserves_requested_workers_and_native_decision():
    X, y = data()
    head = KNeighborsClassifier(n_neighbors=3, weights="distance", algorithm="brute", n_jobs=2).fit(X, y)
    Q = np.ascontiguousarray(X[:8] * 1.02)
    observed = []
    compute = ArgKmin.compute.__code__
    query = KNeighborsClassifier.kneighbors.__code__

    def track(frame, event, value):
        if event == "call" and frame.f_code is compute:
            observed.append("compiled")
        if event == "call" and frame.f_code is query:
            original = frame.f_locals["self"]
            observed.append((original is head, original.n_jobs))

    with config_context(enable_cython_pairwise_dist=True), joblib.parallel_config(backend="threading", n_jobs=2):
        labels, proba = head.predict(Q), head.predict_proba(Q)
        previous = sys.getprofile()
        try:
            sys.setprofile(track)
            report = evaluate_classifier(head, Q, y[:len(Q)])
        finally:
            sys.setprofile(previous)
    assert report["status"] == "valid" and (True, 2) in observed and "compiled" in observed
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], proba[:, 1])


@global_filters_only
def test_unfamiliar_backend_name_retains_explicit_serial_public_fallback():
    X, y = data()
    head = KNeighborsClassifier(n_neighbors=3, n_jobs=2).fit(X, y)
    head._fit_method = "unrecognized_backend"
    calls = []

    def selected_predict(Q):
        calls.append(head.n_jobs)
        return np.full(len(Q), head.classes_[0])

    head.predict = selected_predict
    Q = X[:8]
    reuse = _KNNQueryReuse({3: head}, Q)
    with reject_before_workers():
        reuse.predict(3)
    assert calls == []
    head.set_params(n_jobs=1)
    labels, record, caught = reuse.predict(3)
    assert calls == [1] and record["reason"] == "unknown_neighbor_backend" and not caught
    np.testing.assert_array_equal(labels, np.full(len(Q), head.classes_[0]))


def _isolated_process_tree():
    X, y = data()
    Q = X[:8] * 1.03
    head = KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree", n_jobs=1).fit(X, y)
    head.set_params(n_jobs=2)
    pools, submitted = [], []
    initialize = joblib.Parallel._initialize_backend.__code__
    submit = LokyBackend.submit.__code__

    def track(frame, event, value):
        if event == "return" and frame.f_code is initialize:
            pools.append((type(frame.f_locals["self"]._backend), value))
        elif event == "call" and frame.f_code is submit:
            submitted.append(1)

    with joblib.parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        labels, proba = head.predict(Q), head.predict_proba(Q)
        previous = sys.getprofile()
        try:
            sys.setprofile(track)
            report = evaluate_classifier(head, Q, y[:len(Q)])
        finally:
            sys.setprofile(previous)
    assert report["status"] == "valid" and head.n_jobs == 2
    assert pools and set(pools) == {(LokyBackend, 2)} and len(submitted) >= 2
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], proba[:, 1])


def test_two_process_tree_preserves_joblib_dispatch_and_labels():
    # Pickling sklearn workers populates a class-level pickle cache. Isolate that
    # genuine dependency mutation from tests that examine native class identities.
    script = "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2])['_isolated_process_tree']()"
    src = Path(supervised_nmf.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(src), str(Path(__file__).resolve())],
                   check=True, timeout=90)


class Algorithm(str, Enum):
    KD_TREE = "kd_tree"


class SlottedCount(KNeighborsClassifier):
    __slots__ = ("n_jobs",)


class InheritedSlottedCount(SlottedCount):
    pass


class PropertyCount(KNeighborsClassifier):
    @property
    def n_jobs(self):
        self.count_reads = getattr(self, "count_reads", 0) + 1
        return self._job_count

    @n_jobs.setter
    def n_jobs(self, value):
        self._job_count = value


class PropertyMethod(KNeighborsClassifier):
    @property
    def _fit_method(self):
        self.method_reads = getattr(self, "method_reads", 0) + 1
        return self._stored_fit_method

    @_fit_method.setter
    def _fit_method(self, value):
        self._stored_fit_method = value


Step = namedtuple("Step", ["name", "estimator"])


class NamedStepAfterFit(Pipeline):
    def fit(self, X, y=None, **params):
        super().fit(X, y, **params)
        # The constructor remains an ordinary, reusable search configuration.
        # Each fitted fold exposes the named step through its inherited predict.
        self.steps[-1] = Step(*self.steps[-1])
        return self


class MaskedPipelineDictionary(Pipeline):
    steps = [("default", "passthrough")]

    @property
    def __dict__(self):
        return super().__dict__


@global_filters_only
@pytest.mark.parametrize("operation", ["evaluate", "calibrate"])
def test_class_default_cannot_hide_the_fitted_pipeline_head(operation):
    X, y = data()
    head = KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree", n_jobs=2)
    model = MaskedPipelineDictionary([("knn", head)]).fit(X, y)
    assert model.steps[-1][1] is head and type(model).steps[-1][1] == "passthrough"
    with joblib.parallel_config(backend="threading", n_jobs=2):
        with reject_before_workers():
            if operation == "evaluate":
                evaluate_classifier(model, X[:8], y[:8])
            else:
                calibration_search(model, {}, X, y, cv=2, refit=False)


@pytest.mark.parametrize("hints", [{"prefer": "invalid"}, {"prefer": "processes", "require": "sharedmem"}])
def test_invalid_joblib_hints_preserve_native_error(hints):
    X, y = data()
    head = KNeighborsClassifier(algorithm="kd_tree", n_jobs=2).fit(X, y)
    with joblib.parallel_config(**hints):
        with pytest.raises(ValueError) as native:
            head.predict(X[:8])
        report = evaluate_classifier(head, X[:8], y[:8])
    assert report["status"] == "failed" and report["error_type"] == "ValueError"
    assert report["error"] == str(native.value)


def check_serial_evaluation(estimator, Q, y):
    expected_labels, expected_proba = estimator.predict(Q), estimator.predict_proba(Q)
    report = evaluate_classifier(estimator, Q, y)
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_proba[:, 1])


@global_filters_only
@pytest.mark.parametrize("algorithm", [np.str_("kd_tree"), np.str_("brute"), Algorithm.KD_TREE])
def test_fitted_algorithm_representation(algorithm):
    X, y = data()
    Q = X[:8] * 1.03
    estimator = KNeighborsClassifier(n_neighbors=3, algorithm=algorithm, n_jobs=2).fit(X, y)
    assert estimator._fit_method is algorithm
    with joblib.parallel_config(backend="threading", n_jobs=1), config_context(enable_cython_pairwise_dist=False):
        with reject_before_workers():
            evaluate_classifier(estimator, Q, y[:len(Q)])
        assert estimator.n_jobs == 2 and estimator._fit_method is algorithm
        estimator.set_params(n_jobs=1)
        check_serial_evaluation(estimator, Q, y[:len(Q)])


@global_filters_only
@pytest.mark.parametrize("operation", ["calibration", "nested_evaluation"])
def test_pipeline_step_representation(operation):
    X, y = data()
    Q = X[:8] * 1.03
    head = KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree", n_jobs=2)
    if operation == "nested_evaluation":
        inner = Pipeline([Step("knn", head)])
        estimator = Pipeline([("scale", StandardScaler()), ("model", inner)]).fit(X, y)
        assert isinstance(inner.steps[-1], Step)
    else:
        estimator = NamedStepAfterFit([("knn", head)])
    with joblib.parallel_config(backend="threading", n_jobs=1):
        with reject_before_workers():
            if operation == "nested_evaluation":
                evaluate_classifier(estimator, Q, y[:len(Q)])
            else:
                calibration_search(estimator, {}, X, y, cv=2, refit=False)
        assert head.n_jobs == 2
        head.set_params(n_jobs=1)
        if operation == "nested_evaluation":
            check_serial_evaluation(estimator, Q, y[:len(Q)])
        else:
            report = calibration_search(estimator, {}, X, y, cv=2, refit=False).report
            assert report["candidates"][0]["valid"] and report["selected_candidate_index"] == 0


@global_filters_only
@pytest.mark.parametrize("head_class", [InheritedSlottedCount, PropertyCount])
def test_fitted_job_count_representation(head_class):
    X, y = data()
    Q = X[:8] * 1.03
    estimator = head_class(n_neighbors=3, algorithm="kd_tree", n_jobs=2).fit(X, y)
    assert "n_jobs" not in vars(estimator) and estimator.n_jobs == 2
    with joblib.parallel_config(backend="threading", n_jobs=1):
        with reject_before_workers():
            evaluate_classifier(estimator, Q, y[:len(Q)])
        assert estimator.n_jobs == 2
        estimator.set_params(n_jobs=1)
        try:
            check_serial_evaluation(estimator, Q, y[:len(Q)])
        except ConcurrentOperationError:
            # An arbitrary Python getter is opaque. Declining this layout is
            # supported even when the getter independently reports one here.
            if head_class is not PropertyCount:
                raise


@global_filters_only
@pytest.mark.parametrize("head_class", [PropertyCount, PropertyMethod])
def test_opaque_descriptor_representation_is_not_inferred_by_calling_it(head_class):
    X, y = data()
    Q = X[:8]
    estimator = head_class(n_neighbors=3, algorithm="kd_tree", n_jobs=2).fit(X, y)
    reads = "count_reads" if head_class is PropertyCount else "method_reads"
    with joblib.parallel_config(backend="threading", n_jobs=1):
        with reject_before_workers():
            evaluate_classifier(estimator, Q, y[:len(Q)])
        # Measure only the preflight itself, separately from legitimate native
        # estimator operations that can also consult the property.
        for count in (2, 1):
            estimator.set_params(n_jobs=count)
            before = vars(estimator).get(reads, 0)
            if head_class is PropertyCount or count == 2:
                with reject_before_workers():
                    check_knn_query(estimator, Q)
            else:
                try:
                    check_knn_query(estimator, Q)
                except ConcurrentOperationError:
                    pass
            assert vars(estimator).get(reads, 0) == before


class NativeDictionaryAliasKNN(KNeighborsClassifier):
    # Re-export the inherited, functional native descriptor on a different class.
    __dict__ = next(vars(base)["__dict__"] for base in KNeighborsClassifier.__mro__
                    if "__dict__" in vars(base))


class InheritedDictionaryAliasKNN(NativeDictionaryAliasKNN):
    pass


class MaskedDictionaryMixin:
    @property
    def __dict__(self):
        raise AssertionError("A masked mixin descriptor must never be called")


class LowerPriorityDictionaryKNN(KNeighborsClassifier, MaskedDictionaryMixin):
    pass


@global_filters_only
@pytest.mark.parametrize("head_type", [InheritedDictionaryAliasKNN, LowerPriorityDictionaryKNN])
@pytest.mark.parametrize("operation", ["evaluation", "calibration"])
def test_effective_dictionary_knn_query(head_type, operation):
    X, y = data()
    head = head_type(algorithm="kd_tree", n_neighbors=3, n_jobs=2).fit(X, y)
    assert vars(head)["_fit_method"] == head._fit_method == "kd_tree"
    assert vars(head)["n_jobs"] == head.n_jobs == 2
    assert head.predict.__func__ is KNeighborsClassifier.predict
    with joblib.parallel_config(backend="threading", n_jobs=1):
        with reject_before_workers():
            if operation == "evaluation":
                evaluate_classifier(head, X[:8], y[:8])
            else:
                calibration_search(head, {}, X, y, cv=2, refit=False)


@global_filters_only
@pytest.mark.parametrize("combined", [False, True], ids=["direct", "with_labels"])
def test_nmf_margin_callback_rejects_before_tree_workers_and_retries(combined):
    X, y = data()
    # Identical rows with opposite labels give an exact weighted probability
    # of .5. The strict threshold must choose the negative class for this row.
    X[1] = X[0]
    Q = X[[0, 7, 8]]
    model = NMFClassifier(screening="none", n_components=2, n_neighbors=2, weights="distance",
                          decision_threshold=.5, random_state=35).fit(X, y)
    head = model.classifier_
    assert type(head) is KNeighborsClassifier and head._fit_method == "kd_tree"
    coords = model.transform(Q)
    head.set_params(n_jobs=1)
    probability = head.predict_proba(coords)[:, model.positive_class_index_]
    assert probability[0] == .5
    labels = model.classes_[(probability > .5).astype(int)]
    expected_margin = coords[:, 0] - coords[:, 1] if combined else probability - .5
    warn_on_retry = False

    def margin(rows):
        if warn_on_retry:
            warnings.warn("KNN margin callback", UserWarning)
        if combined:
            # The package itself calls stock probabilities after this cheap callback.
            return rows[:, 0] - rows[:, 1]
        return head.predict_proba(rows)[:, model.positive_class_index_] - .5

    head.decision_function = margin
    operation = model.predict_with_decision_function if combined else model.decision_function
    with joblib.parallel_config(backend="threading", n_jobs=2):
        head.set_params(n_jobs=2)
        with reject_before_workers():
            operation(Q)
        assert model.classifier_ is head and head.n_jobs == 2
        head.set_params(n_jobs=1)
        warn_on_retry = True
        with pytest.warns(UserWarning, match="^KNN margin callback$") as caught:
            actual = operation(Q)
        assert len(caught) == 1
        if combined:
            np.testing.assert_array_equal(actual[0], labels)
            actual = actual[1]
        np.testing.assert_array_equal(actual, expected_margin)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="^KNN margin callback$", category=UserWarning)
            with pytest.raises(UserWarning, match="KNN margin callback"):
                operation(Q)


@global_filters_only
def test_opaque_pipeline_diagnostic_does_not_prescribe_a_knn_worker_setting():
    class OpaquePipeline(Pipeline):
        def __getattribute__(self, name):
            return super().__getattribute__(name)

    X, y = data()
    estimator = OpaquePipeline([("logistic", LogisticRegression())]).fit(X, y)
    assert isinstance(estimator.steps[-1][1], LogisticRegression)
    with pytest.raises(ConcurrentOperationError) as caught:
        evaluate_classifier(estimator, X[:8], y[:8])
    message = str(caught.value).lower()
    assert "pipeline" in message and "inspect" in message and "n_jobs" not in message


def test_nmf_nested_brute_query_owns_native_guard():
    X, y = data()
    model = NMFClassifier(screening="none", n_components=2, n_neighbors=3,
                          weights="distance", random_state=35).fit(X, y)
    head = KNeighborsClassifier(algorithm="brute", n_neighbors=3, weights="distance", n_jobs=1)
    head.fit(model.training_coordinates_, y)
    inner = Pipeline([("knn", head)])
    model.classifier_ = Pipeline([("identity", "passthrough"), ("inner", inner)])
    Q = X[:8] * 1.03
    expected = head.predict(model.transform(Q))
    observations = []
    query_code = KNeighborsClassifier.kneighbors.__code__

    def native_is_owned():
        try:
            with native_state_guard():
                return False
        except ConcurrentOperationError:
            return True

    with ThreadPoolExecutor(max_workers=1) as contender:
        assert contender.submit(native_is_owned).result(timeout=5) is False

        def observe(frame, event, arg):
            if event == "call" and frame.f_code is query_code and frame.f_locals["self"] is head:
                observations.append(contender.submit(native_is_owned).result(timeout=5))

        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            actual = model.predict(Q)
        finally:
            sys.setprofile(previous)
        assert contender.submit(native_is_owned).result(timeout=5) is False
    np.testing.assert_array_equal(actual, expected)
    assert observations and all(observations)


@global_filters_only
@pytest.mark.parametrize("entry", ["combined", "pipeline_predict"])
def test_mixed_dtype_brute_delegation(entry):
    X, y = data()
    Q = X[:8] * 1.03
    head = KNeighborsClassifier(algorithm="brute", weights="distance", n_neighbors=3, n_jobs=2).fit(X, y)
    if entry == "combined":
        estimator = head

        def combined(rows):
            converted = rows.astype(np.float32)
            return head.predict(converted), head.predict_proba(converted)

        head.predict_with_probabilities = combined
    else:
        estimator = Pipeline([("knn", head)])
        native_predict = estimator.predict
        estimator.predict = lambda rows: native_predict(rows.astype(np.float32))

    with config_context(enable_cython_pairwise_dist=True), joblib.parallel_config(backend="threading", n_jobs=2):
        assert ArgKmin.is_usable_for(Q, head._fit_X, head.effective_metric_)
        assert not ArgKmin.is_usable_for(Q.astype(np.float32), head._fit_X, head.effective_metric_)
        with reject_before_workers(show_brute_input=True):
            evaluate_classifier(estimator, Q, y[:len(Q)])
        assert head.n_jobs == 2
        head.set_params(n_jobs=1)
        expected_labels = head.predict(Q.astype(np.float32))
        # Only the combined callback casts the probability query. The pipeline
        # overrides predict alone, so its separate predict_proba sees float64.
        probability_input = Q.astype(np.float32) if entry == "combined" else Q
        expected_probability = head.predict_proba(probability_input)[:, 1]
        report = evaluate_classifier(estimator, Q, y[:len(Q)])
        assert report["status"] == "valid"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_probability)


@global_filters_only
def test_mixed_dtype_brute_nmf_margin():
    X, y = data()
    Q = X[:8] * 1.03
    # Auto KNN selects brute when k is at least half the number of fitted rows.
    model = NMFClassifier(screening="none", n_components=2, n_neighbors=len(X) // 2,
                          weights="distance", random_state=35).fit(X, y)
    head = model.classifier_
    assert type(head) is KNeighborsClassifier and head._fit_method == "brute"
    coordinates = model.transform(Q)

    def margin(rows):
        return head.predict_proba(rows.astype(np.float32))[:, 1] - .5

    head.decision_function = margin
    head.set_params(n_jobs=2)
    with config_context(enable_cython_pairwise_dist=True), joblib.parallel_config(backend="threading", n_jobs=2):
        assert ArgKmin.is_usable_for(coordinates, head._fit_X, head.effective_metric_)
        assert not ArgKmin.is_usable_for(coordinates.astype(np.float32), head._fit_X, head.effective_metric_)
        with reject_before_workers(show_brute_input=True):
            model.decision_function(Q)
        assert head.n_jobs == 2
        head.set_params(n_jobs=1)
        expected = head.predict_proba(coordinates.astype(np.float32))[:, 1] - .5
        np.testing.assert_array_equal(model.decision_function(Q), expected)


@pytest.mark.parametrize("route", ["direct", "passthrough", "stored_projection", "identity",
                                   "equal_copy", "inplace_change"])
@pytest.mark.parametrize("strict", [False, True])
def test_stock_cosine_knn_preserves_self_distances(route, strict):
    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1).fit(train, y)
    assert head._fit_X is train
    estimator, query = head, train
    if route == "passthrough":
        estimator = Pipeline([("identity", "passthrough"), ("knn", head)])
    elif route != "direct":
        def change_second_row(rows):
            rows[1] = rows[0]
            return rows

        functions = {"stored_projection": lambda rows: train, "identity": None,
                     "equal_copy": np.copy, "inplace_change": change_second_row}
        transform = FunctionTransformer(functions[route]).fit(train)
        estimator = Pipeline([("project", transform), ("knn", head)])
        if route == "stored_projection":
            query = train + 2.
    original = query.copy()
    with config_context(enable_cython_pairwise_dist=False), np.errstate(over="raise" if strict else "warn"):
        expected_labels = estimator.predict(query.copy() if route == "inplace_change" else query)
        expected_scores = estimator.predict_proba(query.copy() if route == "inplace_change" else query)[:, 1]
        second_score = {"equal_copy": .5, "inplace_change": 0.}.get(route, 1.)
        np.testing.assert_array_equal(expected_scores, [0., second_score])
        report = evaluate_classifier(estimator, query, y)
    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    np.testing.assert_array_equal(query, original)


class InheritedKNN(KNeighborsClassifier):
    pass


class FitOnlyKNN(InheritedKNN):
    def fit(self, X, y):
        return super().fit(X, y)


@pytest.mark.parametrize("head_type", [InheritedKNN, FitOnlyKNN])
@pytest.mark.parametrize("route", ["direct", "identity", "stored_projection"])
def test_inherited_cosine_knn_preserves_native_zero_row_vote(head_type, route, monkeypatch):
    from scipy import stats
    if sklearn.__version__ == "1.10.0":
        monkeypatch.setattr(stats, "mode", lambda *a, **kw: pytest.fail("unused uniform vote"))
    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    head = head_type(n_neighbors=2, algorithm="brute", weights="distance",
                     metric="cosine", n_jobs=1).fit(train, y)
    estimator, query = head, train
    if route != "direct":
        transform = FunctionTransformer()
        if route == "stored_projection":
            transform.func = lambda rows: train
            query = train + 2.
        estimator = Pipeline([("project", transform.fit(train)), ("knn", head)])
    with config_context(enable_cython_pairwise_dist=False):
        labels = estimator.predict(query)
        scores = estimator.predict_proba(query)[:, 1]
        report = evaluate_classifier(estimator, query, y)

    assert report["status"] == "valid", report
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(scores, [0., 1.])
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)


def test_knn_predict_override_cannot_overwrite_retained_training_projection():
    train = np.array([[1., 0.], [0., 0.]])
    original = train.copy()
    y = np.array([0, 1])
    calls = []

    class MutatingKNN(FitOnlyKNN):
        def predict(self, X):
            calls.append(np.shares_memory(X, train))
            X[...] = -2.
            return np.ones(len(X), dtype=int)

    head = MutatingKNN(n_neighbors=2, algorithm="brute", weights="distance",
                       metric="cosine", n_jobs=1).fit(train, y)
    query = train + 2.
    estimator = Pipeline([("project", FunctionTransformer(lambda rows: train).fit(query)), ("knn", head)])
    with config_context(enable_cython_pairwise_dist=False):
        scores = head.predict_proba(original.copy())[:, 1]
        report = evaluate_classifier(estimator, query, y)

    assert report["status"] == "valid", report
    assert calls == [False]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], [1, 1])
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)
    np.testing.assert_array_equal(train, original)


@global_filters_only
def test_strided_stock_knn_query_preserves_worker_guard():
    train, y = data()
    head = KNeighborsClassifier(algorithm="brute", n_neighbors=3, n_jobs=2).fit(train, y)
    query = train[::2]
    with config_context(enable_cython_pairwise_dist=True):
        assert not ArgKmin.is_usable_for(query, train, head.effective_metric_)
        assert ArgKmin.is_usable_for(query.copy(), train, head.effective_metric_)
        identity = FunctionTransformer().fit(train)
        for estimator in (head, Pipeline([("knn", head)]), Pipeline([("identity", identity), ("knn", head)])):
            with reject_before_workers():
                evaluate_classifier(estimator, query, y[::2])


@pytest.mark.parametrize("weights", ["distance", lambda distances: (distances == 0).astype(float) + .1],
                         ids=["distance", "callable"])
def test_stock_cosine_training_query_with_empty_metric_params(weights):
    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", metric="cosine",
                                metric_params={}, weights=weights, n_jobs=1).fit(train, y)
    with config_context(enable_cython_pairwise_dist=False):
        labels = head.predict(train)
        probabilities = head.predict_proba(train)[:, 1]
        assert probabilities[1] > .5
        report = evaluate_classifier(head, train, y)
    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities)


def test_stock_knn_recognizes_training_query_returned_through_intermediate_container():
    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", metric="cosine",
                                weights="distance", n_jobs=1).fit(train, y)
    model = Pipeline([("wrap", FunctionTransformer(lambda rows: (rows,)).fit(train)),
                      ("unwrap", FunctionTransformer(lambda wrapped: wrapped[0]).fit((train,))),
                      ("knn", head)])
    with config_context(enable_cython_pairwise_dist=False):
        scores = model.predict_proba(train)[:, 1]
        np.testing.assert_array_equal(scores, [0., 1.])
        report = evaluate_classifier(model, train, y)
    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)


@pytest.mark.parametrize("hook", ["combined", "class_probability", "callable_metric"])
def test_custom_knn_callbacks_receive_private_training_query(hook, monkeypatch):
    train = np.array([[1., 0.], [0., 0.]])
    original = train.copy()
    y = np.array([0, 1])
    seen = []

    def metric(query_row, training_row):
        seen.append(np.shares_memory(query_row, train))
        distance = float(np.linalg.norm(query_row - training_row))
        query_row[...] = 17.
        return distance

    def probability(rows):
        seen.append(np.shares_memory(rows, train))
        rows[...] = 17.
        return np.tile([.25, .75], (len(rows), 1))

    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance", n_jobs=1,
                                metric=metric if hook == "callable_metric" else "cosine").fit(train, y)
    estimator = head
    if hook == "combined":
        head.predict_with_probabilities = lambda rows: (y.copy(), probability(rows))
    elif hook == "class_probability":
        monkeypatch.setattr(KNeighborsClassifier, "predict_proba", lambda self, rows: probability(rows))
        estimator = Pipeline([("knn", head)])
    with config_context(enable_cython_pairwise_dist=False):
        if hook == "class_probability":
            label_query = train if sklearn.__version__ in ("1.9.0", "1.9.1", "1.10.0") else original.copy()
            expected_labels = head.predict(label_query)
        report = evaluate_classifier(estimator, train, y)
    assert report["status"] == "valid", report
    assert seen and not any(seen)
    np.testing.assert_array_equal(train, original)
    assert report["data_sha256"] == data_fingerprint(original, y)
    if hook == "class_probability":
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], [.75, .75])


@pytest.mark.parametrize("route", ["direct", "identity", "nested", "nmf"])
@pytest.mark.parametrize("method", ["predict", "predict_proba"])
@pytest.mark.parametrize("binding", ["instance", "class"])
@pytest.mark.parametrize(("weights", "metric"), [
    ("distance", "cosine"),
    (np.str_("distance"), "cosine"),
    ("distance", np.str_("cosine")),
    (np.str_("distance"), np.str_("cosine")),
], ids=["python", "numpy-weights", "numpy-metric", "numpy-both"])
def test_one_rebound_cosine_method_keeps_the_stock_fitted_query(route, method, binding, weights, metric, monkeypatch):
    from tests.test_weighted_knn_consistency import wrapper

    train = np.array([[1., 0.], [0., 0.]])
    original = train.copy()
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights=weights,
                                metric=metric, n_jobs=1).fit(train, y)
    estimator = head
    if route in ("identity", "nested"):
        estimator = Pipeline([("identity", FunctionTransformer().fit(train)), ("knn", head)])
        if route == "nested":
            estimator = Pipeline([("inner", estimator)])
    elif route == "nmf":
        estimator = wrapper(head)
        estimator.transform = lambda rows: train

    calls = []

    def replacement(self, rows):
        calls.append(np.shares_memory(rows, train))
        rows.fill(17.)
        if method == "predict":
            return np.ones(len(rows), dtype=int)
        return np.tile([.25, .75], (len(rows), 1))

    with config_context(enable_cython_pairwise_dist=False):
        stock_query = train.copy()
        if sklearn.__version__ in ("1.9.0", "1.9.1", "1.10.0"):
            from sklearn.neighbors import _classification
            from scipy import stats
            if hasattr(_classification, "_mode"):
                monkeypatch.setattr(_classification, "_mode", lambda *a, **kw: pytest.fail("unused uniform vote"))
            else:
                monkeypatch.setattr(stats, "mode", lambda *a, **kw: pytest.fail("unused uniform vote"))
            assert head.predict(train)[1] == 1 and head.predict(stock_query)[1] == 0
            assert head.predict_proba(train)[1, 1] == 1. and head.predict_proba(stock_query)[1, 1] == .5
            stock_query = train
        labels = np.ones_like(y) if method == "predict" else head.predict(stock_query)
        scores = [.75, .75] if method == "predict_proba" else head.predict_proba(stock_query)[:, 1]
        if binding == "class":
            monkeypatch.setattr(KNeighborsClassifier, method, replacement)
        else:
            monkeypatch.setattr(head, method, MethodType(replacement, head))
        report = evaluate_classifier(estimator, train, y)

    assert report["status"] == "valid", report
    assert calls == [False]
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)


@pytest.mark.parametrize(("version", "weights", "replacement", "method"), [
    ("1.9.1", "uniform", "predict_proba", "predict"),
    ("1.9.1", np.str_("uniform"), "predict_proba", "predict"),
    ("1.9.1", "distance", "kneighbors", "predict"),
    ("1.9.1", "distance", "kneighbors", "predict_proba"),
    ("unreviewed", "distance", "predict_proba", "predict"),
    ("unreviewed", "distance", "predict", "predict_proba"),
    ("1.9.1", np.str_("distance"), "kneighbors", "predict"),
    ("unreviewed", np.str_("distance"), "predict", "predict_proba"),
])
def test_cosine_borrowing_requires_a_verified_method_path(version, weights, replacement, method, monkeypatch):
    from supervised_nmf import _neighbors

    train = np.array([[1., 0.], [0., 0.]])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights=weights,
                                metric="cosine", n_jobs=1).fit(train, [0, 1])
    monkeypatch.setattr(_neighbors, "_SKLEARN_VERSION", version)
    monkeypatch.setattr(head, replacement, lambda rows: pytest.fail("query qualification called a replacement"))
    assert not _neighbors._knn_needs_original(head, train, method)


@pytest.mark.parametrize("field", ["weights", "metric", "effective_metric_"])
def test_cosine_borrowing_declines_custom_string_options(field, monkeypatch):
    from supervised_nmf import _neighbors

    class CustomString(str):
        def __eq__(self, other):
            pytest.fail("query qualification compared a custom string")

    train = np.array([[1., 0.], [0., 0.]])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1).fit(train, [0, 1])
    monkeypatch.setattr(_neighbors, "_SKLEARN_VERSION", "1.9.1")
    monkeypatch.setattr(head, field, CustomString(getattr(head, field)))
    monkeypatch.setattr(head, "predict_proba", lambda rows: pytest.fail("qualification invoked a replacement"))
    assert not _neighbors._knn_needs_original(head, train, "predict")


def test_cosine_query_is_private_if_custom_predict_replaces_scoring_method(monkeypatch):
    from tests.test_weighted_knn_consistency import wrapper

    train = np.array([[1., 0.], [0., 0.]])
    original = train.copy()
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1).fit(train, y)
    model = wrapper(head)
    model.transform = lambda rows: train
    calls = []

    def score(rows):
        calls.append(np.shares_memory(rows, train))
        rows.fill(19.)
        return np.tile([.25, .75], (len(rows), 1))

    def predict(rows):
        calls.append(np.shares_memory(rows, train))
        rows.fill(17.)
        monkeypatch.setattr(head, "predict_proba", score)
        return y.copy()

    monkeypatch.setattr(head, "predict", predict)
    labels, probabilities = model.predict_with_probabilities(train)
    assert calls == [False, False]
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(labels, y)
    np.testing.assert_array_equal(probabilities[:, 1], [.75, .75])


@pytest.mark.parametrize("route", ["direct", "pipeline", "nmf", "nmf_threshold"])
@pytest.mark.parametrize("method", ["predict", "predict_proba", "kneighbors"])
@pytest.mark.parametrize("binding", ["class", "instance"])
def test_rebound_knn_preserves_native_labels_scores_and_inputs(binding, method, route, monkeypatch):
    train = np.array([[0.], [1.], [9.], [10.]])
    original = train.copy()
    y = np.array([0, 0, 1, 1])
    calls = []

    def replacement(self, rows, *args, **kwargs):
        calls.append((np.shares_memory(rows, train), rows.copy()))
        rows.fill(17.)
        if method == "predict":
            return np.ones(len(rows), dtype=int)
        if method == "predict_proba":
            return np.tile([.25, .75], (len(rows), 1))
        # Two public calls deliberately select different neighbors.
        index = 0 if len(calls) == 1 else len(train) - 1
        return np.ones((len(rows), 1)), np.full((len(rows), 1), index)

    if route.startswith("nmf"):
        estimator = NMFClassifier(screening="none", n_components=1, n_neighbors=1, weights="distance",
                                  decision_threshold=.8 if route == "nmf_threshold" else None).fit(train, y)
        head = estimator.classifier_
        estimator.transform = lambda rows: train
    else:
        head = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree", weights="distance", n_jobs=1).fit(train, y)
        estimator = head
        if route == "pipeline":
            transform = FunctionTransformer(lambda rows: train).fit(train)
            estimator = Pipeline([("projection", transform), ("knn", head)])
    if binding == "class":
        monkeypatch.setattr(KNeighborsClassifier, method, replacement)
    else:
        monkeypatch.setattr(head, method, MethodType(replacement, head))

    if route == "nmf_threshold":
        expected_scores = head.predict_proba(original.copy())[:, 1]
        expected_labels = (expected_scores > .8).astype(int)
    else:
        expected_labels = head.predict(original.copy())
        expected_scores = head.predict_proba(original.copy())[:, 1]
    expected_calls = len(calls)
    calls.clear()
    report = evaluate_classifier(estimator, train, y)
    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    assert len(calls) == expected_calls
    for borrowed, values in calls:
        assert not borrowed
        np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(train, original)
    assert report["data_sha256"] == data_fingerprint(original, y)


@pytest.mark.parametrize("binding", ["class", "instance"])
def test_nmf_threshold_ignores_unused_predict_override_on_fitted_cosine_query(binding, monkeypatch):
    from tests.test_weighted_knn_consistency import wrapper

    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1).fit(train, y)
    model = wrapper(head, threshold=.75)
    model.transform = lambda rows: train

    def unused(*args):
        pytest.fail("fitted threshold called predict")

    monkeypatch.setattr(KNeighborsClassifier if binding == "class" else head, "predict", unused)
    with config_context(enable_cython_pairwise_dist=False):
        expected = head.predict_proba(train)[:, 1]
        assert expected[1] > .75 and head.predict_proba(train.copy())[1, 1] <= .75
        labels, probabilities = model.predict_with_probabilities(train)
    np.testing.assert_array_equal(probabilities[:, 1], expected)
    np.testing.assert_array_equal(labels, expected > .75)


def test_nmf_rebound_prediction_accepts_uncopyable_numeric_projection(monkeypatch):
    from tests.test_evaluation_input_isolation import LockedCoordinates
    from tests.test_weighted_knn_consistency import wrapper

    train = np.arange(6., dtype=float)[:, None]
    y = np.array([0, 0, 0, 1, 1, 1])
    head = KNeighborsClassifier(n_neighbors=1, weights="distance", n_jobs=1).fit(train, y)
    model = wrapper(head)
    projection = LockedCoordinates(train.copy())
    model.transform = lambda rows: projection

    def predict(rows):
        rows.fill(17.)
        return np.ones(len(rows), dtype=int)

    monkeypatch.setattr(head, "predict", predict)
    labels, scores = model.predict_with_probabilities(train)
    np.testing.assert_array_equal(labels, np.ones_like(y))
    np.testing.assert_array_equal(scores, head.predict_proba(train.copy()))
    np.testing.assert_array_equal(projection.values, train)


@pytest.mark.parametrize("lookup", ["__getattribute__", "__getattr__"])
def test_dynamic_knn_lookup_declines_reuse_and_fitted_query_before_binding(lookup, monkeypatch):
    from supervised_nmf._neighbors import _knn_needs_original
    from supervised_nmf.evaluation import _evaluation_knn_can_reuse

    train = np.array([[1., 0.], [0., 0.]])
    head = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1).fit(train, [0, 1])

    def dynamic(self, name):
        pytest.fail(f"qualification invoked dynamic lookup for {name}")

    monkeypatch.setattr(KNeighborsClassifier, lookup, dynamic, raising=False)
    assert not _evaluation_knn_can_reuse(head, train)
    assert not _knn_needs_original(head, train)


def test_knn_prediction_method_restored_after_preimport_class_override():
    script = """
from functools import wraps
import sys
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0, sys.argv[1])
head = KNeighborsClassifier()
original = KNeighborsClassifier.predict_proba
@wraps(original)
def replacement(self, rows):
    raise AssertionError("unexpected call during qualification")
KNeighborsClassifier.predict_proba = replacement
from supervised_nmf._neighbors import _native_knn_prediction_methods
assert not _native_knn_prediction_methods(head)
KNeighborsClassifier.predict_proba = original
assert _native_knn_prediction_methods(head)
KNeighborsClassifier.predict_proba = replacement
assert not _native_knn_prediction_methods(head)
KNeighborsClassifier.predict_proba = original
assert _native_knn_prediction_methods(head)
"""
    src = Path(supervised_nmf.__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(src)], check=True)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("prefix", ["none", "passthrough", "function"])
def test_nested_transparent_pipelines_preserve_public_cosine_predictions(prefix, strict):
    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    model = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                 metric="cosine", n_jobs=1)
    for _ in range(3):
        stages = []
        if prefix == "passthrough":
            stages = [("skip", None), ("pass", "passthrough")]
        elif prefix == "function":
            stages = [("identity", FunctionTransformer().set_output(transform="default"))]
        model = Pipeline([*stages, ("model", model)])
    model.fit(train, y)
    with config_context(enable_cython_pairwise_dist=False), np.errstate(over="raise" if strict else "warn"):
        labels = model.predict(train)
        scores = model.predict_proba(train)[:, 1]
        report = evaluate_classifier(model, train, y)

    assert report["status"] == "valid", report
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    np.testing.assert_array_equal(scores, [0., 1.])
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)


@pytest.mark.parametrize("hook", ["transform_function", "transform_method", "pipeline_method"])
def test_nested_pipeline_custom_operations_keep_private_inputs_and_public_order(hook, monkeypatch):
    train = np.array([[1., 0.], [0., 0.]])
    original = train.copy()
    y = np.array([0, 1])
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1)
    transform = FunctionTransformer()
    inner = Pipeline([("identity", transform), ("knn", head)])
    model = Pipeline([("inner", inner)]).fit(train, y)
    calls = []

    def change(rows, name):
        calls.append((name, np.shares_memory(rows, train), rows.copy()))
        rows[0] = [0., 1.]
        return rows

    if hook == "pipeline_method":
        predict, probability = inner.predict, inner.predict_proba
        monkeypatch.setattr(inner, "predict", lambda rows: predict(change(rows, "labels")))
        monkeypatch.setattr(inner, "predict_proba", lambda rows: probability(change(rows, "scores")))
    elif hook == "transform_method":
        monkeypatch.setattr(FunctionTransformer, "transform", lambda self, rows: change(rows, "transform"))
    else:
        transform.func = lambda rows: change(rows, "transform")

    with config_context(enable_cython_pairwise_dist=False):
        labels = model.predict(train.copy())
        scores = model.predict_proba(train.copy())[:, 1]
        calls.clear()
        report = evaluate_classifier(model, train, y)

    assert report["status"] == "valid", report
    assert [name for name, _, _ in calls] == (["labels", "scores"] if hook == "pipeline_method"
                                               else ["transform", "transform"])
    for _, borrowed, before in calls:
        assert not borrowed
        np.testing.assert_array_equal(before, original)
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)


def test_nested_pipeline_identity_guard_declines_changed_output_and_cycles():
    from supervised_nmf.evaluation import _public_query_needs_original

    train = np.array([[1., 0.], [0., 0.]])
    y = np.array([0, 1])
    transform = FunctionTransformer()
    head = KNeighborsClassifier(n_neighbors=2, algorithm="brute", weights="distance",
                                metric="cosine", n_jobs=1)
    model = Pipeline([("identity", transform), ("model", Pipeline([("knn", head)]))]).fit(train, y)
    assert _public_query_needs_original(model, train)
    with config_context(transform_output="pandas"):
        assert not _public_query_needs_original(model, train)
    with config_context(enable_metadata_routing=True):
        assert not _public_query_needs_original(model, train)
    transform.set_output(transform="pandas")
    assert not _public_query_needs_original(model, train)
    transform.set_output(transform="default")
    model.steps[-1] = ("cycle", model)
    assert not _public_query_needs_original(model, train)


@pytest.mark.parametrize("search_type", [GridSearchCV, RandomizedSearchCV])
def test_refitted_search_preserves_fitted_cosine_query_and_isolates_overrides(search_type, monkeypatch):
    train = np.column_stack((np.arange(8, -1, -1, dtype=float), np.zeros(9)))
    original = train.copy()
    y = np.repeat([0, 1], [6, 3])
    head = KNeighborsClassifier(algorithm="brute", weights="distance", metric="cosine", n_jobs=1)
    if search_type is GridSearchCV:
        search = GridSearchCV(head, {"n_neighbors": [6]}, cv=3, n_jobs=1)
    else:
        pipeline = Pipeline([("identity", FunctionTransformer()), ("head", head)])
        search = RandomizedSearchCV(pipeline, {"head__n_neighbors": [6]}, n_iter=1, cv=3, n_jobs=1, random_state=7)
    with config_context(enable_cython_pairwise_dist=False):
        search.fit(train, y)
        labels = search.predict(train)
        scores = search.predict_proba(train)[:, 1]
        assert scores[-1] == 1 and search.predict_proba(train.copy())[-1, 1] <= .5
        report = evaluate_classifier(search, train, y)
        assert report["status"] == "valid", report
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)

        calls = []

        def delegate(method, call, rows):
            calls.append((method, np.shares_memory(rows, train)))
            rows[-1] = [1., 0.]
            return call(rows)

        monkeypatch.setattr(search, "_wrap_namespace_error", delegate)
        custom = evaluate_classifier(search, train, y)
    assert custom["status"] == "valid", custom
    assert calls == [("predict", False), ("predict_proba", False)]
    np.testing.assert_array_equal(train, original)
