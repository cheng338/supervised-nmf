"""Held-out predictions and fingerprints refer to the original array values."""

import multiprocessing
from threading import Lock

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from supervised_nmf import ConcurrentOperationError
from supervised_nmf.evaluation import _private_input, data_fingerprint, evaluate_classifier, run_comparison


def gaussian_problem():
    # The classes have the same mean but different variances. A second scaling
    # takes all validation points from the right of the mean to its left.
    train = np.tile([0., 4., 1.5, 2.5], 4)[:, None]
    train_y = np.tile([0, 0, 1, 1], 4)
    query = np.array([[2.15], [2.35], [3.10], [3.45]])
    truth = np.array([1, 1, 0, 0])
    return train, train_y, query, truth


def test_inplace_scaler_and_gaussian_nb_preserve_ranking_and_input():
    train, train_y, query, truth = gaussian_problem()
    model = make_pipeline(StandardScaler(copy=False), GaussianNB()).fit(train.copy(), train_y)
    original = query.copy()
    labels = model.predict(original.copy())
    scores = model.predict_proba(original.copy())[:, 1]
    assert roc_auc_score(truth, scores) == average_precision_score(truth, scores) == 1.
    once_scaled = model.steps[0][1].transform(original.copy())
    assert roc_auc_score(truth, model.predict_proba(once_scaled)[:, 1]) == 0.

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid", report
    assert report["metrics"]["roc_auc"] == report["metrics"]["average_precision"] == 1.
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores)
    assert report["data_sha256"] == data_fingerprint(original, truth)
    np.testing.assert_array_equal(query, original)


class ColumnView(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.calls_ = 0
        return self

    def transform(self, X):
        self.calls_ += 1
        return X[:, :1]


class MutatingLogistic(LogisticRegression):
    def predict(self, X):
        labels = super().predict(X)
        X[...] = -30.
        return labels

    def predict_proba(self, X):
        probabilities = super().predict_proba(X)
        X[...] = 12.
        return probabilities


def test_memoryview_projection_matches_stock_logistic():
    train = np.arange(6.)[:, None]
    truth = np.array([0, 0, 0, 1, 1, 1])
    query = train + .2
    model = make_pipeline(FunctionTransformer(memoryview), LogisticRegression()).fit(train, truth)
    labels = model.predict(query)
    scores = model.predict_proba(query)[:, 1]

    report = evaluate_classifier(model, query, truth)

    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores)


class LockedCoordinates:
    def __init__(self, values):
        self.values = values
        self.lock = Lock()

    def __array__(self, dtype=None, copy=None):
        values = np.asarray(self.values, dtype=dtype)
        return values.copy() if copy else values


class ProcessLockedCoordinates(LockedCoordinates):
    def __init__(self, values):
        self.values = values
        self.lock = multiprocessing.get_context("spawn").Lock()


class InheritedLogistic(LogisticRegression):
    pass


@pytest.mark.parametrize("project", [LockedCoordinates, lambda rows: [memoryview(row) for row in rows],
                                     ProcessLockedCoordinates],
                         ids=["array_provider", "buffer_sequence", "process_lock"])
@pytest.mark.parametrize("head", [LogisticRegression(), LinearSVC(dual=False), InheritedLogistic()],
                         ids=["logistic", "svm", "inherited_logistic"])
def test_numeric_head_accepts_projection_with_an_uncopyable_resource(head, project):
    train = np.arange(6.)[:, None]
    truth = np.array([0, 0, 0, 1, 1, 1])
    model = make_pipeline(FunctionTransformer(project), head).fit(train, truth)
    query = train + .2
    expected_labels = model.predict(query)
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid", report
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    if isinstance(head, LinearSVC):
        np.testing.assert_allclose(report["predictions"]["positive_class_decision_margin"], model.decision_function(query))
    else:
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], model.predict_proba(query)[:, 1])


@pytest.mark.parametrize("error", [MemoryError, ConcurrentOperationError])
def test_resource_or_contention_error_takes_precedence_over_materialization(error):
    class InterruptedCoordinates(LockedCoordinates):
        def __deepcopy__(self, memo):
            raise error("copy interrupted")

    train = np.arange(6.)[:, None]
    truth = np.array([0, 0, 0, 1, 1, 1])
    model = make_pipeline(FunctionTransformer(InterruptedCoordinates), LogisticRegression()).fit(train, truth)
    if error is ConcurrentOperationError:
        with pytest.raises(ConcurrentOperationError, match="copy interrupted"):
            evaluate_classifier(model, train, truth)
    else:
        report = evaluate_classifier(model, train, truth)
        assert report["status"] == "failed"
        assert (report["error_type"], report["error"]) == ("MemoryError", "copy interrupted")


@pytest.mark.parametrize("readonly", [False, True])
def test_private_memoryview_preserves_buffer_contract(readonly):
    storage = np.arange(24, dtype=np.float32).reshape(4, 6)
    source = memoryview(storage[:, ::2])
    if readonly:
        source = source.toreadonly()

    private = _private_input(source)

    assert isinstance(private, memoryview)
    assert (private.shape, private.format, private.readonly) == (source.shape, source.format, readonly)
    np.testing.assert_array_equal(np.asarray(private), np.asarray(source))
    assert not np.shares_memory(np.asarray(private), storage)


def test_shared_projection_keeps_each_mutating_head_call_independent():
    train = np.array([[0., 5.], [1., 4.], [3., 2.], [4., 1.]])
    truth = np.array([0, 0, 1, 1])
    model = make_pipeline(ColumnView(), MutatingLogistic()).fit(train, truth)
    query = train + .1
    original = query.copy()
    labels = model.predict(original.copy())
    scores = model.predict_proba(original.copy())[:, 1]
    transform = model.steps[0][1]
    calls_before = transform.calls_

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid", report
    assert transform.calls_ == calls_before + 1
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores)
    assert report["data_sha256"] == data_fingerprint(original, truth)
    np.testing.assert_array_equal(query, original)


class RetainedProjection(ColumnView):
    def transform(self, X):
        self.coordinates_ = super().transform(X).copy()
        return self.coordinates_


class FailingProbabilityLogistic(MutatingLogistic):
    def predict_proba(self, X):
        super().predict_proba(X)
        raise ValueError("probability failed after writing")


@pytest.mark.parametrize("head_type", [MutatingLogistic, FailingProbabilityLogistic])
def test_score_preserves_transformer_owned_projection(head_type):
    train = np.arange(6.)[:, None]
    truth = np.array([0, 0, 0, 1, 1, 1])
    query = train + .2
    original = query.copy()
    transform, head = RetainedProjection(), head_type()
    model = make_pipeline(transform, head).fit(train, truth)
    calls_before = transform.calls_
    labels = head.predict(original.copy())
    if head_type is MutatingLogistic:
        scores = head.predict_proba(original.copy())[:, 1]

    report = evaluate_classifier(model, query, truth)

    assert transform.calls_ == calls_before + 1
    np.testing.assert_array_equal(transform.coordinates_, original)
    np.testing.assert_array_equal(query, original)
    assert report["data_sha256"] == data_fingerprint(original, truth)
    if head_type is FailingProbabilityLogistic:
        assert report["status"] == "failed", report
        assert (report["error_type"], report["error"]) == ("ValueError", "probability failed after writing")
    else:
        assert report["status"] == "valid", report
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores)


def test_class_level_logistic_predict_cannot_overwrite_probability_input(monkeypatch):
    train = np.arange(6.)[:, None]
    truth = np.array([0, 0, 0, 1, 1, 1])
    query = train + .2
    original = query.copy()
    transform, head = ColumnView(), LogisticRegression()
    model = make_pipeline(transform, head).fit(train, truth)
    calls_before = transform.calls_
    native_predict = LogisticRegression.predict

    def changed_predict(self, X):
        labels = 1 - native_predict(self, X)
        X[...] = -30.
        return labels

    monkeypatch.setattr(LogisticRegression, "predict", changed_predict)
    labels = head.predict(original.copy())
    scores = head.predict_proba(original.copy())[:, 1]

    report = evaluate_classifier(model, query, truth)

    assert report["status"] == "valid", report
    assert transform.calls_ == calls_before + 1
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores)
    np.testing.assert_array_equal(query, original)


class MutatingMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, fail_score=False):
        self.fail_score = fail_score

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        labels = (X[:, 0] < 3.).astype(int)
        X[...] = -30.
        return labels

    def decision_function(self, X):
        margin = 3. - X[:, 0]
        X[...] = 12.
        if self.fail_score:
            raise ValueError("margin failed after writing")
        return margin


@pytest.mark.parametrize("fail_score", [False, True])
def test_predict_and_decision_preserve_caller_view_and_digest(fail_score):
    train, train_y, query_values, truth = gaussian_problem()
    backing = np.column_stack((query_values, np.arange(len(truth))))
    query = backing[:, :1]
    original = backing.copy()
    model = MutatingMargin(fail_score=fail_score).fit(train, train_y)
    labels = model.predict(query.copy())
    if not fail_score:
        margins = model.decision_function(query.copy())

    report = evaluate_classifier(model, query, truth)
    if fail_score:
        assert report["status"] == "failed"
        assert (report["error_type"], report["error"]) == ("ValueError", "margin failed after writing")
    else:
        assert report["status"] == "valid", report
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_decision_margin"], margins)
    assert report["data_sha256"] == data_fingerprint(query_values, truth)
    np.testing.assert_array_equal(backing, original)


def test_read_only_array_retains_its_native_prediction_error():
    train, train_y, query, truth = gaussian_problem()
    model = MutatingMargin().fit(train, train_y)
    query.flags.writeable = False
    digest = data_fingerprint(query, truth)
    with pytest.raises(ValueError) as native:
        model.predict(query)

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "failed"
    assert (report["error_type"], report["error"]) == ("ValueError", str(native.value))
    assert report["data_sha256"] == digest
    assert not query.flags.writeable


def test_fingerprint_precedes_a_callback_writing_through_its_own_reference():
    train, train_y, query, truth = gaussian_problem()
    model = MutatingMargin(fail_score=True).fit(train, train_y)
    expected_digest = data_fingerprint(query, truth)
    original_predict = model.predict

    def predict(rows):
        labels = original_predict(rows)
        query.fill(0.)
        return labels

    model.predict = predict
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "failed"
    assert report["data_sha256"] == expected_digest


def test_default_comparison_passes_original_holdout_to_later_model(tmp_path):
    train, train_y, query, truth = gaussian_problem()
    original = query.copy()
    reference = GaussianNB().fit(train, train_y)
    expected_labels = reference.predict(original.copy())
    expected_scores = reference.predict_proba(original.copy())[:, 1]
    models = {"mutating": (MutatingMargin(), {}), "gaussian": (GaussianNB(), {})}

    results = run_comparison(models, train, train_y, query, truth, output_dir=tmp_path)["models"]
    for result in results.values():
        assert not result["is_fallback"]
        assert result["evaluation"]["status"] == "valid", result
        assert result["evaluation"]["data_sha256"] == data_fingerprint(original, truth)
    later = results["gaussian"]["evaluation"]["predictions"]
    np.testing.assert_array_equal(later["predicted_labels"], expected_labels)
    np.testing.assert_allclose(later["positive_class_probability"], expected_scores)
    np.testing.assert_array_equal(query, original)


@pytest.mark.parametrize("strides,offset", [((32, 8), 0), ((-32, -8), 81), ((24, 8), 1),
                                           ((8, 8), 0), ((0, 8), 0)])
@pytest.mark.parametrize("readonly", [False, True])
def test_private_query_retains_strides_and_alignment(strides, offset, readonly):
    from supervised_nmf.evaluation import _private_query

    backing = np.arange(96, dtype=np.uint8)
    query = np.ndarray((3, 3), np.float64, buffer=backing, offset=offset, strides=strides)
    query.flags.writeable = not readonly
    private = _private_query(query)

    assert private.strides == query.strides
    assert private.flags.aligned == query.flags.aligned
    assert private.flags.writeable == query.flags.writeable
    assert private.ctypes.data % query.dtype.alignment == query.ctypes.data % query.dtype.alignment
    assert not np.shares_memory(private, backing)
    np.testing.assert_array_equal(private, query)
    if strides == (8, 8) and not readonly:
        private[0, 1] = -3.
        assert private[1, 0] == -3.
        np.testing.assert_array_equal(backing, np.arange(96, dtype=np.uint8))


@pytest.mark.parametrize("shape,strides", [((3, 5), (1024, 8)), ((5, 3), (-8, -1024)),
                                         ((1, 5), (8, -1024)), ((5, 1), (1024, 8)),
                                         ((3, 5), (0, 1024))])
def test_private_query_bounds_storage_for_sparse_strides(shape, strides):
    from supervised_nmf.evaluation import _private_query

    backing = np.arange(8192, dtype=np.uint8)
    offset = 1 + sum((size - 1) * max(-step, 0) for size, step in zip(shape, strides))
    query = np.ndarray(shape, np.float64, buffer=backing, offset=offset, strides=strides)
    query[...] = np.arange(query.size).reshape(shape)
    private = _private_query(query)

    np.testing.assert_array_equal(private, query)
    np.testing.assert_array_equal(np.sign(private.strides), np.sign(query.strides))
    assert not private.flags.c_contiguous and not private.flags.f_contiguous
    assert not private.flags.aligned
    assert private.base.nbytes <= 2 * query.nbytes + query.dtype.alignment
    assert not np.shares_memory(private, backing)
