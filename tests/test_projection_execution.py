"""Public projection execution, persistence, and compatibility regressions.

The independent reference is the public SciPy row-wise NNLS operation used
before batched projection. Process checks execute in a fresh interpreter so
that temporary worker pools cannot affect the rest of the test suite.
"""

from copy import deepcopy
from itertools import product
import json
from numbers import Integral
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import nnls
from sklearn import config_context
from sklearn.base import TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from threadpoolctl import threadpool_info, threadpool_limits

from supervised_nmf import FeatureSPA, NMFClassifier
from supervised_nmf import _projection
from supervised_nmf.classifier import _capture_projection


PROJECTION_PARAMETERS = {
    "projection_solver": "auto",
    "projection_workers": 1,
    "projection_batch_size": 256,
    "projection_native_threads": 1,
}


def _data():
    rng = np.random.default_rng(2026100911)
    basis = np.column_stack([np.eye(4), rng.uniform(.05, .7, (4, 21))])
    weights = rng.uniform(.1, 2, (64, 4))
    train = weights @ basis + rng.uniform(0, .01, (64, 25))
    query = rng.uniform(.1, 2, (43, 4)) @ basis
    query[1] = 0
    query[10] = query[9]
    labels = np.where(weights[:, 0] > np.median(weights[:, 0]), "yes", "no")
    return train, query, labels


def _reference(model, query):
    design = np.ascontiguousarray(model.components_.T)
    return np.vstack([nnls(design, row, maxiter=model.nnls_max_iter)[0]
                      for row in query])


class _SingleReadCount(np.int64):
    """Use inherited NumPy comparisons, which can request the index again."""

    used = False

    def __index__(self):
        if self.used:
            raise RuntimeError("count read twice")
        self.used = True
        return self.item()


class ProjectionExecutionTests(unittest.TestCase):
    def setUp(self):
        limits = threadpool_limits(limits=1)
        self.addCleanup(limits.restore_original_limits)
        self.train, self.query, self.labels = _data()

    def test_public_defaults_and_clone_preserve_projection_controls(self):
        for estimator in (FeatureSPA(), NMFClassifier()):
            with self.subTest(estimator=type(estimator).__name__):
                params = estimator.get_params()
                for name, value in PROJECTION_PARAMETERS.items():
                    self.assertEqual(params[name], value)
                estimator.set_params(projection_solver="scipy", projection_workers=2,
                                     projection_batch_size=17, projection_native_threads=2)
                copied = clone(estimator)
                self.assertEqual(copied.get_params(), estimator.get_params())
                self.assertFalse(hasattr(copied, "components_"))

    def test_all_backends_match_public_scipy_on_unseen_rows(self):
        model = FeatureSPA(4).fit(self.train)
        expected = _reference(model, self.query)
        original_basis = model.components_.copy()
        original_query = self.query.copy()
        for solver in ("scipy", "auto", "batched"):
            for batch_size in (1, 7, 256):
                with self.subTest(solver=solver, batch_size=batch_size):
                    model.set_params(projection_solver=solver,
                                     projection_batch_size=batch_size)
                    actual = model.transform(self.query)
                    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)
                    np.testing.assert_array_equal(actual[1], np.zeros(4))
                    np.testing.assert_allclose(actual[9], actual[10], rtol=1e-12, atol=1e-12)
                    self.assertEqual(actual.dtype, np.float64)
                    self.assertTrue(np.all(actual >= 0))
        np.testing.assert_array_equal(model.components_, original_basis)
        np.testing.assert_array_equal(self.query, original_query)

    def test_fitting_is_unchanged_by_projection_backend(self):
        serial = FeatureSPA(4, projection_solver="scipy").fit(self.train)
        for solver in ("auto", "batched"):
            with self.subTest(solver=solver):
                model = FeatureSPA(4, projection_solver=solver).fit(self.train)
                np.testing.assert_array_equal(model.anchor_indices_, serial.anchor_indices_)
                np.testing.assert_array_equal(model.components_, serial.components_)
                np.testing.assert_array_equal(model.fit_coordinates_, serial.fit_coordinates_)

    def test_pickle_roundtrip_and_clone_after_transform(self):
        model = FeatureSPA(4, projection_solver="batched",
                           projection_batch_size=11).fit(self.train)
        expected = model.transform(self.query)
        restored = pickle.loads(pickle.dumps(model))
        self.assertEqual(restored.get_params(), model.get_params())
        np.testing.assert_array_equal(restored.transform(self.query), expected)
        copied = clone(model)
        self.assertEqual(copied.get_params(), model.get_params())
        with self.assertRaises(NotFittedError):
            copied.transform(self.query)

    def test_missing_execution_controls_are_not_repaired_by_loading(self):
        model = FeatureSPA(4, projection_solver="scipy").fit(self.train)
        for name in PROJECTION_PARAMETERS:
            delattr(model, name)
        restored = pickle.loads(pickle.dumps(model))
        with self.assertRaisesRegex(AttributeError, "projection_solver"):
            restored.transform(self.query)
        self.assertTrue(all(name not in vars(restored) for name in PROJECTION_PARAMETERS))

    def test_missing_individual_controls_fail_and_failed_refit_clears_state(self):
        for kind in ("spa", "classifier"):
            base = (FeatureSPA(4) if kind == "spa" else NMFClassifier(
                n_components=4, screening="none", n_neighbors=3, random_state=17))
            base.fit(self.train, self.labels)
            for name in PROJECTION_PARAMETERS:
                with self.subTest(kind=kind, missing=name):
                    model = pickle.loads(pickle.dumps(base))
                    delattr(model, name)
                    basis = model.components_.copy()
                    with _capture_projection(model) as record:
                        with self.assertRaisesRegex(AttributeError, name):
                            model.transform(self.query)
                    np.testing.assert_array_equal(model.components_, basis)
                    self.assertNotIn(name, vars(model))
                    self.assertFalse(any(key.startswith("last_transform_") for key in vars(model)))
                    if kind == "classifier":
                        self.assertTrue(record["last_transform_performed"])
                        self.assertFalse(record["last_transform_converged"])
                        self.assertEqual(record["last_transform_warnings"], ())
                        self.assertIn("AttributeError", record["last_transform_error"])
                        self.assertIn(name, record["last_transform_error"])
                        self.assertGreaterEqual(record["last_transform_seconds"], 0)
                    with self.assertRaisesRegex(AttributeError, name):
                        model.fit(self.train, self.labels)
                    self.assertFalse(any(key.endswith("_") for key in vars(model)))
                    self.assertNotIn(name, vars(model))
                    with self.assertRaises(NotFittedError):
                        model.transform(self.query)

    def test_missing_control_keeps_existing_input_error_precedence(self):
        for kind in ("spa", "classifier"):
            model = (FeatureSPA(4) if kind == "spa" else NMFClassifier(
                n_components=4, screening="none", n_neighbors=3, random_state=17))
            model.fit(self.train, self.labels)
            del model.projection_workers
            # SPA validates X first; the classifier validates its controls first.
            for query, message in ((self.query[:, :-1], "expecting"),
                                   (-self.query, "Negative values")):
                with self.subTest(kind=kind, invalid_input=message):
                    error_type = ValueError if kind == "spa" else AttributeError
                    error_text = message if kind == "spa" else "projection_workers"
                    with self.assertRaisesRegex(error_type, error_text):
                        model.transform(query)
            # Fit validates controls before data and removes the previous fit.
            with self.assertRaisesRegex(AttributeError, "projection_workers"):
                model.fit(np.full_like(self.train, np.nan), self.labels)
            self.assertFalse(any(key.endswith("_") for key in vars(model)))
            with self.assertRaises(NotFittedError):
                model.transform(self.query[:, :-1])

    def test_native_library_discovery_is_reused_between_queries(self):
        model = FeatureSPA(4).fit(self.train)
        with patch.object(_projection, "_controller", None), \
                patch.object(_projection, "_controller_pid", None), \
                patch.object(_projection, "ThreadpoolController",
                             wraps=_projection.ThreadpoolController) as discover:
            first = model.transform(self.query[:1])
            second = model.transform(self.query[:1])
            self.assertEqual(discover.call_count, 1)
            np.testing.assert_array_equal(first, second)

    def test_invalid_controls_are_rejected_at_fit_and_after_set_params(self):
        invalid = [
            ("projection_solver", None), ("projection_solver", "threading"),
            ("projection_workers", 0), ("projection_workers", -1),
            ("projection_workers", True), ("projection_workers", 1.5),
            ("projection_batch_size", 0), ("projection_batch_size", False),
            ("projection_batch_size", 1.5), ("projection_native_threads", 0),
            ("projection_native_threads", True), ("projection_native_threads", 1.5),
        ]
        for name, value in invalid:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    FeatureSPA(4, **{name: value}).fit(self.train)
                model = FeatureSPA(4).fit(self.train)
                model.set_params(**{name: value})
                with self.assertRaisesRegex(ValueError, name):
                    model.transform(self.query)
                with self.assertRaisesRegex(ValueError, name):
                    model.fit(self.train)
                with self.assertRaises(NotFittedError):
                    model.transform(self.query)

    def test_scipy_iteration_errors_propagate_after_set_params(self):
        model = FeatureSPA(3, projection_solver="scipy", nnls_max_iter=20).fit(np.eye(3))
        basis = model.components_.copy()
        model.set_params(nnls_max_iter=1)
        with self.assertRaisesRegex(RuntimeError, "iterations"):
            model.transform(np.ones((2, 3)))
        np.testing.assert_array_equal(model.components_, basis)

    def test_small_queries_do_not_construct_a_process_pool(self):
        model = FeatureSPA(4, projection_workers=2).fit(self.train)
        with patch("supervised_nmf._projection.Parallel",
                   side_effect=AssertionError("small query must stay in the calling process")):
            for count, batch_size in ((1, 256), (43, 7), (511, 256), (600, 400),
                                      (641, np.uint64(2**63 + 1))):
                with self.subTest(count=count, batch_size=batch_size):
                    incoming = np.resize(self.query, (count, self.query.shape[1]))
                    model.set_params(projection_batch_size=batch_size)
                    expected = _reference(model, incoming)
                    actual = model.transform(incoming)
                    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)

    def test_numpy_thread_limit_on_serial_projection(self):
        class MisleadingInt(np.int64):
            def __int__(self):
                raise AssertionError("The exact index is available")

        model = FeatureSPA(4).fit(self.train)
        expected = model.transform(self.query)
        for threads in (np.int64(1), MisleadingInt(1)):
            with self.subTest(kind=type(threads)):
                model.set_params(projection_native_threads=threads)
                np.testing.assert_array_equal(model.transform(self.query), expected)
                self.assertIs(model.projection_native_threads, threads)

    def test_custom_counts_are_read_once_per_fit_or_query(self):
        def check_and_reset(estimator, controls):
            params = estimator.get_params(deep=False)
            for name, value in controls.items():
                self.assertIs(params[name], value)
                self.assertTrue(value.used, name)
                value.used = False

        for model in (FeatureSPA(4), NMFClassifier(
                n_components=4, screening="none", training_coordinates="transform")):
            with self.subTest(estimator=type(model).__name__):
                counts = {name: _SingleReadCount(value)
                          for name, value in PROJECTION_PARAMETERS.items() if name != "projection_solver"}
                model.set_params(projection_solver="scipy", **counts)
                if isinstance(model, FeatureSPA):
                    train_coordinates = model.fit_transform(self.train)
                    spa = model
                else:
                    model.fit(self.train, self.labels)
                    train_coordinates = model.training_coordinates_
                    spa = model.decomposition_
                check_and_reset(model, counts)
                for name, value in counts.items():
                    self.assertIs(getattr(spa, name), value)
                np.testing.assert_allclose(train_coordinates, _reference(spa, self.train),
                                           rtol=1e-7, atol=1e-9)
                expected = _reference(spa, self.query)
                if isinstance(model, FeatureSPA):
                    np.testing.assert_allclose(model.transform(self.query), expected,
                                               rtol=1e-7, atol=1e-9)
                else:
                    np.testing.assert_array_equal(model.predict(self.query),
                                                  model.classifier_.predict(expected))
                check_and_reset(model, counts)

    def test_int_only_conversion_and_invalid_count_precedence(self):
        @Integral.register
        class IntOnly:
            def __init__(self, declared):
                self.declared = declared
                self.calls = 0

            def __int__(self):
                self.calls += 1
                return 1

            def __eq__(self, other):
                return self.declared == other

        class ConflictingIndex(np.int64):
            def __index__(self):
                return 1

        spa = FeatureSPA(4, projection_solver="scipy").fit(self.train)
        honest = IntOnly(1)
        spa.set_params(projection_native_threads=honest)
        np.testing.assert_allclose(spa.transform(self.query), _reference(spa, self.query),
                                   rtol=1e-7, atol=1e-9)
        self.assertEqual(honest.calls, 1)
        self.assertIs(spa.projection_native_threads, honest)
        classifier = NMFClassifier(n_components=4, screening="none").fit(self.train, self.labels)
        for bad in (IntOnly(2), ConflictingIndex(2)):
            with self.subTest(kind=type(bad).__name__):
                spa.set_params(projection_workers=bad)
                classifier.set_params(projection_workers=bad)
                with self.assertRaisesRegex(ValueError, "expecting"):
                    spa.transform(self.query[:, :-1])
                with self.assertRaisesRegex(ValueError, "projection_workers"):
                    spa.transform(self.query)
                with self.assertRaisesRegex(ValueError, "projection_workers"):
                    classifier.predict(self.query[:, :-1])

    def test_replaced_count_is_checked_before_training_projection(self):
        batch = _SingleReadCount(8)
        model = FeatureSPA(4, projection_batch_size=batch)
        train = self.train

        class ChangeDuringFit:
            def __array__(self, dtype=None, copy=None):
                model.set_params(projection_native_threads=0)
                return np.asarray(train, dtype=dtype)

        with self.assertRaisesRegex(ValueError, "projection_native_threads"):
            model.fit_transform(ChangeDuringFit())
        self.assertTrue(batch.used)
        self.assertIs(model.projection_batch_size, batch)
        self.assertEqual(model.projection_native_threads, 0)

    def test_prediction_inside_overridden_fit_reads_its_own_worker_count(self):
        expect_fresh_read = self.assertRaisesRegex

        class CheckPrediction(NMFClassifier):
            def fit(self, X, y):
                result = super().fit(X, y)
                with expect_fresh_read(RuntimeError, "count read twice"):
                    self.predict(X[:1])
                self.projection_workers.used = False
                return result

        model = CheckPrediction(n_components=4, screening="none",
                                projection_workers=_SingleReadCount(1))
        coordinates = model.fit_transform(self.train, self.labels)
        np.testing.assert_allclose(coordinates, model.training_coordinates_)

    def test_instrumenting_classifier_fit_keeps_single_training_projection(self):
        model = NMFClassifier(n_components=4, screening="none", solver="spa")
        with patch.object(model, "fit", wraps=model.fit) as fit, patch.object(
                FeatureSPA, "transform", autospec=True, side_effect=FeatureSPA.transform) as project:
            coordinates = model.fit_transform(self.train, self.labels)
        fit.assert_called_once()
        project.assert_called_once()
        np.testing.assert_array_equal(coordinates, model.training_coordinates_)

    def test_unrelated_score_metadata_request_preserves_stock_count_reuse(self):
        train = np.array([[5., 0.], [0., 5.], [6., .2], [.2, 6.], [4., .1], [.1, 4.]])
        labels = np.array([0, 1, 0, 1, 0, 1])
        with config_context(enable_metadata_routing=True):
            for solver in ("cd", "mu"):
                params = dict(n_components=2, solver=solver, screening="none",
                              n_neighbors=1, random_state=42, max_iter=1000)
                reference = NMFClassifier(**params).fit(train, labels).transform(train)
                for alias in (True, "weights", np.str_("weights")):
                    with self.subTest(solver=solver, alias_type=type(alias)):
                        workers = _SingleReadCount(1)
                        model = NMFClassifier(projection_workers=workers, **params)
                        model.set_score_request(sample_weight=alias)
                        if type(alias) is np.str_ and hasattr(model._metadata_request.score, "add_auto_request"):
                            # sklearn 1.10 also clones stored composite and callback requests.
                            model._metadata_request.fit_predict.add_auto_request("unused")
                            model._metadata_request.on_fit_task_end.add_auto_request("unused")
                        actual = model.fit_transform(train, labels)
                        np.testing.assert_array_equal(actual, reference)
                        self.assertTrue(workers.used)
                        self.assertIs(model.get_params(deep=False)["projection_workers"], workers)
                        # The public routing getter returns a clone of the stored request.
                        self.assertIs(model._metadata_request.score.requests["sample_weight"], alias)

    def test_score_alias_deepcopy_keeps_nested_fit_and_predict_independent(self):
        class CountReads(np.int64):
            reads = 0

            def __index__(self):
                self.reads += 1
                return self.item()

        train, labels = self.train, self.labels
        with config_context(enable_metadata_routing=True):
            locations = ["score"]
            if hasattr(NMFClassifier().get_metadata_routing().score, "add_auto_request"):
                locations.extend(("callback", "composite"))
            for base, location in product((str, np.str_), locations):
                with self.subTest(alias_base=base, location=location):
                    workers = CountReads(1)
                    model = NMFClassifier(n_components=4, solver="cd", screening="none",
                                          random_state=42, projection_workers=workers)
                    nested_reads = []

                    class ActiveAlias(base):
                        def __deepcopy__(self, memo):
                            before = workers.reads
                            model.fit(train, labels)
                            after_fit = workers.reads
                            model.predict(train[:1])
                            nested_reads.append((after_fit - before, workers.reads - after_fit))
                            return self

                    alias = ActiveAlias("weights")
                    if location == "score":
                        model.set_score_request(sample_weight=alias)
                    else:
                        model.set_score_request(sample_weight=True)
                        request = model._metadata_request
                        node = request.on_fit_task_begin if location == "callback" else request.fit_transform
                        node.add_auto_request(alias)
                    model.fit_transform(train, labels)
                    self.assertEqual(nested_reads, [(1, 1)])

    def test_metadata_namespace_can_grow_during_fit_transform(self):
        # A first deepcopy can cache __slotnames__ on a shared class. Schedule
        # that copy after the guard has yielded a key, before it asks for another.
        from sklearn.utils._metadata_requests import MetadataRequest, MethodMetadataRequest

        missing = object()
        classes = (NMFClassifier, MetadataRequest, MethodMetadataRequest)
        caches = {cls: vars(cls).get("__slotnames__", missing) for cls in classes}
        params = dict(n_components=2, solver="cd", screening="none", random_state=42,
                      n_neighbors=1, max_iter=1000)
        with config_context(enable_metadata_routing=True):
            reference = NMFClassifier(**params).fit_transform(self.train, self.labels)
            peer_model = NMFClassifier(**params)
            peer_request = peer_model.get_metadata_routing()
            for peer in (peer_model, peer_request, peer_request.score):
                target = type(peer)
                with self.subTest(namespace=target.__name__):
                    workers = np.int64(1)
                    model = NMFClassifier(projection_workers=workers, **params)
                    if target is not NMFClassifier:
                        model.set_score_request(sample_weight=True)
                    copied = []

                    def trace(frame, event, value):
                        if (frame.f_globals.get("__name__") != NMFClassifier.__module__
                                or frame.f_code.co_name != "<genexpr>"):
                            return None
                        if event == "return" and value is False and not copied:
                            local = frame.f_locals
                            caller = frame.f_back
                            if ((caller.f_code.co_name == "_stock_classifier_delegation"
                                 and local.get("base") is target and "key" in local)
                                    or (caller.f_code.co_name == "_stock_stored_request"
                                        and caller.f_locals.get("cls") is target and "k" in local)):
                                copied.append(deepcopy(peer))
                        return trace

                    previous = sys.gettrace()
                    try:
                        if "__slotnames__" in vars(target):
                            del target.__slotnames__
                        sys.settrace(trace)
                        actual = model.fit_transform(self.train, self.labels)
                        self.assertEqual(len(copied), 1, "guard traversal was not exercised")
                        self.assertIsNot(copied[0], peer)
                        self.assertIn("__slotnames__", vars(target))
                        self.assertIs(model.projection_workers, workers)
                        np.testing.assert_array_equal(actual, reference)
                    finally:
                        sys.settrace(previous)
                        # Copying a root request may also copy its owner and children.
                        for cls, cache in caches.items():
                            if cache is not missing:
                                cls.__slotnames__ = cache
                            elif "__slotnames__" in vars(cls):
                                del cls.__slotnames__

    def test_prediction_before_super_transform_reads_its_own_worker_count(self):
        expect_fresh_read = self.assertRaisesRegex

        class PredictFirst(NMFClassifier):
            def transform(self, X):
                if len(X) > 1:
                    with expect_fresh_read(RuntimeError, "count read twice"):
                        self.predict(X[:1])
                    self.projection_workers.used = False
                return super().transform(X)

        model = PredictFirst(n_components=4, screening="none",
                             projection_workers=_SingleReadCount(1))
        coordinates = model.fit_transform(self.train, self.labels)
        np.testing.assert_allclose(coordinates, model.training_coordinates_)

    def test_classifier_fit_transform_honors_cooperative_mro(self):
        class Adjust(TransformerMixin):
            def fit_transform(self, X, y=None, **fit_params):
                return 2 * super().fit_transform(X, y, **fit_params)

        class Composite(NMFClassifier, Adjust):
            pass

        model = Composite(n_components=4, screening="none")
        coordinates = model.fit_transform(self.train, self.labels)
        np.testing.assert_allclose(coordinates, 2 * model.transform(self.train))

    def test_metadata_warning_obeys_sklearn_module_filter_before_fit(self):
        class Routed(NMFClassifier):
            def transform(self, X, *, marker=None):
                return super().transform(X)

        model = Routed(n_components=4, screening="none")
        with config_context(enable_metadata_routing=True), warnings.catch_warnings():
            model.set_transform_request(marker=True)
            warnings.filterwarnings("error", message=".*consumes metadata", category=UserWarning,
                                    module=r"sklearn\.base$")
            with self.assertRaisesRegex(UserWarning, "consumes metadata"):
                model.fit_transform(self.train, self.labels, marker=True)
        self.assertFalse(hasattr(model, "classifier_"))

    def test_parallel_qr_keeps_original_count_types(self):
        from tests._prepared_qr_support import fixed_model

        class StopDispatch(Exception):
            pass

        model = fixed_model(np.ones((32, 1024)))
        rows = np.zeros((512, 1024))
        # A cold two-block call with two Python workers skips parent preparation.
        # NumPy workers can prepare, provided batch size and native width are Python ints.
        cases = ((2, 256, 1, False), (np.int64(2), 256, 1, True),
                 (np.int64(2), np.int64(256), 1, False),
                 (np.int64(2), 256, np.int64(1), False))
        with patch.object(_projection, "_qr_mkl_controller", return_value=object()), \
                patch.object(_projection, "_qr_registry_get", return_value=None), \
                patch.object(_projection, "Parallel", side_effect=StopDispatch):
            for workers, batch, native, expected in cases:
                with self.subTest(types=(type(workers), type(batch), type(native))):
                    model.set_params(projection_workers=workers, projection_batch_size=batch,
                                     projection_native_threads=native)
                    with patch.object(_projection, "_qr_parent_payload", return_value=(None, None)) as prepare:
                        with self.assertRaises(StopDispatch):
                            model.transform(rows)
                    self.assertEqual(prepare.called, expected)

    def test_dispatch_grouping_preserves_specialized_inputs(self):
        class Solver(str):
            pass

        design = np.eye(3)
        rows = np.ones((641, 3))

        def grouping(value, basis=design, solver="auto"):
            return _projection._dispatch_batch_size(basis, value, solver, None, 1, 641, 2)

        self.assertEqual(grouping(rows[::-1]), "auto")
        self.assertEqual(grouping(rows, solver="qr"), 1)
        self.assertEqual(grouping(rows, solver=Solver("auto")), 1)
        self.assertEqual(grouping(rows, basis=design.astype(object)), 1)
        self.assertEqual(grouping(rows.view(np.dtype("f8", metadata={"source": "test"}))), 1)
        self.assertEqual(grouping(rows, basis=design[0]), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.npy"
            np.save(path, rows)
            mapped = np.load(path, mmap_mode="r")
            self.assertEqual(grouping(np.asarray(mapped)[::-1]), 1)
            del mapped

    def test_temporal_or_unrepresentable_native_width_is_rejected(self):
        for name in ("projection_workers", "projection_batch_size", "projection_native_threads"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                FeatureSPA(4, **{name: np.timedelta64(1, "ns")}).fit(self.train)
        with self.assertRaisesRegex(ValueError, "projection_native_threads"):
            FeatureSPA(4, projection_native_threads=int(np.iinfo(np.intc).max) + 1).fit(self.train)

    def test_classifier_forwarding_and_fixed_head_decisions(self):
        for classifier in ("knn", "logistic"):
            for training_coordinates in ("fit_transform", "transform"):
                with self.subTest(classifier=classifier, coordinates=training_coordinates):
                    options = dict(n_components=4, screening="none", classifier=classifier,
                                   n_neighbors=5, training_coordinates=training_coordinates,
                                   projection_batch_size=7, projection_native_threads=1)
                    serial = NMFClassifier(projection_solver="scipy", **options).fit(self.train, self.labels)
                    batch = NMFClassifier(projection_solver="batched", **options).fit(self.train, self.labels)
                    self.assertEqual(batch.decomposition_.projection_solver, "batched")
                    self.assertEqual(batch.decomposition_.projection_batch_size, 7)
                    np.testing.assert_allclose(batch.transform(self.query), serial.transform(self.query),
                                               rtol=1e-7, atol=1e-9)
                    np.testing.assert_array_equal(batch.predict(self.query), serial.predict(self.query))
                    np.testing.assert_allclose(batch.predict_proba(self.query), serial.predict_proba(self.query),
                                               rtol=1e-7, atol=1e-9)

    def test_classifier_execution_controls_can_change_without_refitting(self):
        model = NMFClassifier(n_components=4, screening="none",
                              projection_solver="scipy").fit(self.train, self.labels)
        expected = model.predict_proba(self.query)
        basis = model.decomposition_.components_.copy()
        head = model.classifier_
        fitted_controls = {name: getattr(model.decomposition_, name) for name in PROJECTION_PARAMETERS}
        original_transform = FeatureSPA.transform
        observed_controls = []

        def observe_projection(decomposition, incoming):
            observed_controls.append({name: getattr(decomposition, name) for name in PROJECTION_PARAMETERS})
            self.assertIsNot(decomposition, model.decomposition_)
            return original_transform(decomposition, incoming)

        model.set_params(projection_solver="batched", projection_workers=2,
                         projection_batch_size=7, projection_native_threads=1)
        with patch.object(FeatureSPA, "transform", autospec=True, side_effect=observe_projection):
            np.testing.assert_allclose(model.predict_proba(self.query), expected, rtol=1e-7, atol=1e-9)
        self.assertEqual(observed_controls, [{name: getattr(model, name) for name in PROJECTION_PARAMETERS}])
        self.assertEqual({name: getattr(model.decomposition_, name) for name in PROJECTION_PARAMETERS}, fitted_controls)
        np.testing.assert_array_equal(model.decomposition_.components_, basis)
        self.assertIs(model.classifier_, head)
        model.set_params(projection_workers=0)
        with self.assertRaisesRegex(ValueError, "projection_workers"):
            model.predict(self.query)
        # Repairing execution controls must not require refitting either part.
        model.set_params(projection_workers=1)
        np.testing.assert_allclose(model.predict_proba(self.query), expected, rtol=1e-7, atol=1e-9)
        self.assertIs(model.classifier_, head)

    def test_native_thread_limit_restored_after_success_and_failure(self):
        def pools():
            return {pool["filepath"]: pool["num_threads"] for pool in threadpool_info()}

        with threadpool_limits(limits=2):
            model = FeatureSPA(3, projection_native_threads=1, projection_solver="scipy",
                               nnls_max_iter=20).fit(np.eye(3))
            before = pools()
            model.transform(np.ones((2, 3)))
            self.assertEqual(pools(), before)
            model.set_params(nnls_max_iter=1)
            with self.assertRaisesRegex(RuntimeError, "iterations"):
                model.transform(np.ones((2, 3)))
            self.assertEqual(pools(), before)

    def test_process_pool_reuse_serialization_and_errors_in_fresh_interpreter(self):
        # Only the test subprocess repairs this workspace's renamed executable
        # path. Production code must work with ordinary interpreter installs
        # and must not rewrite interpreter globals for this local packaging.
        script = textwrap.dedent(r'''
            import json, os, pickle, sys
            from pathlib import Path
            if os.name == "nt" and not Path(sys._base_executable).is_file():
                base = Path(sys.base_prefix) / "python.exe"
                if not base.is_file():
                    raise RuntimeError("Test could not find actual base Python executable")
                sys._base_executable = str(base)
            import numpy as np
            from joblib.externals.loky import reusable_executor
            from threadpoolctl import threadpool_limits
            from supervised_nmf import FeatureSPA
            rng = np.random.default_rng(931)
            train = rng.gamma(2, 1, (48, 19))
            query = rng.gamma(2, 1, (641, 19))
            records = []
            with threadpool_limits(limits=1):
                model = FeatureSPA(4, projection_solver="scipy", projection_batch_size=128).fit(train)
                expected = model.transform(query)
                model.set_params(projection_workers=2)
                first = model.transform(query)
                np.testing.assert_array_equal(first, expected)
                executor = reusable_executor._executor
                assert executor is not None
                initial_pids = set(executor._processes)
                assert len(initial_pids) == 2, initial_pids
                assert os.getpid() not in initial_pids
                model.set_params(projection_workers=np.int64(2), projection_batch_size=np.int8(64),
                                 projection_native_threads=np.int64(1))
                from unittest.mock import patch
                from supervised_nmf import _projection
                with np.errstate(over="raise"), patch.object(_projection, "Parallel", wraps=_projection.Parallel) as dispatch:
                    np.testing.assert_array_equal(model.transform(query), expected)
                assert dispatch.call_count == 1 and dispatch.call_args.kwargs["n_jobs"] == 2
                assert reusable_executor._executor is executor
                assert set(executor._processes) == initial_pids
                class SingleUseCap(int):
                    def __int__(self):
                        if getattr(self, "used", False):
                            raise RuntimeError("iteration cap shared between blocks")
                        self.used = True
                        return int.__int__(self)

                model.set_params(projection_batch_size=4, nnls_max_iter=SingleUseCap(100))
                with patch.object(_projection, "Parallel", wraps=_projection.Parallel) as dispatch:
                    np.testing.assert_array_equal(model.transform(query), expected)
                assert dispatch.call_args.kwargs["batch_size"] == 1
                model.set_params(nnls_max_iter=None)
                with patch.object(_projection, "Parallel", wraps=_projection.Parallel) as dispatch:
                    np.testing.assert_array_equal(model.transform(query), expected)
                assert dispatch.call_args.kwargs["batch_size"] == "auto"
                import tempfile
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "heldout.npy"
                    np.save(path, np.repeat(query, 2, axis=0))
                    mapped = np.load(path, mmap_mode="r")
                    with patch.object(_projection, "Parallel", wraps=_projection.Parallel) as dispatch:
                        np.testing.assert_array_equal(model.transform(mapped[::2]), expected)
                    assert dispatch.call_args.kwargs["batch_size"] == 1
                    np.testing.assert_array_equal(mapped[::2], query)
                    del mapped
                model.set_params(projection_workers=2, projection_batch_size=128,
                                 projection_native_threads=1)
                second = model.transform(query[::-1])
                np.testing.assert_array_equal(second, expected[::-1])
                assert reusable_executor._executor is executor
                assert set(executor._processes) == initial_pids
                restored = pickle.loads(pickle.dumps(model))
                np.testing.assert_array_equal(restored.transform(query), expected)
                assert reusable_executor._executor is executor
                # A changed fitted basis must not read a previous model's
                # cached numerical design from the persistent worker pool.
                replacement = FeatureSPA(3, projection_solver="scipy", projection_workers=2,
                                         projection_batch_size=128).fit(train[:, :11])
                alternative = replacement.transform(query[:, :11])
                replacement.set_params(projection_workers=1)
                np.testing.assert_array_equal(alternative, replacement.transform(query[:, :11]))
                for solver in ("auto", "batched"):
                    model.set_params(projection_solver=solver)
                    np.testing.assert_allclose(model.transform(query), expected, rtol=1e-7, atol=1e-9)
                    records.append(solver)
                failing = FeatureSPA(3, projection_solver="scipy", projection_workers=2,
                                     projection_batch_size=128, nnls_max_iter=20).fit(np.eye(3))
                failing.set_params(nnls_max_iter=1)
                try:
                    failing.transform(np.ones((641, 3)))
                except RuntimeError as error:
                    assert "iterations" in str(error).lower(), str(error)
                else:
                    raise AssertionError("child NNLS iteration failure disappeared")
                # An unsuccessful job must not leave estimator-side pool
                # state that prevents the next independent query.
                failing.set_params(nnls_max_iter=20)
                np.testing.assert_array_equal(failing.transform(np.ones((641, 3))), np.ones((641, 3)))
                payload = dict(processes=len(initial_pids), reused=True, solvers=records,
                               serialized=True, iteration_failure_visible=True)
            current = reusable_executor._executor
            if current is not None:
                current.shutdown(wait=True)
            print(json.dumps(payload))
        ''')
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            env[name] = "1"
        result = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["processes"], 2)
        self.assertTrue(payload["reused"])
        self.assertTrue(payload["serialized"])
        self.assertTrue(payload["iteration_failure_visible"])
        self.assertEqual(payload["solvers"], ["auto", "batched"])


if __name__ == "__main__":
    unittest.main()
