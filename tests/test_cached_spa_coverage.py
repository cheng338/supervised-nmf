"""A cached fitted transformer supplies the warning history of its training coordinates."""

import os
import pickle
from unittest.mock import patch
from threading import Lock

import cloudpickle
import numpy as np
import pytest
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from supervised_nmf import FeatureSPA, NMFClassifier
from supervised_nmf._projection_coverage import projection_warning_coverage
from supervised_nmf.evaluation import CalibrationFallbackWarning, calibration_search, evaluate_classifier
from test_worker_warning_reporting_regression import unobserved_projection_blocks


PROVISIONAL = "provisional_worker_warning_coverage"
RECEIPT = "fit_transform_projection_worker_warning_coverage_"


class InheritedSPA(FeatureSPA):
    pass


class InheritedNMF(NMFClassifier):
    pass


class DelegatingSPA(FeatureSPA):
    def fit_transform(self, X, y=None, **kwargs):
        return super().fit_transform(X, y, **kwargs)


class ExplicitProjectionSPA(FeatureSPA):
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class DelegatingNMF(NMFClassifier):
    def fit_transform(self, X, y=None, **kwargs):
        return super().fit_transform(X, y, **kwargs)


class InheritedPipeline(Pipeline):
    pass


class InheritedUnion(FeatureUnion):
    pass


class InheritedColumns(ColumnTransformer):
    pass


class InheritedGrid(GridSearchCV):
    pass


class InheritedRandomSearch(RandomizedSearchCV):
    pass


def problem(n):
    X = np.tile([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]], (n // 4, 1))
    y = np.tile([0, 1, 0, 1], n // 4)
    return X, y


def stage(kind, workers):
    settings = dict(n_components=2, projection_solver="scipy", projection_workers=workers,
                    projection_batch_size=256, projection_native_threads=1)
    spa = {"spa": FeatureSPA, "inherited_spa": InheritedSPA, "delegating_spa": DelegatingSPA,
           "explicit_projection_spa": ExplicitProjectionSPA}
    if kind in spa:
        return spa[kind](**settings)
    cls = {"nmf": NMFClassifier, "inherited_nmf": InheritedNMF, "delegating_nmf": DelegatingNMF}[kind]
    return cls(**settings, screening="none", solver="spa", classifier="logistic", random_state=3)


def pipeline(transform, memory):
    return Pipeline([("inputs", transform), ("head", LogisticRegression())], memory=memory)


def folds(n, cv):
    indices = np.arange(n)
    return [(np.setdiff1d(indices, held), held) for held in np.array_split(indices, cv)]


@pytest.mark.parametrize("kind", ["spa", "nmf", "inherited_spa", "inherited_nmf",
                                  "delegating_spa", "explicit_projection_spa", "delegating_nmf"])
@unobserved_projection_blocks()
def test_warm_and_cold_candidates_share_the_actual_training_receipt(tmp_path, kind):
    # Every fit transforms 512 rows; each validation processes only 256.
    X, y = problem(768)
    estimator = pipeline(stage(kind, 2), str(tmp_path / "cache"))
    args = dict(folds=folds(len(y), 3), cv=3, refit=False)
    grid = {"head__C": [.5, 1.]}
    with projection_warning_coverage() as first:
        cold = calibration_search(estimator, grid, X, y, **args).report
    with projection_warning_coverage() as second:
        warm = calibration_search(estimator, grid, X, y, **args).report
    assert first.incomplete and not second.incomplete
    for report in (cold, warm):
        assert report["selected_candidate_index"] is None
        assert report["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
        for candidate in report["candidates"]:
            for row in candidate["folds"]:
                assert row["status"] == PROVISIONAL and 0 <= row["score"] <= 1
                assert row["projection_warning_coverage"] == dict(training="incomplete", validation="no_handoff_observed")
    assert cold["provisional_score_leader"] == warm["provisional_score_leader"]


@pytest.mark.parametrize("legacy", [False, True])
def test_prewarmed_full_refit_cannot_requalify_an_old_or_incomplete_training_transform(tmp_path, legacy):
    X, y = problem(512)
    estimator = pipeline(stage("spa", 2), str(tmp_path / "cache"))
    actual = FeatureSPA.fit_transform

    def historical(self, *args, **kwargs):
        result = actual(self, *args, **kwargs)
        del vars(self)[RECEIPT]
        return result

    with patch.object(FeatureSPA, "fit_transform", historical if legacy else actual):
        trained = clone(estimator).fit(X, y)
    expected = "unknown" if legacy else "incomplete"
    held = evaluate_classifier(trained, X[:32], y[:32])
    assert held["status"] == PROVISIONAL
    assert held["diagnostics"]["training_representation_worker_warning_coverage"] == expected
    # Fold fits and validations use 256 rows each. Full refit reads the
    # 512-row transform already populated in exactly the same joblib cache.
    with projection_warning_coverage() as batch, pytest.warns(CalibrationFallbackWarning):
        report = calibration_search(estimator, {}, X, y, cv=2, folds=folds(len(y), 2)).report
    assert not batch.incomplete
    assert report["candidates"][0]["valid"]
    assert report["is_fallback"] and report["coverage_selection_reason"] == "insufficient_refit_warning_coverage"
    attempt, fallback = report["final_fit_attempts"]
    assert attempt["status"] == PROVISIONAL and attempt["projection_warning_coverage"] == {"training": expected}
    assert fallback["status"] == "fallback"


def test_nested_transformers_and_unused_columns_have_separate_histories():
    X, y = problem(512)
    unused = stage("spa", 2)
    unused.fit_transform(X, y)
    assert getattr(unused, RECEIPT) == "incomplete"
    for workers, expected in ((1, "no_handoff_observed"), (2, "incomplete")):
        columns = ColumnTransformer([("used", stage("spa", workers), [0, 1, 2]),
                                     ("empty", unused, [])])
        union = FeatureUnion([("nested", Pipeline([("columns", columns)]))])
        fitted = pipeline(union, None).fit(X, y)
        report = evaluate_classifier(fitted, X[:32], y[:32])
        assert report["diagnostics"]["training_representation_worker_warning_coverage"] == expected
        assert report["status"] == ("valid" if workers == 1 else PROVISIONAL)


def test_older_nmf_prefix_can_have_projected_its_output_independently_of_its_own_head():
    X, y = problem(32)
    fitted = pipeline(stage("nmf", 1), None).fit(X, y)
    prefix = fitted.steps[0][1]
    # Earlier fit_transform delegated to fit then transform even when the
    # classifier's own training head used SPA anchor coordinates.
    del vars(prefix)[RECEIPT]
    del prefix.training_projection_worker_warning_coverage_
    prefix.training_projection_performed_ = False
    report = evaluate_classifier(fitted, X, y)
    assert report["status"] == PROVISIONAL
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "unknown"


def test_opaque_preprocessing_preserves_the_terminal_training_coverage():
    X, y = problem(512)
    fitted = Pipeline([("positive", FunctionTransformer(np.positive)), ("head", stage("nmf", 2))]).fit(X, y)
    report = evaluate_classifier(fitted, X[:32], y[:32])
    assert report["status"] == PROVISIONAL
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "incomplete"


@pytest.mark.parametrize("spa_name, other_name", [("spa", np.str_("copy")), (np.str_("spa"), "copy")])
def test_numpy_column_branch_names_preserve_the_training_receipt(spa_name, other_name):
    X, y = problem(512)
    columns = ColumnTransformer([(spa_name, stage("spa", 2), [0, 1, 2]), (other_name, "passthrough", [0])])
    fitted = pipeline(columns, None).fit(X, y)
    for estimator in (fitted, pickle.loads(pickle.dumps(fitted))):
        report = evaluate_classifier(estimator, X[:32], y[:32])
        assert report["status"] == PROVISIONAL
        assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "incomplete"


@pytest.mark.parametrize("kind", ["spa", "nmf", "inherited_spa", "inherited_nmf"])
def test_refit_and_failed_fit_transform_clear_the_prior_coordinate_receipt(kind):
    X, y = problem(512)
    estimator = stage(kind, 2)
    estimator.fit_transform(X, y)
    assert getattr(estimator, RECEIPT) == "incomplete"
    estimator.fit(X[:32], y[:32])
    assert RECEIPT not in vars(estimator)
    estimator.fit_transform(X[:32], y[:32])
    assert getattr(estimator, RECEIPT) == "no_handoff_observed"
    with pytest.raises(ValueError):
        estimator.fit_transform(-X, y)
    assert RECEIPT not in vars(estimator)


@pytest.mark.parametrize("kind", ["inherited_spa", "inherited_nmf"])
def test_inherited_serial_prefix_and_older_fitted_prefix_have_distinct_coverage(kind):
    X, y = problem(32)
    prefix = stage(kind, 1)
    fitted = pipeline(prefix, None).fit(X, y)
    report = evaluate_classifier(fitted, X, y)
    assert report["status"] == "valid"
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "no_handoff_observed"
    del vars(prefix)[RECEIPT]
    historical = evaluate_classifier(fitted, X, y)
    assert historical["status"] == PROVISIONAL
    assert historical["diagnostics"]["training_representation_worker_warning_coverage"] == "unknown"


@pytest.mark.parametrize("search", [None, InheritedGrid, InheritedRandomSearch])
def test_inherited_sklearn_composites_retain_the_stored_training_coverage(search):
    X, y = problem(512)
    columns = InheritedColumns([("spa", stage("inherited_spa", 2), [0, 1, 2])])
    union = InheritedUnion([("columns", columns)])
    estimator = InheritedPipeline([("union", union), ("head", LogisticRegression())])
    if search is InheritedGrid:
        estimator = search(estimator, {}, cv=2)
    elif search is InheritedRandomSearch:
        estimator = search(estimator, {}, n_iter=1, cv=2)
    fitted = estimator.fit(X, y)
    report = evaluate_classifier(fitted, X[:32], y[:32])
    assert report["status"] == PROVISIONAL
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "incomplete"


def test_inherited_spa_preserves_subclass_owned_receipt_attributes():
    class Reserved(FeatureSPA):
        @property
        def fit_transform_projection_worker_warning_coverage_(self):
            raise AssertionError("the reporting code must not evaluate this property")

    X, y = problem(32)
    for prefix in (InheritedSPA(), Reserved()):
        fitted = pipeline(prefix, None).fit(X, y)
        if type(prefix) is InheritedSPA:
            # An older transformer can have an application-defined attribute
            # with the same spelling and an apparently qualifying value.
            vars(prefix)[RECEIPT] = "no_handoff_observed"
        report = evaluate_classifier(fitted, X, y)
        assert report["status"] == PROVISIONAL
        assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "unknown"
        with pytest.raises(TypeError, match="Unsupported fit parameters"):
            prefix.fit_transform(X, y, extra=True)
        if type(prefix) is InheritedSPA:
            assert vars(prefix)[RECEIPT] == "no_handoff_observed"
        else:
            assert RECEIPT not in vars(prefix)


def test_custom_prefix_fitting_does_not_imply_a_training_projection():
    class AnchorOnly(FeatureSPA):
        def fit_transform(self, X, y=None):
            return self.fit(X, y).fit_coordinates_

        def transform(self, X):
            return X[:, self.anchor_indices_]

    X, y = problem(32)
    fitted = pipeline(AnchorOnly(), None).fit(X, y)
    report = evaluate_classifier(fitted, X, y)
    assert report["status"] == "valid"
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "no_handoff_observed"
    # An older cached instance of this same subclass could have been produced
    # by different fitting code. Its fitted components cannot identify the call.
    del vars(fitted.steps[0][1])["_snmf_custom_fit_transform_warning_coverage_"]
    historical = evaluate_classifier(fitted, X, y)
    assert historical["status"] == PROVISIONAL
    assert historical["diagnostics"]["training_representation_worker_warning_coverage"] == "unknown"


def test_prewarmed_delegated_full_refit_remains_provisional(tmp_path):
    X, y = problem(512)
    estimator = pipeline(stage("delegating_spa", 2), str(tmp_path / "cache"))
    trained = clone(estimator).fit(X, y)
    assert evaluate_classifier(pickle.loads(pickle.dumps(trained)), X[:32], y[:32])["status"] == PROVISIONAL
    with projection_warning_coverage() as observed, pytest.warns(CalibrationFallbackWarning):
        report = calibration_search(estimator, {}, X, y, cv=2, folds=folds(len(y), 2)).report
    assert not observed.incomplete and report["candidates"][0]["valid"]
    assert report["is_fallback"] and report["coverage_selection_reason"] == "insufficient_refit_warning_coverage"
    assert report["final_fit_attempts"][0]["projection_warning_coverage"] == {"training": "incomplete"}


@pytest.mark.parametrize("base", [DelegatingNMF, NMFClassifier])
def test_serial_nmf_training_with_a_reserved_public_fit_receipt(base):
    class ReservedNMF(base):
        @property
        def training_projection_worker_warning_coverage_(self):
            raise AssertionError("application property accessed")

    X, y = problem(32)
    prefix = ReservedNMF(**stage("nmf", 1).get_params())
    fitted = pipeline(prefix, None).fit(X, y)
    report = evaluate_classifier(fitted, X, y)
    assert report["status"] == "valid"
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "no_handoff_observed"


def test_historical_slot_backed_spa_prefix_has_unknown_training_coverage():
    class Slotted(DelegatingSPA):
        __slots__ = ("components_",)

    X, y = problem(32)
    fitted = pipeline(Slotted(n_components=2), None).fit(X, y)
    prefix = fitted.steps[0][1]
    del vars(prefix)["_snmf_custom_fit_transform_warning_coverage_"]
    report = evaluate_classifier(fitted, X, y)
    assert report["status"] == PROVISIONAL
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "unknown"


@pytest.mark.parametrize("when", ["before", "after"])
def test_entire_custom_call_including_surrounding_work_and_failure(when):
    X, y = problem(512)

    class WithExtraWork(FeatureSPA):
        @property
        def fit_transform_projection_worker_warning_coverage_(self):
            raise AssertionError("application property accessed")

        def fit_transform(self, X, y=None):
            if when == "before":
                stage("spa", 2).fit_transform(X, y)
            result = super().fit_transform(X, y)
            if when == "after":
                stage("spa", 2).fit_transform(X, y)
            if self.fail:
                raise ValueError("after delegation")
            return result

    prefix = WithExtraWork(projection_workers=1)
    prefix.fail = False
    fitted = pipeline(prefix, None).fit(X, y)
    report = evaluate_classifier(fitted, X[:32], y[:32])
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "incomplete"
    assert report["status"] == PROVISIONAL and RECEIPT not in vars(prefix)
    prefix.fail = True
    with pytest.raises(ValueError, match="after delegation"):
        prefix.fit_transform(X, y)
    assert "_snmf_custom_fit_transform_warning_coverage_" not in vars(prefix)


def test_later_method_replacement_sees_only_the_delegated_part():
    class DynamicSPA(FeatureSPA):
        pass

    def late_fit_transform(self, X, y=None):
        return FeatureSPA.fit_transform(self, X, y)

    DynamicSPA.fit_transform = late_fit_transform
    X, y = problem(512)
    for workers, expected in ((1, "unknown"), (2, "incomplete")):
        prefix = DynamicSPA(projection_workers=workers, projection_batch_size=256, projection_solver="scipy")
        fitted = pipeline(prefix, None).fit(X, y)
        report = evaluate_classifier(fitted, X[:32], y[:32])
        assert report["status"] == PROVISIONAL
        assert report["diagnostics"]["training_representation_worker_warning_coverage"] == expected


def test_local_training_override_serializes_independently_of_unrelated_classes():
    lock = Lock()

    class Unrelated(FeatureSPA):
        def fit_transform(self, X, y=None):
            with lock:
                return super().fit_transform(X, y)

    class Portable(FeatureSPA):
        def fit_transform(self, X, y=None):
            return super().fit_transform(X, y)

    assert Unrelated is not Portable
    X, y = problem(32)
    copied = cloudpickle.loads(cloudpickle.dumps(Portable(n_components=2)))
    report = evaluate_classifier(pipeline(copied, None).fit(X, y), X, y)
    assert report["status"] == "valid"
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "no_handoff_observed"
    def in_worker(estimator):
        fitted = pipeline(estimator, None).fit(X, y)
        return os.getpid(), evaluate_classifier(fitted, X, y)["status"]

    [(pid, status)] = Parallel(n_jobs=2, backend="loky")([delayed(in_worker)(Portable(n_components=2))])
    assert pid != os.getpid() and status == "valid"


def test_custom_training_preserves_cooperative_subclass_setup_and_inheritance():
    calls = []

    class Tag:
        def __init_subclass__(cls, *, tag=None, **kwargs):
            super().__init_subclass__(**kwargs)
            cls.tag = tag

    class Left(DelegatingSPA):
        pass

    class Right(DelegatingSPA):
        pass

    class Diamond(Left, Right, Tag, tag="kept", auto_wrap_output_keys=None):
        def fit_transform(self, X, y=None):
            calls.append(self.tag)
            result = super().fit_transform(X, y)
            self.projection_workers = 1
            # The second (serial) fit deliberately clears the first fitted
            # state. The complete outer method saw the earlier worker handoff.
            return super().fit_transform(X, y) + 0 * result

    X, y = problem(512)
    prefix = Diamond(projection_workers=2, projection_solver="scipy")
    fitted = pipeline(prefix, None).fit(X, y)
    assert calls == ["kept"]
    assert Diamond._sklearn_auto_wrap_output_keys == set()
    report = evaluate_classifier(fitted, X[:32], y[:32])
    assert report["status"] == PROVISIONAL
    assert report["diagnostics"]["training_representation_worker_warning_coverage"] == "incomplete"
