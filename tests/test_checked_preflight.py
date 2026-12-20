"""Passive wrapper policy checks and stock calibration controls."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier
from supervised_nmf._identity import identity_digest
from supervised_nmf._knn_policy import search_decision
from supervised_nmf._knn_preflight import _nested_checked
from supervised_nmf.evaluation import calibration_search


def _model(policy="stock", workers=1):
    return NMFClassifier(screening="none", n_neighbors=1, random_state=13,
                         knn_policy=policy, knn_n_jobs=workers)


def _randomized(grid, workers=1):
    return RandomizedSearchCV(Pipeline([("head", _model())]), grid,
                              n_iter=1, cv=2, n_jobs=workers, random_state=13,
                              error_score="raise")


class _HeadSampler(BaseEstimator):
    policy = "stock"
    draws = 0

    def rvs(self, random_state=None):
        type(self).draws += 1
        return _model(self.policy)


class _SeedSampler(BaseEstimator):
    def rvs(self, random_state=None):
        return 13


def test_constructor_identity_cannot_certify_the_sampler_support(monkeypatch):
    grid = {"head": _HeadSampler()}
    search = _randomized(grid)
    identity = identity_digest(search)
    monkeypatch.setattr(_HeadSampler, "draws", 0)
    for policy in ("stock", "checked"):
        monkeypatch.setattr(_HeadSampler, "policy", policy)
        assert identity_digest(search) == identity
        # Explicit reference draw outside package preflight.
        params, = ParameterSampler(grid, n_iter=1, random_state=13)
        assert params["head"].knn_policy == policy
        count = _HeadSampler.draws
        assert _nested_checked(search, None) is None
        with pytest.raises(ValueError, match="finite"):
            search_decision(search)
        assert _HeadSampler.draws == count


@pytest.mark.parametrize("workers", [1, 2])
def test_uncertain_wrapper_fails_before_sampling_or_checkpoint(tmp_path, workers, monkeypatch):
    monkeypatch.setattr(_HeadSampler, "draws", 0)
    model = _randomized({"head": _HeadSampler()}, workers)
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    with pytest.raises(ValueError, match="finite"):
        calibration_search(model, {}, x, y, cv=2, checkpoint_path=tmp_path / "cv.json")
    assert not list(tmp_path.iterdir())
    assert _HeadSampler.draws == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_known_checked_choice_dominates_uncertainty_in_either_order(reverse):
    spaces = [{"head": _HeadSampler()}, {"head": [_model("checked")]}]
    search = _randomized(spaces[::-1] if reverse else spaces)
    assert _nested_checked(search, None) is True
    with pytest.raises(ValueError, match="Checked calibration requires a direct NMFClassifier"):
        search_decision(search)
    # An explicit search-space override discards both earlier choices.
    override = [{"param_distributions": {"head": [_model()]}}]
    assert _nested_checked(search, override) is False
    assert search_decision(search, override) is None


@pytest.mark.parametrize("key", ["head", "head__knn_policy", "steps", "head__random_state"])
def test_conditional_sampler_does_not_invoke_descriptors(key):
    class Conditional(list):
        @property
        def rvs(self):
            pytest.fail("sampler descriptor was evaluated")

    model = _randomized({key: Conditional(["stock"])})
    assert _nested_checked(model, None) is (False if key == "head__random_state" else None)


def test_only_affected_column_branches_are_uncertain():
    def selector(x):
        pytest.fail("selector was evaluated")

    x = np.eye(2)
    only_stock = ColumnTransformer([("head", _model(), selector)])
    assert _nested_checked(only_stock, None, X=x) is False
    conditional = ColumnTransformer([("head", _model("checked"), selector)])
    assert _nested_checked(conditional, None, X=x) is None
    for columns, status in [(selector, None), ([0], True), ([0, 1], False)]:
        model = ColumnTransformer([("pass", "passthrough", columns)], remainder=_model("checked"))
        assert _nested_checked(model, None, X=x) is status
        if status is None:
            with pytest.raises(ValueError, match="finite"):
                search_decision(model, X=x)


@pytest.mark.parametrize("case", ["finite", "unrelated", "parallel"])
def test_stock_controls_calibrate_and_replay(tmp_path, case):
    model = {
        "finite": _randomized({"head": [_model()]}),
        "unrelated": _randomized({"head__random_state": _SeedSampler()}),
        "parallel": _model(workers=2),
    }[case]
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    assert _nested_checked(model, None, X=x) is False
    fingerprints = []
    with threadpool_limits(limits=1):
        for _ in range(2):
            run = calibration_search(model, {}, x, y, cv=2, checkpoint_path=tmp_path / "stock.json")
            fingerprints.append(run.report["fingerprint"])
            assert run.report["candidates"][0]["valid"] and not run.report["is_fallback"]
            assert "knn_decision" not in run.report["identity"]
            np.testing.assert_array_equal(run.estimator.predict(x), y)
            if case == "parallel":
                assert run.estimator.knn_n_jobs_ == 2
    assert fingerprints[0] == fingerprints[1]


@pytest.mark.parametrize("cutoff,status", [(5, True), (6, None), (7, False)])
def test_only_one_possible_halving_schedule_uses_checked_remainder(cutoff, status):
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingRandomSearchCV

    class ConditionalSeed(list):
        @property
        def rvs(self):
            pytest.fail("conditional sampling method was resolved")

    cols = ColumnTransformer([("left", "passthrough", slice(0, cutoff))],
                             remainder=_model("checked"))
    pipe = Pipeline([("cols", cols), ("vote", _model())])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False)
    # A one-element grid uses seven features. Sampling with replacement
    # gives two candidates, with three then six features.
    search = HalvingRandomSearchCV(
        bag, {"random_state": ConditionalSeed([1])}, resource="max_features",
        n_candidates=2, min_resources="exhaust", max_resources=7, factor=2,
        cv=2, n_jobs=1, random_state=13,
    )
    assert _nested_checked(search, None, X=np.eye(10)) is status


class _NumberedPolicy(list):
    def __init__(self):
        super().__init__(["stock"])

    def get_params(self, deep=False):
        return {}

    def __getitem__(self, key):
        return "checked"


class _IteratedPolicy(_NumberedPolicy):
    __getitem__ = list.__getitem__

    def __iter__(self):
        return iter(["checked"])


@pytest.mark.parametrize("randomized", [True, False])
@pytest.mark.parametrize("workers", [1, 2])
def test_custom_parameter_list_may_choose_a_different_policy(randomized, workers, tmp_path):
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV, ParameterGrid

    axis = _NumberedPolicy() if randomized else _IteratedPolicy()
    grid = {"head__knn_policy": axis}
    if randomized:
        model = _randomized(grid, workers)
        values = ParameterSampler(clone(model).param_distributions, n_iter=1, random_state=13)
    else:
        model = GridSearchCV(Pipeline([("head", _model())]), grid, cv=2, n_jobs=workers)
        values = ParameterGrid(clone(model).param_grid)
    assert next(iter(values)) == {"head__knn_policy": "checked"}
    assert _nested_checked(model, None) is None
    with pytest.raises(ValueError, match="finite"):
        search_decision(model)
    path = tmp_path / "cv.json"
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    with pytest.raises(ValueError, match="finite"):
        calibration_search(model, {}, x, y, cv=2, checkpoint_path=path)
    assert not path.exists()


def test_custom_parameter_list_and_mapping_views_are_unresolved():
    class Grid(dict):
        def items(self):
            pytest.fail("Preflight evaluated a custom view")

    class Spaces(list):
        def __iter__(self):
            pytest.fail("Preflight iterated custom spaces")

    for grid in (Grid(head__knn_policy=["stock"]), Spaces([{"head__knn_policy": ["stock"]}])):
        assert _nested_checked(_randomized(grid), None) is None
    for axis in (_IteratedPolicy(), _NumberedPolicy()):
        assert _nested_checked(_randomized({"head__random_state": axis}), None) is False


@pytest.mark.parametrize("workers", [1, 2])
def test_custom_parameter_list_views_and_array_pairs(workers, tmp_path):
    from sklearn.model_selection import GridSearchCV, ParameterGrid

    class Choices(dict):
        def __init__(self):
            super().__init__(head__knn_policy=["stock"])
            self.items = {"head__knn_policy": ["checked"]}.items

    grid = Choices()
    assert next(iter(ParameterGrid(grid))) == {"head__knn_policy": "checked"}
    steps = np.empty(2, dtype=object)
    steps[:] = ["head", _model("checked")]
    models = (GridSearchCV(Pipeline([("head", _model())]), grid, cv=2, n_jobs=workers),
              Pipeline([steps]))
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    for model, expected in zip(models, (None, True)):
        assert _nested_checked(model, None) is expected
        path = tmp_path / "cv.json"
        with pytest.raises(ValueError, match="finite" if expected is None else "direct NMFClassifier"):
            calibration_search(model, {}, x, y, cv=2, checkpoint_path=path)
        assert not path.exists()


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_wrapped_policy_inspection_array_fitted_pairs(policy):
    from supervised_nmf.evaluation import evaluate_classifier

    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    steps = np.empty(2, dtype=object)
    steps[:] = ["head", _model(policy).fit(x, y)]
    model = Pipeline([steps])
    assert _nested_checked(model, None, fitted=True) is (policy == "checked")
    if policy == "checked":
        with pytest.raises(ValueError, match="fitted checked"):
            evaluate_classifier(model, x, y)
    else:
        assert evaluate_classifier(model, x, y)["status"] == "valid"

    class CustomPair(np.ndarray):
        def __iter__(self):
            pytest.fail("Preflight invoked custom iteration")

    assert _nested_checked(Pipeline([steps.view(CustomPair)]), None, fitted=True) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_custom_parameter_list_does_not_hide_a_known_checked_sibling(reverse):
    class Unknown(dict):
        def items(self):
            pytest.fail("Preflight requested custom grid items")

    grids = [{"head__knn_policy": ["checked"]}, Unknown(head__knn_policy=["stock"])]
    model = _randomized(grids[::-1] if reverse else grids)
    assert _nested_checked(model, None) is True
    with pytest.raises(ValueError, match="Checked calibration requires a direct NMFClassifier"):
        search_decision(model)


@pytest.mark.parametrize("remainder", [False, True])
@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_callable_column_sequence_must_not_decide_active_columns(remainder, policy):
    calls = []

    class Selector(list):
        def __init__(self):
            super().__init__([0, 1] if remainder else [])

        def get_params(self, deep=False):
            return {}

        def __call__(self, x):
            calls.append(x.shape)
            return [0] if remainder else [0, 1]

    x = np.eye(2)
    child = _model(policy)
    model = ColumnTransformer([("part", "passthrough" if remainder else child, Selector())],
                              remainder=child if remainder else "drop")
    assert _nested_checked(model, None, X=x) is (None if policy == "checked" else False)
    if policy == "checked":
        with pytest.raises(ValueError, match="finite"):
            search_decision(model, X=x)
    else:
        assert search_decision(model, X=x) is None
    assert not calls
    witness = ColumnTransformer([("part", "passthrough", Selector())])
    assert witness.fit_transform(x).shape == (2, 1 if remainder else 2)
    assert calls == [x.shape]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_repeated_pipeline_template_has_independent_overrides(tmp_path, nested, policy):
    from sklearn.model_selection import GridSearchCV, ParameterGrid

    pipe = Pipeline([("head", _model())])
    grid = {"head": [pipe], "head__head__knn_policy": [policy]}
    estimator, params = (GridSearchCV(pipe, grid, cv=2), {}) if nested else (pipe, grid)
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    path = tmp_path / "cv.json"
    assert _nested_checked(estimator, list(ParameterGrid(params)), X=x) is (policy == "checked")
    with threadpool_limits(limits=1):
        if policy == "checked":
            with pytest.raises(ValueError, match="direct NMFClassifier"):
                calibration_search(estimator, params, x, y, cv=2, checkpoint_path=path)
            assert not path.exists()
        else:
            result = calibration_search(estimator, params, x, y, cv=2, checkpoint_path=path)
            assert not result.report["is_fallback"]
            np.testing.assert_array_equal(result.estimator.predict(x), y)


def test_repeated_pipeline_template_rechecks_original_policy():
    pipe = Pipeline([("head", _model("checked"))])
    assert _nested_checked(pipe, [{"head": pipe}]) is True


def test_circular_template_is_unresolved():
    pipe = Pipeline([])
    pipe.steps.append(("head", pipe))
    assert _nested_checked(pipe, None) is None


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_repeated_pipeline_template_with_same_path_in_different_grids(tmp_path, policy):
    from sklearn.model_selection import GridSearchCV

    pipe = Pipeline([("head", _model())])
    inner = GridSearchCV(pipe, {"head": [_model(policy)]}, cv=2)
    grid = {"head": [inner]}
    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    path = tmp_path / "cv.json"
    assert _nested_checked(pipe, [{"head": inner}], X=x) is (policy == "checked")
    with threadpool_limits(limits=1):
        if policy == "checked":
            with pytest.raises(ValueError, match="direct NMFClassifier"):
                calibration_search(pipe, grid, x, y, cv=2, checkpoint_path=path)
            assert not path.exists()
        else:
            result = calibration_search(pipe, grid, x, y, cv=2, checkpoint_path=path)
            assert not result.report["is_fallback"]
            np.testing.assert_array_equal(result.estimator.predict(x), y)


def test_circular_template_through_grid_is_unresolved():
    from sklearn.model_selection import GridSearchCV

    pipe = Pipeline([("head", _model())])
    search = GridSearchCV(pipe, {})
    search.param_grid = {"head": [search]}
    assert _nested_checked(search, None) is None


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_iterative_imputation_policy_checked_before_search(tmp_path, policy, workers):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.model_selection import GridSearchCV
    from sklearn.dummy import DummyClassifier

    x, y = np.tile(np.eye(2), (12, 2)), np.tile([0, 1], 12)
    imputer = IterativeImputer(estimator=_model(policy), random_state=13)
    pipe = Pipeline([("fill", "passthrough"), ("last", DummyClassifier(random_state=13))])
    search = GridSearchCV(pipe, {"fill": ["passthrough", imputer]}, cv=2, n_jobs=workers)
    path = tmp_path / "cv.json"
    with threadpool_limits(limits=1):
        imputer.fit(x)
        assert imputer.imputation_sequence_
        assert _nested_checked(imputer, None, fitted=True) is (policy == "checked")
        assert _nested_checked(search, None, X=x) is (policy == "checked")
        if policy == "checked":
            with pytest.raises(ValueError, match="direct NMFClassifier"):
                calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert not path.exists()
        else:
            result = calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert not result.report["is_fallback"]


def test_iterative_imputation_rechecks_replacements_without_enabling_unused_steps():
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    model = IterativeImputer(estimator=_model(), max_iter=0)
    checked = {"estimator__knn_policy": "checked"}
    assert _nested_checked(model, [checked], X=np.eye(2)) is False
    assert _nested_checked(model, [{**checked, "max_iter": 1}], X=np.eye(2)) is True
    assert _nested_checked(model, [{"estimator": _model("checked"), "max_iter": 1}], X=np.eye(1)) is False


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("choice", ["template", "override", "replacement", "sampler", "stock"])
def test_transformed_target_in_stacking(tmp_path, workers, choice):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import StackingClassifier
    from sklearn.model_selection import GridSearchCV

    x, y = np.tile(np.eye(2), (24, 1)), np.tile([0, 1], 24)
    reg = TransformedTargetRegressor(regressor=_model("checked" if choice == "template" else "stock"))
    model = StackingClassifier([("part", reg)], cv=2, n_jobs=workers)
    grid = {}
    status = True
    if choice == "override":
        grid = {"part__regressor__knn_policy": ["checked"]}
    if choice == "replacement":
        grid = {"part__regressor": [_model("checked")]}
    if choice == "sampler":
        model = RandomizedSearchCV(model, {"part__regressor": _HeadSampler()}, cv=2, n_iter=1)
        status = None
    if choice == "stock":
        status = False
    params = [{key: values[0] for key, values in grid.items()}]
    path = tmp_path / "cv.json"
    assert _nested_checked(model, params, X=x) is status
    with threadpool_limits(limits=1):
        if status is not False:
            with pytest.raises(ValueError, match="finite" if status is None else "direct NMFClassifier"):
                calibration_search(model, grid, x, y, cv=2, checkpoint_path=path)
            assert not path.exists()
        else:
            # Parallelize across processes at the outer search. Parallel
            # stacking can schedule nested fits in threads in one process.
            if workers > 1:
                model = GridSearchCV(model.set_params(n_jobs=1), {}, cv=2, n_jobs=workers, error_score="raise")
            result = calibration_search(model, grid, x, y, cv=2, checkpoint_path=path)
            assert not result.report["is_fallback"]
            np.testing.assert_array_equal(result.estimator.predict(x), y)


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_transformed_target_follows_fitted_regressor(policy):
    from sklearn.compose import TransformedTargetRegressor

    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    with threadpool_limits(limits=1):
        reg = TransformedTargetRegressor(regressor=_model(policy)).fit(x, y)
    reg.set_params(regressor=_model("stock" if policy == "checked" else "checked"))
    assert _nested_checked(reg, None, fitted=True) is (policy == "checked")
    assert _nested_checked(reg, None, X=x) is (policy != "checked")


@pytest.mark.parametrize("workers", [1, 2])
def test_transformed_target_one_vs_rest_rejects_checked(tmp_path, workers):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.multiclass import OneVsRestClassifier

    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    path = tmp_path / "cv.json"
    reg = TransformedTargetRegressor(regressor=_model("checked"))
    model = OneVsRestClassifier(reg, n_jobs=workers)
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        calibration_search(model, {}, x, y, cv=2, checkpoint_path=path)
    assert not path.exists()


class _ResourceSampler(BaseEstimator):
    draws = 0

    def __init__(self, resource="fill__max_iter"):
        self.resource = resource

    def rvs(self, random_state=None):
        type(self).draws += 1
        return self.resource


@pytest.mark.parametrize("policy", ["checked", "stock"])
def test_iterative_imputation_sampled_halving_resource(tmp_path, monkeypatch, policy):
    from sklearn.dummy import DummyClassifier
    from sklearn.experimental import enable_halving_search_cv, enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.model_selection import HalvingGridSearchCV

    x, y = np.tile(np.eye(2), (24, 2)), np.tile([0, 1], 24)
    pipe = Pipeline([
        ("fill", IterativeImputer(estimator=_model(policy), max_iter=0, random_state=13)),
        ("last", DummyClassifier(random_state=13)),
    ])
    inner = HalvingGridSearchCV(pipe, {}, min_resources=1, max_resources=1, cv=2,
                                random_state=13, error_score="raise")
    search = RandomizedSearchCV(inner, {"resource": _ResourceSampler()}, n_iter=1,
                                random_state=13, error_score="raise", cv=2)
    path = tmp_path / "cv.json"
    monkeypatch.setattr(_ResourceSampler, "draws", 0)
    with threadpool_limits(limits=1):
        actual = search.fit(x, y).best_estimator_.best_estimator_.named_steps["fill"]
        assert actual.max_iter == 1
        assert len(actual.imputation_sequence_) == x.shape[1]
        assert all(item.estimator.knn_policy_ == policy for item in actual.imputation_sequence_)
        assert _ResourceSampler.draws
        _ResourceSampler.draws = 0
        assert _nested_checked(inner, None, X=x) is False
        assert _nested_checked(inner, [{"resource": "fill__max_iter"}], X=x) is (policy == "checked")
        if policy == "checked":
            assert _nested_checked(search, None, X=x) is None
            with pytest.raises(ValueError, match="Cannot rule out"):
                calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert not path.exists() and not _ResourceSampler.draws
        else:
            assert _nested_checked(search, None, X=x) is False
            result = calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert _ResourceSampler.draws and not result.report["is_fallback"]


@pytest.mark.parametrize("policy", ["checked", "stock"])
def test_iterative_imputation_depends_on_nested_halving_schedule(tmp_path, monkeypatch, policy):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import BaggingClassifier
    from sklearn.experimental import enable_halving_search_cv, enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.model_selection import HalvingGridSearchCV

    x, y = np.tile(np.eye(2), (48, 2)), np.tile([0, 1], 48)
    branch = Pipeline([
        ("fill", IterativeImputer(estimator=_model(policy), max_iter=1, random_state=13)),
        ("last", DummyClassifier(random_state=13)),
    ])
    bag = BaggingClassifier(estimator=branch, n_estimators=1, bootstrap=False, random_state=13)
    inner = HalvingGridSearchCV(
        Pipeline([("bag", BaggingClassifier(random_state=13))]), {"bag": [bag]},
        resource="bag__max_features", min_resources="exhaust", max_resources=1, cv=2,
        random_state=13, error_score="raise")
    outer = HalvingGridSearchCV(inner, {}, min_resources=4, max_resources=4, cv=2,
                                random_state=13, error_score="raise")
    search = RandomizedSearchCV(outer, {"resource": _ResourceSampler("max_resources")},
                                n_iter=1, random_state=13, error_score="raise", cv=2)
    path = tmp_path / "cv.json"
    monkeypatch.setattr(_ResourceSampler, "draws", 0)
    with threadpool_limits(limits=1):
        actual = search.fit(x, y).best_estimator_.best_estimator_
        assert actual.n_resources_ == [4]
        model = actual.best_estimator_.named_steps["bag"].estimators_[0]
        steps = model.named_steps["fill"].imputation_sequence_
        assert len(steps) == 4 and all(item.estimator.knn_policy_ == policy for item in steps)
        _ResourceSampler.draws = 0
        assert _nested_checked(inner, None, X=x) is False
        explicit = [{"resource": "max_resources"}]
        assert _nested_checked(outer, explicit, X=x) is (policy == "checked")
        assert _nested_checked(search, None, X=x) is (None if policy == "checked" else False)
        if policy == "checked":
            with pytest.raises(ValueError, match="Cannot rule out"):
                calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert not path.exists() and not _ResourceSampler.draws
        else:
            result = calibration_search(search, {}, x, y, cv=2, checkpoint_path=path)
            assert _ResourceSampler.draws and not result.report["is_fallback"]


def test_string_passthrough_and_plain_column_triples():
    from sklearn.compose import ColumnTransformer
    from supervised_nmf.evaluation import evaluate_classifier

    x, y = np.tile(np.eye(2), (12, 1)), np.tile([0, 1], 12)
    for dtype in (["U", "T"] if hasattr(np.dtypes, "StringDType") else ["U"]):
        skip = np.asarray(["skip", "passthrough"], dtype=dtype)
        pipe = Pipeline([skip, ("head", _model("stock").fit(x, y))])
        assert _nested_checked(pipe, None, fitted=True) is False
        assert evaluate_classifier(pipe, x, y)["status"] == "valid"
    for policy in ("checked", "stock"):
        step = np.empty(3, dtype=object)
        step[:] = ["head", _model(policy), [0, 1]]
        columns = ColumnTransformer([step])
        assert _nested_checked(columns, None, X=x) is (policy == "checked")
