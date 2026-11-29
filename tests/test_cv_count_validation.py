"""Public calibration APIs distinguish the fold count from explicit splits."""

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf.evaluation import calibration_search
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid
from supervised_nmf.validation import build_cv_folds


APIS = [build_cv_folds, calibration_search, calibration_knn_grid, calibration_rank_search]
COUNT_GUIDANCE = r"cv must be an integer fold count.*cv=k and folds=pairs or folds=splitter\.split"


@pytest.fixture
def data():
    X = np.random.default_rng(7).uniform(size=(12, 3))
    return X, np.arange(len(X)) % 2


def run_folds(api, X, y, destination, *, cv, folds=None):
    if api is build_cv_folds:
        return api(X, y, cv=cv, folds=folds)
    model = Pipeline([
        ("pca", PCA(svd_solver="full", random_state=5)),
        ("knn", KNeighborsClassifier(n_neighbors=1, n_jobs=1)),
    ])
    grid = {"pca__n_components": [1]}
    options = dict(cv=cv, folds=folds, threads=1)
    if api is calibration_search:
        report = api(model, grid, X, y, refit=False, **options).report
        identity = report["identity"]
    else:
        if api is calibration_rank_search:
            options["max_expansions"] = 0
        report = api(model, grid, X, y, checkpoint_dir=destination, **options)
        identity = report["identity"]["calibration"]
    assert report["candidates"][0]["valid"]
    return identity["folds"]


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("cv, materialize", [(np.int32(2), False), (np.uint64(2), True)])
def test_integer_count_preserves_explicit_partition(api, cv, materialize, data, tmp_path):
    X, y = data
    splitter = StratifiedKFold(2, shuffle=True, random_state=31)
    expected = list(splitter.split(X, y))
    folds = expected if materialize else splitter.split(X, y)
    actual = run_folds(api, X, y, tmp_path / "search", cv=cv, folds=folds)
    for (train, valid), (expected_train, expected_valid) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(valid, expected_valid)


@pytest.mark.parametrize("api", APIS)
def test_cv_rejects_splitter_and_pairs_with_custom_fold_guidance(api, data, tmp_path):
    X, y = data
    splitter = StratifiedKFold(2)
    for misplaced in (splitter, list(splitter.split(X, y))):
        with pytest.raises(ValueError, match=COUNT_GUIDANCE):
            run_folds(api, X, y, tmp_path / "search", cv=misplaced)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("cv", [
    True, np.bool_(True), 2.0,
    pytest.param(np.timedelta64(2, "ns"), id="timedelta-ns"),
    pytest.param(np.timedelta64(2, "D"), id="timedelta-days"),
    pytest.param(np.timedelta64("NaT", "ns"), id="timedelta-nat"),
    pytest.param(np.datetime64("NaT", "ns"), id="datetime-nat"),
])
def test_non_count_scalars_raise_value_error_without_warning(api, cv, data, tmp_path):
    with pytest.raises(ValueError, match=COUNT_GUIDANCE):
        run_folds(api, *data, tmp_path / "search", cv=cv)


@pytest.mark.parametrize("api", APIS)
def test_invalid_count_class_support_and_split_length_are_distinct(api, data, tmp_path):
    X, y = data
    destination = tmp_path / "search"
    with pytest.raises(ValueError, match=r"^cv must be >= 2\.$"):
        run_folds(api, X, y, destination, cv=1)
    support = ("Both binary classes must contain at least cv observations"
               if api is calibration_knn_grid else "Every class must have at least cv samples")
    with pytest.raises(ValueError, match=f"^{support}\\.$"):
        run_folds(api, X, np.arange(len(y)) < 2, destination, cv=3)
    with pytest.raises(ValueError, match="Explicit folds must contain exactly cv splits"):
        run_folds(api, X, y, destination, cv=3, folds=StratifiedKFold(2).split(X, y))


@pytest.mark.parametrize("api", APIS)
def test_jointly_invalid_class_cardinality_and_cv_keep_api_precedence(api, data, tmp_path):
    X, _ = data
    expected = COUNT_GUIDANCE if api is calibration_knn_grid else "exactly two classes"
    with pytest.raises(ValueError, match=expected):
        run_folds(api, X, np.arange(len(X)) % 3, tmp_path / "search", cv=2.0)
