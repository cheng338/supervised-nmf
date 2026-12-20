"""Checked KNN replay, effective configuration and fitted-state regressions."""

from collections import OrderedDict
import json
import pickle

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier, _checked, evaluation, study
from supervised_nmf._knn_policy import CheckedKNNError, validate_route
from supervised_nmf.evaluation import (
    calibration_search, evaluate_classifier, load_calibration_report, run_comparison,
)
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid


@pytest.fixture(autouse=True)
def _serial():
    with threadpool_limits(limits=1):
        yield


def _model(policy="checked"):
    return NMFClassifier(screening="none", random_state=13, n_neighbors=1, knn_policy=policy)


def _data():
    return np.tile(np.eye(2), (10, 1)), np.tile([0, 1], 10)


def _search(method, folder):
    args = (_model(), {"n_components": [2], "n_neighbors": [1]}, *_data())
    if method is calibration_search:
        return method(*args, cv=2, refit=False, checkpoint_path=folder / "cv.json").report
    return method(*args, cv=2, checkpoint_dir=folder)


def _reseal(path, report, key="checkpoint_sha256"):
    report[key] = evaluation._digest({k: v for k, v in report.items() if k != key})
    evaluation.write_json(path, report)


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid])
@pytest.mark.parametrize("damage", [None, {"route": "native"}, {"reason": "runtime"}, {"blocks": []}])
def test_resealed_fold_requires_an_actual_portable_route(tmp_path, method, damage):
    _search(method, tmp_path)
    if method is calibration_search:
        path = tmp_path / "cv.json"
        report = load_calibration_report(path)
        decision = report["candidates"][0]["folds"][0]["knn_decision"]
    else:
        path = next((tmp_path / "folds").glob("*.json"))
        report = study._read_receipt(path)
        decision = report["neighbors"]["1"]["knn_decision"]
    if damage is None:
        del decision["route"]
    else:
        decision["route"].update(damage)
    if method is calibration_search:
        _reseal(path, report)
        with pytest.raises(ValueError, match="route"):
            load_calibration_report(path)
    else:
        study._write_receipt(path, report)
    with pytest.raises(ValueError, match="route"):
        _search(method, tmp_path)


def test_deleted_decisions_still_conflict_with_structural_grid(tmp_path):
    path = tmp_path / "cv.json"
    calibration_search(_model("stock"), {"knn_policy": ["checked"]}, *_data(),
                       cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    del report["identity"]["knn_decision"]
    for fold in report["candidates"][0]["folds"]:
        del fold["knn_decision"]
    report["fingerprint"] = evaluation._digest(report["identity"])
    _reseal(path, report)
    with pytest.raises(ValueError, match="KNN decision"):
        load_calibration_report(path)


def test_comparison_rejects_resealed_evaluation_without_decision(tmp_path):
    args = ({"case": (_model(), {})}, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    path = tmp_path / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    assert record["evaluation"]["status"] == "valid"
    del record["evaluation"]["diagnostics"]["knn_decision"]
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="decision"):
        run_comparison(*args, output_dir=tmp_path)


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid, calibration_rank_search])
def test_replay_binds_diagnostic_settings(method, tmp_path):
    with config_context(working_memory=64, enable_cython_pairwise_dist=True):
        assert _search(method, tmp_path)["selected_mean_score"] == 1.
        for change in (dict(working_memory=32), dict(enable_cython_pairwise_dist=False)):
            with config_context(**change), pytest.raises(ValueError, match="incompatible"):
                _search(method, tmp_path)


def test_pipeline_uses_fitted_recipient_for_evaluation_and_replacement_for_search():
    X, y = _data()
    pipeline = Pipeline([("scale", StandardScaler(with_mean=False)), ("head", _model())]).fit(X, y)
    with pytest.raises(ValueError, match="checked"):
        evaluate_classifier(pipeline, X, y)
    for grid in ({"head": [_model("stock")]}, {"head__knn_policy": ["stock"]}):
        result = calibration_search(pipeline, grid, X, y, cv=2)
        assert not result.report["is_fallback"]
        assert result.estimator.named_steps["head"].knn_policy_ == "stock"


def test_comparison_preflights_all_ordered_grids(tmp_path):
    mixed = tuple(OrderedDict(knn_policy=[policy]) for policy in ("stock", "checked"))
    models = {"first": (_model("stock"), {}), "mixed": (_model(), mixed)}
    destination = tmp_path / "comparison"
    with pytest.raises(ValueError, match="policy"):
        run_comparison(models, *_data(), *_data(), output_dir=destination)
    assert not destination.exists()


def test_failed_head_verification_is_never_a_candidate_failure(tmp_path, monkeypatch):
    fitted = _model().fit(*_data())

    def broken(model, **kwargs):
        raise ValueError("unverified head")

    monkeypatch.setattr(_checked, "_verify", broken)
    with pytest.raises(CheckedKNNError):
        evaluate_classifier(fitted, *_data())
    for method in (calibration_search, calibration_knn_grid):
        with pytest.raises(CheckedKNNError):
            _search(method, tmp_path / method.__name__)


def test_checked_named_pandas_refit_and_evaluation():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    frame = pd.DataFrame(X, columns=["east", "west"])
    with config_context(transform_output="pandas"):
        result = calibration_search(_model().set_params(knn_normalization="sd"), {}, frame, y, cv=2)
        held = evaluate_classifier(result, frame, y)
        assert held["diagnostics"]["knn_decision"]["backend"] == "portable"
        assert held["predictions"]["predicted_labels"] == y.tolist()
        with pytest.raises(ValueError, match="feature names"):
            result.estimator.predict(frame.iloc[:, ::-1])


def test_stripped_current_pickle_is_not_legacy_stock():
    fitted = _model().fit(*_data())
    for key in ("knn_policy", "knn_policy_", "knn_backend_", "_knn_state_version"):
        delattr(fitted, key)
    with pytest.raises(ValueError, match="policy"):
        pickle.loads(pickle.dumps(fitted))


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid])
def test_index_failure_is_not_a_failed_candidate(monkeypatch, tmp_path, method):
    from supervised_nmf._checked_index import Boxes

    def broken(train):
        raise RuntimeError("index construction failed")

    monkeypatch.setattr(Boxes, "build", staticmethod(broken))
    # General search only reaches this size on the full refit.
    n = 8192 if method is calibration_search else 16384
    x, y = np.tile(np.eye(2), (n // 2, 1)), np.arange(n) % 2
    opts = {} if method is calibration_search else {"checkpoint_dir": tmp_path}
    with pytest.raises(CheckedKNNError, match="index"):
        method(_model().set_params(n_components=2), {"n_neighbors": [1]}, x, y, cv=2, **opts)


@pytest.mark.parametrize("counts", [[1, 64, 65, 4096], [4096, 65, 64, 1], [65, 4096]])
def test_deferred_index_setup_charged_once_per_shared_fold(tmp_path, monkeypatch, counts):
    import time
    from supervised_nmf._checked_index import Boxes

    n = 4096
    x = np.random.default_rng(146).random((2 * n, 2))
    y = np.arange(2 * n) % 2
    build = Boxes.build
    builds = []

    def observe(train):
        builds.append(train.shape)
        return build(train)

    def search():
        return calibration_knn_grid(_model(), {"n_neighbors": counts}, x, y, cv=2,
                                    checkpoint_dir=tmp_path)

    monkeypatch.setattr(Boxes, "build", staticmethod(observe))
    # Advance the clock by one second per build and nothing else. A charge
    # left in a candidate's prediction time would count the same work twice.
    with monkeypatch.context() as patch:
        patch.setattr(time, "perf_counter", lambda: float(len(builds)))
        first = search()
    indexed = min(counts) <= 64
    assert builds == ([(n, 2)] * 2 if indexed else [])
    costs = first["compute_seconds"]
    assert costs["knn_reuse_setup_seconds"] == len(builds)
    assert costs["knn_prediction_seconds"] == costs["knn_shared_query_seconds"] == 0
    for row in first["representation_folds"]:
        assert row["neighbor_reuse_setup_seconds"] == float(indexed)
        for k in counts:
            head = row["neighbors"][str(k)]
            assert head["status"] == "valid" and head["prediction_seconds"] == 0
            route = head["knn_decision"]["route"]
            assert route["request"]["k"] == k
            assert route.get("boxes") == ("blocked" if k <= 64 else None)
        assert row["neighbors"][str(n)]["score"] == .5

    replay = search()
    assert replay["reused_representation_folds"] == 2 and replay["new_representation_fits"] == 0
    assert replay["compute_seconds"] == costs
    assert replay["candidates"] == first["candidates"]
    assert len(builds) == costs["knn_reuse_setup_seconds"]
    if not indexed:
        path = next((tmp_path / "folds").glob("*.json"))
        record = study._read_receipt(path)
        record["neighbor_reuse_setup_seconds"] = 1.0
        study._write_receipt(path, record)
        with pytest.raises(ValueError, match="setup time"):
            search()


def test_upper_index_fallback_replays_shared_setup(tmp_path):
    n, m = 65537, 66
    x = np.random.default_rng(610).uniform(.5, 1., (n + m, 2))
    x[m:m + 2] = np.eye(2) * 2
    x[[0, 32], 0] *= 2.**60
    rows = np.arange(len(x))
    folds = [(rows[m:], rows[:m]), (rows[:m], rows[m:])]
    counts = [65, 1, 64, 5]

    def search():
        return calibration_knn_grid(_model(), {"n_neighbors": counts}, x, rows % 2,
                                    folds=folds, checkpoint_dir=tmp_path)

    first = search()
    upper = next(r for r in first["representation_folds"] if r["representation_shape"][0] == n)
    assert upper["neighbor_reuse_setup_seconds"] > 0
    for k in counts:
        route = upper["neighbors"][str(k)]["knn_decision"]["route"]
        assert route["request"]["k"] == route["fitted"]["k"] == k
        assert "duplicate_rows_removed" not in route
        if k <= 64:
            assert route["box_rows"] == {"split": 64, "pruned": 2}
            assert route["split_dense_rows"] == 2
        else:
            assert "boxes" not in route
    replay = search()
    assert replay["reused_representation_folds"] == 2
    assert replay["candidates"] == first["candidates"]
    assert replay["compute_seconds"] == first["compute_seconds"]


@pytest.mark.parametrize("kind", ["eager", "compact"])
def test_shared_setup_receipt_checks_actual_vote_path(kind, tmp_path):
    if kind == "eager":
        n, m = 8192, 64
        counts = list(range(1, 17))
        x = np.random.default_rng(21).uniform(.1, 1., (n + m, 2))
    else:
        n, m = 4096, 129
        counts = [1, 5]
        x = np.eye(2)[np.arange(n + m) % 2]
    rows = np.arange(n + m)
    folds = [(rows[m:], rows[:m]), (rows[:m], rows[m:])]

    def search():
        return calibration_knn_grid(_model(), {"n_neighbors": counts}, x, rows % 2,
                                    folds=folds, checkpoint_dir=tmp_path)

    search()
    assert search()["reused_representation_folds"] == 2
    path = next(p for p in (tmp_path / "folds").glob("*.json")
                if study._read_receipt(p)["representation_shape"][0] == n)
    record = study._read_receipt(path)
    field = "boxes" if kind == "eager" else "duplicate_rows_removed"
    assert all(field in head["knn_decision"]["route"] for head in record["neighbors"].values())
    assert record["neighbor_reuse_setup_seconds"] == 0
    record["neighbor_reuse_setup_seconds"] = 1.0
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="setup time"):
        search()
    if kind == "eager":
        # The fit determines whether the fold table is bypassed even
        # when individual votes omit optional box diagnostics.
        for heads in ([record["neighbors"]["1"]], record["neighbors"].values()):
            for head in heads:
                route = head["knn_decision"]["route"]
                for key in list(route):
                    if key.startswith("box"):
                        del route[key]
            study._write_receipt(path, record)
            with pytest.raises(ValueError, match="setup time"):
                search()


@pytest.mark.parametrize("m", [128, 129])
def test_shared_setup_receipt_requires_an_eligible_table_or_index(m, tmp_path):
    n = 4096
    x = np.random.default_rng(902).uniform(.5, 1., (n + m, 2))
    y = np.arange(n + m) % 2
    rows = np.arange(n + m)
    folds = [(rows[m:], rows[:m]), (rows[:m], rows[m:])]

    def search():
        return calibration_knn_grid(_model(), {"n_neighbors": list(range(65, 81))},
                                    x, y, folds=folds, checkpoint_dir=tmp_path)

    first = search()
    assert search()["reused_representation_folds"] == 2
    for record in first["representation_folds"]:
        assert (record["neighbor_reuse_setup_seconds"] > 0) == (m == 128)
    if m == 129:
        path = next((tmp_path / "folds").glob("*.json"))
        record = study._read_receipt(path)
        record["neighbor_reuse_setup_seconds"] = 1.0
        study._write_receipt(path, record)
        with pytest.raises(ValueError, match="setup time"):
            search()


@pytest.mark.parametrize("m", [128, 129])
def test_shared_estimates_yield_to_deferred_index_above_tile_limit(m):
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._checked_math import vote

    n = 4096
    rng = np.random.default_rng(147)
    t, q = rng.random((n, 2)), rng.random((m, 2))
    y = np.arange(n) % 2
    head = KNeighborsClassifier(algorithm="brute").fit(t, y)
    counts = [65, *range(1, 16)]
    order = study._fold_order(counts, n)
    assert order.share_estimates
    setups = []
    for k in counts:
        args = t, y, q, k, "uniform", "portable"
        labels, scores, route = vote(*args, fold_order=order, fitted_head=head)
        expected, probabilities, _ = vote(*args)
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(scores, probabilities)
        assert route.get("boxes") == ("blocked" if m == 129 and k <= 64 else None)
        assert (order._data is not None) == (m == 128)
        setups.append(order.setup_seconds)
    # k=65 can prepare shared distances but cannot build the spatial index.
    assert setups[0] == (setups[1] if m == 128 else 0.0)
    assert setups[1] > 0 and len(set(setups[1:])) == 1


@pytest.mark.parametrize("parameter", ["projection_workers", "projection_native_threads"])
def test_checked_serial_guard_uses_stored_integer(parameter):
    class Misleading(int):
        def __ne__(self, other):
            return False

    setting = {parameter: Misleading(2)}
    from supervised_nmf.evaluation import _serial_worker_overrides, _check_serial_workers, _SerialTimingError
    model = _model().set_params(**setting)
    assert _serial_worker_overrides(model)[parameter] == 1
    with pytest.raises(_SerialTimingError, match="Serial"):
        _check_serial_workers(model)
    model.set_params(**_serial_worker_overrides(model))
    _check_serial_workers(model)


@pytest.mark.parametrize("disabled", ["passthrough", None])
def test_inner_grid_effective_disabled_step(disabled):
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    pipe = Pipeline([("pre", _model()), ("head", KNeighborsClassifier(n_neighbors=1))])
    inner = GridSearchCV(pipe, {"pre": [disabled]}, cv=2, n_jobs=1)
    assert search_decision(inner) is None
    inner.param_grid = {"pre": [disabled, _model()]}
    with pytest.raises(ValueError, match="direct"):
        search_decision(inner)


def test_checked_voter_rejected_before_parallel_fit_and_fitted_evaluation():
    from sklearn.ensemble import VotingClassifier
    from supervised_nmf._knn_policy import search_decision

    voter = VotingClassifier([("a", _model()), ("b", _model("stock"))], voting="soft", n_jobs=2)
    with pytest.raises(ValueError, match="direct"):
        calibration_search(voter, {}, *_data(), cv=2)
    assert search_decision(voter, [{"a": "drop"}]) is None
    voter.set_params(n_jobs=1).fit(*_data())
    voter.set_params(a="drop")
    with pytest.raises(ValueError, match="direct"):
        evaluate_classifier(voter, *_data())


def test_numpy_grid_key_and_refit_decision_replay(tmp_path):
    grid = {np.str_("n_neighbors"): [1], "knn_policy": ["checked"]}
    path = tmp_path / "cv.json"
    for _ in range(2):
        archive = tmp_path / "folds.json"
        calibration_search(_model("stock"), grid, *_data(), cv=2, checkpoint_path=archive, refit=False)
        load_calibration_report(archive)
        calibration_search(_model("stock"), grid, *_data(), cv=2, checkpoint_path=path)
        report = json.loads(path.read_bytes())
    del report["final_fit_attempts"][-1]["knn_decision"]
    _reseal(path, report)
    with pytest.raises(ValueError, match="refitted"):
        calibration_search(_model("stock"), grid, *_data(), cv=2, checkpoint_path=path)


@pytest.mark.parametrize("field", ["selected_parameters", "selected_mean_score"])
def test_comparison_selection_is_bound_to_cv(tmp_path, field):
    args = ({"case": (_model(), {"n_neighbors": [1]})}, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    run_comparison(*args, output_dir=tmp_path)
    path = tmp_path / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    record[field] = {"n_neighbors": 3} if field == "selected_parameters" else 0.
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="selection"):
        run_comparison(*args, output_dir=tmp_path)


def test_diagnostic_replay_verifies_helpers_before_call(monkeypatch):
    from supervised_nmf import _neighbors

    x, y = _data()
    model = _model().fit(x, y)
    expected = model.predict_proba(x)

    def replaced(*args, **kwargs):
        raise AssertionError("unverified helper should never execute")

    monkeypatch.setattr(_neighbors._classification, "_get_weights", replaced)
    np.testing.assert_array_equal(model.predict_proba(x), expected)
    with config_context(enable_cython_pairwise_dist=False), pytest.raises(CheckedKNNError):
        model.predict_proba(x)


def test_checked_counts_are_consumed_only_once_per_operation():
    class Count(np.int64):
        used = False

        def __index__(self):
            if self.used:
                raise RuntimeError("count consumed twice")
            self.used = True
            return self.item()

    x, y = _data()
    model = _model().set_params(projection_workers=Count(1), projection_native_threads=Count(1))
    model.fit(x, y)
    assert model.projection_workers.used and model.projection_native_threads.used
    for operation in (model.predict, model.predict_proba, model.predict_with_probabilities):
        model.projection_workers.used = model.projection_native_threads.used = False
        operation(x)
        assert model.projection_workers.used and model.projection_native_threads.used


@pytest.mark.parametrize("key", ["k", "d"])
def test_route_matches_numpy_constructor_dimensions(tmp_path, key):
    path = tmp_path / "cv.json"
    model = _model().set_params(n_neighbors=np.int64(1), n_components=np.int64(2))
    calibration_search(model, {}, *_data(), cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    route = report["candidates"][0]["folds"][0]["knn_decision"]["route"]
    route["request"][key] += 1
    _reseal(path, report)
    with pytest.raises(ValueError):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        calibration_search(model, {}, *_data(), cv=2, refit=False, checkpoint_path=path)



@pytest.mark.parametrize("field, replacement", [("d", 65), ("weighted", True)])
def test_recovered_shared_route_matches_representation(tmp_path, field, replacement):
    _search(calibration_knn_grid, tmp_path)
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    request = record["neighbors"]["1"]["knn_decision"]["route"]["request"]
    assert request[field] != replacement
    request[field] = replacement
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="route"):
        _search(calibration_knn_grid, tmp_path)


def test_comparison_cannot_reuse_a_fold_route(tmp_path):
    args = ({"case": (_model(), {})}, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    path = tmp_path / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    routes = record["evaluation"]["diagnostics"]["knn_decision"]["routes"]
    routes[0]["request"].update(n=16, m=4)
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="route"):
        run_comparison(*args, output_dir=tmp_path)


@pytest.mark.parametrize("name", ["knn_policy", "knn_backend"])
def test_rank_search_allows_unrelated_step_replacements(name, tmp_path):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier

    pipeline = Pipeline([(name, StandardScaler()), ("pca", PCA(svd_solver="full", random_state=17)),
                         ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    grid = {name: ["passthrough"], "pca__n_components": [1]}
    result = calibration_rank_search(pipeline, grid, *_data(), cv=2, rank_parameter="pca__n_components",
                                     max_expansions=0, checkpoint_dir=tmp_path)
    assert result["stages"][0]["candidates"][0]["valid"]


@pytest.mark.parametrize("k", [1, 11])
def test_shared_failure_before_prediction_survives_resume(tmp_path, k):
    grid = {"n_components": [2, None], "n_neighbors": [k]}
    model = _model()
    first = calibration_knn_grid(model, grid, *_data(), cv=2, checkpoint_dir=tmp_path)
    second = calibration_knn_grid(model, grid, *_data(), cv=2, checkpoint_dir=tmp_path)
    assert second["reused_representation_folds"] == 4
    assert second["selected_parameters"] == first["selected_parameters"]
    for report in (first, second):
        assert [c["valid"] for c in report["candidates"]] == [k == 1, False]
    for a, b in zip(first["candidates"], second["candidates"]):
        assert a["folds"] == b["folds"]


def test_evaluation_does_not_use_fitted_names_as_parameter_prefixes():
    from sklearn.model_selection import GridSearchCV

    class Name(str):
        def __add__(self, other):
            raise AssertionError("Fitted name used as an override prefix.")

    x, y = _data()
    stock = Pipeline([("scale", StandardScaler(with_mean=False)), ("model", _model("stock"))])
    fitted = GridSearchCV(stock, {}, cv=2, n_jobs=1, error_score="raise").fit(x, y)
    expected = evaluate_classifier(fitted, x, y)
    steps = fitted.best_estimator_.steps
    steps[-1] = (Name("model"), steps[-1][1])
    for _ in range(2):
        actual = evaluate_classifier(fitted, x, y)
        assert actual["status"] == "valid" and actual["predictions"] == expected["predictions"]


@pytest.mark.parametrize("wrapper", ["frozen", "prefit_threshold", "fitted_threshold"])
@pytest.mark.parametrize("fitted", ["stock", "checked"])
def test_evaluation_follows_the_actual_prefit_recipient(wrapper, fitted):
    from sklearn.frozen import FrozenEstimator
    from sklearn.model_selection import FixedThresholdClassifier

    x, y = _data()
    pending = "checked" if fitted == "stock" else "stock"
    if wrapper == "fitted_threshold":
        model = FixedThresholdClassifier(_model(fitted)).fit(x, y)
        model.estimator = _model(pending).fit(x, y)
        model.estimator_.set_params(knn_policy=pending)
    else:
        child = _model(fitted).fit(x, y).set_params(knn_policy=pending)
        model = (FrozenEstimator if wrapper == "frozen" else FixedThresholdClassifier)(child)
    if fitted == "checked":
        with pytest.raises(ValueError, match="checked"):
            evaluate_classifier(model, x, y)
    else:
        result = evaluate_classifier(model, x, y)
        assert result["status"] == "valid" and result["predictions"]["predicted_labels"] == y.tolist()


@pytest.mark.parametrize("replacement", ["head", "steps", "same_call", "nested"])
@pytest.mark.parametrize("effective", ["stock", "checked"])
def test_inner_grid_replacement_discards_prior_step_settings(replacement, effective):
    from sklearn.model_selection import GridSearchCV

    x, y = _data()
    old = "stock" if effective == "checked" else "checked"
    base = Pipeline([("head", _model("stock"))])
    params = {"estimator__head__knn_policy": [old]}
    grid = {"head": [_model(effective)]}
    if replacement == "steps":
        grid = {"steps": [[("head", _model(effective))]]}
    elif replacement == "same_call":
        grid = {"head": [_model(old)], "head__knn_policy": [effective]}
    elif replacement == "nested":
        base = Pipeline([("pipe", base)])
        params = {"estimator__pipe__head__knn_policy": [old]}
        grid = {"pipe__head": [_model(effective)]}
    model = GridSearchCV(base, grid, cv=2, n_jobs=1, error_score="raise")
    if effective == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(model, params, x, y, cv=2)
    else:
        result = calibration_search(model, params, x, y, cv=2)
        assert not result.report["is_fallback"]
        best = result.estimator.best_estimator_
        if replacement == "nested":
            best = best.named_steps["pipe"]
        assert best.named_steps["head"].knn_policy_ == "stock"


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("effective", ["stock", "checked"])
def test_replacement_of_a_search_space_takes_precedence(randomized, effective):
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    old = "checked" if effective == "stock" else "stock"
    kwargs = dict(cv=2, n_jobs=1, error_score="raise")
    initial = {"knn_policy": [old]}
    if randomized:
        key = "param_distributions"
        inner = RandomizedSearchCV(_model("stock"), initial, n_iter=1, random_state=13, **kwargs)
    else:
        key = "param_grid"
        inner = GridSearchCV(_model("stock"), initial, **kwargs)
    outer = GridSearchCV(inner, {key: [{"knn_policy": [effective]}]}, **kwargs)
    # Three nested two-fold splits must leave two training rows per class.
    x, y = np.tile(np.eye(2), (16, 1)), np.tile([0, 1], 16)
    if effective == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(outer, {}, x, y, cv=2)
    else:
        result = calibration_search(outer, {}, x, y, cv=2)
        assert result.estimator.best_estimator_.best_estimator_.knn_policy_ == "stock"


def test_random_search_checks_independent_steps_without_a_cartesian_product(monkeypatch):
    from sklearn.model_selection import RandomizedSearchCV
    from supervised_nmf import _knn_policy, _knn_preflight

    head = _model("stock")
    steps = [(f"s{i}", "passthrough") for i in range(20)]
    grid = {name: [None, StandardScaler(with_mean=False)] for name, _ in steps}
    inner = RandomizedSearchCV(Pipeline([*steps, ("head", head)]), grid, n_iter=1,
                               cv=2, n_jobs=1, random_state=13)
    visits = 0

    def observe(model):
        nonlocal visits
        if model is head:
            visits += 1
            assert visits <= 2, "unrelated choices led to repeated scans of one head"
        return vars(model)

    monkeypatch.setattr(_knn_preflight, "vars", observe, raising=False)
    assert _knn_policy.search_decision(inner) is None
    grid["s19"].append(_model())
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        _knn_policy.search_decision(inner)


@pytest.mark.parametrize("fitted", ["stock", "checked"])
def test_bagging_uses_fitted_members_instead_of_the_template(fitted):
    from sklearn.ensemble import BaggingClassifier

    x, y = _data()
    old = "stock" if fitted == "checked" else "checked"
    template = _model(old).fit(x, y).set_params(knn_policy=fitted)
    model = BaggingClassifier(estimator=template, n_estimators=1, bootstrap=False,
                              random_state=13, n_jobs=1).fit(x, y)
    assert model.estimator_.knn_policy_ == old
    assert model.estimators_[0].knn_policy_ == fitted
    if fitted == "checked":
        with pytest.raises(ValueError, match="checked"):
            evaluate_classifier(model, x, y)
    else:
        result = evaluate_classifier(model, x, y)
        assert result["status"] == "valid" and result["predictions"]["predicted_labels"] == y.tolist()


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("effective", ["stock", "checked"])
def test_successive_halving_recognizes_the_effective_search_space(randomized, effective):
    # Inspect both experimental wrappers without enabling them globally.
    from sklearn.model_selection._search_successive_halving import (
        HalvingGridSearchCV, HalvingRandomSearchCV,
    )
    from supervised_nmf._knn_policy import search_decision

    cls = HalvingRandomSearchCV if randomized else HalvingGridSearchCV
    initial = "stock" if effective == "checked" else "checked"
    search = cls(_model(initial), {"knn_policy": [effective]}, cv=2, n_jobs=1, random_state=13)
    if effective == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search)
    else:
        assert search_decision(search) is None


def test_bagging_prediction_ignores_a_later_refit_of_the_template():
    from sklearn.ensemble import BaggingClassifier

    x, y = _data()
    base = _model("stock")
    model = BaggingClassifier(estimator=base, n_estimators=2, bootstrap=False,
                              random_state=13, n_jobs=1).fit(x, y)
    before = evaluate_classifier(model, x, y)
    base.set_params(knn_policy="checked").fit(x, y)
    after = evaluate_classifier(model, x, y)
    assert before["status"] == after["status"] == "valid"
    assert before["predictions"] == after["predictions"]


@pytest.mark.parametrize("policy", ["stock", "checked"])
@pytest.mark.parametrize("training", [True, False])
def test_named_pair_identifies_the_pipeline_recipient(policy, training):
    from collections import namedtuple
    from supervised_nmf._knn_policy import search_decision

    step = namedtuple("Step", "name estimator")
    x, y = _data()
    pipe = Pipeline([step("head", _model(policy))])
    if training:
        if policy == "checked":
            with pytest.raises(ValueError, match="direct NMFClassifier"):
                search_decision(pipe)
        else:
            assert search_decision(pipe) is None
        return
    pipe.fit(x, y)
    if policy == "checked":
        with pytest.raises(ValueError, match="checked"):
            evaluate_classifier(pipe, x, y)
    else:
        result = evaluate_classifier(pipe, x, y)
        assert result["status"] == "valid" and result["predictions"]["predicted_labels"] == y.tolist()


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_wrapped_policy_inspection_leaves_custom_sequences_unresolved(policy):
    from supervised_nmf._knn_policy import _nested_checked

    def unexpected(*args):
        raise AssertionError("User sequence method invoked during policy check.")

    class Steps(list):
        __len__ = __iter__ = __getitem__ = unexpected

    class Pair(tuple):
        __len__ = __iter__ = __getitem__ = unexpected

    model = _model(policy).fit(*_data())
    for steps in (Steps([("head", model)]), [Pair(("head", model))]):
        pipe = Pipeline(steps)
        assert _nested_checked(pipe, None, fitted=True) is None
        assert _nested_checked(pipe, None) is None
        inverse = "stock" if policy == "checked" else "checked"
        assert _nested_checked(pipe, [{"head__knn_policy": inverse}]) is None


@pytest.mark.parametrize("selection", [[], [False, False], np.zeros(2, dtype=bool), np.array([], dtype=int)])
def test_static_empty_selection_never_uses_the_checked_transformer(selection):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    unused = _model("stock")
    columns = ColumnTransformer([("unused", unused, selection)], remainder="passthrough")
    pipe = Pipeline([("cols", columns), ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    pipe.fit(x, y)
    before = evaluate_classifier(pipe, x, y)
    unused.set_params(knn_policy="checked").fit(x, y)
    after = evaluate_classifier(pipe, x, y)
    assert after["status"] == "valid" and after["predictions"] == before["predictions"]
    assert not calibration_search(pipe, {}, x, y, cv=2).report["is_fallback"]


@pytest.mark.parametrize("selection", [[0, 1], [True, True], np.ones(2, dtype=bool)])
def test_nonempty_checked_transformers_still_require_direct_use(selection):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    columns = ColumnTransformer([("used", _model(), selection)])
    pipe = Pipeline([("cols", columns), ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        calibration_search(pipe, {}, x, y, cv=2)
    pipe.fit(x, y)
    with pytest.raises(ValueError, match="checked"):
        evaluate_classifier(pipe, x, y)


def test_fitted_column_selection_uses_resolved_indices():
    from sklearn.compose import ColumnTransformer

    x, y = _data()
    unused = _model("stock")
    columns = ColumnTransformer([("unused", unused, lambda values: [])], remainder="passthrough")
    pipe = Pipeline([("cols", columns), ("head", _model("stock"))]).fit(x, y)
    before = evaluate_classifier(pipe, x, y)
    unused.set_params(knn_policy="checked").fit(x, y)
    after = evaluate_classifier(pipe, x, y)
    assert after["status"] == "valid" and after["predictions"] == before["predictions"]


@pytest.mark.parametrize("policy", ["checked", "stock"])
@pytest.mark.parametrize("key", ["init", "init__knn_policy"])
def test_boosting_initializer_follows_effective_search_settings(key, policy):
    from sklearn.ensemble import GradientBoostingClassifier
    from supervised_nmf._knn_policy import search_decision

    old = "stock" if policy == "checked" else "checked"
    outer = GradientBoostingClassifier(init=_model(old), n_estimators=1, random_state=13)
    candidates = [{key: _model(policy) if key == "init" else policy}]
    if policy == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(outer, candidates)
    else:
        assert search_decision(outer, candidates) is None


@pytest.mark.parametrize("policy", ["checked", "stock"])
def test_boosting_uses_the_fitted_initializer_for_evaluation(policy):
    from sklearn.ensemble import GradientBoostingClassifier

    x, y = _data()
    other = "stock" if policy == "checked" else "checked"
    model = GradientBoostingClassifier(init=_model(policy), n_estimators=1, random_state=13)
    model.fit(x, y)
    model.set_params(init=_model(other))
    assert model.init_.knn_policy_ == policy
    if policy == "checked":
        with pytest.raises(ValueError, match="checked"):
            evaluate_classifier(model, x, y)
    else:
        result = evaluate_classifier(model, x, y)
        assert result["status"] == "valid" and result["predictions"]["predicted_labels"] == y.tolist()


@pytest.mark.parametrize("replacement", [True, 1.0])
def test_comparison_preserves_selected_neighbor_type(tmp_path, replacement):
    args = ({"case": (_model(), {"n_neighbors": [1]})}, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    path = tmp_path / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    assert record["selected_parameters"] == {"n_neighbors": 1}
    record["selected_parameters"] = {"n_neighbors": replacement}
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="selection"):
        run_comparison(*args, output_dir=tmp_path)


@pytest.mark.parametrize("key, value", [
    ("working_memory", None), ("working_memory", True),
    ("enable_cython_pairwise_dist", None), ("enable_cython_pairwise_dist", 1),
])
def test_reader_requires_diagnostic_settings_even_after_consistent_edits(tmp_path, key, value):
    path = tmp_path / "cv.json"
    with config_context(working_memory=1, enable_cython_pairwise_dist=True):
        _search(calibration_search, tmp_path)
        report = load_calibration_report(path)
        records = [report["identity"], *report["candidates"][0]["folds"]]
        for record in records:
            decision = record["knn_decision"]
            if value is None:
                del decision[key]
            else:
                decision[key] = value
        report["fingerprint"] = evaluation._digest(report["identity"])
        _reseal(path, report)
        with pytest.raises(ValueError):
            calibration_search(_model(), {"n_components": [2], "n_neighbors": [1]},
                               *_data(), cv=2, refit=False, checkpoint_path=path)
        with pytest.raises(ValueError):
            load_calibration_report(path)


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid])
def test_replay_decision_preserves_boolean_type(tmp_path, method):
    with config_context(enable_cython_pairwise_dist=True):
        _search(method, tmp_path)
        if method is calibration_search:
            path = tmp_path / "cv.json"
            report = load_calibration_report(path)
            report["candidates"][0]["folds"][0]["knn_decision"]["enable_cython_pairwise_dist"] = 1
            _reseal(path, report)
        else:
            path = next((tmp_path / "folds").glob("*.json"))
            payload = study._read_receipt(path)
            payload["neighbors"]["1"]["knn_decision"]["enable_cython_pairwise_dist"] = 1
            study._write_receipt(path, payload)
        with pytest.raises(ValueError):
            _search(method, tmp_path)
        if method is calibration_search:
            with pytest.raises(ValueError):
                load_calibration_report(path)


@pytest.mark.parametrize("field", ["selected_parameters", "is_fallback"])
def test_comparison_checks_the_actual_refit_when_both_copies_change(tmp_path, field):
    args = ({"case": (_model(), {"n_neighbors": [1]})}, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    cv_path, path = tmp_path / "case-cv.json", tmp_path / "case-evaluation.json"
    cv, record = json.loads(cv_path.read_bytes()), json.loads(path.read_bytes())
    cv[field] = record[field] = {"n_neighbors": True} if field == "selected_parameters" else 0
    _reseal(cv_path, cv)
    record["cv_checkpoint_sha256"] = cv["checkpoint_sha256"]
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError):
        run_comparison(*args, output_dir=tmp_path)


@pytest.mark.parametrize("key, value", [("working_memory", True), ("enable_cython_pairwise_dist", 1)])
def test_checked_search_rejects_mistyped_settings_before_commit(tmp_path, key, value):
    with config_context(**{key: value}), pytest.raises(ValueError, match="diagnostic settings"):
        _search(calibration_search, tmp_path)
    assert not (tmp_path / "cv.json").exists()


def test_checked_runtime_supports_zero_and_numpy_settings(tmp_path):
    with config_context(working_memory=np.int64(0), enable_cython_pairwise_dist=np.bool_(True)):
        _search(calibration_search, tmp_path)
        _search(calibration_search, tmp_path)
        decision = load_calibration_report(tmp_path / "cv.json")["identity"]["knn_decision"]
        assert type(decision["working_memory"]) is int and decision["working_memory"] == 0
        assert decision["enable_cython_pairwise_dist"] is True


@pytest.mark.parametrize("selection", [
    slice(None, 2), slice(0, None), [True, True], np.ones(2, dtype=bool), [0, 1],
])
def test_inactive_remainder_is_ignored_by_calibration(selection):
    from sklearn.compose import ColumnTransformer

    x, y = _data()
    remainder = _model("stock")
    cols = ColumnTransformer([("all", "passthrough", selection)], remainder=remainder)
    pipe = Pipeline([("cols", cols), ("head", _model("stock"))]).fit(x, y)
    remainder.set_params(knn_policy="checked").fit(x, y)
    assert evaluate_classifier(pipe, x, y)["status"] == "valid"
    assert not calibration_search(pipe, {}, x, y, cv=2).report["is_fallback"]


@pytest.mark.parametrize("selection, inactive", [
    ([True, True], True), ([True, False], False), (slice(0, None), True), (slice(1, None), False),
    ([0, 1], True), ([0], False),
])
def test_remainder_uses_the_replacement_selectors(selection, inactive):
    from sklearn.compose import ColumnTransformer

    x, y = _data()
    initial = [True, False] if inactive else [True, True]
    cols = ColumnTransformer([("first", "passthrough", initial)], remainder=_model())
    pipe = Pipeline([("cols", cols), ("head", _model("stock"))])
    grid = {"cols__transformers": [[("new", "passthrough", selection)]]}
    if inactive:
        assert not calibration_search(pipe, grid, x, y, cv=2).report["is_fallback"]
    else:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, grid, x, y, cv=2)


def test_partial_checked_refit_does_not_accept_a_changed_display(tmp_path, monkeypatch):
    path = tmp_path / "cv.json"
    args = (_model("stock"), {"knn_policy": ["checked"], "n_neighbors": [1]}, *_data())
    write = evaluation.write_json

    def stop(target, record):
        write(target, record)
        if len(record["candidates"][0]["folds"]) == 1:
            raise InterruptedError

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(evaluation, "write_json", stop)
        calibration_search(*args, cv=2, checkpoint_path=path)
    original = path.read_bytes()
    report = json.loads(original)
    report["candidates"][0]["parameters"]["knn_policy"] = "stock"
    _reseal(path, report)
    with pytest.raises(ValueError):
        calibration_search(*args, cv=2, checkpoint_path=path)
    path.write_bytes(original)
    result = calibration_search(*args, cv=2, checkpoint_path=path)
    assert result.report["selected_parameters"]["knn_policy"] == result.estimator.knn_policy_ == "checked"


@pytest.mark.parametrize("method", [calibration_rank_search, calibration_knn_grid])
def test_outer_identity_preserves_runtime_types(tmp_path, method):
    with config_context(enable_cython_pairwise_dist=True):
        _search(method, tmp_path)
        path = tmp_path / "identity.json"
        payload = study._read_receipt(path)
        payload["calibration"]["knn_decision"]["enable_cython_pairwise_dist"] = 1
        study._write_receipt(path, payload)
        with pytest.raises(ValueError):
            _search(method, tmp_path)


@pytest.mark.parametrize("replacement", ["checked", "stock"])
def test_column_transformer_collection_does_not_inherit_a_sibling_override(replacement):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    old = "stock" if replacement == "checked" else "checked"
    cols = ColumnTransformer([("cut", _model("stock"), [0, 1])])
    pipe = Pipeline([("cols", cols), ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    grid = {"cols__transformers": [[("cut", _model(replacement), [0, 1])]],
            "cols__cut__knn_policy": [old]}
    if replacement == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, grid, x, y, cv=2)
    else:
        result = calibration_search(pipe, grid, x, y, cv=2)
        assert not result.report["is_fallback"]
        assert result.estimator["cols"].named_transformers_["cut"].knn_policy_ == "stock"


@pytest.mark.parametrize("remove_manifest", [False, True])
def test_rank_search_checks_saved_runtime_types_in_both_manifests(tmp_path, remove_manifest):
    with config_context(enable_cython_pairwise_dist=True):
        _search(calibration_rank_search, tmp_path)
        manifest = tmp_path / "identity.json"
        if remove_manifest:
            path = tmp_path / "report.json"
            payload = study._read_receipt(path)
            identity = payload["identity"]
            manifest.unlink()
        else:
            path = manifest
            payload = identity = study._read_receipt(path)
        identity["runtime"]["knn_decision"]["enable_cython_pairwise_dist"] = 1
        study._write_receipt(path, payload)
        with pytest.raises(ValueError):
            _search(calibration_rank_search, tmp_path)


@pytest.mark.parametrize("memory", [np.int16(1), np.int32(2048)])
@pytest.mark.parametrize("compiled", [True, False])
def test_numpy_diagnostic_settings_match_python_on_prediction_and_resume(tmp_path, memory, compiled):
    from sklearn import get_config

    x, y = _data()
    model = _model().fit(x, y)
    with config_context(working_memory=int(memory), enable_cython_pairwise_dist=compiled):
        expected = model.predict_with_probabilities(x)
        first = _search(calibration_search, tmp_path / "python")
        assert first["candidates"][0]["valid"]
    with config_context(working_memory=memory, enable_cython_pairwise_dist=np.bool_(compiled)):
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(model.predict_proba(x), expected[1])
            np.testing.assert_array_equal(model.predict(x), expected[0])
            actual = model.predict_with_probabilities(x)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            second = _search(calibration_search, tmp_path / "numpy")
            assert second["candidates"][0]["valid"]
            assert second["fingerprint"] == first["fingerprint"]
            assert _search(calibration_search, tmp_path / "python") == first
        assert get_config()["working_memory"] is memory
    with config_context(working_memory=int(memory), enable_cython_pairwise_dist=compiled):
        assert _search(calibration_search, tmp_path / "numpy") == second


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid])
@pytest.mark.parametrize("numpy_first", [True, False])
@pytest.mark.parametrize("compiled", [True, False])
def test_small_integer_memory_limits_do_not_poison_fold_reuse(tmp_path, method, numpy_first, compiled):
    limits = [np.int16(1), 1] if numpy_first else [1, np.int16(1)]
    outputs = []
    for limit in limits:
        with config_context(working_memory=limit, enable_cython_pairwise_dist=compiled):
            outputs.append(_search(method, tmp_path))
    assert outputs[0]["fingerprint"] == outputs[1]["fingerprint"]
    assert all(report["candidates"][0]["valid"] for report in outputs)
    if method is calibration_knn_grid:
        assert outputs[1]["reused_representation_folds"] == 2
    else:
        assert outputs[0] == outputs[1]


@pytest.mark.parametrize("compiled,memory", [(True, 64), (False, 64), (False, 0)])
def test_checked_sd_projects_and_scales_once_even_with_diagnostics(compiled, memory):
    import inspect
    import sys
    import warnings

    x, y = _data()
    model = _model().set_params(knn_normalization="sd").fit(x, y)
    scale, head = model.classifier_["scale"], model.classifier_["knn"]
    query = x[:2]
    raw = model.transform(query)
    scaled = raw / scale.scale_
    assert not np.array_equal(raw, scaled)
    # Observe actual qualified methods without replacing either transform.
    project = inspect.unwrap(NMFClassifier.transform).__code__
    transform = inspect.unwrap(StandardScaler.transform).__code__
    diagnostic = _checked.exe.call_nmf_knn_head.__code__
    vote = _checked.vote.__code__
    calls = []
    inputs = []

    def observe(frame, event, arg):
        if event != "call":
            return
        if frame.f_code is project and frame.f_locals["self"] is model:
            calls.append("project")
        elif frame.f_code is transform and frame.f_locals["self"] is scale:
            calls.append("scale")
        elif frame.f_code is diagnostic:
            calls.append(frame.f_locals["operation"])
            inputs.append(frame.f_locals["X"].copy())
        elif frame.f_code is vote:
            calls.append("vote")
            inputs.append(frame.f_locals["query"].copy())

    with config_context(enable_cython_pairwise_dist=compiled, working_memory=memory):
        with warnings.catch_warnings(record=True) as reference:
            warnings.simplefilter("always")
            head.predict_proba(scaled)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            previous = sys.getprofile()
            try:
                sys.setprofile(observe)
                labels, scores = model.predict_with_probabilities(query)
            finally:
                sys.setprofile(previous)
        if memory == 0:
            assert any("working_memory" in str(w.message) for w in reference)
            with warnings.catch_warnings(), pytest.raises(UserWarning, match="working_memory"):
                warnings.simplefilter("error")
                model.predict_with_probabilities(query)
    assert [(w.category, str(w.message)) for w in seen] == [
        (w.category, str(w.message)) for w in reference]
    assert calls == ["project", "scale"] + ([] if compiled else ["predict_proba"]) + ["vote"]
    for points in inputs:
        np.testing.assert_array_equal(points, scaled)
    np.testing.assert_array_equal(labels, y[:2])
    np.testing.assert_array_equal(scores, np.eye(2))


@pytest.mark.parametrize("damage", ["missing_scale", "replacement", "transform", "copy", "kneighbors"])
def test_checked_sd_rechecks_fitted_steps_on_each_direct_vote(monkeypatch, damage):
    x, y = _data()
    model = _model().set_params(knn_normalization="sd").fit(x, y)
    scale, head = model.classifier_["scale"], model.classifier_["knn"]

    def forbidden(*args, **kwargs):
        pytest.fail("An unverified method ran")

    with config_context(enable_cython_pairwise_dist=True, working_memory=64):
        expected = model.predict_proba(x)
        with monkeypatch.context() as patch:
            if damage == "missing_scale":
                patch.delattr(scale, "scale_")
            elif damage == "replacement":
                fresh = StandardScaler(with_mean=False).set_output(transform="default")
                patch.setattr(model.classifier_, "steps", [("scale", fresh), ("knn", head)])
            elif damage == "copy":
                patch.setattr(scale, "copy", False)
            elif damage == "transform":
                # Remove the instance override on teardown. Some pytest
                # versions restore a bound method in the instance dictionary.
                patch.setitem(vars(scale), "transform", forbidden)
            else:
                patch.setitem(vars(head), "kneighbors", forbidden)
            with _checked.record_routes() as routes, pytest.raises(CheckedKNNError):
                model.predict_proba(x)
            assert not routes
        np.testing.assert_array_equal(model.predict_proba(x), expected)


def test_checked_sd_skips_only_unused_ranking_bindings(monkeypatch):
    from sklearn.neighbors import _base

    x, y = _data()
    model = _model().set_params(knn_normalization="sd", weights="distance").fit(x, y)

    def forbidden(*args, **kwargs):
        pytest.fail("An unverified diagnostic ran")

    with config_context(enable_cython_pairwise_dist=True, working_memory=64):
        expected = model.predict_proba(x)
        monkeypatch.setattr(_base.ArgKmin, "compute", forbidden)
        monkeypatch.setattr(_checked.exe, "call_nmf_knn_head", forbidden)
        np.testing.assert_array_equal(model.predict_proba(x), expected)
        for change in (dict(enable_cython_pairwise_dist=False), dict(working_memory=0)):
            with config_context(**change), pytest.raises(CheckedKNNError, match="diagnostic"):
                model.predict_proba(x)
        # Exceptional magnitudes force replay even at ordinary runtime settings.
        with pytest.raises(CheckedKNNError, match="diagnostic"):
            _checked.checked_predict(model, np.full((1, 2), 2.**360), "predict_proba")
        with pytest.raises(CheckedKNNError):
            _checked.checked_predict(model, x.tolist(), "predict_proba")


@pytest.mark.parametrize("damage", ["ranking", "scale", "training"])
def test_checked_sd_rechecks_after_diagnostic_before_voting(monkeypatch, damage):
    from sklearn.neighbors import _base

    x, y = _data()
    model = _model().set_params(knn_normalization="sd").fit(x, y)
    replay = _checked.exe.call_nmf_knn_head
    operations = []

    def change_after_replay(head, points, operation, *args, **kwargs):
        result = replay(head, points, operation, *args, **kwargs)
        operations.append(operation)
        if damage == "ranking":
            monkeypatch.setattr(_base.ArgKmin, "compute", None)
        elif damage == "scale":
            model.classifier_["scale"].copy = False
        else:
            head._fit_X = head._fit_X.copy()
        return result

    monkeypatch.setattr(_checked.exe, "call_nmf_knn_head", change_after_replay)
    with config_context(enable_cython_pairwise_dist=False), _checked.record_routes() as routes:
        with pytest.raises(CheckedKNNError, match="diagnostics"):
            model.predict_proba(x)
    assert operations == ["predict_proba"]
    assert not routes


@pytest.mark.parametrize("helper", ["validate_data", "check_is_fitted", "get_tags", "_num_samples"])
def test_checked_sd_preserves_validation_helper_checks_before_scaling(monkeypatch, helper):
    from sklearn.preprocessing import _data as preprocessing
    from sklearn.utils import validation

    x, y = _data()
    model = _model().set_params(knn_normalization="sd").fit(x, y)
    owner = preprocessing if helper in ("validate_data", "check_is_fitted") else validation

    def changed(*args, **kwargs):
        pytest.fail("The changed scaler dependency ran.")

    with monkeypatch.context() as patch:
        patch.setattr(owner, helper, changed)
        with pytest.raises(CheckedKNNError):
            _checked.checked_predict(model, x, "predict_proba")


@pytest.mark.parametrize("case", [
    "disabled", "skip", "replace", "named", "range", "positions", "integer_table",
    "npindices", "partial", "active", "partial_table",
])
def test_checked_column_preflight_respects_the_training_schema(case, tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    prefix, grid, selection = [], {}, [0, 1]
    if case in ("named", "range", "positions", "integer_table", "partial_table"):
        pd = pytest.importorskip("pandas")
        names = None if case == "integer_table" else ["left", "right"]
        x = pd.DataFrame(x, columns=names)
    if case in ("disabled", "skip", "replace"):
        prefix = [("skip", {"skip": None, "disabled": "passthrough",
                            "replace": StandardScaler()}[case])]
        if case == "replace":
            grid = {"skip": ["passthrough"]}
    if case == "named":
        selection = ["left", "right"]
    elif case == "range":
        selection = slice("left", "right")
    elif case == "partial_table":
        selection = ["left"]
    elif case == "npindices":
        selection = [np.int64(0), np.int32(1)]
    elif case in ("partial", "active"):
        selection = [1]
    steps = [("used", "passthrough", selection)]
    if case == "active":
        steps.append(("other", _model(), slice(1, 2)))
    cols = ColumnTransformer(steps, remainder="drop" if len(steps) > 1 else _model())
    pipe = Pipeline([*prefix, ("cols", cols), ("head", KNeighborsClassifier(n_neighbors=1))])
    if case in ("partial", "active", "partial_table"):
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, grid, x, y, cv=2)
    elif case in ("positions", "integer_table"):
        for _ in range(2):
            run_comparison({"case": (pipe, grid)}, x, y, x, y, output_dir=tmp_path)
    else:
        assert not calibration_search(pipe, grid, x, y, cv=2).report["is_fallback"]


@pytest.mark.parametrize("selection", [slice(1, 1), [np.bool_(False), np.bool_(False)]])
def test_zero_column_transform_that_still_runs_is_preflighted(selection):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import FunctionTransformer

    def observe(data):
        assert data.shape[1] == 0
        raise RuntimeError("called with zero columns")

    x, y = _data()
    cols = ColumnTransformer([("inspect", FunctionTransformer(observe), selection)])
    with pytest.raises(RuntimeError, match="called with zero"):
        cols.fit_transform(x, y)
    cols = ColumnTransformer([("inspect", _model(), selection)])
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        calibration_search(Pipeline([("cols", cols), ("head", _model("stock"))]), {}, x, y, cv=2)


def test_rank_and_comparison_keep_named_column_selection_on_replay(tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier

    pd = pytest.importorskip("pandas")
    x, y = _data()
    x = pd.DataFrame(x, columns=["left", "right"])
    cols = ColumnTransformer([("a", "passthrough", ["left"]),
                              ("b", "passthrough", ["right"])], remainder=_model())
    pipe = Pipeline([("off", None), ("cols", cols), ("pca", PCA(svd_solver="full", random_state=17)),
                     ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    grid = {"pca__n_components": [1]}
    for _ in range(2):
        result = calibration_rank_search(pipe, grid, x, y, cv=2, rank_parameter="pca__n_components",
                                         max_expansions=0, checkpoint_dir=tmp_path / "rank")
        assert result["stages"][0]["candidates"][0]["valid"]
        run_comparison({"case": (pipe, grid)}, x, y, x, y, output_dir=tmp_path / "comparison")


def test_possible_column_change_still_rejects_checked_remainder():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import PolynomialFeatures

    x, y = _data()
    cols = ColumnTransformer([("all", "passthrough", [0, 1])], remainder=_model())
    pipe = Pipeline([("off", None), ("cols", cols), ("head", _model("stock"))])
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        calibration_search(pipe, {"off": ["passthrough", PolynomialFeatures()]}, x, y, cv=2)


@pytest.mark.parametrize("form", ["array_grid", "array_rows", "tuple_rows", "range_rows"])
@pytest.mark.parametrize("active", [False, True])
def test_passive_column_schema_preflight_for_numpy_containers(form, active, tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    selection = [0] if active else [0, 1]
    cols = ColumnTransformer([("use", "passthrough", selection)], remainder=_model())
    pipe = Pipeline([("skip", None), ("cols", cols), ("head", KNeighborsClassifier(n_neighbors=1))])

    def run():
        if form == "array_grid":
            report = calibration_search(pipe, {"skip": np.array(["passthrough"])}, x, y, cv=2).report
            assert not report["is_fallback"]
        else:
            rows = {"array_rows": list(x), "tuple_rows": tuple(x),
                    "range_rows": [range(2) if value else range(1, -1, -1) for value in y]}
            if not active and form == "array_rows":
                run_comparison({"case": (pipe, {})}, x, y, x, y, output_dir=tmp_path)
            run_comparison({"case": (pipe, {})}, rows[form], y, x, y, output_dir=tmp_path)

    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            run()
    else:
        run()


@pytest.mark.parametrize("container", [tuple, list])
@pytest.mark.parametrize("change_steps", [False, True])
@pytest.mark.parametrize("replacement, nested", [
    (True, None), (True, "stock"), (True, "checked"), (False, "stock"), (False, "checked"),
])
@pytest.mark.parametrize("initial", ["checked", "stock"])
def test_preflight_uses_actual_composition_replacement_semantics(
        tmp_path, container, change_steps, replacement, nested, initial):
    from sklearn.base import clone

    children = container([("head", _model(initial))])
    steps = [("head", _model())] if change_steps else children
    pipe = Pipeline(steps)
    options = {"steps": children} if change_steps else {}
    if replacement:
        options["head"] = _model("stock" if initial == "checked" else "checked")
    if nested is not None:
        options["head__knn_policy"] = nested
    configured = clone(pipe).set_params(**clone(options, safe=False))
    actual = configured.steps[0][1].knn_policy
    path = tmp_path / "search.json"
    grid = {key: [value] for key, value in options.items()}
    if actual == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, grid, *_data(), cv=2, checkpoint_path=path)
        assert not path.exists()
    else:
        result = calibration_search(pipe, grid, *_data(), cv=2, checkpoint_path=path)
        assert not result.report["is_fallback"]
        assert result.estimator.steps[0][1].knn_policy_ == "stock"


@pytest.mark.parametrize("name", ["estimator", "init", "final_estimator", "estimators", "transformer_list"])
@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_step_name_cannot_add_an_independent_recipient(name, policy):
    from sklearn.base import clone

    pipe = Pipeline(((name, _model(policy)),))
    other = "checked" if policy == "stock" else "stock"
    pipe.set_params(**{name: _model(other)})
    assert clone(pipe).steps[0][1].knn_policy == policy
    if policy == "checked":
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, {}, *_data(), cv=2)
    else:
        assert not calibration_search(pipe, {}, *_data(), cv=2).report["is_fallback"]


@pytest.mark.parametrize("policy", ["stock", "checked"])
@pytest.mark.parametrize("case", ["numpy_step", "native", "numpy_columns", "both"])
def test_named_columns_survive_passive_grid_choices_and_checkpoint(case, policy, tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    pd = pytest.importorskip("pandas")
    x, y = _data()
    x = pd.DataFrame(x, columns=["left", "right"])
    step = "passthrough"
    if case in ("numpy_columns", "both"):
        step = np.str_(step)
    cols = ColumnTransformer([("a", step, ["left", "right"])], remainder=_model(policy))
    pipe = Pipeline([("skip", StandardScaler()), ("cols", cols),
                     ("head", KNeighborsClassifier(n_neighbors=1, n_jobs=1))])
    choices = ["passthrough"]
    if case in ("numpy_step", "both"):
        choices = np.array(choices)
    for _ in range(2):
        result = calibration_search(pipe, {"skip": choices}, x, y, cv=2,
                                    checkpoint_path=tmp_path / "named.json")
        assert result.report["candidates"][0]["valid"] and not result.report["is_fallback"]
        np.testing.assert_array_equal(result.estimator.predict(x), y)
        observed = evaluate_classifier(result.estimator, x, y)
        assert observed["status"] == "valid"
        np.testing.assert_array_equal(observed["predictions"]["predicted_labels"], y)
        with pytest.raises(ValueError, match="[Ff]eature names"):
            evaluate_classifier(result.estimator, x.iloc[:, ::-1], y)


@pytest.mark.parametrize("method", ["search", "comparison", "rank"])
@pytest.mark.parametrize("as_base", [True, False])
def test_checked_report_preserves_an_opaque_rank_display(tmp_path, method, as_base):
    from test_rank_search import _DisplayRank

    x, y = _data()
    model, grid = _model(), {"n_neighbors": [1]}
    if as_base:
        model.set_params(n_components=_DisplayRank(2))
    else:
        grid["n_components"] = [_DisplayRank(2)]
    if method == "rank" and as_base:
        grid["n_components"] = [2]
    for _ in range(2):
        if method == "search":
            path = tmp_path / "search.json"
            calibration_search(model, grid, x, y, cv=2, refit=False, checkpoint_path=path)
            report = load_calibration_report(path)
            assert report["candidates"][0]["valid"]
        elif method == "comparison":
            run_comparison({"case": (model, grid)}, x, y, x, y, output_dir=tmp_path)
        else:
            record = calibration_rank_search(model, grid, x, y, cv=2, max_expansions=0,
                                             checkpoint_dir=tmp_path)
            assert record["stages"][0]["candidates"][0]["valid"]


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("form", ["all", "mask", "swapped", "named", "named_positions",
                                  "named_slice", "subset", "remainder", "chain"])
def test_column_transformer_passes_selected_schema_to_nested_child(form, active):
    from sklearn.compose import ColumnTransformer
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    if form in ("subset", "remainder"):
        x = np.column_stack((x, np.zeros(len(x))))
    if form.startswith("named"):
        pd = pytest.importorskip("pandas")
        x = pd.DataFrame(x, columns=["left", "right"])
    names = ["left", "right"]
    selection = {"mask": [True, True], "swapped": [1, 0], "named": names[::-1],
                 "named_slice": slice("left", "right")}.get(form, [0, 1])
    inside = names if form.startswith("named") else [0, 1]
    inner = ColumnTransformer([("use", "passthrough", inside[:1] if active else inside)],
                              remainder=_model())
    if form == "remainder":
        outer = ColumnTransformer([("drop_last", "drop", [2])], remainder=inner)
    else:
        child = Pipeline([("skip", None), ("inner", inner)]) if form == "chain" else inner
        outer = ColumnTransformer([("pair", child, selection)])
    pipe = Pipeline([("cols", outer), ("head", KNeighborsClassifier(n_neighbors=1))])
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(pipe, {}, x, y, cv=2)
    else:
        assert not calibration_search(pipe, {}, x, y, cv=2).report["is_fallback"]


@pytest.mark.parametrize("axis", ["n_neighbors", "n_components"])
@pytest.mark.parametrize("base", [True, False])
def test_opaque_integral_geometry_is_bound_on_replay(tmp_path, axis, base):
    from test_rank_search import _DisplayRank

    path = tmp_path / "decision.json"
    model = _model()
    setting = _DisplayRank(2)
    if base:
        model.set_params(**{axis: setting})
    grid = {} if base else {axis: [setting]}
    args = (model, grid, *_data())
    calibration_search(*args, cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    assert report["candidates"][0]["valid"]
    calibration_search(*args, cv=2, refit=False, checkpoint_path=path)
    key = "d" if axis == "n_components" else "k"
    route = report["candidates"][0]["folds"][0]["knn_decision"]["route"]
    assert route["request"][key] == 2
    route["request"][key] = 1
    _reseal(path, report)
    with pytest.raises(ValueError):
        load_calibration_report(path)


@pytest.mark.parametrize("axis", ["n_neighbors", "n_components"])
@pytest.mark.parametrize("damage", ["missing", "substitution"])
def test_shared_checked_route_needs_its_fitted_dimensions(tmp_path, axis, damage):
    from test_rank_search import _DisplayRank

    grid = {"n_neighbors": [1], "n_components": [2]}
    grid[axis] = [_DisplayRank(2)]
    args = (_model(), grid, *_data())
    for _ in range(2):
        report = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
        assert report["candidates"][0]["valid"]
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    head = next(iter(record["neighbors"].values()))
    route = head["knn_decision"]["route"]
    if damage == "missing":
        del route["fitted"]
    else:
        route["fitted"]["k" if axis == "n_neighbors" else "d"] = 1
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="route"):
        calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("axis", ["n_components", "n_neighbors"])
@pytest.mark.parametrize("where", ["one", "all", "evaluation"])
def test_opaque_integer_cannot_borrow_another_candidates_route(tmp_path, axis, where):
    from test_rank_search import _DisplayRank

    if where == "evaluation":
        for count in (1, 2):
            args = ({"case": (_model(), {axis: [_DisplayRank(count)]})}, *_data(), *_data())
            run_comparison(*args, output_dir=tmp_path / str(count))
        file = "case-evaluation.json"
        path = tmp_path / "2" / file
        saved = json.loads(path.read_bytes())
        other = json.loads((tmp_path / "1" / file).read_bytes())
        saved["evaluation"]["diagnostics"]["knn_decision"]["routes"] = (
            other["evaluation"]["diagnostics"]["knn_decision"]["routes"])
        _reseal(path, saved, "evaluation_sha256")
        with pytest.raises(ValueError):
            run_comparison(*args, output_dir=tmp_path / "2")
        return

    path = tmp_path / "search.json"
    grid = {axis: [_DisplayRank(1), _DisplayRank(2)]}
    args = (_model(), grid, *_data())
    calibration_search(*args, cv=2, refit=False, checkpoint_path=path)
    report = load_calibration_report(path)
    a, b = report["candidates"]
    for i in range(1 if where == "one" else 2):
        a["folds"][i]["knn_decision"]["route"] = b["folds"][i]["knn_decision"]["route"]
    _reseal(path, report)
    with pytest.raises(ValueError):
        load_calibration_report(path)
    with pytest.raises(ValueError):
        calibration_search(*args, cv=2, refit=False, checkpoint_path=path)


@pytest.mark.parametrize("normalization", ["none", "sd"])
def test_eager_index_uses_fitted_width_on_replay(tmp_path, normalization):
    from test_rank_search import _DisplayRank

    class Rank(_DisplayRank):
        __hash__ = _DisplayRank.__hash__

        def __eq__(self, other):
            return type(other) is type(self) and super().__eq__(other)

    n, m = 8192, 64
    rows = np.arange(n + m)
    x = np.random.default_rng(21).uniform(.1, 1., (n + m, 2))
    folds = [(rows[m:], rows[:m]), (rows[:m], rows[m:])]
    model = _model().set_params(n_components=Rank(2), knn_normalization=normalization)

    def search():
        return calibration_knn_grid(model, {"n_neighbors": list(range(1, 17))}, x,
                                    rows % 2, folds=folds, checkpoint_dir=tmp_path)

    first = search()
    fold = next(r for r in first["representation_folds"] if r["representation_shape"][0] == n)
    assert fold["neighbor_reuse_setup_seconds"] == 0
    assert all("boxes" in v["knn_decision"]["route"] for v in fold["neighbors"].values())
    replay = search()
    assert replay["reused_representation_folds"] == 2
    assert first["candidates"] == replay["candidates"]


def test_checked_shared_grid_preserves_a_fitted_categorical_rank(tmp_path):
    from test_rank_search import _ConflictingRank

    args = (_model(), {"n_components": [_ConflictingRank(2)], "n_neighbors": [1]}, *_data())
    first = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert first["candidates"][0]["valid"]
    replay = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert replay["reused_representation_folds"] == 2


@pytest.mark.parametrize("field, changed", [
    ("width", 65), ("width", 2.0), ("rows", 11), ("rows", 10.0),
    ("head", 2), ("head", True), ("head", 1.0),
])
def test_checked_shared_route_matches_fold_fields(tmp_path, field, changed):
    _search(calibration_knn_grid, tmp_path)
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    if field == "head":
        record["neighbors"]["1"]["n_neighbors"] = changed
    else:
        record["representation_shape"][int(field == "width")] = changed
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="route"):
        _search(calibration_knn_grid, tmp_path)


def test_nested_column_selector_does_not_shorten_a_descending_named_slice():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import FunctionTransformer
    from supervised_nmf._knn_policy import search_decision

    pd = pytest.importorskip("pandas")
    x, y = _data()
    table = pd.DataFrame(np.column_stack((x, x)), columns=list("abcd"))
    seen = []

    def record(values):
        seen.append(tuple(values.columns))
        return values

    def nested(remainder, key):
        inner = ColumnTransformer([("first", "passthrough", [0, 1])], remainder=remainder)
        return ColumnTransformer([("outer", inner, key)])

    selection = slice("d", "a", -1)
    try:
        nested(FunctionTransformer(record), selection).fit_transform(table, y)
    except NotImplementedError:
        # Some releases reject non-unit steps before fitting a child.
        assert not seen
    else:
        assert seen == [("b", "a")]
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        search_decision(nested(_model(), selection), X=table, feature_names=table.columns.to_numpy())


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("wrapper", ["fixed", "tuned", "calibrated", "ovr", "ovo", "bagging", "boost", "self_training"])
def test_estimator_wrapper_handles_a_known_column_schema(wrapper, active):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
    from sklearn.semi_supervised import SelfTrainingClassifier
    from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
    from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
    from sklearn.neighbors import KNeighborsClassifier

    x, y = _data()
    key = [0] if active else [0, 1]
    cols = ColumnTransformer([("all", "passthrough", key)], remainder=_model())
    pipe = Pipeline([("cols", cols), ("head", KNeighborsClassifier(n_neighbors=1))])
    model = {
        "fixed": FixedThresholdClassifier(pipe),
        "tuned": TunedThresholdClassifierCV(pipe, cv=2),
        "calibrated": CalibratedClassifierCV(pipe, cv=2),
        "ovr": OneVsRestClassifier(pipe),
        "ovo": OneVsOneClassifier(pipe),
        "boost": GradientBoostingClassifier(init=pipe, n_estimators=1, random_state=13),
        "self_training": SelfTrainingClassifier(estimator=pipe),
        "bagging": BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0),
    }[wrapper]
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(model, {}, x, y, cv=2)
    else:
        assert not calibration_search(model, {}, x, y, cv=2).report["is_fallback"]


@pytest.mark.parametrize("mutation", [
    "extra", "missing", "infeasible", "not_entered", "other_fold", "other_group", "rank",
])
def test_checked_shared_receipt_must_describe_its_group(tmp_path, mutation):
    from copy import deepcopy

    args = (_model(), {"n_components": [2], "n_neighbors": [1, 11]}, *_data())
    calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    heads = record["neighbors"]
    if mutation == "extra":
        heads["2"] = deepcopy(heads["1"])
        heads["2"]["n_neighbors"] = 2
        route = heads["2"]["knn_decision"]["route"]
        route["request"]["k"] = route["fitted"]["k"] = 2
    elif mutation == "missing":
        del heads["11"]
    elif mutation == "infeasible":
        heads["11"]["n_neighbors"] = 10
    elif mutation == "not_entered":
        heads["1"] = deepcopy(heads["11"])
        heads["1"]["n_neighbors"] = 1
    elif mutation == "rank":
        record["parameters"]["n_components"] = 1
    elif mutation == "other_fold":
        record["fold"] = 1 - record["fold"]
    else:
        record["representation_key"] = "1" * 64
    study._write_receipt(path, record)
    with pytest.raises(ValueError):
        calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("width", [6, 7])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nested_bagging_preflight_uses_actual_grid_feature_count(array, width, dtype):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    values = [dtype(0.7)]
    grid = {"max_features": np.asarray(values) if array else values}

    def search(remainder):
        columns = ColumnTransformer([("part", "passthrough", slice(0, width))], remainder=remainder)
        pipe = Pipeline([("cols", columns), ("head", KNeighborsClassifier(n_neighbors=1))])
        base = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
        return GridSearchCV(base, grid, cv=2)

    if dtype is np.float32:
        # BaggingClassifier rejects this scalar. Do not silently turn it into
        # a valid Python float in the preflight scan.
        with pytest.raises(ValueError, match="max_features"):
            search("passthrough").fit(x, y)
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search(_model()), X=x)
        return
    fitted = search("passthrough").fit(x, y).best_estimator_
    used = len(fitted.estimators_features_[0])
    assert used in (6, 7)
    if used > width:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search(_model()), X=x)
    else:
        assert search_decision(search(_model()), X=x) is None


@pytest.mark.parametrize("key", ["n_components", "n_neighbors"])
@pytest.mark.parametrize("counts", [[1, 11], [11]])
def test_checked_shared_receipt_validates_numpy_string_parameters(tmp_path, key, counts):
    grid = {np.str_(name) if name == key else name: values
            for name, values in (("n_components", [2]), ("n_neighbors", counts))}
    args = (_model(), grid, *_data())
    calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    replay = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert replay["reused_representation_folds"] == 2
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    record["parameters"]["n_components"] = 1
    study._write_receipt(path, record)
    with pytest.raises(ValueError):
        calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("change", ["width", "rows", "missing", "setup"])
def test_checked_shared_shape_before_prediction(tmp_path, change):
    x = np.random.default_rng(21).uniform(.1, 1., (20, 8))
    model = _model().set_params(solver="cd", max_iter=1, tol=1e-4)
    args = (model, {"n_components": [2], "n_neighbors": [1, 11]}, x, _data()[1])
    calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    replay = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert replay["reused_representation_folds"] == 2
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    assert record["status"] == "nonconverged"
    assert record["representation_shape"] == [10, 2]
    if change == "setup":
        record["neighbor_reuse_setup_seconds"] = 1.0
    elif change == "missing":
        del record["representation_shape"]
    else:
        record["representation_shape"][int(change == "width")] = 65
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="setup time" if change == "setup" else "route"):
        calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)


def test_checked_shared_preflight_rejection_has_no_shape(tmp_path):
    args = (_model(), {"n_components": [2], "n_neighbors": [11]}, *_data())
    calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    replay = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert replay["reused_representation_folds"] == 2
    path = next((tmp_path / "folds").glob("*.json"))
    record = study._read_receipt(path)
    assert record["status"] == "failed" and "representation_shape" not in record
    record["representation_shape"] = [10, 2]
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="route"):
        calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("form", ["combined", "split", "array"])
@pytest.mark.parametrize("fraction", [True, False])
@pytest.mark.parametrize("active", [True, False])
def test_nested_bagging_checks_each_distinct_feature_count(form, fraction, active):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import GridSearchCV, ParameterGrid
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    sizes = [6, 8 if active else 7]
    choices = [v / 10 for v in sizes] if fraction else sizes
    if form == "split":
        grid = [{"max_features": [v]} for v in choices]
    else:
        grid = {"max_features": np.asarray(choices) if form == "array" else choices}

    def bag(remainder):
        columns = ColumnTransformer([("part", "passthrough", slice(0, 7))], remainder=remainder)
        pipe = Pipeline([("columns", columns), ("head", KNeighborsClassifier(n_neighbors=1))])
        return BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)

    trained = [bag("passthrough").set_params(**p).fit(x, y) for p in ParameterGrid(grid)]
    assert [len(m.estimators_features_[0]) for m in trained] == sizes
    search = GridSearchCV(bag(_model()), grid, cv=2)
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None
        assert not calibration_search(search, {}, x, y, cv=2).report["is_fallback"]


def test_checked_shared_opaque_group_key_preserves_the_encoded_display(tmp_path):
    from test_rank_search import _DisplayRank

    class Rank(_DisplayRank):
        def __new__(cls, value, witness):
            obj = super().__new__(cls, value)
            obj.witness = witness
            return obj

        def get_params(self, deep=True):
            return {"value": self._value, "witness": self.witness}

    def witness(scalar, view):
        return lambda: np.shares_memory(np.asarray(scalar), view)

    # The complete grid sees the owner of view. The first rank alone
    # needs the grouping rule for an unverified scalar owner.
    a = np.zeros(2, dtype=[("word", "u4")])
    b = a.copy()
    view = b[:1]
    grid = {"n_components": [Rank(1, witness(a[0], view)), Rank(2, witness(b[0], view))],
            "n_neighbors": [1]}
    args = (_model(), grid, *_data())
    original = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert original["unique_representations"] == 2
    replay = calibration_knn_grid(*args, cv=2, checkpoint_dir=tmp_path)
    assert replay["reused_representation_folds"] == 4


@pytest.mark.parametrize("field, values", [
    ("weights", ["uniform", "distance"]), ("knn_policy", ["checked"]),
])
def test_checked_numpy_text_grid_replay(tmp_path, field, values):
    x, y = _data()
    path = tmp_path / "cv.json"
    refit = tmp_path / "refit.json"
    grid = {np.str_(field): np.asarray(values), "n_neighbors": [1, 3]}
    for _ in range(2):
        calibration_search(_model(), grid, x, y, cv=2, refit=False, checkpoint_path=path)
        result = calibration_search(_model(), grid, x, y, cv=2, checkpoint_path=refit)
        assert not result.report["is_fallback"]
        assert len(result.report["candidates"]) == len(values) * 2
        head = result.estimator
        assert type(head.knn_policy_) is type(head.knn_backend_) is type(head.classifier_.weights) is str
        np.testing.assert_array_equal(head.predict(x), y)
        load_calibration_report(path)
    saved = json.loads(path.read_bytes())
    saved["candidates"][0]["parameters"][field] = "wrong"
    _reseal(path, saved)
    with pytest.raises(ValueError):
        load_calibration_report(path)


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_numpy_text_constructor_does_not_change_declared_parameters(tmp_path, policy):
    x, y = _data()
    model = _model(np.str_(policy)).set_params(weights=np.str_("distance"))
    model.fit(x, y)
    assert type(model.weights) is type(model.knn_policy) is np.str_
    assert type(model.knn_policy_) is type(model.knn_backend_) is str
    assert model.knn_policy_ == policy and model.knn_backend_ == "portable"
    np.testing.assert_array_equal(model.predict(x), y)
    path = tmp_path / "cv.json"
    refit = tmp_path / "refit.json"
    grid = {"n_neighbors": [1, 3]}
    for _ in range(2):
        calibration_search(model, grid, x, y, cv=2, refit=False, checkpoint_path=path)
        result = calibration_search(model, grid, x, y, cv=2, checkpoint_path=refit)
        assert not result.report["is_fallback"]
        load_calibration_report(path)
        assert not calibration_knn_grid(model, grid, x, y, cv=2, checkpoint_dir=tmp_path / "shared")["is_fallback"]


@pytest.mark.parametrize("field, value", [
    ("weights", "uniform"), ("knn_policy", "checked"),
])
def test_checked_option_dispatch_still_rejects_custom_text(field, value):
    class UserString(str):
        pass

    with pytest.raises(ValueError):
        _model().set_params(**{field: UserString(value)}).fit(*_data())
    with pytest.raises(ValueError):
        _model().set_params(**{field: np.str_("bad")}).fit(*_data())


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("low, high, candidates, cutoff, template", [
    (10, 10, 1, 8, 8), (8, 8, 1, 8, 10), (4, 10, 2, 7, 4),
    (4, 8, 1, 3, 4), (4, 8, 1, 4, 4), (2, 8, 1, 2, 4),
    (4, 10, 2, 8, 10), ("exhaust", 10, 2, 9, 8), ("smallest", 10, 1, 1, 9),
])
def test_halving_feature_resources_determine_the_active_remainder(
        randomized, low, high, candidates, cutoff, template):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import (
        HalvingGridSearchCV, HalvingRandomSearchCV,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))

    def search(remainder):
        ct = ColumnTransformer([("part", "passthrough", slice(0, cutoff))], remainder=remainder)
        pipe = Pipeline([("cols", ct), ("vote", KNeighborsClassifier(n_neighbors=1))])
        bag = BaggingClassifier(pipe, max_features=template, n_estimators=1, bootstrap=False, random_state=0)
        cls = HalvingRandomSearchCV if randomized else HalvingGridSearchCV
        extra = {"n_candidates": candidates} if randomized else {}
        aggressive = high == 8 and low in (2, 4)
        return cls(bag, {"random_state": list(range(candidates))}, resource="max_features",
                   factor=.5 if aggressive else 2, aggressive_elimination=aggressive,
                   min_resources=low, max_resources=high, cv=2, n_jobs=1, random_state=5, **extra)

    actual = search("passthrough").fit(x, y)
    # Some versions expose only the final iteration in cv_results_.
    history = getattr(actual, "all_cv_results_", actual.cv_results_)
    np.testing.assert_array_equal([p["max_features"] for p in history["params"]],
                                  np.repeat(actual.n_resources_, actual.n_candidates_))
    assert all(p["max_features"] == actual.n_resources_[step]
               for p, step in zip(history["params"], history["iter"], strict=True))
    assert len(actual.best_estimator_.estimators_features_[0]) == actual.n_resources_[-1]
    if max(actual.n_resources_) > cutoff:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search(_model()), X=x)
    else:
        assert search_decision(search(_model()), X=x) is None


@pytest.mark.parametrize("fraction, active", [(False, False), (False, True), (True, False), (True, True)])
def test_nested_bagging_preflight_combines_reachable_widths(monkeypatch, fraction, active):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf import _knn_policy as policy, _knn_preflight

    x, _ = _data()
    x = np.tile(x, (1, 1000))
    ct = ColumnTransformer([("part", "passthrough", slice(0, 1000))], remainder=_model())
    pipe = Pipeline([("cols", ct), ("head", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(BaggingClassifier(pipe, n_estimators=1), n_estimators=1)
    inner = [.25, .501 if active else .5] if fraction else list(range(1, 1002 if active else 1001))
    grid = {"max_features": list(range(1001, 2001)), "estimator__max_features": inner}
    search = RandomizedSearchCV(bag, grid, n_iter=1, random_state=13)
    visits = 0

    def inspect(model):
        nonlocal visits
        if model is pipe:
            visits += 1
            assert visits <= 1
        return vars(model)

    monkeypatch.setattr(_knn_preflight, "vars", inspect, raising=False)
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            policy.search_decision(search, X=x)
    else:
        assert policy.search_decision(search, X=x) is None
    assert visits == 1


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("factor", [np.float64(2), np.float32(2)])
@pytest.mark.parametrize("cutoff", [7, 8])
def test_halving_keeps_numpy_factor_semantics(randomized, factor, cutoff):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV, HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("part", "passthrough", slice(0, cutoff))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    cls = HalvingRandomSearchCV if randomized else HalvingGridSearchCV
    options = {"n_candidates": 2} if randomized else {}
    search = cls(bag, {"random_state": [1, 2]}, resource="max_features", min_resources=4, max_resources=10,
                 cv=2, n_jobs=1, factor=factor, random_state=13, **options)
    from sklearn.base import clone
    fit = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert fit.n_resources_ == [4, 8]
    if cutoff == 7:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("split", [True, False])
def test_outer_grid_over_halving_schedules_preserves_all_widths(active, split):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import GridSearchCV, ParameterGrid
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("part", "passthrough", slice(0, 7))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    inner = HalvingGridSearchCV(bag, {"random_state": [1]}, resource="max_features", min_resources="exhaust",
                                max_resources=10, cv=2, n_jobs=1, random_state=13)
    sizes = [6, 8 if active else 7]
    grid = [{"max_resources": [n]} for n in sizes] if split else {"max_resources": sizes}
    fitted = [clone(inner).set_params(**params, estimator__estimator__cols__remainder="passthrough").fit(x, y)
              for params in ParameterGrid(grid)]
    assert [len(m.best_estimator_.estimators_features_[0]) for m in fitted] == sizes
    search = GridSearchCV(inner, grid, cv=2)
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("numpy_min", [False, True])
@pytest.mark.parametrize("low, multiple", [(5, 1.8), (10, 1.8), (5, 2.6)])
@pytest.mark.parametrize("by_parity", [False, True])
def test_halving_mixed_numeric_schedule(randomized, numpy_min, low, multiple, by_parity):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV, HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 10))
    minimum = np.int64(low) if numpy_min else low
    factor = np.float32(multiple)
    cutoff = int(factor ** 1 * np.int64(low))
    if by_parity:
        cols = [("forward", "passthrough", slice(0, None, 2)),
                ("reverse", "passthrough", slice(-2 if low == 5 else -1, None, -2))]
    else:
        cols = [("left", "passthrough", slice(0, cutoff))]
    columns = ColumnTransformer(cols, remainder=_model())
    pipe = Pipeline([("cols", columns), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    cls = HalvingRandomSearchCV if randomized else HalvingGridSearchCV
    count = int(np.ceil(factor))
    options = {"n_candidates": count} if randomized else {}
    search = cls(bag, {"random_state": list(range(count))}, resource="max_features", min_resources=minimum,
                 max_resources=np.int64(count * low), cv=2, n_jobs=1, factor=factor, random_state=13, **options)
    control = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert control.n_resources_ == [low, int(factor ** 1 * minimum)]
    active = any((w % 2 != low % 2) if by_parity else w > cutoff for w in control.n_resources_)
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None

    if not by_parity:
        # Both neighboring cutoffs agree for NumPy and Python minima.
        columns.transformers = [("left", "passthrough", slice(0, cutoff - 1))]
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
        columns.transformers = [("left", "passthrough", slice(0, cutoff + 1))]
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("factor, low", [(2., 2049), (np.float16(2), 2049),
                                        (np.float16(2), np.int64(2049)), (.5, 2049)])
@pytest.mark.parametrize("by_parity", [True, False])
def test_halving_equal_resources_preserves_power_zero(randomized, factor, low, by_parity):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV, HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 1025))
    if by_parity:
        cols = [("forward", "passthrough", slice(0, None, 2)),
                ("reverse", "passthrough", slice(-2, None, -2))]
    else:
        cols = [("left", "passthrough", slice(0, 2048))]
    pipe = Pipeline([("cols", ColumnTransformer(cols, remainder=_model())),
                     ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    cls = HalvingRandomSearchCV if randomized else HalvingGridSearchCV
    options = {"n_candidates": 1} if randomized else {}
    search = cls(bag, {"random_state": [1]}, resource="max_features", min_resources=low,
                 max_resources=2049, cv=2, n_jobs=1, factor=factor, random_state=13, **options)
    control = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert control.n_resources_ == [min(int(factor ** 0 * low), 2049)]
    width, = control.n_resources_
    assert len(control.best_estimator_.estimators_features_[0]) == width
    if (width == 2048) == by_parity:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("checked", [False, True])
def test_randomized_width_overrides_do_not_use_the_template(nested, checked):
    from scipy.stats import randint
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    remainder = _model() if checked else "passthrough"
    cols = ColumnTransformer([("part", "passthrough", slice(0, 7))], remainder=remainder)
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, max_features=6, bootstrap=False, random_state=0)
    model = bag
    param = "max_features"
    path = "estimator__estimator__cols__remainder"
    if nested:
        model = HalvingGridSearchCV(bag, {"random_state": [1]}, resource="max_features",
                                    min_resources="exhaust", max_resources=6, cv=2, n_jobs=1)
        param = "max_resources"
        path = "estimator__" + path
    dist = randint(8, 9)
    search = RandomizedSearchCV(model, {param: dist}, n_iter=1, cv=2, n_jobs=1, random_state=13)
    control = clone(search).set_params(**{path: "passthrough"}).fit(x, y)
    fitted = control.best_estimator_
    if nested:
        fitted = fitted.best_estimator_
    assert len(fitted.estimators_features_[0]) == 8
    dist.rvs = lambda **kwargs: pytest.fail("distribution sampled during preflight")
    if checked:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("key", ["knn_policy", "estimator", "irrelevant"])
def test_randomized_policy_and_estimator_distributions_are_passive(key):
    from sklearn.model_selection import RandomizedSearchCV
    from supervised_nmf._knn_policy import search_decision

    class Distribution:
        def rvs(self, **kwargs):
            pytest.fail("distribution sampled during preflight")

    x, _ = _data()
    model = _model("stock")
    if key == "estimator":
        from sklearn.ensemble import BaggingClassifier
        model = BaggingClassifier(model)
    search = RandomizedSearchCV(model, {("random_state" if key == "irrelevant" else key): Distribution()},
                                n_iter=1, cv=2, random_state=13)
    if key == "irrelevant":
        assert search_decision(search, X=x) is None
    else:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)


@pytest.mark.parametrize("resource", ["max_resources", "min_resources", "factor", "n_candidates"])
@pytest.mark.parametrize("active", [False, True])
def test_a_halving_resource_can_set_the_inner_schedule(resource, active):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV, HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("left", "passthrough", slice(0, 7))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    cfg = dict(min_resources=4, max_resources=8, factor=2, n_candidates=2)
    if resource in ("max_resources", "min_resources"):
        cfg["min_resources"] = "exhaust" if resource == "max_resources" else 6
        cfg["n_candidates"] = 1
        low, high = 6, 8
    elif resource == "n_candidates":
        low, high = 1, 2
    else:
        low, high = 3, 2
    cfg[resource] = low if active else high
    value = high if active else low
    inner = HalvingRandomSearchCV(bag, {"random_state": [1, 2]}, resource="max_features",
                                  cv=2, n_jobs=1, random_state=13, **cfg)
    search = HalvingGridSearchCV(inner, {"random_state": [42]}, resource=resource, min_resources=value,
                                 max_resources=value, cv=2, n_jobs=1)
    control = clone(search).set_params(estimator__estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert (max(control.best_estimator_.n_resources_) > 7) == active
    if active:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


@pytest.mark.parametrize("low, high, count", [(6, 6, 1), (8, 8, 1), (4, 8, 2), (3, 8, 2)])
def test_halving_distribution_has_a_known_sample_count(low, high, count):
    from scipy.stats import randint
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("left", "passthrough", slice(0, 7))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False)
    dist = randint(1, 2)
    search = HalvingRandomSearchCV(bag, {"random_state": dist}, n_candidates=count, resource="max_features",
                                   min_resources=low, max_resources=high, factor=2, cv=2, n_jobs=1, random_state=13)
    fitted = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    dist.rvs = lambda **kw: pytest.fail("unexpected sampling")
    if max(fitted.n_resources_) > 7:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None



def test_list_distribution_uses_sampling_only_in_randomized_search():
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ParameterSampler
    from supervised_nmf._knn_policy import search_decision

    class Policies(list):
        def rvs(self, **kwargs):
            return "checked"

    x, _ = _data()
    values = Policies(["stock"])
    grid = {"knn_policy": values}
    assert list(ParameterSampler(grid, n_iter=1, random_state=13)) == [{"knn_policy": "checked"}]
    values.rvs = lambda **kw: pytest.fail("unexpected sampling")
    assert search_decision(GridSearchCV(_model("stock"), grid), X=x) is None
    with pytest.raises(ValueError, match="direct NMFClassifier"):
        search_decision(RandomizedSearchCV(_model("stock"), grid, n_iter=1), X=x)


class _FixedSeed(BaseEstimator):
    def rvs(self, random_state=None):
        return 1


@pytest.mark.parametrize("width, cutoff", [(6, 5), (6, 6), (6, 7), (8, 7), (8, 8)])
@pytest.mark.parametrize("choices", ["plain", "ordered", "finite"])
def test_unrelated_distribution_in_real_calibration(width, cutoff, choices):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("left", "passthrough", slice(0, cutoff))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False)
    space = {"random_state": _FixedSeed()}
    if choices == "ordered":
        space = OrderedDict(space)
    elif choices == "finite":
        space = OrderedDict(random_state=[1, 2])
    search = HalvingRandomSearchCV(bag, space, n_candidates=2,
                                   resource="max_features", min_resources=width // 2, max_resources=10,
                                   factor=2, cv=2, n_jobs=1, random_state=13)
    if cutoff < width:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            calibration_search(search, {}, x, y, cv=2)
    else:
        assert search_decision(search, X=x) is None
        if choices == "plain":
            result = calibration_search(search, {}, x, y, cv=2)
            assert not result.report["is_fallback"]
            fitted = result.estimator
        else:
            # The wrapper accepts ordered mappings. The package identity
            # encoder requires plain dict values inside estimator parameters.
            # Keep that separate check intact after validating the policy.
            from sklearn.base import clone
            fitted = clone(search).fit(x, y)
            for base in (search, clone(search).set_params(
                    estimator__estimator__cols__remainder="passthrough")):
                with pytest.raises(ValueError, match="unsupported opaque value.*OrderedDict"):
                    calibration_search(base, {}, x, y, cv=2)
        assert fitted.n_resources_ == [width // 2, width]



class _InteriorWidth(list):
    def __init__(self, low=7, high=9):
        super().__init__([low, high])

    def get_params(self, deep=False):
        return {"low": self[0], "high": self[1]}

    def rvs(self, random_state=None):
        return int(random_state.randint(self[0] + 1, self[1]))


class _DynamicWidth(list):
    def __init__(self, low=7, high=9):
        super().__init__([low, high])

    def get_params(self, deep=False):
        return {"low": self[0], "high": self[1]}

    def _draw(self, random_state=None):
        return int(random_state.randint(self[0] + 1, self[1]))

    def __getattr__(self, name):
        if name == "rvs":
            return self._draw
        raise AttributeError(name)


@pytest.mark.parametrize("choice", [_InteriorWidth, _DynamicWidth])
@pytest.mark.parametrize("checked", [False, True])
def test_list_distribution_overrides_bagging_columns(checked, choice):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cols = ColumnTransformer([("forward", "passthrough", slice(0, None, 2)),
                              ("reverse", "passthrough", slice(-2, None, -2))],
                             remainder=_model() if checked else "passthrough")
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    dist = choice()
    search = RandomizedSearchCV(bag, {"max_features": dist}, n_iter=1, cv=2, random_state=13)
    fit = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert len(fit.best_estimator_.estimators_features_[0]) == 8
    if choice is _DynamicWidth:
        def fail(name):
            pytest.fail(f"unexpected dynamic lookup of {name}")
        dist._draw = lambda **kw: fail("rvs")
    else:
        dist.rvs = lambda **kw: pytest.fail("unexpected sampling")
    if checked:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)
    else:
        assert search_decision(search, X=x) is None


class _ConditionalSeed(list):
    def __init__(self, sampling=False):
        self.sampling = sampling
        super().__init__([1])

    def get_params(self, deep=False):
        return {"sampling": self.sampling}

    def _enabled(self):
        if getattr(self, "_guard", False):
            pytest.fail("sampler availability queried during preflight")
        return self.sampling

    @available_if(_enabled)
    def rvs(self, random_state=None):
        return 1


@pytest.mark.parametrize("sampling", [False, True])
@pytest.mark.parametrize("high", [7, 9])
@pytest.mark.parametrize("covers_both", [False, True])
def test_conditional_sampler_checks_both_schedules(sampling, high, covers_both):
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection._search_successive_halving import HalvingRandomSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x, y = _data()
    x = np.tile(x, (1, 5))
    cutoff = high if covers_both else high - 1
    cols = ColumnTransformer([("left", "passthrough", slice(0, cutoff))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False)
    space = {"random_state": _ConditionalSeed(sampling)}
    search = HalvingRandomSearchCV(bag, space, resource="max_features", n_candidates=2,
                                   min_resources="exhaust", max_resources=high, factor=2,
                                   cv=2, n_jobs=1, random_state=13)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*total space.*", category=UserWarning)
        fitted = clone(search).set_params(estimator__estimator__cols__remainder="passthrough").fit(x, y)
    assert fitted.n_resources_ == ([high // 2, high - 1] if sampling else [high])

    space["random_state"]._guard = True
    if covers_both:
        assert search_decision(search, X=x) is None
    else:
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(search, X=x)


def test_nested_halving_keeps_resource_scalar_types():
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import BaggingClassifier
    from sklearn.model_selection import GridSearchCV
    from sklearn.model_selection._search_successive_halving import HalvingGridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import search_decision

    x = np.tile(np.eye(2), (32, 2052))
    y = np.tile([0, 1], 32)
    cols = ColumnTransformer([("left", "passthrough", slice(0, 4102))], remainder=_model())
    pipe = Pipeline([("cols", cols), ("vote", KNeighborsClassifier(n_neighbors=1))])
    bag = BaggingClassifier(pipe, n_estimators=1, bootstrap=False, random_state=0)
    opts = dict(cv=2, n_jobs=1)
    inner = HalvingGridSearchCV(bag, {"random_state": [1]}, resource="max_features", min_resources=4102,
                                max_resources=4104, factor=np.float16(2), **opts)
    outer = HalvingGridSearchCV(inner, {"random_state": [1]}, resource="min_resources", min_resources=4102,
                                max_resources=np.int64(4102), **opts)
    factors = [np.float16(2), 3]
    # NumPy scalar promotion differs across supported versions. Use the
    # fitted scheduler as the oracle for which columns can be reached.
    widths = []
    for factor in factors:
        control = clone(outer).set_params(
            factor=factor, estimator__estimator__estimator__cols__remainder="passthrough"
        ).fit(x, y)
        (width,) = control.best_estimator_.n_resources_
        widths.append(width)
    assert widths[0] == 4102 and widths[1] in (4102, 4104)
    for order in (factors, factors[::-1]):
        search = GridSearchCV(outer, {"factor": order}, **opts)
        dormant = clone(search).set_params(
            estimator__estimator__estimator__estimator__cols__transformers=[
                ("left", "passthrough", slice(0, 4104))
            ])
        assert search_decision(dormant, X=x) is None
        if max(widths) > 4102:
            with pytest.raises(ValueError, match="direct NMFClassifier"):
                search_decision(search, X=x)
        else:
            assert search_decision(search, X=x) is None
        active = clone(search).set_params(
            estimator__estimator__estimator__estimator__cols__transformers=[
                ("left", "passthrough", slice(0, 4101))
            ])
        with pytest.raises(ValueError, match="direct NMFClassifier"):
            search_decision(active, X=x)


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_comparison_preflights_screening_axes_without_expansion(policy, monkeypatch):
    from sklearn.model_selection import ParameterGrid
    from supervised_nmf.evaluation import _preflight_comparison

    def unexpected(*args):
        pytest.fail("Preflight expanded independent parameter axes")

    monkeypatch.setattr(ParameterGrid, "__iter__", unexpected)
    grid = {"n_components": [2, 3], "n_neighbors": [1, 2, 3], "percentile": [10, 20]}
    _preflight_comparison(_model(policy), grid, _data()[0], None)
    grid["weights"] = ["uniform", "distance"]
    _preflight_comparison(_model(policy), grid, _data()[0], None)
    grid["weights"].append(abs)
    if policy == "checked":
        with pytest.raises(ValueError, match="standard weights"):
            _preflight_comparison(_model(policy), grid, _data()[0], None)
    else:
        _preflight_comparison(_model(policy), grid, _data()[0], None)


def test_later_bad_grid_cannot_publish_an_earlier_result(tmp_path):
    destination = tmp_path / "invalid"
    models = {
        "first": (_model("stock"), {"n_components": [2], "n_neighbors": [1, 2]}),
        "second": (_model(), {"n_neighbors": []}),
    }
    with pytest.raises(ValueError):
        run_comparison(models, *_data(), *_data(), output_dir=destination)
    assert not destination.exists()


def test_comparison_mixed_modes_keep_distinct_calibration_settings(tmp_path):
    x, y = _data()
    grid = {"n_components": [2], "n_neighbors": [1, 3]}
    models = {policy: (_model(policy), grid) for policy in ("stock", "checked")}
    for _ in range(2):
        record = run_comparison(models, x, y, x, y, output_dir=tmp_path)
        for policy, model in record["models"].items():
            assert not model["is_fallback"]
            evaluation = model["evaluation"]
            assert evaluation["predictions"]["predicted_labels"] == y.tolist()
            assert ("knn_decision" in evaluation["diagnostics"]) == (policy == "checked")


@pytest.mark.parametrize("method", [calibration_search, calibration_knn_grid, calibration_rank_search])
@pytest.mark.parametrize("step", ["diagnostic", "coordinates", "scale"])
def test_checked_decision_failure_stops_calibration(method, step, monkeypatch, tmp_path):
    model = _model().set_params(knn_normalization="sd" if step == "scale" else "none")
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(step)
        raise RuntimeError("prediction unavailable")

    if step == "scale":
        # Preserve the fitted scaler verification and simulate a transform error.
        original = _checked._verify

        class FailingScale:
            transform = staticmethod(unavailable)

        def verify(*args, **kwargs):
            return original(*args, **kwargs)[0], FailingScale()

        monkeypatch.setattr(_checked, "_verify", verify)
    else:
        name = "call_nmf_knn_head" if step == "diagnostic" else "_query_coordinates"
        monkeypatch.setattr(_checked.exe, name, unavailable)
    options = {} if method is calibration_search else {"checkpoint_dir": tmp_path}
    if method is calibration_rank_search:
        options["max_expansions"] = 0
    with config_context(enable_cython_pairwise_dist=False), pytest.raises(CheckedKNNError):
        method(model, {"n_components": [2], "n_neighbors": [1]}, *_data(), cv=2, **options)
    assert calls == [step]


@pytest.mark.parametrize("grid", [[], ()])
def test_comparison_rejects_empty_sequence_before_first_result(tmp_path, grid):
    destination = tmp_path / "invalid"
    models = {"first": (_model("stock"), {}), "second": (_model(), grid)}
    with pytest.raises(ValueError, match="At least one parameter candidate"):
        run_comparison(models, *_data(), *_data(), output_dir=destination)
    assert not destination.exists()


def test_comparison_validates_inputs_before_expanding_grid(tmp_path):
    destination = tmp_path / "invalid"
    models = {"invalid": (_model(), {"n_neighbors": 5})}
    with pytest.raises(ValueError, match="scoring"):
        run_comparison(models, *_data(), *_data(), scoring="invalid", output_dir=destination)
    assert not destination.exists()


@pytest.mark.parametrize("wrapped", [False, True])
def test_comparison_accepts_a_single_use_estimator_grid_pair(tmp_path, wrapped):
    from sklearn.dummy import DummyClassifier

    class PairStream:
        def __init__(self, pair):
            self.stream = pair

        def __iter__(self):
            yield from self.stream

    x, y = _data()
    for _ in range(2):
        pair = iter((DummyClassifier(random_state=9), {}))
        models = {"first": (DummyClassifier(random_state=9), {}),
                  "later": PairStream(pair) if wrapped else pair}
        outcome = run_comparison(models, x, y, x, y, output_dir=tmp_path)
        assert list(outcome["models"]) == list(models)


@pytest.mark.parametrize("damage", ["fold", "refit"])
def test_checked_fit_marker_loss_cannot_become_a_failed_candidate(monkeypatch, damage):
    fit = NMFClassifier.fit
    x, y = _data()
    removed = []

    def disrupted(self, X, y):
        fitted = fit(self, X, y)
        if (len(y) == len(x)) == (damage == "refit"):
            del fitted.decomposition_._classifier_knn_policy
            removed.append(len(y))
        return fitted

    monkeypatch.setattr(NMFClassifier, "fit", disrupted)
    with pytest.raises(CheckedKNNError, match="policy"):
        calibration_search(_model(), {}, x, y, cv=2)
    assert removed == [len(y) if damage == "refit" else len(y) // 2]


class _ForwardPredictions(BaseEstimator):
    def __init__(self, recipient, suppress=False):
        self.recipient = recipient
        self.suppress = suppress
        self.classes_ = recipient.classes_

    def predict(self, X):
        try:
            return self.recipient.predict(X)
        except CheckedKNNError:
            if not self.suppress:
                raise
            return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        try:
            return self.recipient.predict_proba(X)
        except CheckedKNNError:
            if not self.suppress:
                raise
            return np.tile([1., 0.], (len(X), 1))


@pytest.mark.parametrize("suppress", [False, True])
def test_evaluation_cannot_omit_an_undeclared_checked_delegate(suppress):
    x, y = _data()
    checked = _model().fit(x, y)
    stock = _model("stock").fit(x, y)
    model = _ForwardPredictions(checked, suppress)
    with pytest.raises(CheckedKNNError, match="direct"):
        evaluate_classifier(model, x, y)
    report = evaluate_classifier(_ForwardPredictions(stock), x, y)
    assert report["status"] == "valid"
    assert "knn_decision" not in report["diagnostics"]
    assert evaluate_classifier(checked, x, y)["diagnostics"]["knn_decision"]["policy"] == "checked"


@pytest.mark.parametrize("method", [calibration_knn_grid, calibration_rank_search])
@pytest.mark.parametrize("policy", ["stock", "checked"])
@pytest.mark.parametrize("scoring", ["accuracy", "balanced_accuracy"])
@pytest.mark.parametrize("damage", ["bounds", "alias", "boolean", "missing", "wrong_metric", "impossible"])
def test_replayed_neighbor_score_requires_its_metric(tmp_path, method, policy, scoring, damage):
    args = (_model(policy), {"n_components": [2], "n_neighbors": [1]}, *_data())

    def search():
        return method(*args, cv=2, scoring=scoring, checkpoint_dir=tmp_path)

    search()
    path = next(tmp_path.glob("**/folds/*.json"))
    record = study._read_receipt(path)
    head = record["neighbors"]["1"]
    assert head["score"] == head[scoring] == 1.0
    if damage == "impossible":
        head["score"] = head[scoring] = 0.95
    elif damage == "bounds":
        head["score"] = head[scoring] = 3.0
    elif damage == "alias":
        head["score"] = 0.0
    elif damage == "boolean":
        head[scoring] = True
    elif damage == "missing":
        del head["score"]
    else:
        head["accuracy" if scoring == "balanced_accuracy" else "balanced_accuracy"] = 1.0
    study._write_receipt(path, record)
    with pytest.raises(ValueError, match="score"):
        search()


@pytest.mark.parametrize("layout", ["raw", "pipeline", "stock", "checked"])
@pytest.mark.parametrize("scoring", ["accuracy", "balanced_accuracy"])
@pytest.mark.parametrize("score", [1e-200, float("inf")], ids=["tiny", "infinite"])
def test_replayed_tiny_score_and_nonfinite_rejected_before_statistics(tmp_path, monkeypatch, layout, scoring, score):
    from sklearn.neighbors import KNeighborsClassifier

    grid = {"n_neighbors": [1]}
    if layout == "pipeline":
        model = Pipeline([("scale", StandardScaler()), ("head", KNeighborsClassifier(n_jobs=1))])
        grid = {"head__n_neighbors": [1]}
    elif layout == "raw":
        model = KNeighborsClassifier(n_jobs=1)
    else:
        model = _model(layout)
        grid["n_components"] = [2]

    def search():
        return calibration_knn_grid(model, grid, *_data(), cv=2, scoring=scoring, checkpoint_dir=tmp_path)

    search()
    path = next(tmp_path.glob("folds/*.json"))
    record = study._read_receipt(path)
    head = record["neighbors"]["1"]
    head["score"] = head[scoring] = score
    envelope = {"payload": record, "sha256": study._digest(record)}
    path.write_text(json.dumps(envelope, allow_nan=True), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(study, "_run_representation_fold", lambda *a, **k: pytest.fail("new fit"))
    with np.errstate(all="raise"), pytest.raises(ValueError, match="impossible" if score < 1 else "score"):
        search()
    assert path.read_bytes() == before


def _rounded_balanced_folds():
    # The first validation fold has two correct predictions in the first
    # class and four in the second. Its mean recall rounds above 6 / 20.
    truth = np.repeat([0, 1], 10)
    predicted = 1 - truth
    predicted[:2] = 0
    predicted[10:14] = 1
    train, valid = np.arange(20), np.arange(20, 40)
    return np.eye(2)[np.r_[truth, predicted]], np.tile(truth, 2), [(train, valid), (valid, train)]


@pytest.mark.parametrize("count, score", [
    (50_000, float(np.nextafter(.3756, 0))),
    (262_142, float(np.nextafter(108_000 / 524_284, 1))),
])
def test_large_balanced_score_accepts_sparse_and_rounded_witnesses(count, score):
    from supervised_nmf import _calibration_report as archive

    if count == 50_000:
        # Only eight splits produce this mean. Both the bounded search
        # and the early interior probes miss the first witness at 12,507.
        assert archive._possible_balanced_score(score, count, count) is None
        assert (12_507 / count + 25_053 / count) / 2 == score
    else:
        assert (45_000 / count + 63_000 / count) / 2 == score
    head = {"status": "valid", "score": score, "balanced_accuracy": score}
    study._check_neighbor_score(head, "balanced_accuracy", True, [count, count])


@pytest.mark.parametrize("count, score", [(10_000, float(np.nextafter(.5, 1))), (20_000, .7500000000000002)])
def test_large_balanced_score_requires_a_witness(count, score):
    from supervised_nmf import _calibration_report as archive

    assert archive._possible_balanced_score(score, count, count) is None
    head = {"status": "valid", "score": score, "balanced_accuracy": score}
    with pytest.raises(ValueError, match="impossible"):
        study._check_neighbor_score(head, "balanced_accuracy", True, [count, count])


@pytest.mark.parametrize("method", [calibration_knn_grid, calibration_rank_search])
@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_shared_replay_exhausts_live_hits_past_balanced_limit(tmp_path, monkeypatch, method, policy):
    from supervised_nmf import _calibration_report as archive

    monkeypatch.setattr(archive, "_BALANCED_HIT_SEARCH_LIMIT", 1)
    X, y, folds = _rounded_balanced_folds()
    args = (_model(policy), {"n_components": [2], "n_neighbors": [1]}, X, y)
    options = {"max_expansions": 0} if method is calibration_rank_search else {}

    def search():
        return method(*args, folds=folds, scoring="balanced_accuracy", checkpoint_dir=tmp_path, **options)

    search()
    path, record = next((f, row) for f in tmp_path.glob("**/folds/*.json")
                        if (row := study._read_receipt(f))["fold"] == 0)
    head = record["neighbors"]["1"]
    assert head["score"] == head["balanced_accuracy"] == np.nextafter(.3, 1)
    assert archive._possible_balanced_score(head["score"], 10, 10) is None
    monkeypatch.setattr(study, "_run_representation_fold", lambda *a, **k: pytest.fail("new fit"))
    search()
    head["score"] = head["balanced_accuracy"] = float(np.nextafter(.5, 1))
    assert archive._possible_balanced_score(head["score"], 10, 10) is None
    study._write_receipt(path, record)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="impossible"):
        search()
    assert path.read_bytes() == before


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_partial_general_replay_requires_evidence_for_unresolved_balanced_score(tmp_path, monkeypatch, policy):
    from supervised_nmf import _calibration_report as archive

    monkeypatch.setattr(archive, "_BALANCED_HIT_SEARCH_LIMIT", 1)
    path = tmp_path / "search.json"
    X, y, folds = _rounded_balanced_folds()
    args = (_model(policy), {"n_components": [2], "n_neighbors": [1]}, X, y)
    options = dict(checkpoint_path=path, refit=False, folds=folds, scoring="balanced_accuracy")
    write = evaluation.write_json

    def interrupt(target, report):
        write(target, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise InterruptedError

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(evaluation, "write_json", interrupt)
        calibration_search(*args, **options)
    original = path.read_bytes()
    report = json.loads(original)
    fold = report["candidates"][0]["folds"][0]
    assert fold["score"] == np.nextafter(.3, 1)
    assert fold["balanced_accuracy_hits"] == [2, 4]
    fold["balanced_accuracy_hits"] = [2, 3]
    _reseal(path, report)
    with pytest.raises(ValueError, match="disagrees"):
        calibration_search(*args, **options)
    del fold["balanced_accuracy_hits"]
    for score in (fold["score"], float(np.nextafter(.5, 1))):
        fold["score"] = fold["balanced_accuracy"] = score
        _reseal(path, report)
        before = path.read_bytes()
        with pytest.raises(ValueError, match="search limit"):
            calibration_search(*args, **options)
        assert path.read_bytes() == before
    path.write_bytes(original)
    calibration_search(*args, **options)
    assert load_calibration_report(path)["candidates"][0]["folds"][0]["score"] == np.nextafter(.3, 1)


def test_replayed_neighbor_score_on_failed_fold_requires_route(tmp_path, monkeypatch):
    def fail_after_scoring(*args, **kwargs):
        raise ValueError("post-score failure")

    monkeypatch.setattr(evaluation, "_nonconverged", fail_after_scoring)
    _search(calibration_search, tmp_path)
    path = tmp_path / "cv.json"
    report = load_calibration_report(path)
    fold = report["candidates"][0]["folds"][0]
    assert fold["status"] == "failed" and fold["score"] == 1.0
    del fold["knn_decision"]["route"]
    _reseal(path, report)
    with pytest.raises(ValueError, match="route"):
        load_calibration_report(path)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("change", ["grid", "metric"])
def test_checked_comparison_matches_requested_configuration(tmp_path, serial, change):
    x, y = _data()

    def compare(folder, k):
        metric = "balanced_accuracy" if change == "metric" and k == 16 else "accuracy"
        models = {"case": (_model(), {"n_neighbors": [k if change == "grid" else 1]})}
        return run_comparison(models, x, y, x, y, output_dir=folder, serial_final=serial, scoring=metric)

    first, second = tmp_path / "first", tmp_path / "second"
    compare(first, 1)
    compare(second, 16)
    compare(second, 16)
    path = second / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    requested = json.loads((first / path.name).read_bytes())
    field = "selected_parameters" if change == "grid" else "scoring"
    assert record[field] != requested[field]
    record["comparison_fingerprint"] = requested["comparison_fingerprint"]
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="incompatible|Incompatible"):
        compare(second, 1)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("change", [
    "evaluation", "failed", "missing", "labels", "ids", "status", "metrics", "probability", "reversed",
])
def test_checked_comparison_replay_binds_held_out_data(tmp_path, serial, change):
    x, y = _data()
    x = x.astype(object)
    models = {"case": (_model(), {"n_neighbors": [1]})}
    ids = np.arange(len(y)) + 10

    def compare(directory, query):
        return run_comparison(models, x, y, query, y, output_dir=directory,
                              validation_ids=ids, serial_final=serial)

    folder = tmp_path / "first"
    compare(folder, x)
    compare(folder, x)
    path = folder / "case-evaluation.json"
    saved = json.loads(path.read_bytes())
    report = saved["evaluation"]
    assert report["status"] == "valid"
    if change == "evaluation":
        other = tmp_path / "second"
        compare(other, x[:, ::-1])
        saved["evaluation"] = json.loads((other / path.name).read_bytes())["evaluation"]
        assert saved["evaluation"]["data_sha256"] != report["data_sha256"]
        assert saved["evaluation"]["predictions"] != report["predictions"]
    elif change == "failed":
        report["status"] = "failed"
        report["diagnostics"]["knn_decision"]["routes"] = []
    elif change == "missing":
        del report["predictions"]
    elif change == "status":
        report["status"] = "unknown"
    elif change == "metrics":
        del report["metrics"]
    elif change == "probability":
        del report["predictions"]["positive_class_probability"]
    elif change == "reversed":
        report["predictions"]["predicted_labels"].reverse()
    elif change == "labels":
        report["predictions"]["true_labels"].reverse()
    else:
        report["predictions"]["sample_ids"].reverse()
    _reseal(path, saved, "evaluation_sha256")
    with pytest.raises(ValueError, match="Incompatible"):
        compare(folder, x)


@pytest.mark.parametrize("change", ["reverse", "overlap"])
def test_checked_comparison_binds_training_row_order(tmp_path, change):
    model = {"case": (_model(), {"n_neighbors": [1]})}
    args = (model, *_data(), *_data())
    run_comparison(*args, output_dir=tmp_path)
    cv_path = tmp_path / "case-cv.json"
    path = tmp_path / "case-evaluation.json"
    cv, record = json.loads(cv_path.read_bytes()), json.loads(path.read_bytes())
    train, valid = cv["identity"]["folds"][0]
    if change == "reverse":
        train.reverse()
    else:
        train[0] = valid[0]
    cv["folds"][0]["training_indices"] = train
    cv["fingerprint"] = evaluation._digest(cv["identity"])
    _reseal(cv_path, cv)
    record["cv_checkpoint_sha256"] = cv["checkpoint_sha256"]
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="Incompatible"):
        run_comparison(*args, output_dir=tmp_path)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("change", ["threshold", "positive", "scale", "other_fit"])
def test_checked_comparison_evaluation_belongs_to_selected_fit(tmp_path, serial, change):
    x, y = _data()

    def compare(folder, **params):
        models = {"case": (_model().set_params(**params), {"n_neighbors": [1]})}
        run_comparison(models, x, y, x, y, output_dir=folder, serial_final=serial)
        return json.loads((folder / "case-evaluation.json").read_bytes())

    settings = dict(threshold={"decision_threshold": 1.0}, positive={"positive_label": 0},
                    scale={"knn_normalization": "sd"}, other_fit={"random_state": 10})[change]
    first = tmp_path / "first"
    saved = compare(first, **settings)
    compare(first, **settings)
    alternative = compare(tmp_path / "second")
    if change == "threshold":
        assert not any(saved["evaluation"]["predictions"]["predicted_labels"])
        assert any(alternative["evaluation"]["predictions"]["predicted_labels"])
    saved["evaluation"] = alternative["evaluation"]
    if change != "other_fit":
        # Check the fitted fields independently of the link to the CV file.
        saved["evaluation"]["refit_checkpoint_sha256"] = saved["cv_checkpoint_sha256"]
    _reseal(first / "case-evaluation.json", saved, "evaluation_sha256")
    with pytest.raises(ValueError, match="Incompatible"):
        compare(first, **settings)


@pytest.mark.parametrize("policy", ["stock", "checked"])
@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy"])
def test_partial_general_replay_rejects_impossible_score(tmp_path, monkeypatch, policy, metric):
    path = tmp_path / "search.json"
    args = (_model(policy), {"n_neighbors": [1, 3]}, *_data())
    options = dict(checkpoint_path=path, refit=False, cv=2, scoring=metric)
    write = evaluation.write_json

    def stop_after_fold(target, report):
        write(target, report)
        if len(report["candidates"][0]["folds"]) == 1:
            raise InterruptedError

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(evaluation, "write_json", stop_after_fold)
        calibration_search(*args, **options)
    report = json.loads(path.read_bytes())
    fold = report["candidates"][0]["folds"][0]
    assert fold["score"] == 1
    fold["score"] = fold[metric] = 0.95
    _reseal(path, report)
    with pytest.raises(ValueError, match="accuracy|score"):
        calibration_search(*args, **options)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("rule", ["single", "uniform", "weighted", "first", "second", "adjacent"])
def test_checked_comparison_rejects_impossible_vote(tmp_path, serial, rule):
    x, y = _data()
    threshold = 0.5 if rule in ("first", "second", "adjacent") else None
    model = _model().set_params(weights="uniform" if rule == "uniform" else "distance",
                                positive_label=0 if rule in ("first", "adjacent") else 1, decision_threshold=threshold)
    models = {"case": (model, {"n_neighbors": [1 if rule == "single" else 3]})}

    def compare():
        run_comparison(models, x, y, x, y, output_dir=tmp_path, serial_final=serial)

    compare()
    compare()
    path = tmp_path / "case-evaluation.json"
    record = json.loads(path.read_bytes())
    values = record["evaluation"]["predictions"]["positive_class_probability"]
    assert set(values) == {0.0, 1.0}
    wrong = 0.5 - 2.0 ** -53 if rule == "adjacent" else 0.25
    values[:] = [wrong if p else p for p in values]
    _reseal(path, record, "evaluation_sha256")
    with pytest.raises(ValueError, match="vote"):
        compare()


class _ForwardValidation(BaseEstimator):
    recipient = None

    def __init__(self, handling, deferred):
        self.handling = handling
        self.deferred = deferred

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        def labels():
            try:
                return self.recipient.predict(X)
            except CheckedKNNError as exc:
                if self.handling == "translate":
                    raise ValueError("prediction failed") from exc
                if self.handling == "suppress":
                    return np.zeros(len(X), dtype=int)
                raise

        from contextvars import copy_context

        context = copy_context() if self.deferred == "capture" else None

        class Deferred:
            def __array__(self, dtype=None, copy=None):
                result = labels() if context is None else context.run(labels)
                return np.asarray(result, dtype=dtype)

        return Deferred() if self.deferred else labels()


@pytest.mark.parametrize("handling", ["propagate", "suppress", "translate"])
@pytest.mark.parametrize("deferred", [False, True, "capture"])
def test_calibration_rejects_undeclared_checked_delegate(monkeypatch, handling, deferred):
    x, y = _data()
    model = _ForwardValidation(handling, deferred)
    monkeypatch.setattr(_ForwardValidation, "recipient", _model().fit(x, y))
    with pytest.raises(CheckedKNNError, match="direct"):
        calibration_search(model, {}, x, y, cv=2)
    monkeypatch.setattr(_ForwardValidation, "recipient", _model("stock").fit(x, y))
    result = calibration_search(model, {}, x, y, cv=2)
    assert not result.report["is_fallback"]


def test_impossible_vote_checks_preserve_independent_rounding():
    from fractions import Fraction
    from math import nextafter

    from supervised_nmf._knn_policy import _check_saved_votes

    request = {"k": 2, "weighted": True}
    for origin in (0.0, 0.125, 0.5, 0.75, 1.0):
        for toward in (0.0, 1.0):
            neighbor = nextafter(origin, toward)
            for i in range(9):
                ratio = (Fraction(origin) * (8 - i) + Fraction(neighbor) * i) / 8
                score = float(1 - ratio)
                for threshold in (0.0, 0.5, 1.0, score, nextafter(score, 0.0), nextafter(score, 1.0)):
                    fitted = {"positive_class_index": 0, "decision_threshold": threshold}
                    label = int(score <= threshold)
                    _check_saved_votes([label], [float(ratio)], request, fitted)


@pytest.mark.parametrize("policy,other", [("checked", "stock"), ("stock", "checked")])
def test_comparison_rejects_contradictory_fitted_policy(tmp_path, policy, other):
    x, y = _data()

    def compare():
        models = {"case": (_model().set_params(knn_policy=policy), {"n_neighbors": [1]})}
        run_comparison(models, x, y, x, y, output_dir=tmp_path)

    compare()
    path = tmp_path / "case-evaluation.json"
    row = json.loads(path.read_bytes())
    assert row["evaluation"]["diagnostics"]["knn_policy"] == policy
    row["evaluation"]["diagnostics"]["knn_policy"] = other
    _reseal(path, row, "evaluation_sha256")
    with pytest.raises(ValueError, match="KNN policy"):
        compare()


@pytest.mark.parametrize("policy", ["stock", "checked"])
def test_pending_final_fit_cannot_publish_knn_decision(monkeypatch, tmp_path, policy):
    x, y = _data()
    path = tmp_path / "case-cv.json"

    def compare():
        run_comparison({"case": (_model(policy), {"n_neighbors": [1]})},
                       x, y, x, y, output_dir=tmp_path, serial_final=True)

    write = evaluation.write_json

    def interrupt(target, report):
        write(target, report)
        if target == path and "pending_final_fit" in report:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(evaluation, "write_json", interrupt)
        compare()
    original = path.read_bytes()
    row = json.loads(original)
    row["pending_final_fit"]["knn_decision"] = {"policy": "other"}
    _reseal(path, row)
    damaged = path.read_bytes()
    with pytest.raises(ValueError, match="pending final fit"):
        compare()
    assert path.read_bytes() == damaged
    path.write_bytes(original)
    compare()
    # Successful recovery moves the original receipt into attempt history.
    recovered = path.read_bytes()
    row = json.loads(recovered)
    previous = row["final_fit_attempts"][0]
    assert previous["status"] == "interrupted_before_publication"
    previous["knn_decision"] = row["identity"].get("knn_decision")
    _reseal(path, row)
    damaged = path.read_bytes()
    # No downstream evidence is needed to reject the inconsistent CV history.
    (tmp_path / "case-evaluation.json").rename(tmp_path / "saved-evaluation.json")
    with pytest.raises(ValueError, match="Unexpected refitted KNN decision"):
        compare()
    assert path.read_bytes() == damaged
    path.write_bytes(recovered)
    compare()


def test_failed_refit_decision_follows_training_and_diagnostics():
    from supervised_nmf._knn_policy import check_decision_records

    x, y = _data()
    report = calibration_search(_model(), {}, x, y, cv=2).report
    attempt = report["final_fit_attempts"][0]
    attempt["status"] = "failed"
    # A diagnostic exception after the decision was recorded retains it.
    check_decision_records(report)
    decision = attempt.pop("knn_decision")
    with pytest.raises(ValueError, match="refitted KNN decision"):
        check_decision_records(report)
    early = {"status": "failed", "candidate_index": 0,
             "projection_warning_coverage": {"training": "not_run"}}
    report["final_fit_attempts"] = [early]
    check_decision_records(report)
    early["knn_decision"] = decision
    with pytest.raises(ValueError, match="refitted KNN decision"):
        check_decision_records(report)
    early["projection_warning_coverage"] = attempt["projection_warning_coverage"]
    # A completed fit can have failed immediately after decision capture.
    check_decision_records(report)
    for status in ("interrupted", "interrupted_before_fit",
                   "interrupted_before_publication", "timing_verification_failed", "fallback"):
        early["status"] = status
        with pytest.raises(ValueError, match="refitted KNN decision"):
            check_decision_records(report)
