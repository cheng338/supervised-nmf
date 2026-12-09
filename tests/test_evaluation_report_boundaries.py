"""Feature-coordinate and prediction-policy boundaries for wrapped NMF reports."""

from contextlib import nullcontext
import inspect
import json
import sys
import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, Normalizer
from threadpoolctl import threadpool_limits

from supervised_nmf import BinaryScreening, NMFClassifier
from supervised_nmf.evaluation import _heldout_report_target, evaluate_classifier, format_evaluation_summary, write_json


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7043)
    y = np.arange(80) % 2
    X = rng.uniform(0.2, 1.2, (len(y), 8))
    X[:, [0, 2]] += 4.0 * y[:, None]
    X[:, [1, 3]] += 4.0 * (1 - y[:, None])
    with threadpool_limits(limits=1):
        yield X[:64], y[:64], X[64:], y[64:]


def screened_nmf(**options):
    return NMFClassifier(solver="spa", n_components=2, screening="percentile",
                         percentile=50, random_state=41, **options)


@pytest.mark.parametrize("columns", [
    pytest.param([7, 6, 5, 4, 3, 2, 1, 0], id="permuted"),
    pytest.param([7, 6, 1, 0], id="selected-and-permuted"),
])
def test_preprocessing_keeps_terminal_selection_in_its_own_coordinates(data, columns):
    train, labels, query, truth = data
    select = ColumnTransformer([("ordered", "passthrough", columns)])
    model = Pipeline([("columns", select), ("nmf", screened_nmf(
        classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10))])
    with pytest.warns(ConvergenceWarning):
        model.fit(train, labels)
    fitted = model.named_steps["nmf"]
    selected = fitted.get_support(indices=True)
    raw_columns = np.sort(np.asarray(columns)[selected])
    assert not np.array_equal(raw_columns, selected)
    assert fitted.classifier_converged_ is False

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], model.predict(query))
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"],
                               model.predict_proba(query)[:, 1])
    diagnostics = report["diagnostics"]
    assert diagnostics["n_features_in"] == train.shape[1]
    assert "selected_feature_indices" not in diagnostics
    terminal = diagnostics["final_estimator"]
    assert terminal["n_features_in"] == len(columns)
    assert terminal["selected_feature_indices"] == selected.tolist()
    assert terminal["n_selected_features"] == len(selected)
    assert terminal["classifier_converged"] is False
    assert terminal["classifier_n_iter"] == fitted.classifier_n_iter_.tolist()
    assert terminal.get("last_transform_performed") is not True


@pytest.mark.parametrize("max_iter, fit_state", [(1000, "passed"), (1, "failed")])
def test_pipeline_summary_reports_terminal_fit_after_preprocessing(data, max_iter, fit_state):
    train, labels, query, truth = data
    nmf = screened_nmf(classifier="logistic", logistic_max_iter=max_iter,
                       positive_label=0, decision_threshold=0.4)
    model = Pipeline([("scale", MinMaxScaler(clip=True)), ("nmf", nmf)])
    with pytest.warns(ConvergenceWarning) if max_iter == 1 else nullcontext():
        model.fit(train, labels)
    report = evaluate_classifier(model, query, truth)
    comparison = {"evaluation": report, "final_fit_seconds": 4.25, "cumulative_final_fit_seconds": 6.5}
    text = format_evaluation_summary(comparison)
    assert f"| Overall fit | {fit_state} |" in text
    assert f"| Classifier fit | {fit_state} |" in text
    assert "| Factorization | passed |" in text
    assert "| Training projection | passed |" in text
    assert "| Latest projection | passed |" in text
    assert "Fit convergence and rows labeled `Fit:` describe the final NMF estimator" in text
    assert "| Final fitting (evaluated model) | 4.25 |" in text
    assert "| Final fitting (all recorded attempts) | 6.5 |" in text
    for stage, seconds in nmf.fit_times_.items():
        assert f"| Fit: {stage.replace('_', ' ')} | {seconds:.6g} |" in text
    for message in nmf.convergence_warnings_:
        assert f"Overall fit warning: {message}" in text
    assert "Ranking metrics use 1 as the positive class." in text
    assert "The fitted decision threshold is 0.4 for 0." in text


@pytest.mark.parametrize("prefix_kind", ["selector", "custom-transform"])
@pytest.mark.parametrize("max_iter, fit_state", [(1000, "passed"), (1, "failed")])
def test_pipeline_summary_uses_checked_terminal_fit_after_other_preprocessing(data, prefix_kind, max_iter, fit_state):
    train, labels, query, truth = data
    prefix = SelectKBest(f_classif, k=4) if prefix_kind == "selector" else FunctionTransformer(np.sqrt)
    leaf = screened_nmf(classifier="logistic", logistic_max_iter=max_iter, logistic_tol=1e-10)
    model = Pipeline([("prefix", prefix), ("nmf", leaf)])
    with pytest.warns(ConvergenceWarning) if max_iter == 1 else nullcontext():
        model.fit(train, labels)
    report = evaluate_classifier(model, query, truth)
    assert leaf.converged_ is (fit_state == "passed")
    assert report["status"] == ("valid" if leaf.converged_ else "provisional_nonconvergence")
    assert f"| Overall fit | {fit_state} |" in format_evaluation_summary(report)
    assert "selected_feature_indices" not in report["diagnostics"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], model.predict(query))
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], model.predict_proba(query)[:, 1])


def test_opaque_prefix_keeps_factorization_and_knn_fit_diagnostics_distinct(data):
    train, labels, query, truth = data
    leaf = NMFClassifier(solver="cd", screening="none", classifier="knn", n_components=2,
                         max_iter=1, tol=1e-12, random_state=41)
    model = Pipeline([("rescale", FunctionTransformer(np.sqrt)), ("nmf", leaf)])
    with pytest.warns(ConvergenceWarning):
        model.fit(train, labels)
    assert leaf.converged_ is False and leaf.factorization_converged_ is False
    assert leaf.classifier_converged_ is True and leaf.classifier_n_iter_ is None
    # An easy held-out projection isolates the training-fit failure.
    report = evaluate_classifier(model, np.zeros_like(query), truth)
    assert report["status"] == "provisional_nonconvergence"
    diagnostics = report["diagnostics"]
    assert diagnostics["converged"] is False
    assert diagnostics["factorization_converged"] is False
    assert diagnostics["classifier_converged"] is True
    assert diagnostics["classifier_n_iter"] is None
    assert diagnostics["classifier_convergence_warnings"] == []
    assert diagnostics["factorization_convergence_warnings"] == list(leaf.factorization_convergence_warnings_)
    text = format_evaluation_summary(report)
    assert "| Overall fit | failed |" in text
    assert "| Factorization | failed |" in text
    assert "| Classifier fit | passed |" in text


def test_opaque_prefix_preserves_wrappers_own_aggregate_fit_flag(data):
    train, labels, query, truth = data
    leaf = screened_nmf()
    model = Pipeline([("rescale", FunctionTransformer(np.sqrt)), ("nmf", leaf)]).fit(train, labels)
    assert leaf.converged_ is True
    model.converged_ = False
    model.convergence_warnings_ = ("wrapper aggregate veto",)
    model.classifier_convergence_warnings_ = ("independent wrapper classifier warning",)
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"]["converged"] is False
    assert report["diagnostics"]["convergence_warnings"] == ["wrapper aggregate veto"]
    assert report["diagnostics"]["classifier_convergence_warnings"] == []
    assert "| Overall fit | failed |" in format_evaluation_summary(report)


def test_opaque_prefix_reports_terminal_training_coverage_despite_wrappers_own_fit_flag(data):
    train, labels, query, truth = data
    leaf = screened_nmf()
    model = Pipeline([("rescale", FunctionTransformer(np.sqrt)), ("nmf", leaf)]).fit(train, labels)
    assert leaf.training_projection_performed_ and leaf.converged_
    # A fitted SPA saved before the worker-coverage receipt was introduced.
    del leaf.training_projection_worker_warning_coverage_
    model.converged_ = True
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "provisional_worker_warning_coverage"
    diagnostics = report["diagnostics"]
    assert diagnostics["training_projection_worker_warning_coverage"] == "unknown"
    text = format_evaluation_summary(report)
    assert "| Training projection | no convergence warning recorded (training worker coverage unknown) |" in text


def test_changed_terminal_between_pipeline_outputs_withdraws_single_fit(data):
    train, labels, query, truth = data
    first = screened_nmf(classifier="logistic", decision_threshold=0.).fit(train, labels)
    second = screened_nmf(classifier="logistic", decision_threshold=1.).fit(train, 1 - labels)
    outputs = []
    def select_terminal(rows):
        # A is stored at entry; labels come from B, then scores from restored A.
        target = second if not outputs else first
        model.steps[-1] = ("nmf", target)
        outputs.append(target)
        return rows
    model = Pipeline([("select", FunctionTransformer(select_terminal)), ("nmf", first)])
    report = evaluate_classifier(model, query, truth)
    assert outputs == [second, first] and model.steps[-1][1] is first
    expected_labels = second.predict(query)
    assert not np.array_equal(expected_labels, first.predict(query))
    assert not np.allclose(second.predict_proba(query)[:, 1], first.predict_proba(query)[:, 1])
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], first.predict_proba(query)[:, 1])
    assert report["status"] == "provisional_estimator_changed"
    diagnostics = report["diagnostics"]
    assert diagnostics["prediction_estimator_changed"] is True
    assert {"converged", "factorization_converged", "classifier_converged",
            "final_estimator", "refitted_estimator"}.isdisjoint(diagnostics)
    assert "| Overall fit | unavailable |" in format_evaluation_summary(report)


def test_stable_terminal_borrowing_donor_methods_keeps_native_outputs_and_identity(data, monkeypatch):
    train, labels, query, truth = data
    first = screened_nmf(classifier="logistic", decision_threshold=0.)
    model = Pipeline([("scale", MinMaxScaler(clip=True)), ("nmf", first)]).fit(train, labels)
    scale = model.named_steps["scale"]
    donor = screened_nmf(classifier="logistic", decision_threshold=1.).fit(scale.transform(train), 1 - labels)
    stored_labels, stored_scores = model.predict(query), model.predict_proba(query)
    monkeypatch.setattr(first, "predict", donor.predict)
    monkeypatch.setattr(first, "predict_proba", donor.predict_proba)
    labels, scores = model.predict(query), model.predict_proba(query)
    assert not np.array_equal(stored_labels, labels) and not np.allclose(stored_scores, scores)
    report = evaluate_classifier(model, query, truth)
    assert model.steps[-1][1] is first and report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], scores[:, 1])
    assert "prediction_estimator_changed" not in report["diagnostics"]
    assert report["diagnostics"].get("last_transform_performed") is not True


@pytest.mark.parametrize("wrapper", ["nested-pipeline", "refitted-search"])
@pytest.mark.parametrize("limit", [2, 2000], ids=["capped-fit", "converged-fit"])
def test_nested_preprocessing_reports_genuine_terminal_fit(data, wrapper, limit):
    train, labels, query, truth = data
    leaf = NMFClassifier(solver="cd", screening="none", classifier="knn", n_components=2,
                         max_iter=limit, tol=.01, random_state=41)
    if wrapper == "nested-pipeline":
        calls = []
        def rescale(rows):
            calls.append(len(rows))
            return np.sqrt(rows)
        model = Pipeline([("rescale", FunctionTransformer(rescale)),
                          ("inner", Pipeline([("nmf", leaf)]))])
    else:
        model = GridSearchCV(Pipeline([("select", SelectKBest(f_classif, k=4)), ("nmf", leaf)]),
                             {}, cv=2, scoring="accuracy", n_jobs=1, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(train, labels)
    terminal = leaf if wrapper == "nested-pipeline" else model.best_estimator_.named_steps["nmf"]
    assert terminal.converged_ is (limit != 2)
    assert terminal.classifier_converged_ and terminal.classifier_n_iter_ is None
    easy = np.zeros_like(query)
    expected_labels, expected_scores = model.predict(easy), model.predict_proba(easy)[:, 1]
    if wrapper == "nested-pipeline":
        calls.clear()
    report = evaluate_classifier(model, easy, truth)
    if wrapper == "nested-pipeline":
        assert calls == [len(easy), len(easy)]
    assert report["warnings"] == []
    assert report["status"] == ("valid" if limit != 2 else "provisional_nonconvergence")
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    diagnostics = report["diagnostics"]
    fit = diagnostics.get("refitted_estimator", diagnostics.get("final_estimator", diagnostics))
    assert fit["converged"] is terminal.converged_
    assert fit["factorization_converged"] is terminal.factorization_converged_
    assert fit["classifier_converged"] is True and fit["classifier_n_iter"] is None
    state = "passed" if terminal.converged_ else "failed"
    summary = format_evaluation_summary(report)
    assert f"| Overall fit | {state} |" in summary
    assert f"| Factorization | {state} |" in summary
    assert "| Classifier fit | passed |" in summary
    assert "selected_feature_indices" not in diagnostics


def test_nested_score_only_donor_returns_its_own_probabilities(data, monkeypatch):
    train, labels, query, truth = data
    leaf = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    model = Pipeline([("rescale", FunctionTransformer(np.sqrt)), ("inner", Pipeline([("nmf", leaf)]))])
    with pytest.warns(ConvergenceWarning):
        model.fit(train, labels)
    donor = screened_nmf(classifier="logistic").fit(np.sqrt(train), 1 - labels)
    assert leaf.converged_ is False and donor.converged_ is True
    stock_scores = model.predict_proba(query)[:, 1]
    monkeypatch.setattr(leaf, "predict_proba", donor.predict_proba)
    expected_labels, expected_scores = model.predict(query), model.predict_proba(query)[:, 1]
    assert not np.allclose(stock_scores, expected_scores)
    report = evaluate_classifier(model, query, truth)
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    diagnostics = report["diagnostics"]
    assert report["status"] == "valid"
    assert "converged" not in diagnostics and "factorization_converged" not in diagnostics
    assert "| Overall fit | unavailable |" in format_evaluation_summary(report)
    assert "prediction_estimator_changed" not in diagnostics
    assert diagnostics.get("last_transform_performed") is not True


@pytest.mark.parametrize("label_dtype", ["object", "StringDType"])
@pytest.mark.parametrize("forward_transform", [False, True], ids=["stock-transform", "forwarding-transform"])
def test_nested_string_output_preserves_terminal_fit_with_and_without_projection_evidence(
    data, monkeypatch, label_dtype, forward_transform,
):
    train, labels, query, truth = data
    if label_dtype == "StringDType" and not hasattr(np.dtypes, "StringDType"):
        pytest.skip("StringDType requires NumPy 2")
    dtype = object if label_dtype == "object" else np.dtypes.StringDType()
    classes = np.array(["control", "treated"], dtype=dtype)
    # A fitted probability threshold returns labels in the NMF's class dtype.
    leaf = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10, decision_threshold=.5)
    model = Pipeline([("sqrt", FunctionTransformer(np.sqrt)), ("inner", Pipeline([("nmf", leaf)]))])
    with pytest.warns(ConvergenceWarning):
        model.fit(train, classes[labels])
    assert leaf.classifier_converged_ is False
    if forward_transform:
        transform = leaf.transform
        monkeypatch.setattr(leaf, "transform", lambda rows: transform(rows))
    expected = model.predict(query)
    assert expected.dtype == dtype
    report = evaluate_classifier(model, query, classes[truth])
    assert report["status"] == "provisional_nonconvergence"
    assert report["predictions"]["predicted_labels"] == expected.tolist()
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], model.predict_proba(query)[:, 1])
    diagnostics = report["diagnostics"]
    fit = diagnostics.get("refitted_estimator", diagnostics.get("final_estimator", diagnostics))
    assert fit["converged"] is False and fit["classifier_converged"] is False
    if forward_transform:
        assert diagnostics.get("last_transform_performed") is not True
    else:
        assert diagnostics["last_transform_converged"] is True
    summary = format_evaluation_summary(report)
    assert "| Overall fit | failed |" in summary
    assert "| Classifier fit | failed |" in summary


def test_nested_passthrough_pipeline_and_refitted_search_share_terminal_coordinates(data):
    train, labels, query, truth = data
    template = Pipeline([("identity", "passthrough"), ("nmf", screened_nmf())])
    search = GridSearchCV(template, {"nmf__n_neighbors": [3]}, scoring="accuracy",
                          cv=2, n_jobs=1, error_score="raise")
    outer = Pipeline([("search", search)]).fit(train, labels)
    fitted = search.best_estimator_.named_steps["nmf"]

    report = evaluate_classifier(outer, query, truth)
    assert report["status"] == "valid"
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    diagnostics = report["diagnostics"]
    assert "final_estimator" not in diagnostics
    assert diagnostics["n_features_in"] == train.shape[1]
    assert diagnostics["selected_feature_indices"] == fitted.get_support(indices=True).tolist()
    assert diagnostics["classifier_n_iter"] is None
    assert diagnostics["n_iter"] == fitted.decomposition_.n_iter_
    assert diagnostics["last_transform_performed"] is True
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], outer.predict(query))


def test_instance_prediction_override_keeps_outer_diagnostics_and_policy(data, monkeypatch):
    train, labels, query, truth = data
    model = Pipeline([("nmf", screened_nmf())]).fit(train, labels)
    model.decision_threshold_ = 0.375
    calls = []

    def constant_labels(rows):
        calls.append(len(rows))
        return np.full(len(rows), model.classes_[0])

    monkeypatch.setattr(model, "predict", constant_labels)
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid"
    assert calls == [len(query)]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"],
                                  np.full(len(query), model.classes_[0]))
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"],
                               model.predict_proba(query)[:, 1])
    diagnostics = report["diagnostics"]
    assert diagnostics["decision_threshold"] == 0.375
    assert "selected_feature_indices" not in diagnostics
    assert "final_estimator" not in diagnostics


def test_first_screen_keeps_raw_feature_mask_separate_from_terminal_mask(data):
    train, labels, query, truth = data
    screen = BinaryScreening(screening="percentile", percentile=50)
    model = Pipeline([("screen", screen), ("nmf", screened_nmf())]).fit(train, labels)
    fitted = model.named_steps["nmf"]
    raw = screen.get_support(indices=True).tolist()
    terminal = fitted.get_support(indices=True).tolist()
    assert 0 < len(terminal) < len(raw) < train.shape[1]

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid"
    diagnostics = report["diagnostics"]
    assert diagnostics["n_features_in"] == train.shape[1]
    assert diagnostics["selected_feature_indices"] == raw
    assert "raw_selection_scope" not in diagnostics
    assert diagnostics["n_selected_features"] == len(raw)
    assert diagnostics["n_constant_features"] == screen.n_constant_features_
    assert diagnostics["n_infinite_scores"] == screen.n_infinite_scores_
    assert diagnostics["final_estimator"]["n_features_in"] == len(raw)
    assert diagnostics["final_estimator"]["selected_feature_indices"] == terminal


def test_wrappers_own_projection_flag_retains_its_convergence_veto(data):
    train, labels, query, truth = data
    model = Pipeline([("nmf", screened_nmf())]).fit(train, labels)
    assert model.named_steps["nmf"].converged_ is True
    model.last_transform_converged_ = np.bool_(False)

    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], model.predict(query))


@pytest.mark.parametrize("template_kind", ["median_imputer", "replace_passthrough"])
def test_capped_head_in_refitted_pipeline_is_qualified_from_the_winner(data, template_kind):
    train, labels, query, truth = data
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    if template_kind == "median_imputer":
        train = train.copy()
        train[::7, 0] = np.nan
        template = Pipeline([("impute", SimpleImputer(strategy="median")), ("nmf", capped)])
        grid = {}
    else:
        template = Pipeline([("nmf", "passthrough")])
        grid = {"nmf": [capped]}
    search = GridSearchCV(template, grid, scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)

    winner = search.best_estimator_
    fitted = winner.named_steps["nmf"]
    assert fitted.classifier_converged_ is False
    iterations = fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    for wrapper in (winner, search):
        report = evaluate_classifier(wrapper, query, truth)
        assert report["status"] == "provisional_nonconvergence"
        assert report["diagnostics"]["classifier_converged"] is False
        assert report["diagnostics"]["classifier_n_iter"] == iterations


@pytest.mark.parametrize("search_type", [GridSearchCV, RandomizedSearchCV])
@pytest.mark.parametrize("prefix_kind", ["named_identity", "grouped_numeric"])
@pytest.mark.parametrize("cap", [1, 1000], ids=["capped", "converged"])
def test_stock_prefix_reports_reference_the_fitted_head_and_its_columns(
    data, search_type, prefix_kind, cap,
):
    train, labels, query, truth = data
    if prefix_kind == "named_identity":
        prefix = FunctionTransformer(feature_names_out="one-to-one")
    else:
        train = train.copy()
        train[::7, 0] = np.nan
        prefix = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", MinMaxScaler(clip=True)),
        ])
    template = Pipeline([("pre", prefix), ("nmf", screened_nmf(
        classifier="logistic", logistic_max_iter=cap, logistic_tol=1e-10))])
    options = {"n_iter": 1, "random_state": 71} if search_type is RandomizedSearchCV else {}
    search = search_type(template, {"nmf__n_components": [2]}, scoring="accuracy",
                         cv=2, n_jobs=1, error_score="raise", **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(train, labels)
    winner = search.best_estimator_
    fitted = winner.named_steps["nmf"]
    head = fitted.classifier_.named_steps["logistic"]
    converged = cap != 1
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught) is (not converged)
    assert fitted.classifier_converged_ is converged
    transformed = winner.named_steps["pre"].transform(query)
    coordinates = fitted.transform(transformed)
    expected_labels = fitted.classifier_.predict(coordinates)
    expected_scores = fitted.classifier_.predict_proba(coordinates)[:, 1]
    selected = fitted.get_support(indices=True).tolist()
    assert 0 < len(selected) < transformed.shape[1]

    for wrapper in (winner, search):
        report = evaluate_classifier(wrapper, query, truth)
        assert report["status"] == ("valid" if converged else "provisional_nonconvergence")
        assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
        diagnostics = report["diagnostics"]
        assert diagnostics["n_features_in"] == train.shape[1]
        assert diagnostics["classifier_converged"] is converged
        assert diagnostics["classifier_n_iter"] == head.n_iter_.tolist()
        assert diagnostics["classifier_convergence_warnings"] == list(fitted.classifier_convergence_warnings_)
        assert diagnostics["fitted_classifier_type"] == f"{type(head).__module__}.{type(head).__qualname__}"
        if prefix_kind == "named_identity":
            assert "final_estimator" not in diagnostics
            assert diagnostics["last_transform_performed"] is True
            terminal = diagnostics
        else:
            assert transformed.shape[1] == train.shape[1] + 1
            assert "selected_feature_indices" not in diagnostics
            terminal = diagnostics["final_estimator"]
            assert terminal.get("last_transform_performed") is not True
        assert terminal["n_features_in"] == transformed.shape[1]
        assert terminal["n_selected_features"] == len(selected)
        assert terminal["selected_feature_indices"] == selected
        assert terminal["n_iter"] == fitted.decomposition_.n_iter_


@pytest.mark.parametrize("override", ["feature_names_out", "nested_transform"])
def test_opaque_prefix_retains_public_calls_and_outer_report(data, monkeypatch, override):
    train, labels, query, truth = data
    identity = FunctionTransformer(feature_names_out="one-to-one")
    prefix = identity if override == "feature_names_out" else Pipeline([
        ("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler(clip=True))])
    model = Pipeline([("pre", prefix), ("nmf", screened_nmf())]).fit(train, labels)
    calls = []
    if override == "feature_names_out":
        def names(transformer, input_features):
            calls.append("names")
            return input_features

        monkeypatch.setattr(identity, "feature_names_out", names)
    else:
        scale = prefix.named_steps["scale"]
        original = scale.transform

        def transform(rows):
            calls.append("scale")
            return original(rows)

        monkeypatch.setattr(scale, "transform", transform)

    expected_labels = model.predict(query)
    expected_scores = model.predict_proba(query)[:, 1]
    public_calls = calls.copy()
    calls.clear()
    report = evaluate_classifier(model, query, truth)
    assert calls == public_calls
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    diagnostics = report["diagnostics"]
    assert "selected_feature_indices" not in diagnostics
    assert "final_estimator" not in diagnostics
    assert diagnostics["last_transform_performed"] is True
    assert diagnostics["last_transform_converged"] is True


def test_nested_identity_prefix_retains_raw_selection_and_current_projection(data):
    train, labels, query, truth = data
    prefix = Pipeline([("skip", "passthrough"),
                       ("names", FunctionTransformer(feature_names_out="one-to-one"))])
    model = Pipeline([("pre", prefix), ("nmf", screened_nmf())]).fit(train, labels)
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid"
    diagnostics = report["diagnostics"]
    assert "final_estimator" not in diagnostics
    assert diagnostics["selected_feature_indices"] == model.named_steps["nmf"].get_support(indices=True).tolist()
    assert diagnostics["last_transform_performed"] is True


@pytest.mark.parametrize("opaque", ["cycle", "transform", "__eq__", "__ne__"])
def test_report_inspection_stops_at_cyclic_or_overridden_nested_pipeline(opaque, monkeypatch):
    prefix = Pipeline([("identity", FunctionTransformer())])
    leaf = screened_nmf()
    model = Pipeline([("pre", prefix), ("nmf", leaf)])
    assert _heldout_report_target(model)[0] is leaf
    if opaque == "cycle":
        prefix.steps.append(("loop", prefix))
    else:
        def unexpected(*args, **kwargs):
            pytest.fail(f"report inspection called {opaque}")

        # Python resolves equality operators on the class.
        monkeypatch.setattr(prefix if opaque == "transform" else Pipeline, opaque, unexpected)
    assert _heldout_report_target(model)[0] is model


@pytest.mark.parametrize(("global_mode", "local_mode"), [("pandas", None), ("default", "pandas")])
def test_named_identity_uses_its_effective_output_mode_for_projection_attribution(
    data, monkeypatch, global_mode, local_mode,
):
    train, labels, query, truth = data
    identity = FunctionTransformer(feature_names_out="one-to-one")
    leaf = screened_nmf()
    model = Pipeline([("identity", identity), ("nmf", leaf)]).fit(train, labels)
    probes = []

    class ProbingWrapKeys:
        def __contains__(self, key):
            with config_context(transform_output="default"):
                probes.append(leaf.predict(query[:1]))
            raise RuntimeError("output wrapping stopped before terminal dispatch")

    monkeypatch.setattr(identity, "_sklearn_auto_wrap_output_keys", ProbingWrapKeys())
    if local_mode is not None:
        identity.set_output(transform=local_mode)
    with config_context(transform_output=global_mode):
        assert _heldout_report_target(model)[0] is model
        assert not probes
        failed = evaluate_classifier(model, query, truth)
        assert failed["status"] == "failed"
        assert failed["error"] == "output wrapping stopped before terminal dispatch"
        assert failed["diagnostics"].get("last_transform_performed") is not True
        assert len(probes) == 1 and probes[0].shape == (1,)

        identity.set_output(transform="default")
        assert _heldout_report_target(model)[0] is leaf
        recovered = evaluate_classifier(model, query, truth)
        assert recovered["status"] == "valid"
        assert recovered["diagnostics"]["last_transform_performed"] is True
        assert recovered["diagnostics"]["selected_feature_indices"] == leaf.get_support(indices=True).tolist()
        assert len(probes) == 1


@pytest.mark.parametrize("opaque", ["recursive_remainder", "malformed_member", "overridden_columns"])
def test_report_inspection_declines_unsafe_nested_column_transformer(data, opaque, monkeypatch):
    train, _, _, _ = data
    columns = ColumnTransformer([("choose", "passthrough", [1, 0])]).fit(train)
    leaf = screened_nmf()
    model = Pipeline([("pre", Pipeline([("cols", columns)])), ("nmf", leaf)])
    assert _heldout_report_target(model)[0] is leaf
    if opaque == "recursive_remainder":
        columns.remainder = columns
    elif opaque == "malformed_member":
        columns.transformers_ = [("choose", "passthrough")]
    else:
        class UninspectableMembers(list):
            def __iter__(self):
                pytest.fail("report inspection iterated custom members")

        monkeypatch.setattr(columns, "transform", lambda rows: pytest.fail("unexpected transform"))
        columns.transformers_ = UninspectableMembers()
    assert _heldout_report_target(model)[0] is model


def test_unused_pipeline_remainder_retains_capped_winners_status(data):
    train, labels, query, truth = data
    columns = ColumnTransformer(
        [("all", "passthrough", list(range(train.shape[1])))],
        remainder=Pipeline([("scale", MinMaxScaler()), ("normalize", Normalizer())]),
    )
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    search = GridSearchCV(Pipeline([("cols", columns), ("nmf", capped)]), {},
                          scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    winner = search.best_estimator_
    fitted = winner.named_steps["nmf"]
    np.testing.assert_array_equal(winner.named_steps["cols"].transform(query), query)
    assert fitted.classifier_converged_ is False
    report = evaluate_classifier(search, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    diag = report["diagnostics"]
    assert diag["classifier_converged"] is False
    assert diag["classifier_n_iter"] == fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert diag["final_estimator"]["selected_feature_indices"] == fitted.get_support(indices=True).tolist()


def test_named_table_probe_before_terminal_dispatch_retains_only_fitted_evidence(data):
    pd = pytest.importorskip("pandas")
    train, labels, query, truth = data
    names = [f"feature_{i}" for i in range(train.shape[1])]
    training = pd.DataFrame(train, columns=names)
    leaf = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    model = Pipeline([("names", FunctionTransformer(feature_names_out="one-to-one")), ("nmf", leaf)])
    with pytest.warns(ConvergenceWarning):
        model.fit(training, labels)
    assert leaf.classifier_converged_ is False
    identity_transform = inspect.unwrap(FunctionTransformer.transform).__code__
    probe_row = training.iloc[:1]
    probes = []

    class ProbingFrame(pd.DataFrame):
        @property
        def _constructor(self):
            return ProbingFrame

        def __getattribute__(self, name):
            # Let input validation and table copying finish. Only the stock
            # transform's public column lookup runs the incidental prediction.
            if name == "columns" and sys._getframe(1).f_code is identity_transform:
                probes.append(leaf.predict(probe_row))
                raise RuntimeError("column lookup stopped before terminal dispatch")
            return super().__getattribute__(name)

    report = evaluate_classifier(model, ProbingFrame(query, columns=names), truth)
    assert report["status"] == "failed"
    assert report["error"] == "column lookup stopped before terminal dispatch"
    assert len(probes) == 1 and probes[0].shape == (1,)
    diag = report["diagnostics"]
    assert diag.get("last_transform_performed") is not True
    assert diag["classifier_converged"] is False
    assert diag["classifier_n_iter"] == leaf.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert diag["n_features_in"] == len(names)
    assert diag["selected_feature_indices"] == leaf.get_support(indices=True).tolist()


@pytest.mark.parametrize(("search_type", "cap", "global_mode", "winner_mode"), [
    pytest.param(GridSearchCV, 1, "pandas", None, id="capped-global-pandas"),
    pytest.param(RandomizedSearchCV, 1, "polars", None, id="capped-global-polars"),
    pytest.param(GridSearchCV, 1000, "pandas", "polars", id="converged-local-polars"),
    pytest.param(RandomizedSearchCV, 1, "polars", "default", id="capped-local-default"),
])
def test_plain_identity_output_modes_preserve_the_refitted_head_and_public_predictions(
    data, search_type, cap, global_mode, winner_mode,
):
    train, labels, query, truth = data
    template = Pipeline([("identity", FunctionTransformer()), ("nmf", screened_nmf(
        classifier="logistic", logistic_max_iter=cap, logistic_tol=1e-10))])
    options = {"n_iter": 1, "random_state": 71} if search_type is RandomizedSearchCV else {}
    search = search_type(template, {"nmf__n_components": [2]}, scoring="accuracy",
                         cv=2, n_jobs=1, error_score="raise", **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(train, labels)
    winner = search.best_estimator_
    if winner_mode is not None:
        # The search template keeps the global mode. Only the winner transforms the query.
        winner.named_steps["identity"].set_output(transform=winner_mode)
    leaf = winner.named_steps["nmf"]
    head = leaf.classifier_.named_steps["logistic"]
    assert leaf.classifier_converged_ is (cap != 1)
    selected = leaf.get_support(indices=True).tolist()
    assert 0 < len(selected) < query.shape[1]

    effective_mode = winner_mode if winner_mode is not None else global_mode
    with config_context(transform_output=global_mode):
        for wrapper in (winner, search):
            with warnings.catch_warnings(record=True) as public_warnings:
                warnings.simplefilter("always")
                expected_labels = wrapper.predict(query)
                expected_scores = wrapper.predict_proba(query)[:, 1]
            report = evaluate_classifier(wrapper, query, truth)
            assert report["status"] == ("valid" if cap != 1 else "provisional_nonconvergence")
            assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
            np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
            np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
            assert report["warnings"] == [
                {"category": warning.category.__name__, "message": str(warning.message)}
                for warning in public_warnings
            ]
            output_warnings = [w for w in public_warnings if "set_output" in str(w.message)]
            if effective_mode != "default":
                assert len(output_warnings) == 2
                assert all(effective_mode in str(w.message) for w in output_warnings)
            else:
                assert not output_warnings

            diag = report["diagnostics"]
            assert diag["classifier_converged"] is leaf.classifier_converged_
            assert diag["classifier_n_iter"] == head.n_iter_.tolist()
            assert diag["classifier_convergence_warnings"] == list(leaf.classifier_convergence_warnings_)
            assert diag["fitted_classifier_type"] == f"{type(head).__module__}.{type(head).__qualname__}"
            assert "final_estimator" not in diag
            assert diag["n_features_in"] == query.shape[1]
            assert diag["selected_feature_indices"] == selected
            if effective_mode == "default":
                assert diag["last_transform_performed"] is True
                assert diag["last_transform_converged"] is True
            else:
                assert not any(key.startswith("last_transform_") for key in diag)


def test_plain_identity_output_warning_can_probe_the_leaf_before_terminal_dispatch(data, monkeypatch):
    train, labels, query, truth = data
    prefix = Pipeline([("warning", FunctionTransformer()),
                       ("quiet", FunctionTransformer().set_output(transform="default"))])
    leaf = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    search = GridSearchCV(Pipeline([("pre", prefix), ("nmf", leaf)]), {},
                          scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    fitted = search.best_estimator_.named_steps["nmf"]
    assert fitted.classifier_converged_ is False
    probes = []
    original_warn = warnings.warn

    def warn(message, *args, **kwargs):
        if "set_output" in str(message):
            with config_context(transform_output="default"):
                probes.append(fitted.predict(query[:1]))
            raise RuntimeError("output warning stopped before terminal dispatch")
        return original_warn(message, *args, **kwargs)

    monkeypatch.setattr(warnings, "warn", warn)
    with config_context(transform_output="pandas"):
        report = evaluate_classifier(search, query, truth)
    assert len(probes) == 1 and probes[0].shape == (1,)
    assert report["status"] == "failed"
    assert report["error_type"] == "RuntimeError"
    assert report["error"] == "output warning stopped before terminal dispatch"
    assert "predictions" not in report
    diag = report["diagnostics"]
    assert diag["classifier_converged"] is False
    assert diag["classifier_n_iter"] == fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert diag["selected_feature_indices"] == fitted.get_support(indices=True).tolist()
    assert not any(key.startswith("last_transform_") for key in diag)


def test_named_search_template_with_plain_refitted_winner_uses_winners_columns(data):
    train, labels, query, truth = data
    named = FunctionTransformer(feature_names_out="one-to-one")
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    search = GridSearchCV(Pipeline([("identity", named), ("nmf", capped)]),
                          {"identity__feature_names_out": [None]}, scoring="accuracy",
                          cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    winner = search.best_estimator_
    assert search.estimator.named_steps["identity"].feature_names_out == "one-to-one"
    assert winner.named_steps["identity"].feature_names_out is None
    fitted = winner.named_steps["nmf"]
    assert fitted.classifier_converged_ is False

    with config_context(transform_output="polars"):
        report = evaluate_classifier(search, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], fitted.predict(query))
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], fitted.predict_proba(query)[:, 1])
    assert sum("set_output" in w["message"] and "polars" in w["message"] for w in report["warnings"]) == 2
    diag = report["diagnostics"]
    assert diag["classifier_converged"] is False
    assert diag["classifier_n_iter"] == fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert diag["selected_feature_indices"] == fitted.get_support(indices=True).tolist()
    assert not any(key.startswith("last_transform_") for key in diag)


@pytest.mark.parametrize(("search_type", "template_setting"), [
    pytest.param(GridSearchCV, "validate", id="grid-validating-template"),
    pytest.param(RandomizedSearchCV, "func", id="randomized-transform-callback-template"),
    pytest.param(GridSearchCV, "head", id="grid-replaced-classifier"),
])
def test_refitted_search_reports_the_winner_after_template_replacement(data, search_type, template_setting):
    train, labels, query, truth = data
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    if template_setting == "validate":
        prefix = FunctionTransformer(validate=True)
        head = capped
        grid = {"pre__validate": [False]}
    elif template_setting == "func":
        def unused_transform(rows):
            pytest.fail("a transform configured only on the unfitted template was called")

        prefix = FunctionTransformer(func=unused_transform)
        head = capped
        grid = {"pre__func": [None]}
    else:
        prefix = "passthrough"
        head = LogisticRegression()
        grid = {"head": [capped]}
    options = {"n_iter": 1, "random_state": 71} if search_type is RandomizedSearchCV else {}
    search = search_type(Pipeline([("pre", prefix), ("head", head)]), grid, cv=2,
                         scoring="accuracy", n_jobs=1, error_score="raise", **options)
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    winner = search.best_estimator_
    fitted = winner.named_steps["head"]
    assert fitted.classifier_converged_ is False
    if template_setting == "validate":
        assert prefix.validate is True and winner.named_steps["pre"].validate is False
    elif template_setting == "func":
        assert prefix.func is unused_transform and winner.named_steps["pre"].func is None
    else:
        assert search.estimator.named_steps["head"] is head and type(fitted) is NMFClassifier

    direct = evaluate_classifier(winner, query, truth)
    report = evaluate_classifier(search, query, truth)
    assert report["status"] == direct["status"] == "provisional_nonconvergence"
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    assert report["predictions"] == direct["predictions"]
    assert report["metrics"] == direct["metrics"]
    assert report["warnings"] == direct["warnings"] == []
    diag = report["diagnostics"]
    assert "final_estimator" not in diag
    assert diag["classifier_converged"] is False
    assert diag["classifier_n_iter"] == fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert diag["classifier_convergence_warnings"] == list(fitted.classifier_convergence_warnings_)
    assert diag["fitted_classifier_type"] == direct["diagnostics"]["fitted_classifier_type"]
    assert diag["n_features_in"] == train.shape[1]
    assert diag["selected_feature_indices"] == fitted.get_support(indices=True).tolist()
    if template_setting != "head":
        assert diag["last_transform_performed"] is True
        assert diag["last_transform_converged"] is True


@pytest.mark.parametrize("hook", ["sklearn_tags", "validate_truth_value"])
def test_search_template_tag_failure_preserves_the_public_error_without_repeating_the_probe(data, monkeypatch, hook):
    train, labels, query, truth = data
    template_pre = FunctionTransformer(validate=True)
    search = GridSearchCV(
        Pipeline([("pre", template_pre), ("nmf", screened_nmf())]),
        {"pre__validate": [False]}, scoring="accuracy", cv=2, n_jobs=1, error_score="raise",
    ).fit(train, labels)
    fitted = search.best_estimator_.named_steps["nmf"]
    probes = []

    def probe_then_fail():
        probes.append(fitted.predict(query[:1]).tolist())
        raise RuntimeError("search template tags stopped before winner dispatch")

    if hook == "sklearn_tags":
        monkeypatch.setattr(template_pre, "__sklearn_tags__", probe_then_fail)
    else:
        class ProbingValue:
            def __bool__(self):
                return probe_then_fail()

        monkeypatch.setattr(template_pre, "validate", ProbingValue())
    with pytest.raises(RuntimeError) as failure:
        search.predict(query)
    expected_probes = probes.copy()
    assert len(expected_probes) == 1 and len(expected_probes[0]) == 1
    probes.clear()

    report = evaluate_classifier(search, query, truth)
    assert probes == expected_probes
    assert report["status"] == "failed"
    assert report["error_type"] == "RuntimeError"
    assert report["error"] == str(failure.value)
    assert report["warnings"] == []
    assert "predictions" not in report and "metrics" not in report
    diag = report["diagnostics"]
    assert "classifier_converged" not in diag
    assert "selected_feature_indices" not in diag
    assert not any(key.startswith("last_transform_") for key in diag)


@pytest.mark.parametrize("refitted_search", [False, True], ids=["pipeline", "refitted-search"])
def test_plain_identity_preserves_terminal_projection_warnings_and_errors(data, refitted_search):
    train, labels, query, truth = data
    leaf = screened_nmf(classifier="logistic").set_params(solver="cd", tol=0.01, max_iter=1000)
    if refitted_search:
        template = Pipeline([("identity", FunctionTransformer(validate=True)), ("nmf", leaf)])
        model = GridSearchCV(template, {"identity__validate": [False]}, scoring="accuracy",
                             cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        leaf = model.best_estimator_.named_steps["nmf"]
    else:
        model = Pipeline([("identity", FunctionTransformer()), ("nmf", leaf)]).fit(train, labels)
    assert leaf.converged_ is True and leaf.classifier_converged_ is True
    # Only the held-out CD projection receives a one-sweep budget.
    leaf.decomposition_.set_params(max_iter=1, tol=1e-12)
    with config_context(transform_output="pandas"):
        direct = evaluate_classifier(leaf, query, truth)
        wrapped = evaluate_classifier(model, query, truth)
        direct_error = evaluate_classifier(leaf, query[:, :-1], truth)
        wrapped_error = evaluate_classifier(model, query[:, :-1], truth)

    assert direct["diagnostics"]["last_transform_converged"] is False
    assert direct["status"] == wrapped["status"] == "provisional_nonconvergence"
    direct_warnings = [w for w in direct["warnings"] if w["category"] == "ConvergenceWarning"]
    assert len(direct_warnings) == 1
    assert [w for w in wrapped["warnings"] if w["category"] == "ConvergenceWarning"] == direct_warnings * 2
    assert sum("set_output" in w["message"] for w in wrapped["warnings"]) == 2
    np.testing.assert_array_equal(wrapped["predictions"]["predicted_labels"], direct["predictions"]["predicted_labels"])
    np.testing.assert_allclose(wrapped["predictions"]["positive_class_probability"],
                               direct["predictions"]["positive_class_probability"])

    assert direct_error["diagnostics"]["last_transform_performed"] is True
    assert wrapped_error["status"] == direct_error["status"] == "failed"
    assert wrapped_error["error_type"] == direct_error["error_type"] == "ValueError"
    assert wrapped_error["error"] == direct_error["error"]
    assert "predictions" not in wrapped_error
    assert sum("set_output" in w["message"] for w in wrapped_error["warnings"]) == 1
    for report in (wrapped, wrapped_error):
        diag = report["diagnostics"]
        assert diag["classifier_converged"] is True
        assert diag["selected_feature_indices"] == leaf.get_support(indices=True).tolist()
        assert not any(key.startswith("last_transform_") for key in diag)


@pytest.mark.parametrize("successful_tag_probe", [False, True], ids=["stock-normalizer", "probing-tags"])
def test_opaque_template_uses_only_stored_refit_facts_after_public_success(data, monkeypatch, successful_tag_probe):
    train, labels, query, truth = data
    columns = [7, 6, 1, 0]
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10,
                          positive_label=0, decision_threshold=0.4)
    template = Pipeline([("pre", Normalizer()), ("head", capped)])
    replacement = ColumnTransformer([("kept", "passthrough", columns)])
    search = GridSearchCV(template, {"pre": [replacement]}, scoring="accuracy",
                          cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    fitted = search.best_estimator_.named_steps["head"]
    assert fitted.classifier_converged_ is False
    selected = fitted.get_support(indices=True).tolist()
    assert 0 < len(selected) < len(columns) < train.shape[1]
    probes = []
    if successful_tag_probe:
        original = template.__sklearn_tags__

        def tags():
            # A real, unrelated one-row prediction occurs inside the public tag check.
            probes.append(fitted.predict(query[:1, columns]).tolist())
            return original()

        monkeypatch.setattr(template, "__sklearn_tags__", tags)

    expected_labels = search.predict(query)
    expected_scores = search.predict_proba(query)[:, 1]
    expected_probes = probes.copy()
    if successful_tag_probe:
        assert len(expected_probes) == 2
    probes.clear()
    report = evaluate_classifier(search, query, truth)
    assert probes == expected_probes
    assert report["status"] == "provisional_nonconvergence"
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    diag = report["diagnostics"]
    assert "selected_feature_indices" not in diag
    assert not any(key.startswith("last_transform_") for key in diag)
    refit = diag["refitted_estimator"]
    assert refit["classifier_converged"] is False
    assert refit["classifier_n_iter"] == fitted.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert refit["n_features_in"] == len(columns)
    assert refit["n_selected_features"] == len(selected)
    assert refit["selected_feature_indices"] == selected
    assert not any(key.startswith("last_transform_") for key in refit)
    summary = format_evaluation_summary(report)
    assert refit["decision_threshold"] == 0.4 and refit["positive_label"] == 0
    assert "The fitted decision threshold" not in summary
    assert "Fit results describe the stored refitted NMF" in summary
    assert "| Classifier fit | failed |" in summary
    assert "| Latest projection | unavailable |" in summary


@pytest.mark.parametrize("restore_for_proba", [False, True], ids=["persistent", "restored"])
def test_opaque_tag_can_replace_terminal_under_same_refitted_pipeline(data, monkeypatch, restore_for_proba):
    train, labels, query, truth = data
    # Opposite thresholds make a mixed label/probability route observable.
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10, decision_threshold=0.0)
    template = Pipeline([("pre", Normalizer()), ("head", capped)])
    search = GridSearchCV(template, {"pre": ["passthrough"]}, scoring="accuracy",
                          cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    winner = search.best_estimator_
    first = winner.named_steps["head"]
    second = screened_nmf(classifier="logistic", logistic_max_iter=1000, logistic_tol=1e-10,
                          decision_threshold=1.0).fit(train, labels)
    assert first.classifier_converged_ is False and second.classifier_converged_ is True
    original_tags = template.__sklearn_tags__
    calls = []

    def change_winner():
        calls.append(len(calls) + 1)
        active = first if restore_for_proba and len(calls) == 2 else second
        winner.steps[-1] = ("head", active)
        return original_tags()

    monkeypatch.setattr(template, "__sklearn_tags__", change_winner)
    expected_labels = search.predict(query)
    expected_scores = search.predict_proba(query)[:, 1]
    assert calls == [1, 2]
    np.testing.assert_array_equal(expected_labels, second.predict(query))
    assert not np.array_equal(expected_labels, first.predict(query))
    np.testing.assert_allclose(expected_scores, (first if restore_for_proba else second).predict_proba(query)[:, 1])
    calls.clear()
    winner.steps[-1] = ("head", first)

    report = evaluate_classifier(search, query, truth)
    assert calls == [1, 2]
    assert search.best_estimator_ is winner
    assert winner.named_steps["head"] is (first if restore_for_proba else second)
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    assert report["status"] == "provisional_refit_changed"
    diag = report["diagnostics"]
    assert diag["refitted_estimator_changed"] is True
    assert "The stored winner changed" in format_evaluation_summary(report)
    assert "refitted_estimator" not in diag
    assert "classifier_converged" not in diag
    assert "selected_feature_indices" not in diag
    assert not any(key.startswith("last_transform_") for key in diag)


@pytest.mark.parametrize("prefix_kind", ["feature_union", "read_only_property"])
def test_outer_diagnostics_preserve_the_first_steps_public_input_width(data, prefix_kind):
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.pipeline import FeatureUnion

    class EveryOtherColumn(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.input_shape_ = X.shape
            return self

        @property
        def n_features_in_(self):
            return self.input_shape_[1]

        def transform(self, X):
            return X[:, ::2]

    train, labels, query, truth = data
    if prefix_kind == "feature_union":
        prefix = FeatureUnion([("scaled", MinMaxScaler(clip=True)), ("raw", "passthrough")])
    else:
        prefix = EveryOtherColumn()
    pipeline = Pipeline([("pre", prefix), ("nmf", screened_nmf())])
    search = GridSearchCV(pipeline, {}, cv=2, scoring="accuracy", n_jobs=1, error_score="raise")
    search.fit(train, labels)
    winner = search.best_estimator_
    assert winner.named_steps["nmf"].n_features_in_ != train.shape[1]

    for estimator in (winner, search):
        assert estimator.n_features_in_ == train.shape[1]
        report = evaluate_classifier(estimator, query, truth)
        assert report["status"] == "valid"
        assert report["diagnostics"]["n_features_in"] == estimator.n_features_in_
        assert report["diagnostics"]["n_selected_features"] == estimator.n_features_in_
        assert "selected_feature_indices" not in report["diagnostics"]


@pytest.mark.parametrize("prefix_kind", ["missing_value", "numpy_solver"])
def test_replaced_stock_template_with_scalar_settings_keeps_projection(data, prefix_kind):
    from sklearn.decomposition import PCA

    if prefix_kind == "missing_value":
        pandas = pytest.importorskip("pandas")
        prefix = SimpleImputer(strategy="median", missing_values=pandas.NA)
    else:
        prefix = PCA(svd_solver=np.str_("auto"))
    train, labels, query, truth = data
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    search = GridSearchCV(Pipeline([("pre", prefix), ("head", capped)]), {"pre": ["passthrough"]},
                          scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    report = evaluate_classifier(search, query, truth)
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"]["classifier_converged"] is False
    assert report["diagnostics"]["last_transform_performed"] is True
    assert report["predictions"] == evaluate_classifier(search.best_estimator_, query, truth)["predictions"]


@pytest.mark.parametrize("policy", ["numpy_bool", "numpy_string", "partial"])
def test_stock_truth_value_of_refit_policy_preserves_projection(data, policy):
    from functools import partial

    def choose(results, *, column):
        return int(np.argmax(results[column]))

    train, labels, query, truth = data
    scoring = "accuracy" if policy == "numpy_bool" else {"accuracy": "accuracy"}
    refit = {"numpy_bool": np.bool_(True), "numpy_string": np.str_("accuracy"),
             "partial": partial(choose, column="mean_test_accuracy")}[policy]
    search = GridSearchCV(screened_nmf(classifier="logistic"), {}, scoring=scoring, refit=refit,
                          cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    report = evaluate_classifier(search, query, truth)
    assert report["status"] == "valid"
    assert report["diagnostics"]["last_transform_performed"] is True
    assert report["predictions"] == evaluate_classifier(search.best_estimator_, query, truth)["predictions"]


@pytest.mark.parametrize("reorder", [False, True], ids=["leading-screen", "reordered-before-screen"])
@pytest.mark.parametrize("outer_search", [False, True], ids=["pipeline", "search"])
def test_stored_refit_only_reports_screen_indices_in_their_original_columns(data, reorder, outer_search):
    train, labels, query, truth = data
    order = list(range(train.shape[1] - 1, -1, -1))
    stages = [("reverse", ColumnTransformer([("cols", "passthrough", order)]))] if reorder else []
    stages.append(("screen", BinaryScreening(screening="percentile", percentile=50)))
    template = [("pre", Normalizer()), ("nmf", screened_nmf(classifier="logistic"))]
    search = GridSearchCV(Pipeline(stages + template if outer_search else template), {"pre": ["passthrough"]},
                          cv=2, scoring="accuracy", n_jobs=1, error_score="raise")
    model = search if outer_search else Pipeline(stages + [("search", search)])
    model.fit(train, labels)
    fitted_steps = (search.best_estimator_ if outer_search else model).named_steps
    local = fitted_steps["screen"].get_support(indices=True).tolist()
    report = evaluate_classifier(model, query, truth)
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], model.predict(query))
    diag = report["diagnostics"]
    if reorder:
        assert local != sorted(order[index] for index in local)
        assert "selected_feature_indices" not in diag
        assert "n_selected_features" not in diag
        assert "raw_selection_scope" not in diag
    else:
        assert diag["selected_feature_indices"] == local
        assert diag["n_selected_features"] == len(local)
        assert diag["raw_selection_scope"] == "stored_at_public_call_boundaries"
    assert diag["refitted_estimator"]["n_features_in"] == len(local)


@pytest.mark.parametrize(("change", "restore_for_scores"), [
    ("stable", False), ("replace", False), ("mask", False), ("prefix", False),
    ("replace", True), ("mask", True), ("prefix", True),
], ids=["stable", "replaced-screen", "mutated-mask", "reordered-prefix",
        "restored-screen", "restored-mask", "restored-prefix"])
def test_opaque_search_preserves_only_the_observed_raw_screen(data, monkeypatch, change, restore_for_scores):
    train, labels, query, truth = data
    screen_params = {"screening": "percentile", "percentile": 50}
    capped = screened_nmf(classifier="logistic", logistic_max_iter=1, logistic_tol=1e-10)
    template = Pipeline([("screen", BinaryScreening(**screen_params)), ("nmf", capped)])
    search = GridSearchCV(template, {}, scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    with pytest.warns(ConvergenceWarning):
        search.fit(train, labels)
    winner = search.best_estimator_
    screen, leaf = winner.named_steps["screen"], winner.named_steps["nmf"]
    assert leaf.classifier_converged_ is False

    reverse = np.arange(train.shape[1] - 1, -1, -1)
    reorder = ColumnTransformer([("reverse", "passthrough", reverse)]).fit(train)
    replacement = BinaryScreening(**screen_params).fit(train[:, reverse], labels)
    original_steps = list(winner.steps)
    original_mask = screen.get_support()
    selected = np.flatnonzero(original_mask)
    alternate = replacement.get_support(indices=True)
    assert len(alternate) == len(selected) == leaf.n_features_in_
    assert not np.array_equal(np.sort(reverse[selected]), selected)
    assert not np.array_equal(alternate, selected)
    changed_columns = reverse[selected] if change == "prefix" else alternate

    def set_change(active):
        if change == "replace":
            winner.steps[0] = ("screen", replacement if active else screen)
        elif change == "mask":
            screen.support_[:] = replacement.support_ if active else original_mask
            screen.selected_features_[:] = alternate if active else selected
        elif change == "prefix":
            winner.steps[:] = [("reorder", reorder), *original_steps] if active else original_steps

    original_tags = template.__sklearn_tags__
    calls = []

    def tags():
        calls.append(len(calls) + 1)
        set_change(not restore_for_scores or len(calls) == 1)
        warnings.warn(f"Template tag call {len(calls)}", UserWarning)
        return original_tags()

    monkeypatch.setattr(template, "__sklearn_tags__", tags)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        expected_labels = search.predict(query)
        expected_scores = search.predict_proba(query)[:, 1]
    assert calls == [1, 2]
    label_columns = selected if change == "stable" else changed_columns
    score_columns = selected if restore_for_scores else label_columns
    np.testing.assert_array_equal(expected_labels, leaf.predict(query[:, label_columns]))
    np.testing.assert_allclose(expected_scores, leaf.predict_proba(query[:, score_columns])[:, 1],
                               rtol=1e-13, atol=1e-15)

    calls.clear()
    set_change(False)
    report = evaluate_classifier(search, query, truth)
    assert calls == [1, 2]
    assert report["warnings"] == [{"category": w.category.__name__, "message": str(w.message)} for w in emitted]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    assert report["status"] == "provisional_nonconvergence"
    diag = report["diagnostics"]
    if change == "stable":
        assert diag["selected_feature_indices"] == selected.tolist()
        assert diag["n_selected_features"] == len(selected)
        assert diag["raw_selection_scope"] == "stored_at_public_call_boundaries"
    else:
        assert {"raw_selection_scope", "selected_feature_indices", "n_selected_features", "n_constant_features",
                "n_infinite_scores"}.isdisjoint(diag)
    fitted = diag["refitted_estimator"]
    assert fitted["classifier_converged"] is False
    assert fitted["classifier_n_iter"] == leaf.classifier_.named_steps["logistic"].n_iter_.tolist()
    assert fitted["n_features_in"] == len(selected)
    assert fitted["selected_feature_indices"] == leaf.get_support(indices=True).tolist()
    assert not any(key.startswith("last_transform_") for record in (diag, fitted) for key in record)


def test_opaque_search_reports_stored_mask_restored_within_each_public_call(data, monkeypatch, tmp_path):
    train, labels, query, truth = data
    template = Pipeline([("screen", BinaryScreening(screening="percentile", percentile=50)),
                         ("nmf", screened_nmf(classifier="logistic"))])
    search = GridSearchCV(template, {}, scoring="accuracy", cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    steps = search.best_estimator_.named_steps
    screen, leaf = steps["screen"], steps["nmf"]
    mask_a, columns_a = screen.support_, screen.selected_features_
    mask_b = ~mask_a
    columns_b = np.flatnonzero(mask_b)
    assert len(columns_b) == len(columns_a) == leaf.n_features_in_

    # B presents A's held-out rows in reverse order, so labels and scores distinguish them.
    query = query.copy()
    query[:, columns_b] = query[::-1, columns_a]
    rows_b = query[:, columns_b]
    labels_b, scores_b = leaf.predict(rows_b), leaf.predict_proba(rows_b)[:, 1]
    assert not np.array_equal(search.predict(query), labels_b)
    assert not np.allclose(search.predict_proba(query)[:, 1], scores_b)

    original_tags, original_transform = template.__sklearn_tags__, leaf.transform
    received = []

    def select_b():
        assert screen.support_ is mask_a
        screen.support_, screen.selected_features_ = mask_b, columns_b
        return original_tags()

    def project_then_restore_a(rows):
        assert screen.support_ is mask_b
        received.append(rows.copy())
        try:
            return original_transform(rows)
        finally:
            screen.support_, screen.selected_features_ = mask_a, columns_a

    monkeypatch.setattr(template, "__sklearn_tags__", select_b)
    monkeypatch.setattr(leaf, "transform", project_then_restore_a)
    expected_labels = search.predict(query)
    assert screen.support_ is mask_a
    expected_scores = search.predict_proba(query)[:, 1]
    assert screen.support_ is mask_a
    np.testing.assert_array_equal(expected_labels, labels_b)
    np.testing.assert_allclose(expected_scores, scores_b)

    received.clear()
    report = evaluate_classifier(search, query, truth)
    assert report["status"] == "valid"
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    assert screen.support_ is mask_a
    assert len(received) == 2
    for rows in received:
        np.testing.assert_array_equal(rows, rows_b)
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)

    path = tmp_path / "evaluation.json"
    write_json(path, report)
    for record in (report, json.loads(path.read_text(encoding="utf-8"))):
        diag = record["diagnostics"]
        assert diag["selected_feature_indices"] == columns_a.tolist()
        assert diag["n_selected_features"] == len(columns_a)
        assert diag["raw_selection_scope"] == "stored_at_public_call_boundaries"
        assert "raw_selection_scope" not in diag["refitted_estimator"]


@pytest.mark.parametrize("change", ["margin_override", "derived_screen"])
def test_opaque_search_withdraws_raw_screen_after_delegate_or_type_change(data, monkeypatch, change):
    train, labels, query, truth = data
    template = Pipeline([
        ("screen", BinaryScreening(screening="percentile", percentile=50)),
        ("nmf", screened_nmf(classifier="linear_svm")),
    ])
    search = GridSearchCV(template, {}, scoring="accuracy", cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    screen, leaf = winner.named_steps["screen"], winner.named_steps["nmf"]
    excluded = np.flatnonzero(~screen.get_support())[0]
    expected_status = "valid" if leaf.converged_ else "provisional_nonconvergence"

    class DerivedScreen(BinaryScreening):
        __slots__ = ()

    def raw_margin(rows):
        return rows[:, excluded]

    original_tags = template.__sklearn_tags__
    tag_calls = []

    def tags():
        tag_calls.append(len(tag_calls) + 1)
        if len(tag_calls) == 1:
            if change == "margin_override":
                winner.decision_function = raw_margin
            else:
                screen.__class__ = DerivedScreen
        warnings.warn(f"Template tag call {len(tag_calls)}", UserWarning)
        return original_tags()

    monkeypatch.setattr(template, "__sklearn_tags__", tags)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        expected_labels = search.predict(query)
        expected_margins = search.decision_function(query)
    assert tag_calls == [1, 2]
    if change == "margin_override":
        np.testing.assert_array_equal(expected_margins, query[:, excluded])
        del winner.decision_function
    else:
        assert type(screen) is DerivedScreen
        screen.__class__ = BinaryScreening

    tag_calls.clear()
    report = evaluate_classifier(search, query, truth)
    assert tag_calls == [1, 2]
    assert report["warnings"] == [{"category": w.category.__name__, "message": str(w.message)} for w in emitted]
    assert report["status"] == expected_status
    assert report["prediction_operation"] == "predict_plus_decision_function_calls"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_decision_margin"], expected_margins)
    diagnostics = report["diagnostics"]
    assert {"raw_selection_scope", "selected_feature_indices", "n_selected_features", "n_constant_features",
            "n_infinite_scores"}.isdisjoint(diagnostics)
    fitted = diagnostics["refitted_estimator"]
    assert fitted["n_features_in"] == leaf.n_features_in_
    assert fitted["selected_feature_indices"] == leaf.get_support(indices=True).tolist()
    assert fitted["classifier_converged"] == leaf.classifier_converged_
    assert not any(key.startswith("last_transform_") for record in (diagnostics, fitted) for key in record)


def test_opaque_search_does_not_compare_the_type_of_a_replaced_step_record(data, monkeypatch):
    train, labels, query, truth = data
    template = Pipeline([("identity", "passthrough"),
                         ("screen", BinaryScreening(screening="percentile", percentile=50)),
                         ("nmf", screened_nmf(classifier="logistic"))])
    search = GridSearchCV(template, {}, scoring="accuracy", cv=2, n_jobs=1, error_score="raise")
    search.fit(train, labels)
    winner = search.best_estimator_
    original = winner.steps[1]
    original_tags = template.__sklearn_tags__
    calls = []

    class RecordType(type):
        def __eq__(cls, other):
            calls.append("type equality")
            raise RuntimeError("Reading a step must not invoke its type's equality hook")

    class StepRecord(tuple, metaclass=RecordType):
        pass

    def replace_record():
        calls.append("template tags")
        winner.steps[1] = StepRecord(original)
        return original_tags()

    monkeypatch.setattr(template, "__sklearn_tags__", replace_record)
    expected_labels = search.predict(query)
    expected_scores = search.predict_proba(query)[:, 1]
    assert calls == ["template tags", "template tags"]
    winner.steps[1] = original
    calls.clear()

    report = evaluate_classifier(search, query, truth)
    assert calls == ["template tags", "template tags"]
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    diagnostics = report["diagnostics"]
    assert {"raw_selection_scope", "selected_feature_indices", "n_selected_features", "n_constant_features",
            "n_infinite_scores"}.isdisjoint(diagnostics)
    assert diagnostics["refitted_estimator"]["selected_feature_indices"] == (
        winner.steps[-1][1].get_support(indices=True).tolist())

    calls.clear()
    repeated = evaluate_classifier(search, query, truth)
    assert calls == ["template tags", "template tags"]
    assert repeated["predictions"] == report["predictions"]
