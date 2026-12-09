"""Held-out convergence for a fitted NMF reached through preprocessing."""

import warnings
import subprocess
import sys
from inspect import getattr_static
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from threadpoolctl import threadpool_limits

import supervised_nmf
from supervised_nmf import NMFClassifier, _mu_rowwise
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary


def fit_projection_case(solver, weights="uniform"):
    # Training rows follow individual components. The new mixture requires
    # more iterations with the very same fitted basis and stopping criterion.
    seed, rank, limit = (2, 2, 11) if solver == "cd" else (1, 4, 38)
    rng = np.random.default_rng(seed)
    prototypes = 1 + rng.uniform(.2, 1, (rank, 8))
    groups = np.arange(48) % rank
    coordinates = np.eye(rank)[groups] * rng.uniform(.5, 1, (48, 1))
    train = np.vstack((np.zeros(8), coordinates @ prototypes))
    labels = np.r_[0, groups % 2]
    mixture = .5 * prototypes[0] + .5 * prototypes[-1]
    difficult = np.stack((mixture, 1.1 * mixture))
    leaf = NMFClassifier(screening="none", solver=solver, n_components=rank, n_neighbors=3,
                         weights=weights, max_iter=limit, tol=.01, random_state=17,
                         projection_workers=1, projection_native_threads=1)
    pipeline = Pipeline([("scale", MinMaxScaler()), ("nmf", leaf)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(train, labels)
    assert leaf.converged_ and leaf.n_iter_ < limit
    return pipeline, difficult, np.zeros_like(difficult)


@pytest.mark.parametrize("solver", ["cd", "mu"])
def test_pipeline_reports_difficult_and_easy_projection_after_converged_training(solver):
    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case(solver)
        scale, leaf = model.named_steps["scale"], model.named_steps["nmf"]
        for rows, converged in ((difficult, False), (easy, True)):
            reference = evaluate_classifier(leaf, scale.transform(rows), [0, 1], threads=1)
            wrapped = evaluate_classifier(model, rows, [0, 1], threads=1)
            assert wrapped["predictions"] == reference["predictions"]
            assert wrapped["metrics"] == reference["metrics"]
            assert wrapped["status"] == reference["status"] == ("valid" if converged else "provisional_nonconvergence")
            assert wrapped["prediction_operation"] == "predict_plus_predict_proba_calls"
            expected = reference["diagnostics"]
            actual = wrapped["diagnostics"]
            assert actual["last_transform_converged"] is expected["last_transform_converged"] is converged
            assert actual["last_transform_warnings"] == expected["last_transform_warnings"]
            if solver == "mu" and not converged:
                assert actual["last_transform_mu_rowwise_capped_rows"] == len(rows)
            assert actual["final_estimator"]["converged"] is True
            assert "selected_feature_indices" not in actual
            text = format_evaluation_summary(wrapped)
            assert "| Overall fit | passed |" in text
            assert f"| Latest projection | {'passed' if converged else 'failed'} |" in text


def test_wrapped_projection_preserves_public_warning_displays_before_prediction(monkeypatch):
    notices = []
    change_threshold_at = None

    class ProjectionWarning(ConvergenceWarning):
        displays = 0

        def __str__(self):
            self.displays += 1
            if self.displays == change_threshold_at:
                leaf.decision_threshold_ = 1.
            return f"projection warning display {self.displays}"

    with threadpool_limits(limits=1):
        model, _, easy = fit_projection_case("cd")
        leaf = model.named_steps["nmf"]
        head = leaf.classifier_
        # Every neighborhood contains both labels, so changing the threshold
        # from zero to one changes the labels from all positive to all negative.
        head.set_params(n_neighbors=head.n_samples_fit_)
        leaf.decision_threshold_ = 0.
        transform = leaf.decomposition_.transform

        def project(rows):
            notice = ProjectionWarning()
            notices.append(notice)
            warnings.warn(notice)
            return transform(rows)

        monkeypatch.setattr(leaf.decomposition_, "transform", project)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            expected_labels = model.predict(easy)
            expected_scores = model.predict_proba(easy)[:, 1]
        assert np.all(expected_labels == 1) and np.all((0 < expected_scores) & (expected_scores < 1))
        assert len(notices) == 2 and notices[0].displays == notices[1].displays
        public_displays = notices[0].displays
        # Formatting the final report may do this. An additional diagnostic
        # display before the public head runs would change its actual output.
        change_threshold_at = public_displays + 1
        notices.clear()
        report = evaluate_classifier(model, easy, [0, 1], threads=1)

    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"]["last_transform_warnings"] == [f"projection warning display {public_displays}"]
    assert [w["category"] for w in report["warnings"]] == ["ProjectionWarning", "ProjectionWarning"]


def test_wrapped_projection_preserves_public_solver_error_and_warning_replay(monkeypatch):
    displays = []

    class ProjectionWarning(ConvergenceWarning):
        def __str__(self):
            displays.append("warning")
            return "solver warned before failing"

    class SolverFailure(RuntimeError):
        rendered = False

        def __str__(self):
            displays.append("error")
            if self.rendered:
                raise ValueError("formatting the solver error twice replaced the public exception")
            self.rendered = True
            return "unrecoverable solver error"

    def fail_projection(rows):
        warnings.warn(ProjectionWarning())
        raise SolverFailure()

    with threadpool_limits(limits=1):
        model, _, easy = fit_projection_case("cd")
        monkeypatch.setattr(model.named_steps["nmf"].decomposition_, "transform", fail_projection)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SolverFailure) as failure:
                model.predict(easy)
        # A failed evaluation displays the public error and the received
        # warnings once when assembling its returned report, in that order.
        expected_error = str(failure.value)
        expected_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
        expected_displays = displays.copy()
        displays.clear()
        report = evaluate_classifier(model, easy, [0, 1], threads=1)

    assert report["status"] == "failed" and "metrics" not in report
    assert report["error_type"] == "SolverFailure" and report["error"] == expected_error
    assert len(expected_warnings) == 1 and report["warnings"] == expected_warnings
    assert displays == expected_displays


def test_real_terminal_mu_cap_after_scaling_survives_diverted_warning(monkeypatch):
    diverted = []

    def divert(message, category, *, stacklevel):
        diverted.append(category)

    with threadpool_limits(limits=1):
        model, difficult, _ = fit_projection_case("mu")
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=divert))
        report = evaluate_classifier(model, difficult, [0, 1], threads=1)
    assert diverted and all(category is ConvergenceWarning for category in diverted)
    assert report["warnings"] == []
    assert report["status"] == "provisional_nonconvergence"
    assert report["diagnostics"]["last_transform_converged"] is False
    assert report["diagnostics"]["last_transform_mu_rowwise_capped_rows"] == len(difficult)


def test_separate_pipeline_outputs_can_use_different_projections():
    armed = False

    def weights(distances):
        if armed:
            # The first public call has already projected the hard rows. The
            # scaler now sends zeros to the next public call on the same rows.
            scale.scale_.fill(0)
        return np.ones_like(distances)

    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case("mu", weights)
        scale, leaf = model.named_steps["scale"], model.named_steps["nmf"]
        hard_report = evaluate_classifier(leaf, scale.transform(difficult), [0, 1], threads=1)
        easy_report = evaluate_classifier(leaf, scale.transform(easy), [0, 1], threads=1)
        assert hard_report["predictions"]["predicted_labels"] != easy_report["predictions"]["predicted_labels"]
        armed = True
        report = evaluate_classifier(model, difficult, [0, 1], threads=1)

    assert report["status"] == "provisional_nonconvergence"
    assert report["predictions"]["predicted_labels"] == hard_report["predictions"]["predicted_labels"]
    assert report["predictions"]["positive_class_probability"] == easy_report["predictions"]["positive_class_probability"]
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    diagnostics = report["diagnostics"]
    assert diagnostics["prediction_mu_rowwise_cap_observed"] is True
    assert diagnostics["last_transform_converged"] is True
    assert "last_transform_mu_rowwise_capped_rows" not in diagnostics


def test_later_score_mutation_withdraws_a_previously_matched_label_cap(monkeypatch):
    with threadpool_limits(limits=1):
        model, hard, easy = fit_projection_case("mu")
        leaf = model.named_steps["nmf"]
        stock_labels, stock_scores = leaf.predict, leaf.predict_proba
        transformed_hard = model.named_steps["scale"].transform(hard)
        returned = []
        def labels(rows):
            result = stock_labels(transformed_hard)
            assert np.array_equal(result, [1, 1])
            returned.append(result)
            return result
        def scores(rows):
            # The very label array already returned by the wrapper is still
            # live. Its final classification no longer uses the hard output.
            returned[-1][:] = [1, 0]
            return stock_scores(rows)
        monkeypatch.setattr(leaf, "predict", labels)
        monkeypatch.setattr(leaf, "predict_proba", scores)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        report = evaluate_classifier(model, easy, [0, 1], threads=1)
    assert len(returned) == 1 and np.array_equal(returned[0], [1, 0])
    assert report["predictions"]["predicted_labels"] == [1, 0]
    assert report["predictions"]["positive_class_probability"] == [0., 0.]
    assert report["metrics"]["accuracy"] == 0.
    assert report["warnings"] == [] and report["status"] == "provisional_projection_attribution"
    diagnostics = report["diagnostics"]
    assert diagnostics["wrapped_mu_rowwise_cap_attribution"] == "unresolved"
    assert "prediction_mu_rowwise_cap_observed" not in diagnostics
    assert diagnostics["last_transform_converged"] is True


class Scores(np.ndarray):
    pass


class ScoresWithGetattr(Scores):
    def __getattr__(self, name):
        raise AttributeError(name)


@pytest.mark.parametrize("score_view", [None, Scores, ScoresWithGetattr],
                         ids=["ndarray", "ndarray-subclass", "ndarray-subclass-getattr"])
def test_diagnostic_hook_cannot_change_labels_or_scores_after_metrics(monkeypatch, score_view):
    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case("mu")
        rows = np.stack((easy[0], difficult[0]))
        leaf = model.named_steps["nmf"]
        predict, predict_proba = leaf.predict, leaf.predict_proba
        saved = {}
        def labels(rows):
            saved["labels"] = predict(rows)
            return saved["labels"]
        def scores(rows):
            saved["scores"] = predict_proba(rows)
            if score_view is not None:
                return saved["scores"].view(score_view)
            return saved["scores"]
        class FitFlag:
            def __bool__(self):
                saved["labels"][:] = [1, 0]
                saved["scores"][:] = [[0., 1.], [1., 0.]]
                return True
        monkeypatch.setattr(leaf, "predict", labels)
        monkeypatch.setattr(leaf, "predict_proba", scores)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        model.converged_ = FitFlag()
        report = evaluate_classifier(model, rows, [0, 1], threads=1)

    # The hook really mutated the live public arrays after evaluation used them.
    assert saved["labels"].tolist() == [1, 0] and saved["scores"][:, 1].tolist() == [1., 0.]
    predictions = report["predictions"]
    assert predictions["predicted_labels"] == [0, 1]
    positive_scores = predictions["positive_class_probability"]
    assert positive_scores == [0., 1.]
    truth = np.asarray(predictions["true_labels"])
    assert report["metrics"]["accuracy"] == np.mean(truth == predictions["predicted_labels"])
    assert report["metrics"]["roc_auc"] == roc_auc_score(truth, positive_scores) == 1.
    assert report["metrics"]["average_precision"] == average_precision_score(truth, positive_scores) == 1.
    assert report["diagnostics"]["prediction_mu_rowwise_cap_observed"] is True
    assert report["status"] == "provisional_nonconvergence"


@pytest.mark.parametrize("subclass", [False, True], ids=["masked-array", "masked-subclass"])
def test_diagnostic_hook_preserves_masked_probability_values_and_mask(monkeypatch, subclass):
    class MaskedScores(np.ma.MaskedArray):
        pass

    scores = np.ma.array([[.75, .25], [.25, .75]], mask=[[False, True], [False, False]])
    if subclass:
        scores = scores.view(MaskedScores)

    class FitFlag:
        def __bool__(self):
            scores.data[:] = [[.25, .75], [.75, .25]]
            scores.mask[:] = [[False, False], [False, True]]
            return True

    with threadpool_limits(limits=1):
        model, _, easy = fit_projection_case("mu")
        monkeypatch.setattr(model.named_steps["nmf"], "predict_proba", lambda rows: scores)
        model.converged_ = FitFlag()
        # A single-class split omits ranking metrics and isolates the public mask.
        report = evaluate_classifier(model, easy, [1, 1], threads=1)

    assert scores[:, 1].tolist() == [.75, None]
    assert report["predictions"]["positive_class_probability"] == [None, .75]
    assert report["metrics"]["roc_auc"] is None


def test_custom_score_serialization_can_replace_winner_after_fit_diagnostics(monkeypatch):
    events = []

    class FitFlag:
        def __bool__(self):
            events.append("fit checked")
            return True

    class Scores(np.ndarray):
        def tolist(self):
            events.append("scores serialized")
            search.best_estimator_ = replacement
            return super().tolist()

    train = np.array([[1., 2.], [2., 1.], [1., 3.], [3., 1.],
                      [1., 4.], [4., 1.], [1., 5.], [5., 1.]])
    labels = [0, 1] * 4
    pipeline = Pipeline([("scale", MinMaxScaler()), ("nmf", NMFClassifier(
        screening="none", n_components=2, n_neighbors=1, random_state=42))])
    with threadpool_limits(limits=1):
        search = GridSearchCV(pipeline, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        winner = search.best_estimator_
        replacement = Pipeline(winner.steps.copy())
        scores = np.array([[.75, .25], [.25, .75]]).view(Scores)
        monkeypatch.setattr(winner.named_steps["nmf"], "predict_proba", lambda rows: scores)
        search.converged_ = FitFlag()
        # A single-class split keeps ranking metrics from consuming the scores.
        report = evaluate_classifier(search, train[:2], [0, 0], threads=1)

    assert events.count("scores serialized") == 1
    assert events[-1] == "scores serialized" and "fit checked" in events[:-1]
    assert search.best_estimator_ is replacement
    assert report["status"] == "valid"
    assert report["predictions"]["positive_class_probability"] == [.25, .75]


def test_knn_callback_discarding_hard_projection_does_not_mark_easy_output_failed():
    callback_warnings = []
    armed = False

    def weights(distances):
        if armed:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                leaf.transform(transformed_difficult)
            callback_warnings.extend(w.category for w in caught)
        return np.ones_like(distances)

    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case("mu", weights)
        scale, leaf = model.named_steps["scale"], model.named_steps["nmf"]
        transformed_difficult = scale.transform(difficult)
        reference = evaluate_classifier(model, easy, [0, 1], threads=1)
        hard_report = evaluate_classifier(leaf, transformed_difficult, [0, 1], threads=1)
        assert reference["predictions"] != hard_report["predictions"]
        assert hard_report["diagnostics"]["last_transform_converged"] is False
        armed = True
        report = evaluate_classifier(model, easy, [0, 1], threads=1)

    assert callback_warnings and all(category is ConvergenceWarning for category in callback_warnings)
    assert report["warnings"] == []
    assert report["predictions"] == reference["predictions"]
    assert report["metrics"] == reference["metrics"]
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_converged"] is True
    assert "last_transform_mu_rowwise_capped_rows" not in diagnostics
    assert "prediction_mu_rowwise_cap_observed" not in diagnostics
    assert "| Latest projection | passed |" in format_evaluation_summary(report)


@pytest.mark.parametrize("invalid_scores", [False, True], ids=["method-raises", "invalid-output"])
def test_later_score_failure_retains_confirmed_label_projection(monkeypatch, invalid_scores):
    with threadpool_limits(limits=1):
        model, hard, _ = fit_projection_case("mu")
        leaf = model.named_steps["nmf"]
        def scores(rows):
            if invalid_scores:
                return np.full((len(rows), 2), np.nan)
            raise RuntimeError("score dispatch failed")
        monkeypatch.setattr(leaf, "predict_proba", scores)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        report = evaluate_classifier(model, hard, [0, 1], threads=1)
    assert report["error"] == ("Nonfinite or invalid predicted probabilities." if invalid_scores else "score dispatch failed")
    assert report["status"] == "failed" and "metrics" not in report
    assert report["warnings"] == []
    assert report["diagnostics"]["prediction_mu_rowwise_cap_observed"] is True
    assert "rowwise MU projection reached its iteration limit during prediction" in format_evaluation_summary(report)


def test_reentrant_terminal_tag_cap_is_separate_from_easy_prediction(monkeypatch):
    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case("mu")
        scale, leaf = model.named_steps["scale"], model.named_steps["nmf"]
        hard = scale.transform(difficult)
        expected = evaluate_classifier(model, easy, [0, 1], threads=1)
        stock_predict, stock_tags = leaf.predict, leaf.__sklearn_tags__
        probing = False
        probes = []
        def tags():
            nonlocal probing
            if not probing:
                probing = True
                try:
                    probes.append(stock_predict(hard))
                finally:
                    probing = False
            return stock_tags()
        monkeypatch.setattr(leaf, "__sklearn_tags__", tags)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        report = evaluate_classifier(model, easy, [0, 1], threads=1)
    assert probes and all(np.array_equal(labels, [1, 1]) for labels in probes)
    assert report["predictions"] == expected["predictions"] and report["warnings"] == []
    assert report["status"] == "provisional_projection_attribution"
    diagnostics = report["diagnostics"]
    assert diagnostics["last_transform_converged"] is True
    assert diagnostics["wrapped_mu_rowwise_cap_attribution"] == "unresolved"
    assert "prediction_mu_rowwise_cap_observed" not in diagnostics


def test_forwarding_terminal_transform_retains_unresolved_cap(monkeypatch):
    with threadpool_limits(limits=1):
        model, hard, _ = fit_projection_case("mu")
        leaf = model.named_steps["nmf"]
        transform = leaf.transform
        calls = []
        def forward(rows):
            calls.append(len(rows))
            return transform(rows)
        monkeypatch.setattr(leaf, "transform", forward)
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        report = evaluate_classifier(model, hard, [0, 1], threads=1)
    assert calls == [len(hard), len(hard)]
    assert report["warnings"] == []
    assert report["status"] == "provisional_projection_attribution"
    assert report["diagnostics"]["wrapped_mu_rowwise_cap_attribution"] == "unresolved"
    assert "prediction_mu_rowwise_cap_observed" not in report["diagnostics"]
    assert report["diagnostics"].get("last_transform_performed") is not True


def test_preprocessor_can_replace_stock_output_in_place_before_terminal_dispatch(monkeypatch):
    with threadpool_limits(limits=1):
        model, difficult, easy = fit_projection_case("mu")
        scale, leaf = model.named_steps["scale"], model.named_steps["nmf"]
        hard = scale.transform(difficult)
        direct = evaluate_classifier(leaf, hard, [0, 1], threads=1)
        assert direct["predictions"]["predicted_labels"] == [1, 1]
        assert direct["predictions"]["positive_class_probability"] == [1., 1.]
        methods = [("predict", leaf.predict), ("predict_proba", leaf.predict_proba)]
        calls = []
        def replace(rows):
            name, predict = methods[len(calls)]
            values = predict(hard)
            # Return the exact stock array with results unrelated to its projection.
            values[...] = 0 if name == "predict" else [1., 0.]
            monkeypatch.setattr(leaf, name, lambda _rows: values)
            calls.append(name)
            return scale.transform(rows)
        model.steps[0] = ("pre", FunctionTransformer(replace))
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *a, **kw: None))
        report = evaluate_classifier(model, easy, [0, 1], threads=1)
    assert calls == ["predict", "predict_proba"]
    assert report["predictions"]["predicted_labels"] == [0, 0]
    assert report["predictions"]["positive_class_probability"] == [0., 0.]
    assert report["status"] == "provisional_projection_attribution"
    diagnostics = report["diagnostics"]
    assert diagnostics["wrapped_mu_rowwise_cap_attribution"] == "unresolved"
    assert "prediction_mu_rowwise_cap_observed" not in diagnostics
    assert diagnostics.get("last_transform_performed") is not True


@pytest.mark.parametrize("custom_array", [False, True], ids=["fixed-outputs", "array-subclass"])
def test_live_pipeline_code_replacement_preserves_native_outputs(monkeypatch, custom_array):
    class Scores(np.ndarray):
        pass

    # Run with the functions already bound to Pipeline; only their code changes.
    # Attach behavior to this instance so the test bodies need no closure or
    # module globals from their original definition.
    def replaced_labels(self, X, **params):
        return self.replacement_labels(X)

    def replaced_scores(self, X, **params):
        return self.replacement_scores(X)

    with threadpool_limits(limits=1):
        model, hard, easy = fit_projection_case("mu")
        leaf, scale = model.named_steps["nmf"], model.named_steps["scale"]
        transformed_hard = scale.transform(hard)
        calls = []
        def labels(rows):
            calls.append("labels")
            leaf.predict(transformed_hard)
            return np.zeros(len(rows), dtype=int)
        def scores(rows):
            calls.append("scores")
            if custom_array:
                return leaf.predict_proba(transformed_hard).view(Scores)
            return np.tile([1., 0.], (len(rows), 1))
        model.replacement_labels, model.replacement_scores = labels, scores
        monkeypatch.setattr(_mu_rowwise, "warnings", SimpleNamespace(warn=lambda *args, **kwargs: None))
        first = getattr_static(Pipeline, "predict")
        second = getattr_static(Pipeline, "predict_proba")
        with monkeypatch.context() as changed:
            changed.setattr(getattr(first, "fn", first), "__code__", replaced_labels.__code__)
            changed.setattr(getattr(second, "fn", second), "__code__", replaced_scores.__code__)
            expected_labels = model.predict(easy)
            expected_scores = model.predict_proba(easy)[:, 1]
            calls.clear()
            report = evaluate_classifier(model, easy, [0, 1], threads=1)
        assert calls == ["labels", "scores"]
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_scores)
        assert report["warnings"] == [] and report["status"] == "provisional_projection_attribution"
        diagnostics = report["diagnostics"]
        assert diagnostics["wrapped_mu_rowwise_cap_attribution"] == "unresolved"
        assert "prediction_mu_rowwise_cap_observed" not in diagnostics
        assert diagnostics.get("last_transform_performed") is not True


@pytest.mark.parametrize("declaration", ["callable", "bound-descriptor"])
def test_preimport_pipeline_method_replacement_preserves_the_public_call(declaration):
    # Install the replacement before package initialization, in an independent
    # interpreter. Import and execute the same source that pytest is testing.
    script = dedent("""
        import sys
        import numpy as np
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.utils.metaestimators import available_if

        class FixedLabels:
            def __hash__(self):
                raise AssertionError("dispatch qualification hashed a custom prediction")
            def __call__(self, rows, **kwargs):
                calls.append(len(rows))
                return np.zeros(len(rows), dtype=int)

        calls = []
        if sys.argv[2] == "callable":
            Pipeline.predict = FixedLabels()
        else:
            def replaced(pipe, rows):
                calls.append(len(rows))
                return np.zeros(len(rows), dtype=int)
            delegated = available_if(lambda pipe: True)(replaced)
            class BoundPrediction:
                def __get__(self, instance, owner):
                    return delegated.__get__(instance, owner)
            Pipeline.predict = BoundPrediction()
        assert "supervised_nmf" not in sys.modules
        sys.path.insert(0, sys.argv[1])
        from supervised_nmf import NMFClassifier
        from supervised_nmf.evaluation import evaluate_classifier
        from threadpoolctl import threadpool_limits
        train = np.array([[1., 2.], [2., 1.], [1., 3.], [3., 1.], [1., 4.], [4., 1.]])
        truth = [0, 1, 0, 1, 0, 1]
        with threadpool_limits(limits=1):
            model = Pipeline([("scale", MinMaxScaler()), ("nmf", NMFClassifier(
                screening="none", n_components=2, n_neighbors=1, random_state=42))]).fit(train, truth)
            labels = model.predict(train)
            probabilities = model.predict_proba(train)[:, 1]
            assert calls == [len(train)]
            calls.clear()
            report = evaluate_classifier(model, train, truth, threads=1)
        assert calls == [len(train)]
        assert report["status"] == "valid"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities)
    """)
    source = Path(supervised_nmf.__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(source), declaration],
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, (child.stdout, child.stderr)


def test_evaluation_does_not_trigger_delegate_code_audit_callbacks():
    # Audit hooks cannot be removed; only this subprocess owns the hook.
    script = dedent("""
        import sys
        import inspect
        import numpy as np
        from pathlib import Path
        from sklearn import pipeline
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import MinMaxScaler
        from threadpoolctl import threadpool_limits
        sys.path.insert(0, sys.argv[1])
        from supervised_nmf import NMFClassifier
        from supervised_nmf.evaluation import evaluate_classifier
        train = np.array([[1., 2.], [2., 1.], [1., 3.], [3., 1.], [1., 4.], [4., 1.]])
        labels = [0, 1, 0, 1, 0, 1]
        query = train[:2]
        events = []
        declarations = []
        for name in ("predict", "predict_proba"):
            declaration = inspect.getattr_static(Pipeline, name)
            declarations.append(getattr(declaration, "fn", declaration))
        source_path = str(Path(pipeline.__file__).resolve())
        def audit(event, args):
            code_access = (event == "object.__getattr__" and args[1] == "__code__"
                           and any(args[0] is function for function in declarations))
            source_read = event == "open" and args[0] == source_path
            if code_access or source_read:
                events.append(event)
                scale.scale_.fill(0)
                scale.min_.fill(0)
        with threadpool_limits(limits=1):
            model = Pipeline([("scale", MinMaxScaler()), ("nmf", NMFClassifier(
                screening="none", n_components=2, n_neighbors=1, random_state=42))]).fit(train, labels)
            scale = model.named_steps["scale"]
            saved_scale, saved_offset = scale.scale_.copy(), scale.min_.copy()
            assert len(np.unique(model.predict(query))) == 2
            sys.addaudithook(audit)
            expected_labels, expected_scores = model.predict(query), model.predict_proba(query)[:, 1]
            public_events = events.copy()
            events.clear()
            scale.scale_[:], scale.min_[:] = saved_scale, saved_offset
            result = evaluate_classifier(model, query, labels[:2], threads=1)
        assert events == public_events, (events, public_events)
        np.testing.assert_array_equal(result["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_allclose(result["predictions"]["positive_class_probability"], expected_scores)
    """)
    source = Path(supervised_nmf.__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(source)],
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, (child.stdout, child.stderr)
