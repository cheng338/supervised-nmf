"""Public migration warnings and explicit checked eligibility."""
from contextvars import copy_context
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import calibration_search, evaluate_classifier, run_comparison
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid

X, y = np.tile(np.eye(2), (15, 1)), np.tile([0, 1], 15)
NOTICE = "Implicit stock KNN"


def model(**kwargs):
    return NMFClassifier(screening="none", random_state=13, **kwargs)


class Opaque(ClassifierMixin, BaseEstimator):
    def __init__(self, phase="fit"):
        self.phase = phase

    def fit(self, X, y):
        self.X_, self.y_ = X, y
        self.model_ = (model() if self.phase == "fit" else model(knn_policy="stock")).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        if self.phase == "predict":
            model().fit(self.X_, self.y_)
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


@pytest.mark.parametrize("operation", ["fit", "general", "rank", "shared", "comparison", "hidden", "serial"])
def test_migration_warning_identifies_call_site(tmp_path, operation):
    grid = {"n_components": [2], "n_neighbors": [1, 3]}
    calls = {
        "fit": lambda: model().fit(X, y),
        "general": lambda: calibration_search(model(), grid, X, y, cv=2),
        "rank": lambda: calibration_rank_search(model(), grid, X, y, cv=2, checkpoint_dir=tmp_path),
        "shared": lambda: calibration_knn_grid(model(), grid, X, y, cv=2, checkpoint_dir=tmp_path),
        "comparison": lambda: run_comparison({"m": (model(), {})}, X, y, X, y, output_dir=tmp_path),
        "hidden": lambda: run_comparison({"m": (Opaque(), {})}, X, y, X, y, output_dir=tmp_path),
        "serial": lambda: run_comparison({"m": (Opaque(), {})}, X, y, X, y, output_dir=tmp_path, serial_final=True),
    }
    call = calls[operation]
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always", FutureWarning)
        call()
    notice, = [w for w in heard if NOTICE in str(w.message)]
    assert notice.category is FutureWarning
    assert Path(notice.filename).resolve() == Path(__file__).resolve()
    assert notice.lineno == call.__code__.co_firstlineno


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("head, policy", [
    ("knn", "checked"), ("knn", np.str_("auto")), ("logistic", "auto"),
])
def test_pending_policy_requires_a_capable_reader(monkeypatch, fitted, head, policy):
    import copy
    import io
    import pickle

    import joblib
    from supervised_nmf import _knn_policy

    m = model(classifier=head, knn_policy="stock")
    if fitted:
        m.fit(X, y)
    m.set_params(knn_policy=policy)
    keys = set(vars(m))
    encoded = pickle.dumps(m)
    buffer = io.BytesIO()
    joblib.dump(m, buffer)
    assert set(vars(m)) == keys

    with monkeypatch.context() as patch:
        patch.delattr(_knn_policy, "_CheckedFit")
        with pytest.raises(AttributeError, match="_CheckedFit"):
            pickle.loads(encoded)
        with pytest.raises(AttributeError, match="_CheckedFit"):
            joblib.load(io.BytesIO(buffer.getvalue()))

    # Earlier readers know the fitted marker but not the new state wrapper.
    with monkeypatch.context() as patch:
        patch.delattr(_knn_policy, "_PendingKNNPolicy")
        restored = [pickle.loads(encoded), joblib.load(io.BytesIO(buffer.getvalue()))]
    for obj in [*restored, copy.copy(m), copy.deepcopy(m)]:
        assert set(vars(obj)) == keys
        assert obj.knn_policy == policy and type(obj.knn_policy) is type(policy)
        if fitted:
            assert obj.knn_policy_ == "stock"
            np.testing.assert_array_equal(obj.predict(X), m.predict(X))
        obj.set_params(classifier="knn")
        assert clone(obj).fit(X, y).knn_policy_ == "checked"
        assert obj.fit(X, y).knn_policy_ == "checked"
        obj.set_params(knn_policy="stock").fit(X, y)
        assert type(obj.__getstate__()) is dict


def test_migration_warning_for_mixed_grid(tmp_path):
    grid = {"classifier": ["knn", "logistic", "linear_svm"]}
    with pytest.warns(FutureWarning, match=NOTICE) as caught:
        result = calibration_search(model(), grid, X, y, cv=2)
    warning, = [str(w.message) for w in caught if NOTICE in str(w.message)]
    assert "knn_policy='auto'" in warning and "mixed" in warning
    assert "knn_policy='stock'" in warning and "inherited" in warning
    assert "knn_decision" not in result.report["identity"]
    path = tmp_path / "mixed.json"
    with pytest.raises(ValueError, match="knn_policy='auto'"):
        calibration_search(model(knn_policy="checked"), grid, X, y, cv=2, checkpoint_path=path)
    assert not path.exists()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", NOTICE, FutureWarning)
        result = calibration_search(model(knn_policy="auto"), grid, X, y, cv=2, checkpoint_path=path)
    assert result.report["identity"]["knn_decision"]["checked_indices"] == [0]
    assert all(candidate["valid"] for candidate in result.report["candidates"])


def test_migration_warning_without_frame_access(monkeypatch):
    from supervised_nmf import _knn_policy

    class Restricted:
        @staticmethod
        def _getframe(depth):
            raise PermissionError("Frame access denied")

    monkeypatch.setattr(_knn_policy, "sys", Restricted)
    with pytest.warns(FutureWarning, match=NOTICE):
        model().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(FutureWarning, match=NOTICE):
            model().fit(X, y)


def test_migration_warning_matches_callers_module_filter():
    import re

    with warnings.catch_warnings():
        warnings.filterwarnings("error", NOTICE, FutureWarning, module="^" + re.escape(__name__) + "$")
        with pytest.raises(FutureWarning, match=NOTICE):
            model().fit(X, y)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("phase", ["fit", "predict"])
@pytest.mark.parametrize("order", ["h", "vh", "hv"])
def test_opaque_stock_fit_independent_of_visible_sibling(tmp_path, serial, phase, order):
    models = {key: (Opaque(phase) if key == "h" else model(), {}) for key in order}
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        result = run_comparison(models, X, y, X, y, output_dir=tmp_path, serial_final=serial)
    assert sum(NOTICE in str(w.message) for w in heard) == 1
    record = result["models"]["h"]
    assert record["evaluation"]["status"] == "valid"
    assert NOTICE not in str(record)


@pytest.mark.parametrize("serial", [False, True])
def test_hidden_fit_respects_warning_as_error(tmp_path, serial):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(FutureWarning, match=NOTICE):
            run_comparison({"h": (Opaque("predict"), {})}, X, y, X, y,
                           output_dir=tmp_path, serial_final=serial)


def test_visible_warning_precedes_checkpoint_and_scope_reset(tmp_path):
    path = tmp_path / "cv.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(FutureWarning, match=NOTICE):
            calibration_search(model(), {}, X, y, cv=2, checkpoint_path=path)
        assert not path.exists()
        for policy in ("auto", "stock", "checked"):
            model(knn_policy=policy).fit(X, y)
    with pytest.warns(FutureWarning, match=NOTICE):
        assert clone(model()).fit(X, y).knn_policy_ == "stock"
    with pytest.raises(ValueError, match="knn_policy"):
        model(knn_policy="transition").fit(X, y)


@pytest.mark.parametrize("one", [np.int8(1), np.uint64(1), np.int64(1)])
def test_checked_worker_integer_in_grid_and_replay(tmp_path, one):
    m = model(knn_policy="checked", knn_n_jobs=one)
    assert m.fit(X, y).knn_n_jobs_ == 1
    grid = {"knn_n_jobs": [one], "n_neighbors": [1, 3]}
    path = tmp_path / "cv.json"
    for _ in range(2):
        run = calibration_search(m, grid, X, y, cv=2, checkpoint_path=path)
        assert run.estimator.knn_policy_ == "checked"
        assert run.estimator.knn_n_jobs_ == 1
    for method in (calibration_knn_grid, calibration_rank_search):
        for _ in range(2):
            report = method(m, {"n_neighbors": [1, 3], "n_components": [2]},
                            X, y, cv=2, checkpoint_dir=tmp_path / method.__name__)
            assert report["selected_parameters"]["n_neighbors"] == 1


@pytest.mark.parametrize("jobs", [True, np.bool_(True), np.timedelta64(1, "ns"), 1.0, None, -1, np.uint64(2)])
def test_serial_checked_workers_reject_lookalikes(jobs):
    with pytest.raises(ValueError, match="serial KNN|knn_n_jobs"):
        model(knn_policy="checked", knn_n_jobs=jobs).fit(X, y)

def test_checked_workers_use_declared_integer_storage():
    class MisleadingInt(int):
        def __int__(self):
            return 2

    m = model(knn_policy="checked", knn_n_jobs=MisleadingInt(1)).fit(X, y)
    assert type(m.classifier_.n_jobs) is int and m.classifier_.n_jobs == 1

@pytest.mark.parametrize("fitted,pending", [("checked", "stock"), ("stock", "checked")])
@pytest.mark.parametrize("scale", ["sd", "none"])
def test_direct_report_names_fitted_rule(fitted, pending, scale):
    m = model(knn_policy=fitted, knn_normalization=scale).fit(X, y)
    m.set_params(knn_policy=pending)
    diagnostics = evaluate_classifier(m, X, y)["diagnostics"]
    assert diagnostics["knn_policy"] == fitted
    assert ("knn_decision" in diagnostics) == (fitted == "checked")


class NestedPreflight(Opaque):
    def fit(self, X, y):
        try:
            inner = Pipeline([("head", model(knn_policy="checked"))])
            calibration_search(inner, {}, X, y, cv=2)
        except Exception as error:
            if self.phase == "propagate":
                raise
            if self.phase == "translate":
                raise ValueError("invalid nested policy") from error
        return super().fit(X, y)


@pytest.mark.parametrize("phase", ["propagate", "catch", "translate"])
def test_nested_checked_preflight_cannot_publish(tmp_path, phase):
    from supervised_nmf._knn_policy import CheckedKNNError
    import json

    path = tmp_path / "nested.json"
    with pytest.raises(CheckedKNNError, match="direct NMFClassifier"):
        calibration_search(NestedPreflight(phase), {}, X, y, cv=2, checkpoint_path=path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf8"))
        assert not saved["candidates"][0]["folds"]
        assert not saved.get("is_fallback")

class NestedEvaluation(Opaque):
    def fit(self, X, y):
        self.wrapped_ = Pipeline([("head", model(knn_policy="checked").fit(X, y))])
        return super().fit(X, y)

    def predict(self, X):
        try:
            evaluate_classifier(self.wrapped_, self.X_, self.y_)
        except Exception as error:
            if self.phase == "propagate":
                raise
            if self.phase == "translate":
                raise ValueError("invalid nested policy") from error
        return super().predict(X)


@pytest.mark.parametrize("phase", ["propagate", "catch", "translate"])
def test_nested_checked_evaluation_cannot_publish(phase):
    from supervised_nmf._knn_policy import CheckedKNNError

    outer = NestedEvaluation(phase).fit(X, y)
    with pytest.raises(CheckedKNNError, match="fitted checked"):
        evaluate_classifier(outer, X, y)
    assert evaluate_classifier(outer.model_, X, y)["status"] == "valid"

class CopiedFit(Opaque):
    def fit(self, X, y):
        return copy_context().run(super().fit, X, y)


def test_implicit_warning_survives_copied_fit_context():
    with pytest.warns(FutureWarning, match=NOTICE) as caught:
        calibration_search(CopiedFit(), {}, X, y, cv=2)
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(FutureWarning, match=NOTICE):
            calibration_search(CopiedFit(), {}, X, y, cv=2)


@pytest.mark.parametrize("columns", [[], [0, 1]])
@pytest.mark.parametrize("jobs", [1, 2])
def test_callable_selector_warns_only_for_used_knn(columns, jobs):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression

    transformer = ColumnTransformer([("nmf", model(), lambda X: columns),
                                     ("keep", "passthrough", [0, 1])], n_jobs=jobs)
    pipe = Pipeline([("feature", transformer), ("head", LogisticRegression())])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibration_search(pipe, {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    assert sum(NOTICE in str(w.message) for w in caught) == int(bool(columns))
    if columns:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=NOTICE, category=FutureWarning)
            with pytest.raises(FutureWarning, match=NOTICE):
                calibration_search(pipe, {}, X, y, cv=2)


class NestedSettings(Opaque):
    def predict(self, X):
        try:
            if self.phase == "direct":
                evaluate_classifier(self.checked_, self.X_, self.y_)
            else:
                unsupported = model(knn_policy="checked", knn_n_jobs=2)
                calibration_search(unsupported, {}, self.X_, self.y_, cv=2)
        except Exception as error:
            if self.phase == "propagate":
                raise
            if self.phase == "translate":
                raise ValueError("unsupported nested settings") from error
        return super().predict(X)


@pytest.mark.parametrize("phase", ["propagate", "catch", "translate"])
def test_hidden_direct_checked_request_cannot_publish(phase):
    from supervised_nmf._knn_policy import CheckedKNNError

    with pytest.raises(CheckedKNNError, match="Undeclared checked"):
        evaluate_classifier(NestedSettings(phase).fit(X, y), X, y)

def test_direct_nested_evaluation_cannot_override_opaque_parent():
    from supervised_nmf._knn_policy import CheckedKNNError

    outer = NestedSettings("direct").fit(X, y)
    outer.checked_ = model(knn_policy="checked").fit(X, y)
    with pytest.raises(CheckedKNNError, match="fitted checked"):
        evaluate_classifier(outer, X, y)


def test_unfitted_imputation_template_does_not_emit_migration_warning():
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.linear_model import LogisticRegression

    imputer = IterativeImputer(estimator=model(), skip_complete=True)
    pipe = Pipeline([("impute", imputer), ("head", LogisticRegression())])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=NOTICE, category=FutureWarning)
        result = calibration_search(pipe, {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    assert not result.estimator["impute"].imputation_sequence_


@pytest.mark.parametrize("chosen", ["knn", "logistic"])
def test_randomized_search_only_warns_for_drawn_heads(chosen):
    from sklearn.model_selection import ParameterSampler, RandomizedSearchCV

    grid = {"classifier": ["knn", "logistic"]}
    seed = next(seed for seed in range(100) if
                next(iter(ParameterSampler(grid, n_iter=1, random_state=seed)))["classifier"] == chosen)
    search = RandomizedSearchCV(model(), grid, n_iter=1, random_state=seed, cv=2, n_jobs=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibration_search(search, {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    assert result.estimator.best_params_["classifier"] == chosen
    assert sum(NOTICE in str(w.message) for w in caught) == int(chosen == "knn")


@pytest.mark.parametrize("wrapper", ["vote", "grid"])
def test_migration_warning_precedes_parallel_fit(tmp_path, wrapper):
    from sklearn.ensemble import VotingClassifier
    from sklearn.model_selection import GridSearchCV

    if wrapper == "vote":
        outer = VotingClassifier([("a", model()), ("b", model(knn_policy="stock"))], n_jobs=2)
    else:
        outer = GridSearchCV(model(), {"n_neighbors": [1, 3]}, cv=2, n_jobs=2)
    path = tmp_path / "cv.json"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=NOTICE, category=FutureWarning)
        with pytest.raises(FutureWarning, match=NOTICE):
            calibration_search(outer, {}, X, y, cv=2, checkpoint_path=path)
    assert not path.exists()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibration_search(outer, {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    assert sum(NOTICE in str(w.message) for w in caught) == 1


class HiddenTeacher(Opaque):
    def fit(self, X, y):
        if (self.phase == "refit") == (len(y) == 30):
            try:
                if self.phase == "nested":
                    evaluate_classifier(self.teacher, X, y)
                else:
                    self.teacher.predict(X)
            except RuntimeError:
                pass
        return super().fit(X, y)


@pytest.mark.parametrize("phase", ["train", "nested", "refit"])
def test_opaque_training_cannot_hide_checked_prediction(tmp_path, monkeypatch, phase):
    import json
    from supervised_nmf._knn_policy import CheckedKNNError

    monkeypatch.setattr(HiddenTeacher, "teacher", model(knn_policy="checked").fit(X, y), raising=False)
    path = tmp_path / "checked.json"
    for _ in range(2):
        with pytest.raises(CheckedKNNError, match="fitted checked"):
            calibration_search(HiddenTeacher(phase), {}, X, y, cv=2, checkpoint_path=path)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            assert len(saved["candidates"][0]["folds"]) == (2 if phase == "refit" else 0)
            assert not saved["final_fit_attempts"]
            assert not saved.get("is_fallback")


class HiddenGetter(Opaque):
    @property
    def positive_label_(self):
        if hasattr(self, "metadata_read_"):
            return 1
        self.metadata_read_ = True
        try:
            model(knn_policy="checked").fit(self.X_, self.y_)
        except RuntimeError:
            pass
        return 1


def test_opaque_metadata_cannot_hide_checked_fit():
    from supervised_nmf._knn_policy import CheckedKNNError

    with pytest.raises(CheckedKNNError, match="Undeclared"):
        evaluate_classifier(HiddenGetter("stock").fit(X, y), X, y)


@pytest.mark.parametrize("n_iter", [1, 2])
def test_parallel_search_warns_for_drawn_losing_knn_only(n_iter):
    from sklearn.model_selection import ParameterSampler, RandomizedSearchCV

    grid = {"classifier": ["logistic", "knn"]}
    seed = next(i for i in range(20) if
                next(iter(ParameterSampler(grid, n_iter=1, random_state=i)))["classifier"] == "logistic")
    search = RandomizedSearchCV(model(), grid, n_iter=n_iter, random_state=seed, cv=2, n_jobs=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibration_search(Pipeline([("search", search)]), {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    assert result.estimator.named_steps["search"].best_params_["classifier"] == "logistic"
    assert sum(NOTICE in str(w.message) for w in caught) == int(n_iter == 2)
    if n_iter == 2:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=NOTICE, category=FutureWarning)
            with pytest.raises(FutureWarning, match=NOTICE):
                calibration_search(search, {}, X, y, cv=2)


class SwitchedPipeline(Pipeline):
    def fit(self, X, y=None, **params):
        result = super().fit(X, y, **params)
        if len(y) == 30:
            self.steps[-1] = ("head", self.teacher)
        return result


@pytest.mark.parametrize("frozen", [False, True])
def test_full_refit_cannot_publish_substituted_checked_child(tmp_path, monkeypatch, frozen):
    import json
    from supervised_nmf._knn_policy import CheckedKNNError

    from sklearn.frozen import FrozenEstimator

    teacher = model(knn_policy="checked").fit(X, y)
    monkeypatch.setattr(SwitchedPipeline, "teacher", FrozenEstimator(teacher) if frozen else teacher, raising=False)
    path = tmp_path / "replaced.json"
    outer = SwitchedPipeline([("head", model(knn_policy="stock"))])
    with pytest.raises(CheckedKNNError, match="checked"):
        calibration_search(outer, {}, X, y, cv=2, checkpoint_path=path)
    report = json.loads(path.read_bytes())
    assert len(report["candidates"][0]["folds"]) == 2
    assert not report["final_fit_attempts"]
    assert not report.get("is_fallback")
