"""Checked policy migration and consistency across candidate boundaries."""
from copy import deepcopy
import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import calibration_search, load_calibration_report, run_comparison
from supervised_nmf._knn_policy import check_decision_records
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid


X, y = np.tile(np.eye(2), (15, 1)), np.tile([0, 1], 15)


def make(**kw):
    kw.setdefault("knn_policy", "auto")
    return NMFClassifier(screening="none", random_state=13, **kw)


@pytest.mark.parametrize("head", ["knn", "logistic", "linear_svm"])
def test_clones_pickle_and_override(head):
    model = clone(make()).set_params(classifier=np.str_(head))
    assert model.knn_policy == "auto"
    model.fit(X, y)
    actual = "checked" if head == "knn" else "stock"
    assert model.knn_policy_ == actual
    pred = model.predict(X)
    model.set_params(knn_policy="stock")
    old = pickle.loads(pickle.dumps(model))
    assert old.knn_policy_ == actual
    np.testing.assert_array_equal(old.predict(X), pred)
    assert clone(old).fit(X, y).knn_policy_ == "stock"


@pytest.mark.parametrize("changes", [dict(knn_n_jobs=2), dict(knn_n_jobs=None),
                                     dict(weights=lambda x: np.ones_like(x))])
def test_no_implicit_fallback(changes):
    model = make(**changes)
    with pytest.raises(ValueError, match="stock"):
        model.fit(X, y)
    assert model.set_params(knn_policy="stock").fit(X, y).knn_policy_ == "stock"


@pytest.mark.parametrize("winner", ["knn", "logistic", "linear_svm"])
@pytest.mark.parametrize("serial", [False, True])
def test_mixed_winner_comparison(tmp_path, winner, serial):
    grid = {"classifier": [winner] + [x for x in ("logistic", "linear_svm", "knn") if x != winner]}

    def evaluate():
        return run_comparison({"case": (make(), grid)}, X, y, X, y, output_dir=tmp_path,
                              serial_final=serial)["models"]["case"]

    first = evaluate()
    assert first["selected_parameters"]["classifier"] == winner
    assert first["evaluation"]["status"] == "valid"
    assert ("knn_decision" in first["evaluation"]["diagnostics"]) == (winner == "knn")
    assert first["evaluation"]["ranking_score_type"] == (
        "decision_margin" if winner == "linear_svm" else "probability")
    assert evaluate() == first


@pytest.mark.parametrize("other", ["logistic", "linear_svm", "invalid"])
@pytest.mark.parametrize("refit", [False, True])
def test_mixed_identity_and_failed_heads(tmp_path, other, refit):
    path = tmp_path / "cv.json"
    grid = {"classifier": np.array(["knn", other])}

    def search(model):
        return calibration_search(model, grid, X, y, cv=2, checkpoint_path=path, refit=refit)

    result = search(make(classifier="logistic"))
    report = result.report
    assert report["identity"]["knn_decision"]["checked_indices"] == [0]
    for candidate in report["candidates"]:
        for row in candidate["folds"]:
            assert ("knn_decision" in row) == (candidate["index"] == 0)
    assert report["candidates"][1]["valid"] == (other != "invalid")
    if refit:
        check_decision_records(report)
    else:
        assert load_calibration_report(path) == report
    assert search(make(classifier="logistic")).report["candidates"] == report["candidates"]
    with pytest.raises(ValueError):
        search(make(classifier="logistic", knn_policy="stock"))
    broken = deepcopy(report)
    del broken["candidates"][0]["folds"][0]["knn_decision"]
    with pytest.raises(ValueError):
        check_decision_records(broken)


def test_mixed_policy_and_wrapper(tmp_path):
    with pytest.raises(ValueError, match="single"):
        calibration_search(make(), {"knn_policy": ["auto", "stock"]}, X, y, cv=2)
    nested = Pipeline([("head", make(classifier="logistic"))])
    with pytest.raises(ValueError, match="stock"):
        calibration_search(nested, {"head__classifier": ["knn"]}, X, y, cv=2,
                           checkpoint_path=tmp_path / "cv.json")
    assert not list(tmp_path.iterdir())
    assert calibration_search(nested, {}, X, y, cv=2).estimator[-1].classifier == "logistic"


@pytest.mark.parametrize("route", ["fit", "general", "shared", "rank", "comparison", "wrapped"])
def test_transition_advice(tmp_path, route):
    def exercise(model, name):
        grid = {"n_components": [2], "n_neighbors": [1, 3]}
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            if route == "fit":
                model.fit(X, y)
            elif route == "general":
                calibration_search(model, grid, X, y, cv=2)
            elif route == "wrapped":
                calibration_search(Pipeline([("head", model)]), {}, X, y, cv=2)
            elif route == "comparison":
                run_comparison({"a": (model, grid), "b": (clone(model), grid)},
                               X, y, X, y, output_dir=tmp_path / name)
            else:
                method = calibration_knn_grid if route == "shared" else calibration_rank_search
                method(model, grid, X, y, cv=2, checkpoint_dir=tmp_path / name)
        return sum("Implicit stock KNN" in str(w.message) for w in seen)

    assert exercise(make(knn_policy=None), "implicit") == 1
    assert exercise(make(knn_policy="stock"), "explicit") == 0
    if route in ("fit", "general", "wrapped"):
        assert exercise(make(knn_policy=None, classifier="logistic"), "inactive") == 0


def test_transition_pickle_preserves_implicit_policy():
    model = make(knn_policy=None)
    with pytest.warns(FutureWarning, match="Implicit stock KNN"):
        model.fit(X, y)
    old = pickle.loads(pickle.dumps(model))
    assert old.knn_policy is None and old.knn_policy_ == "stock"
    with pytest.warns(FutureWarning, match="Implicit stock KNN"):
        np.testing.assert_array_equal(clone(old).fit(X, y).predict(X), old.predict(X))



class UndeclaredHead(ClassifierMixin, BaseEstimator):
    def __init__(self, *, policy="auto", option="workers"):
        self.policy = policy
        self.option = option

    def fit(self, X, y):
        settings = dict(knn_n_jobs=2) if self.option == "workers" else dict(weights=np.ones_like)
        self.model_ = make(knn_policy=self.policy, **settings).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


@pytest.mark.parametrize("option", ["workers", "callable"])
def test_undeclared_checked_fit_cannot_become_fallback(option):
    from supervised_nmf._knn_policy import CheckedKNNError
    with pytest.raises(CheckedKNNError, match="Undeclared checked"):
        calibration_search(UndeclaredHead(option=option), {}, X, y, cv=2)
    with pytest.warns(FutureWarning, match="Implicit stock KNN"):
        result = calibration_search(UndeclaredHead(policy=None, option=option), {}, X, y, cv=2)
    assert not result.report["is_fallback"]
    legacy = calibration_search(UndeclaredHead(policy="stock", option=option), {}, X, y, cv=2)
    assert not legacy.report["is_fallback"]
    assert legacy.estimator.model_.knn_policy_ == "stock"


@pytest.mark.parametrize("bad", [np.array(["knn"]), np.array(["knn", "other"])])
@pytest.mark.parametrize("policy", ["stock", "auto"])
def test_invalid_classifier_arrays_remain_failed_candidates(tmp_path, bad, policy):
    path = tmp_path / "arrays.json"
    grid = {"classifier": ["knn", bad]}
    def search():
        return calibration_search(make(knn_policy=policy), grid, X, y, cv=2, refit=False,
                                  checkpoint_path=path).report
    report = search()
    assert report["candidates"][0]["valid"] and not report["candidates"][1]["valid"]
    assert load_calibration_report(path) == report
    assert search()["candidates"] == report["candidates"]


@pytest.mark.parametrize("policy", ["auto", "checked"])
def test_hidden_search_failure_cannot_turn_into_majority(policy):
    from sklearn.model_selection import GridSearchCV
    from supervised_nmf._knn_policy import CheckedKNNError
    wrapped = GridSearchCV(UndeclaredHead(policy=policy), {}, cv=2, n_jobs=1)
    with pytest.raises(CheckedKNNError):
        calibration_search(wrapped, {}, X, y, cv=2)


class HiddenFitTransformer(BaseEstimator):
    def __init__(self, *, policy="auto", response="catch", phase="fit"):
        self.policy = policy
        self.response = response
        self.phase = phase

    def _attempt(self, X):
        from supervised_nmf._knn_policy import CheckedKNNError
        try:
            make(knn_policy=self.policy).fit(X, np.arange(len(X)) % 2)
        except CheckedKNNError as exc:
            if self.response == "translate":
                raise ValueError("transformer rejected the fit") from exc

    def fit(self, X, y):
        self.calls_ = 0
        if self.phase == "fit":
            self._attempt(X)
        return self

    def transform(self, X):
        self.calls_ += 1
        if self.phase == "validation" and self.calls_ == 2:
            self._attempt(X)
        return X


@pytest.mark.parametrize("route", ["shared", "rank", "general"])
@pytest.mark.parametrize("policy", ["auto", None, "stock"])
@pytest.mark.parametrize("phase,response", [("fit", "catch"), ("fit", "translate"), ("validation", "catch")])
def test_hidden_pipeline_fit_never_commits(tmp_path, route, policy, phase, response):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from supervised_nmf._knn_policy import CheckedKNNError
    model = Pipeline([
        ("hidden", HiddenFitTransformer(policy=policy, phase=phase, response=response)),
        ("pca", PCA(random_state=11)),
        ("knn", KNeighborsClassifier(n_jobs=1)),
    ])
    grid = {"pca__n_components": [1], "knn__n_neighbors": [1]}

    def run():
        if route == "general":
            return calibration_search(model, grid, X, y, cv=2, refit=False).report
        method = calibration_knn_grid if route == "shared" else calibration_rank_search
        return method(model, grid, X, y, cv=2, checkpoint_dir=tmp_path)

    if policy in ("stock", None):
        assert run()["selected_parameters"]["knn__n_neighbors"] == 1
        return
    with pytest.raises(CheckedKNNError, match="Undeclared"):
        run()
    assert not list(tmp_path.rglob("folds/*.json"))


class RecursiveFit(ClassifierMixin, BaseEstimator):
    def __init__(self, *, policy="auto", stage="inner", response="catch"):
        self.policy = policy
        self.stage = stage
        self.response = response

    def _hidden_fit(self, rows, labels):
        from supervised_nmf._knn_policy import CheckedKNNError
        try:
            if self.stage == "setup":
                make(knn_policy=self.policy).fit(rows, labels)
            else:
                calibration_search(UndeclaredHead(policy=self.policy), {}, rows, labels,
                                   cv=2, refit=False)
        except CheckedKNNError as exc:
            if self.response == "translate":
                raise ValueError("inner calibration failed") from exc

    def set_params(self, **params):
        super().set_params(**params)
        if self.stage == "setup":
            self._hidden_fit(X, y)
        return self

    def fit(self, X, y):
        from sklearn.dummy import DummyClassifier
        if self.stage == "inner" or self.stage == "refit" and len(X) == 30:
            self._hidden_fit(X, y)
        self.model_ = DummyClassifier().fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


@pytest.mark.parametrize("stage,policy", [
    (stage, policy)
    for stage in ("inner", "refit", "setup")
    for policy in ("auto", "checked", None, "stock")
])
@pytest.mark.parametrize("response", ["catch", "translate"])
def test_recursive_rejected_fit_cannot_be_hidden(stage, policy, response, tmp_path):
    import json
    from supervised_nmf._knn_policy import CheckedKNNError
    path = tmp_path / "recursive.json"
    model = RecursiveFit(stage=stage, policy=policy)

    def run():
        return calibration_search(model, {"response": [response]}, X, y, cv=2,
                                  checkpoint_path=path)

    if policy in ("stock", None):
        assert not run().report["is_fallback"]
        return
    with pytest.raises(CheckedKNNError, match="Undeclared"):
        run()
    saved = json.loads(path.read_text(encoding="utf8"))
    assert len(saved["candidates"][0]["folds"]) == (2 if stage == "refit" else 0)
    assert not saved.get("is_fallback") and not saved.get("final_fit_attempts")
    # Independent operations start with a clean guard.
    assert make().fit(X, y).knn_policy_ == "checked"


class DiagnosticFit(RecursiveFit):
    def fit(self, X, y):
        self.rows_ = len(X)
        return super().fit(X, y)

    @property
    def fit_times_(self):
        from supervised_nmf._knn_policy import CheckedKNNError
        if self.rows_ == self.stage:
            try:
                make(knn_policy=self.policy).fit(X, y)
            except CheckedKNNError as exc:
                if self.response == "translate":
                    raise ValueError("estimator reporting failed") from exc
        return {}


@pytest.mark.parametrize("rows,clean", [(16, 0), (14, 1), (30, 2)])
@pytest.mark.parametrize("policy", ["auto", "stock"])
@pytest.mark.parametrize("response", ["catch", "translate"])
def test_no_replay_of_rejected_diagnostic_fit(tmp_path, rows, clean, policy, response):
    import json
    from supervised_nmf._knn_policy import CheckedKNNError
    first, last = np.arange(16), np.arange(16, 30)
    path = tmp_path / "diagnostics.json"
    model = DiagnosticFit(stage=rows, policy=policy, response=response)

    def run():
        return calibration_search(model, {}, X, y, folds=[(first, last), (last, first)],
                                  checkpoint_path=path, refit=rows == 30)

    if policy in ("stock", None):
        for _ in range(2):
            assert run().report["selected_parameters"] == {}
        return
    for _ in range(3):
        with pytest.raises(CheckedKNNError, match="Undeclared checked"):
            run()
        saved = json.loads(path.read_text(encoding="utf8"))
        assert len(saved["candidates"][0]["folds"]) == clean
        assert not saved.get("final_fit_attempts") and not saved.get("is_fallback")
