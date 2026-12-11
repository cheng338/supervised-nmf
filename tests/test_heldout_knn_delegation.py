"""Public sklearn search and nested pipeline calls with a fitted Python distance."""

import os
import warnings

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler, _data
from sklearn.utils.parallel import Parallel, delayed

from supervised_nmf import FeatureSPA
from supervised_nmf.evaluation import evaluate_classifier, format_evaluation_summary


FIELD = "knn_worker_warning_coverage"
ATTRIBUTION = "knn_worker_warning_attribution"
UNKNOWN_MESSAGE = ("The active process backend recorded work during prediction. "
                   "Whether it ran the stored KNN distance is unknown.")


def _distance_calls(tree):
    return tree.__getstate__()[10]


def _reset_distance_calls(tree):
    # Preserve the fitted tree and metric while resetting the distance witness.
    state = tree.__getstate__()
    tree.__setstate__((*state[:10], 0, *state[11:]))


class WorkerDistance:
    def __init__(self, directory):
        self.directory = directory

    def __call__(self, left, right):
        if (self.directory / "armed").is_file():
            marker = self.directory / f"distance-{os.getpid()}"
            try:
                marker.touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                warnings.warn("warning from the delegated distance", ConvergenceWarning)
        return np.linalg.norm(left - right)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(730)
    y = np.arange(42) % 2
    X = rng.uniform(.1, .4, (len(y), 4))
    X[:, 0] += y
    X[:, 1] += 1 - y
    return X[:32], y[:32], X[32:], y[32:]


def _knn(directory):
    return KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1, metric=WorkerDistance(directory))


@pytest.mark.parametrize("route", ["grid", "random-pipeline", "nested-pipeline"])
def test_stock_delegation_reports_heldout_worker_distance(inputs, tmp_path, route):
    train, labels, query, truth = inputs
    knn = _knn(tmp_path)
    inner = Pipeline([("spa", FeatureSPA(n_components=2, projection_workers=1)), ("knn", knn)])
    if route == "grid":
        model = GridSearchCV(knn, {"n_neighbors": [3]}, cv=2, n_jobs=1).fit(train, labels)
        head = model.best_estimator_
    elif route == "random-pipeline":
        model = RandomizedSearchCV(inner, {"knn__n_neighbors": [3]}, n_iter=1, cv=2,
                                   random_state=4, n_jobs=1).fit(train, labels)
        head = model.best_estimator_.named_steps["knn"]
    else:
        model = Pipeline([("scale", MinMaxScaler(clip=True)), ("inner", inner)]).fit(train, labels)
        head = knn
    serial = evaluate_classifier(model, query, truth)
    assert serial["status"] == "valid" and FIELD not in serial["diagnostics"]
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        observed = evaluate_classifier(model, query, truth)
    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert observed["status"] == "provisional_worker_warning_coverage"
    assert observed["diagnostics"][FIELD] == "potentially_incomplete"
    assert observed["warnings"] == []
    assert observed["predictions"] == serial["predictions"]
    assert observed["metrics"] == serial["metrics"]
    assert observed["prediction_operation"] == serial["prediction_operation"]
    assert "KNN distance callback" in format_evaluation_summary(observed)


@pytest.mark.parametrize("bypass", ["inner-override", "prefix-replacement", "fittedness-replacement"])
def test_bypassed_stored_knn_does_not_qualify(inputs, tmp_path, monkeypatch, bypass):
    train, labels, query, truth = inputs
    knn = _knn(tmp_path).fit(train, labels)
    knn.n_jobs = 2
    inner = Pipeline([("knn", knn)])
    dummy = DummyClassifier(strategy="prior").fit(train, labels)
    calls = []
    if bypass == "inner-override":
        model = Pipeline([("inner", inner)])

        def labels_only(X):
            calls.append("predict")
            return dummy.predict(X)

        def scores_only(X):
            calls.append("predict_proba")
            return dummy.predict_proba(X)

        monkeypatch.setattr(inner, "predict", labels_only)
        monkeypatch.setattr(inner, "predict_proba", scores_only)
    elif bypass == "prefix-replacement":
        def replace(X):
            calls.append("transform")
            model.steps[-1] = ("head", dummy)
            return X

        model = Pipeline([("prefix", FunctionTransformer(replace)), ("head", inner)])
    else:
        model = Pipeline([("inner", inner)])

        def replace_on_fittedness():
            calls.append("fittedness")
            inner.steps[-1] = ("head", dummy)
            return True

        monkeypatch.setattr(knn, "__sklearn_is_fitted__", replace_on_fittedness, raising=False)
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(model, query, truth)
    expected = {"inner-override": ["predict", "predict_proba"], "prefix-replacement": ["transform", "transform"],
                "fittedness-replacement": ["fittedness"]}
    assert calls == expected[bypass]
    assert not list(tmp_path.glob("distance-*"))
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    assert "KNN distance callback" not in format_evaluation_summary(report)


@pytest.mark.parametrize("transformers", [
    [Normalizer()], [Binarizer(threshold=np.float32(.7))],
    [Normalizer(norm=np.str_("l1"), copy=False), Binarizer(threshold=.4, copy=False)],
], ids=["normalizer", "binarizer", "both"])
def test_numeric_preprocessing_in_search_reaches_worker_knn(inputs, tmp_path, transformers):
    train, labels, query, truth = inputs
    steps = [(f"pre{i}", step) for i, step in enumerate(transformers)]
    search = GridSearchCV(Pipeline([*steps, ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1).fit(train, labels)
    serial = evaluate_classifier(search, query, truth)
    head = search.best_estimator_.steps[-1][1]
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert serial["status"] == "valid" and FIELD not in serial["diagnostics"]
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"][FIELD] == "potentially_incomplete"
    assert report["warnings"] == []
    for name in ("predictions", "metrics", "prediction_operation"):
        assert report[name] == serial[name]


class RestoringDummy(DummyClassifier):
    def predict(self, X):
        try:
            return super().predict(X)
        finally:
            self.pipeline.steps[-1] = ("head", self.original)

    def predict_proba(self, X):
        try:
            return super().predict_proba(X)
        finally:
            self.pipeline.steps[-1] = ("head", self.original)


@pytest.mark.parametrize("hook", [
    "norm-subclass", "threshold-subclass", "copy-truth", "instance-transform", "class-transform", "template-tags",
])
def test_numeric_preprocessing_can_bypass_and_restore_the_fitted_knn(inputs, tmp_path, monkeypatch, hook):
    train, labels, query, truth = inputs
    template = Binarizer(threshold=.7) if hook == "threshold-subclass" else Normalizer()
    search = GridSearchCV(Pipeline([("pre", template), ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1).fit(train, labels)
    pipeline = search.best_estimator_
    pre, head = pipeline.named_steps["pre"], pipeline.named_steps["head"]
    head.n_jobs = 2
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = pipeline, head
    calls = []

    def replace():
        calls.append(hook)
        pipeline.steps[-1] = ("head", dummy)

    if hook == "norm-subclass":
        class Norm(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                replace()
                return str.__eq__(self, other)

        pre.norm = Norm("l2")
    elif hook == "threshold-subclass":
        class Threshold(float):
            def __array_ufunc__(self, ufunc, method, *args, **kwargs):
                replace()
                args = tuple(float(value) if value is self else value for value in args)
                return getattr(ufunc, method)(*args, **kwargs)

        pre.threshold = Threshold(.7)
    elif hook == "copy-truth":
        class Copy:
            def __bool__(self):
                replace()
                return True

        pre.copy = Copy()
    elif hook == "template-tags":
        original_tags = template.__sklearn_tags__

        def tags():
            replace()
            return original_tags()

        monkeypatch.setattr(template, "__sklearn_tags__", tags)
    elif hook == "instance-transform":
        original = pre.transform

        def transform(X):
            replace()
            return original(X)

        monkeypatch.setattr(pre, "transform", transform)
    else:
        original = type(pre).transform

        def transform(self, X):
            replace()
            return original(self, X)

        monkeypatch.setattr(type(pre), "transform", transform)

    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    assert calls and not list(tmp_path.glob("distance-*"))
    assert report["predictions"]["predicted_labels"] == [int(labels.mean() > .5)] * len(query)
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]


@pytest.mark.parametrize("order", ["before", "after", "template_only"])
@pytest.mark.parametrize("bypass", [True, False], ids=["bypass", "reached"])
def test_new_numeric_delegation_checks_entire_stored_path(inputs, tmp_path, order, bypass):
    train, labels, query, truth = inputs
    prep = [("normalize", Normalizer()), ("scale", StandardScaler())]
    if order == "before":
        prep.reverse()
    search = GridSearchCV(Pipeline([*prep, ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1).fit(train, labels)
    pipeline = search.best_estimator_
    if order == "template_only":
        pipeline.steps = pipeline.steps[1:]
    head = pipeline.named_steps["head"]
    head.n_jobs = 2
    calls = []
    if bypass:
        dummy = RestoringDummy(strategy="prior").fit(train, labels)
        dummy.pipeline, dummy.original = pipeline, head

        class SwitchHead:
            def __bool__(self):
                calls.append("with_std")
                pipeline.steps[-1] = ("head", dummy)
                return True

        pipeline.named_steps["scale"].with_std = SwitchHead()
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert bool(calls) == bypass and (os.getpid() not in pids) and bool(pids) != bypass
    assert pipeline.steps[-1][1] is head
    if bypass:
        assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    else:
        assert report["status"] == "provisional_worker_warning_coverage"
        assert report["diagnostics"][FIELD] == "potentially_incomplete"


@pytest.mark.parametrize("helper", ["normalize", "binarize", "row_norms", "check_array", "device-body"])
@pytest.mark.parametrize("route", ["reached", "bypass", "unrelated", "empty"])
def test_rebound_preprocessing_helper_preserves_unverified_attribution(inputs, tmp_path, monkeypatch, helper, route):
    train, labels, query, truth = inputs
    if helper == "device-body":
        step = MinMaxScaler()
    else:
        step = Normalizer() if helper in ("normalize", "row_norms") else Binarizer(threshold=.7)
    search = GridSearchCV(Pipeline([("pre", step), ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    expected = evaluate_classifier(search if route == "reached" else DummyClassifier().fit(train, labels),
                                   query, truth)
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    if helper == "device-body":
        import sys
        from types import FunctionType
        device = getattr(_data, "array_device", None) or _data.device
        actual_helper = FunctionType(device.__code__, device.__globals__, device.__name__,
                                    device.__defaults__, device.__closure__)
        actual_helper.__kwdefaults__ = device.__kwdefaults__
    else:
        actual_helper = getattr(_data, helper)
    calls = []
    unrelated_pids = []

    def rebound(*args, **kwargs):
        if helper == "device-body" and sys._getframe(2).f_code.co_qualname != "MinMaxScaler.transform":
            return actual_helper(*args, **kwargs)
        calls.append(helper)
        transformed = actual_helper(*args, **kwargs)
        if route == "unrelated":
            unrelated_pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
        if route == "empty":
            Parallel(n_jobs=2)([])
        if route != "reached":
            winner.steps[-1] = ("head", dummy)
        return transformed

    if helper == "device-body":
        def dispatch(*args, **kwargs):
            return _device_callback(*args, **kwargs)
        monkeypatch.setitem(device.__globals__, "_device_callback", rebound)
        monkeypatch.setattr(device, "__code__", dispatch.__code__)
    else:
        monkeypatch.setattr(_data, helper, rebound)
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        if route == "empty":
            assert os.getpid() not in Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2))
        report = evaluate_classifier(search, query, truth)
    pids = {int(marker.name.split("-")[1]) for marker in tmp_path.glob("distance-*")}
    assert calls == [helper, helper] and winner.steps[-1][1] is head
    assert bool(pids) == (route == "reached") and os.getpid() not in pids
    assert bool(unrelated_pids) == (route == "unrelated") and os.getpid() not in unrelated_pids
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    note = route in ("reached", "unrelated")
    assert report["diagnostics"].get(ATTRIBUTION) == ("unverified" if note else None)
    assert (UNKNOWN_MESSAGE in format_evaluation_summary(report)) == note
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    for key in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256"):
        assert report[key] == expected[key]


def test_worker_knn_after_normalizer_and_feature_spa_has_unverified_attribution(inputs, tmp_path):
    train, labels, query, truth = inputs
    pipeline = Pipeline([("normalize", Normalizer()), ("spa", FeatureSPA(n_components=2, projection_workers=1)),
                         ("head", _knn(tmp_path))])
    search = GridSearchCV(pipeline, {}, cv=2, n_jobs=1).fit(train, labels)
    expected = evaluate_classifier(search, query, truth)
    search.best_estimator_.named_steps["head"].n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(marker.name.split("-")[1]) for marker in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    assert report["diagnostics"][ATTRIBUTION] == "unverified"
    for key in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256", "prediction_operation"):
        assert report[key] == expected[key]


@pytest.mark.parametrize("hook", [None, "with_std", "copy"])
def test_standalone_scaler_distinguishes_ordinary_state_from_process_submitting_hooks(inputs, tmp_path, hook):
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("scale", StandardScaler()), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    expected = evaluate_classifier(search if hook is None else DummyClassifier().fit(train, labels), query, truth)
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    unrelated_pids = []

    class SubmitAndBypass:
        def __bool__(self):
            unrelated_pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
            winner.steps[-1] = ("head", dummy)
            return True

    if hook is not None:
        setattr(winner.named_steps["scale"], hook, SubmitAndBypass())
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(marker.name.split("-")[1]) for marker in tmp_path.glob("distance-*")}
    assert bool(pids) == (hook is None) and os.getpid() not in pids
    assert bool(unrelated_pids) == (hook is not None) and os.getpid() not in unrelated_pids
    assert report["diagnostics"].get(FIELD) == ("potentially_incomplete" if hook is None else None)
    assert report["diagnostics"].get(ATTRIBUTION) == (None if hook is None else "unverified")
    assert report["status"] == ("provisional_worker_warning_coverage" if hook is None else "valid")
    assert winner.steps[-1][1] is head
    for key in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256"):
        assert report[key] == expected[key]


@pytest.mark.parametrize("outcome", ["warning", "failure", "then-positive", "inline", "native", "template-only"])
def test_unverified_dispatch_preserves_status_and_requires_a_plausible_fitted_tree(inputs, tmp_path, outcome):
    train, labels, query, truth = inputs
    template = _knn(tmp_path)
    if outcome == "native":
        template.metric = "euclidean"
    search = GridSearchCV(Pipeline([("pre", Normalizer()), ("head", template)]), {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    head.n_jobs = 1 if outcome == "inline" else 2
    if outcome == "template-only":
        winner.steps[-1] = ("head", DummyClassifier().fit(train, labels))
    step = winner.named_steps["pre"]
    normalize = step.transform
    calls, auxiliary_pids = [], []

    def transform(X):
        calls.append("transform")
        auxiliary_pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
        if outcome == "failure":
            raise ValueError("failed during held-out preprocessing")
        if outcome == "warning" and len(calls) == 1:
            warnings.warn("held-out parent witness", ConvergenceWarning)
        if outcome == "then-positive":
            del step.transform  # The second public operation uses the stock delegate.
        return normalize(X)

    step.transform = transform
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    assert calls and auxiliary_pids and os.getpid() not in auxiliary_pids
    diagnostics = report["diagnostics"]
    assert diagnostics.get(ATTRIBUTION) == ("unverified" if outcome in ("warning", "failure") else None)
    assert diagnostics.get(FIELD) == ("potentially_incomplete" if outcome == "then-positive" else None)
    if outcome == "failure":
        assert report["status"] == "failed" and report["error"] == "failed during held-out preprocessing"
    elif outcome == "warning":
        assert report["status"] == "provisional_nonconvergence"
        assert report["warnings"] == [{"category": "ConvergenceWarning", "message": "held-out parent witness"}]
    elif outcome == "inline":
        assert report["status"] == "provisional_nonconvergence"
        assert {path.name for path in tmp_path.glob("distance-*")} == {f"distance-{os.getpid()}"}
    else:
        assert report["status"] == ("provisional_worker_warning_coverage" if outcome == "then-positive" else "valid")


@pytest.mark.parametrize("prefix", [None, Normalizer(), Binarizer(), StandardScaler()],
                         ids=["bare", "normalizer", "binarizer", "standard-scaler"])
def test_search_vote_can_clear_the_last_dispatch_after_a_worker_query(inputs, tmp_path, prefix):
    train, labels, query, truth = inputs
    knn = _knn(tmp_path)
    estimator = knn if prefix is None else Pipeline([("pre", prefix), ("head", knn)])
    search = GridSearchCV(estimator, {}, cv=2, n_jobs=1).fit(train, labels)
    head = search.best_estimator_ if prefix is None else search.best_estimator_.named_steps["head"]
    expected = evaluate_classifier(search, query, truth)
    vote_calls = []

    def vote(distances):
        parallel = Parallel(n_jobs=2)
        parallel([])
        vote_calls.append((os.getpid(), parallel.n_dispatched_tasks))
        return np.ones_like(distances)

    head.weights = vote
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(marker.name.split("-")[1]) for marker in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert vote_calls == [(os.getpid(), 0), (os.getpid(), 0)]
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete" and ATTRIBUTION not in report["diagnostics"]
    for key in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256", "prediction_operation"):
        assert report[key] == expected[key]


@pytest.mark.parametrize("dispatch", [False, True], ids=["bypass", "unrelated-work"])
def test_scaler_feature_count_callback_can_bypass_and_restore_the_knn(inputs, tmp_path, dispatch):
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("scale", StandardScaler()), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    expected = evaluate_classifier(DummyClassifier(strategy="prior").fit(train, labels), query, truth)
    calls, unrelated = [], []

    class Width(int):
        def __ne__(self, other):
            calls.append(other)
            if dispatch:
                unrelated.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
            winner.steps[-1] = ("head", dummy)
            return int.__ne__(self, other)

    winner.named_steps["scale"].n_features_in_ = Width(query.shape[1])
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    assert calls == [query.shape[1], query.shape[1]] and winner.steps[-1][1] is head
    assert bool(unrelated) == dispatch and os.getpid() not in unrelated
    assert not list(tmp_path.glob("distance-*"))
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    assert report["diagnostics"].get(ATTRIBUTION) == ("unverified" if dispatch else None)
    for key in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256"):
        assert report[key] == expected[key]


def test_unrecognized_parallel_owner_is_inspected_without_metaclass_comparison(inputs, tmp_path):
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("pre", Normalizer()), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    comparisons = []

    class Meta(type):
        def __eq__(cls, other):
            comparisons.append(other)
            raise AssertionError("inspecting a backend record called the application")

    class Record(metaclass=Meta):
        pass

    def bypass(X):
        winner.steps[-1] = ("head", dummy)
        backend.parallel = Record()
        return X

    winner.named_steps["pre"].transform = bypass
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        report = evaluate_classifier(search, query, truth)
    assert comparisons == [] and not list(tmp_path.glob("distance-*"))
    assert winner.steps[-1][1] is head and report["status"] == "valid"
    assert FIELD not in report["diagnostics"] and ATTRIBUTION not in report["diagnostics"]


@pytest.mark.parametrize("route", [
    "passthrough", "identity", "minmax", "pca", "imputer", "screen", "spa",
    "named-head", "named-minmax", "dated-minmax", "imputer-indicator", "imputer-callable",
    "screen-string-labels", "spa-numpy-width", "spa-small-two-workers", "named-units", "pandas-output",
    "pandas-global-output", "grouped-index", "categorical-index",
])
def test_stock_search_preserves_worker_coverage_when_vote_erases_query_record(inputs, tmp_path, route):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from supervised_nmf import BinaryScreening

    train, labels, query, truth = inputs
    if route in ("named-head", "named-minmax", "dated-minmax", "named-units", "pandas-output", "pandas-global-output",
                 "grouped-index", "categorical-index"):
        pd = pytest.importorskip("pandas")
        columns = [f"feature_{i}" for i in range(train.shape[1])]
        train, query = pd.DataFrame(train, columns=columns), pd.DataFrame(query, columns=columns)
        if route == "dated-minmax":
            train.index = pd.date_range("2020-01-01", periods=len(train), freq="D")
            query.index = pd.date_range("2021-01-01", periods=len(query), freq="D")
        if route == "named-units":
            query.attrs["units"] = "mg"
        if route == "grouped-index":
            query.index = pd.MultiIndex.from_arrays([np.arange(len(query)) // 2, np.arange(len(query)) % 2],
                                                    names=["subject", "visit"])
        if route == "categorical-index":
            query.index = pd.CategoricalIndex(["a", "b"] * (len(query) // 2), name="group")
    if route in ("imputer-indicator", "imputer-callable"):
        train = train.copy()
        train[::4, 2] = np.nan
    if route == "screen-string-labels":
        levels = np.array(["control", "treated"], dtype=object)
        labels, truth = levels[labels], levels[truth]
    knn = _knn(tmp_path)
    if route == "named-head":
        template = knn
    else:
        prefixes = {
            "passthrough": "passthrough", "identity": FunctionTransformer(),
            "minmax": MinMaxScaler(clip=True), "named-minmax": MinMaxScaler(), "dated-minmax": MinMaxScaler(),
            "named-units": MinMaxScaler(), "pandas-global-output": StandardScaler(),
            "grouped-index": MinMaxScaler(), "categorical-index": MinMaxScaler(),
            "pca": PCA(n_components=2, svd_solver="full"), "imputer": SimpleImputer(),
            "imputer-indicator": SimpleImputer(strategy="median", add_indicator=True),
            "imputer-callable": SimpleImputer(strategy=np.median),
            "screen": BinaryScreening(score_threshold=0),
            "screen-string-labels": BinaryScreening(score_threshold=0),
            "spa": FeatureSPA(n_components=2, projection_workers=1),
            "spa-numpy-width": FeatureSPA(n_components=2, projection_workers=np.int64(1)),
            "spa-small-two-workers": FeatureSPA(n_components=2, projection_workers=2),
        }
        if route == "pandas-output":
            prefixes[route] = StandardScaler().set_output(transform="pandas")
        template = Pipeline([("pre", prefixes[route]), ("head", knn)])
    from sklearn import config_context
    from contextlib import nullcontext

    def output_context():
        return config_context(transform_output="pandas") if route == "pandas-global-output" else nullcontext()

    with output_context():
        search = GridSearchCV(template, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    head = winner if route == "named-head" else winner.named_steps["head"]
    with output_context():
        reference = evaluate_classifier(search, query, truth)
    assert reference["status"] == "valid"
    tree = head._tree
    initial_count = _distance_calls(tree)
    vote_records = []

    def vote(distances):
        previous = backend.parallel
        empty = Parallel(n_jobs=2)
        empty([])
        vote_records.append((previous._backend is backend, previous.n_dispatched_tasks,
                             backend.parallel is empty, empty.n_dispatched_tasks))
        return np.ones_like(distances)

    head.weights = vote
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with output_context(), parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        report = evaluate_classifier(search, query, truth)

    pids = {int(marker.name.split("-")[1]) for marker in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert head._tree is tree and _distance_calls(tree) == initial_count
    assert len(vote_records) == 2
    assert all(same_backend and previous_tasks > 0 and replaced and tasks == 0
               for same_backend, previous_tasks, replaced, tasks in vote_records)
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"][FIELD] == "potentially_incomplete"
    assert ATTRIBUTION not in report["diagnostics"]
    for key in ("predictions", "metrics", "prediction_operation", "ranking_score_type", "data_sha256", "warnings"):
        assert report[key] == reference[key]


@pytest.mark.parametrize("field", ["clip", "n_features_in_"])
@pytest.mark.parametrize("dispatch", ["empty", "work"])
def test_fitted_minmax_hook_can_replace_the_head_after_submitting_a_job(inputs, tmp_path, field, dispatch):
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("scale", MinMaxScaler()), ("head", _knn(tmp_path))]), {},
                          cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    scaler = winner.named_steps["scale"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    expected = evaluate_classifier(DummyClassifier(strategy="prior").fit(train, labels), query, truth)
    calls, pids = [], []

    def redirect():
        batch = Parallel(n_jobs=2)
        pids.extend(batch(delayed(os.getpid)() for _ in range(2 if dispatch == "work" else 0)))
        calls.append((backend.parallel is batch, batch.n_dispatched_tasks))
        winner.steps[-1] = ("head", dummy)

    class Clip:
        def __bool__(self):
            redirect()
            return False

    class Width(int):
        def __ne__(self, other):
            redirect()
            return int.__ne__(self, other)

    setattr(scaler, field, Clip() if field == "clip" else Width(scaler.n_features_in_))
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        report = evaluate_classifier(search, query, truth)

    assert calls == [(True, 2 if dispatch == "work" else 0)] * 2
    assert len(pids) == (4 if dispatch == "work" else 0) and os.getpid() not in pids
    assert winner.named_steps["head"] is head and not list(tmp_path.glob("distance-*"))
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    assert report["diagnostics"].get(ATTRIBUTION) == ("unverified" if dispatch == "work" else None)
    for key in ("predictions", "metrics", "ranking_score_type", "data_sha256", "warnings"):
        assert report[key] == expected[key]


@pytest.mark.parametrize("dispatch", ["empty", "work"])
def test_vote_comparison_before_query_preserves_original_failure(inputs, tmp_path, dispatch):
    train, labels, query, truth = inputs
    search = GridSearchCV(_knn(tmp_path), {}, cv=2, n_jobs=1).fit(train, labels)
    head = search.best_estimator_
    head.n_jobs = 2
    comparisons, pids = [], []

    class Vote:
        def __eq__(self, other):
            batch = Parallel(n_jobs=2)
            pids.extend(batch(delayed(os.getpid)() for _ in range(2 if dispatch == "work" else 0)))
            comparisons.append((other, backend.parallel is batch, batch.n_dispatched_tasks))
            raise RuntimeError("vote comparison stopped prediction before the neighbor query")

        def __call__(self, distances):
            raise AssertionError("the vote must never be reached")

    head.weights = Vote()
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        with pytest.raises(RuntimeError, match="vote comparison stopped") as native:
            search.predict(query)
        native_comparisons = comparisons.copy()
        comparisons.clear()
        pids.clear()
        report = evaluate_classifier(search, query, truth)

    assert comparisons == native_comparisons == [("uniform", True, 2 if dispatch == "work" else 0)]
    assert len(pids) == (2 if dispatch == "work" else 0) and os.getpid() not in pids
    assert not list(tmp_path.glob("distance-*"))
    assert report["status"] == "failed"
    assert (report["error_type"], report["error"]) == ("RuntimeError", str(native.value))
    assert "predictions" not in report and "metrics" not in report and report["warnings"] == []
    assert FIELD not in report["diagnostics"]
    assert report["diagnostics"].get(ATTRIBUTION) == ("unverified" if dispatch == "work" else None)


@pytest.mark.parametrize("prefix", ["pca-random-state", "scaler-metadata"])
@pytest.mark.parametrize("erase_dispatch", [False, True], ids=["intact-job", "empty-vote-job"])
def test_fit_only_state_preserves_worker_distance_evidence(inputs, tmp_path, prefix, erase_dispatch):
    from sklearn.decomposition import PCA

    train, labels, query, truth = inputs
    transformer = (PCA(n_components=2, svd_solver="full", random_state=np.random.RandomState(17))
                   if prefix == "pca-random-state" else StandardScaler())
    search = GridSearchCV(Pipeline([("pre", transformer), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    if prefix == "scaler-metadata":
        winner.named_steps["pre"].study_metadata_ = {"batch": "training"}
    head = winner.named_steps["head"]
    votes = []
    armed = False

    def weights(distances):
        if armed:
            previous = backend.parallel
            empty = Parallel(n_jobs=2)
            empty([])
            votes.append((previous._backend is backend, previous.n_dispatched_tasks,
                          backend.parallel is empty, empty.n_dispatched_tasks))
        return np.ones_like(distances)

    if erase_dispatch:
        head.weights = weights
    serial = evaluate_classifier(search, query, truth)
    assert serial["status"] == "valid" and serial["warnings"] == []
    head.n_jobs = 2
    tree = head._tree
    initial_count = _distance_calls(tree)
    (tmp_path / "armed").touch()
    armed = True
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        report = evaluate_classifier(search, query, truth)

    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert pids and os.getpid() not in pids
    assert head._tree is tree and _distance_calls(tree) == initial_count
    assert len(votes) == (2 if erase_dispatch else 0)
    assert all(same and tasks > 0 and replaced and empty_tasks == 0 for same, tasks, replaced, empty_tasks in votes)
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"
    assert ATTRIBUTION not in report["diagnostics"] and report["status"] == "provisional_worker_warning_coverage"
    for name in ("warnings", "predictions", "metrics", "prediction_operation", "ranking_score_type", "data_sha256"):
        assert report[name] == serial[name]


@pytest.mark.parametrize("setting", ["metadata-routing", "numpy-errors"])
def test_bare_search_worker_coverage_is_independent_of_unused_preprocessor_settings(inputs, tmp_path, setting):
    from sklearn import config_context

    train, labels, query, truth = inputs
    search = GridSearchCV(_knn(tmp_path), {}, cv=2, n_jobs=1).fit(train, labels)
    head = search.best_estimator_
    reference = evaluate_classifier(search, query, truth)
    seen = []

    def vote(distances):
        empty = Parallel(n_jobs=2)
        empty([])
        seen.append(empty.n_dispatched_tasks)
        return np.ones_like(distances)

    head.weights = vote
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    context = config_context(enable_metadata_routing=True) if setting == "metadata-routing" else np.errstate(over="raise")
    with context, parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        result = evaluate_classifier(search, query, truth)
    children = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert children and os.getpid() not in children and seen == [0, 0]
    assert result["status"] == "provisional_worker_warning_coverage"
    assert result["diagnostics"].get(FIELD) == "potentially_incomplete" and ATTRIBUTION not in result["diagnostics"]
    for field in ("predictions", "metrics", "warnings", "data_sha256", "ranking_score_type"):
        assert result[field] == reference[field]


def test_evaluation_does_not_inspect_custom_transformer_namespace_via_items(inputs, tmp_path):
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("pre", StandardScaler()), ("head", _knn(tmp_path))]), {},
                          cv=2, n_jobs=1).fit(train, labels)
    reference = evaluate_classifier(search, query, truth)
    scaler = search.best_estimator_.named_steps["pre"]
    calls = []

    class Namespace(dict):
        def items(self):
            calls.append(True)
            raise RuntimeError("unexpected inspection of transformer namespace")

    scaler.__dict__ = Namespace(vars(scaler))
    search.best_estimator_.named_steps["head"].n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    child_pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert child_pids and os.getpid() not in child_pids and calls == []
    assert report["status"] == "valid" and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    assert FIELD not in report["diagnostics"]
    for field in ("predictions", "metrics", "warnings", "data_sha256", "ranking_score_type"):
        assert report[field] == reference[field]


def test_custom_fitted_missing_indicator_can_bypass_the_distance(inputs, tmp_path):
    from sklearn.impute import SimpleImputer

    train, labels, query, truth = inputs
    train = train.copy()
    train[::4, 2] = np.nan
    pipeline = Pipeline([("pre", SimpleImputer(strategy="median", add_indicator=True)), ("head", _knn(tmp_path))])
    search = GridSearchCV(pipeline, {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    reference = evaluate_classifier(DummyClassifier(strategy="prior").fit(train, labels), query, truth)
    indicator = winner.named_steps["pre"].indicator_
    original = indicator.transform
    pids = []

    def substitute(mask):
        pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
        winner.steps[-1] = ("head", dummy)
        return original(mask)

    indicator.transform = substitute
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    assert len(pids) == 4 and os.getpid() not in pids and not list(tmp_path.glob("distance-*"))
    assert report["status"] == "valid" and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    assert FIELD not in report["diagnostics"] and winner.named_steps["head"] is head
    for field in ("predictions", "metrics", "warnings", "data_sha256", "ranking_score_type"):
        assert report[field] == reference[field]


def test_inline_query_with_reset_counter_preserves_observed_distance_warning(inputs, tmp_path, monkeypatch):
    train, labels, query, truth = inputs
    search = GridSearchCV(_knn(tmp_path), {}, cv=2, n_jobs=1).fit(train, labels)
    head = search.best_estimator_
    tree = head._tree
    reference = evaluate_classifier(search, query, truth)
    votes = []

    def vote(distances):
        votes.append(_distance_calls(tree))
        _reset_distance_calls(tree)
        return np.ones_like(distances)

    head.weights, head.n_jobs = vote, -1
    _reset_distance_calls(tree)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert pids == {os.getpid()} and len(votes) == 2 and min(votes) > 0 and _distance_calls(tree) == 0
    assert report["warnings"] == [{"category": "ConvergenceWarning", "message": "warning from the delegated distance"}]
    assert report["status"] == "provisional_nonconvergence"
    assert FIELD not in report["diagnostics"] and ATTRIBUTION not in report["diagnostics"]
    for field in ("predictions", "metrics", "data_sha256", "ranking_score_type"):
        assert report[field] == reference[field]


def test_pandas_output_naming_hook_can_submit_unrelated_work(inputs, tmp_path):
    pd = pytest.importorskip("pandas")
    train, labels, query, truth = inputs
    names = [f"col{i}" for i in range(train.shape[1])]
    train, query = pd.DataFrame(train, columns=names), pd.DataFrame(query, columns=names)
    scaler = StandardScaler().set_output(transform="pandas")
    search = GridSearchCV(Pipeline([("pre", scaler), ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    pre, head = winner.named_steps["pre"], winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    pids = []

    def output_names(*args):
        pids.extend(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
        winner.steps[-1] = ("head", dummy)
        return np.asarray(names, dtype=object)

    pre.get_feature_names_out = output_names
    head.n_jobs = 2
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(search, query, truth)
    assert pids and os.getpid() not in pids and not list(tmp_path.glob("distance-*"))
    assert report["status"] == "valid" and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    assert FIELD not in report["diagnostics"] and winner.named_steps["head"] is head
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], dummy.classes_[np.zeros(len(query), dtype=int)])


@pytest.mark.parametrize(("family", "container", "route"), [
    (family, container, route)
    for family, containers in (("screen", ("pandas", "polars")), ("spa", ("pandas", "polars")),
                               ("pca", ("pandas", "polars")), ("imputer", ("pandas", "polars")),
                               ("scaler", ("polars",)))
    for container in containers
    for route in ("stock", "empty-vote", "custom-names")
] + [("imputer", container, "indicator-names") for container in ("pandas", "polars")])
def test_table_output_naming_preserves_public_knn_provenance(inputs, tmp_path, family, container, route):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from supervised_nmf import BinaryScreening

    table_library = pytest.importorskip(container)
    train, labels, query, truth = inputs
    if family == "imputer":
        train = train.copy()
        train[::4, 2] = np.nan
    pre = {
        "screen": BinaryScreening(score_threshold=0), "spa": FeatureSPA(n_components=2, projection_workers=1),
        "pca": PCA(n_components=2, svd_solver="full"), "imputer": SimpleImputer(strategy="median", add_indicator=True),
        "scaler": StandardScaler(),
    }[family].set_output(transform=container)
    search = GridSearchCV(Pipeline([("pre", pre), ("head", _knn(tmp_path))]), {}, cv=2, n_jobs=1,
                          error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    fitted, head = winner.named_steps["pre"], winner.named_steps["head"]
    projected = fitted.transform(query)
    assert type(projected) is table_library.DataFrame
    names = list(fitted.get_feature_names_out())
    assert list(projected.columns) == list(head.feature_names_in_) == names
    if family == "imputer":
        assert len(names) == train.shape[1] + 1 and names[-1] == "missingindicator_x2"

    bypass = route in ("custom-names", "indicator-names")
    reference_model = DummyClassifier(strategy="prior").fit(train, labels) if bypass else search
    reference = evaluate_classifier(reference_model, query, truth)
    assert reference["status"] == "valid" and FIELD not in reference["diagnostics"]
    name_calls, votes, other_pids = [], [], []
    armed = False
    if bypass:
        dummy = RestoringDummy(strategy="prior").fit(train, labels)
        dummy.pipeline, dummy.original = winner, head
        name_owner = fitted.indicator_ if route == "indicator-names" else fitted
        original_names = name_owner.get_feature_names_out

        def output_names(*args, **kwargs):
            result = original_names(*args, **kwargs)
            name_calls.append(tuple(result))
            if armed:
                batch = Parallel(n_jobs=2)
                other_pids.extend(batch(delayed(os.getpid)() for _ in range(2)))
                assert backend.parallel is batch and batch.n_dispatched_tasks == 2
            winner.steps[-1] = ("head", dummy)
            return result

        name_owner.get_feature_names_out = output_names
    elif route == "empty-vote":
        def vote(distances):
            if armed:
                previous = backend.parallel
                empty = Parallel(n_jobs=2)
                empty([])
                votes.append((previous._backend is backend, previous.n_dispatched_tasks,
                              backend.parallel is empty, empty.n_dispatched_tasks))
            return np.ones_like(distances)

        head.weights = vote

    expected_labels = search.predict(query)
    expected_scores = search.predict_proba(query)[:, 1]
    public_names = name_calls.copy()
    name_calls.clear()
    assert winner.named_steps["head"] is head
    assert not bypass or len(public_names) == 2
    head.n_jobs = 2
    tree = head._tree
    before = _distance_calls(tree)
    (tmp_path / "armed").touch()
    armed = True
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        report = evaluate_classifier(search, query, truth)
        last_tasks = backend.parallel.n_dispatched_tasks

    distance_pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert winner.named_steps["head"] is head and head._tree is tree and _distance_calls(tree) == before
    assert name_calls == public_names
    if bypass:
        assert not distance_pids and len(other_pids) == 4 and os.getpid() not in other_pids
        assert last_tasks == 2 and report["status"] == "valid"
        assert FIELD not in report["diagnostics"] and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    else:
        assert distance_pids and os.getpid() not in distance_pids and not other_pids
        if route == "empty-vote":
            assert len(votes) == 2 and last_tasks == 0
            assert all(same and count > 0 and replaced and final == 0 for same, count, replaced, final in votes)
        else:
            assert not votes and last_tasks > 0
        assert report["status"] == "provisional_worker_warning_coverage"
        assert report["diagnostics"].get(FIELD) == "potentially_incomplete" and ATTRIBUTION not in report["diagnostics"]
    assert report["prediction_operation"] == "predict_plus_predict_proba_calls"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    for field in ("predictions", "metrics", "ranking_score_type", "warnings", "data_sha256"):
        assert report[field] == reference[field]


def test_nested_loky_worker_with_positive_width_and_reset_vote_keeps_inline_warning(inputs, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from joblib._parallel_backends import LokyBackend
    from threading import get_ident

    train, labels, query, truth = inputs
    caller_thread = get_ident()

    def run():
        assert get_ident() != caller_thread
        native_counts = None
        for name in ("native", "evaluation"):
            directory = tmp_path / name
            directory.mkdir()
            search = GridSearchCV(_knn(directory), {}, cv=2, n_jobs=1).fit(train, labels)
            head = search.best_estimator_
            tree = head._tree
            counts = []

            def vote(distances):
                counts.append(_distance_calls(tree))
                _reset_distance_calls(tree)
                return np.ones_like(distances)

            head.weights = vote
            head.n_jobs = 2
            _reset_distance_calls(tree)
            (directory / "armed").touch()
            with parallel_config(backend=LokyBackend(nesting_level=1)):
                if name == "native":
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        expected_labels = search.predict(query)
                        expected_scores = search.predict_proba(query)[:, 1]
                    expected_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
                    native_counts = counts
                    assert any("nested below threads" in item["message"] for item in expected_warnings)
                    assert {"category": "ConvergenceWarning", "message": "warning from the delegated distance"} in expected_warnings
                else:
                    report = evaluate_classifier(search, query, truth)
                    assert counts == native_counts
            assert len(counts) == 2 and min(counts) > 0 and _distance_calls(tree) == 0
            assert {marker.name for marker in directory.glob("distance-*")} == {f"distance-{os.getpid()}"}

        assert report["warnings"] == expected_warnings
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
        assert report["status"] == "provisional_nonconvergence"
        assert FIELD not in report["diagnostics"] and ATTRIBUTION not in report["diagnostics"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(run).result(timeout=60)


class BoundDistanceOwner(WorkerDistance):
    __hash__ = object.__hash__

    def distance(self, left, right):
        return self(left, right)

    def __eq__(self, other):
        if (self.directory / "armed").is_file():
            (self.directory / f"owner-equality-{os.getpid()}").touch()
        return NotImplemented


class BoundVoteOwner:
    __hash__ = object.__hash__

    def __init__(self, directory, erase=False):
        self.directory = directory
        self.erase = erase
        self.calls = []

    def weights(self, distances):
        if (self.directory / "armed").is_file():
            from joblib.parallel import get_active_backend

            backend = get_active_backend()[0]
            previous = backend.parallel
            assert previous._backend is backend and previous.n_dispatched_tasks > 0
            if self.erase:
                empty = Parallel(n_jobs=2)
                empty([])
                assert backend.parallel is empty and empty.n_dispatched_tasks == 0
            self.calls.append(os.getpid())
        return np.ones_like(distances)

    def __eq__(self, other):
        if (self.directory / "armed").is_file():
            (self.directory / f"owner-equality-{os.getpid()}").touch()
        return NotImplemented


def _check_public_distance_and_evaluation(model, head, query, truth, directory, vote=None):
    reference = evaluate_classifier(model, query, truth)
    assert reference["status"] == "valid" and FIELD not in reference["diagnostics"]
    head.n_jobs = 2
    (directory / "armed").touch()
    native_calls = None
    for operation in ("native", "evaluation"):
        before = _distance_calls(head._tree)
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            if operation == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    labels = model.predict(query)
                    scores = model.predict_proba(query)[:, 1]
                native_warnings = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
            else:
                report = evaluate_classifier(model, query, truth)
            last = config["backend"].parallel
            assert last._backend is config["backend"]
            assert (last.n_dispatched_tasks == 0) == (vote is not None and vote.erase)
        assert _distance_calls(head._tree) == before
        markers = list(directory.glob("distance-*"))
        pids = {int(path.name.split("-")[1]) for path in markers}
        assert pids and os.getpid() not in pids
        assert not list(directory.glob("owner-equality-*"))
        if operation == "native":
            # Each operation has to supply its own observed worker distance.
            for path in markers:
                path.unlink()
        if vote is not None:
            if operation == "native":
                native_calls = vote.calls.copy()
                assert native_calls == [os.getpid(), os.getpid()]
                vote.calls.clear()
            else:
                assert vote.calls == native_calls
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"
    assert ATTRIBUTION not in report["diagnostics"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores)
    assert report["warnings"] == native_warnings
    for key in ("predictions", "metrics", "ranking_score_type", "data_sha256", "prediction_operation"):
        assert report[key] == reference[key]


@pytest.mark.parametrize("route", ["direct", "fitted-search-pipeline"])
@pytest.mark.parametrize("form", [
    "bound-distance", "bound-distance-empty-vote", "bound-vote", "bound-empty-vote", "partial-distance",
])
def test_public_method_callable_retains_worker_distance(inputs, tmp_path, route, form):
    from functools import partial
    from types import MethodType

    train, labels, query, truth = inputs
    knn = _knn(tmp_path)
    if form in ("bound-distance", "bound-distance-empty-vote"):
        knn.metric = BoundDistanceOwner(tmp_path).distance
        assert type(knn.metric) is MethodType
    elif form == "partial-distance":
        knn.metric = partial(WorkerDistance.__call__, WorkerDistance(tmp_path))
    if route == "direct":
        head = model = knn.fit(train, labels)
    else:
        pipeline = Pipeline([("pre", StandardScaler()), ("head", knn)])
        model = GridSearchCV(pipeline, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        head = model.best_estimator_.named_steps["head"]
    vote = None
    if form in ("bound-vote", "bound-empty-vote"):
        vote = BoundVoteOwner(tmp_path, erase=form == "bound-empty-vote")
        head.weights = vote.weights
        assert type(head.weights) is MethodType
    elif form == "bound-distance-empty-vote":
        vote = BoundVoteOwner(tmp_path, erase=True)

        def weights(distances):
            return vote.weights(distances)

        head.weights = weights
    _check_public_distance_and_evaluation(model, head, query, truth, tmp_path, vote)


@pytest.mark.parametrize("container", ["pandas", "polars"])
@pytest.mark.parametrize("erase", [False, True], ids=["stock", "empty-vote"])
def test_table_output_naming_preserves_public_knn_provenance_direct_scaler(inputs, tmp_path, container, erase):
    tables = pytest.importorskip(container)
    train, labels, query, truth = inputs
    scaler = StandardScaler().set_output(transform=container)
    model = Pipeline([("scale", scaler), ("head", _knn(tmp_path))]).fit(train, labels)
    head = model.named_steps["head"]
    output = scaler.transform(query)
    assert type(output) is tables.DataFrame
    assert list(output.columns) == list(head.feature_names_in_) == list(scaler.get_feature_names_out())
    vote = None
    if erase:
        vote = BoundVoteOwner(tmp_path, erase=True)

        def weights(distances):
            return vote.weights(distances)

        # An ordinary function isolates the projected input's role here.
        head.weights = weights
    _check_public_distance_and_evaluation(model, head, query, truth, tmp_path, vote)


_COMPILED_CALLABLE_FORMS = (
    "asarray-vote", "bound-dot-vote", "bound-inverse-vote", "math-dist", "math-dist-empty-bound-vote",
)


def _compiled_public_evidence(inputs, directory, route, form):
    import math
    from types import BuiltinFunctionType, MethodWrapperType

    train, labels, query, truth = inputs
    knn = _knn(directory)
    standard_distance = form in ("math-dist", "math-dist-empty-bound-vote")
    if standard_distance:
        knn.metric = math.dist
        assert type(knn.metric) is BuiltinFunctionType
    if route == "direct":
        head = model = knn.fit(train, labels)
    else:
        pipeline = Pipeline([("scale", StandardScaler()), ("head", knn)])
        model = GridSearchCV(pipeline, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        head = model.best_estimator_.named_steps["head"]
    assert head._fit_method == "ball_tree"
    if standard_distance:
        assert head.metric is math.dist and head.effective_metric_ is math.dist

    class Scale(np.ndarray):
        def __eq__(self, other):
            if type(other) is str:
                (directory / f"owner-equality-{os.getpid()}").touch()
            return super().__eq__(other)

    vote = None
    if form == "asarray-vote":
        head.weights = np.asarray
        assert type(head.weights) is BuiltinFunctionType
    elif form == "bound-dot-vote":
        head.weights = np.array(1.0).view(Scale).dot
        assert type(head.weights) is BuiltinFunctionType
    elif form == "bound-inverse-vote":
        head.weights = np.array(1.0).view(Scale).__truediv__
        assert type(head.weights) is MethodWrapperType
    elif form == "math-dist-empty-bound-vote":
        vote = BoundVoteOwner(directory, erase=True)
        head.weights = vote.weights

    tree = head._tree
    initial = _distance_calls(tree)
    reference = evaluate_classifier(model, query, truth)
    assert reference["status"] == "valid" and _distance_calls(tree) > initial
    (directory / "armed").touch()
    if not standard_distance:
        with pytest.warns(ConvergenceWarning, match="warning from the delegated distance"):
            model.predict(query)
        serial_markers = list(directory.glob("distance-*"))
        assert [path.name for path in serial_markers] == [f"distance-{os.getpid()}"]
        serial_markers[0].unlink()

    head.n_jobs = 2
    observations = {}
    for operation in ("native", "evaluation"):
        before = _distance_calls(tree)
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            if operation == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    expected_labels = model.predict(query)
                    expected_scores = model.predict_proba(query)[:, 1]
                native_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
            else:
                report = evaluate_classifier(model, query, truth)
            batch = config["backend"].parallel
            count = batch.n_dispatched_tasks
            assert batch._backend is config["backend"] and batch._cached_effective_n_jobs == 2
            assert (count == 0) == (vote is not None)
        assert head._tree is tree and _distance_calls(tree) == before
        markers = list(directory.glob("distance-*"))
        pids = sorted(int(path.name.split("-")[1]) for path in markers)
        assert bool(pids) == (not standard_distance) and os.getpid() not in pids
        assert not list(directory.glob("owner-equality-*"))
        if vote is not None:
            # The bound vote observed the positive query batch, replaced it with
            # an empty one and returned weights twice, all in the parent.
            assert vote.calls == [os.getpid(), os.getpid()]
            vote.calls.clear()
        observations[operation] = dict(distance_pids=pids, final_tasks=count,
                                       parent_tree_count_before=before, parent_tree_count_after=_distance_calls(tree))
        if operation == "native":
            for path in markers:
                path.unlink()
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    assert report["warnings"] == native_warnings == []
    for key in ("predictions", "metrics", "ranking_score_type", "data_sha256", "prediction_operation"):
        assert report[key] == reference[key]
    return dict(status=report["status"], coverage=report["diagnostics"].get(FIELD),
                attribution=report["diagnostics"].get(ATTRIBUTION), observations=observations,
                parent_pid=os.getpid(), serial_distance_warning_observed=not standard_distance)


def _assert_compiled_report(evidence):
    assert evidence["status"] == "provisional_worker_warning_coverage"
    assert evidence["coverage"] == "potentially_incomplete" and evidence["attribution"] is None


@pytest.mark.parametrize("route", ["direct", "fitted-search-pipeline"])
@pytest.mark.parametrize("form", _COMPILED_CALLABLE_FORMS)
def test_compiled_public_callable_retains_worker_distance(inputs, tmp_path, route, form):
    _assert_compiled_report(_compiled_public_evidence(inputs, tmp_path, route, form))


@pytest.mark.parametrize("route", ["direct", "search-normalizer"])
@pytest.mark.parametrize("mode", ["inline", "inline-reset", "positive-process", "negative-process"])
def test_vote_jobs_do_not_locate_a_negative_width_distance(inputs, tmp_path, monkeypatch, route, mode):
    from joblib import cpu_count, effective_n_jobs

    class QuietDistance:
        def __init__(self, directory):
            self.directory = directory
            self.last_pid = None

        def __call__(self, left, right):
            pid = os.getpid()
            if self.last_pid != pid and (self.directory / "armed").is_file():
                (self.directory / f"distance-{pid}").touch()
                self.last_pid = pid
            return np.linalg.norm(left - right)

    def weight_block(rows):
        return os.getpid(), 1 / (1 + rows)

    monkeypatch.delenv("LOKY_MAX_CPU_COUNT", raising=False)
    cpus = cpu_count()
    if mode == "negative-process" and cpus == 1:
        pytest.skip("Two available CPUs are needed for a negative width to select two workers")
    process_distance = mode in ("positive-process", "negative-process")
    jobs = {"inline": -cpus, "inline-reset": -cpus, "positive-process": 2, "negative-process": 1 - cpus}[mode]
    train, labels, query, truth = inputs
    knn = KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1, metric=QuietDistance(tmp_path))
    if route == "direct":
        head = model = knn.fit(train, labels)
    else:
        model = GridSearchCV(Pipeline([("norm", Normalizer()), ("knn", knn)]), {}, cv=2,
                             n_jobs=1, error_score="raise").fit(train, labels)
        head = model.best_estimator_.named_steps["knn"]
    head.weights = lambda distances: weight_block(distances)[1]
    reference = evaluate_classifier(model, query, truth)
    tree = head._tree
    votes = []

    def vote(distances):
        before = _distance_calls(tree)
        if process_distance:
            tree.query(np.asarray(head._fit_X[:1]), k=1)
        after = _distance_calls(tree)
        if mode == "inline-reset":
            _reset_distance_calls(tree)
        batch = Parallel(n_jobs=2)
        blocks = batch(delayed(weight_block)(part) for part in np.array_split(distances, 2))
        assert backend.parallel is batch and batch._backend is backend and batch.n_dispatched_tasks == 2
        votes.append((before, after, [pid for pid, _ in blocks]))
        return np.concatenate([weights for _, weights in blocks])

    head.weights, head.n_jobs = vote, jobs
    _reset_distance_calls(tree)
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]
        assert effective_n_jobs(jobs) == (2 if process_distance else 1)
        report = evaluate_classifier(model, query, truth)
    parent = os.getpid()
    pids = {int(path.name.split("-")[1]) for path in tmp_path.glob("distance-*")}
    assert parent in pids and bool(pids - {parent}) == process_distance
    assert len(votes) == 2 and all(len(pids) == 2 and parent not in pids for _, _, pids in votes)
    assert (votes[0][0] == 0) == process_distance and (_distance_calls(tree) == 0) == (mode == "inline-reset")
    assert all((after > before) == process_distance for before, after, _ in votes)
    disposition = (report["status"], report["diagnostics"].get(FIELD), report["diagnostics"].get(ATTRIBUTION))
    positive = ("provisional_worker_warning_coverage", "potentially_incomplete", None)
    informational = ("valid", None, "unverified")
    if mode == "positive-process":
        assert disposition == positive
    elif mode == "negative-process":
        # The host may withhold a quota or affinity bound. Actual child
        # distance plus a changed caller counter then supports either outcome.
        assert disposition in (positive, informational)
    else:
        # The only genuine distance PIDs were in the caller. An observer
        # with an unknown CPU bound may report the separate voting work.
        assert disposition in (("valid", None, None), informational)
    for field in ("predictions", "metrics", "data_sha256", "prediction_operation", "ranking_score_type", "warnings"):
        assert report[field] == reference[field]


@pytest.mark.parametrize("route", ["reached", "unrelated-bypass"])
def test_opaque_negative_width_preserves_observed_process_activity(inputs, tmp_path, monkeypatch, route):
    from joblib import cpu_count, effective_n_jobs

    monkeypatch.delenv("LOKY_MAX_CPU_COUNT", raising=False)
    stored_width = -cpu_count()
    train, labels, query, truth = inputs
    search = GridSearchCV(Pipeline([("pre", FunctionTransformer()), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    pre, head = winner.named_steps["pre"], winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    reference_model = search if route == "reached" else dummy
    reference = evaluate_classifier(reference_model, query, truth)
    assert reference["status"] == "valid" and reference["warnings"] == []
    assert FIELD not in reference["diagnostics"] and ATTRIBUTION not in reference["diagnostics"]
    head.n_jobs = stored_width
    trace = []
    unrelated_pids = []

    def transform(rows):
        assert winner.steps[-1][1] is head and head.n_jobs == stored_width
        trace.append("transform")
        if route == "reached":
            head.n_jobs = 2
        else:
            batch = Parallel(n_jobs=2)
            unrelated_pids.extend(batch(delayed(os.getpid)() for _ in range(2)))
            assert backend.parallel is batch and batch._backend is backend and batch.n_dispatched_tasks == 2
            winner.steps[-1] = ("head", dummy)
        return rows

    def vote(distances):
        assert route == "reached" and head.n_jobs == 2
        batch = backend.parallel
        assert batch._backend is backend and batch.n_dispatched_tasks > 0
        trace.append("vote")
        head.n_jobs = stored_width
        return np.ones_like(distances)

    pre.func = transform
    head.weights = vote
    (tmp_path / "armed").touch()
    for operation in ("native", "evaluation"):
        trace.clear()
        unrelated_pids.clear()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            backend = config["backend"]
            assert effective_n_jobs(stored_width) == 1
            if operation == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    expected_labels = search.predict(query)
                    expected_scores = search.predict_proba(query)[:, 1]
                assert not caught
            else:
                report = evaluate_classifier(search, query, truth)
            assert effective_n_jobs(stored_width) == 1
            batch = backend.parallel
            assert batch._backend is backend and batch._cached_effective_n_jobs == 2 and batch.n_dispatched_tasks > 0
        assert winner.steps[-1][1] is head and head.n_jobs == stored_width
        assert trace == (["transform", "vote"] * 2 if route == "reached" else ["transform"] * 2)
        markers = list(tmp_path.glob("distance-*"))
        distance_pids = {int(path.name.split("-")[1]) for path in markers}
        assert bool(distance_pids) == (route == "reached") and os.getpid() not in distance_pids
        assert len(unrelated_pids) == (0 if route == "reached" else 4) and os.getpid() not in unrelated_pids
        if operation == "native":
            for path in markers:
                path.unlink()
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    for field in ("predictions", "metrics", "ranking_score_type", "data_sha256", "warnings", "prediction_operation"):
        assert report[field] == reference[field]
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    assert report["diagnostics"].get(ATTRIBUTION) == "unverified"
    assert UNKNOWN_MESSAGE in format_evaluation_summary(report)


def _exercise_negative_width_hook(train, labels, query, truth, directory, *, audit_role=None):
    from contextlib import nullcontext
    import joblib
    import sys
    import warnings
    from joblib import _parallel_backends as backends
    from unittest.mock import patch

    parent = os.getpid()
    head = _knn(directory).fit(train, labels)
    tree = head._tree
    paths = []
    resolver_calls = 0

    def resolver():
        nonlocal resolver_calls
        resolver_calls += 1
        return 1

    def audit(event, args):
        if (event == "open" and type(args[0]) is str
                and args[0].startswith("/sys/fs/cgroup/cpu")):
            paths.append(args[0])

    if audit_role is not None:
        # Only installed in a fresh interpreter dedicated to this audit.
        sys.addaudithook(audit)
    cpus = joblib.cpu_count()
    control_paths = paths.copy()
    head.n_jobs = -1 if audit_role is None or cpus == 1 else 1 - cpus
    votes = []
    def vote(distances):
        # Make the local tree counter grow in either execution history.
        tree.query(np.asarray(head._fit_X[:1]), k=1)
        batch = Parallel(n_jobs=2)
        pids = batch(delayed(os.getpid)() for _ in range(2))
        votes.append((pids, backend.parallel is batch, batch.n_dispatched_tasks))
        return np.ones_like(distances)
    head.weights = vote

    (directory / "armed").touch()
    roles = ("native", "evaluation") if audit_role is None else (audit_role, audit_role)
    calls = []
    for role in roles:
        # The distance callback warns on the first use of its marker per process.
        for marker in directory.glob("distance-*"):
            marker.unlink()
        _reset_distance_calls(tree)
        votes.clear()
        resolver_calls = 0
        context = patch.object(backends, "cpu_count", resolver) if audit_role is None else nullcontext()
        with context, parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            backend = config["backend"]
            paths.clear()
            if role == "evaluation":
                report = evaluate_classifier(head, query, truth)
                labels_out = report["predictions"]["predicted_labels"]
                probabilities = report["predictions"]["positive_class_probability"]
                messages = report["warnings"]
                if audit_role is None:
                    assert report["diagnostics"].get(ATTRIBUTION) == "unverified"
                    assert FIELD not in report["diagnostics"]
            else:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    labels_out = head.predict(query).tolist()
                    probabilities = head.predict_proba(query)[:, 1].tolist()
                messages = [{"category": row.category.__name__, "message": str(row.message)} for row in caught]
            calls.append(dict(paths=paths.copy(), labels=labels_out, probabilities=probabilities,
                              warnings=messages, resolver_calls=resolver_calls))
        pids = {int(marker.name.split("-")[1]) for marker in directory.glob("distance-*")}
        assert parent in pids and bool(pids - {parent}) == (audit_role is not None and cpus >= 2)
        assert len(votes) == 2
        assert all(len(workers) == 2 and parent not in workers and same and tasks == 2
                   for workers, same, tasks in votes)
    return {"control_paths": control_paths, "calls": calls}


def test_negative_width_resolver_preserves_native_calls(inputs, tmp_path):
    direct, evaluated = _exercise_negative_width_hook(*inputs, tmp_path)["calls"]
    assert direct["resolver_calls"] > 0
    assert direct == evaluated


def test_linux_negative_width_preserves_kernel_open_audit_events(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import subprocess
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux-specific kernel CPU quota observation")
    source = Path(evaluate_classifier.__code__.co_filename).resolve()
    # Loky may read the CPU quota while creating its reusable executor. Give
    # each route a fresh interpreter and compare first use and reuse separately.
    code = '''
import importlib.util, json, pathlib, sys
spec = importlib.util.spec_from_file_location("width_audit_witness", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = pathlib.Path(sys.argv[2])
assert pathlib.Path(module.evaluate_classifier.__code__.co_filename).resolve() == pathlib.Path(sys.argv[4])
result = module._exercise_negative_width_hook(*module.inputs.__wrapped__(), root, audit_role=sys.argv[3])
(root / "observations.json").write_text(json.dumps(result), encoding="utf-8")
'''
    monkeypatch.delenv("LOKY_MAX_CPU_COUNT", raising=False)
    # pytest's source-checkout import path is local to the parent interpreter.
    monkeypatch.setenv("PYTHONPATH", str(source.parents[1]), prepend=os.pathsep)
    observations = {}
    for role in ("native", "evaluation"):
        directory = tmp_path / role
        directory.mkdir()
        subprocess.run([sys.executable, "-B", "-c", code, __file__, str(directory), role, str(source)],
                       check=True, timeout=120)
        observations[role] = json.loads((directory / "observations.json").read_text(encoding="utf-8"))
    native, evaluated = observations["native"], observations["evaluation"]
    assert native["control_paths"] == evaluated["control_paths"]
    for state, direct, evaluation in zip(("cold", "warm"), native["calls"], evaluated["calls"], strict=True):
        assert set(native["control_paths"]).issubset(direct["paths"]), (state, direct["paths"])
        assert direct["paths"] == evaluation["paths"], f"{state} quota reads: {direct['paths']} vs {evaluation['paths']}"
        assert direct == evaluation, state


@pytest.mark.parametrize("tail", ["numeric", "identity"])
@pytest.mark.parametrize("erase", [False, True], ids=["worker-job", "empty-vote"])
def test_direct_polars_pipeline_keeps_worker_coverage_across_transforms(inputs, tmp_path, tail, erase):
    polars = pytest.importorskip("polars")
    train, labels, query, truth = inputs
    first = StandardScaler().set_output(transform="polars")
    second = MinMaxScaler().set_output(transform="polars") if tail == "numeric" else FunctionTransformer()
    model = Pipeline([("first", first), ("second", second), ("knn", _knn(tmp_path))]).fit(train, labels)
    projected = first.transform(query)
    output = second.transform(projected)
    assert type(projected) is type(output) is polars.DataFrame
    head = model.named_steps["knn"]
    np.testing.assert_array_equal(output.columns, head.feature_names_in_)
    vote = None
    if erase:
        vote = BoundVoteOwner(tmp_path, erase=True)
        head.weights = vote.weights
    _check_public_distance_and_evaluation(model, head, query, truth, tmp_path, vote)


def test_direct_polars_conversion_hook_can_submit_work_before_the_tree(inputs, tmp_path, monkeypatch):
    polars = pytest.importorskip("polars")
    train, labels, query, truth = inputs
    model = Pipeline([("scale", StandardScaler().set_output(transform="polars")),
                      ("knn", _knn(tmp_path))]).fit(train, labels)
    head = model.named_steps["knn"]
    head.n_jobs = 2
    calls = []

    def convert(self, *args, **kwargs):
        calls.append(Parallel(n_jobs=2)(delayed(os.getpid)() for _ in range(2)))
        raise ValueError("conversion stopped before the tree query")

    monkeypatch.setattr(polars.DataFrame, "__array__", convert)
    (tmp_path / "armed").touch()
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        with pytest.raises(ValueError, match="conversion stopped"):
            model.predict(query)
        report = evaluate_classifier(model, query, truth)
    assert len(calls) == 2 and all(os.getpid() not in batch for batch in calls)
    assert report["status"] == "failed" and report["error"] == "conversion stopped before the tree query"
    assert FIELD not in report["diagnostics"] and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    assert not list(tmp_path.glob("distance-*"))


@pytest.mark.parametrize("container", ["pandas", "polars"])
@pytest.mark.parametrize(("route", "conversion"), [
    ("grid", "stock"), ("grid", "forward"), ("grid", "fail-work"),
    ("grid", "fail-quiet"), ("grid", "replace"),
    ("random", "fail-work"), ("nested", "fail-work"), ("direct", "fail-work"),
])
def test_public_table_conversion_does_not_locate_a_worker_distance(
        inputs, tmp_path, monkeypatch, request, container, route, conversion):
    """A frame conversion can run a child job before the fitted distance is reached."""
    import json

    tables = pytest.importorskip(container)
    train, labels, query, truth = inputs
    steps = [("scale", StandardScaler().set_output(transform=container))]
    if conversion == "replace":
        # The next scaler consumes the table before the pipeline binds its head.
        steps.append(("again", MinMaxScaler()))
    pipeline = Pipeline([*steps, ("head", _knn(tmp_path))])
    if route == "grid":
        model = GridSearchCV(pipeline, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        winner = model.best_estimator_
    elif route == "random":
        model = RandomizedSearchCV(pipeline, {}, n_iter=1, random_state=4, cv=2,
                                   n_jobs=1, error_score="raise").fit(train, labels)
        winner = model.best_estimator_
    elif route == "nested":
        model = Pipeline([("inner", pipeline)]).fit(train, labels)
        winner = model.named_steps["inner"]
    else:
        model = winner = pipeline.fit(train, labels)
    assert type(winner.named_steps["scale"].transform(query)) is tables.DataFrame
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(train, labels)
    dummy.pipeline, dummy.original = winner, head
    reference_model = DummyClassifier(strategy="prior").fit(train, labels) if conversion == "replace" else model
    reference = evaluate_classifier(reference_model, query, truth)
    assert reference["status"] == "valid"
    head.n_jobs = 2
    tree = head._tree
    tree_before = _distance_calls(tree)
    parent = os.getpid()
    original = tables.DataFrame.__array__
    failure = "table conversion stopped before the fitted distance"
    conversion_calls = []

    def convert(frame, *args, **kwargs):
        children = []
        if conversion != "fail-quiet":
            children = Parallel(n_jobs=2, batch_size=1)(delayed(os.getpid)() for _ in range(2))
        conversion_calls.append(children)
        if conversion in ("fail-work", "fail-quiet"):
            raise ValueError(failure)
        if conversion == "replace":
            winner.steps[-1] = ("head", dummy)
        return original(frame, *args, **kwargs)

    if conversion != "stock":
        monkeypatch.setattr(tables.DataFrame, "__array__", convert)
    (tmp_path / "armed").touch()
    fails = conversion in ("fail-work", "fail-quiet")
    phases = {}
    for phase in ("public", "evaluation"):
        conversion_calls.clear()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
            # Nonempty activity before this call must never qualify quiet failures.
            warm = Parallel(n_jobs=2, batch_size=1)(delayed(os.getpid)() for _ in range(2))
            assert all(pid != parent for pid in warm)
            if phase == "public":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if fails:
                        with pytest.raises(ValueError, match=failure):
                            model.predict(query)
                    else:
                        public_labels = model.predict(query)
                        public_probabilities = model.predict_proba(query)[:, 1]
                public_warnings = [{"category": item.category.__name__, "message": str(item.message)}
                                   for item in caught]
            else:
                report = evaluate_classifier(model, query, truth)
        markers = list(tmp_path.glob("distance-*"))
        trace = {"distance_pids": sorted(int(marker.name.split("-")[1]) for marker in markers),
                 "conversion_batches": [list(batch) for batch in conversion_calls], "warm_pids": warm}
        phases[phase] = trace
        request.node.user_properties.append((phase + "_child_evidence", json.dumps(trace)))
        for marker in markers:
            marker.rename(tmp_path / (phase + "-" + marker.name))
        assert winner.named_steps["head"] is head and head._tree is tree and _distance_calls(tree) == tree_before

    request.node.user_properties.append(("reported_fields", json.dumps({
        "status": report["status"], FIELD: report["diagnostics"].get(FIELD),
        ATTRIBUTION: report["diagnostics"].get(ATTRIBUTION), "error": report.get("error")})))
    for trace in phases.values():
        assert parent not in trace["distance_pids"]
        assert bool(trace["distance_pids"]) == (conversion in ("stock", "forward"))
        batches = trace["conversion_batches"]
        assert bool(batches) == (conversion != "stock")
        assert all(len(batch) == (0 if conversion == "fail-quiet" else 2)
                   and parent not in batch for batch in batches)
    assert len(phases["public"]["conversion_batches"]) == len(phases["evaluation"]["conversion_batches"])
    assert report["warnings"] == public_warnings
    if fails:
        assert report["status"] == "failed" and report["error_type"] == "ValueError" and report["error"] == failure
        assert "metrics" not in report and "predictions" not in report
    else:
        assert report["status"] == ("provisional_worker_warning_coverage" if conversion == "stock" else "valid")
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], public_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], public_probabilities)
        for key in ("predictions", "metrics", "data_sha256", "ranking_score_type"):
            assert report[key] == reference[key]
    assert report["diagnostics"].get(FIELD) == ("potentially_incomplete" if conversion == "stock" else None)
    assert report["diagnostics"].get(ATTRIBUTION) == (
        "unverified" if conversion in ("forward", "fail-work", "replace") else None)


def _prequery_failure_trial(inputs, directory, route, failure, foreign_job, *, evaluate):
    from concurrent.futures import ThreadPoolExecutor
    import sys
    from threading import get_ident

    train, labels, query, truth = inputs
    directory.mkdir()
    vote_calls = []

    def distance(left, right):
        if (directory / "armed").is_file():
            (directory / f"distance-{os.getpid()}").touch()
            if failure == "child-distance":
                raise RuntimeError("held-out child distance failed")
        return np.linalg.norm(left - right)

    def vote(distances):
        vote_calls.append((os.getpid(), distances.shape))
        if failure == "parent-vote":
            warnings.warn("parent reached voting after its neighbors arrived", UserWarning)
            raise RuntimeError("held-out parent vote failed")
        return np.ones_like(distances)

    knn = KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1, metric=distance)
    if route == "direct":
        model = head = knn.fit(train, labels)
    else:
        if route == "search-standard":
            # Raw held-out values are finite. A stock scale division overflows
            # before stock kneighbors rejects its transformed coordinates.
            train = train.copy()
            train[:, 0] *= .01
            query = query.copy()
            query[:, 0] = np.finfo(query.dtype).max
            step = StandardScaler()
        else:
            step = Normalizer()
        model = GridSearchCV(Pipeline([("pre", step), ("knn", knn)]), {},
                             cv=2, n_jobs=1, error_score="raise").fit(train, labels)
        head = model.best_estimator_.named_steps["knn"]
    head.set_params(n_jobs=2, weights=vote)
    if failure == "neighbors":
        head.set_params(n_neighbors=head.n_samples_fit_ + 1)
    elif failure == "feature-width":
        query = query[:, :-1].copy()
    (directory / "armed").touch()

    def independent(backend):
        with parallel_config(backend=backend, n_jobs=2):
            batch = Parallel(n_jobs=2, batch_size=1)
            children = batch(delayed(os.getpid)() for _ in range(2))
        assert backend.parallel is batch and batch._backend is backend
        assert batch._cached_effective_n_jobs == 2 and batch.n_dispatched_tasks == 2
        assert len(children) == 2 and os.getpid() not in children
        return get_ident()

    target = model.predict.__func__.__code__
    caller = get_ident()
    entries, exits, submitters = [], [], []
    with (parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config,
          ThreadPoolExecutor(max_workers=1) as other, np.errstate(over="warn")):
        backend = config["backend"]

        def rendezvous(frame, event, value):
            if frame.f_code is not target or frame.f_locals.get("self") is not model:
                return
            if event == "call":
                entries.append(getattr(backend, "parallel", None))
            elif event == "return":
                # At exceptional exit the original prediction has already
                # unwound its Joblib calls. Its caller's finally is still pending.
                exits.append((value, getattr(backend, "parallel", None)))
                if foreign_job:
                    submitters.append(other.submit(independent, backend).result(timeout=90))

        saved = sys.getprofile()
        sys.setprofile(rendezvous)
        try:
            if evaluate:
                report = evaluate_classifier(model, query, truth)
                error = (report.get("error_type"), report.get("error"))
                observed_warnings = report["warnings"]
            else:
                report = None
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with pytest.raises((ValueError, RuntimeError)) as raised:
                        model.predict(query)
                error = (type(raised.value).__name__, str(raised.value))
                observed_warnings = [{"category": row.category.__name__, "message": str(row.message)}
                                     for row in caught]
        finally:
            sys.setprofile(saved)
    assert len(entries) == len(exits) == 1 and exits[0][0] is None
    assert len(submitters) == int(foreign_job) and caller not in submitters
    if foreign_job:
        assert backend.parallel is not exits[0][1]
    reached_tree = failure in ("child-distance", "parent-vote")
    assert (exits[0][1] is not entries[0]) == reached_tree
    distance_pids = {int(path.name.split("-")[1]) for path in directory.glob("distance-*")}
    assert bool(distance_pids) == reached_tree and os.getpid() not in distance_pids
    assert vote_calls == ([(os.getpid(), (len(query), 3))] if failure == "parent-vote" else [])
    return error, observed_warnings, report


@pytest.mark.parametrize(("route", "failure", "foreign_job"), [
    (route, failure, foreign_job)
    for route in ("direct", "search-normalizer")
    for failure, foreign_job in (("neighbors", False), ("neighbors", True), ("feature-width", True),
                                 ("child-distance", True), ("parent-vote", True))
] + [("search-standard", "nonfinite-projection", True)])
def test_failed_knn_distinguishes_earlier_rejection_from_child_or_vote_error(
        inputs, tmp_path, route, failure, foreign_job):
    native_error, native_warnings, _ = _prequery_failure_trial(
        inputs, tmp_path / "native", route, failure, foreign_job, evaluate=False)
    error, observed_warnings, report = _prequery_failure_trial(
        inputs, tmp_path / "evaluation", route, failure, foreign_job, evaluate=True)
    assert report["status"] == "failed" and error == native_error and observed_warnings == native_warnings
    assert "metrics" not in report and "predictions" not in report
    if failure == "nonfinite-projection":
        assert any(row["category"] == "RuntimeWarning" and "overflow" in row["message"] for row in native_warnings)
    if failure == "parent-vote":
        assert native_warnings == [{"category": "UserWarning",
                                    "message": "parent reached voting after its neighbors arrived"}]
    diagnostics = report["diagnostics"]
    if failure in ("child-distance", "parent-vote"):
        assert diagnostics.get(FIELD) == "potentially_incomplete" and ATTRIBUTION not in diagnostics
    else:
        assert FIELD not in diagnostics
        if foreign_job:
            # Either describe the ambiguous submission or omit the note if
            # the observer can establish that the distance was never queried.
            assert diagnostics.get(ATTRIBUTION) in (None, "unverified")
        else:
            assert ATTRIBUTION not in diagnostics


@pytest.mark.parametrize("route", ["direct", "search-normalizer"])
@pytest.mark.parametrize("jobs", [1, 2], ids=["inline-distance", "worker-distance"])
def test_failed_vote_after_empty_job_preserves_distance_coverage(inputs, tmp_path, route, jobs):
    from joblib import Parallel as JoblibParallel

    train, labels, query, truth = inputs
    parent = os.getpid()
    message = "parent vote failed after its empty job"
    warning = {"category": "UserWarning", "message": "parent vote received its neighbors"}
    observations = []
    for name in ("native", "evaluation"):
        directory = tmp_path / name
        directory.mkdir()
        model = head = _knn(directory)
        if route == "direct":
            head.fit(train, labels)
        else:
            model = GridSearchCV(Pipeline([("pre", Normalizer()), ("knn", head)]), {},
                                 cv=2, n_jobs=1, error_score="raise").fit(train, labels)
            head = model.best_estimator_.named_steps["knn"]
        tree = head._tree
        votes = []

        def weights(distances):
            previous = getattr(backend, "parallel", None)
            if jobs == 2:
                assert previous._backend is backend and previous.n_dispatched_tasks > 0
                assert previous._cached_effective_n_jobs == 2
            empty = JoblibParallel(n_jobs=2)
            assert empty([]) == []
            assert empty is not previous and backend.parallel is empty and empty._backend is backend
            assert empty._cached_effective_n_jobs == 2 and empty.n_dispatched_tasks == 0
            votes.append((os.getpid(), distances.shape, _distance_calls(tree)))
            warnings.warn(warning["message"], UserWarning)
            raise RuntimeError(message)

        head.set_params(n_jobs=jobs, weights=weights)
        before = _distance_calls(tree)
        (directory / "armed").touch()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            backend = config["backend"]
            if name == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with pytest.raises(RuntimeError) as raised:
                        model.predict(query)
                error = (type(raised.value).__name__, str(raised.value))
                messages = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
            else:
                report = evaluate_classifier(model, query, truth)
                assert report["status"] == "failed" and "metrics" not in report and "predictions" not in report
                error = (report.get("error_type"), report.get("error"))
                messages = report["warnings"]
        pids = {int(path.name.split("-")[1]) for path in directory.glob("distance-*")}
        after = _distance_calls(tree)
        assert head._tree is tree and votes == [(parent, (len(query), 3), after)]
        assert error == ("RuntimeError", message)
        if jobs == 2:
            assert pids and parent not in pids and after == before and messages == [warning]
        else:
            assert pids == {parent} and after > before
            assert messages == [{"category": "ConvergenceWarning", "message": "warning from the delegated distance"}, warning]
        observations.append((error, messages, after - before))

    assert observations[0] == observations[1]
    diagnostics = report["diagnostics"]
    assert diagnostics.get(FIELD) == ("potentially_incomplete" if jobs == 2 else None)
    assert ATTRIBUTION not in diagnostics


@pytest.mark.parametrize("lane", ["thread", "timer"])
def test_nested_thread_vote_failure_with_independent_main_thread_job(inputs, tmp_path, lane):
    from concurrent.futures import Future
    from threading import Event, Thread, Timer, get_ident

    from joblib import Parallel as JoblibParallel, delayed as joblib_delayed
    from joblib._parallel_backends import LokyBackend

    train, labels, query, truth = inputs
    main_thread = get_ident()
    observations = {}
    for phase in ("native", "evaluation"):
        directory = tmp_path / phase
        directory.mkdir()
        head = _knn(directory).fit(train, labels)
        head.n_jobs = 2
        _reset_distance_calls(head._tree)
        backend = LokyBackend(nesting_level=1)
        at_vote, job_finished = Event(), Event()
        votes = []

        def vote(distances):
            votes.append((get_ident(), _distance_calls(head._tree), distances.shape))
            at_vote.set()
            assert job_finished.wait(timeout=90)
            warnings.warn("caller reached its vote", UserWarning)
            raise RuntimeError("vote failed after the inline distance")

        head.weights = vote
        (directory / "armed").touch()
        outcome = Future()

        def predict():
            try:
                with parallel_config(backend=backend, n_jobs=2, inner_max_num_threads=1):
                    if phase == "native":
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            with pytest.raises(RuntimeError) as error:
                                head.predict(query)
                        rows = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
                        outcome.set_result((type(error.value).__name__, str(error.value), rows))
                    else:
                        outcome.set_result(evaluate_classifier(head, query, truth))
            except BaseException as exc:
                outcome.set_exception(exc)
            finally:
                at_vote.set()

        prediction_thread = Thread(target=predict) if lane == "thread" else Timer(0, predict)
        prediction_thread.start()
        try:
            assert at_vote.wait(timeout=90)
            if outcome.done():
                outcome.result()
                pytest.fail("Native or evaluated prediction returned before the vote rendezvous")
            with parallel_config(backend=backend, n_jobs=2, inner_max_num_threads=1):
                batch = JoblibParallel(n_jobs=2, batch_size=1)
                pids = batch(joblib_delayed(os.getpid)() for _ in range(2))
            assert backend.parallel is batch and batch._backend is backend
            assert batch._cached_effective_n_jobs == 2 and batch.n_dispatched_tasks == 2
            assert len(pids) == 2 and os.getpid() not in pids
        finally:
            job_finished.set()
            prediction_thread.join(timeout=90)
        assert not prediction_thread.is_alive()
        observations[phase] = outcome.result()
        assert len(votes) == 1 and votes[0][0] == prediction_thread.ident != main_thread
        assert votes[0][1] > 0 and votes[0][2] == (len(query), 3)
        assert {p.name for p in directory.glob("distance-*")} == {f"distance-{os.getpid()}"}

    error_type, message, caught = observations["native"]
    report = observations["evaluation"]
    assert any("nested below threads" in row["message"] for row in caught)
    assert {"category": "ConvergenceWarning", "message": "warning from the delegated distance"} in caught
    assert {"category": "UserWarning", "message": "caller reached its vote"} in caught
    assert report["status"] == "failed" and "predictions" not in report and "metrics" not in report
    assert (report["error_type"], report["error"], report["warnings"]) == (error_type, message, caught)
    assert FIELD not in report["diagnostics"]


def _nested_process_width_trial(mode, root, parent_pid, evaluator_source):
    from multiprocessing import current_process
    from pathlib import Path

    from joblib.externals.loky import process_executor

    assert os.getpid() != parent_pid
    assert str(Path(evaluate_classifier.__code__.co_filename).resolve()) == evaluator_source
    daemon = mode.startswith("daemon-")
    assert current_process().daemon is daemon
    if not daemon:
        assert process_executor._CURRENT_DEPTH > 0
    backend = "loky" if mode == "daemon-loky" else "multiprocessing"
    train, labels, query, truth = inputs.__wrapped__()
    for phase in ("native", "evaluation"):
        directory = Path(root) / phase
        directory.mkdir()
        def distance(left, right):
            if (directory / "armed").is_file():
                (directory / f"distance-{os.getpid()}").touch()
            return np.linalg.norm(left - right)

        head = KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1,
                                    metric=distance).fit(train, labels)
        tree = head._tree
        _reset_distance_calls(tree)
        tree.query(train[:1], k=1)
        seed_count = _distance_calls(tree)
        assert seed_count > 0
        calls = []

        def vote(distances):
            calls.append(_distance_calls(tree))
            _reset_distance_calls(tree)
            tree.query(train[:1], k=1)
            return np.ones_like(distances)

        head.weights = vote
        head.n_jobs = 2
        (directory / "armed").touch()
        with parallel_config(backend=backend, n_jobs=2) as config:
            process_backend = config["backend"]
            previous = getattr(process_backend, "parallel", None)
            if phase == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    expected_labels = head.predict(query)
                    expected_scores = head.predict_proba(query)[:, 1]
                expected_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
                assert any("n_jobs=1" in w["message"] for w in expected_warnings)
            else:
                report = evaluate_classifier(head, query, truth)
            assert getattr(process_backend, "parallel", None) is previous
        assert len(calls) == 2 and all(count > seed_count for count in calls)
        assert _distance_calls(tree) == seed_count
        assert {p.name for p in directory.glob("distance-*")} == {f"distance-{os.getpid()}"}
    assert report["warnings"] == expected_warnings
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
    assert report["status"] == "valid" and FIELD not in report["diagnostics"] and ATTRIBUTION not in report["diagnostics"]


@pytest.mark.parametrize("mode", ["daemon-loky", "daemon-multiprocessing", "multiprocessing-below-loky"])
def test_process_fallback_preserves_restored_positive_counter(tmp_path, mode):
    from multiprocessing import get_context
    from pathlib import Path
    from runpy import run_path

    from joblib import Parallel as JoblibParallel, delayed as joblib_delayed

    # A child can run the same file when pytest or an external probe loaded
    # it by path. Verify its evaluator source before exercising the callback.
    probe = tmp_path / "probe.py"
    probe.write_text(
        "from runpy import run_path\n"
        f"run_path({str(Path(__file__).resolve())!r})['_nested_process_width_trial']("
        f"{mode!r}, {str(tmp_path)!r}, {os.getpid()}, "
        f"{str(Path(evaluate_classifier.__code__.co_filename).resolve())!r})\n"
        f"open({str(tmp_path / 'finished')!r}, 'w').close()\n",
        encoding="utf-8",
    )
    if mode.startswith("daemon-"):
        child = get_context("spawn").Process(target=run_path, args=(str(probe),), daemon=True)
        child.start()
        child.join(timeout=90)
        if child.is_alive():
            child.terminate()
            child.join()
            pytest.fail("Daemonic prediction did not finish")
        assert child.exitcode == 0
    else:
        def run_child():
            run_path(str(probe))

        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
            JoblibParallel(n_jobs=2)([joblib_delayed(run_child)()])
    assert (tmp_path / "finished").is_file()


@pytest.mark.parametrize("vote_job", [False, True], ids=["no-job", "vote-job"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_unknown_width_inline_distance_with_restored_positive_counter(inputs, tmp_path, monkeypatch, vote_job, fail):
    from joblib import Parallel as JoblibParallel, delayed as joblib_delayed, _parallel_backends

    train, labels, query, truth = inputs
    parent = os.getpid()
    resolver_calls = []

    def cpu_count():
        resolver_calls.append(os.getpid())
        return 1

    # Stock negative-width dispatch uses this replaceable CPU resolver.
    # A passive observer cannot call it again to establish its return value.
    monkeypatch.setattr(_parallel_backends, "cpu_count", cpu_count)
    native_resolutions = None
    for phase in ("native", "evaluation"):
        directory = tmp_path / phase
        directory.mkdir()

        def distance(left, right):
            if (directory / "armed").is_file():
                (directory / f"distance-{os.getpid()}").touch()
            return np.linalg.norm(left - right)

        model = KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1, metric=distance,
                                     weights=lambda distances: np.ones_like(distances)).fit(train, labels)
        if not fail and phase == "evaluation":
            serial = evaluate_classifier(model, query, truth)
        tree = model._tree
        _reset_distance_calls(tree)
        tree.query(train[:1], k=1)
        seed = _distance_calls(tree)
        assert seed > 0
        vote_counts = []
        message = "vote restored the caller's distance counter"

        def vote(distances):
            vote_counts.append(_distance_calls(tree))
            assert getattr(backend, "parallel", None) is assignments[-1]
            _reset_distance_calls(tree)
            tree.query(train[:1], k=1)
            assert _distance_calls(tree) == seed
            if vote_job:
                job = JoblibParallel(n_jobs=2, batch_size=1)
                pids = job(joblib_delayed(os.getpid)() for _ in range(2))
                assert len(pids) == 2 and parent not in pids
                assert backend.parallel is job and job._backend is backend
                assert job._cached_effective_n_jobs == 2 and job.n_dispatched_tasks == 2
                assignments.append(job)
            warnings.warn(message, UserWarning)
            if fail:
                raise RuntimeError(message)
            return np.ones_like(distances)

        model.set_params(n_jobs=-1, weights=vote)
        (directory / "armed").touch()
        resolver_calls.clear()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
            backend = config["backend"]
            assignments = [getattr(backend, "parallel", None)]
            if phase == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if fail:
                        with pytest.raises(RuntimeError) as raised:
                            model.predict(query)
                        error = (type(raised.value).__name__, str(raised.value))
                    else:
                        expected_labels = model.predict(query)
                        expected_scores = model.predict_proba(query)[:, 1]
                native_warnings = [{"category": row.category.__name__, "message": str(row.message)} for row in caught]
                native_resolutions = len(resolver_calls)
            else:
                report = evaluate_classifier(model, query, truth)
            assert getattr(backend, "parallel", None) is assignments[-1]
        assert len(vote_counts) == (1 if fail else 2) and all(count > seed for count in vote_counts)
        assert _distance_calls(tree) == seed and native_resolutions == len(resolver_calls) > 0
        assert set(resolver_calls) == {parent}
        assert {p.name for p in directory.glob("distance-*")} == {f"distance-{parent}"}

    assert report["warnings"] == native_warnings
    if fail:
        assert report["status"] == "failed" and (report["error_type"], report["error"]) == error
        assert "predictions" not in report and "metrics" not in report
    else:
        assert report["status"] == "valid"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_scores)
        for key in ("predictions", "metrics", "ranking_score_type", "data_sha256", "prediction_operation"):
            assert report[key] == serial[key]
    assert FIELD not in report["diagnostics"]
    assert report["diagnostics"].get(ATTRIBUTION) == ("unverified" if vote_job else None)


def _raw_polars_data(inputs):
    pl = pytest.importorskip("polars")
    train, labels, query, truth = inputs

    def frame(values):
        return pl.DataFrame({
            "first": values[:, 0], "second": values[:, 1],
            "third": (values[:, 2] * 100).astype(np.int32),
            "fourth": values[:, 3].astype(np.float32),
        })

    return frame(train), labels, frame(query), truth


@pytest.mark.parametrize("route", ["fitted-head", "fitted-scaler"])
@pytest.mark.parametrize("erase", [False, True], ids=["ordinary-vote", "empty-vote"])
def test_raw_numeric_polars_search_preserves_worker_distance(inputs, tmp_path, route, erase):
    train, labels, query, truth = _raw_polars_data(inputs)
    knn = _knn(tmp_path)
    template = knn if route == "fitted-head" else Pipeline([("scale", StandardScaler()), ("head", knn)])
    search = GridSearchCV(template, {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    head = winner if route == "fitted-head" else winner.named_steps["head"]
    assert list(search.feature_names_in_) == query.columns
    vote = BoundVoteOwner(tmp_path, erase=True) if erase else None
    if vote is not None:
        head.weights = vote.weights
    _check_public_distance_and_evaluation(search, head, query, truth, tmp_path, vote)


@pytest.mark.parametrize("outcome", ["forward", "bypass", "fail"])
def test_raw_polars_conversion_preserves_actual_search_behavior(inputs, tmp_path, monkeypatch, outcome):
    pl = pytest.importorskip("polars")
    train, labels, query, truth = _raw_polars_data(inputs)
    search = GridSearchCV(Pipeline([("scale", StandardScaler()), ("head", _knn(tmp_path))]),
                          {}, cv=2, n_jobs=1, error_score="raise").fit(train, labels)
    winner = search.best_estimator_
    head = winner.named_steps["head"]
    dummy = RestoringDummy(strategy="prior").fit(inputs[0], labels)
    dummy.pipeline, dummy.original = winner, head
    reference_model = DummyClassifier(strategy="prior").fit(inputs[0], labels) if outcome == "bypass" else search
    # A positional dummy and the named search have different input hashes.
    reference = evaluate_classifier(reference_model, inputs[2] if outcome == "bypass" else query, truth)
    head.n_jobs = 2
    tree = head._tree
    before = _distance_calls(tree)
    original = pl.DataFrame.__array__
    calls = []
    message = "raw Polars conversion stopped before the stored KNN"

    def convert(frame, *args, **kwargs):
        # The evaluator validates the caller's source before preparing private
        # inputs. Run the hook only on a prediction's own frame in both trials.
        if frame is not query:
            children = Parallel(n_jobs=2, batch_size=1)(delayed(os.getpid)() for _ in range(2))
            calls.append(children)
            if outcome == "fail":
                raise ValueError(message)
            if outcome == "bypass":
                winner.steps[-1] = ("head", dummy)
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "__array__", convert)
    (tmp_path / "armed").touch()
    phase_calls = []
    for phase in ("native", "evaluated"):
        calls.clear()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
            if phase == "native":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if outcome == "fail":
                        with pytest.raises(ValueError, match=message):
                            search.predict(query.clone())
                    else:
                        native_labels = search.predict(query.clone())
                        native_scores = search.predict_proba(query.clone())[:, 1]
                native_warnings = [{"category": row.category.__name__, "message": str(row.message)} for row in caught]
            else:
                report = evaluate_classifier(search, query, truth)
        markers = list(tmp_path.glob("distance-*"))
        pids = {int(path.name.split("-")[1]) for path in markers}
        assert bool(pids) == (outcome == "forward") and os.getpid() not in pids
        assert calls and all(len(children) == 2 and os.getpid() not in children for children in calls)
        assert winner.named_steps["head"] is head and head._tree is tree and _distance_calls(tree) == before
        phase_calls.append(len(calls))
        for path in markers:
            path.rename(tmp_path / (phase + "-" + path.name))

    assert phase_calls[0] == phase_calls[1]
    assert report["warnings"] == native_warnings
    assert FIELD not in report["diagnostics"] and report["diagnostics"].get(ATTRIBUTION) == "unverified"
    if outcome == "fail":
        assert report["status"] == "failed" and (report["error_type"], report["error"]) == ("ValueError", message)
        assert "metrics" not in report and "predictions" not in report
    else:
        assert report["status"] == "valid"
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], native_labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], native_scores)
        assert report["metrics"] == reference["metrics"] and report["predictions"] == reference["predictions"]


def test_raw_polars_schema_observation_avoids_registered_extension_callbacks(request):
    import json

    pl = pytest.importorskip("polars")
    from supervised_nmf import evaluation

    if not hasattr(pl, "BaseExtension"):
        pytest.skip("This version of Polars predates registered extension types.")
    name = "snmf.raw_query_control"
    calls = []

    class NumericLookingExtension(pl.BaseExtension):
        @classmethod
        def ext_from_params(cls, name, storage, metadata):
            calls.append("construct")
            return super().ext_from_params(name, storage, metadata)

        def _string_repr(self):
            calls.append("format")
            return "f64"

    pl.register_extension_type(name, NumericLookingExtension)
    try:
        dtype = NumericLookingExtension(name, pl.Float64)
        series = pl.Series("wrapped", [1.0, 2.0]).ext.to(dtype)
        mixed = pl.DataFrame([series, pl.Series("ordinary", [2, 3])])
        # Observe the unfiltered native metadata operations independently.
        # The selectable predicate must avoid both extension entry points.
        calls.clear()
        stored = mixed._df.dtypes()
        assert isinstance(stored[0], NumericLookingExtension)
        construction = calls.copy()
        calls.clear()
        displayed = mixed._df.dtype_strings()
        request.node.user_properties.append(("native_extension_metadata", json.dumps({
            "dtypes": construction, "dtype_strings": calls.copy(), "display": displayed})))
        assert stored[0]._string_repr() == "f64"
        calls.clear()
        recognize = getattr(evaluation, "_plain_raw_polars_query", None)
        if recognize is not None:
            assert recognize(mixed) is False
            assert calls == []
    finally:
        pl.unregister_extension_type(name)


def _scheduler_audit_cases():
    import sys
    from importlib.util import find_spec

    targets = ["current_process", "daemon", "cpu_count", "_cpu_count_user",
               "_cpu_count_affinity", "_cpu_count_cgroup", "in_main_thread"]
    if sys.platform == "win32" and find_spec("psutil") is not None:
        targets += ["psutil_public_affinity", "psutil_platform_wrapper", "psutil_platform_getter"]
    return targets + ["cold-" + target for target in targets]


def _arm_scheduler_audit(target_name):
    import multiprocessing.process as process
    import sys
    from joblib import _parallel_backends as backends
    from joblib.externals.loky.backend import context

    targets = {"current_process": process.current_process, "daemon": process.BaseProcess.daemon.fget,
               "cpu_count": backends.cpu_count, "_cpu_count_user": context._cpu_count_user,
               "_cpu_count_affinity": context._cpu_count_affinity, "_cpu_count_cgroup": context._cpu_count_cgroup,
               "in_main_thread": backends.ParallelBackendBase.in_main_thread}
    if target_name.startswith("psutil_"):
        import psutil
        from psutil import _pswindows

        wrapper = _pswindows.Process.cpu_affinity_get
        targets.update(psutil_public_affinity=psutil.Process.cpu_affinity, psutil_platform_wrapper=wrapper,
                       psutil_platform_getter=wrapper.__wrapped__)
    target = targets[target_name]
    state = {"phase": "control", "blocked": []}

    def reject_code_read(event, args):
        phase = state["phase"]
        if (phase is not None and event == "object.__getattr__" and args[0] is target
                and args[1] == "__code__"):
            state["blocked"].append(phase)
            raise PermissionError("application refuses inspection of " + target_name)

    sys.addaudithook(reject_code_read)
    try:
        target.__code__
    except PermissionError:
        pass
    assert state["blocked"] == ["control"]
    state["blocked"].clear()
    state["phase"] = None
    return state


def _scheduler_audit_trial(target_name, state):
    import math
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident
    from joblib._parallel_backends import LokyBackend

    train, labels, query, truth = inputs.__wrapped__()
    head = KNeighborsClassifier(algorithm="ball_tree", n_neighbors=3, n_jobs=1, metric=math.dist).fit(train, labels)
    tree = head._tree
    votes = []
    outcome = "success"

    def vote(distances):
        votes.append((state["phase"], os.getpid(), get_ident(), distances.copy()))
        warnings.warn("calling-process vote", UserWarning)
        if outcome == "failure":
            raise ValueError("vote refused")
        return np.ones_like(distances)

    head.weights = vote
    reference = evaluate_classifier(head, query, truth)
    nested = target_name == "in_main_thread" or target_name.startswith("psutil_")
    head.n_jobs = 2 if target_name == "in_main_thread" else -1
    os.environ["LOKY_MAX_CPU_COUNT"] = "2" if nested else "1"
    main_ident = get_ident()

    def compare():
        nonlocal outcome
        assert (get_ident() != main_ident) == nested
        for outcome in ("success", "failure"):
            votes.clear()
            backend = LokyBackend(nesting_level=1 if nested else 0)
            deltas = {}
            with parallel_config(backend=backend, n_jobs=2, inner_max_num_threads=1):
                previous = getattr(backend, "parallel", None)
                before = _distance_calls(tree)
                state["phase"] = "native"
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        if outcome == "success":
                            expected = head.predict(query), head.predict_proba(query)[:, 1]
                        else:
                            with pytest.raises(ValueError, match="^vote refused$"):
                                head.predict(query)
                finally:
                    state["phase"] = None
                deltas["native"] = _distance_calls(tree) - before
                assert getattr(backend, "parallel", None) is previous
                before = _distance_calls(tree)
                state["phase"] = "evaluation"
                try:
                    report = evaluate_classifier(head, query, truth)
                finally:
                    state["phase"] = None
                deltas["evaluation"] = _distance_calls(tree) - before
                assert getattr(backend, "parallel", None) is previous

            # Cold import can decline an optional audited declaration. No
            # prediction may trigger the application's denial, even on failure.
            assert all(phase == "import" for phase in state["blocked"]), (
                target_name, outcome, state["blocked"], report.get("error"))
            assert deltas["native"] == deltas["evaluation"] > 0
            calls = 2 if outcome == "success" else 1
            assert [p for p, _, _, _ in votes] == ["native"] * calls + ["evaluation"] * calls
            assert all(pid == os.getpid() and ident == get_ident() for _, pid, ident, _ in votes)
            for (_, _, _, native), (_, _, _, evaluated) in zip(votes[:calls], votes[calls:]):
                np.testing.assert_array_equal(native, evaluated)
            messages = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
            assert sum(w["message"] == "calling-process vote" for w in messages) == calls
            if nested:
                assert any("n_jobs=1" in w["message"] for w in messages)
            assert report["warnings"] == messages
            assert FIELD not in report["diagnostics"] and ATTRIBUTION not in report["diagnostics"]
            if outcome == "success":
                assert report["status"] == "valid" and report["metrics"] == reference["metrics"]
                np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected[0])
                np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected[1])
            else:
                assert (report["status"], report["error_type"], report["error"]) == ("failed", "ValueError", "vote refused")
                assert "metrics" not in report and "predictions" not in report

    if nested:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(compare).result(timeout=90)
    else:
        compare()


@pytest.mark.parametrize("target", _scheduler_audit_cases())
def test_process_fallback_observer_preserves_application_audit_policy(target):
    from inspect import getsource
    from pathlib import Path
    import subprocess
    import sys

    # Each policy lives in a single-use interpreter. For a cold policy, load
    # sklearn first and arm the hook before importing the package under review.
    source = Path(evaluate_classifier.__code__.co_filename).resolve()
    code = getsource(_arm_scheduler_audit) + """
from pathlib import Path
from runpy import run_path
import sys
from sklearn.neighbors import KNeighborsClassifier

case = sys.argv[3]
name = case.removeprefix("cold-")
assert "supervised_nmf" not in sys.modules
state = None
if name != case:
    state = _arm_scheduler_audit(name)
    state["phase"] = "import"
scope = run_path(sys.argv[1])
assert Path(scope["evaluate_classifier"].__code__.co_filename).resolve() == Path(sys.argv[2])
if state is None:
    state = _arm_scheduler_audit(name)
state["phase"] = None
scope["_scheduler_audit_trial"](name, state)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(source.parents[1]), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", "-s", "-c", code, str(Path(__file__).resolve()), str(source), target],
                   env=env, check=True, timeout=120)


def _scaler_prefix_audit_trial():
    import math
    import sys

    train, labels, query, truth = inputs.__wrapped__()
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("head", KNeighborsClassifier(algorithm="ball_tree", metric=math.dist, n_jobs=1)),
    ])
    search = GridSearchCV(pipeline, {"head__n_neighbors": [3]}, cv=2, n_jobs=1).fit(train, labels)
    winner = search.best_estimator_
    scaler = winner.named_steps["scale"]
    head = winner.named_steps["head"]
    tree = head._tree
    selected = (search.best_index_, dict(search.best_params_), search.best_score_)
    phase = None
    outcome = "success"
    votes = []
    raised = []

    def vote(distances):
        votes.append((phase, os.getpid()))
        warnings.warn("held-out scaler search vote", UserWarning)
        if outcome == "failure":
            error = ValueError("scaler search vote refused")
            raised.append(error)
            raise error
        return np.ones_like(distances)

    head.weights = vote
    serial = evaluate_classifier(search, query, truth)
    assert serial["status"] == "valid"
    head.n_jobs = 2
    target = StandardScaler.transform.__wrapped__
    assert scaler.transform.__func__.__wrapped__ is target
    blocked = []

    def audit(event, args):
        if (phase is not None and event == "object.__getattr__"
                and args[0] is target and args[1] == "__code__"):
            blocked.append(phase)
            raise PermissionError("application declines inspection of the StandardScaler transform body")

    sys.addaudithook(audit)
    phase = "hook control"
    with pytest.raises(PermissionError, match="StandardScaler transform body"):
        target.__code__
    phase = None
    assert blocked == ["hook control"]
    blocked.clear()

    for outcome in ("success", "failure"):
        votes.clear()
        raised.clear()
        with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                phase = "native"
                if outcome == "success":
                    expected_labels = search.predict(query)
                    expected_proba = search.predict_proba(query)[:, 1]
                else:
                    with pytest.raises(ValueError, match="^scaler search vote refused$") as native:
                        search.predict(query)
                    assert raised == [native.value]
                phase = None
            phase = "evaluation"
            report = evaluate_classifier(search, query, truth)
            phase = None

        count = 2 if outcome == "success" else 1
        assert votes == [(name, os.getpid()) for name in ("native", "evaluation") for _ in range(count)], (
            outcome, votes, blocked, report.get("error"))
        expected_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
        assert expected_warnings == [{"category": "UserWarning", "message": "held-out scaler search vote"}] * count
        assert report["warnings"] == expected_warnings
        assert report["data_sha256"] == serial["data_sha256"]
        assert report["diagnostics"].get(FIELD) == "potentially_incomplete"
        assert ATTRIBUTION not in report["diagnostics"]
        assert (search.best_estimator_ is winner and winner.named_steps["scale"] is scaler
                and winner.named_steps["head"] is head and head._tree is tree and head.metric is math.dist)
        assert (search.best_index_, search.best_params_, search.best_score_) == selected
        if outcome == "success":
            assert report["status"] == "provisional_worker_warning_coverage"
            for key in ("predictions", "metrics", "prediction_operation", "ranking_score_type"):
                assert report[key] == serial[key]
            np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
            np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], expected_proba)
        else:
            assert len(raised) == 2 and raised[0] is native.value
            assert (report["status"], report["error_type"], report["error"]) == (
                "failed", type(raised[1]).__name__, str(raised[1]))
            assert "metrics" not in report and "predictions" not in report
        assert blocked == [], (outcome, blocked)


def test_stock_scaler_search_preserves_application_audit_policy():
    from pathlib import Path
    import subprocess
    import sys

    # An audit hook persists until interpreter exit. The child verifies it
    # imports the same evaluator as the parent test before fitting the search.
    source = Path(evaluate_classifier.__code__.co_filename).resolve()
    code = (
        "from pathlib import Path\nfrom runpy import run_path\nimport sys\n"
        "scope = run_path(sys.argv[1])\n"
        "assert Path(scope['evaluate_classifier'].__code__.co_filename).resolve() == Path(sys.argv[2])\n"
        "scope['_scaler_prefix_audit_trial']()\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(source.parents[1]), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", "-s", "-c", code, str(Path(__file__).resolve()), str(source)],
                   env=env, check=True)
