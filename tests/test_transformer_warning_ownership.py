"""Warning ownership of standalone classifier getters and exported transformers."""
from concurrent.futures import ThreadPoolExecutor
import pickle
import sys
from threading import Event
import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import ClassNamePrefixFeaturesOutMixin, TransformerMixin
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import BinaryScreening, ConcurrentOperationError, FeatureSPA, NMFClassifier
from supervised_nmf._concurrency import warning_state_guard
from supervised_nmf.evaluation import evaluate_classifier


SHARED_WARNINGS = not getattr(sys.flags, "context_aware_warnings", False)
CALLER_WARNING = "standalone transformer callback"


class _TagObserver:
    def observe(self, hook):
        pass

    def __sklearn_tags__(self):
        self.observe("tags")
        return super().__sklearn_tags__()


class _Classifier(_TagObserver, NMFClassifier):
    pass


class _SPA(_TagObserver, FeatureSPA):
    def __getattribute__(self, name):
        # FeatureSPA.fit_transform resolves the delegated fit before it runs.
        if name == "fit":
            super().__getattribute__("observe")("fit lookup")
        return super().__getattribute__(name)

    def _fit_anchors(self, X):
        self.observe("anchor fit")
        return super()._fit_anchors(X)


class _Screen(_TagObserver, BinaryScreening):
    def _validate_settings(self):
        self.observe("screen settings")
        return super()._validate_settings()


@pytest.fixture
def data():
    rng = np.random.default_rng(932)
    weights = rng.uniform(.1, 2., (48, 3))
    basis = np.column_stack((np.eye(3), rng.uniform(.1, .5, (3, 9))))
    X = weights @ basis + rng.uniform(0., .001, (48, 12))
    return X, (weights[:, 0] > np.median(weights[:, 0])).astype(int)


def _fit_model(kind, X, y):
    if kind is _Classifier:
        model = kind(classifier="logistic", screening="none", random_state=21)
    elif kind is _SPA:
        model = kind(n_components=2, projection_workers=1)
    else:
        model = kind(score_threshold=0.)
    return model.fit(X, y)


def _evaluator(X, y, *, warns=False):
    # The one-iteration CD projection produces a real ConvergenceWarning.
    model = NMFClassifier(solver="cd" if warns else "spa", classifier="logistic",
                          screening="none", n_components=3, max_iter=1 if warns else 300,
                          projection_workers=1, random_state=21)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(X, y)


def _call(model, method, X, y):
    with config_context(enable_metadata_routing=True):
        operation = getattr(model, method)
        if method in ("fit", "fit_transform"):
            return operation(X, y)
        if method == "get_support":
            return operation(indices=True)
        if method == "get_feature_names_out":
            return operation()
        if method == "inverse_transform":
            return operation(model.fit_coordinates_)
        return operation(X)


CASES = [
    (_Classifier, "get_support", "tags"),
    (_Classifier, "get_feature_names_out", "tags"),
    (_SPA, "fit", "anchor fit"),
    (_SPA, "transform", "tags"),
    (_SPA, "fit_transform", "fit lookup"),
    (_SPA, "inverse_transform", "tags"),
    (_Screen, "fit", "screen settings"),
    (_Screen, "transform", "tags"),
    (_Screen, "get_support", "tags"),
    (_Screen, "get_feature_names_out", "tags"),
]


def _check_output(model, actual, expected):
    if expected is model:
        assert actual is model
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind,method,hook", CASES)
def test_foreign_evaluation_rejects_before_standalone_callback(data, kind, method, hook):
    X, y = data
    model = _fit_model(kind, X, y)
    expected = _call(model, method, X, y)
    learned = {key: value for key, value in vars(model).items() if key.endswith("_")}
    arrays = {key: value.copy() for key, value in learned.items() if isinstance(value, np.ndarray)}
    warned = method == "get_feature_names_out"
    owner = _evaluator(X, y, warns=warned)
    control = evaluate_classifier(owner, X, y, threads=1)
    assert control["status"] == ("provisional_nonconvergence" if warned else "valid")
    assert bool(control["warnings"]) == warned
    project = owner.decomposition_.transform
    entered, release = Event(), Event()

    def pause(query):
        entered.set()
        assert release.wait(15)
        return project(query)

    calls = []

    def observe(name):
        if name == hook:
            calls.append(name)
            warnings.warn(CALLER_WARNING, ConvergenceWarning)

    model.observe = observe
    owner.decomposition_.transform = pause
    with warnings.catch_warnings(), ThreadPoolExecutor(max_workers=1) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        pending = pool.submit(evaluate_classifier, owner, X, y, threads=1)
        try:
            assert entered.wait(15)
            if SHARED_WARNINGS:
                with pytest.raises(ConcurrentOperationError):
                    _call(model, method, X, y)
                assert calls == []
                assert {key for key in vars(model) if key.endswith("_")} == learned.keys()
                for key, value in learned.items():
                    assert vars(model)[key] is value
                for key, value in arrays.items():
                    np.testing.assert_array_equal(vars(model)[key], value)
            else:
                with pytest.raises(ConvergenceWarning, match=CALLER_WARNING):
                    _call(model, method, X, y)
                assert calls == [hook]
        finally:
            release.set()
        report = pending.result(timeout=15)
        with pytest.raises(ConvergenceWarning, match=CALLER_WARNING):
            _call(model, method, X, y)
    assert report["warnings"] == control["warnings"]
    assert report["status"] == control["status"]
    assert report["diagnostics"]["last_transform_converged"] == control["diagnostics"]["last_transform_converged"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], control["predictions"]["predicted_labels"])
    calls.clear()
    with pytest.warns(ConvergenceWarning, match=CALLER_WARNING) as delivered:
        actual = _call(model, method, X, y)
    assert [str(item.message) for item in delivered] == [CALLER_WARNING] * len(calls)
    _check_output(model, actual, expected)


def _run_while_owner_paused(model, method, hook, X, y, evaluator, evaluation_X, *, pause_at=1):
    entered, release = Event(), Event()
    calls = []

    def observe(name):
        if name == hook:
            calls.append(name)
            if len(calls) == pause_at:
                entered.set()
                assert release.wait(15)
                warnings.warn(CALLER_WARNING, ConvergenceWarning)

    def run_owner():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = _call(model, method, X, y)
        return result, [str(item.message) for item in caught]

    model.observe = observe
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(run_owner)
        try:
            assert entered.wait(15)
            if SHARED_WARNINGS:
                with pytest.raises(ConcurrentOperationError):
                    evaluate_classifier(evaluator, evaluation_X, y, threads=1)
            else:
                assert evaluate_classifier(evaluator, evaluation_X, y, threads=1)["status"] == "valid"
        finally:
            release.set()
        result, messages = pending.result(timeout=15)
    assert messages == [CALLER_WARNING]
    retry = evaluate_classifier(evaluator, evaluation_X, y, threads=1)
    assert retry["status"] == "valid" and retry["warnings"] == []
    return result


@pytest.mark.parametrize("kind,method,hook", CASES)
def test_standalone_callback_owns_warnings_during_foreign_evaluation(data, kind, method, hook):
    X, y = data
    model = _fit_model(kind, X, y)
    expected = _call(model, method, X, y)
    actual = _run_while_owner_paused(model, method, hook, X, y, _evaluator(X, y), X)
    _check_output(model, actual, expected)


@pytest.mark.parametrize("kind,method", [
    (_SPA, "transform"), (_SPA, "fit_transform"), (_Screen, "transform"),
])
def test_final_pandas_output_callback_retains_ownership(data, kind, method):
    pd = pytest.importorskip("pandas")
    X, y = data
    frame = pd.DataFrame(X, columns=[f"gene{i}" for i in range(X.shape[1])], index=np.arange(len(X))[::-1])
    model = _fit_model(kind, frame, y).set_output(transform="pandas")
    names = model.get_feature_names_out

    def output_names(*args, **kwargs):
        model.observe("output names")
        return names(*args, **kwargs)

    model.get_feature_names_out = output_names
    calls = []
    model.observe = calls.append
    expected = _call(model, method, frame, y)
    last = calls.count("output names")
    assert last > 0 and expected.index.equals(frame.index)
    # Pause the last adapter callback, after any nested fit or transform has returned.
    actual = _run_while_owner_paused(model, method, "output names", frame, y, _evaluator(X, y), X,
                                     pause_at=last)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("kind,declaring,method", [
    (BinaryScreening, TransformerMixin, "fit_transform"),
    (FeatureSPA, ClassNamePrefixFeaturesOutMixin, "get_feature_names_out"),
])
def test_sklearn_methods_keep_native_class_and_bound_lookup(kind, declaring, method):
    class Child(kind):
        pass

    model = Child()
    original = getattr(declaring, method)
    assert method not in vars(kind)
    assert getattr(kind, method) is original
    assert pickle.loads(pickle.dumps(getattr(kind, method))) is original
    for bound in (getattr(model, method), getattr(super(Child, model), method)):
        assert bound.__self__ is model
        assert bound.__func__ is original


@pytest.mark.parametrize("route,on_class", [
    ("stock", False), ("stock", True),
    ("trailing", False), ("trailing", True),
    ("fallback", False), ("fallback_after_miss", False),
])
def test_classifier_name_lookup_owns_descriptor_callbacks(route, on_class):
    name = "get_feature_names_out"
    token = object()
    observe = lambda: None

    if route == "stock":
        class Meta(type(NMFClassifier)):
            def __getattribute__(cls, key):
                if key == "__mro__":
                    observe()
                return super().__getattribute__(key)

        class Model(NMFClassifier, metaclass=Meta):
            pass
    elif route == "trailing":
        class Provider:
            def __get__(self, instance, owner):
                observe()
                return token

            def __set__(self, instance, value):
                raise AttributeError(name)

        class Right:
            get_feature_names_out = Provider()

        class Left(NMFClassifier):
            pass

        class Model(Left, Right):
            pass

        # The package's route on Model must bind a provider inserted later.
        Left.get_feature_names_out = Provider()
    elif route == "fallback":
        class Model(NMFClassifier, auto_wrap_output_keys=("transform",)):
            def __getattribute__(self, key):
                if str.__eq__(name, key) is True:
                    observe()
                    return token
                return super().__getattribute__(key)
    else:
        class Model(NMFClassifier, auto_wrap_output_keys=("transform",)):
            def __getattr__(self, key):
                if key == name:
                    observe()
                raise AttributeError(key)

    model = Model()
    target = Model if on_class else model
    reference = getattr(target, name)
    calls = []

    def warn():
        calls.append(name)
        warnings.warn(CALLER_WARNING, ConvergenceWarning)

    def take_guard():
        with warning_state_guard():
            return True

    with ThreadPoolExecutor(max_workers=1) as pool:
        observe = warn
        with warning_state_guard():
            if SHARED_WARNINGS:
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(getattr, target, name).result(timeout=15)
                assert calls == []

        def competing_callback():
            if SHARED_WARNINGS:
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(take_guard).result(timeout=15)
            else:
                assert pool.submit(take_guard).result(timeout=15)
            warn()

        observe = competing_callback
        with pytest.warns(ConvergenceWarning, match=CALLER_WARNING):
            actual = getattr(target, name)
    assert calls
    if route in ("stock", "fallback_after_miss") and not on_class:
        assert actual.__self__ is model
        assert actual.__func__ is reference.__func__
    else:
        assert actual is reference


def test_classifier_name_fallback_allows_unrelated_attribute_lookup():
    missing = AttributeError("missing getter argument")

    class Key(str):
        def __eq__(self, other):
            raise AssertionError("unrelated key compared by the fallback")

        __hash__ = str.__hash__

    class Model(NMFClassifier, auto_wrap_output_keys=("transform",)):
        value = object()

        def __getattribute__(self, key):
            if isinstance(key, Key):
                return type(self).value
            if key == "missing":
                raise missing
            return super().__getattribute__(key)

    model = Model()
    with ThreadPoolExecutor(max_workers=1) as pool, warning_state_guard():
        assert pool.submit(getattr, model, Key("value")).result(timeout=15) is Model.value
        with pytest.raises(AttributeError) as caught:
            pool.submit(getattr, model, "missing").result(timeout=15)
        assert caught.value is missing


@pytest.mark.parametrize("spelling", ["unrelated", "get_feature_names_out"])
@pytest.mark.parametrize("use_stock_names", [False, True])
def test_classifier_key_comparison_after_attribute_error_keeps_ownership(spelling, use_stock_names):
    missing = AttributeError("custom lookup declined")
    lookups, comparisons = [], []
    during_comparison = lambda: None

    class Key(str):
        def __ne__(self, other):
            assert other == "get_feature_names_out"
            comparisons.append(self)
            during_comparison()
            warnings.warn(CALLER_WARNING, ConvergenceWarning)
            return not use_stock_names

    class Model(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def __getattribute__(self, key):
            if isinstance(key, Key):
                lookups.append(key)
                raise missing
            return super().__getattribute__(key)

    model, key = Model(), Key(spelling)

    def take_guard():
        with warning_state_guard():
            return True

    with ThreadPoolExecutor(max_workers=1) as pool:
        if SHARED_WARNINGS:
            with warning_state_guard(), pytest.raises(ConcurrentOperationError):
                pool.submit(getattr, model, key).result(timeout=15)
            assert comparisons == []
            assert lookups == ([key] if spelling == "unrelated" else [])
            lookups.clear()

        def during_comparison():
            if SHARED_WARNINGS:
                with pytest.raises(ConcurrentOperationError):
                    pool.submit(take_guard).result(timeout=15)
            else:
                assert pool.submit(take_guard).result(timeout=15)

        with pytest.warns(ConvergenceWarning, match=CALLER_WARNING):
            if use_stock_names:
                result = getattr(model, key)
                assert result.__self__ is model
                assert result.__func__ is NMFClassifier.get_feature_names_out
            else:
                with pytest.raises(AttributeError) as caught:
                    getattr(model, key)
                assert caught.value is missing
    assert lookups == comparisons == [key]


def test_downstream_data_descriptor_keeps_precedence_over_instance_shadow(data):
    class Provider:
        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            return lambda *args: (self, instance, args)

        def __set__(self, instance, value):
            instance.assigned_by_provider = self.name
            vars(instance)[self.name] = value

        def __set_name__(self, owner, name):
            self.name = name

    class ComponentNames(ClassNamePrefixFeaturesOutMixin):
        get_feature_names_out = Provider()

    # Disable output wrapping here so the provider remains a data descriptor.
    class TrainingRepresentation(TransformerMixin, auto_wrap_output_keys=None):
        fit_transform = Provider()

    class CustomSPA(FeatureSPA, ComponentNames):
        pass

    class CustomScreen(BinaryScreening, TrainingRepresentation):
        pass

    def replacement(self, value):
        return self, value

    X, y = data
    spa = CustomSPA().fit(X)
    cases = [
        (spa, ComponentNames, "get_feature_names_out", (),
         ClassNamePrefixFeaturesOutMixin.get_feature_names_out(spa)),
        (CustomScreen(score_threshold=0.), TrainingRepresentation, "fit_transform", (X, y),
         BinaryScreening(score_threshold=0.).fit(X, y).transform(X)),
    ]
    for model, declaring, name, args, stock_result in cases:
        via_super = super(type(model), model)
        original = vars(declaring)[name]
        assert getattr(model, name)(21) == (original, model, (21,))
        shadow = object()
        setattr(model, name, shadow)
        assert model.assigned_by_provider == name
        assert vars(model)[name] is shadow
        assert getattr(model, name)(42) == (original, model, (42,))

        setattr(declaring, name, replacement)
        assert getattr(model, name) is shadow
        assert getattr(via_super, name)(7) == (model, 7)

        delattr(declaring, name)
        assert getattr(model, name) is shadow
        np.testing.assert_array_equal(getattr(via_super, name)(*args), stock_result)
        delattr(model, name)
        np.testing.assert_array_equal(getattr(model, name)(*args), stock_result)

        setattr(model, name, shadow)
        late = Provider()
        late.__set_name__(declaring, name)
        setattr(declaring, name, late)
        for owner in (model, via_super):
            assert getattr(owner, name)(9) == (late, model, (9,))
