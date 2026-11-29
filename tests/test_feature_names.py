"""The fitted input schema belongs to each estimator consuming raw columns."""

from concurrent.futures import ThreadPoolExecutor
import pickle
import sys
import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import ClassNamePrefixFeaturesOutMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from supervised_nmf import BinaryScreening, ConcurrentOperationError, FeatureSPA, NMFClassifier
from supervised_nmf import _feature_names
from supervised_nmf.classifier import _record_warnings
from supervised_nmf.evaluation import calibration_search, evaluate_classifier


@pytest.fixture
def named_problem():
    pd = pytest.importorskip("pandas")
    y = np.arange(24) % 2
    X = np.random.default_rng(317).uniform(0.1, 1.1, (len(y), 5))
    X[:, :2] += y[:, None] * [1.5, 2.0]
    X[:, 2] = 0.5
    return pd.DataFrame(X, columns=["A", "B", "constant", "β", "tail"],
                        index=100 + np.arange(len(y))), y


@pytest.mark.parametrize("template", [
    BinaryScreening(score_threshold=0.0),
    FeatureSPA(n_components=2),
    NMFClassifier(n_components=2, score_threshold=0.0, random_state=3),
])
def test_named_transform_and_refit(template, named_problem):
    X, y = named_problem
    model = clone(template).fit(X, y)
    control = clone(template).fit(X.to_numpy(), y)
    np.testing.assert_array_equal(model.feature_names_in_, X.columns)
    np.testing.assert_allclose(model.transform(X), control.transform(X.to_numpy()))
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(clone(restored), "feature_names_in_")
    for bad in (X.iloc[:, ::-1], X.rename(columns={"A": "unseen"}),
                X.iloc[:, :-1], X.assign(extra=1)):
        with pytest.raises(ValueError, match="feature names"):
            restored.transform(bad)
    with pytest.warns(UserWarning, match="feature names"):
        restored.transform(X.to_numpy())
    with pytest.raises(ValueError):
        model.fit(-X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    assert not hasattr(model, "feature_names_in_")

    with pytest.raises((ValueError, TypeError)):
        model.fit(X.set_axis(["A", "A", "C", "D", "E"], axis=1), y)
    with pytest.raises(TypeError):
        model.fit(X.set_axis(["A", 1, 2, 3, 4], axis=1), y)
    model.fit(X.set_axis(range(X.shape[1]), axis=1), y)
    assert not hasattr(model, "feature_names_in_")
    with pytest.warns(UserWarning, match="feature names"):
        model.transform(X)


@pytest.mark.skipif(getattr(sys.flags, "context_aware_warnings", False),
                    reason="Requires process-wide Python warning capture")
@pytest.mark.parametrize("template", [
    BinaryScreening(score_threshold=0.0),
    FeatureSPA(n_components=2),
    NMFClassifier(n_components=2, score_threshold=0.0, random_state=3),
])
def test_competing_transform_cannot_deliver_column_warning_to_owner(template, named_problem):
    X, y = named_problem
    model = clone(template).fit(X, y)
    query = X.to_numpy()
    with ThreadPoolExecutor(max_workers=1) as worker, warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ConcurrentOperationError):
            _record_warnings(lambda: worker.submit(model.transform, query).result(timeout=5))
    assert not seen
    with pytest.warns(UserWarning, match="feature names"):
        np.testing.assert_allclose(model.transform(query), model.transform(X))


def test_classifier_joint_prediction_and_fitted_screening(named_problem):
    X, y = named_problem
    template = NMFClassifier(n_components=2, score_threshold=0.0, n_neighbors=3,
                             random_state=3)
    model = template.fit(X, y)
    labels, probabilities = model.predict_with_probabilities(X)
    np.testing.assert_array_equal(labels, model.predict(X))
    np.testing.assert_array_equal(probabilities, model.predict_proba(X))
    for method in (model.predict, model.predict_proba, model.predict_with_probabilities,
                   model.selector_.transform):
        with pytest.raises(ValueError, match="feature names"):
            method(X.iloc[:, ::-1])
    wanted_names = np.asarray(X.columns)[model.get_support()]
    np.testing.assert_array_equal(model.selector_.get_feature_names_out(), wanted_names)
    with pytest.raises(ValueError, match="input_features"):
        model.selector_.get_feature_names_out(X.columns[::-1])
    np.testing.assert_array_equal(model.get_feature_names_out(X.columns), ["nmfclassifier0", "nmfclassifier1"])
    for wrong_names in (X.columns[::-1], X.columns[:-1], wanted_names):
        with pytest.raises(ValueError, match="input_features"):
            model.get_feature_names_out(wrong_names)
    assert not np.shares_memory(model.selector_.feature_names_in_, model.feature_names_in_)

    # A caller-owned cached selector must retain its original fitted schema.
    donor = BinaryScreening(score_threshold=0.0).fit(X.to_numpy(), y)
    cached = clone(template)._fit_with_screening(X, y, donor)
    assert not hasattr(donor, "feature_names_in_")
    np.testing.assert_array_equal(cached.selector_.get_feature_names_out(), wanted_names)
    with pytest.raises(ValueError, match="feature names"):
        clone(template)._fit_with_screening(X.iloc[:, ::-1], y, model.selector_)


def test_standalone_component_output_and_internal_projection(named_problem):
    X, y = named_problem
    screen = BinaryScreening(score_threshold=0.0)
    spa = FeatureSPA(n_components=2)
    control = make_pipeline(clone(screen), clone(spa)).fit_transform(X, y)
    pipeline = make_pipeline(screen, spa).set_output(transform="pandas")
    projected = pipeline.fit_transform(X, y)
    assert projected.index.equals(X.index)
    assert list(projected.columns) == ["featurespa0", "featurespa1"]
    np.testing.assert_array_equal(pipeline.get_feature_names_out(), projected.columns)
    np.testing.assert_array_equal(spa.feature_names_in_, screen.get_feature_names_out())
    np.testing.assert_allclose(projected.to_numpy(), control)
    with config_context(transform_output="pandas"):
        model = NMFClassifier(n_components=2, score_threshold=0.0)
        assert isinstance(model.fit_transform(X, y), np.ndarray)
        assert isinstance(model.transform(X), np.ndarray)


@pytest.mark.parametrize("solver", ["spa", "cd"])
def test_conditional_trailing_names_control_pandas_output(named_problem, solver):
    class ConditionalNames:
        @available_if(lambda self: self.solver == "cd")
        def get_feature_names_out(self, input_features=None):
            return np.asarray(["left", "right"], dtype=object)

    class ConditionalClassifier(NMFClassifier, ConditionalNames):
        pass

    X, y = named_problem
    query = X.iloc[::-1]
    model = ConditionalClassifier(solver=solver, screening="none", random_state=3)
    enabled = solver == "cd"
    with config_context(transform_output="pandas"):
        assert hasattr(model, "get_feature_names_out") == enabled
        assert hasattr(model, "set_output") == enabled
        training = model.fit_transform(X, y)
        projected = model.transform(query)
        assert hasattr(model, "get_feature_names_out") == enabled
        assert hasattr(model, "set_output") == enabled
    if enabled:
        np.testing.assert_array_equal(model.get_feature_names_out(), ["left", "right"])
        for frame, index in ((training, X.index), (projected, query.index)):
            assert frame.index.equals(index)
            np.testing.assert_array_equal(frame.columns, ["left", "right"])
    else:
        assert isinstance(training, np.ndarray) and isinstance(projected, np.ndarray)


def test_trailing_name_property_controls_assignment_and_deletion(named_problem):
    class ReadOnlyNames:
        @property
        def get_feature_names_out(self):
            def names(input_features=None):
                return np.asarray(getattr(self, "_coordinate_labels", ("left", "right")), dtype=object)
            return names

    class WritableNames(ReadOnlyNames):
        @ReadOnlyNames.get_feature_names_out.setter
        def get_feature_names_out(self, getter):
            self._coordinate_labels = tuple(name.strip().lower() for name in getter())

        @get_feature_names_out.deleter
        def get_feature_names_out(self):
            self._coordinate_labels = ("cleared-left", "cleared-right")

    class ReadOnlyClassifier(NMFClassifier, ReadOnlyNames):
        pass

    class WritableClassifier(NMFClassifier, WritableNames):
        pass

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    expected = control.transform(query)

    def check_names(model, labels):
        np.testing.assert_array_equal(model.get_feature_names_out(), labels)
        frame = model.transform(query)
        assert frame.index.equals(query.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), expected)

    def replacement(input_features=None):
        return ["  FIRST", "Second  "]

    writable = WritableClassifier(**control.get_params()).set_output(transform="pandas").fit(X, y)
    check_names(writable, ["left", "right"])
    writable.get_feature_names_out = replacement
    check_names(writable, ["first", "second"])
    del writable.get_feature_names_out
    check_names(writable, ["cleared-left", "cleared-right"])

    read_only = ReadOnlyClassifier(**control.get_params()).set_output(transform="pandas").fit(X, y)
    with pytest.raises(AttributeError):
        read_only.get_feature_names_out = replacement
    with pytest.raises(AttributeError):
        del read_only.get_feature_names_out
    vars(read_only)["get_feature_names_out"] = replacement
    check_names(read_only, ["left", "right"])


@pytest.mark.parametrize("class_bound", [False, True], ids=["staticmethod", "classmethod"])
def test_trailing_name_descriptor_binds_special_mutators(named_problem, class_bound):
    class StaticMutators:
        def __get__(self, instance, owner):
            if instance is None:
                return self
            return lambda input_features=None: instance._coordinate_labels

        @staticmethod
        def __set__(instance, getter):
            instance._coordinate_labels = [name.lower() for name in getter()]

        @staticmethod
        def __delete__(instance):
            instance._coordinate_labels = ["deleted-left", "deleted-right"]

    class ClassMutators(StaticMutators):
        @classmethod
        def __set__(cls, instance, getter):
            assert cls is ClassMutators
            super().__set__(instance, getter)

        @classmethod
        def __delete__(cls, instance):
            assert cls is ClassMutators
            super().__delete__(instance)

    class NameProvider:
        get_feature_names_out = ClassMutators() if class_bound else StaticMutators()

    class Named(NMFClassifier, NameProvider):
        pass

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    expected = control.transform(query)
    model = Named(**control.get_params()).set_output(transform="pandas").fit(X, y)
    model.get_feature_names_out = lambda input_features=None: ["FIRST", "SECOND"]
    np.testing.assert_array_equal(model.get_feature_names_out(), ["first", "second"])
    assigned = model.transform(query)
    del model.get_feature_names_out
    np.testing.assert_array_equal(model.get_feature_names_out(), ["deleted-left", "deleted-right"])
    for frame, labels in ((assigned, ["first", "second"]),
                          (model.transform(query), ["deleted-left", "deleted-right"])):
        assert frame.index.equals(query.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), expected)


def test_set_only_name_descriptor_preserves_instance_and_super_lookup(named_problem):
    class SetOnlyNames:
        def __call__(self, input_features=None):
            return ["left", "right"]

        def __set__(self, instance, getter):
            labels = [name.strip().lower() for name in getter()]
            vars(instance)["get_feature_names_out"] = lambda input_features=None: labels

    class NameProvider:
        get_feature_names_out = SetOnlyNames()

    class Named(NMFClassifier, NameProvider):
        pass

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    model = Named(**control.get_params()).set_output(transform="pandas")
    training = model.fit_transform(X, y)
    model.get_feature_names_out = lambda input_features=None: [" FIRST ", "SECOND "]
    np.testing.assert_array_equal(model.get_feature_names_out(), ["first", "second"])
    assert super(Named, model).get_feature_names_out is NameProvider.get_feature_names_out
    with pytest.raises(AttributeError):
        del model.get_feature_names_out
    for frame, source, labels in ((training, X, ["left", "right"]),
                                  (model.transform(query), query, ["first", "second"])):
        assert frame.index.equals(source.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), control.transform(source))


def test_fit_installed_method_can_delegate_to_trailing_names(named_problem):
    class CoordinateNames:
        def get_feature_names_out(self, input_features=None):
            return ["left", "right"]

    class Prefixed(NMFClassifier, CoordinateNames):
        def fit(self, X, y):
            super().fit(X, y)
            self.get_feature_names_out = self._prefixed_names
            return self

        def _prefixed_names(self, input_features=None):
            return ["fitted-" + name for name in super().get_feature_names_out(input_features)]

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    model = Prefixed(**control.get_params()).set_output(transform="pandas")
    np.testing.assert_array_equal(model.get_feature_names_out(), ["left", "right"])
    training = model.fit_transform(X, y)
    labels = ["fitted-left", "fitted-right"]
    np.testing.assert_array_equal(model.get_feature_names_out(X.columns), labels)
    np.testing.assert_array_equal(super(Prefixed, model).get_feature_names_out(), ["left", "right"])
    for frame, source in ((training, X), (model.transform(query), query)):
        assert frame.index.equals(source.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), control.transform(source))


@pytest.mark.parametrize("provider", ["fit", "class_decorator", "__getattr__", "__getattribute__",
                                      "opted_in_getattr", "opted_in_getattribute", "opted_in_after_miss"])
def test_dynamic_name_providers_control_pandas_output(named_problem, provider):
    def coordinate_names(input_features=None):
        return np.asarray(["left", "right"], dtype=object)

    class FitInstalled(NMFClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.get_feature_names_out = coordinate_names
            return self

    def install_names(cls):
        cls.get_feature_names_out = staticmethod(coordinate_names)
        return cls

    @install_names
    class Decorated(NMFClassifier):
        pass

    class NamesFromGetattr(NMFClassifier):
        def __getattr__(self, name):
            if name == "get_feature_names_out":
                return coordinate_names
            raise AttributeError(name)

    class NamesFromGetattribute(NMFClassifier):
        def __getattribute__(self, name):
            if name == "get_feature_names_out":
                return coordinate_names
            return super().__getattribute__(name)

    class OptedInGetattr(NamesFromGetattr, auto_wrap_output_keys=("transform",)):
        pass

    class OptedInGetattribute(NamesFromGetattribute, auto_wrap_output_keys=("transform",)):
        pass

    class OptedInAfterMiss(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def __getattribute__(self, name):
            try:
                return super().__getattribute__(name)
            except AttributeError:
                if name == "get_feature_names_out":
                    return coordinate_names
                raise

    classes = {"fit": FitInstalled, "class_decorator": Decorated,
               "__getattr__": NamesFromGetattr, "__getattribute__": NamesFromGetattribute,
               "opted_in_getattr": OptedInGetattr, "opted_in_getattribute": OptedInGetattribute,
               "opted_in_after_miss": OptedInAfterMiss}
    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    model = classes[provider](**control.get_params())
    assert hasattr(model, "set_output") == (provider != "fit")
    with config_context(transform_output="pandas"):
        training = model.fit_transform(X, y)
    assert hasattr(model, "set_output")
    np.testing.assert_array_equal(model.get_feature_names_out(), ["left", "right"])
    projected = model.set_output(transform="pandas").transform(query)
    for frame, source in ((training, X), (projected, query)):
        assert frame.index.equals(source.index)
        np.testing.assert_array_equal(frame.columns, ["left", "right"])
        np.testing.assert_allclose(frame.to_numpy(), control.transform(source))
    if provider == "fit":
        assert not hasattr(clone(model), "set_output")


@pytest.mark.parametrize("supply_names", [False, True], ids=["stock", "custom"])
def test_decorated_attribute_hook_preserves_output_after_restore(named_problem, supply_names):
    def install_lookup(cls):
        def lookup(self, name):
            if name == "projection_width":
                return self.n_components_
            try:
                return super(cls, self).__getattribute__(name)
            except AttributeError:
                if name == "get_feature_names_out" and supply_names:
                    return lambda input_features=None: ["custom-left", "custom-right"]
                raise
        cls.__getattribute__ = lookup
        return cls

    def new_class():
        @install_lookup
        class Decorated(NMFClassifier, auto_wrap_output_keys=("transform",)):
            pass
        return Decorated

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    original_class = new_class()
    model = original_class(**control.get_params()).set_output(transform="pandas")
    training = model.fit_transform(X, y)
    labels = ["custom-left", "custom-right"] if supply_names else ["decorated0", "decorated1"]
    assert training.index.equals(X.index)
    np.testing.assert_array_equal(training.columns, labels)
    np.testing.assert_allclose(training.to_numpy(), control.transform(X))

    fresh_class = new_class()
    restored = fresh_class.__new__(fresh_class)
    restored.__setstate__(pickle.loads(pickle.dumps(model.__getstate__())))
    for estimator in (model, restored):
        assert estimator.projection_width == 2
        np.testing.assert_array_equal(estimator.get_feature_names_out(), labels)
        frame = estimator.transform(query)
        assert frame.index.equals(query.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), control.transform(query))


def test_explicit_opt_in_preserves_errors_from_properties(named_problem):
    class MetadataUnavailable(AttributeError):
        pass

    status_error = MetadataUnavailable("The feature metadata has no source record.")

    class Delegating(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def __getattribute__(self, name):
            if name == "projection_width":
                name = "n_components_"
            return super().__getattribute__(name)

        @property
        def metadata_source(self):
            raise status_error

    class FittedNames(Delegating, auto_wrap_output_keys=("transform",)):
        @property
        def get_feature_names_out(self):
            check_is_fitted(self, "n_components_", msg="Fit before requesting axis names.")
            return lambda input_features=None: [f"axis_{i + 1}" for i in range(self.projection_width)]

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    model = FittedNames(**control.get_params())
    for estimator in (Delegating(), model):
        with pytest.raises(MetadataUnavailable) as error:
            _ = estimator.metadata_source
        assert error.value is status_error
    with pytest.raises(NotFittedError) as error:
        _ = model.get_feature_names_out
    assert error.value.args == ("Fit before requesting axis names.",)
    assert not hasattr(model, "set_output")
    with config_context(transform_output="pandas"):
        training = model.fit_transform(X, y)
    labels = ["axis_1", "axis_2"]
    np.testing.assert_array_equal(model.get_feature_names_out(), labels)
    projected = model.set_output(transform="pandas").transform(query)
    for frame, source in ((training, X), (projected, query)):
        assert frame.index.equals(source.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), control.transform(source))


def test_explicit_opt_in_respects_attribute_hook_order(named_problem):
    calls = []

    class BothHooks(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def __getattribute__(self, name):
            if name != "get_feature_names_out":
                return super().__getattribute__(name)
            calls.append("__getattribute__")
            try:
                return super().__getattribute__(name)
            except AttributeError:
                if self.name_source == "primary":
                    return lambda input_features=None: ["primary-left", "primary-right"]
                raise

        def __getattr__(self, name):
            if name == "get_feature_names_out":
                calls.append("__getattr__")
                if self.name_source != "stock":
                    return lambda input_features=None: ["fallback-left", "fallback-right"]
            raise AttributeError(name)

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    expected = control.transform(query)
    model = BothHooks(**control.get_params())
    model.name_source = "primary"
    model.set_output(transform="pandas").fit(X, y)
    for source, labels, hooks in (
        ("primary", ["primary-left", "primary-right"], ["__getattribute__"]),
        ("fallback", ["fallback-left", "fallback-right"], ["__getattribute__", "__getattr__"]),
        ("stock", ["bothhooks0", "bothhooks1"], ["__getattribute__", "__getattr__"]),
    ):
        model.name_source = source
        calls.clear()
        np.testing.assert_array_equal(model.get_feature_names_out(), labels)
        assert calls == hooks
        frame = model.transform(query)
        assert frame.index.equals(query.index)
        np.testing.assert_array_equal(frame.columns, labels)
        np.testing.assert_allclose(frame.to_numpy(), expected)


def test_cooperative_getattr_preserves_child_names_and_parent_fallback(named_problem):
    class Parent(NMFClassifier, auto_wrap_output_keys=("transform",)):
        def __getattr__(self, name):
            if name == "description":
                return "parent description"
            raise AttributeError(name)

    class Child(Parent):
        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                if name == "get_feature_names_out" and self.use_child_names:
                    return lambda input_features=None: ["child-left", "child-right"]
                raise

    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    for cls, use_child_names, labels in (
        (Parent, False, ["parent0", "parent1"]),
        (Child, True, ["child-left", "child-right"]),
        (Child, False, ["child0", "child1"]),
    ):
        model = cls(**control.get_params())
        model.use_child_names = use_child_names
        assert model.description == "parent description"
        training = model.set_output(transform="pandas").fit_transform(X, y)
        np.testing.assert_array_equal(model.get_feature_names_out(), labels)
        for frame, source in ((training, X), (model.transform(query), query)):
            assert frame.index.equals(source.index)
            np.testing.assert_array_equal(frame.columns, labels)
            np.testing.assert_allclose(frame.to_numpy(), control.transform(source))


@pytest.fixture
def unrelated_lookup_types():
    class UnrelatedGetattr(NMFClassifier):
        def __getattr__(self, name):
            if name == "description":
                return "custom classifier"
            raise AttributeError(name)

    class UnrelatedGetattribute(NMFClassifier):
        def __getattribute__(self, name):
            if name == "description":
                return "custom classifier"
            return super().__getattribute__(name)

    return UnrelatedGetattr, UnrelatedGetattribute


def test_unrelated_attribute_hooks_preserve_array_output(named_problem, unrelated_lookup_types):
    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    for estimator_type in unrelated_lookup_types:
        model = estimator_type(**control.get_params())
        assert model.description == "custom classifier"
        assert not hasattr(model, "set_output")
        with config_context(transform_output="pandas"):
            training = model.fit_transform(X, y)
            projected = model.transform(query)
        assert not hasattr(model, "set_output")
        for coords, source in ((training, X), (projected, query)):
            assert isinstance(coords, np.ndarray)
            np.testing.assert_allclose(coords, control.transform(source))


def test_explicit_container_opt_in_with_unrelated_lookup(named_problem, unrelated_lookup_types):
    X, y = named_problem
    query = X.iloc[::-1]
    control = NMFClassifier(n_components=2, screening="none", random_state=3).fit(X, y)
    for base in unrelated_lookup_types:
        class Configured(base, auto_wrap_output_keys=("transform",)):
            pass

        model = Configured(**control.get_params()).set_output(transform="pandas")
        training = model.fit_transform(X, y)
        model.set_params(n_components=3)
        labels = ["configured0", "configured1"]
        np.testing.assert_array_equal(model.get_feature_names_out(X.columns), labels)
        for frame, source in ((training, X), (model.transform(query), query)):
            assert frame.index.equals(source.index)
            np.testing.assert_array_equal(frame.columns, labels)
            np.testing.assert_allclose(frame.to_numpy(), control.transform(source))


def test_subclasses_can_opt_into_named_containers(named_problem):
    class CustomProjection(NMFClassifier):
        def transform(self, X):
            return super().transform(X) + 1

    class ConfiguredClassifier(CustomProjection, auto_wrap_output_keys=("transform",)):
        pass

    class InheritedClassifier(ConfiguredClassifier):
        pass

    class StoredWidth(ClassNamePrefixFeaturesOutMixin):
        def fit(self, X, y):
            fitted = super().fit(X, y)
            self._n_features_out = self.n_components_
            return fitted

    class MixinClassifier(StoredWidth, NMFClassifier):
        pass

    class CustomNamesClassifier(NMFClassifier):
        def get_feature_names_out(self, input_features=None):
            return np.asarray(["first", "second"], dtype=object)

    class NamedCoordinates:
        def get_feature_names_out(self, input_features=None):
            return np.asarray(["left", "right"], dtype=object)

    class TrailingMixinClassifier(NMFClassifier, NamedCoordinates):
        pass

    class RevisedNames(NamedCoordinates):
        def get_feature_names_out(self, input_features=None):
            return np.asarray(["revised-left", "revised-right"], dtype=object)

    class RevisedClassifier(TrailingMixinClassifier, RevisedNames):
        pass

    X, y = named_problem
    cases = (
        (ConfiguredClassifier, ["configuredclassifier0", "configuredclassifier1"]),
        (InheritedClassifier, ["inheritedclassifier0", "inheritedclassifier1"]),
        (MixinClassifier, ["mixinclassifier0", "mixinclassifier1"]),
        (CustomNamesClassifier, ["first", "second"]),
        (TrailingMixinClassifier, ["left", "right"]),
        (RevisedClassifier, ["revised-left", "revised-right"]),
    )
    for estimator_type, names in cases:
        model = estimator_type(n_components=2, screening="none").set_output(transform="pandas")
        trained = model.fit_transform(X, y)
        query = X.iloc[::-1]
        projected = model.transform(query)
        for output, index in ((trained, X.index), (projected, query.index)):
            assert output.index.equals(index)
            np.testing.assert_array_equal(output.columns, names)


@pytest.mark.parametrize("solver,mu_projection", [("cd", "auto"), ("mu", "rowwise"), ("mu", "batch")])
@pytest.mark.parametrize("normalization", ["none", "sd"])
@pytest.mark.filterwarnings("error:.*feature names.*:UserWarning")
def test_screened_numeric_projection_in_pandas_output(solver, mu_projection, named_problem, normalization):
    X, y = named_problem
    template = NMFClassifier(solver=solver, mu_projection=mu_projection, n_components=2,
                             score_threshold=0.0, random_state=5, weights="distance",
                             max_iter=2000, knn_normalization=normalization)
    control = clone(template).fit(X.to_numpy(), y)
    expected_labels, expected_proba = control.predict_with_probabilities(X.to_numpy())
    with config_context(transform_output="pandas"):
        model = clone(template).fit(X, y)
        coords = model.transform(X)
        assert isinstance(coords, np.ndarray)
        labels, proba = model.predict_with_probabilities(X)
        np.testing.assert_array_equal(labels, model.predict(X))
        with pytest.raises(ValueError, match="feature names"):
            model.predict(X.iloc[:, ::-1])
    np.testing.assert_allclose(coords, control.transform(X.to_numpy()), rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_allclose(proba, expected_proba, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fit_mode,query_mode", [("pandas", "default"), ("default", "pandas")])
@pytest.mark.filterwarnings("error:.*feature names.*:UserWarning")
def test_logistic_head_uses_positional_coordinates_across_output_modes(named_problem, fit_mode, query_mode):
    X, y = named_problem
    template = NMFClassifier(n_components=2, classifier="logistic", random_state=3, score_threshold=0.0)
    reference = clone(template).fit(X.to_numpy(), y)
    with config_context(transform_output=fit_mode):
        model = clone(template).fit(X, y)
    with config_context(transform_output=query_mode):
        np.testing.assert_array_equal(model.predict(X), reference.predict(X.to_numpy()))
        np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(X.to_numpy()))


@pytest.mark.parametrize("library", ["polars", "pyarrow"])
def test_optional_named_frame_backend(library, monkeypatch):
    backend = pytest.importorskip(library)
    def optional_import(name):
        if name == library:
            return backend
        raise ModuleNotFoundError(name=name)
    monkeypatch.setattr(_feature_names, "import_module", optional_import)
    values = np.tile([[0., 1.], [1., 0.]], (8, 1))
    names = np.array(["a", "b"], dtype=object)
    X = _feature_names._named_matrix(values, names)
    swapped = _feature_names._named_matrix(values[:, ::-1], names[::-1])
    y = np.arange(len(values)) % 2
    trained = calibration_search(LogisticRegression(), {}, X, y, cv=2)
    np.testing.assert_array_equal(trained.estimator.feature_names_in_, names)
    np.testing.assert_array_equal(evaluate_classifier(trained.estimator, X, y)
                                  ["predictions"]["predicted_labels"], y)
    with pytest.raises(ValueError, match="[Ff]eature names"):
        evaluate_classifier(trained.estimator, swapped, y)


def test_unavailable_table_backends_fail_before_checkpoint(monkeypatch, named_problem, tmp_path):
    X, y = named_problem
    def unavailable(name):
        raise ModuleNotFoundError(name=name)
    monkeypatch.setattr(_feature_names, "import_module", unavailable)
    checkpoint = tmp_path / "study" / "calibration.json"
    with pytest.raises(TypeError, match="pandas, polars or pyarrow"):
        calibration_search(LogisticRegression(), {}, X, y, cv=2, checkpoint_path=checkpoint)
    assert not checkpoint.parent.exists()
    # The canonical workflow container is independent of direct name validation.
    fitted = NMFClassifier(n_components=2, screening="none").fit(X, y)
    with pytest.raises(ValueError, match="feature names"):
        fitted.predict(X.iloc[:, ::-1])
    values = X.to_numpy()
    assert _feature_names._named_matrix(values, None) is values
