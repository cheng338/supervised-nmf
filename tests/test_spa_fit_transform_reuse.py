"""Reuse fitted SPA coordinates without bypassing custom transformer behavior."""

from types import MethodType
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from supervised_nmf import FeatureSPA, NMFClassifier
from supervised_nmf.classifier import _capture_projection
from supervised_nmf.evaluation import calibration_search, evaluate_classifier


@pytest.fixture(autouse=True)
def one_numerical_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def binary_data():
    rng = np.random.RandomState(417)
    y = np.arange(36) % 2
    X = rng.uniform(.1, 1.2, (len(y), 8))
    X[:, :3] += y[:, None]
    query = rng.uniform(.1, 1.7, (9, X.shape[1]))
    query[0] = 0.
    return X, y, query


def model(cls=NMFClassifier, **changes):
    parameters = dict(solver="spa", n_components=2, screening="none",
                      n_neighbors=3, random_state=17, max_iter=2000, tol=1e-3)
    parameters.update(changes)
    return cls(**parameters)


def independent_projection(estimator, X):
    basis = estimator.selected_components_
    return np.vstack([nnls(basis.T, row, maxiter=2000)[0] for row in X])


@pytest.mark.parametrize("mode", ["auto", "fit_transform", "transform"])
@pytest.mark.parametrize("head", ["knn", "logistic", "linear_svm"])
def test_stock_spa_fit_transform_projects_once_for_every_mode_and_head(binary_data, mode, head):
    X, y, _ = binary_data
    estimator = model(training_coordinates=mode, classifier=head)
    original_transform = FeatureSPA.transform
    calls = []

    def capture_transform(spa, supplied):
        calls.append(np.asarray(supplied).copy())
        return original_transform(spa, supplied)

    with patch.object(FeatureSPA, "transform", capture_transform):
        with _capture_projection(estimator) as record:
            actual = estimator.fit_transform(X, y)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], X)
    np.testing.assert_allclose(actual, independent_projection(estimator, X), rtol=2e-11, atol=2e-11)
    np.testing.assert_array_equal(actual, estimator.training_coordinates_)
    assert estimator.training_coordinates == mode
    assert estimator.training_coordinates_mode_ == "transform"
    assert estimator.training_projection_performed_
    assert estimator.training_projection_converged_
    assert record is not None
    assert not record["last_transform_performed"]
    assert record["last_transform_converged"] is None
    assert record["last_transform_error"] is None


def test_returned_coordinates_do_not_alias_saved_coordinates_or_knn(binary_data):
    X, y, query = binary_data
    estimator = model()
    actual = estimator.fit_transform(X, y)
    stored = estimator.training_coordinates_.copy()
    head_input = estimator.classifier_._fit_X.copy()
    anchors = estimator.decomposition_.fit_coordinates_.copy()
    basis = estimator.selected_components_.copy()
    expected_predictions = estimator.predict(query)
    for fitted_array in (estimator.training_coordinates_, estimator.classifier_._fit_X,
                         estimator.decomposition_.fit_coordinates_, estimator.selected_components_):
        assert not np.shares_memory(actual, fitted_array)
    actual[:] = 0.
    np.testing.assert_array_equal(estimator.training_coordinates_, stored)
    np.testing.assert_array_equal(estimator.classifier_._fit_X, head_input)
    np.testing.assert_array_equal(estimator.decomposition_.fit_coordinates_, anchors)
    np.testing.assert_array_equal(estimator.selected_components_, basis)
    np.testing.assert_array_equal(estimator.predict(query), expected_predictions)


class PlainSubclass(NMFClassifier):
    pass


class ShiftedSubclass(NMFClassifier):
    def transform(self, X):
        return super().transform(X) + 7.


@pytest.mark.parametrize("cls,offset", [(PlainSubclass, 0.), (ShiftedSubclass, 7.)])
def test_subclasses_keep_their_fit_then_transform_behavior(binary_data, cls, offset):
    X, y, _ = binary_data
    estimator = model(cls=cls)
    original_transform = FeatureSPA.transform
    calls = []

    def capture_transform(spa, supplied):
        calls.append(len(supplied))
        return original_transform(spa, supplied)

    with patch.object(FeatureSPA, "transform", capture_transform):
        actual = estimator.fit_transform(X, y)
    assert calls == [len(X), len(X)]
    expected = independent_projection(estimator, X) + offset
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)


def test_instance_transform_override_is_not_bypassed(binary_data):
    X, y, _ = binary_data
    estimator = model()
    transformed_inputs = []

    def shifted_transform(instance, supplied):
        transformed_inputs.append(np.asarray(supplied).copy())
        return NMFClassifier.transform(instance, supplied) + 4.

    with patch.object(estimator, "transform", MethodType(shifted_transform, estimator)):
        actual = estimator.fit_transform(X, y)
    assert len(transformed_inputs) == 1
    np.testing.assert_array_equal(transformed_inputs[0], X)
    np.testing.assert_allclose(actual, independent_projection(estimator, X) + 4., rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("binding", ["before_fit", "during_fit", "fit_returns_donor"])
def test_fit_transform_uses_the_fitted_receivers_transform(binary_data, monkeypatch, binding):
    X, y, _ = binary_data
    recipient = model(n_components=2)
    donor = model(n_components=3).fit(X, y)
    expected = donor.transform(X)
    if binding == "before_fit":
        recipient.transform = donor.transform
    elif binding == "during_fit":
        fit_basis = FeatureSPA.fit

        def fit_and_rebind(basis, rows, y=None):
            result = fit_basis(basis, rows, y)
            recipient.transform = donor.transform
            return result

        monkeypatch.setattr(FeatureSPA, "fit", fit_and_rebind)
    else:
        fit_recipient = recipient.fit

        def fit_returning_donor(rows, labels):
            fit_recipient(rows, labels)
            return donor

        recipient.fit = fit_returning_donor

    actual = recipient.fit_transform(X, y)
    assert recipient.training_coordinates_.shape == (len(X), 2)
    assert actual.shape == (len(X), 3)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("replacement", ["class_method", "fitted_descriptor", "spoofed_method"])
def test_fit_transform_executes_the_replacement_after_fit(binary_data, monkeypatch, replacement):
    X, y, _ = binary_data
    estimator = model()
    calls = []
    lookups = []

    def custom_transform(owner, rows):
        assert owner is estimator and hasattr(owner, "training_coordinates_")
        calls.append(rows)
        return np.full((len(rows), 1), 17.)

    if replacement == "class_method":
        monkeypatch.setattr(NMFClassifier, "transform", custom_transform)
    elif replacement == "fitted_descriptor":
        def resolve_transform(owner):
            assert hasattr(owner, "training_coordinates_")
            lookups.append(owner)
            return MethodType(custom_transform, owner)

        monkeypatch.setattr(NMFClassifier, "transform", property(resolve_transform))
    else:
        def spoofed(rows):
            return custom_transform(estimator, rows)

        spoofed.__self__ = estimator
        spoofed.__func__ = NMFClassifier.transform
        estimator.transform = spoofed

    actual = estimator.fit_transform(X, y)
    assert len(calls) == 1 and calls[0] is X
    if replacement == "fitted_descriptor":
        assert lookups == [estimator]
    np.testing.assert_array_equal(actual, np.full((len(X), 1), 17.))


@pytest.mark.parametrize("restore_stock", [False, True])
def test_predict_validates_recipient_labels_after_custom_transform(binary_data, restore_stock):
    X, y, query = binary_data
    donor = model().fit(X, y)
    recipient = model().fit(X, y)
    recipient.positive_label_ = "invalid\x00"
    if restore_stock:
        def transform_and_restore(rows):
            del recipient.transform
            return donor.transform(rows)

        recipient.transform = transform_and_restore
    else:
        recipient.transform = donor.transform

    with pytest.raises(ValueError, match="NUL codepoint"):
        recipient.predict(query)


@pytest.mark.parametrize("binding", ["same_owner", "donor", "restores_stock"])
def test_evaluation_reports_the_transform_that_ran(binary_data, binding):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("custom transform qualification",)
    if binding == "same_owner":
        recipient.transform = recipient.transform
    else:
        donor = model().fit(X, y)
        if binding == "donor":
            recipient.transform = donor.transform
        else:
            def transform_and_restore(rows):
                del recipient.transform
                return donor.transform(rows)

            recipient.transform = transform_and_restore

    report = evaluate_classifier(recipient, X, y, threads=1)
    diagnostic = report["diagnostics"]
    if binding == "same_owner":
        assert report["status"] == "valid"
        assert diagnostic["last_transform_performed"] is True
        assert diagnostic["last_transform_converged"] is True
        assert diagnostic["last_transform_warnings"] == []
    else:
        assert report["status"] == "provisional_nonconvergence"
        assert diagnostic["last_transform_converged"] is False
        assert diagnostic["last_transform_warnings"] == ["custom transform qualification"]


def test_evaluation_resolves_forwarding_transform_property_once(binary_data, monkeypatch):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    recipient.last_transform_converged_ = False
    stock_transform = recipient.transform
    lookups = []

    def resolve_transform(owner):
        lookups.append(owner)
        return stock_transform

    monkeypatch.setattr(PlainSubclass, "transform", property(resolve_transform))
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert lookups == [recipient]
    assert report["status"] == "valid"
    assert report["diagnostics"]["last_transform_performed"] is True
    assert report["diagnostics"]["last_transform_converged"] is True


def test_forwarding_transform_ignores_stale_projection_in_final_refit(binary_data, monkeypatch):
    X, y, _ = binary_data

    def fit_with_stale_diagnostics(owner, rows, labels):
        NMFClassifier.fit(owner, rows, labels)
        owner.last_transform_converged_ = False
        return owner

    def resolve_transform(owner):
        return MethodType(NMFClassifier.transform, owner)

    monkeypatch.setattr(PlainSubclass, "fit", fit_with_stale_diagnostics)
    monkeypatch.setattr(PlainSubclass, "transform", property(resolve_transform))
    result = calibration_search(model(cls=PlainSubclass), {}, X, y, cv=2, threads=1)
    assert result.report["is_fallback"] is False
    assert type(result.estimator) is PlainSubclass
    assert result.estimator.last_transform_converged_ is False
    final, = result.report["final_fit_attempts"]
    assert final["status"] == "valid"
    assert final["diagnostics"]["last_transform_performed"] is False
    assert final["diagnostics"]["last_transform_converged"] is None


def test_direct_prediction_records_forwarded_stock_transform(binary_data, monkeypatch):
    check_direct_forwarding(binary_data, monkeypatch, property)


def test_direct_prediction_records_stock_from_callable_descriptor(binary_data, monkeypatch):
    class CallableProperty(property):
        def __call__(self, rows):
            raise AssertionError("Python should bind this descriptor before calling its result")

    check_direct_forwarding(binary_data, monkeypatch, CallableProperty)


def check_direct_forwarding(binary_data, monkeypatch, descriptor):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    expected_labels, expected_probabilities = recipient.predict_with_probabilities(X)
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("stale property warning",)
    stock_transform = recipient.transform
    lookups = []

    def resolve_transform(owner):
        lookups.append(owner)
        if len(lookups) > 1:
            raise AssertionError("transform was read twice")
        return stock_transform

    monkeypatch.setattr(PlainSubclass, "transform", descriptor(resolve_transform))

    def predict_directly(rows):
        coordinates = recipient.transform(rows)
        return recipient.classifier_.predict(coordinates), recipient.classifier_.predict_proba(coordinates)

    recipient.predict_with_probabilities = predict_directly
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert lookups == [recipient]
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
    assert report["diagnostics"]["last_transform_performed"] is True
    assert report["diagnostics"]["last_transform_converged"] is True
    assert report["diagnostics"]["last_transform_warnings"] == []
    assert report["diagnostics"]["last_transform_error"] is None


def test_direct_prediction_keeps_stock_projection_after_rebinding_to_donor(binary_data):
    check_stock_prediction_across_rebinding(binary_data, rebind_before_call=False)


def test_direct_prediction_uses_saved_stock_transform_after_rebinding_to_donor(binary_data):
    check_stock_prediction_across_rebinding(binary_data, rebind_before_call=True)


def test_saved_stock_transform_after_rebinding_to_custom_donor(binary_data):
    class CustomDonor(NMFClassifier):
        def transform(self, X):
            raise AssertionError("The prediction must use the recipient's saved transform")

    check_stock_prediction_across_rebinding(binary_data, rebind_before_call=True, donor_cls=CustomDonor)


def check_stock_prediction_across_rebinding(binary_data, *, rebind_before_call, donor_cls=NMFClassifier):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    donor = model(cls=donor_cls, n_components=3).fit(X, y)
    expected_labels, expected_probabilities = recipient.predict_with_probabilities(X)
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("stale projection warning",)

    def predict_then_rebind(rows):
        transform = recipient.transform
        if rebind_before_call:
            recipient.transform = donor.transform
        coordinates = transform(rows)
        if not rebind_before_call:
            recipient.transform = donor.transform
        return recipient.classifier_.predict(coordinates), recipient.classifier_.predict_proba(coordinates)

    recipient.predict_with_probabilities = predict_then_rebind
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert recipient.transform.__self__ is donor
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
    diagnostic = report["diagnostics"]
    assert diagnostic["last_transform_performed"] is True
    assert diagnostic["last_transform_converged"] is True
    assert diagnostic["last_transform_warnings"] == []
    assert diagnostic["last_transform_error"] is None


def test_direct_prediction_preserves_custom_transform_diagnostics(binary_data):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    expected_labels, expected_probabilities = recipient.predict_with_probabilities(X)
    stock_transform = recipient.transform

    def qualified_transform(rows):
        coordinates = stock_transform(rows)
        recipient.last_transform_converged_ = False
        recipient.last_transform_warnings_ = ("custom transform qualification",)
        return coordinates

    def predict_directly(rows):
        coordinates = recipient.transform(rows)
        return recipient.classifier_.predict(coordinates), recipient.classifier_.predict_proba(coordinates)

    recipient.transform = qualified_transform
    recipient.predict_with_probabilities = predict_directly
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert report["status"] == "provisional_nonconvergence"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
    assert report["diagnostics"]["last_transform_converged"] is False
    assert report["diagnostics"]["last_transform_warnings"] == ["custom transform qualification"]


@pytest.mark.parametrize("publish_before", [False, True], ids=["after", "before"])
def test_direct_prediction_preserves_descriptor_publications(binary_data, monkeypatch, publish_before):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    labels, probabilities = recipient.predict_with_probabilities(X)
    stock_transform = recipient.transform
    message = ("qualification from transform wrapper",)

    def publish():
        recipient.last_transform_converged_ = False
        recipient.last_transform_warnings_ = message

    def qualified_transform(rows):
        if publish_before:
            publish()
        coordinates = stock_transform(rows)
        if not publish_before:
            publish()
        return coordinates

    reads = []

    def resolve_transform(owner):
        reads.append(owner)
        return qualified_transform

    monkeypatch.setattr(PlainSubclass, "transform", property(resolve_transform))

    def predict_directly(rows):
        coordinates = recipient.transform(rows)
        return recipient.classifier_.predict(coordinates), recipient.classifier_.predict_proba(coordinates)

    recipient.predict_with_probabilities = predict_directly
    publish()
    for _ in range(2):
        reads.clear()
        report = evaluate_classifier(recipient, X, y, threads=1)
        assert reads == [recipient]
        assert report["status"] == "provisional_nonconvergence"
        assert report["diagnostics"]["last_transform_converged"] is False
        assert report["diagnostics"]["last_transform_warnings"] == list(message)
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], probabilities[:, 1])


def test_saved_descriptor_prediction_ignores_failed_probe_publication(binary_data, monkeypatch):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    donor = model().fit(X[:, :-1], y)
    labels, probabilities = recipient.predict_with_probabilities(X)
    selected_transform = recipient.transform
    warning = ("qualification from the failed donor probe",)

    def qualified_probe(rows):
        recipient.last_transform_converged_ = False
        recipient.last_transform_warnings_ = warning
        return donor.transform(rows)

    monkeypatch.setattr(PlainSubclass, "transform", property(lambda owner: selected_transform))

    def predict_then_probe(rows):
        nonlocal selected_transform
        coordinates = recipient.transform(rows)
        head = recipient.classifier_
        result = head.predict(coordinates), head.predict_proba(coordinates)
        selected_transform = qualified_probe
        with pytest.raises(ValueError, match=f"expecting {donor.n_features_in_} features"):
            recipient.transform(rows)
        return result

    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert report["status"] == "valid"
    diagnostic = report["diagnostics"]
    assert diagnostic["last_transform_performed"] is True
    assert diagnostic["last_transform_converged"] is True
    assert diagnostic["last_transform_warnings"] == []
    assert diagnostic["last_transform_error"] is None
    assert recipient.last_transform_converged_ is False
    assert recipient.last_transform_warnings_ == warning
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])


def test_saved_custom_prediction_keeps_completed_head_diagnostics(binary_data):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    predict = recipient.predict_with_probabilities
    labels, probabilities = predict(X)
    stock_transform = recipient.transform
    warning = ("qualification from the incompatible coordinates",)
    probing = False

    def qualified_transform(rows):
        coordinates = stock_transform(rows)
        recipient.last_transform_converged_ = not probing
        recipient.last_transform_warnings_ = warning if probing else ()
        recipient.last_transform_seconds_ = 2.0 if probing else 1.0
        return coordinates[:, :1] if probing else coordinates

    def predict_then_probe(rows):
        nonlocal probing
        result = predict(rows)
        probing = True
        with pytest.raises(ValueError, match="X has 1 features, but KNeighborsClassifier is expecting 2 features"):
            predict(rows)
        return result

    recipient.transform = qualified_transform
    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert report["status"] == "valid"
    diagnostic = report["diagnostics"]
    assert diagnostic["last_transform_converged"] is True
    assert diagnostic["last_transform_warnings"] == []
    assert diagnostic["last_transform_seconds"] == 1.0
    assert recipient.last_transform_converged_ is False
    assert recipient.last_transform_warnings_ == warning
    assert recipient.last_transform_seconds_ == 2.0
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])


@pytest.mark.parametrize(("probe_converged", "expected_status"), [
    pytest.param(False, "provisional_nonconvergence", id="true-to-false"),
    pytest.param(True, "valid", id="false-to-true"),
])
def test_saved_prediction_reads_mixed_diagnostics_at_report_time(
        binary_data, monkeypatch, probe_converged, expected_status):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    predict = recipient.predict_with_probabilities
    labels, probabilities = predict(X)
    stock_transform = recipient.transform
    probing = False
    override_finished = False
    getter_reads_after_return = []

    def elapsed(owner):
        getter_reads_after_return.append(override_finished)
        assert override_finished, "computed diagnostics must be read after prediction returns"
        start, stop = owner.projection_interval
        return stop - start

    def qualified_transform(rows):
        coordinates = stock_transform(rows)
        converged = probe_converged if probing else not probe_converged
        recipient.last_transform_converged_ = converged
        recipient.last_transform_warnings_ = () if converged else ("projection did not converge",)
        recipient.last_transform_error_ = None if converged else "iteration limit"
        recipient.projection_interval = (10.0, 12.0) if probing else (0.0, 1.0)
        return coordinates[:, :1] if probing else coordinates

    def predict_then_probe(rows):
        nonlocal probing, override_finished
        saved = predict(rows)
        probing = True
        with pytest.raises(ValueError, match="X has 1 features, but KNeighborsClassifier is expecting 2 features"):
            predict(rows)
        override_finished = True
        return saved

    monkeypatch.setattr(PlainSubclass, "last_transform_seconds_", property(elapsed), raising=False)
    recipient.transform = qualified_transform
    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)

    assert getter_reads_after_return and all(getter_reads_after_return)
    assert report["status"] == expected_status
    assert not any(w["category"] == "ConvergenceWarning" for w in report["warnings"])
    diagnostic = report["diagnostics"]
    assert diagnostic["converged"] is True
    assert diagnostic["classifier_converged"] is True
    assert diagnostic["last_transform_converged"] is probe_converged
    assert diagnostic["last_transform_warnings"] == ([] if probe_converged else ["projection did not converge"])
    assert diagnostic["last_transform_error"] == (None if probe_converged else "iteration limit")
    assert diagnostic["last_transform_seconds"] == 2.0
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])


@pytest.mark.parametrize("failure", ["handled", "propagated", "handled-nested"])
def test_inherited_prediction_reports_transform_lookup_failure(binary_data, monkeypatch, failure):
    X, y, _ = binary_data
    recipient = model(cls=PlainSubclass).fit(X, y)
    predict = recipient.predict_with_probabilities
    labels, probabilities = predict(X)
    stock_transform = recipient.transform
    lookups = []
    message = "second transform lookup failed"

    def qualified_transform(rows):
        coordinates = stock_transform(rows)
        recipient.last_transform_converged_ = True
        recipient.last_transform_warnings_ = ()
        recipient.last_transform_seconds_ = 1.0
        recipient.last_transform_error_ = None
        return coordinates

    def resolve_transform(owner):
        lookups.append(owner)
        if len(lookups) == 1:
            return stock_transform if failure == "propagated" else qualified_transform
        if failure == "handled-nested":
            if len(lookups) == 3:
                return stock_transform
            assert len(lookups) == 2
            # This stock head succeeds while the second getter is resolving.
            # Its diagnostics differ from the qualifying transform's 1.0 s.
            predict(X)
        owner.last_transform_converged_ = False
        owner.last_transform_warnings_ = (message,)
        owner.last_transform_seconds_ = 2.0
        owner.last_transform_error_ = message
        raise LookupError(message)

    def predict_twice(rows):
        result = predict(rows)
        if failure == "propagated":
            return predict(rows)
        with pytest.raises(LookupError, match=message):
            predict(rows)
        return result

    monkeypatch.setattr(PlainSubclass, "transform", property(resolve_transform))
    recipient.predict_with_probabilities = predict_twice
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert lookups == [recipient] * (3 if failure == "handled-nested" else 2)
    assert recipient.last_transform_converged_ is False
    assert recipient.last_transform_warnings_ == (message,)
    assert recipient.last_transform_seconds_ == 2.0
    assert recipient.last_transform_error_ == message
    diagnostic = report["diagnostics"]
    if failure != "propagated":
        assert report["status"] == "valid"
        assert diagnostic["last_transform_converged"] is True
        assert diagnostic["last_transform_warnings"] == []
        assert diagnostic["last_transform_seconds"] == 1.0
        assert diagnostic["last_transform_error"] is None
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])
    else:
        assert report["status"] == "failed"
        assert report["error_type"] == "LookupError"
        assert report["error"] == message
        assert "predictions" not in report and "metrics" not in report
        assert diagnostic["last_transform_converged"] is False
        assert diagnostic["last_transform_warnings"] == [message]
        assert diagnostic["last_transform_seconds"] == 2.0
        assert diagnostic["last_transform_error"] == message


def test_saved_custom_prediction_snapshots_numpy_diagnostics_before_failed_head(binary_data):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    predict = recipient.predict_with_probabilities
    labels, probabilities = predict(X)
    stock_transform = recipient.transform
    recipient.last_transform_converged_ = np.array(True)
    recipient.last_transform_warnings_ = np.array(["first head"])
    probing = False

    def qualified_transform(rows):
        coordinates = stock_transform(rows)
        if probing:
            recipient.last_transform_converged_[...] = False
            recipient.last_transform_warnings_[0] = "bad head"
            return coordinates[:, :1]
        return coordinates

    def predict_then_probe(rows):
        nonlocal probing
        result = predict(rows)
        probing = True
        with pytest.raises(ValueError, match="X has 1 features, but KNeighborsClassifier is expecting 2 features"):
            predict(rows)
        return result

    recipient.transform = qualified_transform
    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert report["status"] == "valid"
    assert report["diagnostics"]["last_transform_converged"] is True
    assert report["diagnostics"]["last_transform_warnings"] == ["first head"]
    assert recipient.last_transform_converged_.item() is False
    assert recipient.last_transform_warnings_.tolist() == ["bad head"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])


def test_prediction_keeps_stock_projection_after_handled_donor_probe(binary_data):
    X, y, _ = binary_data
    recipient = model().fit(X, y)
    donor = model().fit(X[:, :-1], y)
    predict = recipient.predict_with_probabilities
    expected_labels, expected_probabilities = predict(X)
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("stale projection warning",)

    def predict_then_probe(rows):
        result = predict(rows)
        recipient.transform = donor.transform
        with pytest.raises(ValueError, match=f"expecting {donor.n_features_in_} features"):
            predict(rows)
        return result

    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert report["status"] == "valid"
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
    np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
    diagnostic = report["diagnostics"]
    assert diagnostic["last_transform_performed"] is True
    assert diagnostic["last_transform_converged"] is True
    assert diagnostic["last_transform_warnings"] == []
    assert diagnostic["last_transform_error"] is None


@pytest.mark.parametrize("successful_owner", ["recipient", "donor"])
@pytest.mark.parametrize("failure", ["handled", "propagated"])
def test_prediction_reports_projection_for_knn_head_outcome(binary_data, successful_owner, failure):
    X, y, _ = binary_data
    recipient = model(n_components=2).fit(X, y)
    donor = model(n_components=3).fit(X, y)
    good, bad = (recipient, donor) if successful_owner == "recipient" else (donor, recipient)
    expected_labels, expected_probabilities = good.predict_with_probabilities(X)
    good_transform, bad_transform = good.transform, bad.transform
    recipient.classifier_ = good.classifier_
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("custom projection qualification",)
    recipient.last_transform_error_ = "custom diagnostic"
    predict = recipient.predict_with_probabilities
    head_errors = []

    def predict_then_probe(rows):
        recipient.transform = good_transform
        result = predict(rows)
        recipient.transform = bad_transform
        with pytest.raises(ValueError, match=(
                f"X has {bad.n_components} features, but KNeighborsClassifier is expecting {good.n_components} features"
        )) as caught:
            predict(rows)
        head_errors.append(str(caught.value))
        if failure == "propagated":
            raise caught.value
        return result

    recipient.predict_with_probabilities = predict_then_probe
    report = evaluate_classifier(recipient, X, y, threads=1)
    assert len(head_errors) == 1
    if failure == "propagated":
        assert report["status"] == "failed"
        assert report["error_type"] == "ValueError"
        assert report["error"] == head_errors[0]
        assert "predictions" not in report and "metrics" not in report
        reported_owner = bad
    else:
        assert report["status"] == ("valid" if good is recipient else "provisional_nonconvergence")
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], expected_labels)
        np.testing.assert_allclose(report["predictions"]["positive_class_probability"], expected_probabilities[:, 1])
        reported_owner = good

    diagnostic = report["diagnostics"]
    if reported_owner is recipient:
        assert diagnostic["last_transform_performed"] is True
        assert diagnostic["last_transform_converged"] is True
        assert diagnostic["last_transform_warnings"] == []
        assert diagnostic["last_transform_error"] is None
    else:
        assert diagnostic["last_transform_converged"] is False
        assert diagnostic["last_transform_warnings"] == ["custom projection qualification"]
        assert diagnostic["last_transform_error"] == "custom diagnostic"


@pytest.mark.parametrize("install_donor", [True, False])
def test_evaluation_uses_transform_selected_inside_prediction(binary_data, install_donor):
    X, y, _ = binary_data
    donor = model().fit(X, y)
    recipient = model().fit(X, y)
    recipient.last_transform_converged_ = False
    recipient.last_transform_warnings_ = ("custom projection qualification",)
    stock_transform = recipient.transform
    recipient.transform = stock_transform if install_donor else donor.transform
    predict = recipient.predict_with_probabilities

    def predict_with_replacement(rows):
        recipient.transform = donor.transform if install_donor else stock_transform
        return predict(rows)

    recipient.predict_with_probabilities = predict_with_replacement
    report = evaluate_classifier(recipient, X, y, threads=1)
    diagnostic = report["diagnostics"]
    if install_donor:
        assert report["status"] == "provisional_nonconvergence"
        assert diagnostic["last_transform_converged"] is False
        assert diagnostic["last_transform_warnings"] == ["custom projection qualification"]
    else:
        assert report["status"] == "valid"
        assert diagnostic["last_transform_performed"] is True
        assert diagnostic["last_transform_converged"] is True
        assert diagnostic["last_transform_warnings"] == []


def test_failed_training_projection_does_not_return_previous_cached_coordinates(binary_data):
    X, y, _ = binary_data
    estimator = model().fit(X, y)
    with patch.object(FeatureSPA, "transform", side_effect=RuntimeError("training projection failed")) as project:
        with pytest.raises(RuntimeError, match="training projection failed"):
            estimator.fit_transform(X, y)
    assert project.call_count == 1
    assert not hasattr(estimator, "classifier_")
    assert not hasattr(estimator, "training_coordinates_")


def test_custom_transform_failure_is_propagated(binary_data):
    X, y, _ = binary_data
    estimator = model()
    with patch.object(estimator, "transform", side_effect=RuntimeError("custom transform failed")) as transform:
        with pytest.raises(RuntimeError, match="custom transform failed"):
            estimator.fit_transform(X, y)
    assert transform.call_count == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["C", "strided_readonly"])
def test_reused_coordinates_preserve_spa_dtype_and_input_storage(binary_data, dtype, layout):
    X, y, _ = binary_data
    if layout == "strided_readonly":
        owner = np.full((len(X), 2 * X.shape[1]), -7., dtype=dtype)
        supplied = owner[:, ::2]
        supplied[:] = X
        supplied.setflags(write=False)
    else:
        owner = np.array(X, dtype=dtype, order="C")
        supplied = owner
    before = owner.copy()
    writeable = supplied.flags.writeable
    estimator = model()
    actual = estimator.fit_transform(supplied, y)
    assert actual.dtype == np.dtype("float64")
    np.testing.assert_allclose(actual, independent_projection(estimator, supplied), rtol=2e-11, atol=2e-11)
    np.testing.assert_array_equal(actual, estimator.training_coordinates_)
    np.testing.assert_array_equal(owner, before)
    assert supplied.flags.writeable == writeable
