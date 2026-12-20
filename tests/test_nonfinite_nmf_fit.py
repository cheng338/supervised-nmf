"""Reject nonfinite numerical results at the CD and MU training boundaries."""

import math
import pickle
import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import NMFClassifier, classifier


@pytest.fixture(scope="module", autouse=True)
def serial():
    with threadpool_limits(1):
        yield


X = np.array([[2, 1], [2, 1], [1, 2], [1, 2]], dtype=np.float32)
Y = np.array([0, 0, 1, 1])


def estimator(solver, **kwargs):
    return NMFClassifier(knn_policy="stock", n_components=1, n_neighbors=1, random_state=42, solver=solver,
                         max_iter=20, tol=0., screening="none", **kwargs)


def unexpected(*args, **kwargs):
    pytest.fail("An invalid result reached a later stage")


@pytest.mark.parametrize("solver", ["cd", "mu"])
@pytest.mark.parametrize("quantity,bad", [
    ("coordinates", np.nan), ("basis", -np.inf), ("reconstruction error", np.inf),
])
@pytest.mark.parametrize("mode,units,head,normalization,dtype", [
    ("auto", "raw", "knn", "none", np.float32),
    ("transform", "training_mean", "knn", "sd", np.float32),
    ("fit_transform", "training_mean", "logistic", "none", np.float64),
    ("transform", "raw", "linear_svm", "none", np.float64),
])
def test_invalid_joint_output_stops_before_reprojection_or_head(
        monkeypatch, solver, quantity, bad, mode, units, head, normalization, dtype):
    original = NMF.fit_transform

    def invalid(nmf, rows):
        coordinates = original(nmf, rows)
        if quantity == "coordinates":
            coordinates[-1, 0] = bad
        elif quantity == "basis":
            nmf.components_[0, -1] = bad
        else:
            nmf.reconstruction_err_ = bad
        return coordinates

    model = estimator(solver, classifier=head, knn_normalization=normalization,
                      training_coordinates=mode, nmf_input_scaling=units)
    monkeypatch.setattr(NMF, "fit_transform", invalid)
    monkeypatch.setattr(classifier, "_project_coordinates", unexpected)
    for cls in (KNeighborsClassifier, StandardScaler, LinearSVC):
        monkeypatch.setattr(cls, "fit", unexpected)
    with config_context(assume_finite=True), pytest.raises(FloatingPointError) as caught:
        model.fit(X.astype(dtype), Y)
    text = str(caught.value)
    assert solver.upper() in text and "factorization" in text and "nonfinite" in text
    assert quantity in text and units in text and np.dtype(dtype).name in text
    assert not hasattr(model, "decomposition_")


@pytest.mark.parametrize("solver", ["cd", "mu"])
@pytest.mark.parametrize("failure", ["coordinates", "reconstruction error"])
def test_invalid_training_projection_clears_failed_refit(monkeypatch, solver, failure):
    model = estimator(solver, training_coordinates="transform", nmf_input_scaling="raw")
    model.fit(X, Y)
    assert hasattr(model, "classifier_")
    with monkeypatch.context() as patch:
        if failure == "coordinates":
            patch.setattr(classifier, "_project_coordinates",
                          lambda *args: np.full((len(X), 1), np.inf, dtype=X.dtype))
            patch.setattr(KNeighborsClassifier, "fit", unexpected)
        else:
            patch.setattr(classifier, "reconstruction_error", lambda *args: np.nan)
        with pytest.raises(FloatingPointError,
                           match=f"{solver.upper()} training projection.*{failure}"):
            model.fit(X, Y)
    assert not any(k.endswith("_") and not k.startswith("_") for k in vars(model))
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert np.isfinite(model.fit(X, Y).reconstruction_err_)


@pytest.mark.parametrize("action", ["ignore", "error"])
def test_joint_failure_survives_convergence_warning_replay(monkeypatch, action):
    original = NMF.fit_transform

    def invalid(nmf, rows):
        coordinates = original(nmf, rows)
        warnings.warn("Stopped early", ConvergenceWarning)
        coordinates[-1, 0] = np.nan
        return coordinates

    monkeypatch.setattr(NMF, "fit_transform", invalid)
    with warnings.catch_warnings():
        warnings.simplefilter(action, ConvergenceWarning)
        with pytest.raises(FloatingPointError, match="CD factorization.*coordinates"):
            estimator("cd").fit(X, Y)


def test_native_factorization_error_is_preserved(monkeypatch):
    def aborted(nmf, rows):
        warnings.warn("Native overflow", RuntimeWarning)
        pytest.fail("The caller's warning filter did not interrupt factorization")

    monkeypatch.setattr(NMF, "fit_transform", aborted)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="Native overflow"):
            estimator("cd").fit(X, Y)


@pytest.mark.parametrize("solver", ["cd", "mu"])
@pytest.mark.parametrize("mode", ["auto", "transform"])
@pytest.mark.parametrize("dtype,scale", [(np.float32, 1e21), (np.float64, 1e155)])
def test_overflowed_norm_preserves_solve_and_fitted_report(solver, mode, dtype, scale):
    rows = X.astype(dtype) * dtype(scale)
    model = estimator(solver, training_coordinates=mode, nmf_input_scaling="raw")
    native = NMF(n_components=1, init="nndsvda", solver=solver, random_state=42, max_iter=20, tol=0.)
    with warnings.catch_warnings(record=True) as original:
        warnings.simplefilter("always")
        joint = native.fit_transform(rows)
    with warnings.catch_warnings(record=True) as observed, config_context(assume_finite=True):
        warnings.simplefilter("always")
        model.fit(rows, Y)
    np.testing.assert_array_equal(model.decomposition_.components_, native.components_)
    assert model.n_iter_ == native.n_iter_
    assert model.converged_
    if mode == "auto":
        np.testing.assert_array_equal(model.training_coordinates_, joint)
        assert [(w.category, str(w.message)) for w in observed] == [
            (w.category, str(w.message)) for w in original]
    # Exact optimum for these four rows, including the rounding of the input.
    expected = math.sqrt(2) * float(dtype(scale))
    for actual in (model.reconstruction_err_, model.factorization_reconstruction_err_):
        assert actual == pytest.approx(expected, rel=2e-6)
    assert model.decomposition_.reconstruction_err_ == model.factorization_reconstruction_err_
    if np.isposinf(native.reconstruction_err_):
        receipt = model.reconstruction_error_recovery_["factorization"]
        assert receipt == dict(original="+inf", method="scaled_float64", dtype=rows.dtype.name,
                               value=model.factorization_reconstruction_err_)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(rows), model.predict(rows))
    model.fit(X, Y)
    assert not hasattr(model, "reconstruction_error_recovery_")


@pytest.mark.parametrize("solver", ["cd", "mu"])
def test_recover_only_reprojected_norm(monkeypatch, solver):
    rows = X * np.float32(1e19)
    model = estimator(solver, training_coordinates="transform", nmf_input_scaling="raw")
    monkeypatch.setattr(classifier, "_project_coordinates",
                        lambda *args: np.zeros((len(X), 1), dtype=rows.dtype))
    monkeypatch.setattr(classifier, "reconstruction_error", lambda *args: np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(rows, Y)
    assert model.factorization_reconstruction_err_ == pytest.approx(math.sqrt(2) * 1e19)
    assert model.reconstruction_err_ == pytest.approx(math.sqrt(20) * 1e19)
    assert set(model.reconstruction_error_recovery_) == {"training_projection"}
    assert model.reconstruction_error_recovery_["training_projection"]["value"] == model.reconstruction_err_


@pytest.mark.parametrize("limit", [1, 9, 10, 80])
def test_joint_mu_positive_tolerance_does_not_infer_stopping_safety(monkeypatch, limit):
    rows = X * np.float32(1e21)
    model = estimator("mu", nmf_input_scaling="raw")
    original = NMF.fit_transform

    def overflow(nmf, x):
        w = original(nmf, x)
        nmf.reconstruction_err_ = np.inf
        return w

    monkeypatch.setattr(NMF, "fit_transform", overflow)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(rows, Y)
        assert model.reconstruction_error_recovery_["factorization"]["original"] == "+inf"
        model.set_params(max_iter=limit, tol=1e-4)
        with pytest.raises(FloatingPointError, match="MU factorization.*reconstruction error"):
            model.fit(rows, Y)
    assert not hasattr(model, "reconstruction_error_recovery_")
    assert not hasattr(model, "classifier_")


def test_joint_mu_does_not_consult_custom_equality_to_certify_zero_tolerance(monkeypatch):
    class Approximate(float):
        def __eq__(self, value):
            return abs(float(self) - value) < .001

    original = NMF.fit_transform

    def overflow(nmf, x):
        w = original(nmf, x)
        nmf.reconstruction_err_ = np.inf
        return w

    monkeypatch.setattr(NMF, "fit_transform", overflow)
    model = estimator("mu", nmf_input_scaling="raw").set_params(tol=Approximate(1e-4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(FloatingPointError, match="MU factorization.*reconstruction error"):
            model.fit(X * np.float32(1e21), Y)


def test_recovery_rejects_ambiguous_or_out_of_range_residuals():
    from supervised_nmf._residual import recover_overflowed_norm

    x = np.full((1, 1), 2.**600)
    w = np.array([[2.**600, 2.**548, 2.**547]])
    assert recover_overflowed_norm(x, w, np.ones((3, 1))) is None
    for dtype in (np.float32, np.float64):
        peak = np.full((1, 1), np.finfo(dtype).max, dtype=dtype)
        two = np.array([[2]], dtype=dtype)
        assert recover_overflowed_norm(peak, peak, two) is None
        assert recover_overflowed_norm(peak, -two, two) is None
        assert recover_overflowed_norm(np.repeat(peak, 2, axis=0),
                                       np.zeros((2, 1), dtype=dtype), two) is None
        assert recover_overflowed_norm(two, two, two) is None


@pytest.mark.parametrize("blocks", [False, True])
def test_recovery_rejects_ambiguous_upper_limit(blocks):
    from supervised_nmf._residual import recover_overflowed_norm

    # Each small contribution can disappear when added separately. Together
    # they take the true norm past the largest representable float64 value.
    if blocks:
        x = np.zeros((385, 1))
        x[128::128, 0] = 2.**997
    else:
        x = np.full((1, 4), 2.**997)
    x[0, 0] = np.finfo(np.float64).max
    w, h = np.zeros((len(x), 1)), np.ones((1, x.shape[1]))
    assert recover_overflowed_norm(x, w, h) is None
    assert recover_overflowed_norm(x / 2, w, h) == pytest.approx(x[0, 0] / 2, rel=1e-14)


def test_scaled_recovery_uses_later_blocks_and_retains_input():
    from supervised_nmf._residual import recover_overflowed_norm

    x = np.ones((513, 2), dtype=np.float32)
    x[-1, 1] = 4e20
    data = x.copy()
    result = recover_overflowed_norm(x, np.ones((513, 1), dtype=x.dtype),
                                     np.ones((1, 2), dtype=x.dtype))
    assert result == float(x[-1, 1])
    np.testing.assert_array_equal(x, data)


def test_recovered_projection_restores_original_units_and_rejects_out_of_range(monkeypatch):
    model = estimator("cd", nmf_input_scaling="training_mean", training_coordinates="transform")
    monkeypatch.setattr(classifier, "_project_coordinates",
                        lambda *args: np.full((len(X), 1), 1e20, dtype=X.dtype))
    monkeypatch.setattr(classifier, "reconstruction_error", lambda *args: np.inf)
    model.fit(X, Y)
    recovery = model.reconstruction_error_recovery_["training_projection"]
    assert model.nmf_input_scale_ == 1.5
    assert model.reconstruction_err_ == recovery["value"] * model.nmf_input_scale_
    assert model.factorization_reconstruction_err_ == (
        model.decomposition_.reconstruction_err_ * model.nmf_input_scale_)

    monkeypatch.setattr(classifier, "_project_coordinates",
                        lambda *args: np.full((len(X), 1), 1e200))
    with pytest.raises(FloatingPointError, match="original units"):
        model.fit(X.astype(np.float64) * 1e155, Y)
    assert not hasattr(model, "reconstruction_error_recovery_")
    assert not hasattr(model, "decomposition_")


@pytest.mark.parametrize("bad", [np.nan, -np.inf])
def test_only_positive_infinity_can_be_recovered(monkeypatch, bad):
    original = NMF.fit_transform

    def invalid(nmf, rows):
        w = original(nmf, rows)
        nmf.reconstruction_err_ = bad
        return w

    monkeypatch.setattr(NMF, "fit_transform", invalid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(FloatingPointError, match="CD factorization.*reconstruction error"):
            estimator("cd", nmf_input_scaling="raw").fit(X * np.float32(1e21), Y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["C", "F", "slice", "swapped"])
@pytest.mark.parametrize("size", [0, 1, 8191, 8192, 16384])
def test_numerical_guard_matches_finite_mask_for_all_layouts(dtype, layout, size):
    solver = NMF(solver="cd")
    rows = np.ones((size, 2 if layout == "slice" else 1), dtype=dtype)
    if layout == "slice":
        rows = rows[:, ::2]
    elif layout == "swapped":
        rows = rows.astype(rows.dtype.newbyteorder())
    elif layout == "F" and size % 4 == 0:
        rows = np.asfortranarray(rows.reshape(size // 4, 4))

    def check():
        view = rows.view()
        view.flags.writeable = False
        classifier._check_nmf_output(view, "coordinates", "factorization", solver, rows.dtype, "raw")

    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        check()
        if not size:
            return
        for finite in (np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal, -0., -1.):
            rows.flat[size // 2] = finite
            check()
        rows.fill(1)
        # Include both signs of NaN and a signaling NaN without converting
        # the bit pattern through Python float.
        invalid = [np.inf, -np.inf, np.nan, -np.nan]
        for index in (0, size // 2, size - 1):
            for bad in invalid:
                rows.flat[index] = bad
                with pytest.raises(FloatingPointError, match="CD factorization.*coordinates"):
                    check()
            if rows.dtype.isnative:
                bits = rows.view(np.uint32 if dtype is np.float32 else np.uint64)
                bits.flat[index] = 0x7f800001 if dtype is np.float32 else 0x7ff0000000000001
                with pytest.raises(FloatingPointError, match="CD factorization.*coordinates"):
                    check()
            rows.flat[index] = 1


@pytest.mark.parametrize("dtype", [float, np.float32, np.float64])
def test_scalar_guard_preserves_finite_precision_and_rejects_invalid(dtype):
    model = NMF(solver="cd")
    for value in [dtype(0.), dtype(np.finfo(dtype).max), dtype(np.finfo(dtype).smallest_subnormal)]:
        assert classifier._checked_training_error(value, X, X, model, "raw", "factorization", {}) is value
    for value in [dtype(np.nan), dtype(-np.inf)]:
        with pytest.raises(FloatingPointError, match="CD factorization.*reconstruction error"):
            classifier._checked_training_error(value, X, X, model, "raw", "factorization", {})
