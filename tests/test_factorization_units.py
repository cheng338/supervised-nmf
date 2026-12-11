"""Training-derived CD/MU units and the public original-feature representation."""

import pickle

import numpy as np
import pytest
from scipy.optimize import nnls
from sklearn.base import clone
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import FeatureSPA, NMFClassifier
from supervised_nmf.evaluation import calibration_search, evaluate_classifier


@pytest.fixture(scope="module", autouse=True)
def serial():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(803)
    basis = np.array([[4, 1, 2, 1], [1, 3, 1, 5]])
    latent = rng.integers(1, 64, (54, 2))
    rows = (latent @ basis + rng.integers(0, 8, (54, 4))) / 8
    # This high-valued discarded feature makes a pre-screening mean incorrect.
    rows = np.column_stack((rows, np.full(54, 8192.0)))
    labels = (latent[:44, 0] > np.median(latent[:44, 0])).astype(int)
    rows.flags.writeable = False
    return rows[:44], labels, rows[44:]


def estimator(solver, **changes):
    settings = dict(screening="absolute",
                    score_threshold=0, n_components=2, n_neighbors=3,
                    max_iter=40, tol=0, random_state=17,
                    logistic_C=.4, logistic_tol=1e-9, svm_C=.4, svm_tol=1e-9,
                    knn_n_jobs=1, projection_workers=1, projection_native_threads=1)
    return NMFClassifier(solver=solver, **(settings | changes))


def sklearn_reference(solver, rows, scale):
    reference = NMF(n_components=2, init="nndsvda", solver=solver, beta_loss="frobenius",
                    max_iter=40, tol=0, random_state=17)
    joint = reference.fit_transform(rows / scale)
    return reference, joint


def projected(reference, rows, scale, mode):
    canonical = rows / scale
    if mode == "rowwise":
        return np.vstack([reference.transform(row[None, :]) for row in canonical])
    return reference.transform(canonical)


@pytest.mark.parametrize("policy", ["training_mean", "raw", np.str_("training_mean")])
def test_report_reconstruction_error_identifies_its_fitted_units(data, policy):
    x, y, _ = data
    model = estimator("cd", nmf_input_scaling=policy, training_coordinates="transform").fit(x, y)
    pending = "raw" if policy == "training_mean" else "training_mean"
    model.set_params(nmf_input_scaling=pending)
    report = evaluate_classifier(model, x, y, threads=1)
    decomposition = report["diagnostics"]["decomposition"]
    assert decomposition["nmf_input_scaling"] == policy
    assert decomposition["nmf_input_scale"] == model.nmf_input_scale_
    physical_error = decomposition["nmf_input_scale"] * decomposition["reconstruction_err"]
    assert physical_error == model.factorization_reconstruction_err_


@pytest.mark.parametrize(("solver", "mode"), [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
@pytest.mark.parametrize("policy", ["auto", "fit_transform", "transform"])
def test_original_unit_factors_errors_and_coordinates(data, solver, mode, policy):
    x, y, query = data
    x, query = x * 2**-36, query * 2**-36
    model = estimator(solver, mu_projection=mode, training_coordinates=policy).fit(x, y)
    assert model.get_params()["nmf_input_scaling"] == "training_mean"
    assert model.nmf_input_scaling_ == "training_mean"
    np.testing.assert_array_equal(model.selected_features_, np.arange(4))
    selected = x[:, :4]
    scale = selected.mean()
    assert model.nmf_input_scale_ == pytest.approx(scale, rel=2e-15, abs=0)
    ref, joint = sklearn_reference(solver, selected, scale)
    train = projected(ref, selected, scale, mode) if policy == "transform" else joint
    test = projected(ref, query[:, :4], scale, mode)
    np.testing.assert_allclose(model.training_coordinates_, train, rtol=3e-9, atol=2e-10)
    np.testing.assert_allclose(model.transform(query), test, rtol=3e-9, atol=2e-10)
    np.testing.assert_allclose(model.selected_components_ / scale, ref.components_,
                               rtol=3e-9, atol=2e-10)
    np.testing.assert_allclose(model.decomposition_.components_, ref.components_, rtol=3e-9, atol=2e-10)
    np.testing.assert_array_equal(model.components_[:, :4], model.selected_components_)
    np.testing.assert_array_equal(model.components_[:, 4], np.zeros(2))
    assert model.training_projection_performed_ == (policy == "transform")
    assert model.training_coordinates_mode_ == ("transform" if policy == "transform" else "fit_transform")
    for w, error in ((joint, model.factorization_reconstruction_err_), (train, model.reconstruction_err_)):
        expected = np.linalg.norm(selected - w @ model.selected_components_)
        assert error == pytest.approx(expected, rel=2e-9, abs=0)
    assert model.decomposition_.reconstruction_err_ == pytest.approx(ref.reconstruction_err_, rel=2e-9)


@pytest.mark.parametrize("solver", ["cd", "mu"])
@pytest.mark.parametrize("head", ["knn", "knn_sd", "logistic", "linear_svm"])
def test_heads_use_dimensionless_coordinates_under_global_unit_changes(data, solver, head):
    x, y, query = data
    if head == "knn_sd":
        reference = make_pipeline(StandardScaler(with_mean=False), KNeighborsClassifier(n_neighbors=3))
    elif head == "knn":
        reference = KNeighborsClassifier(n_neighbors=3)
    elif head == "logistic":
        reference = make_pipeline(StandardScaler(), LogisticRegression(C=.4, solver="lbfgs", tol=1e-9, random_state=17))
    else:
        reference = LinearSVC(C=.4, dual=False, loss="squared_hinge", tol=1e-9, max_iter=20000, random_state=17)
    solver_ref, train = sklearn_reference(solver, x[:, :4], x[:, :4].mean())
    reference.fit(train, y)
    test = projected(solver_ref, query[:, :4], x[:, :4].mean(), "rowwise" if solver == "mu" else "batch")
    for factor in (1., 2.**-36, 2.**32):
        model = estimator(solver, classifier="knn" if head == "knn_sd" else head,
                          knn_normalization="sd" if head == "knn_sd" else "none").fit(factor * x, y)
        if head == "linear_svm":
            labels, scores = model.predict_with_decision_function(factor * query)
            expected_scores = reference.decision_function(test)
        else:
            labels, scores = model.predict_with_probabilities(factor * query)
            expected_scores = reference.predict_proba(test)
        np.testing.assert_allclose(scores, expected_scores, rtol=3e-8, atol=3e-8)
        np.testing.assert_array_equal(labels, reference.predict(test))
        np.testing.assert_array_equal(model.predict(factor * query), labels)


def test_scale_learned_independently_inside_each_calibration_fold(data, monkeypatch):
    x, y, _ = data
    folds = list(StratifiedKFold(3, shuffle=True, random_state=29).split(x, y))
    expected = [x[train, :4].mean() for train, _ in folds] + [x[:, :4].mean()]
    assert len(set(expected)) == len(expected)
    observed = []
    fit = NMFClassifier.fit

    def record(model, rows, labels):
        fit(model, rows, labels)
        observed.append(model.nmf_input_scale_)
        return model

    monkeypatch.setattr(NMFClassifier, "fit", record)
    result = calibration_search(estimator("cd"), {"n_components": [2]}, x, y, cv=3, folds=folds, threads=1)
    assert result.report["candidates"][0]["valid"]
    np.testing.assert_allclose(observed, expected, rtol=2e-15, atol=0)
    for row, scale in zip(result.report["candidates"][0]["folds"], expected[:-1], strict=True):
        decomposition = row["diagnostics"]["decomposition"]
        assert decomposition["nmf_input_scaling"] == "training_mean"
        assert decomposition["nmf_input_scale"] == pytest.approx(scale, rel=2e-15, abs=0)


@pytest.mark.parametrize(("solver", "mode"), [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
@pytest.mark.parametrize(("dtype", "power"), [(np.float32, -90), (np.float32, 90),
                                              (np.float64, -750), (np.float64, 750)])
def test_rank_one_extreme_training_units_zero_and_mixed_queries(solver, mode, dtype, power):
    rows = np.array([[1, 4], [2, 5], [2, 7], [4, 3], [5, 2], [6, 1]], dtype=dtype)
    x = np.ldexp(rows, power)
    model = estimator(solver, n_components=1, screening="none", mu_projection=mode).fit(x, [0, 0, 0, 1, 1, 1])
    basis = model.decomposition_.components_.copy()
    assert basis.dtype == dtype
    # Evaluate the original-unit h.x / h.h after an exact binary rescaling.
    h = np.ldexp(model.selected_components_.astype(np.float64)[0], -power)
    query = np.array([[0, 0], [1, 4], [2, 1]], dtype=dtype)
    expected = (query.astype(np.float64) @ h / (h @ h))[:, None]
    for query_dtype in dict.fromkeys((dtype, np.float64)):
        supplied = np.ldexp(query.astype(query_dtype), power)
        supplied.flags.writeable = False
        coordinates = model.transform(supplied)
        assert coordinates.dtype == query_dtype
        assert coordinates[0, 0] == 0
        np.testing.assert_allclose(coordinates, expected, rtol=4e-6 if dtype == np.float32 else 2e-12, atol=0)
        np.testing.assert_array_equal(model.decomposition_.components_, basis)


@pytest.mark.parametrize("mode", ["batch", "rowwise"])
def test_live_canonical_basis_and_subnormal_query_follow_the_fitted_mu_policy(mode):
    x = np.ldexp(np.array([[1., 2.], [2., 1.], [1., 1.], [4., 4.]]), 700)
    model = estimator("mu", n_components=1, screening="none", mu_projection=mode).fit(x, [0, 0, 1, 1])
    assert model.nmf_input_scale_ == np.ldexp(1., 701)
    tiny = np.nextafter(0., 1.)
    query = np.ldexp(np.array([[0., 0.], [tiny, 0.], [2 * tiny, tiny]]), 701)
    for replacement in (False, True):
        if replacement:
            model.decomposition_.components_ = np.array([[2 * tiny, 0.]])
        else:
            model.decomposition_.components_[:] = [[tiny, 0.]]
        basis = model.decomposition_.components_.copy()
        expected = np.array([[0.], [1.], [2.]]) / (2 if replacement else 1)
        np.testing.assert_array_equal(model.transform(query), expected)
        np.testing.assert_array_equal(model.decomposition_.components_, basis)
    with pytest.raises(FloatingPointError):
        model.transform(np.array([[tiny, tiny]]))


@pytest.mark.parametrize(("solver", "mode"), [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
def test_mixed_dtype_widens_before_division_and_on_float32_range_loss(solver, mode):
    rows = np.array([[1., 5.], [2., 4.], [4., 2.], [5., 1.]])
    for x, query in ((rows, np.array([[1., 0.]], np.float32)),
                     (np.ldexp(rows.astype(np.float32), 90),
                      np.array([[np.finfo(np.float32).smallest_subnormal, 0.]], np.float32))):
        model = estimator(solver, n_components=1, screening="none", mu_projection=mode).fit(x, [0, 0, 1, 1])
        model.decomposition_.components_[:] = [[1., 0.]]
        coords = model.transform(query)
        assert coords.dtype == np.float64
        expected = query.astype(np.float64)[:, :1] / model.nmf_input_scale_
        np.testing.assert_allclose(coords, expected, rtol=3e-12, atol=0)
        assert model.decomposition_.components_.dtype == x.dtype


@pytest.mark.parametrize("mode", ["rowwise", "batch"])
def test_subnormal_float32_unit_conversion_preserves_the_same_row_in_different_queries(mode):
    rows = np.array([[1, 5], [2, 4], [4, 2], [5, 1]], dtype=np.float32)
    model = estimator("mu", n_components=1, screening="none", mu_projection=mode).fit(rows, [0, 0, 1, 1])
    assert model.nmf_input_scale_ == 3
    tiny = np.finfo(np.float32).smallest_subnormal
    model.decomposition_.components_[:] = [[tiny, 0]]
    query = np.array([[2 * tiny, 0], [tiny, 0]], dtype=np.float32)
    for batch in (query[:1], query):
        result = model.transform(batch)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result[:, 0], [2/3, 1/3][:len(batch)], rtol=1e-12, atol=0)


@pytest.mark.parametrize(("solver", "mode"), [("cd", "auto"), ("mu", "batch"), ("mu", "rowwise")])
@pytest.mark.parametrize("override", ["instance", "subclass"])
def test_custom_nested_projection_receives_canonical_rows_and_retains_dispatch(data, solver, mode, override):
    x, y, query = data
    model = estimator(solver, mu_projection=mode).fit(x, y)
    basis = model.decomposition_.components_
    supplied = query.astype(np.float32)
    calls = []

    def transform(rows):
        calls.append(rows.copy())
        return np.full((len(rows), 2), 7, dtype=np.float32)

    if override == "instance":
        model.decomposition_.transform = transform
    else:
        class CustomNMF(NMF):
            def transform(self, rows):
                assert self.components_ is basis
                return transform(rows)

        model.decomposition_.__class__ = CustomNMF
    if mode == "rowwise":
        with pytest.raises(ValueError, match="standard fitted"):
            model.transform(supplied)
        assert not calls
    else:
        result = model.transform(supplied)
        assert len(calls) == 1 and calls[0].dtype == np.float32
        expected = supplied[:, :4].astype(np.float64) / model.nmf_input_scale_
        np.testing.assert_allclose(calls[0], expected, rtol=2e-7, atol=0)
        np.testing.assert_array_equal(result, np.full((len(supplied), 2), 7, dtype=np.float32))
    assert model.decomposition_.components_ is basis


@pytest.mark.parametrize("solver", ["cd", "mu"])
def test_historical_raw_fit_without_unit_fields_predicts_and_clones(data, solver):
    x, y, query = data
    model = estimator(solver, nmf_input_scaling="raw").fit(x, y)
    ref, joint = sklearn_reference(solver, x[:, :4], 1.)
    coords = projected(ref, query[:, :4], 1., "rowwise" if solver == "mu" else "batch")
    reference = KNeighborsClassifier(n_neighbors=3).fit(joint, y)
    # Recreate the previous field layout starting with the historical raw fit.
    del model.nmf_input_scaling
    for key in ("nmf_input_scaling_", "nmf_input_scale_"):
        vars(model).pop(key, None)
    np.testing.assert_allclose(model.transform(query), coords, rtol=3e-11, atol=1e-12)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.transform(query), coords, rtol=3e-11, atol=1e-12)
    np.testing.assert_array_equal(restored.predict_proba(query), reference.predict_proba(coords))
    assert restored.get_params()["nmf_input_scaling"] == "raw"
    copied = clone(restored).fit(x, y)
    np.testing.assert_allclose(copied.training_coordinates_, joint, rtol=3e-11, atol=1e-12)


@pytest.mark.parametrize("policy", ["raw", "training_mean"])
def test_current_transform_skips_historical_layout_check(data, monkeypatch, policy):
    from supervised_nmf import classifier as classifier_module

    x, y, query = data
    model = estimator("cd", nmf_input_scaling=policy).fit(x, y)
    restored = pickle.loads(pickle.dumps(model))
    expected = model.transform(query)

    class UnexpectedLayoutCheck:
        def isdisjoint(self, state):
            pytest.fail("A fitted unit policy should bypass historical layout detection")

    monkeypatch.setattr(classifier_module, "_NMF_UNIT_FIELDS", UnexpectedLayoutCheck())
    for current in (model, restored):
        np.testing.assert_array_equal(current.transform(query), expected)


@pytest.mark.parametrize("stored_policy", [True, False])
def test_transform_preserves_subclass_unit_policy_lookup(data, monkeypatch, stored_policy):
    class CustomUnits(NMFClassifier):
        pass

    x, y, query = data
    model = CustomUnits(**estimator("cd", nmf_input_scaling="raw").get_params()).fit(x, y)
    expected = model.transform(query)
    if stored_policy:
        model.nmf_input_scaling_ = "overridden by the descriptor"
    else:
        del model.nmf_input_scaling_
    calls = []

    def fitted_policy(instance):
        calls.append(instance)
        return "raw"

    monkeypatch.setattr(CustomUnits, "nmf_input_scaling_", property(fitted_policy), raising=False)
    np.testing.assert_array_equal(model.transform(query), expected)
    assert calls == [model]

    failure = AttributeError("unit policy descriptor failed")

    def unavailable(instance):
        raise failure

    monkeypatch.setattr(CustomUnits, "nmf_input_scaling_", property(unavailable))
    with pytest.raises(AttributeError) as caught:
        model.transform(query)
    assert caught.value is failure

    # A live historical model has no instance unit fields. Its class can still declare a descriptor.
    vars(model).pop("nmf_input_scaling_", None)
    del model.nmf_input_scaling, model.nmf_input_scale_
    np.testing.assert_array_equal(model.transform(query), expected)


@pytest.mark.parametrize("removed", [
    ("nmf_input_scaling_", "nmf_input_scale_"),
    ("nmf_input_scaling", "nmf_input_scaling_"),
    ("nmf_input_scale_",),
])
def test_incomplete_current_normalized_state_never_projects_as_raw(data, removed):
    x, y, query = data
    model = estimator("cd").fit(x, y)
    for field in removed:
        delattr(model, field)
    for current in (model, pickle.loads(pickle.dumps(model))):
        with pytest.raises(AttributeError, match="nmf_input_scal"):
            current.transform(query)


def test_new_fit_retains_fitted_units_across_pickle_and_pending_refit(data):
    x, y, query = data
    model = estimator("cd").fit(x, y)
    original = model.transform(query)
    model.set_params(nmf_input_scaling="raw")
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.transform(query), original)
    assert restored.nmf_input_scaling_ == "training_mean"
    assert clone(restored).get_params()["nmf_input_scaling"] == "raw"
    restored.fit(x, y)
    ref, joint = sklearn_reference("cd", x[:, :4], 1.)
    np.testing.assert_allclose(restored.training_coordinates_, joint, rtol=3e-11, atol=1e-12)
    np.testing.assert_allclose(restored.transform(query), ref.transform(query[:, :4]), rtol=3e-11, atol=1e-12)
    with pytest.raises(ValueError, match="nmf_input_scaling"):
        restored.set_params(nmf_input_scaling="unknown").fit(x, y)
    assert not any(key.endswith("_") for key in vars(restored))


def test_spa_preserves_anchors_raw_public_basis_and_nnls_map(data):
    x, y, query = data
    reference = FeatureSPA(n_components=2, projection_solver="scipy").fit(x[:, :4])
    expected = np.vstack([nnls(reference.components_.T, row)[0] for row in query[:, :4]])
    for policy in ("raw", "training_mean"):
        model = estimator("spa", nmf_input_scaling=policy, projection_solver="scipy").fit(x, y)
        np.testing.assert_array_equal(model.decomposition_.anchor_indices_, reference.anchor_indices_)
        np.testing.assert_allclose(model.selected_components_, reference.components_, rtol=2e-12, atol=1e-13)
        np.testing.assert_allclose(model.transform(query), expected, rtol=2e-11, atol=1e-12)


@pytest.mark.parametrize("mode", ["batch", "rowwise"])
def test_float64_subnormal_conversion_keeps_accurate_rank_one_coefficients(mode):
    m = float(np.finfo(np.float64).smallest_subnormal)
    rows = np.array([[1., 5.], [2., 4.], [4., 2.], [5., 1.]])
    model = estimator("mu", n_components=1, screening="none", mu_projection=mode).fit(rows, [0, 0, 1, 1])
    assert model.nmf_input_scale_ == 3
    model.decomposition_.components_[:] = [[m, 0]]
    np.testing.assert_array_equal(model.transform([[3 * m, 0.]]), [[1.]])
    # The exact coefficient is k/3. Rounding the converted query to one
    # or two minimal subnormals would produce the wrong normal coefficient.
    for k in (2, 4, 5):
        with pytest.raises(FloatingPointError, match="relative precision"):
            model.transform([[k * m, 0.]])


def test_subnormal_training_mean_checks_relative_precision_before_fitting():
    from supervised_nmf._input_units import training_mean

    m = float(np.finfo(np.float64).smallest_subnormal)
    assert training_mean(np.array([m, 3 * m, m, 3 * m])) == 2 * m
    # Upper subnormals can round to a different value and still have
    # float64-scale relative accuracy. The exact mean here is (k + 1/2)m.
    k = 2 ** 50
    assert training_mean(np.array([k * m, (k + 1) * m])) == k * m
    model = estimator("cd", n_components=1, screening="none", n_neighbors=1)
    with pytest.raises(FloatingPointError, match="screened training mean loses relative precision"):
        model.fit(np.array([[m], [2 * m], [m], [2 * m]]), [0, 0, 1, 1])
    assert not hasattr(model, "classifier_")


def test_subnormal_unit_and_error_restoration_accept_accurate_rounding():
    from supervised_nmf._input_units import convert_units, original_error

    m = float(np.finfo(np.float64).smallest_subnormal)
    for result in (convert_units(np.array([4 * m]), .75, restore=True)[0], original_error(4 * m, .75)):
        assert result == 3 * m
    # 2**50 is 1 mod 3. Rounding its quotient down by one third of an ulp
    # still satisfies the relative tolerance, even though the result is subnormal.
    k = 2 ** 50
    assert convert_units(np.array([k * m]), 3.)[0] == (k // 3) * m
    # (k + 1)*3/4 is three quarters of an ulp above an even integer.
    expected = (3 * k // 4 + 1) * m
    assert convert_units(np.array([(k + 1) * m]), .75, restore=True)[0] == expected
    assert original_error((k + 1) * m, .75) == expected
    with pytest.raises(FloatingPointError, match="relative precision"):
        convert_units(np.array([2 * m]), .75, restore=True)
    with pytest.raises(FloatingPointError, match="reconstruction error loses relative precision"):
        original_error(2 * m, .75)
