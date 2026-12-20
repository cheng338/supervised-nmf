"""Regressions for pair projection and sensitivity in fitted SPA models."""
from fractions import Fraction
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from supervised_nmf import FeatureSPA, NMFClassifier, _nnls, _nnls_exact, _projection
from supervised_nmf._projection_coverage import _projection_warning_coverage


@pytest.fixture(autouse=True)
def one_thread():
    with threadpool_limits(1):
        yield


def _model_data(scale=32768., offset=0., power=38):
    t = 2.**-power
    w = np.array([[0., 1.], [t, 1.], [0., .5], [t, .5], [0., 1.5], [t, 1.5]])
    w[:, 0] += offset
    x = np.column_stack([w, scale * w.sum(axis=1), scale * w.sum(axis=1)])
    q = x[:2].copy()
    q[:, 2] += .5 * scale
    q[:, 3] -= .5 * scale
    return x, np.array([0, 1, 0, 1, 0, 1]), q


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
@pytest.mark.parametrize("scale,offset,power", [(32768., 0., 38), (32768., 2.**-20, 38),
                                                 (59., .5, 46)])
def test_tiny_anchors_and_shifted_coordinates(solver, scale, offset, power):
    x, y, q = _model_data(scale, offset, power)
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn",
                          n_neighbors=1, knn_normalization="sd", knn_n_jobs=1,
                          projection_solver=solver, projection_workers=1,
                          projection_native_threads=1, random_state=42).fit(x, y)
    cols = model.decomposition_.anchor_indices_
    np.testing.assert_array_equal(np.sort(cols), [0, 1])
    np.testing.assert_array_equal(model.training_coordinates_, x[:, cols])
    # The opposite perturbations on the two identical rows cancel exactly.
    for queries in (q[:1], q, np.tile(q, (17, 1))):
        np.testing.assert_array_equal(model.transform(queries), queries[:, cols])
        np.testing.assert_array_equal(model.predict(queries), np.arange(len(queries)) % 2)


@pytest.mark.parametrize("cap", [3, 4, 5, 6, None])
@pytest.mark.parametrize("shift", [-600, 0, 600])
def test_positive_zero_and_negative_side_of_face(cap, shift):
    c = 32768.
    design = np.vstack([np.eye(2), np.full((2, 2), c)])
    a, t = .5, 2.**-38
    rows = np.array([[a + x, 1 + a, c * (1+x) + c/2 - a/(2*c),
                      c * (1+x) - c/2 - a/(2*c)] for x in (-t, 0., t)])
    design, rows = np.ldexp(design, shift), np.ldexp(rows, shift)
    expected = [[0., float(1 - Fraction(t) * int(2*c**2) / int(1 + 2*c**2))],
                [0., 1.], [t, 1.]]
    np.testing.assert_array_equal(_nnls.project_nnls(design, rows, maxiter=cap), expected)


@pytest.mark.parametrize("k", [175, 176, 420])
@pytest.mark.parametrize("matched", [False, True])
def test_irrelevant_row_preserves_exact_face(k, matched):
    c, v = 32768., 2.**-k
    design = np.array([[1., 0.], [0., 1.], [c, c], [c, c], [0., v if matched else 0.]])
    target = np.array([[0., 1., 1.5*c, .5*c, v]])
    np.testing.assert_array_equal(_nnls.project_nnls(design, target), [[0., 1.]])


@pytest.mark.parametrize("width", [3, 32])
def test_fixed_qr_model_keeps_decisions_across_worker_blocks(width):
    x, y, q = _model_data()
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn",
                          n_neighbors=1, knn_normalization="sd", knn_n_jobs=1,
                          projection_solver="qr", projection_batch_size=width,
                          projection_native_threads=1, projection_workers=1,
                          random_state=42).fit(x, y)
    # A whole call admits QR. A three-row worker block and the final
    # singleton of the 32-row partition take the direct solver instead.
    indices = np.arange(513) % 2
    rows = q[indices]
    expected = rows[:, model.decomposition_.anchor_indices_]
    for workers in (1, 2):
        model.set_params(projection_workers=workers)
        with _projection_warning_coverage(observe_stock=True) as record:
            projected = model.transform(rows)
        if workers == 2:
            assert record.state == "worker_observed"
        np.testing.assert_array_equal(projected, expected)
        np.testing.assert_array_equal(model.predict(rows), y[indices])


def test_sensitivity_survives_transport_and_clears_on_refit():
    x, _, q = _model_data(59., .5, 46)
    model = FeatureSPA(2, projection_solver="qr", projection_batch_size=32,
                       projection_native_threads=1, projection_workers=2).fit(x)
    restored = pickle.loads(pickle.dumps(model))
    rows = np.tile(q, (257, 1))[:513]
    with _projection_warning_coverage(observe_stock=True) as record:
        result = restored.transform(rows)
    np.testing.assert_array_equal(result, rows[:, restored.anchor_indices_])
    assert record.state == "worker_observed"
    assert restored._sensitive_pair_
    restored.fit(np.eye(2))
    assert not restored._sensitive_pair_
    restored.set_params(n_components=3).fit(np.eye(3))
    assert not hasattr(restored, "_sensitive_pair_")


def test_separate_reversible_groups_update_the_basis_atomically(monkeypatch):
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    mix = np.array([[1., 0.], [0., 1.], [2.**-600, 2.**-600], [2.**600, 2.**600]])
    rows = mix @ design.T
    original = _nnls._pair_refine
    calls = []

    def observe(a, b, z, *args, **kwargs):
        calls.append(z.copy())
        return original(a, b, z, *args, **kwargs)

    monkeypatch.setattr(_nnls, "_pair_refine", observe)
    result = _nnls.project_nnls(design, rows, _basis_fit=True)
    np.testing.assert_array_equal(result, mix)
    assert len(calls) == 3

    def veto(a, b, z, *args, **kwargs):
        z[:] = 3.
        return b.max() < .75

    monkeypatch.setattr(_nnls, "_pair_refine", veto)
    with patch.object(_nnls, "_project_unscaled", side_effect=lambda a, b, *args, **kw: np.ones((len(b), 2))):
        result = _nnls.project_nnls(design, rows, _basis_fit=True)
    np.testing.assert_array_equal(result, np.ones_like(mix))


@pytest.mark.parametrize("case", ["valid", "status", "invalid", "exception", "veto", "budget"])
def test_failed_verification_after_bvls(case, monkeypatch):
    design = np.vstack([np.eye(2), np.full((2, 2), 32768.)])
    row = np.array([0., 1., 49152., 16384.])

    def recovery(*args, **kwargs):
        assert kwargs["max_iter"] == 6
        if case == "exception":
            raise RuntimeError("failed bounded solve")
        x = np.array([0., -1. if case == "invalid" else 0.])
        return SimpleNamespace(success=case != "status", x=x)

    monkeypatch.setattr(_nnls, "lsq_linear", recovery)
    if case == "veto":
        def veto(*args, report_relaxed=False, **kwargs):
            rejected = np.array([False])
            return (rejected, None) if report_relaxed else rejected
        monkeypatch.setattr(_nnls, "_scipy_optimal", veto)
    if case == "budget":
        monkeypatch.setattr(_nnls_exact, "_within_budget", lambda *args: False)
    with patch.object(_nnls_exact, "_exact_rows", wraps=_nnls_exact._exact_rows) as exact:
        if case == "valid":
            np.testing.assert_array_equal(_nnls._recover_scipy_row(design, row, 6), [0., 1.])
        elif case == "exception":
            with pytest.raises(RuntimeError, match="failed bounded solve"):
                _nnls._recover_scipy_row(design, row, 6)
        else:
            with pytest.raises(FloatingPointError, match="optimality"):
                _nnls._recover_scipy_row(design, row, 6)
        assert exact.call_count == int(case in ("valid", "veto"))


@pytest.mark.parametrize("scale", [1., 31., 59.])
def test_distant_observations_do_not_hide_local_pairs(scale):
    x, y, q = _model_data(scale, .5, 46)
    extra = np.array([[1., 1.5], [1.25, .75]])
    mixed = scale * extra.sum(axis=1)
    x = np.vstack([x, np.column_stack([extra, mixed, mixed])])
    model = FeatureSPA(2).fit(x)
    assert model._sensitive_pair_
    np.testing.assert_array_equal(model.transform(q), q[:, model.anchor_indices_])


def test_nearby_pair_straddling_a_strip_and_identical_duplicates():
    from supervised_nmf.decomposition import _sensitive_pair

    x = np.array([[.5, .25], [np.nextafter(.5, 0.), .25], [1., .75]])
    assert _sensitive_pair(x)
    x[1] = x[0]
    assert not _sensitive_pair(x)


def test_duplicate_targets_preserve_result_order_and_caps():
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    truth = np.tile([[.75, .25], [.25, .5], [.125, .25]], (24, 1))
    rows = truth @ design.T
    for cap, count in ((3, len(rows)), (6, 3), (None, 3)):
        with patch.object(_nnls_exact, "_exact_rows", wraps=_nnls_exact._exact_rows) as exact:
            result = _nnls._pair_exact(design, rows, np.zeros_like(truth), cap)
        assert len(exact.call_args.args[1]) == count
        np.testing.assert_array_equal(result, truth)


def test_normalized_underflow_does_not_imply_disjoint_support():
    hi, lo = 2.**440, 2.**-440
    design = np.array([[hi, 0.], [0., hi], [lo, lo]])
    rows = np.array([[hi, 0., lo]])
    values = np.array([[1., 1.e-80]])
    with np.errstate(all="raise"):
        _nnls._pair_refine(design, rows, values, None, 256, False, "scipy", np.matmul)
    np.testing.assert_array_equal(values, [[1., 0.]])


def test_sensitive_worker_grouping_checks_the_selected_callable(monkeypatch):
    design = np.eye(2)
    rows = np.ones((641, 2))
    batches = []

    def capture(parallel, jobs):
        batches.append(parallel.batch_size)
        return [np.zeros_like(args[1]) for _, args, _ in jobs]

    monkeypatch.setattr(_projection, "_run_projection_jobs", capture)
    for block in (_projection._sensitive_pair_block, lambda *args: None):
        monkeypatch.setattr(_projection, "_sensitive_pair_block", block)
        _projection.project_rows(design, rows, solver="auto", maxiter=None,
                                 batch_size=1, workers=2, native_threads=1, _sensitive_pair=True)
    assert batches == ["auto", 1]


@pytest.mark.parametrize("size", [31, 32, 33, 511, 512, 513, 4096])
@pytest.mark.parametrize("layout", ["uniform", "clustered", "repeated"])
def test_pair_selection_keeps_both_sides_of_a_strip_boundary(size, layout):
    from supervised_nmf.decomposition import _sensitive_pair

    z = np.arange(size, dtype=np.float64) / size
    first = z if layout == "uniform" else (np.arange(size) % 5) / 8.
    points = np.column_stack([first, z])
    if layout == "repeated":
        points[2:] = points[np.arange(size - 2) % 32 + 2]
    points[:2] = [[.5, 1.], [.5, 1.]]
    assert not _sensitive_pair(points)
    points[0, 0] = np.nextafter(.5, 0.)
    assert _sensitive_pair(points[::-1])


@pytest.mark.parametrize("cap", [3, 4, 5, 6, None])
def test_pair_reuse_is_local_to_one_refinement_and_preserves_qualification(cap):
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    truth = np.array([[1., 0.], [0., 1.], [.25, .5]])
    rows = truth @ design.T
    idx = np.r_[np.arange(32) % 3, [2, 1], np.zeros(30, dtype=int)]
    values = truth[idx].copy()
    with (patch.object(_nnls_exact, "_exact_rows", wraps=_nnls_exact._exact_rows) as solve,
          patch.object(_nnls, "_scipy_optimal", wraps=_nnls._scipy_optimal) as check):
        for _ in range(2):
            _nnls._pair_refine(design, rows[idx], values, cap, 32, False, "scipy",
                               np.matmul, sensitive=True)
            np.testing.assert_array_equal(values, truth[idx])
        assert solve.call_count == (4 if cap in (3, 4, 5) else 2)
        assert check.call_count == 4
        for call, block in zip(check.call_args_list, np.split(idx, 2) * 2):
            np.testing.assert_array_equal(call.args[1], rows[block])
            np.testing.assert_array_equal(call.args[2], truth[block])


@pytest.mark.parametrize("change", ["signed_zero", "one_ulp"])
def test_pair_reuse_requires_identical_target_bytes(change):
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    rows = np.tile([[0., 1., 1.]], (64, 1))
    if change == "signed_zero":
        rows[32:, 0] = -0.
    else:
        rows[32:, 1] = np.nextafter(1., 2.)
    with patch.object(_nnls_exact, "_exact_rows", wraps=_nnls_exact._exact_rows) as solve:
        _nnls._pair_refine(design, rows, np.zeros((64, 2)), None, 32, False,
                           "scipy", np.matmul, sensitive=True)
        assert solve.call_count == 2


def test_pair_reuse_does_not_override_a_qualification_veto():
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    rows = np.tile([[0., 1., 1.]], (64, 1))
    result = np.zeros((64, 2))
    status = [np.ones(32, dtype=bool), np.zeros(32, dtype=bool)]
    with patch.object(_nnls, "_scipy_optimal", side_effect=status):
        _nnls._pair_refine(design, rows, result, None, 32, False, "scipy", np.matmul, sensitive=True)
    np.testing.assert_array_equal(result[:32], rows[:32, :2])
    np.testing.assert_array_equal(result[32:], 0.)


def test_changed_design_during_qualification_prevents_pair_reuse(monkeypatch):
    design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    rows = np.tile([[0., 1., 1.]], (64, 1))
    result = np.zeros((64, 2))
    verify = _nnls._scipy_optimal

    def update(*args, **kwargs):
        status = verify(*args, **kwargs)
        design[:] *= 2.
        return status

    monkeypatch.setattr(_nnls, "_scipy_optimal", update)
    _nnls._pair_refine(design, rows, result, None, 32, False, "scipy", np.matmul, sensitive=True)
    np.testing.assert_array_equal(result[:32], rows[:32, :2])
    np.testing.assert_array_equal(result[32:], .5 * rows[32:, :2])


@pytest.mark.parametrize("width,solver", [(n, "auto") for n in (31, 32, 33, 256, 257)]
                         + [(32, s) for s in ("scipy", "batched", "qr")])
def test_disjoint_feature_preserves_sensitive_basis(width, solver):
    c = 2.**26
    x = np.zeros((34, width))
    x[:9, :2] = [[2, 1], [0, .5], [0, .5], [0, .25], [0, .5],
                 [0, .25], [0, .25], [0, .25], [0, 2.**-36]]
    x[:, 2] = x[:, 3] = c * x[:, :2].sum(axis=1)
    x[2, 2] += 3 * 2.**-27
    x[9:, -1] = 1
    y = np.zeros(len(x), dtype=int)
    y[[3, 5, 6, 7]] = 1
    q = np.zeros((1, width))
    q[0, :4] = [.125, .25, .75*c, .25*c]
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn",
                          n_neighbors=1, knn_normalization="sd", knn_n_jobs=1,
                          projection_solver=solver, projection_workers=1,
                          projection_native_threads=1, random_state=42).fit(x, y)
    # Exact face solutions rounded once per stage, including the second
    # projection against the stored (already rounded) basis.
    basis = np.zeros((width, 2))
    basis[:4] = [[1, 0], [0, 1], [c - 2.**-27, c + 2.**-26], [c, c]]
    np.testing.assert_array_equal(model.decomposition_.components_.T, basis)
    expected = [[1.3877787807814457e-17, .49999999999999994]]
    np.testing.assert_array_equal(model.training_coordinates_[1:2], expected)
    np.testing.assert_array_equal(model.transform(q), expected)
    np.testing.assert_array_equal(model.predict(q), [0])


@pytest.mark.parametrize("product", [np.matmul, lambda a, b: a @ b])
def test_basis_zero_requires_disjoint_support_and_unchanged_coefficients(product):
    t = 2.**-600
    design = np.array([[1., 1.], [0., t], [0., 0.]])
    targets = np.array([[0., 0., 0., 0.], [0., t, 0., 0.], [1., 1., 1., 1.]])
    previous = np.zeros((2, 4))
    previous[0, 2] = t
    candidate = np.zeros((2, 4))
    candidate[1, 3] = t
    with np.errstate(under="ignore"):
        assert not _nnls._qualified_rows(design, targets, candidate, matmul=product).any()
        actual = _nnls._qualified_rows(design, targets, candidate, matmul=product,
                                       basis_previous=previous)
    np.testing.assert_array_equal(actual, [True, False, False, False])


@pytest.mark.parametrize("check", ["_scipy_optimal", "_qualified_rows"])
def test_disjoint_feature_cannot_override_late_veto(monkeypatch, check):
    design = np.array([[1., 1.], [1., 0.], [0., 0.]])
    rows = np.tile(design[:, 0], (33, 1))
    rows[-1] = [0., 0., 1.]
    values = np.zeros((33, 2))
    original = getattr(_nnls, check)
    seen = []

    def veto(*args, **kwargs):
        valid = original(*args, **kwargs)
        assert valid.all()
        seen.append(len(valid))
        if len(valid) == 1:
            valid[0] = False
        return valid

    monkeypatch.setattr(_nnls, check, veto)
    _nnls._pair_refine(design, rows, values, None, 32, True, "auto", np.matmul, sensitive=True)
    assert seen == [32, 1]
    np.testing.assert_array_equal(values, 0.)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("width", [4, 32, 257])
def test_disjoint_anchors_can_fit_nearly_parallel_columns(width, mixed):
    c, u = 2.**26, 2.**-26
    x = np.zeros((10, width))
    x[:5, :2] = [[.5, 0], [.5, 0], [0, 1], [0, 1], [0, 1]]
    x[:, 2] = x[:, 3] = c * x[:, :2].sum(axis=1)
    if mixed:
        x[2, 2:4] += [5*u, 3*u]
    if width > 4:
        # Spread this feature so both original anchors still win after L1 normalization.
        x[5:, -1] = 1.
    y = np.zeros(len(x), dtype=int)
    y[:2] = 1
    q = np.zeros((1, width))
    q[0, :4] = [0., .25, 1.75*c, .25*c]
    model = NMFClassifier(2, solver="spa", screening="none", classifier="knn",
                          n_neighbors=1, knn_normalization="sd", knn_n_jobs=1,
                          projection_workers=1, projection_native_threads=1, random_state=42).fit(x, y)
    basis = np.zeros((width, 2))
    basis[:2] = np.eye(2)
    basis[2:4] = c
    if mixed:
        # The second anchor averages three observations and rounds once.
        basis[2:4, 1] += [2*u, u]
    np.testing.assert_array_equal(model.decomposition_.anchor_indices_, [0, 1])
    np.testing.assert_array_equal(model.decomposition_.components_.T, basis)
    expected = [[0., .9999999999999997]] if mixed else [[.375, .625]]
    np.testing.assert_array_equal(model.transform(q), expected)
    np.testing.assert_array_equal(model.predict(q), [0 if mixed else 1])


def test_disjoint_low_risk_pairs_skip_exact_solves():
    design = np.eye(2)
    rows = np.tile(design, (16, 1))
    with patch.object(_nnls, "_pair_exact", side_effect=AssertionError):
        for basis in (False, True):
            result = _nnls.project_nnls(design, rows, _basis_fit=basis)
            np.testing.assert_array_equal(result, rows)


def _pair_classifier(x, y, solver, norm="none", width=256):
    return NMFClassifier(2, solver="spa", screening="none", classifier="knn",
                          n_neighbors=1, knn_normalization=norm, knn_n_jobs=1,
                          projection_workers=1, projection_native_threads=1,
                          projection_solver=solver, projection_batch_size=width,
                          random_state=42).fit(x, y)


@pytest.mark.parametrize("solver", ["auto", "scipy", "qr", "batched"])
@pytest.mark.parametrize("norm", ["sd", "none"])
def test_weak_mixing_weight_affects_a_well_separated_decision(solver, norm):
    a = np.array([3., 4., 0., 0.])
    b = np.array([0., 1., .125, .25])
    m, d = 2.**26, 2.**-24
    x = np.column_stack([a, b, m*a, m*a + d*b])
    model = _pair_classifier(x, [0, 1, 0, 1], solver, norm)
    np.testing.assert_array_equal(model.decomposition_.anchor_indices_, [1, 0])
    np.testing.assert_array_equal(model.decomposition_.components_, [[0, 1, 0, d], [1, 0, m, m]])
    np.testing.assert_array_equal(model.training_coordinates_, x[:, [1, 0]])
    q = np.array([[3., 3.5, 3.5*m, 2.5*m]])
    # Interior solution in the selected order, rounded once.
    u, v = Fraction(d), Fraction(m)
    p, r, t = 1 + u*u, u*v, 1 + 2*v*v
    c, e = Fraction(7, 2) + Fraction(5, 2)*r, 3 + 6*v*v
    expected = [[float((t*c - r*e)/(p*t - r*r)), float((p*e - r*c)/(p*t - r*r))]]
    np.testing.assert_array_equal(model.transform(q), expected)
    np.testing.assert_array_equal(model.predict(q), [1])


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("power", [12, 24, 26])
def test_balanced_fitted_column_lengths_do_not_hide_weak_weights(reverse, power):
    a = np.array([3., 4., 0., 0.])
    b = np.array([0., 1., .125, .25])
    m, d = 2.**power, 2.**(power - 50)
    x = np.column_stack([a, b, m*a, m*a + d*b, m*b])
    expected = np.array([[1, 0], [0, 1], [m, 0], [m, d], [0, m]])
    order = [1, 0] if reverse else [0, 1]
    result = _nnls.project_nnls(x[:, order], x.T, _basis_fit=True)
    np.testing.assert_array_equal(result, expected[:, order])


@pytest.mark.parametrize("solver", ["auto", "scipy", "qr", "batched"])
def test_separated_anchors_preserve_one_ulp_on_a_face(solver):
    h = 2.**-30
    x = np.array([[1 - 2.**-51, 0, 4], [3, 0, 3], [.5, 0, 7],
                  [2, 0, 6], [h, 0, 2*h], [0, 1, 0]])
    model = _pair_classifier(x, [0, 1, 0, 1, 0, 0], solver)
    expected = [[0., np.nextafter(1.8, 0.)], [0., 1.8]]
    assert model.decomposition_._sensitive_pair_
    np.testing.assert_array_equal(model.training_coordinates_[:2], expected)
    np.testing.assert_array_equal(model.transform(x[:2]), expected)
    np.testing.assert_array_equal(model.predict(x[:2]), [0, 1])


def test_separated_anchors_preserve_default_predictions_on_new_rows():
    t, d = 2.**-30, 2.**-42
    x = np.tile([[1, 1, 96.03125], [2, 2+d, 96], [2, 0, 79.984375+32*d],
                 [0, 2, 79.984375+48*d], [t, 0, 32*t]], (8, 1))
    y = np.tile([0, 1, 0, 0, 0], 8)
    model = NMFClassifier().fit(x, y)
    q = x[:2] + [.5, .5, -1/64]
    assert model.decomposition_._sensitive_pair_
    np.testing.assert_array_equal(model.predict(x), y)
    np.testing.assert_array_equal(model.predict(q), [0, 1])
    for workers in (1, 2):
        model.set_params(projection_workers=workers)
        index = np.arange(513) % 2
        np.testing.assert_array_equal(model.predict(q[index]), index)


def test_wide_projection_screen_allows_for_cancellation():
    k, p, t = 512, 8192., 2.**-30
    basis = np.column_stack([np.eye(2), np.repeat([[p], [1.]], k, axis=1)])
    x = np.array([[1., 1.], [1., 1.], [2., 0.], [0., 2.], [t, 0.]]) @ basis
    residual = np.repeat([(p+1)/512, -(p+1)/512], k//2)
    x[0, 2:] += residual
    x[1, 2:] -= residual
    q = np.tile(basis.sum(axis=0), (2, 1))
    x[:2, 2] += [2.**-31, -2.**-31]
    q[:, 2] += [2.**-31, -2.**-31]
    model = _pair_classifier(x, [0, 1, 0, 1, 0], "auto")
    # The residual cancels. Inverting I + k v v.T with v = (p, 1)
    # maps the remaining perturbation to +/- v * delta.
    delta = Fraction(1, 2**31 * (1 + k * (int(p)**2 + 1)))
    expected = np.array([[float(1 + sign * v * delta) for v in (int(p), 1)]
                         for sign in (1, -1)])[:, model.decomposition_.anchor_indices_]
    np.testing.assert_array_equal(model.training_coordinates_[:2], expected)
    np.testing.assert_array_equal(model.transform(q), expected)
    np.testing.assert_array_equal(model.predict(q), [0, 1])


def _shared_anchor_data():
    x = np.zeros((32, 32))
    x[:4, :5] = [[1, 0, 64, 64.5, 63.5], [0, 1, 64, 63.5, 64.5],
                 [0, 0, 1.5*2**54, 0, 0], [0, 0, 1.5*2**54, 1, 0]]
    y = np.zeros(32, dtype=int)
    y[[0, 3]] = 1
    # The Gram matrix has diagonal 12289.5 and off-diagonal 12287.5.
    level = Fraction(64 * 3 * 2**53, 24577)
    mean = level + Fraction(64, 24577)
    expected = np.array([[float(level), float(level)],
                         [float(mean + Fraction(1, 4)), float(mean - Fraction(1, 4))]])
    return x, y, expected


@pytest.mark.parametrize("solver", ["auto", "scipy", "qr", "batched"])
def test_distinct_observations_sharing_anchors_keep_their_projection(solver):
    x, y, expected = _shared_anchor_data()
    model = _pair_classifier(x, y, solver)
    np.testing.assert_array_equal(model.decomposition_.anchor_indices_, [0, 1])
    assert model.decomposition_._sensitive_pair_
    np.testing.assert_array_equal(model.training_coordinates_[2:4], expected)
    np.testing.assert_array_equal(model.transform(x[2:4]), expected)
    np.testing.assert_array_equal(model.predict(x[2:4]), [0, 1])
    np.testing.assert_array_equal(model.predict(x)[2:4], [0, 1])


def _third_anchor(bridge):
    x, y, _ = _shared_anchor_data()
    x[4, 5] = 1
    c = 3 * 2**53
    if bridge == "interior":
        x[4, 2] = 1
        # The mean and third coefficient solve a two-equation system
        # with rows (24577, 64), (128, 2). The contrast has eigenvalue 2.
        initial = [Fraction(64*c, 40962)] * 2 + [Fraction(16385*c, 40962)]
        mean = Fraction(128, 40962)
        shift = -Fraction(8192, 40962)
    else:
        if bridge != "separate":
            x[4, 4] = 1
        if bridge == "boundary":
            x[2:4, 4] = .5
        half = Fraction(x[2, 4])
        level = (64*c + 64*half) / 24577
        initial = [level - half/4, level + half/4, 0]
        mean = Fraction(64, 24577)
        shift = 0
    delta = [mean + Fraction(1, 4), mean - Fraction(1, 4), shift]
    expected = np.array([initial, [a+b for a, b in zip(initial, delta)]], dtype=float)
    return x, y, expected


@pytest.mark.parametrize("solver", ["auto", "scipy", "qr", "batched"])
@pytest.mark.parametrize("bridge", ["separate", "connected", "boundary", "interior"])
def test_three_anchor_collisions_preserve_the_original_solution(solver, bridge):
    x, y, expected = _third_anchor(bridge)
    model = NMFClassifier(3, solver="spa", screening="none", n_neighbors=1,
                          classifier="knn", knn_normalization="none",
                          projection_solver=solver).fit(x, y)
    np.testing.assert_array_equal(model.decomposition_.anchor_indices_, [0, 1, 5])
    np.testing.assert_array_equal(model.training_coordinates_[2:4], expected)
    np.testing.assert_array_equal(model.transform(x[2:4]), expected)
    np.testing.assert_array_equal(model.predict(x)[2:4], [0, 1])
    np.testing.assert_array_equal(model.predict(x[2:4]), [0, 1])


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
@pytest.mark.parametrize("linked", [False, True])
def test_third_anchor_preserves_a_weak_weight_and_its_prediction(solver, linked):
    a = np.array([3., 4., 0., 0.])
    b = np.array([0., 1., 0., 0.])
    c = np.array([0., .125 if linked else 0., 1., 0.])
    m, d = 2.**26, 2.**-24
    x = np.column_stack([a, b, m*a, m*a + d*b, c])
    model = NMFClassifier(3, screening="none", n_neighbors=1,
                          projection_solver=solver).fit(x, [0, 1, 0, 1])
    fit = model.decomposition_
    order = np.argsort(fit.anchor_indices_)
    np.testing.assert_array_equal(fit.anchor_indices_[order], [0, 1, 4])
    np.testing.assert_array_equal(fit.components_[order, 3], [m, d, 0.])
    np.testing.assert_array_equal(model.training_coordinates_[:, order], x[:, [0, 1, 4]])
    # With residuals of opposite signs on the large features, a tiny
    # change to the fitted weight moves the nearest neighbor across classes.
    q = np.array([[3., 3.5, 3.5*m, 2.5*m, 0.]])
    u, v = Fraction(d), Fraction(m)
    p, r, t = 1 + u*u, u*v, 1 + 2*v*v
    f, g = Fraction(7, 2) + Fraction(5, 2)*r, 3 + 6*v*v
    expected = [[float((p*g - r*f)/(p*t - r*r)), float((t*f - r*g)/(p*t - r*r)), 0.]]
    np.testing.assert_array_equal(model.transform(q)[:, order], expected)
    np.testing.assert_array_equal(model.predict(q), [1])


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
def test_ordinary_three_anchor_fit_checks_new_queries_at_a_zero_weight(solver):
    x = np.zeros((4, 32))
    x[:3, :4] = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0]]
    fit = FeatureSPA(3, projection_solver=solver, projection_batch_size=32).fit(x)
    assert not getattr(fit, "_close_observations_", False)
    q = np.zeros((3, 32))
    q[:, 0] = 3.
    q[:, 3] = [np.nextafter(3., 0.), 3., np.nextafter(3., np.inf)]
    # Interior b = (q[3] - 3) / 3. Below the boundary a = (q[3] + 3) / 2
    # rounds to 3. Test both sides, the boundary and a one-query tail.
    expected = np.zeros((3, 3))
    expected[:, 0] = 3.
    expected[2, 1] = np.spacing(3.) / 3.
    for copies in (1, 11):
        np.testing.assert_array_equal(fit.transform(np.tile(q, (copies, 1))),
                                      np.tile(expected[:, fit.anchor_indices_], (copies, 1)))


def test_weak_mixture_distinguishes_uncertain_zeros_from_strictly_inactive_bounds():
    design = np.vstack([np.eye(3), np.ones(3)])
    values = np.array([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]])
    rows = np.array([[1., 0., 0., 1.], [2., 0., 0., 0.], [1., 0., 0., 1.]])
    # The third row is a rounded crossing on the face, the second is
    # strictly inactive, and the first is a known anchor.
    rows[2, 3] = np.nextafter(1., np.inf)
    np.testing.assert_array_equal(_nnls._weak_weights(design, rows, values, np.matmul, anchors=[0]),
                                  [False, False, True])
    assert _nnls._weak_mixture(design, rows, values, [0])
    assert not _nnls._weak_mixture(design, rows[:2], values[:2], [0])


@pytest.mark.parametrize("failure", ["skipped", "failed", None])
def test_weak_screen_reuses_only_complete_products(monkeypatch, failure):
    rng = np.random.default_rng(49)
    design = rng.uniform(.1, 1., (13, 3))
    rows = rng.uniform(.1, 1., (11, 13))
    original = _nnls._batched_block
    if failure == "skipped":
        rows[6, 0] = -.1
    if failure == "failed":
        def fail_middle(a, targets, *args, **kwargs):
            if np.array_equal(targets.T, rows[4:8]):
                raise FloatingPointError
            return original(a, targets, *args, **kwargs)
        monkeypatch.setattr(_nnls, "_batched_block", fail_middle)
    products = []
    result = _nnls._project_unscaled(design, rows, "batched", None, 4, screen_products=products)
    if failure:
        assert not products
    else:
        gram, cross = products
        np.testing.assert_allclose(gram, design.T @ design)
        np.testing.assert_allclose(cross, rows @ design)
        np.testing.assert_array_equal(_nnls._weak_weights(design, rows, result, np.matmul),
                                      _nnls._weak_weights(design, rows, result, np.matmul, products=products))


@pytest.mark.parametrize("solver", ["auto", "qr", "scipy", "batched"])
@pytest.mark.parametrize("rank,extra", [(2, 0.), (3, 0.), (3, 64.)])
@pytest.mark.parametrize("width", [5, 33])
def test_opposite_residuals_amplify_a_difference_between_large_weights(rank, extra, solver, width):
    a = np.array([3., 4., 0., 0.])
    b = np.array([0., 1., 0., 0.])
    c = np.array([0., 0., float(rank == 3), 0.])
    m, d, k = 2.**26, 2.**-24, 10.
    x = np.zeros((4, width))
    x[:, :5] = np.column_stack([a, b, m*a+k*b, m*a+(k+d)*b+extra*c, c])
    model = NMFClassifier(rank, screening="none", n_neighbors=1,
                          projection_solver=solver).fit(x, [0, 1, 0, 1])
    fit = model.decomposition_
    order = np.argsort(fit.anchor_indices_)
    np.testing.assert_array_equal(fit.anchor_indices_[order], [0, 1, 4][:rank])
    np.testing.assert_array_equal(fit.components_[order, 3], [m, k+d, extra][:rank])
    # The common offset k cancels from the numerator for b. The third
    # coordinate, if present, is inactive because its gradient is nonnegative.
    q = np.zeros((1, width))
    q[0, :4] = [3., 3.5, 3.5*m, 2.5*m]
    u, v, w = Fraction(d), Fraction(m), Fraction(k)
    t = 1 + 2*v*v
    z = (Fraction(7, 2) - v*u/2) / (1 + u*u/2 + (2*w+u)**2/(2*t))
    expected = [float(3 - v*(2*w+u)*z/t), float(z), 0.]
    np.testing.assert_array_equal(model.transform(q)[:, order], [expected[:rank]])
    np.testing.assert_array_equal(model.predict(q), [1])


def test_anchor_units_do_not_alone_trigger_full_refinement():
    # This changes both condition numbers but keeps the anchor directions
    # and their contributions to each reconstructed feature well scaled.
    from supervised_nmf.decomposition import _amplifies_residual

    a = np.diag([1., 1., 2.**16])
    h = np.column_stack([np.eye(3), [2.**16, 2.**16, 0.], [2.**16, 0., 0.]])
    assert not _amplifies_residual(h, a, 2.**16, np.linalg.cond(h))
    h[0, 3] = 2.**32
    assert _amplifies_residual(h, a, 2.**16, np.linalg.cond(h))
    assert not _amplifies_residual(np.eye(3), a, 2.**16, 1.)


@pytest.mark.parametrize("solver", ["auto", "scipy", "batched", "qr"])
@pytest.mark.parametrize("queries", [1, 33])
def test_oversized_sparse_recovery_checks_the_original_projection(solver, queries):
    # The two large residuals are constant. A floating solve can lose
    # the unit coordinate even though the column condition number is one.
    x = np.zeros((65, 67))
    x[:, [0, 1, *range(4, 67)]] = np.eye(65)
    q = np.zeros((queries, 67))
    q[:, :5] = [64., 64., 3*2.**53, 3*2.**53, 1.]
    fit = FeatureSPA(65, projection_solver=solver).fit(x)
    np.testing.assert_array_equal(fit.transform(q), q[:, fit.anchor_indices_])


def test_sparse_recovery_rejects_connected_work_and_a_failed_final_check(monkeypatch):
    design = np.vstack((np.eye(65), np.zeros(65)))
    row = np.ones(66)
    retry = SimpleNamespace(success=True, x=np.zeros(65))
    monkeypatch.setattr(_nnls, "lsq_linear", lambda *args, **kwargs: retry)
    np.testing.assert_array_equal(_nnls._recover_scipy_row(design, row, 195), row[:65])
    with patch.object(_nnls, "_scipy_optimal", side_effect=lambda *args, report_relaxed=False, **kw:
                      (np.array([False]), None) if report_relaxed else np.array([False])):
        with pytest.raises(FloatingPointError, match="optimality"):
            _nnls._recover_scipy_row(design, row, 195)
    # This feature couples all 65 columns, even with a zero target.
    design[-1] = 1.
    row[-1] = 0.
    with pytest.raises(FloatingPointError, match="optimality"):
        _nnls._recover_scipy_row(design, row, 195)


def test_sparse_verification_checks_a_small_positive_weight():
    design = np.eye(65)
    row = np.zeros((1, 65))
    row[0, :2] = [1., 2.**-60]
    values = row.copy()
    values[0, 1] = 0.
    assert _nnls._verify_scipy_rows(design, row, values, 195, common_scale=True).all()
    np.testing.assert_array_equal(values, row)


def test_three_anchor_sensitivity_follows_workers_and_resets_on_refit():
    x, _, expected = _third_anchor("interior")
    x[2:4, 6] = [2.**54, 2.**53]
    fit = FeatureSPA(3, projection_solver="qr", projection_workers=2).fit(x)
    restored = pickle.loads(pickle.dumps(fit))
    indices = np.arange(513) % 2
    with _projection_warning_coverage(observe_stock=True) as record:
        values = restored.transform(x[indices + 2])
    assert record.state == "worker_observed"
    np.testing.assert_array_equal(values, expected[indices])
    restored.fit(np.tile(np.eye(3), (10, 1)))
    assert not getattr(restored, "_close_observations_", False)


def test_three_anchor_fit_routes_all_screen_products_through_backend(monkeypatch):
    from supervised_nmf import decomposition

    x, _, _ = _third_anchor("interior")
    x = x[:5, :17]
    # Keep the cross products close but distinct so that the screen
    # needs both the Gram matrix and the gradient upper bounds.
    x[3, 3] = 2.**12
    product = decomposition.nnls_matmul()
    calls = []

    def observed(a, b):
        calls.append((len(a), len(b), b.shape[1]))
        return product(a, b)

    monkeypatch.setattr(decomposition, "nnls_matmul", lambda: observed)
    model = FeatureSPA(3).fit(x)
    assert model._close_observations_
    assert calls[:2] == [(5, 17, 3), (3, 17, 3)]
    assert len(calls) >= 3 and all(shape[1:] == (3, 3) for shape in calls[2:])


def test_constant_residual_retains_a_small_coefficient_on_short_basis_fits():
    x, _, expected = _third_anchor("interior")
    for width in (17, 32):
        fit = FeatureSPA(3).fit(x[:5, :width])
        np.testing.assert_array_equal(fit.components_[:, 2], [64., 64., 1.])
        np.testing.assert_array_equal(fit.transform(x[2:4, :width]), expected)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("case", ["status", "infeasible", "cap", "budget", "veto", "ok"])
def test_constant_residual_exact_recovery_preserves_checks(case, wide, monkeypatch):
    a = np.vstack([np.eye(3), np.zeros((1, 3))])
    b = np.array([64., 64., 1., 2.**54])
    result = SimpleNamespace(success=case != "status", x=np.zeros(3))
    if case == "infeasible":
        result.x[0] = -1.
    monkeypatch.setattr(_nnls, "lsq_linear", lambda *args, **kwargs: result)
    if case == "budget":
        monkeypatch.setattr(_nnls_exact, "_MAX_PRODUCTS", 1)
    if case == "veto":
        def veto(*args, report_relaxed=False, **kwargs):
            rejected = np.array([False])
            return (rejected, None) if report_relaxed else rejected
        monkeypatch.setattr(_nnls, "_scipy_optimal", veto)
    if case == "ok":
        np.testing.assert_array_equal(_nnls._recover_scipy_row(a, b, 9, wide_basis=wide), b[:3])
    else:
        with pytest.raises(FloatingPointError, match="optimality"):
            _nnls._recover_scipy_row(a, b, 2 if case == "cap" else 9, wide_basis=wide)


@pytest.mark.parametrize("span,overlap", [(0, True), (901, False), (901, True), (914, False), (914, True)])
def test_small_overlap_and_wide_features_preserve_bounded_recovery(span, overlap):
    x, _, expected = _third_anchor("interior")
    x = x[:5, :17].copy()
    if span:
        x[2:4, 6] = [2.**64, 2.**(64 - span)]
    if overlap:
        x[2:4, 0] = 2.**-120
    fit = FeatureSPA(3).fit(x)
    np.testing.assert_array_equal(fit.components_[:, 2], [64., 64., 1.])
    if overlap and span:
        expected = _nnls_exact._active_set_rows(
            fit.components_.T, x[2:4], np.ones((2, 3)), None)
    np.testing.assert_array_equal(fit.transform(x[2:4]), expected)


@pytest.mark.parametrize("solver", ["auto", "qr", "batched", "scipy"])
@pytest.mark.parametrize("spread", [901, 914, 980])
def test_wide_query_in_original_units_is_independent_of_partition(solver, spread):
    # A unit design also checks the lower boundary of the nonzero
    # cross-product range. A large constant residual is immaterial.
    design = np.vstack([np.eye(2), [0., 0.]])
    rows = np.array([[1., 2., 0.], [2.**-spread, 1., 2.**800], [0., 0., 3.]])
    expected = rows[:, :2].copy()
    rows.setflags(write=False)
    with patch.object(_nnls, "_scipy_rows", wraps=_nnls._scipy_rows) as calls:
        answer = _nnls.project_nnls(design, rows, solver=solver, maxiter=7)
        np.testing.assert_array_equal(answer, expected)
        assert all(args[2] == 7 for args, _ in calls.call_args_list)
    for order in ([2, 1, 0], [1], [1, 0, 1]):
        np.testing.assert_array_equal(
            _nnls.project_nnls(design, rows[order], solver=solver, batch_size=1), expected[order])


@pytest.mark.parametrize("power", [491, 500, 900])
@pytest.mark.parametrize("tail", [-901, 999])
def test_constant_residual_permits_a_common_scale_after_compaction(power, tail):
    a = np.array([[1., 0.], [0., 1.], [2.**-power, 0.], [0., 0.]])
    rows = np.array([[1., 1., 2.**-power, v] for v in (0., 2.**tail)])
    with patch.object(_nnls, "_recovery_rows", wraps=_nnls._recovery_rows) as exact:
        np.testing.assert_array_equal(_nnls.project_nnls(a, rows), np.ones((2, 2)))
        np.testing.assert_array_equal(exact.call_args.args[0], a[:3])


def test_common_and_variable_scale_groups_can_coexist_after_compaction():
    a = np.array([[1., 0.], [0., 1.], [2.**-490, 0.], [0., 0.]])
    rows = np.array([[1., 2.**-900, 2.**-490, 2.**999],
                     [2.**1000, 2.**999, 0., 0.], [1., 1., 2.**-490, 0.]])
    for order in ([0, 1, 2], [2, 1, 0], [1, 0, 1]):
        np.testing.assert_array_equal(_nnls.project_nnls(a, rows[order]), rows[order, :2])
    # The last group cannot pass variable-scaling preflight. Even the
    # ordinary and compact common groups must still be untouched.
    rows[1, 1] = 1.
    with patch.object(_nnls, "_scipy_rows", side_effect=AssertionError), \
            patch.object(_nnls, "_project_unscaled", side_effect=AssertionError):
        with pytest.raises(FloatingPointError, match="exponent span"):
            _nnls.project_nnls(a, rows)



@pytest.mark.parametrize("e", [-981, -1074])
def test_unsupported_wide_query_stops_before_normal_or_exceptional_solve(e):
    rows = np.array([[1., 2.], [2.**-914, 1.], [2.**e, 1.]])
    with patch.object(_nnls, "_scipy_rows", side_effect=AssertionError), \
            patch.object(_nnls, "_project_unscaled", side_effect=AssertionError):
        with pytest.raises(FloatingPointError, match="exponent span"):
            _nnls.project_nnls(np.eye(2), rows)


@pytest.mark.parametrize("failure", ["veto", "budget", "solver", "unrepresentable"])
def test_wide_query_requires_successful_exact_and_verified_result(failure, monkeypatch):
    design = np.eye(2)
    row = np.array([[1., 2.**-914]])
    message = "optimality"
    if failure == "veto":
        monkeypatch.setattr(_nnls, "_scipy_optimal", lambda *a: np.array([False]))
    elif failure == "budget":
        monkeypatch.setattr(_nnls_exact, "_MAX_PRODUCTS", 1)
        message = "bounded exact"
    elif failure == "unrepresentable":
        design[1, 1] = 2.**500
        message = "underflow"
    else:
        def fail(a, b, maxiter):
            assert maxiter == 2
            raise RuntimeError("direct solver failure")
        monkeypatch.setattr(_nnls, "nnls", fail)
        message = "direct solver failure"
    with pytest.raises(RuntimeError if failure == "solver" else FloatingPointError, match=message):
        _nnls.project_nnls(design, row, maxiter=2 if failure == "solver" else None)


@pytest.mark.parametrize("wide", [True, False])
@pytest.mark.parametrize("veto", ["last", "qualified", "none"])
def test_higher_rank_identity_stage_is_atomic(wide, veto):
    design = np.eye(3) * (2.**500 if wide else 1.)
    expected = np.tile(np.eye(3), (11, 1))
    targets = np.tile(design, (11, 1))
    hints = np.roll(expected, 1, axis=1)
    original = hints.copy()
    seen = []
    def check(a, b, x, **kwargs):
        seen.extend(x)
        return np.full(len(x), veto != "last" or len(seen) < len(targets))
    with patch.object(_nnls, "_scipy_optimal", check), \
            patch.object(_nnls, "_qualified_rows",
                         side_effect=lambda a, b, x, **kw: np.full(x.shape[1], veto != "qualified")):
        actual = _nnls._anchor_identities(design, targets, hints, 8, wide=wide, accelerated=True)
    np.testing.assert_array_equal(actual, expected if veto == "none" else original)
    np.testing.assert_array_equal(hints, original)



@pytest.mark.parametrize("invalid", [None, "index", "target", "weight", "extra", "negative"])
def test_unit_check_proves_every_identity_or_runs_ordinary_verification(invalid):
    design = np.vstack([np.eye(3), [.25, .5, .75]])
    axes = np.tile(np.arange(3), 16)
    rows = design.T[axes]
    proposed = np.eye(3)[axes]
    if invalid == "target":
        rows[-1, 0] = 1.
    if invalid == "index":
        axes[-1] = 0
    if invalid == "weight":
        proposed[-1, 2] = .5
    if invalid == "extra":
        proposed[-1, 0] = 1.
    if invalid == "negative":
        proposed[-1, 0] = -1.
    expected = _nnls._scipy_optimal(design, rows, proposed, common_scale=True)
    with patch.object(np, "einsum", wraps=np.einsum) as products:
        actual = _nnls._scipy_optimal(design, rows, proposed, common_scale=True, unit_columns=axes)
    np.testing.assert_array_equal(actual, expected)
    assert products.called == (invalid is not None)
    assert bool(actual[-1]) == (invalid in (None, "index"))


def test_many_anchor_copies_still_receive_individual_vetoes():
    design = np.eye(3)
    targets = np.tile(design, (32, 1))
    hints = targets.copy()
    hints[hints == 0.] = 2.**-54
    verdicts = np.ones(len(targets), dtype=bool)
    verdicts[-1] = False
    with patch.object(_nnls, "_scipy_optimal", return_value=verdicts) as verify:
        result = _nnls._anchor_identities(design, targets, hints, 256, accelerated=True)
    np.testing.assert_array_equal(verify.call_args.args[1], targets)
    np.testing.assert_array_equal(result, hints)



def test_wide_basis_fallback_also_recovers_in_range_features():
    x, _, expected = _third_anchor("interior")
    x = x[:10, :17].copy()
    x[5:, 6] = [2.**64]*4 + [2.**-837]
    fit = FeatureSPA(3).fit(x)
    np.testing.assert_array_equal(fit.components_[:, 2], [64., 64., 1.])
    np.testing.assert_array_equal(fit.transform(x[2:4]), expected)


def test_repeat_rows_with_different_dot_rounding_are_still_duplicates(monkeypatch):
    from supervised_nmf import decomposition

    x = np.repeat(np.eye(3), 2, axis=0)
    x[1, 1] = -0.
    product = decomposition.nnls_matmul()

    def perturbed(a, b):
        c = product(a, b)
        if a is x:
            c[1::2] = np.nextafter(c[1::2], np.inf)
        return c

    monkeypatch.setattr(decomposition, "nnls_matmul", lambda: perturbed)
    assert not decomposition._close_observations(np.eye(3), x)
    assert np.signbit(x[1, 1])


@pytest.mark.parametrize("extension", ["disjoint", "redistributed", "inactive"])
@pytest.mark.parametrize("solver", ["auto", "batched", "qr", "scipy"])
def test_extra_features_preserve_nearby_projections(extension, solver):
    x, y, expected = _third_anchor("connected")
    if extension == "disjoint":
        x[2, 6:22], x[3, 6:22] = 2.**28, 2.**29
    elif extension == "redistributed":
        # Split one feature over two identical basis columns. Dividing
        # the training magnitudes differently preserves their total.
        x[:, 6] = x[:, 2]
        c = 3 * 2**53
        x[2, [2, 6]] = [3*c/4, c/4]
        x[3, [2, 6]] = [c/4, 3*c/4]
        level = Fraction(64*c, 32769)
        mean = level + Fraction(64, 32769)
        expected = np.array([[level, level, 0],
                             [mean + Fraction(1, 4), mean - Fraction(1, 4), 0]], dtype=float)
    else:
        # Vary the inactive column's cross product. Its positive
        # gradient still fixes the third coefficient at zero.
        x[4, 6] = .5
        x[2:4, 6] = [2.**45, 2.**44]
    model = NMFClassifier(3, solver="spa", screening="none", n_neighbors=1,
                          classifier="knn", knn_normalization="none",
                          projection_solver=solver).fit(x, y)
    np.testing.assert_array_equal(model.training_coordinates_[2:4], expected)
    np.testing.assert_array_equal(model.transform(x[2:4]), expected)
    np.testing.assert_array_equal(model.predict(x)[2:4], [0, 1])
    np.testing.assert_array_equal(model.predict(x[2:4]), [0, 1])


def test_padding_sensitive_projection_above_the_dense_work_limit():
    x, _, expected = _third_anchor("interior")
    padded = np.zeros((67, 68))
    padded[:5, :6] = x[:5, :6]
    padded[5:, 6:] = np.eye(62)
    fit = FeatureSPA(65).fit(padded)
    columns = np.argsort(fit.anchor_indices_)
    result = fit.transform(padded[2:4])[:, columns]
    np.testing.assert_array_equal(result[:, :3], expected)
    assert not result[:, 3:].any()


@pytest.mark.parametrize("width", [31, 256])
def test_shared_anchors_remain_distinct_on_short_worker_blocks(width):
    x, y, expected = _shared_anchor_data()
    model = pickle.loads(pickle.dumps(_pair_classifier(x, y, "qr", width=width)))
    indices = np.arange(514) % 2
    q = x[indices + 2]
    for workers in (1, 2):
        model.set_params(projection_workers=workers)
        with _projection_warning_coverage(observe_stock=True) as record:
            result = model.transform(q)
        if workers == 2:
            assert record.state == "worker_observed"
        np.testing.assert_array_equal(result, expected[indices])
        np.testing.assert_array_equal(model.predict(q), indices)


@pytest.mark.parametrize("delta", [0, 1])
def test_ordinary_scale_anchor_ties_and_genuine_duplicates(delta):
    e = delta * 2.**-47
    x = np.zeros((32, 32))
    x[:8, :4] = [[1, 0, 47+e, 49], [1, 0, 47-e, 49]] * 4
    x[8:16, :4] = [1, 0, 49, 47]
    x[16:, :4] = [0, 1, 48, 49]
    y = np.zeros(32, dtype=int)
    y[1:8:2] = 1
    model = _pair_classifier(x, y, "auto")
    assert bool(model.decomposition_._sensitive_pair_) == bool(delta)
    np.testing.assert_array_equal(model.predict(x)[:2], [0, delta])


@pytest.mark.parametrize("size", [511, 512, 513, 2048])
def test_equal_anchor_groups_preserve_original_indices_after_pruning(size):
    from supervised_nmf.decomposition import _sensitive_pair

    points = np.column_stack([np.arange(size), np.arange(size)[::-1]]).astype(float)
    points[[5, 42]] = points[-1]
    x = np.column_stack([points, np.zeros(size)])
    x[5, 2] = -0.
    assert _sensitive_pair(points, x) is False
    x[42, 2] = 1.
    assert _sensitive_pair(points, x) is None
    points[6, 0] = np.nextafter(points[5, 0], 0.)
    points[6, 1] = points[5, 1]
    assert _sensitive_pair(points, x) is True


@pytest.mark.parametrize("span", [900, 901, 914])
def test_wide_disjoint_feature_keeps_corrections_for_the_entire_basis(span):
    m, u = 2.**26, 2.**-26
    x = np.zeros((10, 32))
    x[:5, :2] = [[.5, 0], [.5, 0], [0, 1], [0, 1], [0, 1]]
    x[:, 2] = x[:, 3] = m*x[:, :2].sum(axis=1)
    x[2, 2:4] += [5*u, 3*u]
    x[5:, -1] = [2.**64]*4 + [2.**(64-span)]
    model = _pair_classifier(x, [1, 1] + [0]*8, "auto", "sd")
    expected = np.zeros((32, 2))
    expected[:4] = [[1, 0], [0, 1], [m, m+2*u], [m, m+u]]
    np.testing.assert_array_equal(model.decomposition_.components_.T, expected)
    q = np.zeros((1, 32))
    q[0, :4] = [0., .25, 1.75*m, .25*m]
    np.testing.assert_array_equal(model.transform(q), [[0., .9999999999999997]])
    np.testing.assert_array_equal(model.predict(q), [0])
    if span > 900:
        np.testing.assert_array_equal(_nnls.project_nnls(x[:, :2], x.T)[-1], [0., 0.])


@pytest.mark.parametrize("veto", ["late", "scale", "required"])
def test_wide_basis_does_not_commit_partial_results(monkeypatch, veto):
    design = np.vstack([np.eye(2), np.zeros((2, 2))])
    rows = np.tile(design[:, 0], (257, 1))
    rows[-1] = [1., 0., 2.**64, 2.**-837]
    original = np.zeros((257, 2))
    original[:, 0] = np.nextafter(1., 0.)
    saved = original.copy()
    calls = []

    def check(*args, **kwargs):
        assert not kwargs.get("common_scale")
        calls.append(1)
        return np.array([len(calls) != 514])

    monkeypatch.setattr(_nnls, "_scipy_optimal", check)
    with patch.object(_nnls, "_scipy_rows", return_value=original) as solve:
        if veto == "required":
            solve.side_effect = RuntimeError("required solve failed")
            with pytest.raises(RuntimeError, match="required solve"):
                _nnls.project_nnls(design, rows, _basis_fit=True)
            assert not calls
        elif veto == "scale":
            # Force an unrepresentable unit change on the last nonzero
            # answer after all the required checks have succeeded.
            problem = _nnls._scaled_problem

            def shift(a, row):
                scaled, target, exponents = problem(a, row)
                if len(calls) == 512:
                    exponents[0] = -1075
                return scaled, target, exponents

            monkeypatch.setattr(_nnls, "_scaled_problem", shift)
            with pytest.raises(FloatingPointError, match="reversible binary scaling"):
                _nnls.project_nnls(design, rows, _basis_fit=True)
        else:
            result = _nnls.project_nnls(design, rows, _basis_fit=True)
            np.testing.assert_array_equal(result, saved)
            assert len(calls) == 514
        solve.assert_called_once()
    np.testing.assert_array_equal(original, saved)


def test_wide_unchanged_answers_keep_the_original_verification():
    design = np.vstack([np.eye(2), np.zeros((2, 2))])
    rows = np.vstack([design.T, [0., 0., 2.**64, 2.**-837]])
    with patch.object(_nnls, "_scipy_optimal", wraps=_nnls._scipy_optimal) as check:
        result = _nnls.project_nnls(design, rows, _basis_fit=True)
    np.testing.assert_array_equal(result, rows[:, :2])
    assert check.call_count == len(rows)


def test_borderline_qualification_uses_original_reduction_order():
    rng = np.random.default_rng(2048)
    design = rng.uniform(.1, 1., (128, 2))
    rows = rng.uniform(.1, 1., (64, 128))
    z = _nnls_exact._integer_pairs(design, rows, np.empty((64, 2)))
    lo, hi = np.zeros(len(z)), np.full(len(z), 1.e-9)
    for _ in range(24):
        mid = (lo + hi) / 2
        candidate = z * (1 + mid[:, None])
        reference = _nnls._scipy_optimal(design, rows, candidate)
        actual = _nnls._scipy_optimal(design, rows, candidate, common_scale=True)
        np.testing.assert_array_equal(actual, reference)
        lo, hi = np.where(reference, mid, lo), np.where(reference, hi, mid)


def test_clear_fit_checks_projected_neighbors_only_once():
    from supervised_nmf import decomposition

    x = np.random.default_rng(152).uniform(.1, 1., (512, 128))
    screen = decomposition._sensitive_projections
    with patch.object(decomposition, "_sensitive_projections", wraps=screen) as check:
        model = FeatureSPA(2).fit(x)
    check.assert_called_once()
    assert not model._sensitive_pair_
    assert not screen(model.components_, x)
    np.testing.assert_array_equal(check.call_args.args[0], model.components_)


def test_coincident_anchors_do_not_retry_a_failed_basis_check():
    x, _, _ = _shared_anchor_data()
    with patch.object(_nnls, "_pair_refine", return_value=None) as refine:
        model = FeatureSPA(2).fit(x)
    refine.assert_called_once()
    assert model._sensitive_pair_


def test_proximity_estimate_includes_inactive_faces_and_separated_points():
    from supervised_nmf.decomposition import _sensitive_projections

    components = np.array([[1., 0., 1.], [0., 1., 1.]])
    # Both of the first two rows project to (1, 0) even though their
    # second cross products differ. A third point supplies spread.
    x = np.array([[2., 0., 0.], [2., .25, 0.], [0., 2., 0.]])
    assert _sensitive_projections(components, x)
    x[1, 0] = 3.
    assert not _sensitive_projections(components, x)


def test_one_ulp_neighbor_is_not_an_anchor_copy():
    design = np.array([[1., .5], [.5, 1.], [.25, .75]])
    rows = np.vstack([design.T, design[:, 0]])
    rows[2, 2] = np.nextafter(rows[2, 2], 1.)
    values = np.eye(2)[[0, 1, 0]]
    _nnls._pair_refine(design, rows, values, None, 32, True, "auto", np.matmul)
    assert values[2, 1] > 0


@pytest.mark.parametrize("veto", [True, False])
def test_anchor_identities_are_exact_and_subject_to_qualification(veto):
    design = np.array([[1., .5], [.5, 1.], [.25, .75]])
    targets = np.tile(design.T, (17, 1))
    expected = np.tile(np.eye(2), (17, 1))
    values = expected.copy()
    values[values == 0.] = 2.**-54
    original = values.copy()
    with patch.object(_nnls, "_qualified_rows",
                      side_effect=[np.ones(32, bool), np.full(2, not veto)]), \
            patch.object(_nnls, "_pair_exact", side_effect=AssertionError):
        _nnls._pair_refine(design, targets, values, None, 32, True, "auto", np.matmul)
    np.testing.assert_array_equal(values, original if veto else expected)


@pytest.mark.parametrize("order", ["C", "F", "strided"])
@pytest.mark.parametrize("gap", [0, 1, 10000])
def test_column_norm_selection_matches_full_reduction(order, gap):
    from supervised_nmf import decomposition

    data = np.random.default_rng(6738).uniform(.1, 1., (1024, 64))
    data[:, 2] *= 3.
    data[:, 3] = data[:, 2]
    data[0, 3] += gap * np.spacing(data[0, 3])
    data[:, 15] = 0.
    if order == "F":
        data = np.asfortranarray(data)
    elif order == "strided":
        data = np.repeat(data, 2, axis=1)[::-1, ::2]
    original = data.copy()
    observed = []
    fast = decomposition._column_norms

    def compare(residual, anchors):
        norms, index, replay = fast(residual, anchors)
        full = np.linalg.norm(residual, axis=0)
        full[anchors] = -1
        assert full.argmax() == index
        assert full[index] == norms[index]
        observed.append(index)
        return norms, index, replay

    with patch.object(decomposition, "_column_norms", compare):
        fit = FeatureSPA(4).fit(data)
    np.testing.assert_array_equal(observed, fit.anchor_indices_)
    np.testing.assert_array_equal(original, data)
    previous = np.seterrcall(lambda event, flag: None)
    try:
        with np.errstate(under="call"), patch.object(decomposition, "_column_norms",
                                                    side_effect=AssertionError("custom handler")):
            reference = FeatureSPA(4).fit(data)
    finally:
        np.seterrcall(previous)
    np.testing.assert_array_equal(reference.anchor_indices_, fit.anchor_indices_)
    np.testing.assert_array_equal(reference.components_, fit.components_)


@pytest.mark.parametrize("first", [False, True])
def test_large_normalized_pivot_tie_keeps_first_column(first):
    from supervised_nmf import decomposition

    x = np.zeros((256, 64))
    x[:4, 3] = x[4:8, 6] = 1.
    x[10, 12] = 1.
    anchors = [] if first else [12]
    if first:
        x[10, 12] = 0.
    norms, index, replay = decomposition._column_norms(x, anchors)
    assert replay
    assert index == 3 and norms[index] == norms[6] == 2.


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("change", ["none", "ulp", "other", "zero"])
def test_native_separation_matches_original_layout(order, change):
    from supervised_nmf import decomposition

    rng = np.random.default_rng(2046)
    components = rng.uniform(.1, 1., (6, 64))
    x = np.array(np.tile(rng.uniform(.1, 1., (64, 64)), (4, 1)), order=order)
    if change == "ulp":
        x[64, -1] = np.nextafter(x[64, -1], 1.)
    elif change == "other":
        x[64, -1] = .01
    elif change == "zero":
        x[0] = x[64] = 0.
    product = decomposition.nnls_matmul()
    actual = decomposition._close_observations(components, x, product)
    reference = decomposition._close_observations(components, x, lambda a, b: product(a, b))
    assert actual == reference


@pytest.mark.parametrize("value", [0., -0., np.finfo(float).smallest_subnormal, 2.**-451, 2.**449, -3.])
def test_exponent_bounds_preserve_finite_magnitudes(value):
    import math

    x = np.zeros((256, 32))
    x[0] = -0.
    x[0, 0] = value
    x[1, 1] = 1.
    x.setflags(write=False)
    saved = x.tobytes()
    for a in (x, x.T, x[::-1, ::-1], x[:4], x[:1, :1]):
        powers = [math.frexp(abs(t))[1] for t in a.ravel() if t]
        expected = (min(powers), max(powers)) if powers else None
        assert _nnls._magnitude_bounds(a) == expected
    assert saved == x.tobytes()


def test_copied_features_switch_to_full_norms_after_two_replays():
    from supervised_nmf import decomposition

    x = np.tile(np.random.default_rng(619).uniform(.1, 1., (1024, 8)), (1, 12))
    with patch.object(decomposition, "_column_norms", wraps=decomposition._column_norms) as check:
        fit = FeatureSPA(6).fit(x)
    assert check.call_count == 2
    with np.errstate(under="warn"):
        reference = FeatureSPA(6).fit(x)
    np.testing.assert_array_equal(reference.anchor_indices_, fit.anchor_indices_)
    np.testing.assert_array_equal(reference.components_, fit.components_)
