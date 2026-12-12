"""Qualification and bounded matrix-free recovery of wide primal SVMs."""
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import _svm_wide as wide
from supervised_nmf.evaluation import _TrackedLinearSVC


@pytest.fixture(autouse=True)
def serial():
    with threadpool_limits(1):
        yield


@pytest.fixture
def native(monkeypatch):
    """Pin a native stop independently of liblinear version and backend."""
    def install(coef=0., intercept=0., *, warned=False):
        def stop(head, X, y, sample_weight=None):
            head.classes_ = np.unique(y)
            head.n_features_in_ = X.shape[1]
            head.coef_ = np.broadcast_to(coef, (1, X.shape[1])).copy()
            head.intercept_ = np.array([intercept]) if head.fit_intercept else 0.
            head.n_iter_ = 3
            if warned:
                warnings.warn("upstream convergence warning", ConvergenceWarning)
            return head

        monkeypatch.setattr(LinearSVC, "fit", stop)

    return install


def _verified_wide(head, n, p):
    info = head.svm_diagnostics_
    assert head.converged_ and not head.convergence_warnings_
    assert info["status"] == "recovered" and info["source"] == "refinement"
    assert "descent" in info["triggers"] and info["repair_shape"] == [n, p]
    assert info["native_iterations"] == head.n_iter_ == 3
    repair = info["repair"]
    assert repair["method"] == "active_set_lsqr" and repair["outcome"] == "verified"
    assert 0 < repair["work"] <= 128_000_000
    rounds = repair["rounds"]
    assert 0 < len(rounds) == repair["steps"] <= 24
    assert all(0 <= rows <= n and steps > 0 and back >= 0 for rows, steps, back in rounds)
    assert sum(steps for _, steps, _ in rounds) <= head.max_iter - head.n_iter_
    return rounds


@pytest.mark.parametrize("hidden, material", [(4.e-4, False), (2.e-3, True)])
def test_joint_descent_in_a_wide_active_quadratic(native, hidden, material, monkeypatch):
    # Each 2x2 block of sqrt(2C)*X has singular values 256 and s.
    # Labels follow the difference direction. Small errors over a range of
    # curvatures mask one low-curvature error from a short joint probe.
    s = np.r_[0., np.tile(8.*np.arange(1, 33), 2)]
    i = 2*np.arange(len(s))
    y = np.tile([-1, 1], len(s))
    X = np.zeros((len(y), len(y)))
    X[i, i] = X[i+1, i+1] = (256.+s)/32.
    X[i, i+1] = X[i+1, i] = (256.-s)/32.
    optimum = y*np.repeat(16.*s/(1.+s*s), 2)
    error = np.full_like(s, 1.e-5)
    error[0] = hidden
    stopped = optimum - y*np.repeat(16.*error/np.hypot(1., s), 2)
    assert np.all(y*(X @ optimum) < 1.) and np.all(y*(X @ stopped) < 1.)
    # With every hinge active the exact gap divided by F(0) is mean(error²).
    assert bool(np.mean(error**2) > np.sqrt(np.finfo(float).eps)) == material
    gradient = stopped - 256.*X.T @ (y-X @ stopped)
    scale = np.sqrt(256.*len(y)*(1.+256.*np.sum(X*X, axis=0)))
    assert np.max(abs(gradient)/scale) < 1.e-5
    native(stopped)
    for policy in ("direct", "recover"):
        head = _TrackedLinearSVC(dual=False, fit_intercept=False, C=128., tol=1.e-5, svm_policy=policy)
        if not material:
            head.fit(X, y)
            assert head.converged_ and head.svm_diagnostics_["status"] == "native"
            np.testing.assert_array_equal(head.coef_[0], stopped)
            def interrupted(*args, **kwargs):
                raise np.linalg.LinAlgError("optional search failed")
            with monkeypatch.context() as context:
                context.setattr(wide, "_increment", interrupted)
                head.fit(X, y)
            assert head.svm_diagnostics_["status"] == "native"
        elif policy == "direct":
            with pytest.warns(ConvergenceWarning, match="descent"):
                head.fit(X, y)
            assert not head.converged_ and head.svm_diagnostics_["repair"] is None
            np.testing.assert_array_equal(head.coef_[0], stopped)
        else:
            head.fit(X, y)
            _verified_wide(head, *X.shape)
            np.testing.assert_allclose(head.coef_[0], optimum, atol=2.e-8, rtol=1.e-9)



@pytest.mark.parametrize("entry", [-3., -.5])
def test_wide_stored_roundoff_cannot_certify_false_optimum(native, monkeypatch, entry):
    # Sequential CSR products round to 1. Real scores are -2 and .5.
    # A successful-looking LSQR stop and zero rounded slacks do not
    # establish either improvement or stationarity of stored coefficients.
    row = np.r_[2.**56, entry, -2.**56, 1., np.zeros(125)]
    X = sparse.csr_matrix([row, -row])
    native()
    proposal = np.r_[np.ones(4), np.zeros(125)]
    monkeypatch.setattr(wide, "lsqr", lambda *a, **k: (proposal, 1, 1))
    head = _TrackedLinearSVC(C=2.**70, fit_intercept=False, dual=False)
    with pytest.warns(ConvergenceWarning, match="descent"):
        head.fit(X, [1, -1])
    assert not head.coef_.any()
    assert head.svm_diagnostics_["status"] == "unqualified"


def test_wide_exact_hinge_counted_once(native):
    axis = np.r_[1., np.zeros(128)]
    native(axis)
    head = _TrackedLinearSVC(C=.25, fit_intercept=False, dual=False)
    head.fit(np.array([axis, -axis]), [1, -1])
    _verified_wide(head, 2, 129)
    np.testing.assert_allclose(head.coef_[0], .5*axis)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 0, 2], [1, 2, 3, 0]])
def test_balanced_large_columns_do_not_create_descent(native, bias, order):
    a = 2.**52
    X = sparse.csr_matrix([[a+1., a+2.], [a, a+1.]]*2)
    y = np.array([-1, -1, 1, 1])
    native()
    head = _TrackedLinearSVC(fit_intercept=bias, dual=False)
    head.fit(X[order], y[order])
    assert head.svm_diagnostics_["status"] == "native"
    assert not head.coef_.any()


@pytest.mark.parametrize("p", [3, 129])
def test_coordinate_cancellation_at_optimum_is_not_descent(native, p):
    a = 2.**54
    D = np.array([[a, .5, -a], [-a, .5, a], [.5, 0., 0.], [.5, 0., 0.],
                  [0., 0., .5], [0., 0., .5]])
    y = np.array([-1, 1]*3)
    X = sparse.csr_matrix(np.pad(y[:, None]*D, ((0, 0), (0, p-3))))
    # All real margins are .5, and the signed column sums give the exact
    # zero gradient. Native evaluation nevertheless loses one positive sign.
    native(np.r_[np.ones(3), np.zeros(p-3)])
    head = _TrackedLinearSVC(fit_intercept=False, dual=False)
    with pytest.warns(ConvergenceWarning, match="could not be verified"):
        head.fit(X, y)
    assert head.svm_diagnostics_["triggers"] == ["unverifiable"]
    assert head.svm_diagnostics_["repair"] is None


@pytest.mark.parametrize("width", [4, 128])
@pytest.mark.parametrize("policy", ["direct", "recover"])
def test_accurate_scores_are_used_for_intercept_ties(native, width, policy):
    # At the exact optimum each nonzero row has signed margin .5.
    # Sequential sparse products lose .25 twice, enough to move the
    # intercept across the last row's genuine tie if those sums are used.
    a = 2.**54
    y = np.array([1, 1, 1, 1, -1, -1, 1, -1, -1])
    D = np.array([[a, .25, -a, .25], [-a, .25, a, .25],
                  [.5, 0., 0., 0.], [.5, 0., 0., 0.],
                  [0., 0., .5, 0.], [0., 0., .5, 0.],
                  [0., .5, 0., 0.], [0., 0., 0., .5], [0., 0., 0., 0.]])
    X = sparse.csr_matrix(np.pad(D*y[:, None], ((0, 0), (0, width-4))))
    native(np.r_[np.ones(4), np.zeros(width-4)])
    head = _TrackedLinearSVC(dual=False, svm_policy=policy).fit(X, y)
    assert head.svm_diagnostics_["status"] == "native"
    assert head.intercept_[0] == 0. and head.predict(X)[-1] == -1


def test_small_solver_cannot_publish_uphill_rounded_proposal(native, monkeypatch):
    from supervised_nmf import _svm_quality
    row = np.array([2.**56, -3., -2.**56, 1.])
    X = sparse.csr_matrix([row, -row])
    native()
    monkeypatch.setattr(_svm_quality, "_refine", lambda *args: np.ones(4))
    head = _TrackedLinearSVC(C=2.**70, fit_intercept=False, dual=False)
    with pytest.warns(ConvergenceWarning):
        head.fit(X, [1, -1])
    assert not head.coef_.any()
    assert head.svm_diagnostics_["status"] == "unqualified"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_short_design_reserves_vector_work(n):
    p = 998
    work = wide.new_trial(n, p)["work"]
    assert work >= 12*wide._iteration_cost(n, p) + 64*n*p
    assert work + wide._round_cost(n, p, n, 1, 0) < 128_000_000


@pytest.mark.parametrize("width", [960, 1024])
@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
def test_large_resolved_scores_do_not_depend_on_zero_padding(native, width, layout):
    y = np.r_[np.tile([-1, 1], 512), 1]
    X = np.zeros((len(y), width))
    X[:, 0] = y
    X[-1, 0] = 2.**24
    optimum = np.zeros(width)
    optimum[0] = .5
    native(optimum)
    for policy in ("direct", "recover"):
        head = _TrackedLinearSVC(C=2.**-11, fit_intercept=False, dual=False, svm_policy=policy)
        head.fit(layout(X), y)
        assert head.svm_diagnostics_["status"] == "native"
        np.testing.assert_array_equal(head.coef_[0], optimum)


@pytest.mark.parametrize("mass", [0., 2.**-160])
def test_wide_verification_checks_each_positive_weight_sign(native, monkeypatch, mass):
    rows = np.zeros((5, 129))
    rows[:4, :4] = .5*np.eye(4)
    rows[-1, :4] = [2.**56, -3., -2.**56, .5]
    X = sparse.csr_matrix(np.vstack((rows, -rows)))
    sample = np.tile([1., 1., 1., 1., mass], 2)
    y = np.repeat([1, -1], 5)
    native()
    proposal = np.r_[np.ones(4), np.zeros(125)]
    monkeypatch.setattr(wide, "lsqr", lambda *a, **k: (proposal, 1, 1))
    head = _TrackedLinearSVC(fit_intercept=False, dual=False)
    if mass:
        with pytest.warns(ConvergenceWarning):
            head.fit(X, y, sample_weight=sample)
        assert not head.coef_.any() and not head.converged_
    else:
        head.fit(X, y, sample_weight=sample)
        _verified_wide(head, 8, 129)
        np.testing.assert_array_equal(head.coef_[0], proposal)


def test_sensitive_weighted_wide_fit_reaches_strict_verification(native):
    from scipy.linalg import hadamard
    # Eliminate orthogonal slopes first. Only the penalized scalar
    # intercept couples observations in this all-active problem.
    x = hadamard(256)[:96]/16.
    s = np.resize([.5, 1., 1.5, 2.], len(x))
    y = np.resize([-1, 1, 1, -1, 1, -1], len(x))
    weight = np.resize([1., .5, 2., 1.5, .75], len(x))
    q = .125*weight*np.where(y == 1, 1.5, .75)
    a = 2.*q/(1.+2.*q*s**2)
    b = 1.75**2*(a @ y)/(1.+1.75**2*a.sum())
    native()
    head = _TrackedLinearSVC(C=.125, dual=False, intercept_scaling=1.75,
                             class_weight={-1: .75, 1: 1.5})
    head.fit(x*s[:, None], y, sample_weight=weight)
    _verified_wide(head, len(x), 257)
    np.testing.assert_allclose(head.coef_[0], x.T @ (a*s*(y-b)), atol=1e-12)
    assert head.intercept_[0] == pytest.approx(b, abs=1e-12)


def test_wide_subnormal_mass_cannot_supply_lower_bound():
    # The normalized first weight rounds from 9/16 of the smallest
    # subnormal to a full unit. Its apparent reduction crosses the floor.
    alpha = np.array([np.nextafter(0., 1.), 1.])
    w = np.r_[-9000., np.zeros(128)]
    rms = np.r_[2.**-26, np.zeros(128)]
    assert wide._lower_decrease(np.array([1., -1.]), alpha, 2.**-35.5, w,
                                np.array([-9000.*2.**511, 0.]), 0.*w, np.zeros(2), rms) == 0.


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("bias", [0., 1.7])
def test_weighted_hinge_crossings_in_raw_units(monkeypatch, native, layout, bias):
    # Repeating each coordinate in a unit direction preserves the scalar
    # problem's L2 penalty. The two outer observations leave the active set.
    x = np.array([-4., -.4, .3, 3.5, 1.e200])
    X = layout(np.repeat((x/12.)[:, None], 144, axis=1))
    y = np.array([-1, -1, 1, 1, -1])
    sample = np.array([2., 8., 1., 1.5, 0.])
    # C times class and sample weights gives [.5, 2, 1, 1.5, 0].
    D = np.column_stack((x[:4], np.full(4, bias)))
    B = 2.*D[1:3].T*np.array([2., 1.])
    optimum = np.linalg.solve(np.eye(2)+B @ D[1:3], B @ y[1:3])
    assert (y[:4]*(D @ optimum) < 1.).tolist() == [False, True, True, False]
    native()
    if sparse.issparse(X):
        def forbidden(*args, **kwargs):
            pytest.fail("Wide sparse recovery materialized the design")

        monkeypatch.setattr(type(X), "toarray", forbidden)
        monkeypatch.setattr(sparse.csc_matrix, "toarray", forbidden)
    head = _TrackedLinearSVC(dual=False, C=.5, class_weight={-1: .5, 1: 2.},
                             fit_intercept=bool(bias), intercept_scaling=bias or 1.)
    head.fit(X, y, sample_weight=sample)
    rounds = _verified_wide(head, 4, 144 + bool(bias))
    assert rounds[0][0] == 4 and rounds[-1][0] == 2
    np.testing.assert_allclose(head.coef_[0], optimum[0]/12., atol=1.e-10)
    np.testing.assert_allclose(head.intercept_, optimum[1]*bias, atol=1.e-10)
    np.testing.assert_allclose(head.decision_function(X[:4]), D @ optimum, atol=1.e-9)


@pytest.mark.parametrize("bias", [False, True])
def test_synthetic_parameter_counts_toward_svd_limit(native, bias):
    y = np.array([-1, 1, -1, 1])
    X = np.zeros((4, 128))
    X[:, 0] = y
    native()
    head = _TrackedLinearSVC(dual=False, C=.5, fit_intercept=bias).fit(X, y)
    if bias:
        _verified_wide(head, 4, 129)
    else:
        assert head.svm_diagnostics_["repair"]["method"] == "active_set_svd"
    np.testing.assert_allclose(head.decision_function(X), .8*y, atol=1.e-12)


@pytest.mark.parametrize("last", [0., 1.])
def test_size_limit_after_removing_zero_weights(native, last):
    # (450+800)*800 is exactly the million-element gate.
    y = np.resize([-1, 1], 451)
    X = sparse.csr_matrix((y.astype(float), (np.arange(451), np.zeros(451, dtype=int))), shape=(451, 800))
    sample = np.r_[np.ones(450), last]
    native()
    head = _TrackedLinearSVC(dual=False, C=.5, fit_intercept=False)
    if last:
        with pytest.warns(ConvergenceWarning, match="descent"):
            head.fit(X, y, sample_weight=sample)
        info = head.svm_diagnostics_
        assert not head.converged_ and not head.coef_.any()
        assert info["repair_shape"] == [451, 800] and info["repair"]["outcome"] == "size_limit"
        assert info["repair"]["steps"] == 0
    else:
        head.fit(X, y, sample_weight=sample)
        _verified_wide(head, 450, 800)
        assert head.coef_[0, 0] == pytest.approx(450./451.)


def test_wide_work_limit_can_bind_before_iteration_limit(native):
    # The sparse design fits the size gate exactly, but a broad spectrum
    # precludes solving its active quadratic in the available inner steps.
    block = sparse.diags(np.arange(1., 501.))
    X = sparse.vstack([block]*3, format="csr")
    y = np.tile([-1, 1], 750)
    native()
    head = _TrackedLinearSVC(dual=False, C=.5, fit_intercept=False, max_iter=20000)
    with pytest.warns(ConvergenceWarning, match="descent"):
        head.fit(X, y)
    repair = head.svm_diagnostics_["repair"]
    assert repair["outcome"] == "work_limit" and 0 < repair["work"] <= 128_000_000
    assert 0 < sum(r[1] for r in repair["rounds"]) < head.max_iter-head.n_iter_
    assert not head.converged_ and not head.coef_.any()


@pytest.mark.parametrize("failure", ["one_step", "corrupt", "nonfinite", "exception"])
def test_failed_wide_proposals_publish_no_partial_step(monkeypatch, native, failure):
    X = np.zeros((4, 129))
    X[:, :2] = [[-2., .25], [-.1, 1.], [.3, .9], [1., .2]]
    y = np.array([-1, -1, 1, 1])
    initial = np.zeros(129)
    initial[0] = .01
    native(initial, -.01)
    solve = wide.lsqr
    limits = []

    def proposal(*args, **kwargs):
        limits.append(kwargs["iter_lim"])
        if failure == "exception":
            raise np.linalg.LinAlgError("failed wide solve")
        result = solve(*args, **kwargs)
        if failure in ("corrupt", "nonfinite"):
            # Leave a successful solver flag and residual estimates intact.
            # The finite corruption improves the loss but adds a nonstationary
            # coefficient on an unused column.
            result[0][10] = 1.e-4 if failure == "corrupt" else np.nan
        return result

    monkeypatch.setattr(wide, "lsqr", proposal)
    head = _TrackedLinearSVC(dual=False, C=.05, max_iter=4 if failure == "one_step" else 1000)
    with pytest.warns(ConvergenceWarning, match="descent"):
        head.fit(X, y)
    assert limits and not head.converged_
    info = head.svm_diagnostics_
    assert info["source"] == "liblinear" and info["status"] == "unqualified"
    repair = info["repair"]
    assert repair["outcome"] != "verified" and 0 < repair["work"] <= 128_000_000
    if failure == "one_step":
        assert limits == [1] and sum(r[1] for r in repair["rounds"]) == 1
    np.testing.assert_array_equal(head.coef_[0], initial)
    np.testing.assert_array_equal(head.intercept_, [-.01])


@pytest.mark.parametrize("case", ["tie", "cap", "upstream", "auto_dual"])
def test_wide_native_boundaries_do_not_launch_recovery(monkeypatch, native, case):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected wide solve")

    monkeypatch.setattr(wide, "lsqr", forbidden)
    native(warned=case == "upstream")
    y = np.array([-1, 1, -1, 1])
    X = np.ones((4, 129))
    if case != "tie":
        X[:, 0] = y
    head = _TrackedLinearSVC(dual="auto" if case == "auto_dual" else False,
                             max_iter=3 if case == "cap" else 1000)
    if case == "upstream":
        with pytest.warns(ConvergenceWarning, match="upstream convergence warning"):
            head.fit(X, y)
    else:
        head.fit(X, y)
    info = head.svm_diagnostics_
    assert info["repair"] is None and info["source"] == "liblinear"
    if case in ("cap", "upstream"):
        assert info["status"] == "native_warning"
        assert info["triggers"] == ["iteration_limit" if case == "cap" else "upstream"]
    else:
        assert info["status"] == ("dual" if case == "auto_dual" else "native")
        np.testing.assert_array_equal(head.predict(X), np.full(len(y), -1))
