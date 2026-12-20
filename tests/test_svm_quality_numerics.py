"""Additional objective, storage and failure-path controls for the SVM policies."""
from math import fsum

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import _svm_quality as quality
from supervised_nmf.evaluation import _TrackedLinearSVC


@pytest.fixture(autouse=True)
def serial():
    with threadpool_limits(1):
        yield


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("reverse", [False, True])
def test_loss_change_preserves_ordered_fsum_overflow(sign, reverse):
    # Removing the interior zero can either cause or suppress intermediate
    # overflow. Compare with fsum on the original sequence on this platform.
    unit = 2.**971
    if reverse:
        h = np.finfo(float).max - unit
        values = [-h, 2.**917, -7*2.**968, 0., -5*2.**968, h]
    else:
        b = 2**52
        values = [-(b+1)*unit, .375*unit, (2*b-2)*unit, 0., (b+2)*unit]
    terms = np.zeros(8192)
    terms[:len(values)] = sign*np.array(values)
    # Each nonzero term crosses the hinge. Divide twice to avoid squaring
    # the large slack. The two parameter vectors have equal penalty.
    slack = 2.**513
    alpha = np.abs(terms)/slack/slack
    inactive = terms == 0.
    alpha[inactive] = (1.-alpha.sum())/inactive.sum()
    old = np.where(terms < 0., -slack, 2.)
    new = np.where(terms > 0., -slack, 2.)
    args = (np.ones_like(terms), alpha, 1., np.array([1., 0.]), np.array([0., 1.]),
            old, new, new-old)
    try:
        expected = fsum(terms)
    except OverflowError:
        with pytest.raises(OverflowError):
            quality._improves(*args)
    else:
        assert quality._improves(*args) == (expected < 0.)


@pytest.mark.parametrize("residual", [-2.**-58, 0., 2.**-58])
def test_loss_change_preserves_cancellation_and_strict_ties(residual):
    # The small increment rounds away in the new score. It still decides
    # whether the two larger, opposite loss changes give a strict decrease.
    old = np.array([.5, .25, 0., 2.])
    new = np.array([0., .25, .5, 2.])
    change = np.array([-.5, -residual, .5, 0.])
    assert quality._improves(np.ones(4), np.full(4, .25), 1., np.array([1., 0.]),
                             np.array([0., 1.]), old, new, change) == (residual < 0.)


@pytest.fixture
def premature(monkeypatch):
    fit = LinearSVC.fit

    def zero(head, X, y, sample_weight=None):
        result = fit(head, X, y, sample_weight=sample_weight)
        head.coef_.fill(0.)
        if head.fit_intercept:
            head.intercept_.fill(0.)
        return result

    monkeypatch.setattr(LinearSVC, "fit", zero)


def test_recovery_with_non_native_byte_order(premature):
    swapped = np.dtype(float).newbyteorder("S")
    y = np.array([-1, 1, -1, 1])
    X = y[:, None].astype(swapped)
    sample = np.array([.5, .5, 1.5, 1.5], dtype=swapped)
    head = _TrackedLinearSVC(dual=False, class_weight="balanced")
    head.fit(X, y, sample_weight=sample)
    assert head.svm_diagnostics_["status"] == "recovered"
    assert head.coef_[0, 0] == pytest.approx(8./9.)
    assert head.intercept_[0] == pytest.approx(0.)


@pytest.mark.parametrize("bias", [0., .4, 3.])
@pytest.mark.parametrize("weight", ["balanced", {2: .5, 7: 1.25}])
@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix, sparse.csc_array])
def test_exact_effective_weights_and_bias_penalty(premature, bias, weight, layout):
    X = np.array([[.2, .7], [.5, .2], [.8, .3], [.4, .4], [.3, .2]])
    y = np.array([2, 2, 7, 7, 2])
    sample = np.array([.25, 1., .5, 2., 0.])
    model = _TrackedLinearSVC(dual=np.bool_(False), C=.05, fit_intercept=bool(bias),
                              intercept_scaling=bias or 1., class_weight=weight)
    model.fit(layout(X), y, sample_weight=sample)
    assert model.svm_diagnostics_["status"] == "recovered"
    if weight == "balanced":
        weight = {k: sample.sum() / (2*sample[y == k].sum()) for k in (2, 7)}
    q = model.C*sample*np.array([weight[k] for k in y])
    D = np.column_stack((X, np.full(len(y), bias)))
    signs = np.where(y == 7, 1., -1.)
    expected = np.linalg.solve(np.eye(3) + 2*D.T @ (q[:, None]*D), 2*D.T @ (q*signs))
    assert np.max(signs*(D @ expected)) < 1.
    np.testing.assert_allclose(model.decision_function(X), D @ expected, atol=2e-14, rtol=2e-13)


def test_wide_sparse_rejection_before_densification(monkeypatch, premature):
    def forbidden(*args, **kwargs):
        pytest.fail("A wide sparse check must not materialize the design")

    X = sparse.csr_matrix(([1., 3., 1., 3.], ([0, 1, 2, 3], [0, 0, 0, 0])), shape=(4, 2048))
    monkeypatch.setattr(type(X), "toarray", forbidden)
    head = _TrackedLinearSVC(dual=False)
    with pytest.warns(ConvergenceWarning, match="descent"):
        head.fit(X, [0, 1, 0, 1])
    assert not head.converged_
    info = head.svm_diagnostics_
    assert info["repair_shape"] == [4, 2049]
    assert info["repair"]["outcome"] == "size_limit" and info["repair"]["steps"] == 0
    assert info["source"] == "liblinear" and not head.coef_.any() and not head.intercept_.any()


@pytest.mark.parametrize("failure", ["condition", "verification", "exception"])
def test_no_partial_publication_when_recovery_fails(monkeypatch, premature, failure):
    if failure == "verification":
        monkeypatch.setattr(quality, "_verified", lambda *args: False)
    elif failure == "condition":
        solve = quality.lstsq

        def truncated(*args, **kwargs):
            z, res, rank, singular = solve(*args, **kwargs)
            return z, res, rank - 1, singular

        monkeypatch.setattr(quality, "lstsq", truncated)
    else:
        def failed(*args, **kwargs):
            raise np.linalg.LinAlgError

        monkeypatch.setattr(quality, "lstsq", failed)
    head = _TrackedLinearSVC(dual=False, C=.01)
    with pytest.warns(ConvergenceWarning, match="descent"):
        head.fit([[.2], [.6], [.1], [.3]], [0, 1, 0, 1])
    info = head.svm_diagnostics_
    assert not head.converged_ and info["status"] == "unqualified"
    assert info["repair"]["steps"] == 1 and info["repair"]["outcome"] != "verified"
    assert info["source"] == "liblinear" and not head.coef_.any() and not head.intercept_.any()


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("hidden", ["pair", "triple"])
def test_joint_descent_behind_large_columns(monkeypatch, layout, hidden):
    # Pin a silent all-positive stop. Each raw gradient component is tiny
    # relative to its own column, but an inexpensive combination separates
    # the groups with unit signed margins. No pair suffices in the last case.
    y = np.tile([1, 1, 0], 2)
    if hidden == "pair":
        base = np.array([[2500002., 2500000., 999998.],
                         [1500002., 1500000., 2999998.],
                         [1999998., 2000000., 2000002.]])
        slope = np.array([2000006., 2000000., 1999994.])/(36.e12)
        witness = np.array([.5, -.5, 0.])
    else:
        u = 1.e6*np.array([5., 3., 4.])
        v = 1.e6*np.array([2., 6., 4.])
        base = np.column_stack((u, v, u+v+2.*np.array([1., 1., -1.])))
        slope = np.array([1./18.e6, 1./36.e6, 0.])
        witness = np.array([-.5, -.5, .5])
    X = layout(np.tile(base, (2, 1)))
    fit = LinearSVC.fit

    def early(head, *args, **kwargs):
        fit(head, *args, **kwargs)
        head.coef_[0], head.intercept_[0] = slope, 0.
        return head

    monkeypatch.setattr(LinearSVC, "fit", early)
    with pytest.warns(ConvergenceWarning, match="descent"):
        direct = _TrackedLinearSVC(dual=False, tol=1.e-5, svm_policy="direct").fit(X, y)
    np.testing.assert_array_equal(direct.coef_[0], slope)
    assert not direct.converged_ and direct.svm_diagnostics_["repair"] is None
    recovered = _TrackedLinearSVC(dual=False, tol=1.e-5).fit(X, y)
    assert recovered.svm_diagnostics_["status"] == "recovered"
    np.testing.assert_array_equal(recovered.predict(X), y)
    slack = np.maximum(0., 1.-(2*y-1)*recovered.decision_function(X))
    theta = np.r_[recovered.coef_[0], recovered.intercept_]
    assert .5*(theta @ theta) + slack @ slack < .5*(witness @ witness)
    # The rational solution of (I + 4 D.T D) theta = 4 D.T y for the
    # three distinct augmented rows D has all six hinges active.
    if hidden == "pair":
        exact = [0.9701493731343354, 0.9701491343283652, -0.9402985074627009]
    else:
        exact = [0.9562043871809908, 0.9562043871809909, -0.9124087451649016]
    np.testing.assert_allclose(recovered.decision_function(X), exact*2, atol=4.e-9, rtol=0.)


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("case", ["correctable", "one_step", "persistent", "rank_loss"])
def test_cancelling_svm_columns_require_a_verified_increment(monkeypatch, layout, case):
    X = layout(np.tile([[5000000., 2000000., 7000002.], [3000000., 6000000., 9000002.],
                        [4000000., 4000000., 7999998.]], (2, 1)))
    y = np.tile([1, 1, 0], 2)
    head = LinearSVC(dual=False, tol=1.e-5).fit(X, y)
    initial = np.array([1./18.e6, 1./36.e6, 0.])
    head.coef_[0], head.intercept_[0] = initial, 0.
    native = int(head.n_iter_)
    head.max_iter = native + (1 if case == "one_step" else 2)
    solve = quality.lstsq
    rhs = []

    def perturbed(B, b, **kwargs):
        rhs.append(b.copy())
        z, residual, rank, singular = solve(B, b, **kwargs)
        if len(rhs) == 1 or case == "persistent":
            # Change the scaled solution without changing hinge membership.
            z[0] += 3.e-8
        elif case == "rank_loss":
            rank -= 1
        return z, residual, rank, singular

    monkeypatch.setattr(quality, "lstsq", perturbed)
    if case == "correctable":
        quality.check_svm(head, X, y, policy="recover")
        assert head.svm_diagnostics_["status"] == "recovered"
        np.testing.assert_array_equal(head.predict(X), y)
        expected = [0.9562043871809908, 0.9562043871809909, -0.9124087451649016]
        np.testing.assert_allclose(head.decision_function(X), expected*2, atol=4.e-9, rtol=0.)
    else:
        with pytest.warns(ConvergenceWarning, match="descent"):
            quality.check_svm(head, X, y, policy="recover")
        assert head.svm_diagnostics_["status"] == "unqualified"
        np.testing.assert_array_equal(head.coef_[0], initial)
        assert head.intercept_[0] == 0.
    repair = head.svm_diagnostics_["repair"]
    assert int(head.n_iter_) == native
    assert repair["steps"] == len(rhs) == (1 if case == "one_step" else 2)
    assert repair["outcome"] == {"correctable": "verified", "rank_loss": "ill_conditioned"}.get(case, "unverified")
    assert not rhs[0][-4:].any()
    if len(rhs) == 2:
        assert np.any(rhs[1][-4:])  # The increment retains the original penalty.


def _correlated_stop():
    X = np.tile([[2500002., 2500000., 999998.], [1500002., 1500000., 2999998.],
                 [1999998., 2000000., 2000002.]], (2, 1))
    y = np.tile([1, 1, 0], 2)
    model = LinearSVC(dual=False, tol=1.e-5).fit(X, y)
    model.coef_[0] = np.array([2000006., 2000000., 1999994.])/36.e12
    model.intercept_[0] = 0.
    return X, y, model


def test_joint_probe_ignores_an_inactive_row_moving_away_from_its_hinge():
    X, y, model = _correlated_stop()
    extra = np.array([1.e10, 0., 0.])
    assert model.decision_function(extra[None, :])[0] > 1.
    X, y = np.vstack((X, extra)), np.append(y, 1)
    quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["status"] == "recovered"
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("scale", [1.e10, 1.e12])
def test_joint_probe_can_stop_before_an_entering_hinge(layout, weighted, scale):
    X, y, model = _correlated_stop()
    X, y = np.vstack((X, [0., scale, 0.])), np.append(y, 1)
    weights = np.r_[np.ones(6), 2.] if weighted else None
    initial = model.coef_[0].copy()
    witness = initial + np.array([5.e-8, -5.e-8, 0.])

    def objective(w, b=0.):
        slack = np.maximum(0., 1.-(2*y-1)*(X@w+b))
        return .5*(w@w+b*b) + np.sum(slack**2 if weights is None else weights*slack**2)

    # A full contrast is disastrous. A short one improves all six
    # original margins and leaves the last signed score above 55.
    assert X[-1]@witness > 55.
    assert objective(initial)-objective(witness) > 8*np.sqrt(np.finfo(float).eps)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(model, layout(X), y, policy="direct", sample_weight=weights)
    np.testing.assert_array_equal(model.coef_[0], initial)
    quality.check_svm(model, layout(X), y, policy="recover", sample_weight=weights)
    assert model.svm_diagnostics_["status"] == "recovered"
    assert objective(model.coef_[0], model.intercept_[0]) < objective(witness)


def test_hinge_at_start_really_blocks_the_contrast():
    X, y, model = _correlated_stop()
    X, y = np.vstack((X, [0., 18.e6, 0.])), np.append(y, 1)
    # A feasible dual multiplier certifies a gap below even tol squared.
    t = 16./3.
    u, v = -t/3.e6, -4*t/1.5e6
    dual = np.r_[np.tile([(t+u)/4+v/2, (t+u)/4-v/2, (t-u)/2], 2)/2, t/9.e6]
    D = np.c_[X, np.ones(len(y))]*(2*y-1)[:, None]
    theta = np.r_[model.coef_[0], 0.]
    scores = D @ theta
    slack = np.maximum(0., 1.-scores)
    gap = .5*np.sum((theta-2*D.T@dual)**2) + np.sum((slack-dual)**2 + 2*dual*np.maximum(0., scores-1.))
    assert np.all(dual >= 0.) and gap/len(y) < model.tol**2
    quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["status"] == "native"


def test_joint_descent_does_not_densify_wide_sparse_inputs(monkeypatch):
    X, y, model = _correlated_stop()
    X = sparse.hstack((sparse.csr_matrix(X), sparse.csr_matrix((len(y), 2000))), format="csr")
    model.coef_ = np.pad(model.coef_, ((0, 0), (0, 2000)))
    model.n_features_in_ = X.shape[1]
    original = model.coef_.copy()
    monkeypatch.setattr(type(X), "toarray", lambda *args: pytest.fail("densified"))
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["repair"]["outcome"] == "size_limit"
    np.testing.assert_array_equal(model.coef_, original)


@pytest.mark.parametrize("step, expected", [(3.e-5, []), (1.e-4, ["descent"])])
@pytest.mark.parametrize("padding", [0, 32])
def test_joint_materiality_in_original_objective_units(step, expected, padding):
    X, y, _ = _correlated_stop()
    # Stationary coefficients from the rational active-set solution.
    optimal = np.array([.4776119427859954, -.4776119378107914,
                        2.4874825870638558e-9, 1.243781094526953e-15])
    theta = optimal.copy()
    theta[:3] += step*(np.array([1., -1., 0.]) - 1./9.e6)
    delta = theta-optimal
    # All hinges active, so the exact curvature determines the gap here.
    gap = .5*(delta @ delta) + np.sum((X @ delta[:3])**2)
    assert bool(gap > len(y)*np.sqrt(np.finfo(float).eps)) == bool(expected)
    issues, _, _ = quality._assess(
        np.pad(X, ((0, 0), (0, padding))), 2*y-1, np.full(len(y), 1./len(y)),
        1./np.sqrt(2.*len(y)), 1., np.r_[theta[:3], np.zeros(padding), theta[-1]], 1.e-5)
    assert issues == expected


def test_joint_probe_does_not_publish_an_inaccurate_refinement(monkeypatch):
    X, y, model = _correlated_stop()
    refine = quality._refine
    original = model.coef_.copy()

    def partial(*args):
        theta = refine(*args)
        # Improving and below native tolerance, yet much larger than
        # the required post-correction residual along a hidden contrast.
        theta[:3] += 1.e-6*(np.array([1., -1., 0.]) - 1./9.e6)
        return theta

    monkeypatch.setattr(quality, "_refine", partial)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["repair"]["outcome"] == "unverified"
    np.testing.assert_array_equal(model.coef_, original)


@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("scale", [1.e6, 1.e8])
def test_scalar_heads_do_not_skip_a_short_descent(padding, scale):
    X = np.pad(np.array([[scale], [1.], [1.]]), ((0, 0), (0, padding)))
    y = np.array([1, 1, 0])
    head = LinearSVC(dual=False, fit_intercept=False, tol=1.e-5).fit(X, y)
    head.coef_[0] = 0.
    head.coef_[0, 0] = .5
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="direct")
    assert head.coef_[0, 0] == .5
    quality.check_svm(head, X, y, policy="recover")
    assert head.svm_diagnostics_["status"] == "recovered"
    assert head.coef_[0, 0] == pytest.approx(scale/(scale**2+2.5), rel=1.e-12, abs=0.)


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("stop", ["bias", "both", "entering"])
def test_tiny_scores_with_a_large_inactive_row(layout, stop):
    large = (1.+5.e-13)/2.000001e-6 if stop == "entering" else 1.e6
    X, y = layout([[0.], [2.e-6], [large]]), np.array([1, 0, 0])
    model = LinearSVC(dual=False, C=.5, tol=1.e-5).fit(X, y)
    if stop == "entering":
        model.coef_[0, 0], model.intercept_[0] = -2.000001e-6, 0.
    elif stop == "bias":
        model.coef_[0, 0], model.intercept_[0] = -2.e-6/(1.+4.e-12), 0.
    else:
        # A native stop where a bias-only adjustment crosses the hinge.
        model.coef_[0, 0], model.intercept_[0] = -1.e-6, -1.e-12
    with pytest.warns(ConvergenceWarning, match="sensitive"):
        quality.check_svm(model, X, y, policy="direct")
    quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["status"] == "recovered"
    np.testing.assert_array_equal(model.predict(X), y)
    if stop == "entering":
        # All three losses are now active in exact arithmetic.
        assert model.intercept_[0] == pytest.approx(1.33333333333e-12, abs=1.e-15)
        assert model.coef_[0, 0] == pytest.approx(-2.00000100000167e-6, abs=1.e-15)
        return
    np.testing.assert_allclose([model.coef_[0, 0], model.intercept_[0]],
                               np.array([-6.e-6, 4.e-12])/(3.+8.e-12), atol=1.e-15)


@pytest.mark.parametrize("y", [[0, 1], [1, 0]])
def test_zero_slopes_can_hide_a_resolved_sign_change(premature, y):
    X = np.array([[1.e-6], [3.e-6]])
    model = _TrackedLinearSVC(dual=False, tol=1.e-5).fit(X, y)
    assert model.svm_diagnostics_["triggers"] == ["sensitivity"]
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("bias", [True, False])
def test_sparse_cancellation_at_true_optimum_preserves_ties(bias):
    block = np.r_[np.ones(2048), np.full(2048, 2.**-43)]
    X = sparse.csr_matrix(np.tile(block, 2)[:, None])
    y = np.repeat([0, 1], len(block))
    model = LinearSVC(dual=False, fit_intercept=bias, tol=1.e-5).fit(X, y)
    model.coef_.fill(0.)
    if bias:
        model.intercept_.fill(0.)
    quality.check_svm(model, X, y, policy="recover")
    assert model.svm_diagnostics_["status"] == "native"
    assert not model.predict(X).any()


@pytest.mark.parametrize("failure", [None, "bad", "singular"])
def test_only_independent_dual_gap_can_skip_the_probe(failure, monkeypatch):
    X = np.array([[-1., 0.], [1., 0.]])
    y = np.array([-1., 1.])
    f = .01
    # Both margins are active. The normalized gap is (1+f²)*delta².
    theta = np.array([1./(1.+f*f)-2.e-5, 0.])
    attempts = []

    def proposal(*args):
        attempts.append(True)
        return 0.

    def broken(A, b):
        if failure == "singular":
            raise np.linalg.LinAlgError()
        return np.zeros_like(b)

    monkeypatch.setattr(quality, "_joint_descent", proposal)
    if failure:
        monkeypatch.setattr(np.linalg, "solve", broken)
    issues, _, _ = quality._assess(X, y, np.array([.5, .5]), f, 0., theta, 1.e-4)
    assert not issues
    assert attempts == ([True] if failure else [])
    # Verification must go through the stricter independent check.
    quality._assess(X, y, np.array([.5, .5]), f, 0., theta, 1.e-4, verification=1.e-9)
    assert len(attempts) == (2 if failure else 1)


def test_poisoned_dual_proposal_cannot_conceal_a_bad_fit(monkeypatch):
    X, y, model = _correlated_stop()
    monkeypatch.setattr(np.linalg, "solve", lambda A, b: np.full_like(b, 1.e6))
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(model, X, y, policy="direct")
    assert model.svm_diagnostics_["status"] == "unqualified"


def test_unrelated_multiclass_solver_is_untouched():
    head = _TrackedLinearSVC(dual=False)
    head.fit([[0.], [1.], [2.], [3.], [4.], [5.]], [1, 1, 2, 2, 3, 3])
    assert not hasattr(head, "svm_diagnostics_")


def test_sparse_duplicates_are_reduced_in_sklearn_order():
    X = sparse.coo_matrix(([True, True, True], ([0, 0, 1], [0, 0, 0])), shape=(2, 1))
    head = _TrackedLinearSVC(dual=False).fit(X, [1, 0])
    assert head.svm_diagnostics_["status"] == "native"
    np.testing.assert_array_equal(head.decision_function(X), [0., 0.])


def test_zero_sample_does_not_invalidate_sparse_moments():
    X = sparse.csr_matrix([[-1.], [1.], [1.e200]])
    head = _TrackedLinearSVC(dual=False, C=.5).fit(X, [0, 1, 1], sample_weight=[1., 1., 0.])
    assert head.svm_diagnostics_["status"] == "native"
    np.testing.assert_allclose(head.coef_, [[2./3.]], atol=1e-12)


@pytest.mark.parametrize("dual", [False, "auto"])
@pytest.mark.parametrize("inactive", [True, False])
@pytest.mark.parametrize("tol", [1.e-5, 2.])
def test_resolved_zero_and_inactive_rows(monkeypatch, dual, inactive, tol):
    # Reproduce the premature state even with future versions of liblinear.
    fit = LinearSVC.fit
    if inactive:
        X, y, C = [[1.e6], [1.e6], [3.], [1.]], [1, 1, 1, 0], 1.
        w, b = 1.e-6 + 1.e-12, 1.e-12
        exact = np.array([20., -32.])/41.
    else:
        X, y, C = [[0.], [2.e-6]], [1, 0], .5
        w, b = -2.e-6/(1. + 4.e-12), 0.
        exact = np.array([-6.e-6, 4.e-12])/(3.+8.e-12)

    def stop(head, *args, **kwargs):
        fit(head, *args, **kwargs)
        head.coef_[0, 0], head.intercept_[0] = w, b
        return head

    monkeypatch.setattr(LinearSVC, "fit", stop)
    with pytest.warns(ConvergenceWarning):
        native = _TrackedLinearSVC(dual=dual, C=C, tol=tol, svm_policy="direct").fit(X, y)
    assert native.svm_diagnostics_["triggers"] == (["descent"] if inactive else ["sensitivity"])
    assert native.intercept_[0] == b and native.coef_[0, 0] == w
    model = _TrackedLinearSVC(dual=dual, C=C, tol=tol).fit(X, y)
    assert model.svm_diagnostics_["status"] == "recovered"
    np.testing.assert_allclose([model.coef_[0, 0], model.intercept_[0]], exact, atol=1e-15, rtol=1e-13)
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("bad_slope", [True, False])
def test_decline_improving_but_inaccurate_small_correction(monkeypatch, bad_slope):
    if bad_slope:
        d = 1.e-10
        X = np.tile([[1.], [1.+d]], (12, 1))
        original = [d, -3*d]
        injected = [-d, (6/7)*(1+d/2)*d]
    else:
        X = np.tile([[1.e-6], [3.e-6]], (12, 1))
        w = 6.e-6/(1.+30.e-12)
        original = [w, 0.]
        injected = [w, -1.e-6*w + 1.e-15]
    y = np.tile([0, 1], 12)
    head = LinearSVC(dual=False, C=.125, tol=1.e-5).fit(X, y)
    head.coef_[0, 0], head.intercept_[0] = original

    def incorrect(*args):
        args[-1]["steps"] = 1
        return np.array(injected)

    monkeypatch.setattr(quality, "_refine", incorrect)
    with pytest.warns(ConvergenceWarning, match="sensitive"):
        quality.check_svm(head, X, y, policy="recover")
    assert head.svm_diagnostics_["repair"]["outcome"] == "unverified"
    np.testing.assert_array_equal([head.coef_[0, 0], head.intercept_[0]], original)


@pytest.mark.parametrize("reason", ["iteration_limit", "no_progress"])
def test_work_exhaustion_without_accepting_partial_step(monkeypatch, reason):
    X = np.array([[-.5], [-1.], [1.], [1.5]])
    y = [0, 0, 1, 1]
    head = LinearSVC(dual=False, C=1.).fit(X, y)
    head.coef_.fill(0.)
    head.intercept_.fill(0.)
    head.max_iter = int(head.n_iter_)+1
    if reason == "no_progress":
        monkeypatch.setattr(quality, "_improves", lambda *args: False)
    with pytest.warns(ConvergenceWarning):
        quality.check_svm(head, X, y, policy="recover")
    info = head.svm_diagnostics_
    assert info["repair"] == dict(method="active_set_svd", steps=1, outcome=reason)
    assert info["status"] == "unqualified" and info["source"] == "liblinear"
    assert not head.coef_.any() and not head.intercept_.any()


def test_missing_sample_group_is_unverifiable():
    head = _TrackedLinearSVC(dual=False)
    with pytest.warns(ConvergenceWarning, match="could not be verified"):
        head.fit([[1.], [2.], [3.]], [0, 0, 1], sample_weight=[1., 1., 0.])
    assert head.svm_diagnostics_["triggers"] == ["unverifiable"]
    assert not head.converged_ and head.svm_diagnostics_["repair"] is None


def test_weighted_active_set_crosses_hinges(premature):
    X = np.array([[-4.], [-.4], [.3], [3.5]])
    signs = np.array([-1, -1, 1, 1])
    weights = np.array([.5, 2., 1., 1.5])
    head = _TrackedLinearSVC(dual=False, intercept_scaling=2., C=1.)
    head.fit(X, signs, sample_weight=weights)
    D = np.column_stack((X, np.full(4, 2.)))
    middle = D[1:3]
    B = 2*middle.T*weights[1:3]
    expected = np.linalg.solve(np.eye(2)+B@middle, B@signs[1:3])
    assert (signs*(D@expected) < 1.).tolist() == [False, True, True, False]
    assert head.svm_diagnostics_["repair"]["steps"] >= 2
    np.testing.assert_allclose(head.decision_function(X), D@expected, atol=1.e-13)


def test_nonfinite_native_coefficients_cannot_be_published():
    X, y = [[0.], [1.]], [0, 1]
    head = LinearSVC(dual=False).fit(X, y)
    head.coef_.fill(np.nan)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        quality.check_svm(head, X, y, policy="recover")
