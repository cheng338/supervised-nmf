"""Evidence for centered descent at silently collapsed SVM scores."""

from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from supervised_nmf import _svm_quality as quality
from supervised_nmf._svm_center import centered_descent
from supervised_nmf.evaluation import _TrackedLinearSVC


_FLOOR = 2.**-13
_A = 2.**52
_Y = np.array([-1., -1., 1., 1.])
_ALPHA = np.full(4, .25)
_F = np.sqrt(.5)/_A


@pytest.fixture(scope="module", autouse=True)
def serial():
    with threadpool_limits(1):
        yield


@pytest.mark.parametrize("exponent", [40, 48, 52])
@pytest.mark.parametrize("levels", [0, 1, 2])
@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("tol", [1.e-5, 1.e-7])
@pytest.mark.parametrize("policy", ["direct", "recover"])
def test_native_spacing_witness_and_exact_ties(exponent, levels, layout, tol, policy):
    a = 2.**exponent
    X = layout([[a], [a], [a+levels], [a+levels]])
    head = _TrackedLinearSVC(C=a*a/4., dual=False, random_state=42, max_iter=20000,
                             tol=tol, svm_policy=policy)
    if levels:
        with pytest.warns(ConvergenceWarning, match="descent"):
            head.fit(X, _Y)
    else:
        head.fit(X, _Y)
    info = head.svm_diagnostics_
    assert info["source"] == "liblinear"
    assert info["status"] == ("unqualified" if levels else "native")
    assert info["triggers"] == (["descent"] if levels else [])
    if levels and policy == "recover":
        assert info["repair"]["outcome"] == "ill_conditioned"
    else:
        assert info["repair"] is None
    assert not np.any(head.coef_) and not np.any(head.intercept_)
    np.testing.assert_array_equal(head.predict(X), np.full(4, -1.))


@pytest.mark.parametrize("levels,w,center", [(1, .5, _A), (9, .25, _A+4.)])
def test_bound_against_exact_stored_pair_including_hinge_crossing(levels, w, center):
    X = np.array([_A, _A, _A+levels, _A+levels])[:, None]
    bound = centered_descent(X, _Y, _ALPHA, _F, 1., np.zeros(2), _FLOOR)
    a, w, b = map(Fraction, (_A, w, -w*center))
    loss = (max(0, 1+a*w+b)**2 + max(0, 1-(a+levels)*w-b)**2)/2
    exact = 1 - loss - (w*w+b*b)/(2*a*a)
    assert 0 < exact - Fraction(bound)**2 < Fraction(1, 10**12)


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("bias", [.4, 3.])
def test_weighted_mirrored_offsets_and_zero_weight_exclusion(sign, bias):
    # The class masses agree only after applying both sets of weights.
    X = sparse.csr_matrix(sign*np.array([_A, _A, _A+1., _A+1., 0.])[:, None])
    y = np.array([2, 2, 7, 7, 2])
    head = LinearSVC(C=_A*_A/4., dual=False, class_weight={2: .5, 7: 2.},
                     intercept_scaling=bias)
    head.classes_, head.n_iter_ = np.array([2, 7]), 0
    head.coef_, head.intercept_ = np.zeros((1, 1)), np.zeros(1)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, y, policy="direct",
                          sample_weight=np.array([1., 3., .75, .25, 0.]))
    assert head.svm_diagnostics_["triggers"] == ["descent"]
    assert not np.any(head.coef_) and not np.any(head.intercept_)


def test_materiality_includes_intercept_penalty_and_verification_threshold():
    X = np.array([_A, _A, _A+1., _A+1.])[:, None]
    args = X, _Y, _ALPHA, _F, 2.**-16, np.zeros(2)
    assert centered_descent(*args, _FLOOR) == 0.
    assert 1.e-9 < centered_descent(*args, 1.e-9) < _FLOOR
    assert centered_descent(X, _Y, _ALPHA, _F, 0., np.zeros(1), _FLOOR) == 0.
    assert centered_descent(X, _Y, _ALPHA, _F, 1., np.array([1., 0.]), _FLOOR) == 0.


def test_sparse_complete_column_among_partial_and_empty_columns(monkeypatch):
    X = sparse.csr_array(([_A, _A, _A+1., _A+1., 1., 2.],
                          ([0, 1, 2, 3, 1, 3], [1000]*4 + [0, 2000])), shape=(4, 2048))
    monkeypatch.setattr(type(X), "toarray", lambda *a: pytest.fail("densified"))
    for y in (_Y, -_Y):
        assert centered_descent(X, y, _ALPHA, _F, 1., np.zeros(2049), _FLOOR) > .49
    balanced = np.array([-1., 1., -1., 1.])
    assert centered_descent(X, balanced, _ALPHA, _F, 1., np.zeros(2049), _FLOOR) == 0.


def test_size_gate_precedes_sparse_conversion(monkeypatch):
    X = sparse.csr_matrix((4, 250000))
    monkeypatch.setattr(type(X), "tocsc", lambda *a: pytest.fail("converted oversized design"))
    assert centered_descent(X, _Y, _ALPHA, _F, 1., np.zeros(250001), _FLOOR) == 0.


def _stopped(width, intercept=0.):
    head = LinearSVC(C=_A*_A/4., dual=False, tol=1.e-5)
    head.classes_, head.n_iter_ = np.array([-1., 1.]), 0
    head.coef_, head.intercept_ = np.zeros((1, width)), np.array([intercept])
    return head


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("policy", ["direct", "recover"])
def test_tiny_nonzero_intercept_does_not_mask_spacing_or_pass_verification(layout, policy):
    X = layout([[_A], [_A], [_A+1.], [_A+1.]])
    tiny = 2.**-60
    head = _stopped(1, tiny)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, _Y, policy=policy)
    assert head.svm_diagnostics_["status"] == "unqualified"
    assert not head.coef_.any() and head.intercept_[0] == tiny
    # This candidate improves a much worse intercept but still leaves
    # approximately one quarter of F(0) available on a single feature.
    original, candidate = np.array([0., -1.]), np.array([0., tiny])
    assert not quality._verified(X, _Y, _ALPHA, _F, 1., original, candidate,
                                 1.e-5, 1., -np.ones(4), ["descent"])
    assert centered_descent(X, _Y, _ALPHA, _F, 2.**-16, candidate, _FLOOR) == 0.
    tie = _stopped(1, tiny)
    quality.check_svm(tie, layout([[_A]]*4), _Y, policy=policy)
    assert tie.svm_diagnostics_["status"] == "native"


@pytest.mark.parametrize("layout", [np.asarray, sparse.csr_matrix])
@pytest.mark.parametrize("sign,index", [(1., 0), (-1., 8), (1., 16)])
@pytest.mark.parametrize("policy", ["direct", "recover"])
def test_more_narrow_decoys_than_available_rays(layout, sign, index, policy):
    data = np.tile(sign*np.array([_A, _A+1., _A, _A+1.])[:, None], (1, 17))
    tie = _stopped(17)
    quality.check_svm(tie, layout(data), _Y, policy=policy)
    assert tie.svm_diagnostics_["status"] == "native"
    data[:, index] = sign*np.array([_A, _A, _A+2., _A+2.])
    X = layout(data)
    saved = X.copy()
    head = _stopped(17)
    with pytest.warns(ConvergenceWarning, match="descent"):
        quality.check_svm(head, X, _Y, policy=policy)
    assert head.svm_diagnostics_["status"] == "unqualified"
    assert not head.coef_.any() and not head.intercept_.any()
    if sparse.issparse(X):
        assert (X != saved).nnz == 0
    else:
        np.testing.assert_array_equal(X, saved)


def test_large_current_score_uncertainty_cannot_prove_descent():
    X = np.tile(np.array([_A, _A, _A+1., _A+1.])[:, None], (1, 2))
    params = np.array([1., -1., 0.])
    assert centered_descent(X, _Y, _ALPHA, _F, 1., params, _FLOOR) == 0.
