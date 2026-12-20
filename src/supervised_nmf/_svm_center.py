"""Bounded one-feature witnesses for collapsed binary primal SVM scores."""

import numpy as np
from scipy import sparse

from ._svm_tall import admit_centered


_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny
_MAX_ELEMENTS = 1_000_000
_MAX_RAYS = 16


def _columns(X, y, alpha):
    """Find varying columns at large signed offsets, including in a CSR design."""
    n, p = X.shape
    if sparse.issparse(X):
        # A same-sign column cannot contain an implicit zero. Keep its
        # original entries in row order, without materializing missing ones.
        X = X.tocsc()
        counts = np.diff(X.indptr)
        nonempty = np.flatnonzero(counts)
        full = counts[nonempty] == n
        if not np.any(full):
            return
        starts = X.indptr[nonempty]
        low = np.minimum.reduceat(X.data, starts)[full]
        high = np.maximum.reduceat(X.data, starts)[full]
        starts = starts[full]
    else:
        low, high = X.min(axis=0), X.max(axis=0)
        starts = None
    # A small relative span only selects proposals and cannot establish
    # descent. Rank longer lists by range-normalized weighted covariance.
    span = (high-low)/np.maximum(abs(low), abs(high))
    usable = np.flatnonzero((span > 0.) & (span <= .5))
    if len(usable) > _MAX_RAYS:
        signed = alpha*(y-np.dot(alpha, y))
        rank = np.empty(len(usable))
        block = max(1, 65536//n)
        rows = np.arange(n) if starts is not None else None
        for i in range(0, len(usable), block):
            js = usable[i:i+block]
            # Gather only stored entries from complete sparse columns.
            values = X[:, js].T if starts is None else X.data[starts[js, None]+rows]
            values -= low[js, None]
            values /= high[js, None]-low[js, None]
            rank[i:i+len(js)] = abs(values @ signed)
        usable = usable[np.argpartition(-rank, _MAX_RAYS-1)[:_MAX_RAYS]]
    for j in usable:
        x = X.data[starts[j]:starts[j]+n] if sparse.issparse(X) else X[:, j]
        yield x, low[j], high[j]


def _witness(x, low, high, y, alpha, f, bias):
    # The midpoint is only a proposal. Include rounding through the
    # synthetic coefficient before optimizing on the centered column.
    offset = (low + .5*(high-low))/bias
    center = offset*bias
    scale = max(abs(low-center), abs(high-center))
    if not (0. < scale < np.inf):
        return 0.
    v = (x-center)/scale
    curvature = np.dot(alpha, v*v) + (f/scale)**2 + (f*(center/scale)/bias)**2
    slope = (np.dot(alpha*y, v)/curvature)/scale
    if not np.isfinite(slope) or not slope:
        return 0.

    # Round to the nearest signed power of two. Multiplication by it is
    # exact in the normal range, so the cancellation in the subsequent
    # addition is harmless even for a one-ulp separation. Evaluate the
    # actual binary64 pair, never the surrogate centered margins.
    m, e = np.frexp(slope)
    w = np.ldexp(np.copysign(1., m), e-int(abs(m) < .75))
    b = (-w*offset)*bias
    linear = x*w
    if not np.isfinite(b) or not np.isfinite(linear).all() or np.min(abs(linear)) < _TINY:
        return 0.
    margin = np.minimum(1., y*(linear+b))
    # 1 - [1-m]_+^2 = min(1,m) * (2-min(1,m)). This also counts
    # observations that have left the hinge and avoids subtracting
    # almost equal objectives. Penalize the stored intercept in raw units.
    terms = alpha*margin*(2.-margin)
    penalty = (f*w)**2 + (f*(b/bias))**2
    # Allow for normalization of the weights and penalty, both sums
    # (even with sequential reduction), and the row arithmetic. Bound
    # absolute errors by the unsigned terms, including on balanced ties.
    n = len(y)
    error = (8*n+64)*_EPS*(np.sum(abs(terms)) + penalty) + (n+2)*_TINY
    return np.sum(terms) - penalty - error


def _current_gain_bound(X, alpha, bias, params):
    # [1-m]_+² >= 1 - 2m and the penalty is nonnegative. Thus the
    # current gain over zero cannot exceed twice the weighted RMS score.
    # Include cancellation error from the original uncentered products,
    # intercept round-trip, and reductions. A loose bound loses evidence.
    if not np.any(params):
        return 0.
    n, p = X.shape
    w, b = params[:-1], bias*params[-1]
    root = np.sqrt(alpha)
    scores = np.asarray(X @ w).ravel() + b
    magnitude = np.asarray(abs(X) @ abs(w)).ravel() + abs(b)
    rms = np.linalg.norm(root*scores)
    uncertainty = 8.*(p+8)*_EPS*np.linalg.norm(root*magnitude)
    return 2.*(1.+8.*(n+p+16)*_EPS)*(rms+uncertainty) + np.sqrt(_TINY)


def centered_descent(X, y, alpha, f, bias, params, threshold, *, tall=None):
    """Return a witnessed lower bound on sqrt((F(current)-F(trial))/F(0)).

    Only used at collapsed scores with a fitted intercept. As in the main
    diagnostic, rows have positive normalized weights and labels ±1.
    The size gate precedes sparse conversion and column reductions. Both
    screening and the combined row visits of all rays are O(n*p).
    Return None if a required verification cannot fit the work budget.
    """
    n, p = X.shape
    if not bias or n < 2 or n*(p+1) > _MAX_ELEMENTS:
        return 0.
    if sparse.issparse(X) and (X.nnz > n*p or not X.has_canonical_format):
        return 0.
    if np.any(alpha < _TINY):
        return 0.
    if tall is not None and not admit_centered(tall, n, p+1):
        return None
    # A range failure on an optional proposal supplies no evidence.
    with np.errstate(all="ignore"):
        current = None
        for x, low, high in _columns(X, y, alpha):
            gain = _witness(x, low, high, y, alpha, f, bias)
            if not threshold**2 < gain < np.inf:
                continue
            if current is None:
                current = _current_gain_bound(X, alpha, bias, params)
            if gain-current > threshold**2:
                return float(np.sqrt(gain-current))
    return 0.
