"""Training-only checks and bounded refinement of binary primal LinearSVC fits."""

from math import fsum
import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import lstsq
from scipy.sparse.linalg import LinearOperator, lsqr
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_array

from ._svm_center import centered_descent
from ._svm_tall import _BACKTRACKS, admit_backtrack, admit_round, tall_design, tall_trial
from ._svm_wide import (_MAX_COLUMNS, _MAX_ELEMENTS, _MAX_STEPS, _MAX_WORK,
                        new_trial, stable_wide, wide_eligible, wide_proposal)

_EPS = np.finfo(np.float64).eps
_RESIDUAL_LIMIT = 1.e-9


def qualification_warning(issues, *, legacy=False):
    reasons = {"descent": "material training descent remains",
               "sensitivity": ("training decisions are sensitive to remaining intercept error" if legacy else
                               "training decisions are sensitive to remaining coefficient error"),
               "unverifiable": "numerical quality could not be verified"}
    return ("Linear SVM fit not qualified: " + ", ".join(reasons[t] for t in issues)
            + ". Check feature units and solver tolerance before relying on predictions.")


def _finite(*arrays):
    if not all(np.isfinite(x).all() for x in arrays):
        raise FloatingPointError("nonfinite arithmetic in the SVM check")


def _weights(head, y, sample_weight):
    # Match the label ordering and balanced-weight computation of _fit_liblinear.
    y = np.asarray(y).reshape(-1)
    pos = y == head.classes_[1]
    if sample_weight is None and head.class_weight is None:
        # With both classes already validated by the fitted binary head,
        # the effective loss weight is exactly C for every observation.
        return np.where(pos, 1., -1.), np.full(y.shape, float(head.C))
    samples = None
    if sample_weight is not None:
        samples = np.broadcast_to(np.asarray(sample_weight, dtype=float), y.shape)
        if np.any(samples < 0):
            raise FloatingPointError("negative SVM sample weight")
        # Liblinear drops zero sample weights before grouping labels. Once
        # only one group remains its sign may differ from binary encoding.
        if not (np.any((samples > 0) & pos) and np.any((samples > 0) & ~pos)):
            raise FloatingPointError("missing weighted SVM class")
    weights = compute_class_weight(head.class_weight, classes=head.classes_, y=y,
                                   sample_weight=samples)
    if np.any(weights < 0):
        raise FloatingPointError("negative SVM class weight")
    original = np.where(pos, weights[1], weights[0])
    q = float(head.C) * original
    positive = original > 0
    if samples is not None:
        q *= samples
        positive &= samples > 0
    if np.any(positive & (q == 0)):
        raise FloatingPointError("underflow in effective SVM weight")
    _finite(q)
    return np.where(pos, 1., -1.), q


def _column_rms(X, alpha):
    # Work with the scaled derivative and RMS column norm, without forming
    # the Gram matrix. Keep sparse inputs sparse even for wide baselines.
    if sparse.issparse(X):
        moment = np.asarray(X.multiply(X).T @ alpha).ravel()
    else:
        moment = np.einsum("ij,i,ij->j", X, alpha, X)
    _finite(moment)
    return np.sqrt(moment)


def _small_gap(X, y, alpha, f, bias, params, slack, scale, gradient, threshold):
    """Use a feasible dual point to bound the remaining loss at a native fit.

    An approximate active-set step only proposes nonnegative multipliers.
    The gap is checked independently on the original columns and penalty.
    Skip this shortcut for sparse, wide or very large designs.
    """
    n, p = len(y), len(params)
    if p > 12 or n*p > _MAX_ELEMENTS or sparse.issparse(X):
        return False
    active = slack > 0.
    A = X[active]
    if bias:
        A = np.column_stack((A, np.full(len(A), bias)))
    weights = alpha[active]
    try:
        # Column scaling includes the synthetic feature. The small normal
        # matrix need only provide a proposal, never a fitted coefficient.
        B = (A/scale)*np.sqrt(weights)[:, None]
        gram = B.T @ B
        gram.flat[::p+1] += (f/scale)**2
        step = np.linalg.solve(gram, gradient/scale)/scale
        labels, residual = y[active], slack[active]
        dual = np.maximum(0., residual + labels*(A @ step))
        h = A.T @ (weights*labels*dual)
        # Completing the square bounds (F-F*)/F(0) by the squared
        # stationarity residual and the weighted squared slack mismatch.
        # The dual is zero on discarded rows. Allow for near-hinge rounding
        # and errors in the signed sums, including any cancellation in h.
        magnitude = np.linalg.norm(np.sqrt(weights)*dual)
        rounding = 8.*(n+p+16)*_EPS
        margin_error = 8.*(p+8)*_EPS*(1. + np.dot(scale, np.abs(params)))
        eq = np.linalg.norm(f*params - h/f)
        eq += rounding*(np.linalg.norm(f*params) + np.linalg.norm(scale)*magnitude/f)
        loss = np.linalg.norm(np.sqrt(weights)*(residual-dual)) + margin_error
        gap = eq*eq + loss*loss + 2.*margin_error*magnitude
        return gap*(1. + rounding) < threshold*threshold
    except (ArithmeticError, np.linalg.LinAlgError):
        return False


def _hinge_step(margin, change, weights, slope, quadratic, *, included=None):
    """Minimize a one-sided quadratic model along a proposed descent ray.

    Keep active losses quadratic after they leave the hinge. For inactive
    rows charge only the portion of the step past their entering breakpoint.
    Starting at the active-only minimizer, each update can only shorten the
    step as rows leave the entering set. Callers check the result separately.
    """
    approach = ((margin >= 1.) if included is None else ~included) & (change < 0.)
    if slope <= 0. or quadratic <= 0. or not np.any(approach):
        return 0.
    rate = -change[approach]
    gap = margin[approach] - 1.
    mass = weights[approach]*rate
    step = slope/quadratic
    for _ in range(8):
        entering = step*rate > gap
        if not np.any(entering):
            break
        w = mass[entering]
        trial = (slope + np.dot(w, gap[entering]))/(quadratic + np.dot(w, rate[entering]))
        if trial >= step:
            break
        step = trial
    return step


def _joint_descent(X, y, alpha, f, bias, params, scores, slack, scale, threshold):
    """Look for a joint descent direction without forming the normal matrix.

    B stacks sqrt(alpha) * D on the active rows and f I, including bias.
    Check the resulting ray separately against every training row.
    Scale both blocks together. LSQR only proposes a direction. Neither its
    residual nor its stopping flag is evidence of a usable improvement.
    """
    n, p = len(y), len(params)
    root = np.sqrt(alpha)
    weighted = root*y*slack
    penalty = f*params
    active = slack > 0.
    basis = scale
    if not np.all(active):
        # An extreme inactive row can mask a direction that moves it
        # farther from the hinge. Only the proposal can omit such rows.
        use = alpha*active
        basis = np.hypot(f, _column_rms(X, use))
        if bias:
            basis = np.append(basis, np.hypot(f, bias*np.sqrt(use.sum())))
    active_root = root*active
    XT = X.T

    def project(d):
        values = np.asarray(X @ d[:X.shape[1]]).ravel()
        if bias:
            values += bias*d[-1]
        return values

    def forward(z):
        d = z/basis
        return np.concatenate((active_root*project(d), f*d))

    def adjoint(v):
        t = active_root*v[:n]
        g = np.asarray(XT @ t).ravel()
        if bias:
            g = np.append(g, bias*t.sum())
        return (g + f*v[n:])/basis

    op = LinearOperator((n+p, p), matvec=forward, rmatvec=adjoint, dtype=float)
    rhs = np.concatenate((weighted, -penalty))
    z = lsqr(op, rhs, atol=0., btol=0., iter_lim=min(2*p+2, 12))[0]
    d = z/basis
    _finite(d)
    peak = np.max(np.abs(d))
    if not peak:
        return 0.
    d /= peak
    v = project(d)
    fd = f*d
    slope = np.dot(weighted, root*v) - np.dot(penalty, fd)
    if slope < 0.:
        slope, v = -slope, -v
    # On this oriented ray include all active rows and every inactive
    # row that could ever cross the hinge, irrespective of step length.
    keep = active | (y*v < 0.)
    norm = np.hypot(np.linalg.norm(root[keep]*v[keep]), np.linalg.norm(fd))
    _finite(slope, norm)
    if slope <= threshold*norm and np.all(active):
        return 0.
    # The signed slope can be a small difference between large terms.
    # Estimate RMS dot-product errors using the sum of the column norms
    # times coefficient magnitudes, including the synthetic feature.
    rounding = (p+8)*_EPS
    err_v = rounding*np.dot(scale, np.abs(d))
    err_r = rounding*(1. + np.dot(scale, np.abs(params)))
    size = np.hypot(np.linalg.norm(weighted), np.linalg.norm(penalty))
    error = err_v*(size+err_r) + norm*(err_r+(n+p+8)*_EPS*size)
    _finite(error, err_v)
    bound = (slope-error)/(norm+err_v)
    if bound > threshold:
        return bound
    # The whole-ray bound can be loose when a large row will only
    # enter after a useful step. Test a finite displacement, including
    # the actual loss on every initially inactive row.
    if np.all(active):
        return 0.
    active_norm = np.hypot(np.linalg.norm(active_root*v), np.linalg.norm(fd))
    if slope <= threshold*active_norm:
        return 0.
    margin, change = y*scores, y*v
    step = _hinge_step(margin, change, alpha, slope, active_norm**2)
    if not step:
        return 0.
    # Inactive observations have zero derivative. A large outlier
    # should affect only the bound on its possible entry loss.
    entering = np.maximum(0., (1. - margin[~active]) - step*change[~active])
    loss = np.linalg.norm(root[~active]*entering) + err_r + step*err_v
    err_v = rounding*np.dot(basis, np.abs(d))
    err_r = rounding*(1. + np.dot(basis, np.abs(params)))
    error = err_v*(size+err_r) + active_norm*(err_r+(n+p+8)*_EPS*size)
    decrease = 2.*step*(slope-error) - (step*(active_norm+err_v))**2 - loss**2
    _finite(decrease)
    return np.sqrt(decrease) if decrease > threshold**2 else 0.


def _intercept_sensitive(X, y, alpha, f, bias, w, intercept, linear, scores, active, score_scale, tol):
    """Look for a resolved decision change from optimizing the intercept."""
    if not active.any():
        return False
    # Do not charge a large inactive outlier for local curvature or
    # include it in the scale of scores near a decision boundary.
    weights = alpha[active]
    local = np.hypot(f, bias*np.sqrt(weights.sum()))
    # Subtracting rounded unit slacks can erase a small shift.
    mass = fsum(weights*y[active])
    average = fsum(weights*linear[active])
    optimum = (bias/local)**2 * (mass-average)
    floor = 64.*_EPS*(1. + abs(intercept) + abs(optimum) + score_scale)
    if abs(optimum-intercept) <= max(tol*score_scale, floor):
        return False
    adjusted = linear+optimum
    if not np.array_equal((y*adjusted < 1.) & (alpha > 0.), active):
        # A change of active set invalidates the quadratic minimizer.
        # Use a shorter step based on the global curvature bound instead.
        optimum = intercept + (local/np.hypot(f, bias))**2*(optimum-intercept)
        if abs(optimum-intercept) <= max(tol*score_scale, floor):
            return False
        adjusted = linear+optimum
    magnitudes = np.asarray(abs(X) @ np.abs(w)).ravel()
    uncertainty = floor + (X.shape[1]+2)*_EPS*magnitudes
    _finite(uncertainty, adjusted)
    return bool(np.any(active & ((scores > 0) != (adjusted > 0))
                       & (np.abs(adjusted) > uncertainty)
                       & ((np.abs(scores) > uncertainty) | (scores == 0.))))


def _slope_sensitive(X, y, alpha, f, bias, params, scores, slack, scale, direction, v, curvature, tol):
    """Test one improving step for a sign change in a collapsed score range."""
    # Recompute the directional derivative by rows. Sequential sparse
    # accumulation can turn balanced ties into an apparent nonzero slope.
    slope = fsum(alpha*y*slack*v) - fsum((f*params)*(f*direction))
    sizes = np.append(scale, np.hypot(f, bias)) if bias else scale
    rounding = (len(params)+8)*_EPS
    slope -= rounding*(np.dot(sizes, np.abs(direction))*np.linalg.norm(np.sqrt(alpha)*slack)
                       + curvature*(1. + np.dot(sizes, np.abs(params))))
    if slope <= 0.:
        return False
    step = (slope/curvature)/curvature
    shifted = scores + step*v
    intercept = bias*params[-1] if bias else 0.
    new_intercept = intercept + (step*bias*direction[-1] if bias else 0.)
    if bias and np.all(slack > 0.):
        # Both classes can move to the same side of zero. Minimize in
        # the intercept again if the all-active quadratic remains valid.
        trial_linear = scores - intercept + step*(v-bias*direction[-1])
        optimum = (bias/np.hypot(f, bias))**2 * (fsum(alpha*y) - fsum(alpha*trial_linear))
        if np.all(y*(trial_linear+optimum) < 1.):
            shifted = trial_linear+optimum
            new_intercept = optimum
    p = X.shape[1]
    size = np.abs(params[:p]) + step*np.abs(direction[:p])
    error = (p+8)*_EPS*np.asarray(abs(X) @ size).ravel()
    error += 64.*_EPS*(1. + abs(intercept) + abs(new_intercept))
    _finite(error, shifted)
    return bool(np.any((slack > 0.) & (alpha > 0.) & ((scores > 0) != (shifted > 0))
                       & (np.abs(shifted) > error)
                       & ((scores == 0.) | (np.abs(scores) > error))
                       & (np.abs(shifted-scores) > tol)))


def _checked_scores(X, w, intercept, linear, rms, alpha, verifying):
    """Resolve severe cancellation in a bounded number of raw products.

    Ordinary dot products suffice unless their weighted RMS uncertainty
    can affect the check. Re-evaluate only ambiguous rows as exact sums
    of binary fractions. Never qualify a correction whose stored model
    loses a material part of its score in ordinary prediction arithmetic.
    """
    scores = linear + intercept
    rounding = (len(w)+8)*_EPS
    floor = np.sqrt(_EPS)
    # RMS_j >= sqrt(alpha_i)*abs(X_ij) for every retained row. Keep
    # tiny positive weights in this test even if they contribute very
    # little to the loss. Allow for underflow in column second moments.
    magnitude = np.abs(w)
    size_bound = np.dot(rms, magnitude) + abs(intercept)
    size_bound += np.sqrt(np.finfo(float).tiny)*magnitude.sum()
    if 2.*rounding*size_bound <= floor*np.sqrt(alpha.min()):
        return scores
    if not intercept and np.count_nonzero(w) <= 1:
        return scores
    # Check for actual cancellation before applying the exact-work
    # budget. Padding with irrelevant columns must not veto a clean fit.
    batch = max(1, _MAX_ELEMENTS//len(w))
    ambiguous = []
    for start in range(0, len(scores), batch):
        section = slice(start, start+batch)
        values = X if batch >= len(scores) else X[section]
        size = np.asarray(abs(values) @ magnitude).ravel() + abs(intercept)
        rows = np.flatnonzero(rounding*size > floor*(1. + np.abs(scores[section])))
        if (len(ambiguous)+len(rows))*len(w) > _MAX_ELEMENTS:
            raise FloatingPointError("Unresolved SVM score cancellation above the size limit.")
        ambiguous.extend(rows+start)
    if not len(ambiguous):
        return scores
    from fractions import Fraction

    result = scores.copy()
    weights = [Fraction(float(x)) for x in w]
    offset = Fraction(float(intercept))
    csr = sparse.issparse(X)
    for i in ambiguous:
        if csr:
            start, stop = X.indptr[i:i+2]
            entries = zip(X.indices[start:stop], X.data[start:stop])
        else:
            entries = enumerate(X[i])
        exact = sum((Fraction(float(x))*weights[j] for j, x in entries if x), offset)
        result[i] = float(exact)
        # The local intercept solution needs the very same corrected
        # linear terms, or a lost low bit can shift a genuine zero tie.
        linear[i] = float(exact-offset)
        if ((verifying or (scores[i] > 0.) != (result[i] > 0.))
                and abs(scores[i]-result[i]) > floor*(1. + abs(result[i]))):
            raise FloatingPointError("The stored SVM loses score precision.")
    return result


def _assess(X, y, alpha, f, bias, params, tol, *, verification=None, wide_probe=None, tall=None):
    """Return one-sided descent and decision-sensitivity evidence.

    Divide the objective by 2 S where S=sum(q), alpha=q/S and f²=1/(2S).
    For augmented column j the raw gradient g_j and global curvature bound
    L_j give a guaranteed decrease g_j²/(2 L_j) along that coordinate.
    rho² is the largest such bound divided by the loss S at the zero fit.
    """
    w = params[:X.shape[1]]
    linear = np.asarray(X @ w).ravel()
    intercept = bias * params[-1] if bias else 0.
    rms = _column_rms(X, alpha)
    scores = _checked_scores(X, w, intercept, linear, rms, alpha, verification is not None)
    slack = np.maximum(0., 1. - y*scores)
    signed = alpha*y*slack
    _finite(linear, scores, signed)
    derivative = np.asarray(X.T @ signed).ravel()
    _finite(derivative)
    grad = (f*w)*f - derivative
    scale = np.hypot(f, rms)
    rho = float(np.max(np.abs(grad) / scale))
    active = (slack > 0.) & (alpha > 0.)
    score_scale = float(np.max(np.abs(scores), where=active, initial=0.))
    unstable = False
    if bias:
        denom = np.hypot(f, bias)
        g = (f*params[-1])*(f/denom) - (bias/denom)*signed.sum()
        rho = max(rho, abs(float(g)))
        unstable = _intercept_sensitive(X, y, alpha, f, bias, w, intercept, linear,
                                        scores, active, score_scale, tol)
    # Very large *inactive* rows can conceal useful steps. On the ray
    # along -grad, inactive rows moving away from the hinge never contribute
    # curvature. Bound the directional second derivative on that entire ray.
    threshold = max(tol, np.sqrt(64.*_EPS))
    if rho <= threshold:
        direction = -grad
        if bias:
            direction = np.r_[direction, -g*denom]
        peak = np.max(np.abs(direction))
        if peak:
            # Strong convexity gives an upper bound on the attainable
            # decrease, relative to F(0), of ||gradient||² / f².
            gradient_norm = np.linalg.norm(direction)
            direction /= peak
            v = np.asarray(X @ direction[:X.shape[1]]).ravel()
            if bias:
                v += bias*direction[-1]
            keep = (slack > 0.) | (y*v < 0.)
            curvature = np.hypot(f*np.linalg.norm(direction),
                                  np.linalg.norm(np.sqrt(alpha[keep])*v[keep]))
            _finite(v, curvature)
            ray = float(peak * np.dot(direction, direction) / curvature)
            if ray > threshold:
                # Summing each column separately can create a spurious
                # gradient on exactly balanced, nearly identical columns.
                # Recheck the projected slope before declaring descent.
                slope = np.dot(signed, v) - np.dot(f*params, f*direction)
                mag = np.linalg.norm(np.sqrt(alpha)*slack)
                rounding = (len(params)+8)*_EPS
                err_v = rounding*np.dot(rms, np.abs(direction[:len(rms)]))
                err_r = rounding*(1. + np.dot(rms, np.abs(w)) + abs(intercept))
                if bias:
                    err_v += rounding*abs(bias*direction[-1])
                uncertainty = err_v*(mag+err_r) + curvature*err_r
                uncertainty += (len(y)+len(params)+8)*_EPS*curvature*(
                    mag + np.linalg.norm(f*params))
                ray = (slope-uncertainty)/(curvature+err_v)
            rho = max(rho, ray)
            if (not unstable and 64.*_EPS < rho <= threshold
                    and score_scale <= np.sqrt(_EPS) and active.any()):
                unstable = _slope_sensitive(X, y, alpha, f, bias, params, scores, slack, scale,
                                            direction, v, curvature, tol*score_scale)
            # A joint probe can accumulate many small residuals. Require
            # a decrease above sqrt(eps) of F(0) for this extra trigger,
            # independently of the number of features. Verification of
            # a proposed correction keeps its stricter residual limit.
            joint_tol = max(threshold, _EPS**.25) if verification is None else verification
            if (rho <= threshold and not unstable and (len(params) > 1 or np.any(slack == 0.))
                    and gradient_norm > f*joint_tol):
                if bias:
                    scale = np.append(scale, denom)
                if verification is not None or not _small_gap(
                        X, y, alpha, f, bias, params, slack, scale, -direction*peak, joint_tol):
                    if verification is not None and len(params) > _MAX_COLUMNS:
                        # For a wide correction, insist that strong convexity
                        # itself rules out a further material decrease.
                        rho = max(rho, gradient_norm/f)
                    else:
                        joint = _joint_descent(X, y, alpha, f, bias, params, scores, slack, scale, joint_tol)
                        rho = max(rho, joint)
                    if wide_probe is not None and rho <= threshold:
                        wide_probe.extend((scale, joint_tol))
    if bias and rho <= threshold and not unstable and score_scale <= np.sqrt(_EPS):
        floor = max(threshold, _EPS**.25) if verification is None else verification
        centered = centered_descent(X, y, alpha, f, bias, params, floor, tall=tall)
        if centered is None:
            return ["work_limit"], rho, scores
        rho = max(rho, centered)
    _finite(rho)
    issues = []
    # A decrease on the scale of roundoff in F(0) is not material.
    if rho > threshold:
        issues.append("descent")
    if unstable:
        issues.append("sensitivity")
    return issues, rho, scores


def _improves(y, alpha, f, original, candidate, old_scores, scores, change):
    """Compare the two quadratics without subtracting almost equal losses."""
    old = np.maximum(0., 1. - y*old_scores)
    new = np.maximum(0., 1. - y*scores)
    # When both hinges are active use the margin increment directly.
    diff = np.where((old > 0.) & (new > 0.), -y*change, new-old)
    # The view yields Python floats without creating a NumPy scalar per row.
    # Keep zeros in order since fsum can recombine partial sums on a zero.
    loss_change = fsum(memoryview(alpha*diff*(new+old)))
    penalty_change = fsum((f*(candidate-original))*(f*(original+candidate)))
    _finite(loss_change, penalty_change)
    return loss_change + penalty_change < 0.


def repair_budget(n, p):
    """SVD steps allowed by the original full-design budget."""
    size = (n+p)*p
    if p > _MAX_COLUMNS or size > _MAX_ELEMENTS:
        return 0
    return min(_MAX_STEPS, _MAX_WORK//(size*p))


def _refinement_scores(X, y, alpha, f, bias, target):
    """Return raw scores if the first solve still misses the residual limit."""
    w = target[:X.shape[1]]
    intercept = bias*target[-1] if bias else 0.
    linear = np.asarray(X @ w).ravel()
    rms = _column_rms(X, alpha)
    scores = _checked_scores(X, w, intercept, linear, rms, alpha, True)
    signed = alpha*y*np.maximum(0., 1. - y*scores)
    grad = (f*w)*f - np.asarray(X.T @ signed).ravel()
    if np.any(np.abs(grad)/np.hypot(f, rms) > _RESIDUAL_LIMIT):
        return scores
    if bias:
        denom = np.hypot(f, bias)
        g = (f*target[-1])*(f/denom) - (bias/denom)*signed.sum()
        if abs(g) > _RESIDUAL_LIMIT:
            return scores
    return None


def _refine(X, y, alpha, f, bias, initial, initial_scores, remaining, report):
    """Solve low-dimensional active quadratics in equilibrated coordinates.

    In each region, minimize the augmented least-squares problem with the
    *original* penalty on every coefficient. Backtrack at hinge crossings.
    The outside check uses the returned raw model, not these working arrays.
    """
    n, p = len(y), len(initial)
    tall = tall_design(n, p)
    if tall:
        report.update(tall_trial(n, p))
        if report["outcome"] == "work_limit":
            return None
        budget = min(_MAX_STEPS, remaining)

        def project(theta):
            values = np.asarray(X @ theta[:X.shape[1]]).ravel()
            if bias:
                values += bias*theta[-1]
            return values
    else:
        budget = repair_budget(n, p)
        if not budget:
            report["outcome"] = "size_limit"
            return None
        budget = min(budget, remaining)
        D = X.toarray() if sparse.issparse(X) else X
        if bias:
            D = np.column_stack((D, np.full(n, bias)))
        project = D.__matmul__
    root = np.sqrt(alpha)
    current = initial
    cached = initial_scores if tall else None
    for step in range(1, budget+1):
        if not tall:
            report["steps"] = step
        scores = project(current) if cached is None else cached
        cached = None
        # Include equality when a short step lands on an entering
        # hinge. Its squared loss and first derivative are both zero.
        active = (y*scores <= 1.) & (alpha > 0.)
        if tall:
            if not admit_round(report, n, p, int(np.count_nonzero(active))):
                return None
            rows = X[active]
            if sparse.issparse(rows):
                rows = rows.toarray()
            if bias:
                rows = np.column_stack((rows, np.full(len(rows), bias)))
        else:
            rows = D[active]
        B = np.vstack((root[active, None]*rows, f*np.eye(p)))
        del rows
        # After a short step, solve for the increment. A direct solve
        # can round away the distance to the newly entered hinge.
        if step == 1:
            rhs = np.r_[root[active]*y[active], np.zeros(p)]
        else:
            rhs = np.r_[root[active]*(y[active]-scores[active]), -f*current]
        # Scale both the design and the penalty rows together.
        peaks = np.max(np.abs(B), axis=0)
        B /= peaks
        norms = np.linalg.norm(B, axis=0)
        B /= norms
        z, _, rank, singular = lstsq(B, rhs, lapack_driver="gelsd", overwrite_a=True)
        if rank != p or singular[-1] <= np.sqrt(_EPS)*singular[0]:
            report["outcome"] = "ill_conditioned"
            return None
        target = (z/norms)/peaks
        if step > 1:
            target += current
        _finite(target)
        target_scores = project(target)
        margin_at_target = y*target_scores
        # The squared hinge and its derivative both vanish at equality.
        # Either quadratic is valid there. Never extend this to a band.
        if np.all((margin_at_target == 1.) | (active == ((margin_at_target < 1.) & (alpha > 0.)))):
            # Large opposing terms can cancel even when every hinge is
            # correct. The scaled columns have unit norm, so ||z||_1
            # bounds the size of their contributions before cancellation.
            if step == 1 and budget > 1 and (p+8)*_EPS*np.abs(z).sum() > _RESIDUAL_LIMIT:
                cached = _refinement_scores(X, y, alpha, f, bias, target)
                if cached is not None:
                    current = target
                    continue
            return target
        # The current active-set solution need not minimize across regions.
        direction = target - current
        projected = project(direction)
        if _improves(y, alpha, f, current, target, scores, target_scores, projected):
            current = target
            if tall:
                cached = target_scores
        else:
            # A previously inactive row can enter before even the smallest
            # backtrack. Move to the crossing if it improves the true loss.
            margin = y*scores
            change = y*projected
            slope = np.dot(alpha*np.maximum(0., 1.-margin), change)
            slope -= np.dot(f*current, f*direction)
            quadratic = np.dot(alpha[active]*change[active], change[active]) + np.dot(f*direction, f*direction)
            amount = min(1., _hinge_step(margin, change, alpha, slope, quadratic))
            if 0. < amount < 1.:
                # Avoid landing just short of an entering hinge when the
                # update cancels a large part of the current coefficient.
                amount = np.nextafter(amount, 1.)
            for back in range(_BACKTRACKS):
                if tall and not admit_backtrack(report, n, p):
                    return None
                fraction = amount if back == 0 else 2.**(-back)
                if not fraction:
                    continue
                trial = current + fraction*direction
                trial_scores = project(trial)
                if _improves(y, alpha, f, current, trial, scores, trial_scores, project(trial-current)):
                    current = trial
                    if tall:
                        cached = trial_scores
                    break
            else:
                report["outcome"] = "no_progress"
                return None
    report["outcome"] = "iteration_limit"
    return None


def _verified(X, y, alpha, f, bias, original, candidate, tol, old_rho, old_scores, triggers, tall=None):
    """Verify stationarity, raw margins and actual improvement before publication."""
    limit = min(_RESIDUAL_LIMIT, max(tol, 256*_EPS))
    # A smaller residual alone can leave a resolved sign error at tiny
    # scores. Require substantial contraction and near-roundoff stationarity.
    if "sensitivity" in triggers:
        limit = min(limit, 64*_EPS, .1*old_rho)
    issues, rho, scores = _assess(X, y, alpha, f, bias, candidate, tol,
                                 verification=min(limit, old_rho), tall=tall)
    if issues or rho > limit or rho >= old_rho:
        return False
    if len(candidate) > _MAX_COLUMNS:
        rms = _column_rms(X, alpha)
        if bias:
            rms = np.append(rms, bias)
        if not stable_wide(X, y, alpha, f, bias, original, old_scores, candidate, scores, rms):
            return False
    delta = candidate - original
    change = np.asarray(X @ delta[:X.shape[1]]).ravel()
    if bias:
        change += bias*delta[-1]
    return _improves(y, alpha, f, original, candidate, old_scores, scores, change)


def _qualify(head, X, y, sample_weight, info):
    # Mirror LinearSVC's validation order. In particular, COO duplicate
    # reduction before dtype conversion matters for Boolean sparse data.
    X = check_array(X, accept_sparse="csr", dtype=np.float64, order="C", accept_large_sparse=False)
    if sparse.issparse(X) and not X.has_canonical_format:
        X = X.copy()
        X.sum_duplicates()
    y, q = _weights(head, y, sample_weight)
    bias = float(head.intercept_scaling) if head.fit_intercept else 0.
    initial = np.asarray(head.coef_[0], dtype=float)
    if bias:
        initial = np.r_[initial, float(head.intercept_[0])/bias]
    S = float(np.sum(q))
    _finite(initial, S, bias)
    if S == 0.:
        return [] if not np.any(initial) else ["unverifiable"]
    if np.any(q == 0.):
        use = q > 0.
        X, y, q = X[use], y[use], q[use]
    alpha = q/S
    if np.any((q > 0.) & (alpha == 0.)):
        return ["unverifiable"]
    f = np.sqrt(.5)/np.sqrt(S)
    # The native tolerance is never changed. Even deliberately loose
    # stopping must not disable evidence of a decrease above 1e-4 F(0)
    # or a resolved decision shift above 1% of training score scale.
    tol = min(float(head.tol), .01)
    wide = wide_eligible(len(y), len(initial))
    probe = [] if wide else None
    issues, rho, scores = _assess(X, y, alpha, f, bias, initial, tol, wide_probe=probe)
    direct = info["policy"] == "direct"
    if (not issues and not probe) or (issues and direct):
        return issues
    shape = [len(y), len(initial)]
    remaining = int(head.max_iter)-info["native_iterations"]
    if wide:
        trial = new_trial(*shape)
        try:
            solved = wide_proposal(X, y, alpha, f, bias, initial, scores, remaining, trial,
                                   probe, issues, direct, _hinge_step, _improves)
        except (ArithmeticError, np.linalg.LinAlgError):
            if issues:
                raise
            return []  # A failed optional search supplies no descent evidence.
        finally:
            if issues and not direct:
                info.update(triggers=issues, repair_shape=shape, repair=trial)
        if not issues or direct:
            return issues
    else:
        trial = dict(method="active_set_svd", steps=0, outcome="unverified")
        info.update(triggers=issues, repair_shape=shape, repair=trial)
        solved = _refine(X, y, alpha, f, bias, initial, scores, remaining, trial)
    if solved is None:
        return issues
    if bias:
        intercept = np.array([solved[-1]*bias])
        solved[-1] = intercept[0]/bias
    tall = trial if trial["method"] == "tall_active_set_svd" else None
    if not _verified(X, y, alpha, f, bias, initial, solved, tol, rho, scores, issues, tall):
        return issues
    head.coef_ = solved[None, :X.shape[1]].copy()
    if bias:
        head.intercept_ = intercept
    trial["outcome"] = "verified"
    info.update(source="refinement", status="recovered")
    return []


def check_svm(head, X, y, *, policy, sample_weight=None, warned=False):
    """Check only a fitted package-owned binary primal squared-hinge SVM."""
    auto = head.dual == "auto"
    if (head.penalty != "l2" or head.loss != "squared_hinge" or (not auto and head.dual)
            or head.multi_class != "ovr" or len(head.classes_) != 2):
        return
    info = dict(policy=policy, source="liblinear", status="native", triggers=[],
                native_iterations=int(head.n_iter_), repair=None)
    if auto:
        info["auto_shape"] = [len(y), int(head.n_features_in_)]
    head.svm_diagnostics_ = info
    if not np.isfinite(head.coef_).all() or not np.isfinite(head.intercept_).all():
        raise FloatingPointError("The fitted SVM has nonfinite parameters.")
    if info["native_iterations"] >= int(head.max_iter):
        info.update(status="native_warning", triggers=["iteration_limit"])
        return  # Keep liblinear's actual warning, never turn cap exhaustion into success.
    if warned:
        info.update(status="native_warning", triggers=["upstream"])
        return
    # Both primal and dual exist for this combination. LinearSVC selects
    # the dual precisely when there are fewer samples than input features.
    if auto and len(y) < head.n_features_in_:
        info["status"] = "dual"
        return
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            issues = _qualify(head, X, y, sample_weight, info)
    except (ArithmeticError, np.linalg.LinAlgError):
        issues = list(info["triggers"]) + ["unverifiable"]
    if issues:
        info.update(status="unqualified", triggers=issues)
        warnings.warn(qualification_warning(issues), ConvergenceWarning, stacklevel=3)
