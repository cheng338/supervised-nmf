"""Matrix-free, bounded proposals for wide binary primal squared-hinge fits."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsqr


_MAX_COLUMNS = 128  # dense SVD only
_MAX_ELEMENTS = 1_000_000
_MAX_WORK = 128_000_000
_MAX_STEPS = 24
_BACKTRACKS = 15
_EPS = np.finfo(np.float64).eps


def wide_eligible(n, p):
    """Use the same augmented size limit as the small dense solver."""
    return p > _MAX_COLUMNS and (n + p)*p <= _MAX_ELEMENTS


def _iteration_cost(m, p):
    # Two active products, vector recurrences and the penalty block.
    return 2*m*p + 10*m + 16*p


def _round_cost(n, p, active, count, back):
    return (12 + 4*back)*n*p + count*_iteration_cost(active, p)


def _round_limit(p, active, previous):
    # An underdetermined active set often gains rows during the solve.
    # Try a shorter increment on first seeing a new active count. Give
    # it the full allowance if the count persists. A truncated solve
    # cannot qualify the final coefficients.
    return 3*p//4 if active < p and active != previous else 2*p+2


def _reserve(n, p):
    # Allow 64 design passes for native screening, setup, independent
    # verification and gap checks, plus one short diagnostic LSQR search.
    # Charge vector operations even when very few weighted rows remain.
    # Verification uses the strong-convexity bound instead of a second
    # diagnostic search.
    return 64*n*p + max(32*n*p, 12*_iteration_cost(n, p))


def new_trial(n, p):
    return dict(method="active_set_lsqr", outcome="unverified", steps=0,
                rounds=[], work=_reserve(n, p))


def validate_wide(repair, n, p, *, remaining=None, arithmetic_failure=None):
    """Reconstruct the work bound before trusting any v3 wide fit evidence."""
    if (not wide_eligible(n, p) or type(repair) is not dict
            or set(repair) != {"method", "outcome", "steps", "rounds", "work"}
            or repair["method"] != "active_set_lsqr" or type(repair["work"]) is not int
            or type(repair["steps"]) is not int or type(repair["rounds"]) is not list
            or not 0 <= repair["steps"] == len(repair["rounds"]) <= _MAX_STEPS):
        raise ValueError("Invalid wide SVM repair record.")
    outcome, rounds = repair["outcome"], repair["rounds"]
    if (outcome not in ("verified", "unverified", "ill_conditioned", "no_progress",
                        "iteration_limit", "work_limit")
            or not rounds and outcome != "unverified"):
        raise ValueError("Invalid wide SVM repair outcome.")
    work, total = _reserve(n, p), 0
    for index, entry in enumerate(rounds):
        if (type(entry) is not list or len(entry) != 3 or any(type(x) is not int for x in entry)
                or work + _round_cost(n, p, n, 1, 0) > _MAX_WORK):
            raise ValueError("Invalid wide SVM round.")
        active, count, back = entry
        limit = _round_limit(p, active, rounds[index-1][0] if index else None)
        if (not 0 <= active <= n or not 0 <= count <= limit or not 0 <= back <= _BACKTRACKS
                or remaining is not None and (total >= remaining or total + count > remaining)
                or not count and (index+1 < len(rounds) or back or outcome not in ("unverified", "no_progress"))):
            raise ValueError("Invalid wide SVM iteration evidence.")
        work += _round_cost(n, p, active, count, back)
        total += count
    # Only a full step can reach verification. An arithmetic exception
    # may instead interrupt a backtrack or occur before the first round.
    if (outcome == "verified" or outcome == "unverified" and arithmetic_failure is False) and (
            not rounds or not rounds[-1][1] or rounds[-1][2]):
        raise ValueError("A wide SVM proposal requires a completed full step.")
    if (work != repair["work"] or work > _MAX_WORK
            or outcome == "ill_conditioned" and rounds[-1][2] != 0
            or outcome == "no_progress" and rounds[-1][1] and rounds[-1][2] != _BACKTRACKS):
        raise ValueError("Inconsistent wide SVM work limit.")
    if outcome == "work_limit":
        # Backtracking still runs after the last allowed inner iteration.
        # At the next round, however, the iteration cap takes precedence.
        blocked_backtrack = rounds[-1][2] < _BACKTRACKS and work + 4*n*p > _MAX_WORK
        blocked_round = (len(rounds) < _MAX_STEPS and (remaining is None or total < remaining)
                         and work + _round_cost(n, p, n, 1, 0) > _MAX_WORK)
        if not (blocked_backtrack or blocked_round):
            raise ValueError("Inconsistent wide SVM work limit.")
    return total


def _lower_decrease(y, alpha, f, original, old_scores, trial, scores, rms):
    """Conservative decrease estimate for stored coefficients, in units of F(0).

    The weighted RMS error in D @ theta is bounded to first order by
    gamma_p * sum_j RMS(D_j) |theta_j|. Taking the positive part cannot
    enlarge this error. Include all rows, even those entering the hinge.
    """
    def interval(theta, s):
        slack = np.maximum(0., 1. - y*s)
        loss = np.linalg.norm(np.sqrt(alpha)*slack)
        size = np.hypot(loss, np.linalg.norm(f*theta))
        error = (len(theta)+8)*_EPS*(1. + rms @ np.abs(theta))
        error += (len(y)+len(theta)+8)*_EPS*size
        return size, 2.*error
    if np.any(alpha < np.finfo(float).tiny):
        return 0.
    old, a = interval(original, old_scores)
    new, b = interval(trial, scores)
    decrease = (old-new-a-b)*(old+new-a+b)
    if not np.isfinite(decrease) or old <= a or new+b >= old-a:
        return 0.
    return decrease


def stable_wide(X, y, alpha, f, bias, initial, old_scores, trial, scores, rms):
    """Verify a strict decrease and a small dual gap after storage.

    Use rounded slacks as feasible dual variables. Across a hinge, too,
    the loss mismatch is at most the squared error in its argument.
    Allow for rounding the scores and the signed column sums.
    """
    if not _lower_decrease(y, alpha, f, initial, old_scores, trial, scores, rms):
        return False
    n, p = len(y), len(trial)
    u = np.maximum(0., 1. - y*scores)
    signed = alpha*y*u
    h = np.asarray(X.T @ signed).ravel()
    if bias:
        h = np.append(h, bias*signed.sum())
    magnitude = np.linalg.norm(np.sqrt(alpha)*u)
    design = np.linalg.norm(rms)
    # A lower bound on all augmented singular values, including any
    # directions not seen by the solver, comes from the penalty.
    if np.sqrt(_EPS)*np.hypot(design, f) >= f:
        return False
    rounding = 8.*(n+p+16)*_EPS
    residual = np.linalg.norm(f*trial - h/f)
    residual += rounding*(np.linalg.norm(f*trial) + design*magnitude/f)
    margin = 8.*(p+8)*_EPS*(1. + rms @ np.abs(trial))
    return np.hypot(residual, margin)*(1. + rounding) < _EPS**.25


def _increment(B, root, f, bias, rhs, limit, tolerance):
    """Solve for an increment on the active rows, including the penalty."""
    m = len(root)
    p = B.shape[1]+int(bool(bias))
    if not sparse.issparse(B):
        # Apply the row weights once per active set. The regularizer
        # stays implicit and the original raw design stays untouched.
        A = np.empty((m, p))
        np.multiply(B, root[:, None], out=A[:, :B.shape[1]])
        if bias:
            A[:, -1] = root*bias

        def multiply(v):
            return np.concatenate((A @ v, f*v))

        def transpose(u):
            return A.T @ u[:m] + f*u[m:]

        op = LinearOperator((m+p, p), matvec=multiply, rmatvec=transpose, dtype=float)
        return lsqr(op, rhs, atol=tolerance, btol=tolerance, iter_lim=limit)

    BT = B.T

    def forward(v):
        pred = np.asarray(B @ v[:B.shape[1]]).ravel()
        if bias:
            pred += bias*v[-1]
        return np.concatenate((root*pred, f*v))

    def backward(u):
        part = root*u[:m]
        out = f*u[m:]
        out[:B.shape[1]] += np.asarray(BT @ part).ravel()
        if bias:
            out[-1] += bias*part.sum()
        return out

    op = LinearOperator((m+p, p), matvec=forward, rmatvec=backward, dtype=float)
    return lsqr(op, rhs, atol=tolerance, btol=tolerance, iter_lim=limit)


def wide_proposal(X, y, alpha, f, bias, initial, old_scores, remaining, trial, probe,
                  issues, direct, hinge_step, improves):
    """Look for an actual witness and reuse its work for eligible corrections.

    The caller verifies the returned proposal independently. A probe is
    requested only when the cheap bounds still permit a material decrease.
    """
    n, p = len(y), len(initial)
    # A sensitivity trigger requires near-roundoff stationarity. Let
    # LSQR use its machine precision stopping rules for these cases.
    tolerance = 0. if "sensitivity" in issues else 1.e-13

    def project(z):
        values = np.asarray(X @ z[:X.shape[1]]).ravel()
        if bias:
            values += bias*z[-1]
        return values

    current, scores = initial, old_scores
    for _ in range(_MAX_STEPS):
        if not remaining:
            trial["outcome"] = "iteration_limit"
            return None
        if trial["work"] + _round_cost(n, p, n, 1, 0) > _MAX_WORK:
            trial["outcome"] = "work_limit"
            return None
        margin = y*scores
        active = margin <= 1.
        m = int(np.count_nonzero(active))
        free = _MAX_WORK - trial["work"] - 12*n*p
        previous = trial["rounds"][-1][0] if trial["rounds"] else None
        limit = min(remaining, _round_limit(p, m, previous), free//_iteration_cost(m, p))
        entry = [m, 0, 0]
        trial["rounds"].append(entry)
        trial["steps"] += 1
        trial["work"] += 12*n*p
        root = np.sqrt(alpha[active])
        rhs = np.concatenate((root*(y-scores)[active], -f*current))
        try:
            result = _increment(X[active] if m < n else X, root, f, bias, rhs, limit, tolerance)
        except (ArithmeticError, np.linalg.LinAlgError):
            # An aborted solve cannot report its actual count. Charge the
            # entire preauthorized call, then refuse the correction.
            entry[1] = limit
            trial["work"] += limit*_iteration_cost(m, p)
            raise
        delta, flag, count = result[:3]
        count = int(count)
        if not 0 <= count <= limit:
            raise FloatingPointError("Invalid wide SVM solver iteration count.")
        remaining -= count
        entry[1] = count
        trial["work"] += count*_iteration_cost(m, p)
        if not count:
            trial["outcome"] = "no_progress"
            return None
        if flag in (3, 6):
            trial["outcome"] = "ill_conditioned"
            return None
        if not np.all(np.isfinite(delta)):
            raise FloatingPointError("Nonfinite wide SVM increment.")
        change = y*project(delta)
        slope = np.dot(alpha*np.maximum(0., 1.-margin), change) - np.dot(f*current, f*delta)
        quad = np.dot(alpha[active]*change[active], change[active]) + np.dot(f*delta, f*delta)
        amount = min(1., hinge_step(margin, change, alpha, slope, quad, included=active))
        if 0. < amount < 1.:
            amount = np.nextafter(amount, 1.)
        for back in range(_BACKTRACKS+1):
            if back:
                if trial["work"] + 4*n*p > _MAX_WORK:
                    trial["outcome"] = "work_limit"
                    return None
                trial["work"] += 4*n*p
                entry[2] = back
            step = amount if amount and not back else 2.**(-back)
            proposal = current + step*delta
            if bias:
                # Account for mapping to and from the stored intercept.
                proposal[-1] = (proposal[-1]*bias)/bias
            updated = project(proposal)
            if improves(y, alpha, f, current, proposal, scores, updated, project(proposal-current)):
                break
        else:
            trial["outcome"] = "no_progress"
            return None
        current, scores = proposal, updated
        if not issues:
            rms, floor = probe
            if _lower_decrease(y, alpha, f, initial, old_scores, current, scores, rms) > floor**2:
                issues.append("descent")
                if direct:
                    return None
        # In one unchanged active region the least-squares solution is
        # stationary for the entire objective. Never infer that from LSQR
        # alone. An exhausted inner iteration can require another step.
        if step == 1. and flag != 7 and np.array_equal(active, y*scores <= 1.):
            return current
    trial["outcome"] = "iteration_limit"
    return None
