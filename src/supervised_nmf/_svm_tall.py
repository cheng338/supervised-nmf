"""Work estimates for narrow SVM corrections above the full-design size limit."""

from ._svm_wide import _MAX_COLUMNS, _MAX_ELEMENTS, _MAX_STEPS, _MAX_WORK


_BACKTRACKS = 18


def tall_design(n, p):
    return p <= _MAX_COLUMNS and (n+p)*p > _MAX_ELEMENTS


def tall_trial(n, p, *, legacy=False):
    # Native assessment is common to both policies. Reserve additional
    # all-row checks, including residual refinement, the final raw scores,
    # up to 12 forward/adjoint pairs in verification and the first mask.
    reserve = n*(40*p + 30)
    # Version 4 reserved the centered check even without an intercept.
    if legacy and n*p <= _MAX_ELEMENTS:
        reserve += 32*n*p
    allowed = reserve <= _MAX_WORK
    trial = dict(method="tall_active_set_svd", steps=0, rounds=[], blocked_rows=None,
                 work=reserve if allowed else 0, outcome="unverified" if allowed else "work_limit")
    if not legacy:
        trial["centered"] = "not_run"
    return trial


def admit_centered(trial, n, p):
    """Charge column screening and its bounded rays before doing either."""
    cost = 32*n*p
    if trial["work"] + cost > _MAX_WORK:
        trial.update(centered="refused", outcome="work_limit")
        return False
    trial["work"] += cost
    trial["centered"] = "charged"
    return True


def admit_round(trial, n, p, active):
    # Cache accepted scores. Charge the target and direction projections,
    # scans of the margins and weights, and the active augmented SVD.
    elements = (active+p)*p
    cost = n*(2*p + 12) + elements*p
    if elements > _MAX_ELEMENTS or trial["work"] + cost > _MAX_WORK:
        trial["blocked_rows"] = active
        trial["outcome"] = "size_limit" if elements > _MAX_ELEMENTS else "work_limit"
        return False
    trial["work"] += cost
    trial["steps"] += 1
    trial["rounds"].append([active, 0])
    return True


def admit_backtrack(trial, n, p):
    cost = n*(2*p + 4)
    if trial["work"] + cost > _MAX_WORK:
        trial["outcome"] = "work_limit"
        return False
    trial["work"] += cost
    trial["rounds"][-1][1] += 1
    return True


def validate_tall(repair, n, p, remaining, arithmetic_failure, *, sensitive=False, bias=True, legacy=False):
    """Replay admissions, including any refused action, before trusting a fit."""
    trial = tall_trial(n, p, legacy=legacy)
    limit = min(_MAX_STEPS, remaining)
    if (set(repair) != set(trial) or repair["method"] != trial["method"]
            or type(repair["work"]) is not int or type(repair["steps"]) is not int
            or type(repair["rounds"]) is not list
            or not 0 <= repair["steps"] == len(repair["rounds"]) <= limit):
        raise ValueError("Invalid tall SVM repair record.")
    if trial["outcome"] == "work_limit":
        if trial != repair:
            raise ValueError("Invalid tall SVM verification allowance.")
        return
    for entry in repair["rounds"]:
        if (type(entry) is not list or len(entry) != 2 or any(type(v) is not int for v in entry)
                or not 0 <= entry[0] <= n or not 0 <= entry[1] <= _BACKTRACKS
                or not admit_round(trial, n, p, entry[0])):
            raise ValueError("Invalid tall SVM round.")
        for _ in range(entry[1]):
            if not admit_backtrack(trial, n, p):
                raise ValueError("Invalid tall SVM backtrack.")
    blocked = repair["blocked_rows"]
    outcome = repair["outcome"]
    steps = trial["steps"]
    back = trial["rounds"][-1][1] if steps else 0
    first = trial["rounds"][0][0] if steps else blocked
    if sensitive and first == 0:
        raise ValueError("SVM decision sensitivity requires active rows.")
    # With no active rows the normalized system is the identity. On
    # the first step its zero target puts every row inside the hinge.
    if steps and trial["rounds"][-1][0] == 0 and outcome == "ill_conditioned":
        raise ValueError("An empty active set has only the penalty block.")
    if steps and trial["rounds"][0] == [0, 0]:
        if (steps > 1 or blocked is not None and blocked != n or outcome == "verified"
                or outcome == "unverified" and not arithmetic_failure
                or not legacy and repair["centered"] != "not_run"):
            raise ValueError("Invalid full step from an empty initial SVM active set.")
    if not legacy and repair["centered"] != "not_run":
        # Only a full step can reach verification. A refused centered
        # check and a refused backtrack have different costs.
        if not steps or back or blocked is not None or not bias or n*p > _MAX_ELEMENTS:
            raise ValueError("Invalid centered SVM verification record.")
        if admit_centered(trial, n, p):
            if outcome not in ("verified", "unverified"):
                raise ValueError("Invalid outcome after centered SVM verification.")
            trial["outcome"] = outcome
    elif blocked is not None:
        if (type(blocked) is not int or not 0 <= blocked <= n or steps == limit
                or admit_round(trial, n, p, blocked)):
            raise ValueError("Invalid tall SVM round refusal.")
    elif outcome == "work_limit":
        if not steps or back == _BACKTRACKS or admit_backtrack(trial, n, p):
            raise ValueError("Invalid tall SVM backtrack refusal.")
    elif (steps and (outcome in ("verified", "ill_conditioned") and not back
                     or outcome == "unverified" and (arithmetic_failure or not back)
                     or outcome == "no_progress" and back == _BACKTRACKS
                     or outcome == "iteration_limit" and steps == limit)):
        trial["outcome"] = outcome
    else:
        raise ValueError("Invalid tall SVM outcome.")
    if repair != trial:
        raise ValueError("Inconsistent tall SVM work or outcome.")
