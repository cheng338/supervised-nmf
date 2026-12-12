"""Qualification of measured calibration scores when warnings can stay in workers."""

from contextlib import contextmanager
import math

import numpy as np

from ._knn_coverage import knn_warning_coverage
from ._projection_coverage import _current_owner

_KNN_WARNING_POLICY = "observed-knn-validation-v1"
_PROVISIONAL = "provisional_worker_warning_coverage"
_GAPS = ("incomplete", "unknown")
_PROJECTION_WARNING_POLICY = "search-owned-spa-blocks-v3"
_DISPATCH_ONLY_POLICY = "observed-spa-dispatch-v1"
_PROJECTION_WARNING_POLICIES = (_DISPATCH_ONLY_POLICY, "observed-spa-blocks-v2", _PROJECTION_WARNING_POLICY)
# A gap in one block or phase outweighs a clean observation from another.
_PHASE_STATES = ("incomplete", "unknown", "worker_observed", "no_handoff_observed", "not_run")


def coverage_state(receipt):
    if receipt is None:
        return "not_run"
    return receipt.state


def merged_phase_state(first, second):
    # Inputs are validated archive states or values from this invocation.
    return min(first, second, key=_PHASE_STATES.index)


def coverage_gap(states):
    values = states.values() if isinstance(states, dict) else states
    return any(value in _GAPS for value in values)


@contextmanager
def knn_fold_coverage(row):
    with knn_warning_coverage(_current_owner()) as receipt:
        try:
            yield
        finally:
            receipt.add_diagnostics(row)


def fold_coverage_gap(row):
    return (coverage_gap(row["projection_warning_coverage"])
            or row.get("knn_worker_warning_coverage") == "potentially_incomplete")


def check_phase_coverage(row, phases):
    states = row.get("projection_warning_coverage")
    if (type(states) is not dict or set(states) != set(phases)
            or any(type(value) is not str or value not in _PHASE_STATES for value in states.values())):
        raise ValueError("Invalid calibration projection warning coverage.")
    status = row.get("status")
    if status in ("valid", "nonconverged", _PROVISIONAL):
        if "not_run" in states.values():
            raise ValueError("A completed calibration phase lacks a warning coverage observation.")
        if status != "nonconverged" and (status == _PROVISIONAL) != fold_coverage_gap(row):
            raise ValueError("Calibration status disagrees with projection warning coverage.")


def _coverage_selection(report):
    # Only the current refit pass affects a new selection. Retain all older
    # attempts in the report, including a retry after a prior majority fallback.
    history = report.get("final_fit_attempts", ())
    start = report.get("final_fit_attempt_start_index", 0)
    if type(start) is not int or not 0 <= start <= len(history):
        raise ValueError("Invalid calibration refit attempt boundary.")
    attempts = {}
    if report.get("state") != "cv_completed":
        attempts = {attempt["candidate_index"]: attempt["status"] for attempt in history[start:]
                    if "candidate_index" in attempt and "status" in attempt}
    qualified = False
    gap_in_cv = gap_in_refit = other = False
    leader = None
    for candidate in report["candidates"]:
        index = candidate["index"]
        folds = candidate["folds"]
        if not folds:
            continue
        statuses = {fold["status"] for fold in folds}
        refit = attempts.get(index)
        gap_in_cv |= _PROVISIONAL in statuses
        gap_in_refit |= refit == _PROVISIONAL
        if statuses - {"valid", _PROVISIONAL} or refit not in (None, "valid", _PROVISIONAL):
            other = True
            continue
        if statuses == {"valid"} and refit != _PROVISIONAL:
            qualified = True
            continue
        # Keep the ordinary score mean and declaration-order tie rule. Failed
        # or unscored folds cannot contribute a partial mean.
        scores = [fold["score"] for fold in folds]
        mean = float(np.mean(scores))
        if not math.isfinite(mean):
            raise ValueError("A provisional calibration score must be finite.")
        if leader is None or (-mean, index) < (-leader["mean_score"], leader["index"]):
            leader = {"index": index, "mean_score": mean}
    reason = None
    if not qualified and (gap_in_cv or gap_in_refit):
        if other:
            reason = "insufficient_warning_coverage_and_other_disqualifications"
        elif gap_in_cv and gap_in_refit:
            reason = "insufficient_cv_and_refit_warning_coverage"
        elif gap_in_cv:
            reason = "insufficient_cv_warning_coverage"
        else:
            reason = "insufficient_refit_warning_coverage"
    return leader, reason


def set_coverage_leader(report):
    leader, reason = _coverage_selection(report)
    report["provisional_score_leader"] = leader
    report["coverage_selection_reason"] = reason


def check_coverage_leader(report):
    expected, reason = _coverage_selection(report)
    received = report["provisional_score_leader"]
    if received is not None and (type(received) is not dict or set(received) != {"index", "mean_score"}
                                 or type(received["index"]) is not int
                                 or type(received["mean_score"]) not in (int, float)):
        raise ValueError("Invalid provisional calibration score leader.")
    if received != expected or report["coverage_selection_reason"] != reason:
        raise ValueError("Calibration coverage summary disagrees with its folds and refits.")
