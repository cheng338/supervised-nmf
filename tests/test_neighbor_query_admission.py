"""Shared validation can finish even when a feasible neighbor head fails to fit."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier

from supervised_nmf import study


def _warn_during_vote(distances):
    warnings.warn("controlled validation vote", ConvergenceWarning)
    return np.ones_like(distances)


def test_shared_receipt_identifies_feasible_head_that_never_predicted(monkeypatch, tmp_path):
    original_fit = KNeighborsClassifier.fit

    def selective_fit(self, X, y):
        if self.n_neighbors == 3:
            raise RuntimeError("controlled feasible head fit failure")
        return original_fit(self, X, y)

    monkeypatch.setattr(KNeighborsClassifier, "fit", selective_fit)
    X = np.array([[0.], [10.], [1.], [11.], [0.2], [10.2]])
    y = np.array([0, 1, 0, 1, 0, 1])
    train, validation = np.arange(4), np.arange(4, 6)
    head = KNeighborsClassifier(n_neighbors=1, algorithm="ball_tree", n_jobs=1, weights=_warn_during_vote)
    record = {"fold": 0}
    study._run_representation_fold(head, "raw", "n_neighbors", {}, [1, 3], X, y, train, validation, record)

    path = tmp_path / "fold.json"
    study._write_receipt(path, record)
    saved = study._read_receipt(path)
    study._check_shared_fold_coverage(saved, False, False, len(train), "raw")
    assert saved["status"] == "valid"
    scored, failed = (saved["neighbors"][k] for k in ("1", "3"))
    assert scored["neighbor_prediction_started"] is True
    assert scored["status"] == "nonconverged" and scored["score"] == 1
    assert any(item["message"] == "controlled validation vote" for item in scored["warnings"])
    assert failed["neighbor_prediction_started"] is False
    assert (failed["status"], failed["error_type"], failed["error"]) == (
        "failed", "RuntimeError", "controlled feasible head fit failure")
    assert "score" not in failed
    assert failed["projection_warning_coverage"]["validation"] == "no_handoff_observed"
    for field, value in (("knn_worker_warning_coverage", "potentially_incomplete"),
                         ("knn_worker_warning_attribution", "unverified")):
        assert field not in scored and field not in failed
        changed = study._read_receipt(path)
        changed["neighbors"]["3"][field] = value
        with pytest.raises(ValueError):
            study._check_shared_fold_coverage(changed, False, False, len(train), "raw")

    scored["neighbor_prediction_started"] = False
    with pytest.raises(ValueError):
        study._check_shared_fold_coverage(saved, False, False, len(train), "raw")
