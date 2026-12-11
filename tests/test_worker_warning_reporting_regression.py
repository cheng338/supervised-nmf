"""Report a real worker warning's coverage on successful and failing projections."""

import os
from contextlib import contextmanager
from unittest.mock import patch
import warnings

import numpy as np
import pytest
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import FeatureSPA, NMFClassifier, projection_warning_coverage
from supervised_nmf import _projection
from supervised_nmf.evaluation import evaluate_classifier


_SAMPLES = np.array([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]])


@contextmanager
def unobserved_projection_blocks():
    """Run the same numerical jobs through a custom worker callable."""
    def custom_block(*args, **kwargs):
        return _projection._QR_STANDARD_BLOCK(*args, **kwargs)

    with patch.object(_projection, "_project_block", custom_block):
        yield


def _warning_solver(directory):
    directory.mkdir()

    class Solver(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            # Each NNLS block validates its solver before examining the RHS.
            if type(other) is str and other == "auto":
                with warnings.catch_warnings():
                    warnings.simplefilter("always", ConvergenceWarning)
                    display = warnings.showwarning

                    def witness(message, category, *args, **kwargs):
                        if issubclass(category, ConvergenceWarning):
                            (directory / str(os.getpid())).touch()
                        return display(message, category, *args, **kwargs)

                    with patch.object(warnings, "showwarning", witness):
                        NMF(n_components=2, init="random", solver="mu", random_state=11,
                            max_iter=1, tol=1e-4).fit(_SAMPLES)
            return str.__eq__(self, other)

    return Solver("scipy")


def _issuer_pids(directory):
    return {int(path.name) for path in directory.iterdir()}


@pytest.mark.parametrize("use_classifier", [False, True], ids=["spa", "classifier"])
def test_direct_transform_preserves_requested_process_for_custom_control(tmp_path, use_classifier):
    from joblib import effective_n_jobs

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    training = np.tile(_SAMPLES, (8, 1))
    if use_classifier:
        model = NMFClassifier(solver="spa", classifier="logistic", screening="none",
                              n_components=2, random_state=7).fit(training, np.tile([0, 1, 0, 1], 8))
    else:
        model = FeatureSPA(n_components=2).fit(training)
    query = np.tile(_SAMPLES, (192, 1))
    model.set_params(projection_solver="scipy")
    reference = model.transform(query)
    parent = os.getpid()

    class WorkerSolver(str):
        __hash__ = str.__hash__
        visits = 0

        def __eq__(self, other):
            if type(other) is str and other == "auto":
                if os.getpid() == parent:
                    raise RuntimeError("This projection callback requires a worker")
                self.visits += 1
                (tmp_path / str(os.getpid())).touch()
            return str.__eq__(self, other)

    solver = WorkerSolver("scipy")
    model.set_params(projection_workers=2, projection_solver=solver)
    with projection_warning_coverage() as receipt:
        coordinates = model.transform(query)
    assert receipt.incomplete
    assert solver.visits == 0
    assert _issuer_pids(tmp_path) and parent not in _issuer_pids(tmp_path)
    np.testing.assert_array_equal(coordinates, reference)


@pytest.mark.parametrize("failure", [False, True], ids=["success", "numerical-failure"])
def test_worker_warning_before_projection_returns_or_raises(tmp_path, failure):
    training = np.tile(_SAMPLES, (8, 1))
    model = NMFClassifier(n_components=2, solver="spa", classifier="logistic", screening="none",
                          projection_solver="scipy", projection_workers=1, projection_batch_size=256,
                          projection_native_threads=1, random_state=7).fit(training, np.tile([0, 1, 0, 1], 8))
    query = np.tile(_SAMPLES, (128, 1))
    truth = np.tile([0, 1, 0, 1], 128)
    if failure:
        # Every block encounters the same numerical failure after its callback.
        query[:, :2] = [np.ldexp(1., -650), np.ldexp(1., 650)]
    else:
        expected_coordinates = model.transform(query)
        direct_dir = tmp_path / "direct"
        model.set_params(projection_workers=2, projection_solver=_warning_solver(direct_dir))
        with warnings.catch_warnings(record=True) as caught, projection_warning_coverage() as coverage:
            warnings.simplefilter("always")
            result = model.transform(query)
        np.testing.assert_array_equal(result, expected_coordinates)
        assert coverage.incomplete
        direct_issuers = _issuer_pids(direct_dir)
        assert direct_issuers and os.getpid() not in direct_issuers

    serial_dir, parallel_dir = tmp_path / "serial", tmp_path / "parallel"
    model.set_params(projection_workers=1, projection_solver=_warning_solver(serial_dir))
    serial = evaluate_classifier(model, query, truth)
    assert _issuer_pids(serial_dir) == {os.getpid()}
    assert serial["warnings"] and all(w["category"] == "ConvergenceWarning" for w in serial["warnings"])
    if not failure:
        assert all({"category": item.category.__name__, "message": str(item.message)}
                   in serial["warnings"] for item in caught)
    assert "projection_worker_warning_coverage" not in serial["diagnostics"]

    model.set_params(projection_workers=2, projection_solver=_warning_solver(parallel_dir))
    parallel = evaluate_classifier(model, query, truth)
    issuers = _issuer_pids(parallel_dir)
    assert issuers and os.getpid() not in issuers
    assert parallel["diagnostics"]["projection_worker_warning_coverage"] == "incomplete"
    assert all(w in serial["warnings"] for w in parallel["warnings"])
    if failure:
        assert serial["status"] == parallel["status"] == "failed"
        assert serial["error_type"] == parallel["error_type"] == "FloatingPointError"
        assert serial["error"] == parallel["error"] and "exponent span" in parallel["error"]
        assert "metrics" not in parallel and "predictions" not in parallel
    else:
        assert serial["status"] == "provisional_nonconvergence"
        expected_status = ("provisional_nonconvergence" if parallel["warnings"]
                           else "provisional_worker_warning_coverage")
        assert parallel["status"] == expected_status
        assert parallel["metrics"] == serial["metrics"]
        assert parallel["predictions"]["predicted_labels"] == serial["predictions"]["predicted_labels"]
        np.testing.assert_allclose(parallel["predictions"]["positive_class_probability"],
                                   serial["predictions"]["positive_class_probability"])
