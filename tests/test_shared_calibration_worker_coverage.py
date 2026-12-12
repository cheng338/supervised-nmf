"""Shared and staged calibration qualify measured SPA scores by actual phase."""

from tempfile import TemporaryDirectory

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf import FeatureSPA, NMFClassifier, projection_warning_coverage
from supervised_nmf import study
from supervised_nmf.search import calibration_rank_search
from test_worker_warning_reporting_regression import unobserved_projection_blocks


PROVISIONAL = "provisional_worker_warning_coverage"
POLICY = "search-owned-spa-blocks-v3"


@pytest.fixture
def problem():
    rows = np.array([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]])
    X, y = np.tile(rows, (192, 1)), np.tile([0, 1, 0, 1], 192)
    short, long = np.arange(256), np.arange(256, 768)
    return X, y, [(short, long), (long, short)]


def model():
    return NMFClassifier(n_components=2, screening="none", solver="spa", random_state=7,
                         projection_solver="scipy", projection_workers=2, projection_batch_size=256)


@pytest.mark.parametrize("layout", ["nmf", "pipeline"])
@unobserved_projection_blocks()
def test_shared_scores_survive_each_phase_and_resume(problem, tmp_path, layout):
    X, y, folds = problem
    estimator = model()
    parameter = "n_neighbors"
    if layout == "pipeline":
        estimator = Pipeline([("project", FeatureSPA(n_components=2, projection_workers=2,
                                                      projection_solver="scipy", projection_batch_size=256)),
                              ("knn", KNeighborsClassifier())])
        parameter = "knn__n_neighbors"
    grid = {parameter: [1, 3, len(y) + 1]}
    args = dict(cv=2, folds=folds, checkpoint_dir=tmp_path)
    report = study.calibration_knn_grid(estimator, grid, X, y, **args)
    expected = [{"training": "no_handoff_observed", "validation": "incomplete"},
                {"training": "incomplete", "validation": "no_handoff_observed"}]
    assert report["identity"]["projection_warning_policy"] == POLICY
    assert report["ranked_candidate_indices"] == []
    assert report["selected_parameters"] is None
    assert report["coverage_selection_reason"] == "insufficient_warning_coverage_and_other_disqualifications"
    assert [row["projection_warning_coverage"] for row in report["representation_folds"]] == expected
    means = []
    for candidate in report["candidates"]:
        assert [row["projection_warning_coverage"] for row in candidate["folds"]] == expected
        assert not candidate["valid"] and candidate["mean_score"] is None
        for row, shared in zip(candidate["folds"], report["representation_folds"]):
            head = shared["neighbors"][str(candidate["parameters"][parameter])]
            assert head["projection_warning_coverage"] == row["projection_warning_coverage"]
            assert shared["status"] == PROVISIONAL and head["status"] == row["status"]
            if candidate["parameters"][parameter] <= 3:
                assert head["status"] == PROVISIONAL and 0 <= row["score"] == head["score"] <= 1
            else:
                assert head["status"] == "failed" and head["error_type"] == "ValueError" and "score" not in row
        if candidate["parameters"][parameter] <= 3:
            means.append((float(np.mean([row["score"] for row in candidate["folds"]])), candidate["index"]))
    best, index = min(means, key=lambda pair: (-pair[0], pair[1]))
    assert report["provisional_score_leader"] == {"index": index, "mean_score": best}
    resumed = study.calibration_knn_grid(estimator, grid, X, y, **args)
    assert resumed["new_representation_fits"] == 0 and resumed["reused_representation_folds"] == 2
    assert resumed["candidates"] == report["candidates"]
    assert resumed["provisional_score_leader"] == report["provisional_score_leader"]
    path = next((tmp_path / "folds").glob("*.json"))
    saved = study._read_receipt(path)
    saved["neighbors"]["1"]["status"] = "valid"
    study._write_receipt(path, saved)
    with pytest.raises(ValueError, match="coverage"):
        study.calibration_knn_grid(estimator, grid, X, y, **args)


@unobserved_projection_blocks()
def test_rank_search_uses_only_qualified_parameter_sets(problem, tmp_path):
    X, y, folds = problem
    settings = dict(cv=2, folds=folds, max_expansions=1)
    provisional = calibration_rank_search(model(), {"n_components": [1]}, X, y,
                                          checkpoint_dir=tmp_path / "all-process", **settings)
    assert provisional["identity"]["projection_warning_policy"] == POLICY
    assert provisional["ranked_candidate_indices"] == []
    assert provisional["selected_parameters"] is None and provisional["expansions_performed"] == 0
    assert provisional["stop_reason"] == "no_qualified_initial_candidate"
    assert provisional["provisional_score_leader"]["index"] == 0
    assert provisional["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
    mixed = calibration_rank_search(model(), {"n_components": [1], "projection_workers": [2, 1]},
                                    X, y, checkpoint_dir=tmp_path / "mixed", **settings)
    assert mixed["expansions_performed"] == 1 and mixed["coverage_selection_reason"] is None
    assert mixed["provisional_score_leader"]["index"] == 0
    assert mixed["selected_parameters"]["projection_workers"] == 1
    assert all(mixed["candidates"][i]["parameters"]["projection_workers"] == 1
               for i in mixed["ranked_candidate_indices"])
    assert mixed["stages"][1]["candidates"][0]["parameters"]["projection_workers"] == 1


@unobserved_projection_blocks()
def test_stock_shared_spa_requires_the_recorded_training_receipt(problem, tmp_path):
    X, y, _ = problem
    args = dict(cv=3, checkpoint_dir=tmp_path)
    estimator, grid = model(), {"n_neighbors": [1]}
    study.calibration_knn_grid(estimator, grid, X, y, **args)
    path = next((tmp_path / "folds").glob("*.json"))
    saved = study._read_receipt(path)
    assert saved["diagnostics"]["training_projection_worker_warning_coverage"] == "incomplete"
    for status in ("failed", "nonconverged"):
        study._write_receipt(path, {**saved, "status": status})
        with pytest.raises(ValueError, match="shared representation failure"):
            study.calibration_knn_grid(estimator, grid, X, y, **args)
    assert saved.pop("fitted_training_projection_worker_warning_coverage") == "incomplete"
    for row in (saved, saved["neighbors"]["1"]):
        row["projection_warning_coverage"]["training"] = "no_handoff_observed"
        row["status"] = "valid"
    study._write_receipt(path, saved)
    with pytest.raises(ValueError, match="lacks its fitted warning coverage receipt"):
        study.calibration_knn_grid(estimator, grid, X, y, **args)
    saved["fitted_training_projection_worker_warning_coverage"] = "no_handoff_observed"
    study._write_receipt(path, saved)
    with pytest.raises(ValueError, match="fit diagnostics disagree"):
        study.calibration_knn_grid(estimator, grid, X, y, **args)


@pytest.fixture
def pipeline_cache():
    # Leave room for Joblib's temporary filenames when it publishes a cache entry on Windows.
    with TemporaryDirectory(prefix="spa-") as directory:
        yield directory


@unobserved_projection_blocks()
def test_cached_training_projection_keeps_shared_heads_and_staged_ranks_provisional(problem, tmp_path, pipeline_cache):
    X, y, _ = problem
    pipeline = Pipeline([
        ("project", FeatureSPA(n_components=2, projection_workers=2, projection_solver="scipy",
                               projection_batch_size=256)),
        ("knn", KNeighborsClassifier()),
    ], memory=pipeline_cache)
    # Each 512-row training projection crosses the dispatch threshold.
    # Validation uses 256 rows, so a cache hit performs no fresh handoff.
    grid = {"project__n_components": [2], "knn__n_neighbors": [1, 3]}
    reports = []
    for name in ("cold", "warm"):
        with projection_warning_coverage() as live:
            report = study.calibration_knn_grid(pipeline, grid, X, y, cv=3, checkpoint_dir=tmp_path / name)
        assert live.incomplete is (name == "cold")
        reports.append(report)
        assert report["ranked_candidate_indices"] == [] and report["selected_parameters"] is None
        assert report["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
        for row in report["representation_folds"]:
            assert row["projection_warning_coverage"] == {"training": "incomplete", "validation": "no_handoff_observed"}
            assert row["fitted_training_projection_worker_warning_coverage"] == "incomplete"
        for candidate in report["candidates"]:
            for fold in candidate["folds"]:
                assert fold["status"] == PROVISIONAL and fold["projection_warning_coverage"]["training"] == "incomplete"
                assert 0 <= fold["score"] <= 1
    assert reports[0]["provisional_score_leader"] == reports[1]["provisional_score_leader"]
    assert [[fold["score"] for fold in row["folds"]] for row in reports[0]["candidates"]] == [
        [fold["score"] for fold in row["folds"]] for row in reports[1]["candidates"]]
    with projection_warning_coverage() as live:
        staged = calibration_rank_search(pipeline, grid, X, y, cv=3, checkpoint_dir=tmp_path / "staged")
    assert not live.incomplete and staged["ranked_candidate_indices"] == []
    assert staged["stop_reason"] == "no_qualified_initial_candidate" and staged["expansions_performed"] == 0
    assert staged["provisional_score_leader"] == reports[0]["provisional_score_leader"]

    path = next((tmp_path / "warm" / "folds").glob("*.json"))
    saved = study._read_receipt(path)
    for row in (saved, *saved["neighbors"].values()):
        row["status"] = "valid"
        row["projection_warning_coverage"]["training"] = "no_handoff_observed"
    study._write_receipt(path, saved)
    with pytest.raises(ValueError, match="coverage"):
        study.calibration_knn_grid(pipeline, grid, X, y, cv=3, checkpoint_dir=tmp_path / "warm")


@pytest.mark.parametrize("search", [study.calibration_knn_grid, calibration_rank_search], ids=["shared", "rank"])
def test_shared_heads_resume_unknown_coverage_from_legacy_cached_coordinates(problem, tmp_path, monkeypatch, search):
    X, y, _ = problem
    X, y = X[:32], y[:32]
    left, right = np.arange(16), np.arange(16, 32)
    folds = [(left, right), (right, left)]
    pipeline = Pipeline([("project", FeatureSPA(n_components=2, projection_workers=1)),
                         ("knn", KNeighborsClassifier())], memory=str(tmp_path / "cache"))
    original = FeatureSPA.fit_transform

    def legacy_transform(self, *args, **kwargs):
        coordinates = original(self, *args, **kwargs)
        del self.fit_transform_projection_worker_warning_coverage_
        return coordinates

    with monkeypatch.context() as historical:
        historical.setattr(FeatureSPA, "fit_transform", legacy_transform)
        for train, _ in folds:
            clone(pipeline).fit(X[train], y[train])

    grid = {"project__n_components": [2], "knn__n_neighbors": [1, 33]}
    directory = tmp_path / "search"
    settings = dict(cv=2, folds=folds, checkpoint_dir=directory)
    first = search(pipeline, grid, X, y, **settings)
    assert first["ranked_candidate_indices"] == []
    scored, failed = first["candidates"]
    for candidate, status in ((scored, PROVISIONAL), (failed, "failed")):
        for fold in candidate["folds"]:
            assert fold["projection_warning_coverage"] == {"training": "unknown", "validation": "no_handoff_observed"}
            assert fold["status"] == status
    assert all("score" not in fold and fold["error_type"] == "ValueError" for fold in failed["folds"])
    mean = np.mean([fold["score"] for fold in scored["folds"]])
    assert first["provisional_score_leader"] == {"index": 0, "mean_score": mean}
    assert first["coverage_selection_reason"] == "insufficient_warning_coverage_and_other_disqualifications"
    for _ in range(2):
        resumed = search(pipeline, grid, X, y, **settings)
        assert resumed["reused_representation_folds"] == 2 and resumed["new_representation_fits"] == 0
        assert resumed["candidates"] == first["candidates"]
        assert resumed["provisional_score_leader"] == first["provisional_score_leader"]
        assert study._read_receipt(directory / "report.json")["candidates"] == first["candidates"]

    # An unknown head needs its shared fitted-owner evidence on every load.
    path = next(directory.rglob("folds/*.json"))
    saved = study._read_receipt(path)
    saved["projection_warning_coverage"]["training"] = "no_handoff_observed"
    saved["fitted_training_projection_worker_warning_coverage"] = "no_handoff_observed"
    saved["status"] = "valid"
    study._write_receipt(path, saved)
    with pytest.raises(ValueError, match="coverage"):
        search(pipeline, grid, X, y, **settings)


def test_preflight_has_no_phase_work_and_stale_identity_is_preserved(problem, tmp_path):
    X, y, folds = problem
    def grid():
        return study.calibration_knn_grid(model(), {"n_neighbors": [len(y) + 1]}, X, y,
                                          cv=2, folds=folds, checkpoint_dir=tmp_path)
    report = grid()
    for row in report["representation_folds"] + report["candidates"][0]["folds"]:
        assert row["status"] == "failed"
        assert row["projection_warning_coverage"] == dict(training="not_run", validation="not_run")
    assert report["provisional_score_leader"] is None and report["coverage_selection_reason"] is None
    path = tmp_path / "identity.json"
    old = study._read_receipt(path)
    old.pop("projection_warning_policy")
    study._write_receipt(path, old)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError, match="incompatible"):
        grid()
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before


def test_rank_restart_recovers_identified_stages_and_leaves_orphan_evidence_intact(problem, tmp_path):
    X, y, _ = problem
    def rank(budget):
        return calibration_rank_search(model().set_params(projection_workers=1), {"n_components": [1]},
                                       X[:40], y[:40], cv=2, max_expansions=budget, checkpoint_dir=tmp_path)

    first = rank(0)
    header, report_path = tmp_path / "identity.json", tmp_path / "report.json"
    header.unlink()
    recovered = rank(0)
    assert recovered["fingerprint"] == first["fingerprint"]
    assert recovered["new_representation_fits"] == 0 and recovered["reused_representation_folds"] == 2

    header.unlink()
    report_path.unlink()
    old_files = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError, match="original rank-search identity"):
        rank(1)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*.json")} == old_files
