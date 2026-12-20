"""KNN migration controls on the comparison factory and public examples."""

from contextlib import nullcontext
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf import NMFClassifier, datasets, evaluation
from supervised_nmf._knn_policy import search_decision


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
COMPARISONS = ("compare_simulation", "celeba_classification", "compare_classifiers")


@pytest.mark.parametrize("policy", [None, "stock", "checked", "auto"])
def test_factory_only_sets_nmf_knn_policy(policy):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        models = evaluation.comparison_models(quick=True, knn_policy=policy)
        direct, baselines = [], []
        for name, (model, grid) in models.items():
            if isinstance(model, NMFClassifier):
                direct.append(name)
                assert model.knn_policy == policy
                assert grid["n_neighbors"] == [3] and "knn_policy" not in grid
            elif name != "majority_class":
                baselines.append(name)
                head = model[-1] if isinstance(model, Pipeline) else model
                assert type(head) is KNeighborsClassifier and head.n_jobs == 1
        assert len(direct) == 7 and "unscreened_cd_nmf" in direct
        assert len(baselines) == 5 and "raw_knn" in baselines
        for family in ("logistic", "linear_svm"):
            other = evaluation.comparison_models(classifier=family, knn_policy=policy)
            assert all(model.knn_policy is None for model, _ in other.values()
                       if isinstance(model, NMFClassifier))


@pytest.mark.parametrize("invalid", ["transition", "unknown", False, ["stock"]])
def test_factory_rejects_unknown_policies(invalid):
    with pytest.raises(ValueError, match="knn_policy"):
        evaluation.comparison_models(knn_policy=invalid)


def _invoke(monkeypatch, script, *options):
    path = str(EXAMPLES / f"{script}.py")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "path", sys.path.copy())
        patch.setattr(sys, "argv", [path, *options])
        runpy.run_path(path, run_name="__main__")


@pytest.mark.parametrize("script", (*COMPARISONS, "quickstart", "shared_knn_tuning", "grouped_tuning"))
def test_internal_policy_not_a_cli_option(monkeypatch, script, capsys):
    with pytest.raises(SystemExit) as error:
        _invoke(monkeypatch, script, "--knn-policy", "transition")
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--knn-policy" in message and "invalid choice" in message


def test_classifier_example_warns_once_through_deferred_refit(monkeypatch, tmp_path):
    def models(*, classifier, **kwargs):
        if classifier != "knn":
            return {}
        return {"direct": (NMFClassifier(2, screening="none", random_state=13), {})}

    monkeypatch.setattr(evaluation, "comparison_models", models)
    monkeypatch.setenv("SUPERVISED_NMF_TIMING_LOCK", str(tmp_path / "timing.lock"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        _invoke(monkeypatch, "compare_classifiers", "--quick", "--output", str(tmp_path))
    notice, = [w for w in caught if "Implicit stock KNN" in str(w.message)]
    assert Path(notice.filename).name == "compare_classifiers.py"
    checkpoint, = tmp_path.glob("*/direct-cv.json")
    report = json.loads(checkpoint.read_bytes())
    assert report["final_fit_attempts"][-1]["status"] == "valid"
    assert b"Implicit stock KNN" not in checkpoint.read_bytes()


@pytest.fixture
def comparisons(monkeypatch, tmp_path):
    """Use real parsers, configuration, factories and policy checks without running CV."""
    observed = []

    def data(*args, split="sim", **kwargs):
        return SimpleNamespace(data=np.ones((24, 4)), target=np.arange(24) % 2,
                               metadata={}, signal_support=[0], image_ids=[f"{split}-{i}" for i in range(24)])

    def capture(models, *args, **kwargs):
        observed.append({name: (model.knn_policy, search_decision(model, list(ParameterGrid(grid))))
                         for name, (model, grid) in models.items() if isinstance(model, NMFClassifier)})
        return {"models": {}}

    for name in ("make_simulation", "make_original_simulation", "load_celeba"):
        monkeypatch.setattr(datasets, name, data)
    monkeypatch.setattr(evaluation, "_timing_study_lock", nullcontext)
    monkeypatch.setattr(evaluation, "_serial_comparison_batch", lambda **kw: nullcontext())
    monkeypatch.setattr(evaluation, "provenance", lambda threads: {})
    monkeypatch.setattr(evaluation, "run_comparison", capture)

    def invoke(script, *options):
        args = ["--quick", "--output", str(tmp_path)]
        if script == "celeba_classification":
            args.extend(["--dir", "images", "--attributes", "labels", "--partitions", "parts"])
        _invoke(monkeypatch, script, *args, *options)

    return invoke, observed


@pytest.mark.parametrize("script", COMPARISONS)
@pytest.mark.parametrize("policy", ["stock", "checked", "auto"])
def test_cli_pins_nmf_policy_before_search_and_resume(comparisons, tmp_path, script, policy):
    invoke, observed = comparisons
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        invoke(script, "--knn-policy", policy)
    config, = tmp_path.glob("*/configuration.json")
    saved = config.read_bytes()
    assert json.loads(saved)["knn_policy"] == policy
    models, = observed
    for name, (requested, decision) in models.items():
        if name.endswith("_logistic"):
            assert requested is None and decision is None
        else:
            assert requested == policy
            assert (decision is not None) == (policy != "stock")
    assert "unscreened_cd_nmf" in models
    if script != "compare_classifiers":
        invoke(script, "--resume", str(config.parent), "--knn-policy", policy)
        assert observed == [models, models]
        with pytest.raises(ValueError, match="Resume settings differ"):
            invoke(script, "--resume", str(config.parent))
        assert len(observed) == 2 and config.read_bytes() == saved


def test_cli_overrides_preflight_and_replications(comparisons, tmp_path):
    invoke, observed = comparisons
    path = tmp_path / "grid.json"
    name = "unscreened_cd_nmf"
    options = ["--grid-json", str(path), "--seeds", "11", "15"]
    path.write_text(json.dumps({name: {"classifier": ["knn", "logistic"]}}), encoding="utf-8")
    with pytest.warns(FutureWarning, match="knn_policy") as caught:
        invoke("compare_simulation", *options)
    assert len(caught) == 1 and len(observed) == 2
    assert all(models[name] == (None, None) for models in observed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        invoke("compare_simulation", *options, "--knn-policy", "auto")
    assert len(observed) == 4
    for models in observed[2:]:
        assert models[name][1]["checked_indices"] == [0]


@pytest.mark.parametrize("grid", [{"knn_policy": ["stock", "checked"]}, {"knn_policy": ["transition"]},
                                  {"knn_n_jobs": [2]}])
def test_bad_knn_override_rejected_before_data_or_output(comparisons, tmp_path, monkeypatch, grid):
    invoke, observed = comparisons
    path = tmp_path / "grid.json"
    path.write_text(json.dumps({"unscreened_cd_nmf": grid}), encoding="utf-8")
    monkeypatch.setattr(datasets, "make_simulation", lambda **kw: pytest.fail("loaded data"))
    with pytest.raises(ValueError, match="policy|serial KNN"):
        invoke("compare_simulation", "--grid-json", str(path), "--knn-policy", "checked")
    assert not observed and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("declaration", [{}, {"knn_policy": "stock"}])
def test_fixed_celeba_study_and_reviewer_pin_stock(monkeypatch, declaration):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    study = runpy.run_path(str(EXAMPLES / "celeba_parameter_study.py"))
    reviewer = runpy.run_path(str(EXAMPLES.parent / "scripts" / "review_celeba_cv.py"))
    settings = json.loads((EXAMPLES / "celeba_starting_grid.json").read_text(encoding="utf-8"))
    settings.update(declaration)
    original = json.dumps(settings)
    models = study["study_models"](settings, 17)
    rebuilt, _ = reviewer["_models_and_chunks"]({"grid": settings, "seed": 17})
    assert json.dumps(settings) == original
    assert models.keys() == rebuilt.keys()
    for mapping in (models, rebuilt):
        direct = [(model, grid) for model, grid in mapping.values() if isinstance(model, NMFClassifier)]
        assert len(direct) == 7
        assert all(model.knn_policy == "stock" and "knn_policy" not in grid for model, grid in direct)


@pytest.mark.parametrize("policy", ["checked", "auto", "transition", ["checked"], None])
def test_fixed_celeba_study_refuses_other_policies_before_cache_or_output(
        monkeypatch, tmp_path, capsys, policy):
    monkeypatch.setattr(evaluation, "_timing_study_lock", nullcontext)
    settings = json.loads((EXAMPLES / "celeba_starting_grid.json").read_text(encoding="utf-8"))
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps(dict(settings, knn_policy=policy)), encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        _invoke(monkeypatch, "celeba_parameter_study", "--grid-json", str(grid),
                "--dir", "images", "--attributes", "labels", "--partitions", "parts",
                "--data-cache", str(tmp_path / "cache"), "--output", str(tmp_path / "runs"))
    assert caught.value.code == 2 and "knn_policy='stock'" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [grid]


def test_fixed_celeba_readers_reject_conflicting_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    scripts = EXAMPLES.parent / "scripts"
    reviewer = runpy.run_path(str(scripts / "review_celeba_cv.py"))
    profiler = runpy.run_path(str(scripts / "profile_celeba_stages.py"))
    config = {"grid": {"knn_policy": "checked"}}
    (tmp_path / "configuration.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "comparison.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="knn_policy='stock'"):
        reviewer["_models_and_chunks"](config)
    with pytest.raises(ValueError, match="knn_policy='stock'"):
        profiler["_load_study"](tmp_path, tmp_path / "cache")


@pytest.mark.parametrize("script", ["celeba_default_study", "fashion_mnist_study"])
def test_fixed_default_studies_reject_conflicting_policy(tmp_path, monkeypatch, script):
    scripts = EXAMPLES.parent / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    module = runpy.run_path(str(scripts / (script + ".py")))
    conflict = {"knn_policy": "checked"}
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(conflict), encoding="utf8")
    with pytest.raises(ValueError, match="knn_policy"):
        module["initialize"](protocol, tmp_path / "run")
    with pytest.raises(ValueError, match="knn_policy"):
        module["_estimator"](conflict)
    if script == "celeba_default_study":
        with pytest.raises(ValueError, match="knn_policy"):
            module["expand_job"](conflict)
    assert not (tmp_path / "run").exists()
