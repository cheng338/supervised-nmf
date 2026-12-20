"""Measure additional selected-setting fits after a CelebA study has completed.

These are separate profiling fits, not the original CV or final-fit timings.
The script calls the original fit/fit_transform/transform methods once, times
them with reversible wrappers, and requires exact saved validation predictions.
It never tunes parameters or opens the official test partition. Run alone:

    python scripts/profile_celeba_stages.py \
        --run runs/COMPLETED_RUN --data-cache data/CACHE --repeats 1

Authorship: Chang Cheng; instrumentation supports the classification package
derived from Chang Cheng's dissertation and original scripts.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import NMF, PCA
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from supervised_nmf.classifier import NMFClassifier
from supervised_nmf import classifier as classifier_module
from supervised_nmf import evaluation as evaluation_module
from supervised_nmf.decomposition import FeatureSPA
from supervised_nmf.evaluation import (
    _SerialTimingError, _check_serial_workers, _diagnostics, _digest, _nonconverged, _timing_study_lock, _warning_records,
    comparison_models, data_fingerprint, evaluate_classifier,
    new_run_directory, provenance, write_json,
)
from supervised_nmf.screening import BinaryScreening
from supervised_nmf.study import _runtime_identity as _calibration_runtime, _time_study_fit

_SOURCE_SHA256_AT_IMPORT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


ATTRIBUTES = ("Smiling", "Wearing_Necktie")
STAGES = (
    "screening_fit_seconds", "decomposition_fit_seconds",
    "training_projection_seconds", "classifier_fit_seconds",
    "screening_prediction_seconds", "decomposition_projection_seconds",
    "classifier_prediction_seconds",
)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_receipt(path):
    receipt = _read_json(path)
    if receipt.get("sha256") != _digest(receipt.get("payload")):
        raise ValueError(f"Checksum mismatch: {path}")
    return receipt["payload"]


def _runtime_identity(environment):
    keys = ("user_api", "internal_api", "prefix", "filepath", "version",
            "threading_layer", "architecture")
    libraries = [{key: lib.get(key) for key in keys}
                 for lib in environment["threadpools"]]
    return {"python": environment["python"], "platform": environment["platform"],
            "versions": environment["versions"],
            "numerical_runtime": sorted(libraries, key=lambda x: x.get("filepath") or "")}


def _package_root():
    return str(Path(classifier_module.__file__).resolve().parents[1])


@contextmanager
def _cv_worker_imports():
    """Let clean workers import the coordinator's exact estimator sources."""
    # A caller can have imported an installed wheel before loading these
    # scripts. Spawn copies sys.path, not sys.modules. The checkpoint binds
    # absolute implementation paths as well as file contents.
    with patch.object(sys, "path", [_package_root(), *sys.path]):
        yield


def _cv_runtime_matches(identity, estimator, candidates):
    """Check the live runtime and all copies of the checked KNN decision."""
    expected = _calibration_runtime(estimator, 1, candidates)
    if _digest(identity.get("runtime")) != _digest(expected):
        return False
    for record in (identity, identity["calibration"]):
        if (("knn_decision" in record) != ("knn_decision" in expected)
                or _digest(record.get("knn_decision")) != _digest(expected.get("knn_decision"))):
            return False
    return True


class _StageProfiler:
    """Serial-only instrumentation; restore every class method even on failure.

    No coordinates are recomputed: in particular PCA Pipeline training retains
    its original fit_transform result. Timings surround the unchanged methods.
    Components are nested within total fit/predict and must not be added to them.
    """

    def __init__(self, *, knn_control=False):
        self.phase = "fit"
        self.seconds = dict.fromkeys(STAGES, 0.0)
        self.calls = dict.fromkeys(STAGES, 0)
        self._stack = ExitStack()
        self._knn_control = knn_control

    def _wrap(self, owner, method, stages, *, include=None):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            stage = stages.get(self.phase)
            if stage is None or (include is not None and not include(args)):
                return original(*args, **kwargs)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.seconds[stage] += time.perf_counter() - start
                self.calls[stage] += 1

        self._stack.enter_context(patch.object(owner, method, timed))

    def _wrap_nmf_projection(self, name):
        # Replacing NMF.transform changes MU eligibility and therefore policy.
        # Observe the classifier's existing dispatch boundary instead. SPA/PCA
        # retain their own wrappers; no transform is performed a second time.
        self._wrap(classifier_module, name, {"fit": "training_projection_seconds",
                                            "prediction": "decomposition_projection_seconds"},
                   include=lambda args: type(args[0]) is NMF)

    def _observe_nmf_head(self):
        # Checked prediction verifies native sklearn methods. Replacing them
        # can also change whether stock calls reuse the probability query.
        # Observe the package's own fit clock and joint prediction scope.
        fit = NMFClassifier._fit_impl
        labels = classifier_module._label_values
        query = classifier_module._head_query_scope

        @wraps(fit)
        def timed_fit(model, X, y, prepared_selector=None):
            if self.phase != "fit" or prepared_selector is not None:
                return fit(model, X, y, prepared_selector)
            # Public fit enters the classifier stage at label conversion.
            # Only a failed fit needs this fallback, as it clears fit_times_.
            started = None

            @wraps(labels)
            def begin_head(values):
                nonlocal started
                started = time.perf_counter()
                return labels(values)

            with patch.object(classifier_module, "_label_values", begin_head):
                try:
                    result = fit(model, X, y, prepared_selector)
                except BaseException:
                    if started is not None:
                        self.seconds["classifier_fit_seconds"] += time.perf_counter() - started
                        self.calls["classifier_fit_seconds"] += 1
                    raise
            self.seconds["classifier_fit_seconds"] += model.fit_times_["classifier"]
            self.calls["classifier_fit_seconds"] += 1
            return result

        @wraps(query)
        @contextmanager
        def timed_query(*args, **kwargs):
            with query(*args, **kwargs) as scope:
                if self.phase != "prediction":
                    yield scope
                    return
                start = time.perf_counter()
                try:
                    yield scope
                finally:
                    self.seconds["classifier_prediction_seconds"] += time.perf_counter() - start
                    self.calls["classifier_prediction_seconds"] += 1

        self._stack.enter_context(patch.object(NMFClassifier, "_fit_impl", timed_fit))
        self._stack.enter_context(patch.object(classifier_module, "_head_query_scope", timed_query))

    def __enter__(self):
        try:
            self._wrap(BinaryScreening, "fit_transform", {"fit": "screening_fit_seconds"})
            self._wrap(BinaryScreening, "transform", {"prediction": "screening_prediction_seconds"})
            # NMFClassifier fits SPA's anchor/basis first, then projects training
            # observations separately. Wrapping fit_transform would miss that
            # fit and, for direct transformer use, include projection in the
            # factorization timer. CD/MU and PCA retain fit_transform training.
            for cls, method in ((NMF, "fit_transform"), (FeatureSPA, "fit"),
                                (PCA, "fit_transform")):
                self._wrap(cls, method, {"fit": "decomposition_fit_seconds"})
                if cls is not NMF:
                    self._wrap(cls, "transform", {"fit": "training_projection_seconds",
                                                  "prediction": "decomposition_projection_seconds"})
            for name in ("transform_mu", "transform_mu_rowwise"):
                self._wrap_nmf_projection(name)
            if self._knn_control:
                self._wrap(KNeighborsClassifier, "fit", {"fit": "classifier_fit_seconds"})
                self._wrap(evaluation_module, "run_knn_query", {"prediction": "classifier_prediction_seconds"},
                           include=lambda args: type(args[0]) is KNeighborsClassifier and args[1] == "predict_proba")
            else:
                self._observe_nmf_head()
            self._wrap(DummyClassifier, "fit", {"fit": "classifier_fit_seconds"})
            self._wrap(DummyClassifier, "predict_proba", {"prediction": "classifier_prediction_seconds"})
            self._wrap(DummyClassifier, "predict", {"prediction": "classifier_prediction_seconds"})
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


def _supported(estimator):
    if type(estimator) in (NMFClassifier, KNeighborsClassifier, DummyClassifier):
        return
    if type(estimator) is Pipeline and estimator.memory is None:
        steps = [type(step) for _, step in estimator.steps]
        if steps in ([BinaryScreening, KNeighborsClassifier],
                     [BinaryScreening, PCA, KNeighborsClassifier]):
            return
    raise TypeError("Profiling supports only the unchanged comparison_models estimators.")


def _compare_predictions(reference, reproduced):
    fields = ("sample_ids", "true_labels", "predicted_labels", "positive_class_probability")
    comparisons = {field: field in reference and field in reproduced
                           and np.array_equal(np.asarray(reference[field]),
                                              np.asarray(reproduced[field]))
                   for field in fields}
    probability_error = None
    if (reference.get("positive_class_probability") is not None
            and reproduced.get("positive_class_probability") is not None):
        old = np.asarray(reference["positive_class_probability"])
        new = np.asarray(reproduced["positive_class_probability"])
        if old.shape == new.shape:
            probability_error = float(np.max(np.abs(old - new), initial=0.0))
    return {"exact_match": all(comparisons.values()), "fields": comparisons,
            "max_absolute_probability_difference": probability_error}


def _expected_stages(estimator):
    expected = {"classifier_fit_seconds", "classifier_prediction_seconds"}
    if isinstance(estimator, NMFClassifier):
        expected.update(("decomposition_fit_seconds", "decomposition_projection_seconds"))
        if estimator.screening != "none":
            expected.add("screening_fit_seconds")
        if estimator.solver == "spa" or estimator.training_coordinates == "transform":
            expected.add("training_projection_seconds")
    elif isinstance(estimator, Pipeline):
        expected.update(("screening_fit_seconds", "screening_prediction_seconds"))
        if "pca" in estimator.named_steps:
            expected.update(("decomposition_fit_seconds", "decomposition_projection_seconds"))
    return expected


def profile_selected_estimator(estimator, X, y, Xv, yv, *, reference, sample_ids):
    """Profile one additional fit; retain failures and verify saved predictions.

    This helper is also exercised by the tiny fixture check. Native libraries
    are held to one thread; no multiprocessing or model selection occurs here.
    """
    _supported(estimator)
    _check_serial_workers(estimator)
    model = clone(estimator)
    record = {"status": "failed", "exact_prediction_match": False,
              "timing": {"total_fit_seconds": None, "prediction_seconds": None},
              "fit_warnings": [], "evaluation": None}
    caught = []
    with _StageProfiler(knn_control=type(model) in (KNeighborsClassifier, Pipeline)) as meter:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _time_study_fit(model, X, y, record, profile=True)
            record["diagnostics"] = _diagnostics(model)
            if _nonconverged(model, caught):
                record["status"] = "nonconverged"
                record["reason"] = "Additional profiling fit did not converge; no validation prediction made."
            else:
                meter.phase = "prediction"
                evaluation = evaluate_classifier(model, Xv, yv, threads=1, sample_ids=sample_ids,
                                                 _serial_timing=record.setdefault("prediction_execution", {}))
                record["evaluation"] = evaluation
                record["timing"]["prediction_seconds"] = evaluation.get("prediction_seconds")
                if evaluation["status"] != "valid":
                    record["status"] = ("nonconverged" if evaluation["status"] == "provisional_nonconvergence"
                                        else "failed")
                    record["reason"] = "Additional profiling prediction was not numerically valid."
                else:
                    check = _compare_predictions(reference["predictions"], evaluation["predictions"])
                    record["reproducibility"] = check
                    record["exact_prediction_match"] = check["exact_match"]
                    record["status"] = "valid" if check["exact_match"] else "prediction_mismatch"
        except _SerialTimingError:
            raise
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error))
        finally:
            record["fit_warnings"] = _warning_records(caught)
            record["timing"].update(meter.seconds)
            # A stage absent from the method is zero. A required stage never
            # reached after an earlier failure is unavailable, rather than zero.
            for stage in _expected_stages(model):
                if meter.calls[stage] == 0:
                    record["timing"][stage] = None
            record["instrumented_method_calls"] = meter.calls
    return record


def _load_study(run, cache):
    if not (run / "comparison.json").exists():
        raise ValueError("The main study is incomplete: comparison.json must exist before profiling.")
    configuration = _read_json(run / "configuration.json")
    if configuration["grid"].get("knn_policy", "stock") != "stock":
        raise ValueError("This fixed CelebA study requires knn_policy='stock'.")
    main = _read_json(run / "comparison.json")
    manifest = _read_json(cache / "manifest.json")
    original_environment = _read_json(run / "provenance.json")
    current_environment = provenance(1)
    if (configuration.get("final_workers", 1) != 1
            or configuration.get("final_native_threads", configuration["threads"]) != 1):
        raise ValueError("This profiler requires final fits performed with one worker and one native thread.")
    if main.get("official_test_loaded") is not False or manifest.get("official_test_loaded") is not False:
        raise ValueError("Only development studies that did not load official test data are supported.")
    if _digest(manifest) != configuration["data_manifest_sha256"] or manifest != _read_json(run / "data.json"):
        raise ValueError("Data cache manifest differs from the completed study.")
    if current_environment["source_sha256"] != configuration["source_sha256"]:
        raise ValueError("Package source changed since the main study; profiling would not reproduce it.")
    if _runtime_identity(current_environment) != _runtime_identity(original_environment):
        raise ValueError("Python, package, platform, or numerical runtime differs from the main study.")
    main_script = ROOT / "examples" / "celeba_parameter_study.py"
    if hashlib.sha256(main_script.read_bytes()).hexdigest() != configuration["script_sha256"]:
        raise ValueError("The original study script changed since the main study.")
    if set(main["attributes"]) != set(ATTRIBUTES):
        raise ValueError("The completed study must contain both declared CelebA attributes.")
    models = comparison_models(random_state=configuration["seed"], max_iter=configuration["grid"]["max_iter"],
                               tol=configuration["grid"]["tol"], knn_policy="stock")
    matrices, labels = {}, {}
    for split, partition in (("train", 0), ("validation", 1)):
        if manifest["splits"][split]["metadata"]["partition_code"] != partition:
            raise ValueError(f"Unexpected official partition for {split}.")
        X = np.load(cache / f"{split}-X.npy", mmap_mode="r", allow_pickle=False)
        ids = manifest["splits"][split]["image_ids"]
        if len(ids) != len(X) or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid image IDs for {split}.")
        matrices[split] = X
        for attribute in ATTRIBUTES:
            y = np.load(cache / f"{split}-{attribute}-y.npy", allow_pickle=False)
            expected = manifest["splits"][split]["attributes"][attribute]["data_sha256"]
            if len(y) != len(X) or data_fingerprint(X, y) != expected:
                raise ValueError(f"Cache fingerprint mismatch for {split}/{attribute}.")
            labels[split, attribute] = y
    if set(manifest["splits"]["train"]["image_ids"]) & set(manifest["splits"]["validation"]["image_ids"]):
        raise ValueError("Training and validation image IDs overlap.")
    jobs, skipped = [], []
    for attribute in ATTRIBUTES:
        if set(main["attributes"][attribute]["models"]) != set(models):
            raise ValueError(f"The completed study has missing or unknown methods for {attribute}.")
        for method, (estimator, _) in models.items():
            selected = main["attributes"][attribute]["models"][method]
            receipt = _read_receipt(run / attribute / method / "development-evaluation.json")
            if selected != receipt or receipt.get("run_identity") != _digest(configuration):
                raise ValueError(f"Completed result differs from its original receipt: {attribute}/{method}.")
            params = receipt.get("selected_parameters")
            if receipt.get("is_fallback") is not False or receipt["evaluation"]["status"] != "valid" or params is None:
                skipped.append({"attribute": attribute, "method": method,
                                "reason": "Main study result is invalid, held, or a fallback.",
                                "original_status": receipt["evaluation"]["status"]})
                continue
            calibration = _read_json(run / attribute / method / "calibration-summary.json")
            if params != calibration["selected_parameters"]:
                raise ValueError(f"Selected parameters differ from calibration: {attribute}/{method}.")
            if params.get("knn_policy", "stock") != "stock":
                raise ValueError("Selected parameters conflict with the study's fixed knn_policy='stock'.")
            # Attribute-specific winners must own separate unfitted estimators;
            # setting the second attribute must not change an earlier job.
            estimator = clone(estimator).set_params(**params)
            reference = receipt["evaluation"]
            if reference["data_sha256"] != manifest["splits"]["validation"]["attributes"][attribute]["data_sha256"]:
                raise ValueError(f"Validation fingerprint mismatch: {attribute}/{method}.")
            predictions = reference["predictions"]
            if (predictions["sample_ids"] != manifest["splits"]["validation"]["image_ids"]
                    or not np.array_equal(np.asarray(predictions["true_labels"]), labels["validation", attribute])):
                raise ValueError(f"Validation row ordering differs: {attribute}/{method}.")
            jobs.append((attribute, method, estimator, receipt))
    return configuration, main, manifest, current_environment, matrices, labels, jobs, skipped


def profile_study(run, cache, *, output=None, repeats=1):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    run, cache = Path(run).resolve(), Path(cache).resolve()
    configuration, main, manifest, environment, matrices, labels, jobs, skipped = _load_study(run, cache)
    destination = new_run_directory(output or run / "profiles", "celeba-stage-profile")
    report = {"author": "Chang Cheng", "role": "additional_selected_setting_profiling_fits",
              "status": "running", "source_run": str(run), "source_run_identity": _digest(configuration),
              "source_configuration": configuration, "data_cache": str(cache),
              "data_manifest_sha256": _digest(manifest), "provenance": environment,
              "profiler_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "original_comparison_sha256": hashlib.sha256((run / "comparison.json").read_bytes()).hexdigest(),
              "repeats_requested": repeats, "workers": 1, "native_threads": 1,
              "official_test_loaded": False, "tuning_complete": False, "defaults_frozen": False,
              "original_calibration_call_wall_seconds": main.get("calibration_call_wall_seconds"),
              "original_cv_wall_seconds_cumulative": main.get("cv_wall_seconds_cumulative"),
              "records": [], "skipped": skipped,
              "timing_notes": [
                  "Every record is an additional profiling fit, excluded from original CV and final-fit costs.",
                  "Original selected parameters are reused; validation predictions verify reproduction only.",
                  "Components are nested within total fit/prediction; do not add components to those totals.",
                  "Zero decomposition means the method has no MF/PCA; screening-only and raw KNN have none.",
                  "Screening fit wraps original fit_transform; SPA decomposition wraps fit, and CD/MU/PCA wrap fit_transform.",
                  "NMF classifier stages use the fitted classifier timer and the joint query after projection.",
                  "Raw and pipeline KNN controls time the native fit and the probability query.",
                  "Prediction time is evaluate_classifier's joint labels/probabilities operation, excluding metrics.",
                  "NMF prediction column slicing is in total prediction but not screening_prediction_seconds.",
                  "Wrapping methods adds small measurement overhead; these serial fits differ from parallel CV load.",
                  "Separate repeats are timing/numerical checks with the same seed, not statistical replications.",
              ]}
    write_json(destination / "profiling.json", report)
    try:
        for attribute, method, estimator, original in jobs:
            for repeat in range(repeats):
                if provenance(1)["source_sha256"] != configuration["source_sha256"]:
                    raise ValueError("Package source changed during profiling; remaining fits are held.")
                record = profile_selected_estimator(
                    estimator, matrices["train"], labels["train", attribute], matrices["validation"],
                    labels["validation", attribute], reference=original["evaluation"],
                    sample_ids=manifest["splits"]["validation"]["image_ids"])
                record.update(attribute=attribute, method=method, repeat=repeat,
                              selected_parameters=original["selected_parameters"],
                              original_result_sha256=_digest(original),
                              original_study_timings={
                                  "tuning_compute_seconds": original.get("tuning_compute_seconds"),
                                  "final_fit_seconds": original.get("final_fit_seconds"),
                                  "prediction_seconds": original["evaluation"].get("prediction_seconds")})
                report["records"].append(record)
                write_json(destination / "profiling.json", report)
                print(f"{attribute}/{method} repeat {repeat + 1}: {record['status']}", flush=True)
        report["status"] = "complete"
        report["all_profiled_predictions_match"] = (bool(report["records"])
                                                    and all(r["status"] == "valid" for r in report["records"]))
    except BaseException as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(destination / "profiling.json", report)
    print(f"Additional profiling fits saved: {destination.resolve()}", flush=True)
    return destination, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed CelebA parameter-study run.")
    parser.add_argument("--data-cache", type=Path, required=True, help="The exact fingerprinted cache used by the study.")
    parser.add_argument("--output", type=Path, help="Parent for a new unique directory; defaults to RUN/profiles.")
    parser.add_argument("--repeats", type=int, default=1, help="Additional same-seed profiling fits per valid method.")
    args = parser.parse_args()
    with _timing_study_lock():
        _, report = profile_study(args.run, args.data_cache, output=args.output, repeats=args.repeats)
    if not report["all_profiled_predictions_match"]:
        raise SystemExit("Profiling finished with numerical failures or prediction mismatches; inspect profiling.json.")


if __name__ == "__main__":
    main()
