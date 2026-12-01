# supervised-nmf 0.6.3

Version 0.6.3 lets the default NMF classifier use an inherited Joblib worker
count for eligible KNN tree queries. It also corrects predictions on the
fitted array for a specific cosine KNN configuration.

## Upgrading from 0.6.2

On Python runtimes with process-wide warning filters, a default
`NMFClassifier` using a stock Euclidean tree can now run a query that 0.6.2
rejected. For example, `joblib.parallel_config(n_jobs=2)` lets an eligible
query run in two Loky processes during prediction or calibration. The vote
still runs in the calling process. Explicit backend and shared-memory
settings take precedence. If the query raises `ConcurrentOperationError`
because its worker configuration cannot run safely, the default head can
use one worker under `joblib.parallel_config(backend="threading", n_jobs=1)`.
Changing the worker count can affect votes near a tie.
[Prediction state and diagnostics](https://github.com/cheng338/supervised-nmf/blob/v0.6.3/docs/api.md#prediction-state-and-diagnostics)

On scikit-learn 1.9.0 and 1.9.1, recheck predictions from supervised-nmf 0.6.2 if you
used brute-force cosine KNN with distance weighting, supplied the weights
or metric as a NumPy string scalar, and replaced either `predict` or
`predict_proba`. When the query was the same array used to fit the KNN, the
other method could receive a copy. For a zero training row, that could
change the self-distance and hence its label or probability. The stock
method now receives the fitted array in this case.

Finish an in-progress checkpointed study with its original package and
environment. For a new study after upgrading, use a fresh checkpoint path
or comparison directory.
[Resuming a calibration search](https://github.com/cheng338/supervised-nmf/blob/v0.6.3/docs/api.md#resuming-a-calibration-search)

## Cross-validation with scikit-learn

With `GridSearchCV` or `cross_val_score`, folds running in competing threads
can raise `ConcurrentOperationError`. By default, scikit-learn can record a
`NaN` for a failed fit or score. A grid search can then refit an estimator
even when some candidates have missing scores. For completed searches,
inspect every candidate's per-split test scores. If folds failed, rerun the
full search on the same folds with `error_score="raise"`, using serial
execution or separate Loky processes.
[Serial and process-based examples](https://github.com/cheng338/supervised-nmf/blob/v0.6.3/docs/api.md#cross-validation-with-scikit-learn)

## Environment checks and source tests

The source script `scripts/verify_snmf_environment.py` now reports
`estimator_checks_passed` and `pip_check_passed` in both its console summary
and its JSON receipt. If all six estimator checks pass but the command exits
with a failure, read `pip_check` and `pip_check_stderr` for the dependency
diagnostic. A conflict between other installed packages can cause this result.
[Tests and local builds](https://github.com/cheng338/supervised-nmf/blob/v0.6.3/README.md#tests-and-local-builds)

When you run the source tests with pytest, the timing lock defaults to the
session's temporary directory. Set `SUPERVISED_NMF_TIMING_LOCK` to use an
existing shared lock.
