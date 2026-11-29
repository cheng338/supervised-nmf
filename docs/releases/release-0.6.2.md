# supervised-nmf 0.6.2

Version 0.6.2 protects warning delivery and native thread settings during
concurrent calls. It also adds names for fitted NMF coordinates, identifies the
positive class in evaluation summaries, and clarifies how to supply custom
calibration folds. It uses the same dependency requirements as 0.6.1.

## Upgrading from 0.6.1

An overlapping call can now raise `supervised_nmf.ConcurrentOperationError`,
a subclass of `RuntimeError`. This can happen even with two separate estimators
in the same Python process. If another thread holds the warning or native
thread-limit state that the call needs, retry after the other call finishes.
For applications that must serve simultaneous requests, use separate processes
and set a numerical-thread budget for each worker.

On Python configurations with process-wide warning filters, a KNN query can
also raise this exception if its own workers would conflict or the package
cannot determine how the query will run. In that case, waiting alone does not
resolve the problem. Set `n_jobs=1` on a stock fitted KNN head, or on the KNN
estimator supplied to calibration. For a default head that inherits its worker
count from Joblib, run the call inside
`joblib.parallel_config(backend="threading", n_jobs=1)`. The caller chooses
whether to change worker count because doing so can change a vote near a tie.
If you change the worker count or Joblib backend for a checkpointed search,
use a fresh checkpoint file or directory so every fold runs under the new
settings. After temporary contention, you can resume an eligible checkpoint
with the original settings.
See [prediction state and diagnostics](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/docs/api.md#prediction-state-and-diagnostics)
for the supported parallel paths and pipeline cases.

Finish a checkpointed study with the original package and environment. For a
new study after upgrading, use a fresh checkpoint path or comparison directory.
See [resuming a calibration search](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/docs/api.md#resuming-a-calibration-search).

If you evaluated a pipeline with in-place preprocessing on a writable NumPy
array in 0.6.1, recompute affected reports from the original validation data.
For example, `StandardScaler(copy=False)` could transform the array once for
labels and again for probabilities. Even with correct labels, AUROC and
average precision could be wrong, and the report could fingerprint the
modified data. A later model evaluated on the same array could also receive
modified values.

If you used a narrow NumPy integer such as `np.int8(127)` for `n_neighbors`
with distance-weighted KNN, recheck 0.6.1 evaluation labels and label-based
metrics for close votes. The calculation used to decide when a vote needed
native prediction could overflow. In the reproduced tie this changed the
reported labels even though the probabilities were correct.

## Working with coordinates, reports and folds

- Call `model.get_feature_names_out()` on a fitted `NMFClassifier` to label
  the columns of its NumPy transform. For example, two components produce
  `nmfclassifier0` and `nmfclassifier1` for SPA, CD and MU. These names
  identify coordinate positions within that fit. [Input columns and output names](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/docs/api.md#input-columns)
- `format_evaluation_summary` names the class used for ranking metrics, such
  as average precision, when the report records it. If the fitted decision
  threshold applies to the other class, the summary also gives its label and
  cutoff. [Evaluation outputs](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/docs/api.md#evaluation-outputs)
- In `build_cv_folds` and the three calibration searches, `cv` takes an
  integer count of at least two. To reuse a custom splitter, materialize
  `folds = list(splitter.split(X, y, groups))` once. Pass `folds=folds`,
  `cv=len(folds)` and `groups=groups` to calibration so it can check that
  each group stays on one side of every split. If you supply a split iterator
  directly and another thread owns the warning guard, calibration raises
  `ConcurrentOperationError` before consuming it. You can retry with the same
  iterator after the other call finishes. [Grouped-fold example](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/docs/api.md#groups-folds-and-sample-identifiers)

The quick start now compares the default model with KNN on the same screened
features and held-out observations. The bundled third-party notices identify
the scikit-learn convergence guidance and NMF input-validation code used by
the package. [Quick-start comparison](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/README.md#compare-with-screened-knn) · [Third-party notices](https://github.com/cheng338/supervised-nmf/blob/v0.6.2/THIRD_PARTY_NOTICES)
