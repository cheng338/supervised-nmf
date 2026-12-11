# supervised-nmf 0.6.6

Newly fitted KNN heads use one worker by default. Evaluation and calibration
reports now identify cases where a worker may have issued a warning that the
caller missed. These changes can affect which model a calibration search selects.

## Choosing KNN workers

`NMFClassifier(knn_n_jobs=1)` uses one KNN worker even inside a Joblib
context that requests several. CV folds and SPA projection have their own
worker settings. For two workers on an eligible stock Euclidean tree, fit
with `knn_n_jobs=2`. With ordinary Joblib settings the query uses Loky
processes. To let the application choose the count at prediction time, fit
with `knn_n_jobs=None` and select the process backend explicitly.

```python
from joblib import parallel_config
from supervised_nmf import NMFClassifier

model = NMFClassifier(knn_n_jobs=None).fit(X_train, y_train)
with parallel_config(backend="loky", n_jobs=2):
    labels = model.predict(X_test)
```

With `knn_n_jobs=None`, setting only Joblib's worker count can select threads
for a tree query. When Python warning filters are shared across threads, the
package can then raise `ConcurrentOperationError` before dispatch. For a
caller-supplied scikit-learn KNN, configure its own `n_jobs` parameter.

If you load an older `NMFClassifier` that lacks `knn_n_jobs`, the fitted KNN
keeps its saved worker count and the constructor parameter defaults to `None`
for cloning and refitting. Set `knn_n_jobs=1` before refitting to adopt the
new default. Cross-release model loading is unsupported. To reproduce an
older model, use the package and dependencies that created it.
[Model persistence](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#model-persistence)

<a name="concurrent-prediction-and-cross-validation-on-python-312"></a>

## Concurrent prediction and cross-validation

When `sys.flags.context_aware_warnings` is absent or false, Python warning
filters are shared across threads. A package call that needs the warning guard
raises `ConcurrentOperationError` if another thread owns it. The guard now
covers prediction method lookup and output conversion. An independent callback
or scikit-learn's threaded CV can still capture or suppress another thread's
warnings. A search can return finite scores and select a different model from
serial CV.

With context-aware warnings enabled, warning capture is local to the calling
context. In either mode, numerical libraries can share native thread limits.
A call that needs the package's native thread-limit guard can therefore raise
`ConcurrentOperationError` while another thread owns it, even with separate
estimators and one worker per prediction.

For independent requests in one process, use one application lock around
each entire operation, including installation and restoration of its warning
filters. For independent CV folds that can run in separate processes, use
Joblib's `loky` backend with a per-worker numerical thread limit and
`error_score="raise"`. Use serial CV when a scorer needs the caller's thread
or must update objects in the parent process. With `GridSearchCV(refit=True)`,
coordinate the final fit with other requests in the calling process.
[Shared-lock example](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#coordinating-independent-requests) ·
[Serial and Loky CV examples](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#cross-validation-with-scikit-learn)

## Reading evaluation and calibration reports

- **Worker warnings.** When SPA hands a projection block to a worker, or
  evaluation finds evidence that a BallTree may have evaluated a Python
  distance function in a worker process, the caller may miss warnings.
  An otherwise successful evaluation reports
  `provisional_worker_warning_coverage` and retains its metrics. For a direct
  SPA transform, use `with projection_warning_coverage() as coverage:` and
  read `coverage.incomplete` after the call. An identifiable
  older SPA training projection without a saved observation has `unknown`
  coverage. [SPA projection](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#spa-projection-execution)
- **Calibration selection.** A provisional fold keeps its measured score
  and disqualifies that candidate. If warning coverage disqualifies a
  full-data refit, the search tries the next qualified candidate. Even a
  perfect fold score can therefore accompany a training-majority fallback
  or, with `refit=False`, no selection. `provisional_score_leader` identifies
  the best candidate excluded solely for coverage when all its folds were
  scored. If no candidate qualifies, `coverage_selection_reason` explains
  whether missing coverage contributed. [Calibration and reporting](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#calibration-and-reporting)
- **Rowwise MU convergence.** At positive tolerance the solver counts rows
  that reach the iteration limit. A cap observed in an attributed held-out
  projection makes the evaluation `provisional_nonconvergence` even if the
  warning went elsewhere or a later projection converged. If wrapper or
  output-handling code could have discarded the capped projection, the report
  can instead mark `provisional_projection_attribution` and retain the
  metrics. [Fit and projection diagnostics](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#fit-diagnostics)
- **Pipelines and custom prediction.** After preprocessing, a supported
  pipeline can report the latest held-out projection when evaluation can
  trace the returned output to the fitted NMF. If the pipeline switches its
  stored estimator between calls, a successful evaluation can report
  `provisional_estimator_changed`. The `prediction_operation` field now
  distinguishes explicit combined prediction methods from a shared pass
  through the pipeline's preprocessing stages. [Evaluation outputs](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#evaluation-outputs)

New calibration checkpoints record warning coverage by phase. For an exact
`NMFClassifier`, they also record evidence of rowwise MU caps and warnings
observed during prediction, label conversion and scoring. The archive reader
checks these records against the reported fold status and selection. Older
archives retain their writer's qualification rules and the evidence it saved.
Finish an in-progress checkpointed search with its original package and use
a fresh checkpoint path after upgrading or changing the KNN worker settings.
[Reading a completed calibration result](https://github.com/cheng338/supervised-nmf/blob/v0.6.6/docs/api.md#reading-a-completed-calibration-result)

For changes introduced in the v0.6.5 tag since the v0.6.4 release, see the
[0.6.5 notes](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/releases/release-0.6.5.md).
