# Upgrading to 0.7.0

**Stock KNN remains the default.** This version introduces a choice of voting
rules and warns about a possible future change. The public warning period
begins when this release reaches users. The plan calls for at least one
complete minor release series with warnings and a separate decision before
any change to the default.

## Choosing a KNN policy

Omitting `knn_policy` or passing `None` keeps stock voting and emits a
`FutureWarning` when fitting or calibrating a KNN model. This version
adds a safeguard for extreme queries. Rounding in stock distances or votes
can still change predictions and the selected neighborhood size on other
queries.

* Choose `knn_policy="checked"` before calibration for direct KNN models.
  Use the outer classifier with uniform or distance weights and
  `knn_n_jobs=1`. Parallel SPA projection remains available.
* Use `knn_policy="auto"` for a grid that combines KNN and other classifier
  families. Only KNN candidates use checked voting.
* Choose `knn_policy="stock"` to retain the previous rule without a warning,
  including for callable weights, inherited or parallel neighbor workers and
  wrapped KNN in package calibration or evaluation. Callable weights use
  native voting without the extreme-query safeguard.

Checked voting uses the stored coordinates after any scaling. Training order
breaks exact cutoff ties, so reordering the training rows can change a
prediction. A strict winner can have a displayed probability of 0.5.
Held-out accuracy can rise or fall even after retuning. Compare the two
policies on representative data kept out of calibration and fitting.
Repeated predictions can cost more, especially with distance weights.
See [the API guide](../api.md#checked-knn) for examples and numerical limits.

Omission and explicit `knn_policy=None` both use the default of the release
that performs the next fit, including after loading or cloning. Pin a policy
explicitly to preserve that choice for future fits. Changing a constructor
parameter leaves the current fitted decision rule in place.
To migrate, start a fresh calibration in a new checkpoint directory and
refit. Keep the original software and records for historical studies. A loadable
model from before KNN policies retains stock voting. Cross-version loading is
not guaranteed.

## Locating implicit KNN calls

When Python provides the call stack, the warning points to the first caller
outside supervised-nmf. This can be a wrapper. A warning filter limited to
the package module can miss it. Match `FutureWarning` and the message prefix
`^Implicit stock KNN` across modules. A hidden fit can trigger a late warning
after results have been saved. See the [filter example](../api.md#classifier-heads).

## Refitting and recalibrating

Use a new checkpoint directory when upgrading, even if you keep stock voting.
Review the following changes before comparing results with an older run.

* **SPA and nonnegative least squares.** Refit to apply corrections to the
  basis and training coordinates. Projection checks can also change coordinates
  for existing bases. Nearly dependent columns or tiny coefficients can
  require extra computation. Unresolved numerical failures can raise
  `FloatingPointError`. For an SPA model with a linear SVM, run the
  [refit diagnostic](../spa-refit.md) on the training data. Evaluate the
  final model separately on representative held-out data.
* **Linear SVM.** [Recovery](../api.md#linear-svm-qualification) can correct
  cancellation in the residual and now
  covers more tall designs with up to 128 parameters. A corrected fit can
  qualify where calibration previously used a fallback. New checkpoints use
  [SVM evidence version 5](../api.md#selection-objective-and-report-fields).
* **Calibration.** Parallel SPA searches check warning coverage when setting
  up workers and reading transferred arrays. Incomplete coverage can leave
  scores provisional. Searches also check saved scores more strictly and
  preserve column names in more pipelines. These changes can affect which
  model wins. See [calibration workers](../api.md#calibration-workers).
* **Wrapped or sampled estimators.** Package calibration can reject a sampler
  when its settings do not establish which KNN policy it will produce.
  Specify finite choices when possible and check the resulting sampling
  probabilities. Pin stock voting for wrapped KNN estimators.

## Rolling back

Restore the original environment, model and run directory together. Use
separate directories when testing an upgrade. Even a stock fit can give
different predictions across versions because the extreme-query safeguard
was added after 0.6.8.

Version 0.6.8 cannot load a fitted checked model. Newly saved models with
`knn_policy="checked"` or `"auto"` also require a policy-aware reader, even
when the current fit is stock, uses another classifier or has yet to run.
Files saved or re-saved with older software can lack that protection.
Version 0.6.8 can silently lose a pending policy when cloning or refitting
such an object. It may also display a newer CV report without verifying checked
voting. Inspect completed reports with the software that wrote them.
A readable report does not establish that a search can resume.
