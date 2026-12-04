# supervised-nmf 0.6.5

Version 0.6.5 improves held-out evaluation of NMF classifiers inside
scikit-learn pipelines and refitted searches. It also fixes SPA transform
delegation and supports more installations for parallel KNN tree queries.

## Reading evaluation reports

When a supported `Pipeline`, `GridSearchCV` or `RandomizedSearchCV` delegates
prediction to a fitted `NMFClassifier`, `evaluate_classifier` reports the
fitted classifier's convergence and iteration count. For example, if a
winning logistic head reached its iteration limit with a convergence warning,
the held-out report marks its metrics `provisional_nonconvergence`. Fit times
for the winning NMF describe its own fit and exclude the search's CV time.

After preprocessing, `format_evaluation_summary` shows the final NMF's
recorded fit convergence, warnings and stage times. When the fitted decision
threshold applies to a different class from the one used for ranking, the
summary identifies the threshold and its class.

Feature indices follow the columns each estimator saw. With a passthrough
pipeline they refer to the evaluation input. After supported preprocessing,
such as PCA or column selection, the NMF's indices appear under
`diagnostics["final_estimator"]`. A leading `BinaryScreening` step named
`screen` can report its selection in the original columns.

If a search template runs custom code while scikit-learn reads its tags, a
successful report can describe the stored fit under
`diagnostics["refitted_estimator"]`. When the evaluator observes a change of
winner between public calls, it keeps the predictions and metrics with status
`provisional_refit_changed`. A screen marked
`raw_selection_scope="stored_at_public_call_boundaries"` identifies the mask
observed at those boundaries. A callback can change that mask temporarily.
[Evaluation outputs](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/api.md#evaluation-outputs)

## Custom transforms and prediction callbacks

If a classifier or KNN callback performs another transform during prediction,
evaluation and calibration retain diagnostics for the projection used by the
classifier. A custom predictor that returns an earlier successful prediction
after catching a later error can retain the earlier projection's diagnostics.
The API guide describes how overrides can report their own diagnostics.
[Prediction state and diagnostics](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/api.md#prediction-state-and-diagnostics)

For SPA, `NMFClassifier.fit_transform` calls the fitted estimator's transform
when it has been replaced, including when it belongs to a different
classifier. This also applies when `fit` itself returns a different estimator.
Standard SPA fits still return an independent copy of the training coordinates.
When prediction uses a borrowed transform, the classifier that receives the
coordinates also validates its own fitted class labels.
[Fitting and transforming together](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/api.md#fitting-and-transforming-together)

## Parallel KNN and input validation

On Python interpreters with process-wide warning filters, an eligible KNN
tree query can now use an inherited Joblib worker count when NumPy or SciPy
warning classes come from an absolute `PYTHONPATH` entry or a base
interpreter's enabled user site. The caller and worker must resolve the
packages to the same files. If the import path is ambiguous or a NumPy
floating-point error handler is registered, use a single KNN worker.
[KNN worker settings](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/api.md#prediction-state-and-diagnostics)

When training data contain negative features and more than two recognizable
classes, `NMFClassifier` and `BinaryScreening` identify both problems in
one error message. This applies to ordinary integer, integral floating-point
and text labels. For custom label objects, the error identifies the negative
features without comparing those objects.

## Upgrading from 0.6.4

The minimum scikit-learn version remains 1.9.0. The fixed-basis MU check for
an underflowing denominator applies to 1.9.0 and 1.9.1. On other versions,
ordinary batch MU projection calls the fitted estimator's `transform`.

Finish an in-progress checkpointed study with its original package and
environment. For a new study after upgrading, use a fresh checkpoint path
or comparison directory.
[Resuming a calibration search](https://github.com/cheng338/supervised-nmf/blob/v0.6.5/docs/api.md#resuming-a-calibration-search)
