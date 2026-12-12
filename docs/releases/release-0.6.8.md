# supervised-nmf 0.6.8

Start a fresh calibration search when upgrading. Version 0.6.8 changes
which fits can qualify for selection and what the checkpoint records.
Keep the original software and checkpoints to reproduce an earlier study.

## Linear SVM fits

New estimators use `svm_policy="recover"`. For a binary primal linear SVM,
the classifier checks the fitted coefficients on the training data. If
the checks detect a problem, the classifier can try a bounded correction
and verify it against the same training objective. The correction can
change margins and labels. It does not guarantee higher test accuracy.

Use `svm_policy="direct"` to keep the native coefficients. Both policies
can flag a fit and exclude it from selection. Inspect `svm_diagnostics_`
after fitting. Keep input units consistent and tune `svm_C` on training
folds when changing units or policy. See [linear SVM qualification](../api.md#linear-svm-qualification)
and [model persistence](../api.md#model-persistence).

## Parallel SPA calibration

Eligible parallel SPA projections now run in workers owned by the search.
A warning from an earlier job in the application's worker pool can no
longer disqualify a candidate in that search. Calibration also recognizes
the verified threadpoolctl 3.7.0 discovery code when its reported patch
number differs. A genuine convergence warning or incomplete warning
coverage still prevents qualification.

For a resumable search over several KNN neighbor counts, see the
[shared KNN example](../../examples/shared_knn_tuning.py).

## CD and MU diagnostics

If factorization or projection produces nonfinite values, the classifier
raises `FloatingPointError` at the failing stage. When squaring a residual
overflows, a scaled norm can recover a finite reconstruction error for CD,
fixed-iteration MU with zero tolerance, or a separate training reprojection.
For MU with positive tolerance, a nonfinite joint error still fails the
fit because the error enters the stopping rule.

The [CD and MU input units](../api.md#cd-and-mu-input-units) introduced
in [0.6.7](release-0.6.7.md) remain the default.

## Supplied folds

If you omit `cv` and supply fewer than two splits, the error now reads
`folds must contain at least two splits.` The minimum remains two.
