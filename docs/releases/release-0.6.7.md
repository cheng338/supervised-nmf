# supervised-nmf 0.6.7

Version 0.6.7 changes the default input units for coordinate descent (CD)
and multiplicative updates (MU). It also lets calibration use warning
observations from eligible SPA projection workers and infers the fold count
when callers supply their own splits.

## Using scikit-learn 1.10

When evaluating a distance-weighted cosine KNN on its fitted array, the
evaluator preserves the fitted estimator's predictions, including for a
zero row. Calibration also recognizes the new default for
`Pipeline.transform_input` when only the training matrix and labels are
supplied. Custom fit callbacks on scikit-learn 1.10 must inherit from
`sklearn.callback.FitCallback`. The logistic comparison pipelines forward
requested validation data to their fit callbacks. See the
[compatibility notes](../compatibility.md) for the effect of scikit-learn's
deprecation of explicit logistic `C` settings.

## Upgrading a CD or MU analysis

New CD and MU classifiers use `nmf_input_scaling="training_mean"`. After
screening, each fit computes one arithmetic mean across all entries of the
selected training matrix. The solver divides every selected feature by that
same value. Validation and prediction reuse the fitted mean. Consequently,
when screening selects the same features, multiplying all observations by
one positive constant gives the same solver inputs in exact arithmetic.
Floating-point rounding can still affect the fit. SPA uses raw inputs.

The change of units can alter the NNDSVDa initialization, iteration count,
coordinates and predictions on an existing dataset. To adopt the new
default, rerun calibration on training data in a fresh checkpoint directory
before fitting the final model. To keep the input units used in 0.6.6, set
`nmf_input_scaling="raw"` before fitting or tuning. To reproduce an archived
study, use its recorded source, dependencies, splits and configuration.
[CD and MU input units](../api.md#cd-and-mu-input-units)

Pass observations in their original units to the classifier's `transform`
and `predict` methods. Its `selected_components_`, `components_` and
reconstruction errors use the original feature units. The nested
`decomposition_` retains the solver's units. For direct use of its
`transform`, divide the selected features by `nmf_input_scale_`. To return
its inverse transform to the original units, multiply the reconstruction by
that scale. [Numerical reproducibility](../compatibility.md#cdmu-numerical-reproducibility)

## SPA calibration with projection workers

A fold or full-data refit can now qualify when every dispatched SPA
projection block returns a clean convergence-warning observation and the
other selection criteria pass. Calibration records this result as
`worker_observed`. If required coverage is incomplete or unknown, an
otherwise valid fold keeps its score and remains ineligible. An otherwise
successful refit with incomplete coverage advances the search to the next
qualified candidate.

The observation covers warnings delivered to the worker during the
projection block. Python can suppress a repeated warning before delivery,
so serial calibration can reject a refit that qualifies with process
workers. To observe projection warnings in the calling process, set
`projection_workers=1` for every SPA candidate, including the final refit.
With multiple workers, very small projection blocks can slow calibration
because the warning checks recur for each block.
[Selection objective and report fields](../api.md#selection-objective-and-report-fields)

## Supplying cross-validation folds

When `cv` is omitted, `build_cv_folds`, `calibration_search`,
`calibration_knn_grid` and `calibration_rank_search` infer the count from
the supplied `folds`. For example, `folds=three_splits` uses all three
splits. Omitting both arguments generates five folds. An explicit `cv`
must be an integer of at least two and must equal the number of supplied
splits. Supplying only one split or passing `cv=None` raises `ValueError`.
[Groups, folds and sample identifiers](../api.md#groups-folds-and-sample-identifiers)
