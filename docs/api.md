# API reference

This reference describes **0.7.0**. Stock KNN remains the default and
includes a 256-fold extreme-query safeguard. See [checked KNN](#checked-knn)
for the opt-in voting rule and the [release notes](releases/release-0.7.0.md)
for the migration warning, refitting and rollback.

Per-observation MU projection was added as an option in 0.4.0. Newly fitted MU
models select it through `mu_projection="auto"`. Version 0.3.3 introduced optional QR
projection and MU numerical recovery. Optional KNN SD
scaling and the linear-SVM head were introduced in 0.3.0. Historical release
and validation records retain their original scope.

## Package imports

`import supervised_nmf` loads the feature-decomposition and screening API and
defers the classifier module until it is requested. Both
`from supervised_nmf import NMFClassifier` and
`from supervised_nmf.classifier import NMFClassifier` return the same class;
`supervised_nmf.NMFClassifier` and `supervised_nmf.classifier` also load it on
first access. This avoids unused classifier setup in projection-only workers.
Numerical capability captures remain eager.

Errors from classifier-only dependencies and classifier definition now occur
on first access rather than on the initial package import. Import
`NMFClassifier` explicitly during application startup if that is where you want
those errors to surface. `dir(supervised_nmf)` advertises the public names;
before first access, the deferred class and module need not be present in
`vars(supervised_nmf)`.

The class's module identity and current-model persistence contract are
unchanged. Pickle/joblib loading can trigger the same deferred import, without
refitting or adding compatibility for older model formats; see
[model persistence](#model-persistence).

## Classifier

### Input columns

`NMFClassifier`, `BinaryScreening` and `FeatureSPA` record
`feature_names_in_` when fitted on a table with unique string column names.
Supply the same columns in the same order for later predictions and
transformations. A renamed, missing, added or reordered feature raises an
error. Duplicate string labels are ambiguous. Rename the columns before
fitting, or pass a numerical array when feature positions are intentional.
Plain arrays and tables with integer-only column labels use positional order.
Switching between named and unnamed input on a fitted estimator follows
scikit-learn's feature-name warning convention.

`BinaryScreening.get_feature_names_out()` returns the selected input names.
A standalone `FeatureSPA().set_output(transform="pandas")` returns coordinates
with the original row index and component names such as `featurespa0`.
`NMFClassifier.transform` and `fit_transform` return NumPy arrays. Call
`model.get_feature_names_out()` on a fitted classifier to label their columns.
With two components the names are `nmfclassifier0` and `nmfclassifier1` for
SPA, CD and MU. These names identify coordinate positions within that fit.
If you pass `input_features`, supply one name per original input column, in
training order for a named fit.

Subclasses can provide their own names on the class or fitted instance.
Conditional providers and subclasses with custom attribute lookup keep
control of name availability. Scikit-learn can use a subclass's own names
to label its transform output when a table is requested. A subclass that
explicitly enables `auto_wrap_output_keys=("transform",)` can use the
stock component names when its attribute hook supplies none.
Class decorators can install lookup hooks before a classifier is constructed
or restored. The fallback uses the last user hook and preserves exceptions
from other attributes.
If a mixin follows `NMFClassifier` in the base list and provides names
through a property, define that property before creating the classifier
subclass. Its precedence over instance attributes is set at class creation.
For a callable descriptor that implements assignment or deletion without
implementing `__get__`, put the naming mixin first if you use cooperative
`super()` across multiple inheritance or replace the descriptor later.
A trailing descriptor of this kind is bound on the classifier subclass
when that subclass is created.

A pipeline ending in `NMFClassifier` can report those component names with
`pipeline.get_feature_names_out()`. When a separate prediction step follows
the classifier, use the transforming prefix, such as `pipeline[:-1]`.
Requesting pandas output with `set_output` on the whole pipeline raises
because the classifier returns arrays. To label the coordinates from a fitted
classifier for a pandas query, use
`pd.DataFrame(model.transform(X), index=X.index, columns=model.get_feature_names_out())`.

For named numeric inputs, calibration recognizes Python and NumPy string
values for pipeline `"passthrough"`, column transformer `"passthrough"` and
`"drop"`, and built-in `SimpleImputer` strategies. For example, a grid
containing `np.array(["passthrough"])` can leave the original names available
to a following column selector. An active transform that returns an array
can remove those names.

Calibration and comparison checkpoints include the ordered names when
present. Resume with the same schema. On a named search, the report's
`refit_input_container` records how the final estimator was fitted.
For a positional refit, supply features in training order when calling the
returned third-party estimator directly. To check named inputs against the
original positional refit, pass the result itself to
`evaluate_classifier(result, X_test, y_test)`. The result keeps that
calibration's column order. If the training data had no column names,
evaluation with the result reads validation columns by position. Supply
a validation table in training order even when its columns have names.
After independently refitting the estimator,
use its new calibration result or supply an array in the new training order.
The numerical search rebuilds named inputs using an available table library
(pandas, Polars or PyArrow). Positional searches take arrays directly.

```python
from supervised_nmf import NMFClassifier

classifier = NMFClassifier(
    n_components=2,
    solver="spa",                # default; also "mu" or "cd"
    screening="absolute",        # default; also "percentile" or "none"
    score_threshold=2.0,         # absolute pooled-t units, inclusive comparison
    percentile=10.0,             # used only by percentile screening
    classifier="knn",            # also "logistic" or "linear_svm"
    n_neighbors=5,
    weights="uniform",           # also "distance" or, for stock KNN, a callable
    knn_normalization="none",    # optional "sd", fitted on training coordinates
    knn_n_jobs=1,                # required for checked KNN
    knn_policy=None,             # stock with a FutureWarning for KNN
    logistic_C=1.0,              # inverse L2 regularization strength
    logistic_max_iter=1000,
    logistic_tol=1e-4,
    logistic_class_weight=None,  # also "balanced" or a class-weight dictionary
    svm_C=1.0,                  # linear SVM only; coordinates remain unscaled
    svm_max_iter=20000,
    svm_tol=1e-5,
    svm_class_weight=None,
    svm_policy="recover",       # "direct" keeps the native coefficients
    max_iter=20000,
    tol=1e-4,
    random_state=42,
    training_coordinates="auto",  # SPA: transform; CD/MU: fit_transform
    mu_projection="auto",       # MU: "rowwise"; SPA/CD: None; explicit "batch" available
    nmf_input_scaling="training_mean",  # CD/MU default; "raw" for earlier input units
    projection_solver="auto",   # SPA only: "auto", "scipy", "batched", or "qr"
    projection_workers=1,        # maximum process count for large SPA projections
    projection_batch_size=256,
    projection_native_threads=1,
    decision_threshold=None,    # probability cutoff: KNN/logistic only
    positive_label=None,        # thresholded class; does not reverse margins
)
classifier.fit(X_train, y_train)
W_new = classifier.transform(X_new)
y_pred = classifier.predict(X_new)
probabilities = classifier.predict_proba(X_new)
```

The default is SPA with absolute-score screening. Available solvers are
`"spa"`, `"mu"`, and `"cd"`; CD reproduces the original solver choice. The
[four-method development comparison](../research/nmf-solver-comparison.md) supplies empirical
context, not a universal solver ranking. Rank, cutoff and classifier parameters remain
tunable. The current `max_iter=20000` default provides a numerical allowance for
CD/MU iterations and SPA's public NNLS solves; it does not request 20,000 steps
when a routine's stopping condition is reached earlier. The tolerance remains
`1e-4` for CD/MU and is not used by SPA's NNLS routine. CD and MU have different
stopping criteria; equal tolerance values do not establish equal numerical
accuracy. See [iteration limits and qualification](#iteration-limits-and-qualification).
Explicit overrides are preserved; `None` is invalid for `solver` or `screening`.

Use `screening="percentile"` when a relative feature budget is appropriate,
or `"absolute"` when selection should follow a pooled-t cutoff. The latter's
retained count varies with the training data; neither policy guarantees enough
features survive for the requested rank. Choose `screening="none"` for an
unscreened NMF comparison or when all supplied features should reach the
factorization. It retains every column, including constants, and ignores the
screening cutoffs. More columns can increase fitting and projection work and
retain irrelevant features. It still requires dense finite nonnegative data,
binary labels with at least two training observations per class, and valid
factorization inputs. Tune rank and classifier settings for the unscreened
representation independently; a screened model's selected settings need not
transfer. See [screening details](#screening-and-anchor-details).

### CD and MU input units

Choose multiplicative updates with `NMFClassifier(solver="mu", random_state=42)`.
Both MU and CD use scikit-learn NMF with NNDSVDa initialization, unregularized
Frobenius loss, and the existing `max_iter`, `tol`, and `random_state` parameters.
NNDSVDa fills initialization zeros with the data mean, avoiding the zero-locking
initialization of plain NNDSVD under MU.

New CD and MU fits default to `nmf_input_scaling="training_mean"` and divide all selected
features by one positive arithmetic mean over the screened training matrix.
Screening precedes this calculation in each fit, including each CV fold.
Every query uses the saved `nmf_input_scale_`. In exact arithmetic a common
positive unit change then gives the same solver inputs and coordinates when
the same columns are selected and solver initialization uses the same random state. Rounding in screening, factorization and
finite-tolerance projection can still affect results. Changing one feature's
relative weight changes the objective. SPA resolves either setting to raw.
`nmf_input_scaling_` records the fitted policy and the raw divisor is one.
Set `nmf_input_scaling="raw"` to fit in the supplied units, as in v0.6.6.
In that mode a common change of units can change the relative NNDSVDa start,
the finite-iteration solution and predictions. Switching a previously tuned
CD/MU analysis to the new default can change its selected rank, head settings
and predictions. Repeat training-only calibration before fitting the final model.
With the same training data, solver settings and random seed, training-mean
scaling can change the number of iterations. Additional iterations can make
fitting slower than in the original input units.

All heads receive the coordinates in `training_coordinates_`, including
the unstandardized linear SVM. The classifier's `selected_components_`,
`components_`, `reconstruction_err_` and `factorization_reconstruction_err_`
are expressed in the original input units. For example,
`model.transform(X) @ model.selected_components_` reconstructs the retained columns of `X`.
The nested sklearn estimator `model.decomposition_` retains the units in
which it was fitted, including its basis, error and inverse transform.
Under `"training_mean"`, let `s = model.nmf_input_scale_`. Call
`model.decomposition_.transform(X_selected / s)` for screened observations.
For component coordinates `W`, `s * model.decomposition_.inverse_transform(W)`
returns the reconstructed screened features in their original units.
Transform overrides on that decomposition receive the converted observations.
The classifier's public methods take the original features.

In evaluation and calibration reports, `diagnostics.decomposition.reconstruction_err`
is the nested solver's factorization error. The same record gives the fitted
`nmf_input_scaling` and `nmf_input_scale`. Multiply the recorded error by that
scale to obtain the factorization error in input units. This is the joint fit's
error, including when the classifier later projects its training rows again.

An ordinary float32 conversion keeps float32 solver inputs. Conversion uses
float64 if the divisor is below the normal float32 range or above its finite
maximum. It retries in float64 if a converted value overflows or a positive
entry rounds to zero or a subnormal float32 value. The same range checks
apply when restoring the public basis.
A conversion or reported original-unit residual outside the finite float64
range raises `FloatingPointError`. A subnormal float64 result can also incur
a large relative error while staying positive. The estimator checks the
stored training mean, converted inputs, restored basis and restored errors
against a reference computed with normal float64 values after extracting
powers of two. It accepts a relative discrepancy of up to eight times
float64 machine epsilon (approximately $1.78 \times 10^{-15}$) and raises
`FloatingPointError` above that limit. Exact subnormal results pass.
The existing all-zero training guard and
fixed-basis MU projection rules apply in the solver's working units.
Changing the constructor option takes effect on refit. See
[model persistence](#model-persistence) for earlier fitted models.

Under both unit policies, `NMFClassifier` checks the joint CD or MU
coordinates and basis before any training projection or classifier fit.
It also checks the final coordinates from built-in training and query
projections after any solver recovery. A NaN or infinity in these arrays
raises `FloatingPointError` identifying the solver, stage and affected output.
A solver exception or warning promoted to an error that interrupts the
calculation still reaches the caller.

A reconstruction norm can fit in the working precision even when its square
overflows. For a returned positive infinity the classifier can recompute
the joint CD error, the joint MU error with `tol=0`, and the separate
training-projection error for either solver. Positive-tolerance MU uses
the joint error to decide when to stop. A nonfinite joint error in that
case still fails the fit, even with a short iteration budget. Joint
recovery requires a plain Python solver string. For MU, the zero
tolerance must also be a standard Python or NumPy number. Custom
comparisons cannot establish that stopping was disabled.

Recovery uses the same data and factors, float64 products and scaled norms.
It requires finite nonnegative operands, finite products, and a representable
norm large enough to establish overflow of its square in the original
precision. A check on rounding uncertainty excludes severe cancellation
and ambiguous cases near the overflow threshold. Unresolved nonfinite
errors raise `FloatingPointError`. A recovered fit can now participate
in model selection if it passes the other checks. Recovery leaves the
iterates, warnings and convergence flags unchanged. It cannot certify
earlier solver arithmetic.

Only recovered fits have `reconstruction_error_recovery_`. Its
`factorization` and/or `training_projection` entries record `original`
as `"+inf"`, the original `dtype`, the method `"scaled_float64"`
and the corrected `value` in solver units. Direct classifier reports
include the same mapping under
`diagnostics.decomposition.reconstruction_error_recovery`. The nested
`decomposition_.reconstruction_err_` uses the corrected joint error.
The classifier continues to report both errors in original input units.

For a failed query, check the units and try supplying float64 values in
the original input units. For a failed fit, check the training range and
consider float64 inputs or `nmf_input_scaling="training_mean"` for raw data.
Repeat calibration if you change the training precision or unit policy.
These steps can help with extreme inputs. Finite outputs alone do not
establish numerical accuracy or convergence.

### Classifier heads

`classifier="knn"` with `knn_normalization="none"` preserves Euclidean KNN on
unscaled NMF coordinates. Optional `knn_normalization="sd"` fits
`StandardScaler(with_mean=False)` on the training coefficients and divides
query coefficients by those same scales. It changes the head's distance
metric, not the factorization, `transform` output or `training_coordinates_`.
Constant and nearconstant coordinates use scikit-learn's scale fallback;
there is no row normalization or added variance floor. The option is validated
but unused by logistic regression and linear SVM.

For KNN, `weights="uniform"` gives the selected neighbors equal votes.
Choose `weights="distance"` to give closer neighbors more influence through
inverse-distance weights. Among the selected neighbors, zero-distance matches
vote equally and other neighbors receive zero weight whenever such matches
exist. Distance weighting changes class probabilities and can change labels,
including decisions under a saved threshold. It can make very close or noisy
observations more influential; compare it with uniform voting on training-only
CV together with the coordinate metric and neighbor count. It is not a
guaranteed accuracy or speed improvement. `weights=None` also means uniform
voting. For stock KNN, a callable receives
the distance array and must return weights of the same shape. Custom weighting
can forgo shared-neighbor acceleration; saving the model also requires a
serializable callable. These choices affect KNN only and take effect on refit.

Choose `knn_policy` before tuning. The estimator resolves it at fit time.

| `knn_policy` | `classifier="knn"` | Logistic regression or linear SVM |
| --- | --- | --- |
| Omitted or `None` (default) | Stock voting with a `FutureWarning` | Unchanged |
| `"stock"` | Stock voting without the migration warning | Unchanged |
| `"checked"` | [Checked KNN](#checked-knn) | Rejected because this choice requires KNN |
| `"auto"` | Checked KNN, including in mixed classifier grids | Unchanged |

Only implicit KNN use triggers the migration warning. The package issues
it once per public fit or package search, outside fold warning capture.
An external search such as `GridSearchCV` can call `fit` separately for
each fold. Python warning filters determine what you see. Inspect
`knn_policy_` for the fitted decision. On non-KNN heads it reads
`"stock"` and KNN stays inactive.

The warning points to the first call outside supervised-nmf when Python
provides the call stack. That can be a wrapper. To catch the warning across
callers, filter by category and message without restricting the module.

```python
import warnings

from supervised_nmf import NMFClassifier

with warnings.catch_warnings():
    warnings.filterwarnings("error", message="^Implicit stock KNN", category=FutureWarning)
    NMFClassifier().fit(X_train, y_train)
```

A hidden fit can first reveal implicit KNN inside a callback. In this case
the package can issue the warning after saving results. Treating it as an
exception does not undo those writes.

Stock voting retains scikit-learn's automatic algorithm
selection and the package's [extreme-query safeguard](#saved-decisions).
Even within the 256-fold scale limit, rounding can change the selected
neighbors and reverse a unanimous vote. Standalone scikit-learn
estimators use their own prediction rules.

`classifier="logistic"` uses a pipeline containing `StandardScaler` and
L2-regularized scikit-learn `LogisticRegression` with the `lbfgs` solver.
Means and scales are learned only from the training coordinates. The same
scaler is reused for prediction; `transform` and reconstruction diagnostics
still use the unscaled NMF coordinates. `logistic_C` must be finite and positive;
larger values mean weaker regularization. `logistic_class_weight="balanced"`
uses training class frequencies, without resampling or changing screening.
A dictionary maps class labels to finite nonnegative weights, for example
`{0: 1.0, 1: 2.0}`. The default `None` leaves observations equally weighted.
Class weighting applies to the logistic loss; the coordinate scaler remains
unweighted.

The logistic iteration limit and tolerance are separate from the NMF
`max_iter` and `tol`. Tune `logistic_C` for predictive performance, and set the
numerical controls to obtain qualified fits. KNN's `n_neighbors` and `weights`
do not tune logistic regression.

`classifier="linear_svm"` starts with scikit-learn `LinearSVC` on the unscaled
training coefficients, with `penalty="l2"`, `loss="squared_hinge"` and
`dual=False`. The default [SVM policy](#linear-svm-qualification) can correct
the fitted coefficients. There is no standardization or probability calibration.
`svm_C=1.0` is the positive inverse regularization strength and interacts with
the coordinate units. `svm_max_iter=20000` and `svm_tol=1e-5` control the head's
primal solve independently of `max_iter` and `tol` for factorization.
`svm_class_weight` accepts `None`, `"balanced"` or finite nonnegative weights
keyed by training class labels. Weighting affects only the SVM loss.

```python
svm = NMFClassifier(
    classifier="linear_svm", svm_C=0.1, random_state=42,
).fit(X_train, y_train)
labels, margins = svm.predict_with_decision_function(X_new)
print(svm.svm_diagnostics_)
```

The binary margin is oriented toward `classes_[1]`: a margin strictly greater
than zero selects that class, and equality selects `classes_[0]`. Supported
numeric or string labels are preserved. `positive_label` does not change
margin orientation or the SVM decision rule. A non-`None` `decision_threshold`
with SVM is rejected before factorization.

| Method | KNN | Logistic | Linear SVM |
| --- | --- | --- | --- |
| `predict`, `transform` | Available | Available | Available |
| `predict_proba`, `predict_with_probabilities` | Available | Available | Unavailable |
| `decision_function`, `predict_with_decision_function` | Unavailable | Available | Available |

The combined methods return `(labels, scores)` with one NMF projection and
one application of any fitted head scaler. `predict_with_probabilities` returns
class-probability columns; `predict_with_decision_function` returns genuine
one-dimensional margins. Logistic labels still obey an explicit fitted
probability threshold when requesting margins. Margins are not converted to
probabilities. Method availability follows the fitted head until refit, even
if `set_params(classifier=...)` has changed the constructor setting.

Inputs are dense finite nonnegative matrices. Binary labels can be strings or
numbers; `classes_[1]` is the positive class in evaluation reports. Each training
class needs at least two observations for screening, and each class needs at
least five observations for five-fold calibration. Sparse inputs and multiclass
classification are not supported.

`selected_features_` maps back to the original columns. `selected_components_`
is the learned basis in retained-feature coordinates; `components_` pads that
basis with zeros in discarded columns. `training_coordinates_` contains the
unscaled coordinates supplied to the final classifier; `training_coordinates_mode_`
records the fitted policy as `"transform"` or `"fit_transform"`. `get_support()` returns
the original feature mask. `classifier_` is a bare KNN for unscaled KNN, a
pipeline named `scale`/`knn` for SD KNN, a pipeline named `scale`/`logistic` for
logistic regression, or a bare `LinearSVC` for SVM. `knn_normalization_` records
the fitted KNN metric and is `None` for other heads.

### Linear SVM qualification

Choose one policy before tuning. Both policies check the native LIBLINEAR
fit on training data alone. They apply to the package's binary primal L2
squared-hinge SVMs in `NMFClassifier` and `comparison_models`. This includes
an automatic primal solve when the training row count equals or exceeds the
feature count. Dual solves, other objectives and user-supplied estimators
are outside the primal check. KNN and logistic regression ignore `svm_policy`.

| Policy | What happens to the native coefficients |
| --- | --- |
| `"recover"` (default for new estimators) | Keep a satisfactory fit. For a detected error, attempt a bounded correction when possible. Publish only a verified improvement. |
| `"direct"` | Keep the native slopes, intercept and predictions. Skip the correction. Qualification still affects warnings and selection. |

Both policies preserve C, class and applicable sample weights, the penalty
on the fitted intercept coefficient and the zero-margin tie rule. Rescaling
the SVM inputs changes the slope penalty relative to the intercept penalty.
Changing C alone generally cannot undo this. Use consistent units for
training and prediction. Repeat [training-only calibration](#selection-objective-and-report-fields)
in a fresh search when changing units or policy. Corrections can change
margins and labels even at ordinary scales. Held-out accuracy can decrease.
See [choosing units for SPA](#choosing-units-for-spa) for two worked options.

One check looks for a direction that would materially reduce the training
objective. Another checks whether a step in the intercept would change
a training decision beyond rounding uncertainty. It uses the scale of
scores on rows with positive loss. When those scores are all close to
zero, a separate check can detect a sign change from a slope adjustment
even if the intercept is stationary. The diagnostic tolerance
uses the smaller of the requested tolerance and 0.01, with roundoff guards.
LIBLINEAR receives the requested tolerance. Passing the checks cannot
establish optimality or guarantee the sign of every near-zero margin.

Large correlated features can hide a useful simultaneous change in
several slopes. When the gradient leaves room for material improvement,
the checker can try a short LSQR search of at most 12 iterations on the
rows with positive loss. It accounts for rows that could start incurring
loss along that direction. When scores nearly collapse and an intercept
is fitted, it can also check a slope and offset together on up to 16
columns. It evaluates the actual representable alternatives. These
bounded searches can miss directions.

When large terms nearly cancel, a weighted error screen can request a
row-by-row check. For ambiguous rows within the product budget, it sums
the stored binary values as exact fractions. A material loss of a training
sign in ordinary arithmetic can make the fit unverifiable even at an
optimum. Very small positive weights still participate in this check.

For these additional native checks, a decrease must exceed both the
squared diagnostic tolerance and the square root of float64 machine
epsilon (about 1.49 × 10⁻⁸), as fractions of the objective at zero
coefficients. Solver stopping flags alone never establish a decrease.

**Warnings and corrections.** A native convergence warning or exhausted
iteration cap disqualifies the fit and prevents correction. For eligible
fits with up to 128 penalized coefficients, recovery solves successive
least-squares problems by singular value decomposition (SVD). It scales
the design and penalty rows together. When large terms cancel, the first
solution can put every observation on the correct side of the hinge and
still miss the residual limit. If the budget permits, the solver can use
another step to correct the residual while retaining the original penalty.

On eligible wider designs both policies can run a longer matrix-free
LSQR search when the cheaper checks leave a material decrease possible.
Each round solves for an increment using the active observations and
the original penalty. A line search accounts for hinge crossings. A
failed optional probe alone supplies no evidence of an error. Once a
decrease is established, `direct` retains the native model and warns.
The `recover` policy can reuse the search to propose a correction.

Verification in the original units requires a strict objective decrease,
a smaller scaled gradient residual within tolerance and no remaining
trigger. Wide corrections also require a conditioning check and a small
primal-dual gap with rounding allowances. Ill-conditioning, a resource
limit or failed verification after a trigger leaves the native coefficients
in place. Unresolved or unverifiable fits carry a `ConvergenceWarning`
and cannot qualify for selection or refit. An otherwise successful
standalone evaluation keeps the metrics with status
`provisional_nonconvergence`. Nonfinite native coefficients fail the fit.

**Work and memory.** Both policies make extra passes over the training
data. On dense native fits with at most 12 penalized coefficients and
at most a million training rows times parameters, a small linear system
can propose nonnegative dual weights. A separate gap check can rule out
the need for LSQR. Verification bypasses this shortcut.

Let `n` count positive-weight rows and `p` count coefficients including any
fitted intercept. Each method allows up to 24 rounds and caps its work
estimate at 128 million units. Every SVD step consumes one remaining SVM
iteration. A rejected correction leaves the native coefficients in place.

- For `p <= 128` and `(n + p) * p <= 1,000,000`, each SVD step costs
  `(n + p) * p²` units. The solver can convert the full sparse design to
  a dense matrix.
- For `p <= 128` above that size, the solver counts the `m` observations
  at or inside the margin before each solve. It requires
  `(m + p) * p <= 1,000,000` and gathers only those rows for the dense
  SVD. Every positive-weight row still participates in checking the proposed
  margins. Rows can enter the next solve and exhaust the budget.
  After native assessment, the solver reserves `n*(40*p + 30)` units for
  checks. If verification needs the centered probe for near-zero scores
  with a fitted intercept, the solver charges another `32*n*p` just before
  screening columns. If this charge would exceed the limit, verification
  stops and the native fit remains unqualified.
  Each round costs `(m + p) * p² + n*(2*p + 12)` units, including
  projections and scans. Each backtrack costs another `n*(2*p + 4)`.
  A refusal can precede the first solve, including when the initial
  reservation would exceed the budget.
- For `p > 128`, correction requires `(n + p) * p <= 1,000,000`.
  Each longer LSQR round uses at most `2*p + 2` inner
  iterations. When fewer than `p` observations are active, a new active
  count initially receives at most `floor(3*p/4)` iterations. If the count
  persists the next round can use the full allowance. A truncated step
  cannot qualify the solution. Every inner iteration of this longer search
  counts against the remaining SVM limit. The short diagnostic probe is
  separate. The work estimate reserves the initial and final checks and
  charges setup, active products, vector updates and backtracking.
  Sparse designs stay sparse. Dense solves can allocate weighted active
  rows. The regularizer stays implicit. Format conversion and combining
  duplicate sparse entries can require a copy of the original input before
  the retained design is known.

Work estimates limit algorithmic effort. Temporary arrays and library
workspace require additional memory. Actual elapsed time varies.
Additional checks can be expensive for difficult wide problems even
under `direct`. If a fit remains unqualified, an explicitly smaller
`svm_tol`, for example `1e-7`, can help some native solves at the cost
of more iterations. Recalibrate from scratch and inspect the warnings.
Tighter tolerance cannot fix all cases of cancellation or lost precision.

**Reading the fit.** Inspect `svm_diagnostics_` on the fitted NMF model
or its SVM head, or on a comparison pipeline's `named_steps["linear_svm"]`.
The record describes the fit at training time. Manually editing or refitting
the exposed head can invalidate it.

| Field | Interpretation |
| --- | --- |
| `policy`, `source` | Policy used for this fit and coefficient source (`liblinear` or `refinement`). |
| `status` | `native` or `recovered` for a passing primal fit, `native_warning` or `unqualified` for a warning, or `dual` for an automatic dual solve without a warning. |
| `triggers` | Reasons for the warning or correction, retained even after successful recovery. |
| `native_iterations` | LIBLINEAR iterations, also reported by the head's `n_iter_` and NMF's `classifier_n_iter_`. |
| `repair` | `None` or the method, additional steps and outcome. Each entry in `rounds` gives active rows and backtracks for `tall_active_set_svd`, or active rows, inner iterations and backtracks for `active_set_lsqr`. Both report `work` including admitted reserves. For a tall fit, `blocked_rows` gives the active count of a refused solve, otherwise `None`. The `centered` field records whether verification skipped the centered probe (`not_run`), admitted it (`charged`) or ran out of budget before screening (`refused`). |
| `auto_shape` | Training rows and features when the comparison head uses `dual="auto"`. |
| `repair_shape` | For each attempted correction, the retained positive-weight row count and parameter count including the synthetic intercept if fitted. These dimensions determine the size and work limits checked again on checkpoint load and resume. |

### Choosing units for SPA

Fix a unit convention before calibration. Changing all measurements by
a factor `s > 0` scales the SPA coordinates by the same factor in exact
arithmetic when the same features and anchors are chosen. Keeping the
same scores then divides the slopes by `s`. Their squared penalty falls
by a factor of `s²` while the intercept penalty stays fixed. This explains
why the raw linear SVM can legitimately change its decision at fixed C.

For example, use one feature, one component, no screening, C = 1, eight
negative observations at 1 and four positive observations at 3. The
exact optimum scores a query at 3 as +0.8448. Divide all measurements
and the query by 16 and the optimal score becomes -0.216. Neither score
is a tie. A more accurate solve cannot restore the original decision
without a change in the inputs or the model.

**Known conversion.** Convert to one reference unit before screening,
fitting and prediction. If the reference unit is metres and the incoming
measurements are in millimetres, divide them by 1,000. Use the appropriate
conversion for each source, including a query supplied in different units.

```python
import numpy as np

from supervised_nmf import NMFClassifier
from supervised_nmf.evaluation import calibration_search

model = NMFClassifier(solver="spa", n_components=4,
                      classifier="linear_svm", random_state=42)
grid = {"screening": ["none", "absolute"],
        "svm_C": [0.01, 0.1, 1., 10., 100.]}
X_ref = np.asarray(X_train_mm, dtype=np.float64) / 1000.
Q_ref = np.asarray(X_query_mm, dtype=np.float64) / 1000.
fit = calibration_search(model, grid, X_ref, y_train, cv=3, seed=42, threads=1)
if fit.report["is_fallback"]:
    raise RuntimeError("Inspect the fold and refit warnings before use.")
predictions = fit.estimator.predict(Q_ref)
```

**A scale learned from training data.** If you want a model defined
relative to the overall size of the training measurements, fit one
positive divisor inside each fold. This changes the interpretation of C.
Use this convention consistently for every candidate. For ordinary dense,
nonnegative floating-point arrays with a representable positive mean,
the following example learns the mean of all entries before screening.
Place the class in an importable Python file when saving a fitted pipeline.

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

class TrainingMean(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        if not np.isfinite(X).all() or (X < 0).any():
            raise ValueError("Expected finite nonnegative measurements.")
        self.divisor_ = float(np.mean(X, dtype=np.float64))
        if not np.isfinite(self.divisor_) or self.divisor_ <= 0:
            raise ValueError("Expected a positive finite training mean.")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.divide(X, self.divisor_, dtype=np.float64).astype(X.dtype, copy=False)

pipeline = Pipeline([("units", TrainingMean()), ("model", model)])
params = {"model__" + key: values for key, values in grid.items()}
fit = calibration_search(pipeline, params, X_train, y_train,
                         cv=3, seed=42, threads=1)
if fit.report["is_fallback"]:
    raise RuntimeError("Inspect the fold and refit warnings before use.")
predictions = fit.estimator.predict(X_query)
```

The second example assumes the training and query arrays use the same
units. The fitted pipeline reuses its stored divisor even for a single
query. Repeating the workflow with both arrays multiplied by the same
positive constant cancels that factor in exact arithmetic. Rounding,
near ties, range loss and feature-specific unit changes can still matter.
Keep the fitted pipeline and record the input convention with it.
Use a separate test set to evaluate the chosen model. A better training
objective alone cannot ensure better predictions.


### Class-label domain

String class labels must not end in the NUL codepoint U+0000 (`\x00`). Such
labels can silently change class membership or metrics in string conversions
and comparisons. A NUL followed by other text, such as `"a\x00b"`, remains
accepted; the literal two characters `"\\0"` are also ordinary text. Numeric
and Boolean class-label behavior is unchanged.

The restriction covers screening/classifier fitting, classifier `score` targets,
fold construction, calibration, evaluation targets and fitted classes, and data
fingerprints. Comparison and calibration helpers check labels before creating or
reusing checkpoints/results. Unsupported input labels raise `ValueError`. If an
external estimator returns unsupported prediction labels, evaluation records a
failed prediction instead of computing metrics. These checks do not change the
separate sample/group identifier policy or intercept direct calls to external
scikit-learn estimators and scorers.

Pass original labels to the package while they still retain their values. To
use categories whose names end in NUL, map the original strings to distinct
integer codes before converting them to fixed-width NumPy strings. Converting
an already truncated array to `object` cannot recover the original values:
fixed-width `U2` storage cannot distinguish `"a"` plus padding from `"a\x00"`.
Raw lists/tuples and object/StringDType arrays retaining the original strings
are checked without silently trimming or merging labels. For variable-width
string arrays, class comparisons and scikit-learn routines use the original
Python strings. Calibration checkpoints still distinguish variable-width
string inputs from object inputs.

Older fitted screens/classifiers still containing terminal-NUL class values
are rejected when used for transformation, prediction or support queries.
Encode the original targets and refit; saved model state and historical results
are not rewritten. Information already lost through earlier conversion or
serialization cannot be reconstructed by validation.

### Image values and saved-model reconstruction

Screening retains the supplied nonnegative feature values: it selects columns
without multiplying them by screening scores or standardizing the returned
pixels. "Supplied" means after the caller's explicit preprocessing. Floating-point
conversion can occur. For decoded 8-bit images, an explicit preprocessing choice
is to divide intensities by 255 before screening and factorization:

```python
import numpy as np

# All images have the same dimensions, color convention and flattening order.
X_train = train_images.reshape(len(train_images), -1).astype(np.float32) / 255.0
X_query = query_images.reshape(len(query_images), -1).astype(np.float32) / 255.0
```

The estimator does not infer bit depth or apply `/255` automatically. Other
nonnegative data need their own explicitly chosen units. A fixed division by
255 learns nothing from the data; any learned preprocessing must instead be
fitted within each CV training fold and reused unchanged on its validation fold.

Temporary rescaling for stable pooled-t statistics does not change returned
pixels. SPA also normalizes feature columns temporarily for anchor selection,
then fits its basis against the supplied-scale data. Mean-centering the pixels
can introduce negative values and is not performed before NMF. Optional scaling
for the final classifier acts on learned coordinates, after factorization.

Classification does not erase the saved NMF basis. A basis visualization uses
`selected_components_` and the saved feature locations; a query reconstruction
uses the unscaled nonnegative coordinates returned by `transform`. Assuming
`classifier` was fitted with the `/255` preprocessing above, reconstruction in
the original intensity units is approximately `255 * (W_query @ H)`:

```python
# Reuse the fitted mask and basis; no fit or anchor selection occurs here.
W_query = classifier.transform(X_query)
H = classifier.selected_components_
reconstructed_retained = 255.0 * (W_query @ H)

# Separate plotting/export arrays distinguish excluded features from true zeros.
reconstruction_canvas = np.full(
    (len(X_query), classifier.n_features_in_), np.nan, dtype=np.float64
)
reconstruction_canvas[:, classifier.selected_features_] = reconstructed_retained
basis_canvas = classifier.components_.copy()
basis_canvas[:, ~classifier.get_support()] = np.nan
```

Reshape canvas rows to the original image dimensions and channel order. For RGB,
selection operates on channel features, which need not retain all three channels
of a spatial pixel. NaNs above mark excluded features for display/export only;
never supply these canvases to `fit` or `transform`. Excluded features were not
modeled and cannot be recovered from this factorization. The zero padding in
`components_` is a storage convention, not evidence that excluded pixels are black.

Individual basis amplitudes are not literal 0-255 intensities: positive reciprocal
rescaling of the two factors leaves their product unchanged. Use a stated display
scale for components; multiply the reconstruction product by 255, not both factors.
Approximate reconstructed intensities can exceed 255; retain the numerical result
and clip only a separate display copy if needed. Nonnegativity gives an additive
representation but does not guarantee anatomically localized facial components.

### Failed fits

`FeatureSPA.fit` and `BinaryScreening.fit` discard earlier learned state
when a new fit starts. If fitting raises an ordinary exception, including
during final diagnostic or fitted-attribute construction, they clear partial
learned state and propagate the original error. Fit successfully again before
calling methods that require a fitted model; a failed refit does not restore
the previous model. Internal screening-statistics reuse follows this policy.

If fitting succeeds and a later `transform` call fails, the successful fitted
state remains available. This also applies to the transform stage of
`fit_transform`.

### Changing settings on a fitted model

`set_params` changes constructor settings; it does not refit learned objects.
For `NMFClassifier`, changing the solver, screen, rank, classifier head, KNN
weights, normalization, `knn_n_jobs`, `knn_policy`, class weights,
thresholds, training-coordinate policy
or MU projection policy takes effect on the next fit. This also applies to
`max_iter`, `tol`, `random_state` and the head's numerical settings: prediction
uses the settings already copied into the fitted decomposition and classifier.
Changing an inactive head- or solver-specific parameter does not activate it.

The exceptions are the four SPA execution controls: `projection_solver`,
`projection_workers`, `projection_batch_size` and `projection_native_threads`.
They affect the next SPA projection without refitting; valid settings remain
unused by CD/MU projection. Changing projection settings can change numerical
coordinates and predictions, including with checked KNN. Record execution
settings when reproducing results.

| Public estimator | Changes requiring a new fit | Changes used by the next transform |
| --- | --- | --- |
| `NMFClassifier` | All constructor parameters except the four SPA execution controls | Those four controls, for a fitted SPA model |
| `BinaryScreening` | Screening mode and its selection parameters | None; transformation uses the fitted feature mask |
| `FeatureSPA` | Rank, `normalize`, `condition_limit` | `nnls_max_iter` and the four projection controls |

In particular, changing standalone `FeatureSPA.nnls_max_iter` can change the
next projection's iteration allowance. Changing `NMFClassifier.max_iter`
requires refitting, even for SPA. Neither operation requalifies or modifies
an existing fitted basis by itself.

For resolved decisions, inspect `nmf_input_scaling_`, `nmf_input_scale_`, `training_coordinates_mode_`, `mu_projection_`,
`knn_normalization_`, `knn_policy_`, `knn_backend_`, `decision_threshold_` and
`positive_label_`, together with
the fitted decomposition, feature mask and `classifier_`. `get_params()` may
describe settings queued for a future fit. Saving/loading with the same
implementation and dependency versions preserves both those constructor settings
and the fitted objects; it does not apply a pending refit.
When evaluating a fitted KNN `NMFClassifier` directly, read
`report["diagnostics"]["knn_policy"]` for the rule used in that evaluation.
The checked route also records `knn_decision`. Older reports can omit the
policy label.

Direct edits to fitted internals or a stateful custom callable are outside this
parameter-change contract. Do not change settings during an active prediction.

### Model persistence

Save and load models with the same supervised-nmf implementation and dependency
versions. Pickle and joblib round trips preserve constructor settings and
fitted objects without refitting, including settings queued for a future fit.
Ordinary copying and cloning remain supported; cloning creates an unfitted
estimator with the saved constructor settings.

Cross-release serialized-model compatibility is unsupported. When a saved
`NMFClassifier` lacks the constructor parameter `knn_n_jobs`, loading sets
it to `None` for cloning and refitting. The fitted KNN keeps its saved worker
setting. A model saved before the CD/MU input-unit option loads with
`nmf_input_scaling="raw"` for prediction, cloning and refitting if its state
otherwise loads successfully. To adopt training-mean units, set the option
and fit the model again. For an older model, use the implementation and dependencies that
created it, or refit from the original training data after upgrading.

An otherwise loadable older model without a KNN policy retains stock voting
for prediction, cloning and refitting. A model fitted with `knn_policy=None`
in this version also keeps its fitted stock rule for prediction.
Changing `knn_policy` after fitting affects the next fit. To adopt checked
KNN, start with a new `NMFClassifier` or set
`model.set_params(knn_policy="checked", knn_n_jobs=1)` on a compatible
KNN estimator. Use [supported weights and settings](#checked-knn).
To retain legacy KNN behavior in a new analysis, pin `knn_policy="stock"`.
The stock safeguard itself postdates 0.6.8. Use the original implementation
to reproduce archived results.

Recalibrate on training data and refit when changing policies. Neighbor
membership, probabilities, decisions and CV rankings can all change.
Use new checkpoint files and output directories. Preserve the previous fit
and its records. Loading an older model does not perform this migration.
A checked fit contains a marker that readers predating this feature
cannot load. Inconsistent fitted settings can stop loading or prediction.
Use matching package and dependency versions for saved models.

For rollback, restore the previous software together with its own fitted
objects and run directories. Newly saved estimators with a pending
`"checked"` or `"auto"` choice require a policy-aware reader. This includes
unfitted templates, stock fits and non-KNN heads that could switch to KNN.
An older writer can save an unguarded file, allowing a reader such as
0.6.8 to silently lose that choice during cloning or refitting.
An older reader may display a newer completed CV report without validating the checked
voting rule. Inspect reports with the version that wrote them. See the
[migration notes](releases/release-0.7.0.md).

An otherwise loadable `NMFClassifier` or package comparison SVM without
`svm_policy` uses `"direct"` for cloning and subsequent fits. Loading keeps
the fitted coefficients, predictions, warnings and any recorded policy.
It adds no retrospective qualification. A policy queued with `set_params`
applies on the next fit and can differ from `svm_diagnostics_["policy"]`.
To adopt recovery, set `svm_policy="recover"` on the NMF estimator or
`linear_svm__svm_policy="recover"` on the baseline pipeline and recalibrate
C on training data. Reproducing a historical selection requires its original
implementation because direct mode now checks qualification too.

### Prediction dtype

CD and MU preserve float32 training precision when the input-unit conversion
fits float32. At prediction, matching query and basis dtypes ordinarily retain
that output dtype. An out-of-range float32 unit conversion widens the query and
any float32 working basis to float64 for this call. CD and explicit MU
batch projection retain their respective calculations. MU's default rowwise
policy uses float64 working arithmetic with guarded numerical recovery, then
returns the projection dtype.
If one is float32 and the other float64, projection uses float64 and returns
float64 coordinates. Python lists and integer arrays are validated as float64.
Widening preserves the stored values of both arrays; it avoids rounding tiny
positive queries to zero or overflowing large queries by converting to float32.
A widened basis belongs to a temporary estimator, so the fitted basis, training
coordinates and learned classifier parameters are unchanged. Input validation
still covers every feature before screening.

Mixed-dtype projection can cost more than float32 projection and can produce
different coordinates or predictions from an explicitly downcast query.
It retains the fitted solver, objective and stopping settings; it does not
guarantee numerical success for every extreme input. SPA retains its existing
float64 projection behavior.

### Prediction batches

The default `mu_projection="auto"` resolves at fit time to `"rowwise"` for
`solver="mu"` and `None` for SPA/CD. Explicit `"rowwise"` also requires MU;
explicit `"batch"` selects MU's shared stopping rule and is inactive for SPA/CD.
The default factorization solver remains SPA.

The fixed-basis Frobenius objective separates by observation, but CD and explicit
MU batch projection use stopping criteria shared across the query batch. Batch
MU checks relative improvement in the whole batch's reconstruction error every
ten iterations.
Changing the other observations in a call can change the stopping iteration
and therefore an observation's coordinates and, near a classifier boundary,
its predicted label. This is dependence on batch composition, not random
variation between otherwise identical calls. In batch mode, MU's numerical
recovery paths retain the shared stopping rule.

Rowwise MU supports observations predicted individually or in changing batches.
Each observation receives its own initializer and
relative-error stopping decision, checked every ten iterations. This retains
the fixed-basis unregularized Frobenius objective and the fitted basis while
changing the numerical projection policy. Float64 working arithmetic reduces
the sensitivity of stopping decisions to float32 rounding. Range guards retain
the existing handling of exact zeros, tiny inputs and extreme values, including
per-observation recovery when needed. The output dtype follows the rules above.

During fixed-basis MU projection, a positive denominator can be too small to
represent even when the updated coordinate is representable. The projection
checks for this loss with scikit-learn 1.9.0, 1.9.1 and 1.10.0 and recovers the
coordinate when needed. Versions 1.6.1, 1.7.0–1.7.2 and 1.8.0 were also
qualified for this check before the package minimum rose to 1.9.0.
On other supported versions, ordinary batch projection delegates to the
fitted estimator's transform.
Rowwise projection still solves each observation independently, with the
additional denominator check disabled. If you replace `numpy.dot`
to instrument the solve,
the package preserves the numerical calls, order and exceptions of the original
projection path. With extreme input and basis scales, that path can underflow
silently and give a different prediction even if your wrapper simply forwards
every call. Restore the original `numpy.dot` to use the checked path again.

`"auto"` selects a policy from the solver at fit time, never from incoming query
composition. `get_params()` retains the requested setting; `mu_projection_`
records the resolved fitted policy. Current-format persistence preserves both.
Changing `mu_projection` with `set_params` takes effect on the next fit, so an
already fitted batch model continues to use batch projection until refitted.
Checkpoint identities retain requested and resolved settings; auto and explicit
rowwise requests are not interchangeable checkpoint identities.

To use the same fixed-basis projection for classifier training and prediction,
select both settings explicitly:

```python
model = NMFClassifier(
    solver="mu",
    mu_projection="rowwise",
    training_coordinates="transform",
    random_state=42,
).fit(X_train, y_train)

print(model.mu_projection_)             # "rowwise"
print(model.training_coordinates_mode_)  # "transform"
predictions = model.predict(X_new)
```

`training_coordinates="auto"` still retains MU's joint-fit training coordinates,
including with the new prediction default. Reprojection adds fitting work and
can change classifier predictions; the projection-default change does not select
it automatically.

Use `mu_projection="batch"` when its measured throughput benefit matters for
your workload and batch-composition sensitivity is acceptable. Costs depend on
query size, dtype, numerical range and convergence. In the earlier
default-selection investigation on local Windows and WSL, rowwise singleton
predictions cost about 0.26–0.47 ms more per request than batch, averaged over
sequences of 32 requests. In a difficult
2,000-row float64 Fashion cohort, plain rowwise prediction took 19.03 s versus
18.02 s for batch on Windows and 14.48 s versus 13.66 s on WSL. Those full calls
were single observations, not confidence bounds. Rowwise accuracy was 83.5%
versus batch's 83.7% there; other investigated datasets showed differences in
both directions. A fixed four-row capped recovery case added about 2.4–2.8 ms
(27–29%) through speculative work followed by ordered replay. These historical
observations retain their original scope. Current guarded prefix and setup reuse
reduce repeated work in eligible capped recovery without a new public option.
A later fixed comparison found substantial capped-recovery gains, while ordinary
and full-query costs remained mixed; it does not promise zero overhead or faster
prediction for every workload. See the [original policy evidence](../research/engineering/development-protocol.md#mu-projection-default-and-recovery)
and the [recovery refinement and costs](../research/engineering/development-protocol.md#interrupted-mu-recovery-and-panel-refinement).

Rowwise projection removes the shared stopping decision, but does not guarantee
bitwise agreement across batch shapes, convergence at the iteration cap, or
better classification accuracy. Matrix-kernel rounding can still differ.

A smaller `tol` may reduce these differences but does not guarantee identical
results across batch sizes. `tol=0` disables tolerance-based early stopping and
ordinarily uses the iteration cap. Exact-zero shortcuts and the rank-one
fixed-basis recovery exception below can return without iterations. Disabling
early stopping does not certify convergence or bitwise batch invariance.
The tolerance and cap also apply to factorization; the recovery exception does
not change joint fitting. Keep prediction batch construction in reproducibility
records. See the
[theory and implementation discussion](theory-implementation.md) for the
distinction between the mathematical projection and its numerical execution.

### Iteration limits and qualification

`NMFClassifier.max_iter` is a positive integer shared by factorization and any
training or prediction projection. Its units depend on the numerical routine:

| Routine | Meaning of the allowance |
| --- | --- |
| CD | Coordinate-descent iterations for a fit or fixed-basis projection, with a relative projected-gradient stopping test. |
| MU fitting or explicit batch projection | MU iterations, with a shared relative reconstruction-error improvement test every ten iterations. |
| Default rowwise MU projection | A separate iteration allowance and residual-improvement stopping decision for each observation, checked every ten iterations. |
| SPA | A limit for each public SciPy NNLS solve in basis fitting or projection. Anchor selection is controlled by rank, not this limit. |

For SPA, an explicit cap below three times the rank bypasses batched/QR
acceleration and uses the public reference solve. At larger caps an accelerated
attempt can precede fallback with the original cap. Batched pivot rounds and
SciPy iterations are different units. Standalone `FeatureSPA(nnls_max_iter=None)`
uses SciPy's default allowance, currently three times rank; `None` is not a valid
`NMFClassifier.max_iter` value.

A sufficiently large allowance permits early stopping; reducing it can instead
truncate a fit or projection. Increasing a truncated allowance can change the
learned basis, coordinates and predictions without changing the objective or
stopping tolerance. Crossing a SPA routing boundary can also change the
calculation used. An iteration cap is neither an accuracy tolerance nor a time
deadline. Numerical retries and fallback solves may each use the configured
allowance, so it is not a total-work budget. More iterations cannot repair
invalid input or make unrepresentable output finite.

Choose an allowance that numerically qualifies the intended method on training
and validation data. Inspect fit warnings and each prediction call's diagnostics,
and retain failed or nonconverged candidate/fold records when comparing caps.
The calibration ranking requires valid folds; a shorter unqualified run is not
a faster qualified substitute. Positive-tolerance CD/MU calls can warn on
reaching the cap even when the last iteration satisfies a stopping test. Equal
outputs therefore do not by themselves establish equal qualification. Warning
absence is also not an independent stationarity or optimality certificate.

Changing `NMFClassifier.max_iter` after fitting is pending configuration for the
next fit; it does not alter the saved decomposition's prediction allowance.
Standalone `FeatureSPA.nnls_max_iter` does affect its next transform. See
[settings on a fitted model](#changing-settings-on-a-fitted-model) and the
[zero-tolerance and recovery behavior](#prediction-batches).

### Fit diagnostics

After a successful SPA training projection, the fitted classifier stores
`training_projection_worker_warning_coverage_`. The value
`"no_handoff_observed"` means the recorder saw no package projection leave
the caller. Calibration can also record `"worker_observed"` when every
remote block of the training projection returned a clean convergence-warning
observation. A callback can issue a warning that Python suppresses before
it reaches the worker observer. This can change which model calibration
deploys. See [Selection objective and report fields](#selection-objective-and-report-fields).
Calibration records `"incomplete"` if a worker observer saw a
convergence warning or a dispatched block lacked a usable observation.
Outside calibration, a process handoff leaves the caller's coverage
incomplete. Evaluation reports show
`"unknown"` for an identifiable older fitted SPA training projection with no
saved receipt. Changing the current worker count cannot recover that history.
Training coverage and the current held-out call's coverage are independent.
When a prediction callback refits the model, the report also retains the
training coverage seen at entry if it differs from the final observation.
For a classifier subclass that owns the attribute, evaluation reads the
package's observation from the fitted SPA basis.
An otherwise successful evaluation with incomplete or unknown applicable
coverage has status `provisional_worker_warning_coverage`. The raw convergence
flags continue to describe warnings observed during the relevant phases.
For supported fitted scikit-learn composites the report can also describe
the warning coverage of stored training coordinates, including coordinates
reused from a pipeline cache. When prediction delegates through custom code,
this evidence describes the identifiable stored components at entry. An
application-owned cache that returns an array without its fitted transformer
cannot establish how those coordinates were produced.

For an ordinary subclass override of `fit_transform`, the stored observation
covers package projections during the entire method, including work before or
after a call to `super()`. A subclass that only returns its fitted anchor
coordinates can therefore qualify. When only a delegated part of a custom
method was observable, a recorded handoff still counts. An older fitted SPA
stage with no usable observation has unknown coverage when its training
coordinates are reused.

`fit_times_`, `n_iter_`, `converged_`, and `convergence_warnings_` expose fit
diagnostics. `n_iter_` records CD/MU factorization iterations or SPA's selected
anchor count; it is not a prediction-iteration or NNLS-iteration counter.
`classifier_n_iter_`, `classifier_converged_`, and
`classifier_convergence_warnings_` report the final classifier separately;
`classifier_n_iter_` is `None` for KNN. The overall convergence flag and warning
list include factorization, any training reprojection and classifier fitting.
Classifier fit timing includes scaler fitting for SD KNN or logistic regression.
Prediction diagnostics are recorded per call in evaluation reports, as described
under [prediction state and diagnostics](#prediction-state-and-diagnostics).

For MU, an entirely zero matrix after fitted feature selection has the exact
fixed-basis solution of zero coordinates. The package returns that solution
without MU iterations for its standard unregularized Frobenius configuration,
and reports a successful transform. Full input validation still applies,
including to discarded columns. This shortcut applies only to exact zeros.
The fitted classifier then predicts from those coordinates using its existing
scaler and decision rule.

With `mu_projection="batch"`, ordinary inputs retain the scikit-learn calculation.
For float32 queries, tiny fitted basis entries or a floating-point failure first trigger a retry
with float64 copies of the query and basis on a temporary estimator. Internal
underflow remains an error; only final output rounding allows underflow.
The fitted estimator and its arrays are not changed by this retry.

For float64 queries with tiny positive basis entries, a bounded retry scales
the basis by a power of two and the query by its square, then restores the
coordinates. This coupled scaling preserves the uniform initializer and the
relative-error stopping rule in exact arithmetic. It requires reversible
scaling, conservative exponent bounds and valid positive products. These checks
do not guarantee every subsequent floating-point operation; a numerical failure
returns to logarithmic recovery. The retry uses a temporary estimator without
changing the fitted basis or adding a public setting.

Positive query entries below the square root of the input dtype's smallest
normal value enter numerical recovery directly. Float64 problems outside the
scaling bounds, ordinary float64 arithmetic failures and failed retries also
enter this recovery. Its general path uses logarithmic arithmetic to preserve
tiny input contributions, with the rank-one exception below. The iterative
recovery paths retain the MU update equations, uniform initialization and
relative-error stopping rule for the observations supplied to the recovery call.
Rowwise recovery retains a separate initializer and stopping state for every
affected observation. Eligible float64 rows can execute together without reducing
across rows; other cases use the serial route. Logarithmic panels reduce repeated
dispatch while retaining guarded layout-sensitive reductions. A qualified capped
vector attempt can retain completed rows before the first capped row. That row
and the remaining suffix are replayed serially in input order; other declined
attempts retain full serial replay. Under admitted positive-tolerance controls,
final speculative updates that cannot produce an accepted result are skipped.
Eligible recovery can reuse guarded basis setup within the call, including
setup from the vector attempt for its first scalar row. Reuse is cleared before
warnings or unknown callbacks and is not retained on the model or across calls.
These paths preserve warning/error behavior but can still add work for capped
or failing calls. These execution choices do not switch the fitted projection
policy or introduce a public setting. The paths
preserve the fitted basis and return the projection dtype described above;
the float32 recovery path converts back only after solving. Nonzero inputs are
not replaced with zeros; a coordinate below the output dtype's representable
range can still round to zero. Unrepresentably large coordinates raise an error.
In the recovery paths, the rank-one closed-form first MU update supplies the
final coordinates; subnormal outputs use exact input ratios to resolve
round-to-nearest ties.

When a rank-one fixed-basis call reaches logarithmic recovery with `tol=0`, it
returns that same closed-form solution directly. It does not construct the
logarithmic initializer or initial residual, or perform discarded MU updates.
Warnings and exceptions from that removed setup no longer occur: a valid
projection can succeed under strict underflow handling where the earlier setup
failed. Output dtype, subnormal rounding and errors for unrepresentably large
coordinates are retained. Earlier native, promoted and scaled attempts keep
their existing order and warning/error handling. Ordinary successful projection,
positive-tolerance recovery and higher-rank recovery keep their existing paths.

Recovery can cost more time and can change rounding and stopping iterations
relative to the ordinary calculation. An exhausted positive-tolerance iteration
cap still emits a convergence warning. Each iterative retry keeps the configured
cap and tolerance; a failed attempt followed by recovery can do more total work
than a single attempt.
An explicit training reprojection uses the same correction as prediction;
joint factorization and the training-coordinate policy remain unchanged.

For a fitting stage that returns successfully, its convergence flag records the
absence of a captured scikit-learn `ConvergenceWarning`. Other warning categories
do not determine that flag. A skipped training projection has
`training_projection_performed_=False` and `training_projection_converged_=None`.
A failed transform raises its error without changing the preceding fit's
`converged_`. Warnings emitted before a solver failure are forwarded;
`evaluate_classifier` retains them together with the failure in its call record.

These flags do not independently verify stationarity, KKT conditions, global
optimality, statistical consistency or agreement across environments. CD and MU
use different stopping criteria: CD measures relative projected-gradient
violation, while MU measures relative reconstruction-error improvement.
Identical `tol` values or iteration counts therefore do not imply equal numerical
accuracy. See [numerical reproducibility](compatibility.md#cdmu-numerical-reproducibility)
for input precision and runtime considerations.

### Guarded logarithmic MU reductions

Eligible logarithmic MU projection and recovery reuse a newly allocated product
workspace to reduce temporary allocation and reduction work. Caller inputs and
the fitted basis remain unchanged. Projection policy, stopping rules and public
defaults are unchanged; no new setting is required.

Two NumPy/SciPy pairs qualify for this acceleration: 2.5.4/1.18.1 and
2.5.2/1.18.0. Each also requires the expected SciPy source and numerical
bindings. When the source is unavailable or a required binding is missing,
the package uses the standard reduction. The owned float64 route
preserves the qualified stable-reduction order; `FloatingPointError` retains scalar recovery
on the original operands. Library upgrades may disable acceleration until
requalified.

Benefits depend on the workflow, and some small or capped requests can be
slower. The [development decision](../research/engineering/development-protocol.md#guarded-logarithmic-mu-reductions)
records the measured gains, adverse cases, setup cost and maintenance scope.

### Prediction state and diagnostics

In current source, standard `NMFClassifier` prediction preserves learned arrays
and package-owned fitted state. Projection uses a shallow local decomposition
object for execution settings and temporary bookkeeping; it shares the learned
basis rather than copying it. Existing dtype recovery still makes numerical
copies when needed. Changes to projection execution controls between calls take
effect without updating the stored decomposition during prediction. Eligible
explicit QR calls may populate a transient external weak cache for that shared
basis; this is separate from model-owned state and is not serialized with the
estimator. See [QR preparation reuse](#reusing-prepared-qr-factors).

The `last_transform_converged_`, `last_transform_warnings_`,
`last_transform_error_` and `last_transform_seconds_` estimator attributes used
by version 0.3.3 are no longer created or updated. For labeled evaluation, read
the corresponding fields from that call's report instead:

```python
from supervised_nmf.evaluation import evaluate_classifier

report = evaluate_classifier(model, X_validation, y_validation)
diagnostics = report["diagnostics"]
print(report["status"], diagnostics["last_transform_converged"])
print(diagnostics["last_transform_error"])
print(diagnostics["last_transform_seconds"])
```

Read `last_transform_converged` together with the evaluation status. When the
package's rowwise MU solver observes rows reaching the iteration limit at
positive tolerance, `last_transform_mu_rowwise_capped_rows` gives the number
of distinct rows it observed at the limit. The accompanying
`last_transform_mu_rowwise_query_rows` gives the number of input rows in that
projection. A custom prediction method can project more or fewer rows than
the number of predictions it returns. The convergence flag is false even
if a concurrent warning filter diverted or suppressed the message.
`last_transform_warnings` lists the convergence warnings captured during the
projection.

When a held-out prediction completes, `prediction_mu_rowwise_cap_observed=True`
records that at least one row in a projection attributed to this evaluation
reached its iteration limit at positive tolerance. The evaluation has status
`provisional_nonconvergence` even if a later projection finished quietly and
the cap warning went to another caller. The `last_transform_*` fields
continue to describe the latest reported projection.

For a direct fitted NMF or an NMF identified from a stored pipeline or
refitted search, the object returned by a prediction method can run another
projection when the evaluator unpacks the result, extracts probabilities,
or validates labels, probabilities or margins. When it observes a rowwise
MU cap on that NMF here, the evaluator can record
`output_mu_rowwise_cap_attribution="unresolved"`. A result object can
discard the coordinates and return cached values. An otherwise valid
report has status `provisional_projection_attribution`. If the public
method itself also produced an attributed cap, both observations appear
and the evaluation retains `provisional_nonconvergence`.

Some fitted pipelines change columns, and some refitted searches consult a
custom template before dispatching to the fitted winner. If the NMF stored
at evaluation entry reaches a rowwise MU limit while the evaluator checks
for, retrieves or invokes the wrapper's prediction methods, or extracts
and validates labels or scores from their results, the report can record
`wrapped_mu_rowwise_cap_attribution="unresolved"`. A descriptor,
preprocessing step, template tag, fitted classifier or result container
can project on that same NMF independently of the returned labels or scores. An
otherwise valid report then has status
`provisional_projection_attribution`. A captured convergence warning, a
changed refit, or worker warning coverage gap retains its existing status.
A failed call retains its exception information and has no measured metrics.
`ConcurrentOperationError` continues to propagate to the caller.
Serial prediction timing includes result unpacking and probability extraction
and ends before output validation. Both forms of observation finish before
metric calculations and report formatting.
The evaluator observes the original fitted recipient on the calling thread
with an identifiable execution owner. A replacement estimator, a separate
task, or work delegated to another worker can fall outside that observation.
An absent field means the evaluator recorded no cap on this path. It does
not certify convergence of arbitrary wrapper code. Consumers that enumerate
report statuses or operation names should allow the values described here.

On a failed projection the count includes confirmed native results preceding
the failure. If identifying further capped rows would repeat a user-defined
numerical comparison after the failure, the count is a lower bound. Rows
discarded before their results were accepted do not contribute to the count.

If `diagnostics.get("projection_worker_warning_coverage") == "incomplete"`, a
true convergence flag means the caller observed no convergence warning for
that projection. A worker may still have issued one.

During held-out evaluation, a scikit-learn BallTree can call a user-defined
distance in another process. When the package calls a recognized fitted KNN
prediction method that can execute this way, it sets
`diagnostics["knn_worker_warning_coverage"]` to `"potentially_incomplete"`.
An otherwise valid report then has status `provisional_worker_warning_coverage`.
The field describes where the distance might have run. The warning list
contains the warnings the evaluator observed. A quiet callback can receive the
same qualification. The labels, probabilities and metrics remain available.
After a recognized prediction completes on the same fitted tree, an
unchanged caller-side distance counter is evidence that the query ran in
workers, even if a voting callback replaced the backend's last job. A vote
can also reset the counter after a caller-side query. If the counter started
and ended at zero, the evaluator also looks for a new multiworker assignment
on the same process backend. A vote that replaces the original assignment
with an empty one still leaves this evidence on a recognized, completed path.
If the vote hides both observations, attribution can remain unresolved.
On a recognized path, a negative worker count can resolve to one. The
evaluator checks whether the available CPU limits establish this before and
after prediction. A vote may still use several processes to compute its
weights. A vote can restore a previous positive tree count as well as zero.
When the effective worker count is unknown, an unchanged count after voting
cannot establish where the distance ran. A new nonempty process job can
support the informational attribution. Joblib's
nested thread and child-process fallbacks can also establish caller-side
execution.

If a prediction fails, another thread can still have submitted work on the
same backend. To qualify the failure, the evaluator looks for the recognized
prediction's own process dispatch or a vote reached after its neighbor query.
When the execution path cannot be identified, a new process job supports
only the informational attribution. The original exception and observed
warnings remain in the report. A vote that replaces the distance query's job
record with an empty job and then raises can still be identified from its
position after the completed neighbor lookup.

Recognized paths include stock standardization, min–max scaling, literal
identity transforms, and numeric imputation with its fitted missing-value
indicator. The distance and voting functions can be ordinary Python bound
methods and built-in callables such as `math.dist` and `numpy.asarray`.
Numeric pandas frames can carry string column names, standard row
indexes including categorical and hierarchical indexes, and ordinary scalar
metadata such as a units string. The evaluator uses the row values positionally.
For table output, the evaluator checks how the fitted transformer supplies
its column names. StandardScaler, MinMaxScaler, Normalizer and Binarizer
reuse input names. PCA and FeatureSPA generate component names, BinaryScreening
selects input names, and SimpleImputer can append its fitted indicator's
names. The checks cover the stock scikit-learn pandas adapter and the corresponding
Polars adapter when its library is loaded. A directly evaluated pipeline
can pass numeric Polars output through consecutive recognized transforms
or a stock identity step to its KNN head. The evaluator checks the frame's
storage and methods without converting the data again. In a fitted search,
it also recognizes named Polars inputs whose columns all have built-in
integer or floating-point types. This check reads the schema without
evaluating the rows or constructing registered extension types. In either case,
custom table conversion can submit work or replace the final estimator before
the query. Custom conversions, naming methods or adapters can therefore
leave delegation unresolved.
A random generator used only to fit PCA does not affect this prediction
check. A stock SPA projection can also precede a KNN query. If prediction
fails after SPA could have submitted its own jobs, backend work alone does
not establish that the KNN ran.

Custom transforms, distance functions and voting callbacks can run additional
searches or replace the estimator or scheduler during prediction. The
evaluator may then be unable to identify where a particular distance ran.
For an opaque pipeline, fitted search, or KNN with a custom comparison
that can run before its distance query, a separate diagnostic can record
`knn_worker_warning_attribution="unverified"`. It means the fitted path
contained a Python-distance BallTree and its active process backend recorded
new work during prediction. The evaluator could not establish whether that
work ran the stored distance. A callback can bypass the KNN and submit
unrelated work on the same backend. This observation alone leaves the
evaluation status, metrics and warning list unchanged.

An absent diagnostic gives no assurance about work hidden by application
code. For example, a callback can change the backend before submitting a job.
An application can also restrict which execution details Python may inspect.
When that makes an observation unavailable, evaluation continues with the
evidence it has. The prediction can still return its values or raise its own
exception.
Recognition checks the public methods, state used during prediction, input representation
and selected scikit-learn helper bindings. Extension arrays, application
hooks and changes deeper inside a dependency can obscure which code executed.

The report retains `last_transform_warnings` and adds
`last_transform_performed`. When projection was not attempted, the latter is
`False` and `last_transform_converged` is `None`; a fit-only report must not
reuse an earlier prediction's status. Projection failure is distinct from a
classifier failure after successful projection. Calibration and shared
representation study reports use the same call-local convention.

Older serialized models may still contain `last_transform_*` attributes.
Prediction leaves those historical values untouched, and standard evaluation
ignores them when reporting a new call. Do not use them to infer that call's
convergence. Custom estimators with their own diagnostic contract retain their
existing handling. Direct prediction methods keep their usual return values,
warning forwarding and exception behavior.

Evaluation recognizes the estimator's stock transform when a custom predictor
saves it, assigns another fitted classifier's bound `transform`, then calls
the saved method. When a custom predictor calls the stock transform through
a descriptor or borrowed wrapper, the wrapper must assign the corresponding
`last_transform_*` attributes on the evaluated estimator to publish its own
diagnostics for that call. Reassigning the same value counts. A change confined
to a private backing field is invisible to this observer.

When an override returns the first inherited prediction after a second one
fails while looking up the transform, projecting the data or calling the head,
evaluation retains the stock diagnostics or ordinary stored custom fields
from the first completed prediction. It makes a shallow copy of plain
lists, dictionaries and NumPy arrays in those fields. If any diagnostic uses a
property or the estimator customizes attribute lookup, evaluation reads the
custom fields together at report time, so they can reflect later work.
A propagated error retains the diagnostics available for the failing attempt.
If the override runs its own classification head or chooses among several
successful results, evaluation can only report the projection calls and
diagnostic assignments it observes.

### Concurrent prediction

Simultaneous predictions can conflict even when neither caller changes the
fitted model. When `sys.flags.context_aware_warnings` is absent or false,
Python warning capture uses filters shared across threads. This includes
CPython 3.11 through 3.13. With the flag enabled, warning capture is local
to the calling context. Native thread limits can be shared in either mode.
The `knn_n_jobs` and `projection_workers` settings control workers inside a
single prediction. Two application threads can contend even with both set to one.

When a call needs to capture process-wide Python warnings or set native thread
limits, it takes ownership of that shared state until it has restored the
limits or finished forwarding the warnings. If another Python thread needs
the same state during that interval, it immediately raises
`supervised_nmf.ConcurrentOperationError`, a subclass of `RuntimeError`.
This applies across estimator instances. Dense input validation and head
prediction can enter scikit-learn warning contexts, so a competing call may
be rejected before checking the input width. With process-wide warning filters,
the stock `NMFClassifier` methods for fitting, transformation, prediction,
scoring, `get_support` and `get_feature_names_out` take ownership on entry,
including when a subclass inherits them. This covers `fit_transform` as well
as fitted-state tags, delegated fitting and projection, and scikit-learn's
output configuration and feature-name callbacks. When a direct classifier
transform is rejected on entry, a fresh call-local projection report
records an unperformed projection, unknown convergence and zero projection
time. A retry after the owner returns starts a separate call. Looking up
an optional prediction method, even with `hasattr(model, "predict_proba")`,
can also raise `ConcurrentOperationError` because checking a fitted head's
capabilities can run user code. Retry the lookup after the owning call returns.

Looking up `NMFClassifier.get_feature_names_out` can also invoke user code.
The package takes warning ownership while its descriptors resolve the name
on a class or an instance, including delegation to a feature-name provider
later in the method resolution order. It does the same when its installed
fallback handles that attribute name. With process-wide warning filters,
accessing the attribute, including through `hasattr` or when saving a bound
method, can therefore raise `ConcurrentOperationError`. Calling a saved stock
method acquires ownership again. A failed lookup with a `str` subclass as its
key can also enter this scope, because comparing the key to the feature name
can run user code even when its spelling differs. A subclass can supply its
own lookup hook or getter directly. Code it runs before entering a package
method or after that method returns controls its own warnings.

`NMFClassifier`, `BinaryScreening` and `FeatureSPA` take warning ownership
when an instance looks up scikit-learn's conditional `set_output` method.
The availability check can read a subclass's output settings and feature-name
provider. On interpreters with process-wide warning filters, even
`hasattr(model, "set_output")` can raise `ConcurrentOperationError` while
another thread owns warning capture. Retry after the competing call finishes.
Calling the method through the public class or a previously saved binding
also takes ownership before checking availability or changing output settings.
The stock classifier still has no instance `set_output` by default.
Calling a subclass's own override or the scikit-learn mixin directly can
run user code outside the package scope.

For standalone `BinaryScreening`, ownership covers `fit`, `transform`,
`get_support` and `get_feature_names_out`. For standalone `FeatureSPA`, it
covers `fit`, `transform`, `fit_transform` and `inverse_transform`. The
package-defined transforms hold ownership through scikit-learn's output
conversion, including its final feature-name lookup.

Scikit-learn defines `BinaryScreening.fit_transform` and
`FeatureSPA.get_feature_names_out`. When called directly, these inherited
methods can run callbacks outside any package-owned warning scope. For example,
screening metadata routing or a fitted-state tag hook can emit a
`ConvergenceWarning` while another thread is evaluating a model. With
process-wide warning filters, the evaluation can record that unrelated warning
and report `provisional_nonconvergence`. If the independent caller configured
that warning to raise, its callback can instead continue past the warning and
perform subsequent actions. A later `ConcurrentOperationError` cannot undo
those actions. Conversely, a temporary filter installed by the independent
caller can suppress the predictor's own convergence warning and leave its
evaluation status `valid`.

An external queue can run the same saved method on the same worker for either
the predictor or an independent caller. If the queue keeps that assignment
private, the package cannot tell which caller's warning policy applies when
the warning is issued. With process-wide filters, if either caller relies on
exact warning delivery, schedule the entire independent operation, including
installing and restoring its filters, before the evaluation starts or after
it returns.
Separate processes also isolate warning state when the callbacks can run in
different processes.

#### Coordinating independent requests

Independent requests in one application can take turns on their original
threads. Create one lock for all participating callers and acquire it before
setting up each request's warning policy. For example, an application that
records prediction warnings can use the following function with a fitted model.

```python
import warnings
from threading import RLock

prediction_lock = RLock()


def predict_with_warnings(model, X):
    with prediction_lock:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            labels = model.predict(X)
    return labels, caught
```

The returned list contains the warnings delivered to that caller's recorder.
The warning policy is restored before another thread can acquire the lock.
Callbacks run where the prediction would normally run them. All callers sharing warning
state or native limits must use the same lock for this ordering to hold.
Keep the model and inputs stable during each request. If a callback starts
background work that relies on the request's warning state or native limits,
that work must finish inside the relevant scope. Waiting for a thread that needs
the same lock can deadlock.

If an NMF KNN or logistic classifier needs to return both labels and
probabilities, use `labels, probabilities = model.predict_with_probabilities(X)`
inside the same scope. It projects the input once and keeps both responses
inside one guarded call. If you call `predict` and `predict_proba` separately,
hold the same application lock across both calls to keep other participating
callers from entering between them. The joint call can itself raise
`ConcurrentOperationError` if another thread already holds the guard.

On interpreters with process-wide warning filters, threaded CV workers in
scikit-learn 1.9.1 and 1.10.0 set up warning scopes before they call the estimator.
For independent folds, use serial execution or the Loky example in
[Cross-validation with scikit-learn](#cross-validation-with-scikit-learn).

Brute-force KNN queries also delegate native thread control to scikit-learn.
The package allows the same thread to enter its guards more than once.

After the owning call returns, the other caller can retry. Use separate
processes with a per-worker numerical-thread budget when concurrent requests
must all run. Independent application or third-party code can still change
warning hooks and native limits outside the package's control. Keep refitting
and changes to estimator parameters separate from prediction on that estimator.
Third-party KNN query counters may change during prediction even though learned
parameters do not; byte-identical serialization after prediction is not promised.

On interpreters with process-wide warning filters, one KNN query can create
competing scikit-learn worker threads. Before calling a KNN directly or as
the final estimator in a pipeline, package prediction, evaluation and
calibration check whether it can perform the requested calculation safely.
They raise `ConcurrentOperationError` before dispatch if the worker count
or execution method cannot be established safely. This includes custom
Joblib backends whose worker-count callback would be needed to make the
decision. Rejection precedes that callback and any warning it would emit.
If a pipeline exposes its fitted steps only through a custom accessor, this
check can also reject a serial call before identifying the final estimator.
Use an ordinary pipeline with inspectable fitted steps in that case.

A newly fitted `NMFClassifier` with `classifier="knn"` uses one KNN worker by default
(`knn_n_jobs=1`), including when an outer Joblib context requests several
workers. Cross-validation can parallelize its folds independently. SPA
projection and native numerical thread limits have their own controls.

`NMFClassifier.fit` validates `knn_n_jobs` only for the KNN head. Stock KNN accepts
`None` or a nonzero Python or NumPy integer and rejects booleans.
[Checked KNN](#checked-knn) requires a Python or NumPy integer equal to
`1`, excluding booleans. The logistic
regression and linear SVM heads ignore this setting. If you switch a fitted
model to KNN with `set_params(classifier="knn")`, the next fit checks the
stored value.

For two-worker prediction on an eligible stock Euclidean tree, fit
with `knn_policy="stock", knn_n_jobs=2`. With ordinary Joblib settings, the
package selects Loky for the query. Both uniform weighting (including `weights=None`) and
distance weighting support this route. The first query can incur process startup and data
transfer costs. Repeated queries on eligible large trees can reuse a
temporary mapping of the four native tree buffers. The package checks
their contents before reuse. Small queries can be faster with one worker.

To let the calling application choose the stock backend and worker count,
fit with `knn_policy="stock", knn_n_jobs=None` and select them for prediction.

```python
from joblib import parallel_config
from supervised_nmf import NMFClassifier

model = NMFClassifier(knn_policy="stock", knn_n_jobs=None).fit(X_train, y_train)
with parallel_config(backend="loky", n_jobs=2):
    labels = model.predict(X_test)
```

An explicitly selected backend uses its native task transport. With
`knn_n_jobs=None`, a worker count alone can select threads for a tree
query. On interpreters with process-wide warning filters the package can
then raise `ConcurrentOperationError`. Actual process workers use Joblib’s
Python environment. Keep the caller’s and workers’ numerical dependencies
consistent.
Select a process backend explicitly for parallel tree queries when the
package cannot verify the fitted tree or its execution settings. This
includes custom weighting callbacks and modified heads. A model loaded with
memory mapping or an active NumPy floating-point error callback can also
require explicit backend selection.

A model saved by v0.6.5 or earlier retains the worker count stored on its
fitted KNN. The constructor setting for a restored estimator is
`knn_n_jobs=None`, which preserves its historical setting on cloning or
refitting. If the fitted head's count is `None`, use an explicitly selected
Loky backend for a parallel tree query. To choose one KNN worker on that fitted model, set
`model.classifier_.set_params(n_jobs=1)` for an unscaled head, or
`model.classifier_.set_params(knn__n_jobs=1)` for an SD-scaled head. To
use one worker on refit, set `knn_n_jobs=1`. This alone keeps the saved policy.
For a caller-supplied scikit-learn KNN or pipeline, configure its
`n_jobs` or step parameter directly. A caller-supplied head set to one
worker retains its native Joblib configuration callbacks, including their
warnings and exceptions. If you supply a custom backend for that head,
its configuration must honor the one-worker request for serial execution.
On interpreters with process-wide warning filters, a newly fitted
package-owned tree with the one-worker default checks the scheduler before
dispatch. On context-aware warning runtimes the backend is responsible for
honoring the fitted worker count.

Changing the KNN worker count can change distances and votes near a tie.
If you change the worker count or backend for a checkpointed search, use
a fresh checkpoint file or directory so all folds use the same settings.
Standalone calibration can reuse saved folds when only inherited Joblib
settings change.

Successful calls preserve the requested calculation. Stock process-backed tree
queries and qualified compiled brute-force queries can run at their requested
width. Even with an outer process backend, scikit-learn can select threads
for a chunked brute-force query. Qualifying compiled brute force requires the actual input
to the head. A call that delegates an intact pipeline or a custom combined
or margin method can therefore require a one-worker retry. The delegated
method can change the input dtype and cause scikit-learn to select a different
kernel. A direct stock query on known coordinates can still qualify. For
ensembles or other estimators that launch their own
internal queries, configure the inner KNN explicitly. Custom code that
changes the backend, estimator or scikit-learn configuration during
prediction also controls the resulting worker schedule.

### Cross-validation with scikit-learn

When `GridSearchCV` or `cross_val_score` runs folds in threads in the same
process, fitting or scoring can raise `ConcurrentOperationError` even if each
fold uses a separate estimator. Their default `error_score=np.nan` can replace
a failed fold's score with `NaN`. A grid search can still refit a model, and
even a finite `best_score_` can hide failed folds for competing candidates.

With process-wide Python warning filters, scikit-learn 1.9.1 and 1.10.0 workers install
the caller's filters before calling the estimator and restore the warning
state they saved on entry afterward. Two threaded workers can therefore
suppress a convergence warning or send a later warning to the wrong recorder
even when the estimator calls run one at a time. A fold can return a score
without an exception in either case, even with `error_score="raise"`. If a
custom scorer uses a convergence warning to compute its score, losing that
warning can change which model the search selects even when every fold
returns a finite score. The scorer can issue the warning after the estimator
returns. If workers restore their
warning scopes out of order, a later warning that the caller configured to
raise can return normally after CV. This can happen even when all fold scores
and the refitted model's predictions match serial execution.

Use `error_score="raise"` to surface fit and scoring errors. For parallel CV,
use Loky when the estimator, data and scorer can be sent to worker processes and
each fold can run independently. This keeps fitting, prediction and scoring
for a fold in the same worker process. For independent folds whose scorer
depends on the caller's thread or updates to objects in the parent process,
run CV serially.
Both examples use the same folds from the training data `X_train` and `y_train`.

```python
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from supervised_nmf import NMFClassifier

model = NMFClassifier(screening="none", projection_workers=1, random_state=42,
                      knn_policy="stock")
splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
folds = list(splitter.split(X_train, y_train))

with parallel_config(backend="threading", n_jobs=1):
    scores = cross_val_score(model, X_train, y_train, cv=folds, n_jobs=1,
                             error_score="raise")

with parallel_config(backend="loky", n_jobs=1, inner_max_num_threads=1):
    search = GridSearchCV(model, {"n_neighbors": [3, 5]}, cv=folds,
                          n_jobs=2, error_score="raise").fit(X_train, y_train)
```

Both CV functions accept these backend settings. In the process example, the
search explicitly requests two workers, each with one native numerical
thread. The workers fit and score the folds. With refitting enabled,
`GridSearchCV` then fits the selected model on the full input data in the
process that called `search.fit`. If other threads in that process
share warning state or native limits, coordinate the search and refit with
those callers. Each fitted NMF classifier uses its default of one KNN worker.
Configure a custom KNN separately through its own `n_jobs` parameter.

For an NMF KNN inside a `StackingClassifier`, set the stack's `n_jobs=1`.
Scikit-learn stacking can use checked KNN. When using the package calibration
or evaluation helpers with a wrapped KNN, pin `knn_policy="stock"` on the
NMF estimator.
A parallel stack can run its internal CV in threads even when the outer
search uses Loky. If you already use an outer search, you can parallelize
independent folds there with Loky and set `error_score="raise"`. Otherwise
keep CV serial. On Ubuntu, repeated retries of the same rejected nested
configuration left worker semaphores allocated until the application exited.
Change the worker settings before retrying and use a fresh checkpoint or
comparison directory for the changed configuration. The package helpers require
a direct `NMFClassifier` for checked voting.

In three-fold logistic regression grids on Windows and Linux with Python
3.12, two Loky workers reproduced all 108 serial split scores across SPA, CD
and MU (accuracy and negative log loss). Each search also reproduced the
serial ranking, selected regularization parameter, refit labels and
probabilities. With the threading backend, the Windows SPA grid selected
`C=10` instead of the serial `C=0.1`. On the first eleven rows of the data
used for refitting, the two models predicted identical labels. Their
predicted probabilities differed on each of those eleven rows.

For a completed search, inspect each candidate's per-split test scores in
`cv_results_` across all scoring metrics. With a finite `error_score` such as
`0.0`, a failed fold can have the same score as a successful fold. Check for
`FitFailedWarning` and scoring-failure warnings. If a fold failed or you
cannot tell whether a finite fallback was used, rerun the entire grid on the
original folds with the same seed, `error_score="raise"`, and serial or Loky
execution before using the ranking or refitted estimator.

### Training coordinates

Since version 0.3.0, the default is `training_coordinates="auto"`.
The archived 0.2.0 wheel defaulted to `"fit_transform"`.
For SPA, this resolves to `"transform"`: after fitting the nonnegative basis,
the classifier re-encodes its training observations by fixed-basis NNLS.
Training and prediction therefore use the same fitted basis and projection map.
For CD and MU, `"auto"` resolves to `"fit_transform"`, retaining the coordinates
returned by factorization. The default rowwise MU prediction policy does not
alter this resolution. For a common MU training/query projection policy, also select
`training_coordinates="transform"`.

An explicit `"transform"` re-encodes training observations for any solver.
In version 0.5.0, standalone `FeatureSPA.fit_transform`
also returns fixed-basis NNLS coordinates. Consequently, all accepted
`training_coordinates` settings for a newly fitted SPA classifier resolve to
`"transform"`, including explicit `"fit_transform"`. The fitted
`training_coordinates_mode_` records this resolution. The classifier fits the
SPA basis directly and projects the training observations once during `fit`;
it does not call the standalone projection and then repeat it. For CD and MU,
explicit `"fit_transform"` continues to select the factorization coordinates.

Training projection contributes to `fit_times_["training_projection"]` and
total fit time. A change from anchor to projected coordinates can change a
retrained classifier's predictions and accuracy; an accuracy improvement is
not guaranteed. Report the coordinate policy alongside the solver when
comparing fits. Historical source snapshots and results retain the convention
actually used. Loading does not retrain or re-encode a model; current-format
persistence preserves its saved fit, and the current training policy takes effect
on refit. Older formats are subject to the [persistence support boundary](#model-persistence).

`reconstruction_err_` refers to the classifier's actual training coordinates;
`factorization_reconstruction_err_` preserves the initial factorization diagnostic.

### Fitting and transforming together

`NMFClassifier.fit_transform(X, y)` fits the complete supervised classifier,
including screening, factorization and the classification head, then returns
projected training coordinates. Standard SPA models reuse an independent copy
of the NNLS coordinates already computed during fit, avoiding a second projection.
CD/MU and custom subclasses or transform overrides retain the fit-then-transform
path. If `fit` replaces the transform or returns a different estimator,
`fit_transform` calls the transform on the estimator returned by `fit`.
Labels are required. The returned array contains projected,
unscaled NMF coordinates; it can differ from `training_coordinates_` when a
CD/MU head was trained on factorization coordinates.

The `fit_transform` method and the `training_coordinates="fit_transform"`
parameter have different roles: the method returns projections after fitting,
while the parameter selects the coordinates used to train the head. Calling
the method preserves that policy. For standard SPA, `fit_times_` already includes
the single training projection; the final array copy is outside that fit time.
For other paths, the additional projection remains outside the recorded fit time.
The operation-scoped projection diagnostics record calls to public `transform`;
returning stored SPA coordinates does not report another transform. Its training
projection remains recorded by `training_projection_performed_` and the associated
convergence/timing attributes. Use `fit(X, y)` when only a fitted classifier is needed.

## Scikit-learn metadata

The estimators declare their input requirements through scikit-learn's public
tag interface:

| Estimator | Input requirement | Target requirement |
| --- | --- | --- |
| `NMFClassifier` | Nonnegative features | Required, binary labels |
| `FeatureSPA` | Nonnegative features | Optional; labels are ignored |
| `BinaryScreening` | Nonnegative features | Required; binary labels are validated during fitting |

`NMFClassifier` retains both classifier and transformer capabilities.
`BinaryScreening` remains a supervised feature transformer, without classifier
tags or prediction methods. Scikit-learn has no general binary-only target tag
for transformers, so callers must still supply valid binary labels. A pipeline's
final classifier tags do not summarize restrictions imposed by earlier steps.

These declarations describe existing requirements. Runtime validation also
checks finiteness, dimensions, class sample counts and usable training features.
Tags do not replace these checks or change fitting, projection or prediction.

`NMFClassifier` and `BinaryScreening` require exactly two classes, with at least
two training observations per class. After array and shape validation, negative
feature values produce a negative-input error. If the target also contains
more than two recognizable classes, the same error reports both problems.
This additional diagnosis covers ordinary integer, integral floating-point and
text labels. If identifying the classes would require comparing custom label
objects, the message reports the negative features alone.

The tags do not imply that every generic estimator check passes; the standalone
SPA coordinate convention below still applies.

## Screening and SPA separately

### Standalone SPA options

```python
from supervised_nmf import FeatureSPA

spa = FeatureSPA(
    n_components=2,
    normalize=True,
    condition_limit=1e12,
    nnls_max_iter=None,
    projection_solver="auto",
    projection_workers=1,
    projection_batch_size=256,
    projection_native_threads=1,
)
```

| Setting and default | When to change it and tradeoff |
| --- | --- |
| `n_components=2` | Choose rank using training data. Higher ranks add anchor-selection and NNLS work and require enough independent anchors. |
| `normalize=True` | L1-normalizes columns only for anchor selection. Choose `False` when original feature magnitudes should influence selection; large-scale columns can dominate, and the unnormalized SPA recovery assumptions apply. Returned anchor coordinates remain on their original scale either way. |
| `condition_limit=1e12` | Limits the condition numbers of the selection-scale anchors, original-scale anchors and fitted basis. A smaller finite value greater than one rejects more ill-conditioned fits. Raising it relaxes rejection without improving numerical accuracy. It does not change the separate batched/QR acceleration guards. |
| `nnls_max_iter=None` | Uses SciPy's default, currently three times the rank. Set a positive integer for a different basis/projection iteration allowance, for example after iteration exhaustion. A larger cap permits more work; it is not an accuracy tolerance. A bounded batched attempt may precede fallback with the original cap, so this is not a shared total-work budget. |

The four [projection controls](#spa-projection-execution) have the defaults
shown above. They and `nnls_max_iter` affect subsequent standalone transforms
without refitting. Rank, normalization and condition admission affect the next
fit; changing them does not alter or requalify the existing basis.
`nnls_max_iter` also applies to basis fitting on the next fit. The standalone
[training-coordinate convention](#standalone-spa-coordinates) now uses the
same fixed-basis NNLS map as the SPA classifier.

### SPA basis fitting

Version 0.3.3 fits the basis by guarded batched NNLS against the selected
original-scale anchor columns. It uses the same fixed-anchor nonnegative
least-squares objective as the previous public SciPy column loop. At least
32 features and a nonnegative full-rank design with condition number at most
1e4 are required for batching. Numerical blocks contain at most 256 target
columns. Feasibility and original-design KKT checks qualify each result;
ineligible designs and failed numerical checks use public SciPy NNLS.

The helper uses normal equations, which square conditioning. Coefficients can
lose precision near the acceleration limit even when residual and optimality
checks pass. The acceleration guard is separate from `condition_limit`, and
the fitted basis must still pass the existing rank and condition checks.
If reversible common scaling is unavailable before a solve, basis fitting
retries the public column loop on the original inputs. It checks the results
using reversible changes of units for each design column and target.
For eligible two-component fits and flagged higher-rank fits, this route
also checks the whole basis with exact arithmetic on the original inputs.
When the conditioning check
has already returned an exact basis, there is no second refinement.
Scaling that loses information raises `FloatingPointError`. Projection
retains its own numerical-range behavior described below.

Basis fitting runs in the calling process and does not use the projection
execution controls. Explicit iteration caps below three times the rank use
SciPy directly for ordinary-range inputs. Otherwise, a batched attempt is
bounded by three times the rank before fallback receives the original cap.
This preserves the objective, not bitwise results or universal stopping parity.
Loading a current-format model preserves its stored basis; refitting uses
this implementation. The constructor is unchanged. New two-component
fits store a private sensitivity flag for subsequent projections.

### SPA projection execution

AOCL environments automatically use a package-side dimension-padding workaround
for explicit matrix products in SPA's NNLS basis and projection solves.
MKL-only environments retain direct multiplication. This preserves the NNLS
objective and its numerical checks without changing the installed AOCL library.
This is a temporary compatibility measure. Padding will be bypassed for verified
AMD-fixed runtimes and removed when the supported AOCL builds no longer require
it; unqualified versions retain the safeguard. See the
[implementation, evidence scope and retirement policy](../research/engineering/aocl-nnls-workaround.md).

These controls apply to both `FeatureSPA` and `NMFClassifier(solver="spa")`.
They affect fixed-basis projection, including `FeatureSPA.fit_transform` and
the training projection of newly fitted SPA classifiers. They do not control
anchor selection or basis fitting. CD/MU ignore valid SPA projection controls.
Parallel SPA projection is available with [checked KNN](#checked-knn).
The neighbor query and vote still use one worker. The checks apply only to
the coordinates the selected projection and any scaling actually produce.

`projection_solver="auto"` attempts batched NNLS for at least 32 query rows.
`"batched"` also attempts it for smaller queries. Both require a nonnegative,
full-column-rank design with condition number at most 1e4, a conservative
acceleration guard independent of SPA's existing model condition limit.
Solutions undergo finite, nonnegative and original-design KKT checks. Failed
checks, ill-conditioned bases and small explicit iteration caps use public
SciPy NNLS with the original cap. Its errors propagate. The usual limit on
batched pivot rounds is the smaller of the supplied cap and three times the rank.

For fixed-basis projection during training and prediction, the built-in
string `"auto"` selects at most **two pivot rounds** when the design has
8–24 components, at most 64 features after screening, an
estimated condition number of at most 512 and a strictly positive Gram
matrix (every pair of components overlaps). The 32-row threshold applies
separately to each worker call and scaling group. Once a group qualifies,
the same pivot limit applies to its last block, even if that block is short.
Unresolved rows receive checked SciPy solves with the original iteration
limit. The two-round policy does not apply to basis fitting, explicit solver
choices or fallback from `"qr"`.

Stopping early can save work when queries use many different sets of active
components. If many queries share a set and need more pivots, the separate
SciPy solves can cost more than continuing to share a factorization. For
such workloads, try `projection_solver="batched"` to retain the usual pivot
limit. Use `projection_solver="scipy"` to select the checked row-wise solver
for every query. All routes preserve the NNLS objective. Floating-point
coefficients need not be bitwise identical.

In both basis fitting and fixed-basis projection, normal equations can lose
a small coefficient even when the residual and gradient checks pass. The
batched solver also checks for small positive coefficients and for zero
coefficients whose gradient is too close to zero to distinguish a genuine
bound. It uses the estimated condition of the design and the scale of each
right-hand side. Affected rows are recomputed by the checked SciPy solver
with the original iteration cap. These additional retries preserve already
verified coefficients in independent groups of columns with disjoint
support. The combined result must still pass the original batch checks
to replace a previously qualified row. This safeguard reduces sensitivity to
query count and partial worker blocks. It cannot guarantee exact support
or identical predictions for arbitrarily close neighbors. Refit previously
trained models to refresh their bases and stored training coordinates.

Both basis fitting and projection check final SciPy NNLS coefficients for
finiteness, nonnegativity and first-order optimality using the design and
target. An incorrect solution can otherwise change a prediction with the
query batch size. These checks evaluate or bound the residual independently
of the norm reported by SciPy. They add work to direct solves and fallback rows.
For an exact copy of an anchor, the distance of the coefficients from
the corresponding unit vector can bound the residual. A reordered dot
product can also establish a strict pass when its scales are positive
and large enough for the rounding allowance to cover both orders,
including underflow. Uncertain cases use the
original reduction order.

For bounded positive dense blocks, SPA can verify the gradient without
storing the full residual. It independently recomputes the Gram and
cross products from the original design and targets. The acceptance
threshold reserves room for rounding in both gradient calculations.
An uncertain result falls back to the explicit residual check on the
whole block. The separate check for small or lost coefficients still
applies.

For nonnegative inputs within the common binary scaling range, a large
coordinate can mask an error in a much
smaller one. If a coordinate with positive target overlap passes only
because of the row-wide rounding allowance near a bound, SPA checks that
row by exact refinement within the limits below. An oversized problem
can still qualify after splitting it into independent groups. If the row
cannot be resolved this way, it goes to checked BVLS recovery.
The same check applies to the recovered answer. An unresolved row raises
`FloatingPointError`.

Nearly dependent columns can give very different coefficients with almost
the same residual. This can change a classifier decision even within
`condition_limit`. SPA screens the actual anchor or projection matrix
for this risk. It checks designs with estimated condition above 1e5 for
overlapping columns and for amplification in the original units. With
`D` the diagonal matrix of column absolute maxima, the second screen
triggers when `cond(A @ inv(D))**2 * max(D.diagonal()) / min(D.diagonal())`
exceeds 1e10. These are numerical safeguards, not bounds on the coefficient
error. Refit existing models to update the basis and training coordinates.

**Sensitivity to the fitted basis.** With at least two anchors, small
differences between substantial mixing weights can matter even when no
single weight is small. Opposing query residuals can cancel the common
part of those weights. For anchor matrix `A`, fitted basis `H` and diagonal
matrix `D` of anchor lengths, the basis in unit anchor directions is
`D @ H`. A perturbation of the basis changes the gradient by a term
proportional to the residual. On a fixed set of positive coefficients,
solving the normal equations can amplify this term.

SPA requests supplemental checks on the basis and subsequent projections
when `cond(A) * cond(D @ H)**2 >= 2**26`. This estimates risk. It does
not guarantee a prediction margin. A bound using `cond(D) <= cond(A)`
can rule out the trigger without a second condition estimate. If both
the anchor columns and the fitted basis rows have disjoint supports, this
test is unnecessary. The original condition limits and verification still
apply. Refit existing models to obtain this decision.

Two-component SPA applies additional checks to nonnegative problems. Even
when the residual is small, a near-zero coefficient can affect a decision
after scaling by a small training standard deviation. For columns normalized
to unit length, let `rho` be their inner product and `u` their inner products
with the target. The signs of `u[0] - rho*u[1]` and `u[1] - rho*u[0]` determine
which coefficients are positive for independent columns. The margin for a
weak contribution or uncertain sign is `2**-26 * max(u)`. For very tall
designs with `m` rows, the multiplier increases to `16 * eps * (m + 1)`
when that is larger, to allow for rounding in the dot products.

**Basis fitting.** SPA checks the scale and spread of the anchors, the
relative lengths of the fitted columns and the angle between them. A
length ratio of at least `2**26`, or `1 - rho**2 <= 2**-12` for either
pair of columns, triggers a full basis check. Other features can mix
even disjoint anchors. SPA also checks for weak positive contributions
and uncertain or inconsistent signs, including apparent zero weights.
One risky feature can trigger refinement of the entire basis. Copies
of an anchor have a known unit solution and can be corrected directly.
When the inputs require binary rescaling, all groups of basis features
are checked together before accepting the correction.

**Training observations.** Distinct observations can project close together
even when their anchors are well separated or have disjoint support. SPA
checks both anchor coordinates and estimated training projections, including
solutions on an axis. Small spread or a close pair of distinct anchors can
flag the fit directly. Otherwise SPA screens the projected coordinates of
all training rows. It compares full observations when estimates coincide
so that exact duplicates alone do not count as distinct neighbors.

Two staggered grids search at a scale of about `2**-26` times the largest
coordinate. The projection search widens to allow for rounding in long dot
products and cancellation when solving the two-column system. Nearly
parallel columns, very unequal lengths or nonfinite estimates can flag the
fit directly.

When the basis still needs a screening decision, SPA includes proposed
anchor identities in its estimate. A positive decision stays in force.
A negative decision can be reused only if the stored basis matches the
screened basis. Otherwise SPA screens the stored basis. The fitted flag
applies to training and future projections, including short worker blocks.
The estimates only select checks. The solver still computes the returned
coordinates. This search costs at most O(n log n + n p) for n observations
and p features before refinement.

**Projection.** A sensitive fit or nearly parallel design columns trigger
checking of both coefficients for every nonnegative row. Otherwise SPA
checks rows with a weak contribution or an uncertain or inconsistent sign
where the design and target overlap. A nonsensitive projection with
disjoint design columns skips this supplemental check.

Full basis refinement requires every feature in every scale group to
qualify. When only anchor copies need correction, the supplemental checks
apply to the changed copies. In either case a failed qualification leaves
the previous basis intact. A feature that is nonzero only where both
anchors vanish can retain a zero coefficient pair. In this case, the
squared residual is the sum of the
squared norms of the feature and its reconstruction, so zero is optimal.
SPA checks the supports directly because a product can round to zero
through underflow. All other checks still apply.

These thresholds identify numerical risk. They cannot certify a classification
margin. New fits record the sensitivity decision. Refit older serialized
models to obtain it.

The additional checks apply after the required solver succeeds. Even when
the full two-column design exceeds the work limits below, a selected row
can still qualify through exact matches or reduction to independent
groups. If reduction cannot fit the limits, a supplemental check retains
the previously checked answer. A required check still fails on an
unresolved row. Iteration limits of one or two leave the previous solve
unchanged. Limits of three through five retain the capped active-set method.
With the default or a limit of at least six the two-column solve evaluates
the possible faces directly. Repeated targets can share exact products
within one projection call. Reuse across blocks requires a byte-identical
scaled design. Reusing answers also requires the same distinct targets.
The solver still checks
the answers in the original order. The checks can increase prediction time,
especially near a coordinate boundary or when many rows need refinement.
Even one sensitive pair can increase both fitting and prediction time for
the default classifier. A new query can fall near the decision boundary
between those observations even when it is far from both.

For blocks of zero-or-one targets, the solver can count shared ones when
the design is also binary. For other eligible designs it sums selected
integer parts of the design and combines them before rounding. Repeated
binary rows can share these sums. The solver checks binary targets
separately from the design, including when a single target spans many
features. For 8,193 through 65,536 features it can retain one packed
design and its Gram products across blocks, even when the targets differ.
Single queries can use the integer parts directly. Multiple queries can
share float64 copies of the same exact integers.
This can increase temporary memory while the solver checks a block.
It can sum selected entries over feature slices without changing
the groups of rows used for verification. These shortcuts preserve the
required solver call and the checks on the returned coefficients.

When using packed products, the two-column solver packs at most 262,144
input values at a time into integer arrays. It can share design products
across groups of targets or sum exact products over feature slices to stay
within this limit. Direct counts for fully binary inputs need no such packing.
When the design fits, a target that cannot be packed losslessly uses
scalar exact arithmetic. Other eligible targets in the block can still
share packed products. The solver rounds coefficients in input order.
Mixed blocks can require additional temporary space for both forms of
arithmetic. The packing limit bounds the input to each operation. It
does not cap total memory. Concurrent workers have separate workspaces.

**Checks at higher ranks.** With three or more components,
SPA checks the inner products of training observations with the fitted
basis directions. Even widely separated observations can have nearly
identical projections. A small difference can disappear in a dot product
even when every projected coefficient is large.

Let `c` be the inner products with the unit directions and `G` their Gram
matrix. In these units the optimal weights satisfy `0 <= z <= c` and
`G z >= c`, with equality in the latter wherever the weight is positive.
Two nearby solutions should therefore have similar inner products on
their common positive coordinates. Inactive coordinates can differ.
SPA checks for neighbors separately on each coordinate, using a scale
of `2**-26` times the largest inner product with an allowance for rounding.
It removes rows whose remaining upper bounds cannot satisfy the gradient
conditions, repeating up to three times. Coincident vectors of inner
products trigger checking if observations differ on the basis support.
Exact duplicate observations alone do not. SPA compares surviving
inputs on the basis support to handle different rounding of repeated
rows. This screen estimates risk. It cannot certify a classification margin.

Even well-separated training projections can be affected by a small error
in a mixing weight. A large query residual can amplify that error. For
each fitted feature, SPA multiplies each weight by the length of its
anchor and compares the contributions with the largest one for that
feature. It checks small positive contributions and apparent zeros where
the target overlaps the anchor and the gradient is too small to establish
inactivity. The threshold is about `2**-26` of the largest contribution,
with an allowance for rounding. The selected anchors and their exact
copies have known unit solutions and do not by themselves trigger this
test. With an allowance of at least three iterations, SPA checks for
these solutions before screening the fitted basis. All entries must
match the anchor exactly. A difference of even one representable step
can carry a mixing weight. The solver must succeed first, and every
changed copy must pass qualification before SPA accepts the identities.
For each copy, an exact unit vector and a matching target prove that
the residual and gradient are zero. Batch checks still apply.
The training screen can rule out separated observations before a
full search. When it uses a different product layout, the preliminary
test widens the distance threshold to cover rounding in both layouts.
Only identical observations can share a representative in that test.
Uncertain inputs use the full search in the original layout. A later
full basis check can retain the qualified anchor corrections.

A positive training screen requests supplemental exact checks for the whole basis
and each projection, including later queries and worker blocks. These
checks use the same qualification and basis acceptance rules as the
two-column checks. Limits of one or two still omit supplemental checks.
An oversized row that cannot be reduced retains its checked solution
when only this supplemental check was requested. The required refinement
for nearly dependent columns still raises on unresolved cases. Refit
older models to use the screen. Sorting the inner products needs temporary
arrays proportional to the number of observations times the rank. The
duplicate check can also copy the training rows that survive the first pass.
Checking many rows at higher ranks can be substantially slower.
When no training screen triggers, SPA still checks individual
nonnegative queries for weak contributions using the fitted basis in
place of the anchors. Disjoint basis directions need no such check.
The screen can reuse complete Gram and cross products from a batched
solve. This can retain additional temporary arrays until screening
finishes. The original solve and verification are still required.

Even distinct exact solutions can round to the same float64 coordinates.
A classifier using those coordinates cannot distinguish the observations.

**Exact arithmetic and work limits.** For flagged full-column-rank designs,
SPA uses exact integer products and rational arithmetic on the stored
inputs. A positive determinant clears denominators during a face solve.
In a block, repeated targets can share work when their bytes and initial
positive coordinates match. Dense blocks can use packed products when
the inputs fit losslessly. Binary targets can use sums over the selected
entries, even on a design that cannot be packed. Higher-rank supplemental
checks can retain the integer design, Gram matrix and face factors across
blocks of a single call. Reuse requires the same design bytes and can
increase temporary memory while a block is checked. On the second use of
an eligible set of positive coordinates, the solver can store its exact
determinant-scaled inverse to replace repeated substitutions with integer
products. This applies to sets of 2 through 16 coordinates when the sum
of the bit lengths of the corresponding integer Gram diagonal entries
is at most 4,096. At most eight factorizations are cached. Targets and iteration
allowances remain independent. SPA checks nonnegativity,
stationarity on positive coordinates and gradient signs on zero coordinates
before rounding. A verified direct SciPy answer may be retained when every
coefficient agrees with the rounded answer to relative tolerance 1e-13,
with zero absolute tolerance. The procedure preserves the NNLS objective.
It can be substantially slower, especially for many queries.

For a repeated full face, the solver can verify the integer identity
`G J = D I` once, where `G` is the Gram matrix, `D` its determinant and
`J` its adjugate. This proves stationarity of `J c / D` for each new
right-hand side `c`. The same map can solve a face with one variable
fixed at zero after checking that variable's gradient. Feasibility,
rounding and final qualification remain specific to each target.
Packed integer products can use float64 reductions when every partial
sum is an exactly representable integer.

Exact refinement allows an initial solve and up to three times the rank in
active-set changes, reduced by a smaller explicit iteration cap. For a
design with `m` rows and `r` columns, the limits are `r <= 64`,
`m*r <= 2**21` and `m*r**2 <= 2**25`. Above these limits SPA handles
zero targets and checks for exact column matches even if the initial
solution favors another column. For nonnegative problems it can discard
columns disjoint from the target, then solve independent groups of
columns separately. Columns sharing any nonzero row belong to the same
group, even when the target is zero there. Rows outside a group's support
contribute a constant to its objective. The rank and iteration limits
apply per group. The entry and product limits apply to the sums over
the compact groups for each target. Unresolved required checks and
coefficients outside the supported float64 rounding
range raise `FloatingPointError`. Increasing the iteration cap cannot
override the size limits. Consider removing redundant features or reducing
rank. Exact arithmetic cannot recover information lost before fitting or
make the solution insensitive to perturbations of the inputs.

Outside exact refinement, if a returned row fails the optimality check,
SPA attempts one bounded-variable least-squares
solve (BVLS) for that row. Reversible powers of two change the variable
units and scale the entire residual uniformly, preserving the objective
minimizer after mapping back. The result must pass the checks again.
BVLS uses the supplied iteration limit, or three times the rank by default,
for its main loop after initialization. Each attempt has its own allowance.
On a nonnegative problem within the work limits, a successful,
finite, feasible BVLS answer that fails verification can receive a final
exact check. This applies to coupled two-column designs and to
overdetermined problems. If the dense limits are exceeded, exact matches
and independent groups can still qualify within the limits above.
A large residual can obscure a small coefficient
in both floating-point solves, even when the residual has negligible
overlap with the design. The check requires at least three iterations of
allowance. When the basis fit cannot use a common scale, it checks the
replacement in reversibly scaled units and verifies the inverse shift.
The replacement must independently satisfy the original-space
optimality test. An unsuccessful or unresolved recovery raises
`FloatingPointError`.
Errors raised by the terminal SciPy NNLS call, including iteration
exhaustion, propagate directly. Numerical checks cannot guarantee exact
coefficients on ill-conditioned problems or identical decisions near ties.

`projection_solver="qr"` requests a shared economic QR factorization followed
by public SciPy NNLS solves on the reduced matrix. The original nonnegative
design must have full column rank and at least twice as many rows as columns;
each group submitted to the solver must have at least 32 right-hand sides.
The estimated condition number of the reduced matrix must be finite and at
most 1e6. This bound is separate from both the batched solver's 1e4 limit and
SPA's model condition limit. It is an admission safeguard, not a guarantee of
coefficient accuracy or identical classifier decisions.

For a fixed design `A = Q @ R` with orthonormal columns in `Q`,

```text
||A @ z - b||² = ||R @ z - Q.T @ b||² + ||(I - Q @ Q.T) @ b||².
```

The last term is independent of `z`, so reduced NNLS retains the original
objective minimizer and the constraint `z >= 0` in exact arithmetic. The
reduced matrix and targets may be signed. They go to the public SciPy solver;
finite, nonnegative coefficients must pass KKT checks against the original
design and targets before the QR result is accepted. Ill-conditioned or
ineligible designs, failed numerical checks and reduced-solver numerical
failures use the guarded solver with its usual pivot limit and public SciPy
fallback. The two-round limit for direct `"auto"` calls does not apply. Explicit iteration
caps below three times the rank retain the current direct SciPy route. Each
fallback receives the original cap, and reference-solver errors propagate;
the cap is not a combined work budget across an attempt and its fallback.

#### Reusing prepared QR factors

Eligible explicit `projection_solver="qr"` calls can reuse an immutable QR
preparation for the same live fitted basis, including across predictions and
eligible process workers. The default remains `"auto"`, and SPA basis fitting
is unchanged. Current positive qualification requires NumPy 2.5.4, SciPy 1.18.1
and threadpoolctl 3.7.0 with the accepted stock MKL/OpenMP composition. These
checks do not pin or change your dependencies. Other supported runtimes,
unqualified implementations and changed numerical policies retain the ordinary
QR/fallback route. A dependency upgrade may disable this extra acceleration.
Only Linux attempts optional discovery before the process has initialized its
thread controller. On Windows with qualifying MKL libraries, an ordinary
serial projection can initialize that controller. A later eligible call can
then save factors for subsequent calls. Each process worker checks its own
controller before using factors prepared by the parent.
Parent and worker inventories compare complete native-library records in a
canonical order. Different enumeration order alone no longer rejects matching
state; library identities, duplicate records, process identity, thread settings
and the remaining capability checks still matter.

Reuse is additional to the numerical guards above. It requires rank at least
32 and `n_features * rank**2 >= 2**20`, a qualifying query and iteration cap,
and a freshly verified basis and numerical/native context. Changed basis bits
or context cannot reuse stale factors. These conditions are conservative
implementation limits, not a promise that every admitted call will be faster.

The preparation lives in a transient external weak cache, not in fitted
estimator attributes. Prediction preserves model-owned state while this cache
may populate. Each live basis owner can retain one immutable preparation;
collection releases its entry, and a new process starts with an empty registry.
Pickle/joblib model saves do not store the factors. Loaded models and deep
copies begin with new owners; shallow copies sharing a basis may reuse its
entry. Optional preparation failures use the ordinary route. Required solver,
process-transport and assembly errors retain their existing behavior.

Each already immutable factor buffer of at most 1 MiB stays as bytes during
worker transport. Larger buffers retain the existing read-only mapping route.
Workers validate and bind the payload against their own current context before
reuse; transport does not persist a preparation in an estimator or checkpoint.

Retained factors and snapshots use extra memory. Sharing a tall reduction can
help repeated large queries, but eligibility, copying, transport and reduced
per-row solves can also cost more than the current batched path. Small changes
in coefficients from floating-point arithmetic are possible. Select the solver
using complete fit/prediction workloads: QR is not a general speed or accuracy
improvement. See the [measured benefits, costs and evidence limits](
../research/engineering/development-protocol.md#reusing-prepared-fixed-basis-qr-factors), including the
[native inventory, transport and import refinement](
../research/engineering/development-protocol.md#native-inventory-transport-and-classifier-import-refinement).

**Range checks for projection.** Ordinary inputs retain their solver path.
When needed, SPA scales the design and each target together by a reversible
power of two. Targets with the same scale share execution. This preserves
the minimizers and conditioning. The common scale places the binary
exponents of nonzero entries in the interval [-450, 450] using the
`frexp` convention, in which 1 has exponent 1.

For a span above 900, a nonnegative projection first drops all-zero
design rows, which add only a constant to the objective. At least as
many rows as columns must remain. SPA checks for a common scale again
for each remaining target. If the span still exceeds 900, it changes
variable units. This can change the condition number. Reversible powers
of two bring each nonzero column peak and each nonzero target peak into
[0.5, 1). The smallest nonzero design exponent must be at least -490.
Its sum with the smallest nonzero target exponent must be at least -980.
These bounds protect the products used in verification. For either
route after removing constant terms, a direct SciPy solve with the
original cap supplies an initial guess. Bounded exact
refinement on the stored values is required, followed by an optimality
check in the scaled units. The returned coefficients use the original
units. This path can take more time and temporary storage.

Each solver invocation checks the input ranges of all its groups before
solving any of them. In parallel projection, other worker blocks may
already have run. Unsupported ranges, irreversible conversions and
unresolved required checks raise `FloatingPointError`. A range rejection
does not imply that the mathematical problem has no solution. Original
iteration caps and reference-solver errors still apply.

Keep the default `projection_workers=1` for small workloads. More processes
can cost more in startup, transfer and ordered result collection than they save
in computation. A measured rank-16 workflow with 256 features was faster overall
with one worker on both Windows AOCL and Ubuntu MKL, although individual
prediction calls were not uniformly faster. That result is guidance for the
tested workload, not an automatic size threshold. Measure complete fitting and
prediction, including first-use startup, before opting into more workers.

Blocks contain at most `projection_batch_size=256` rows. With
`projection_workers>1`, queries of at least 512 rows and two full blocks use
Joblib's Loky workers. Ordinary projection uses the application's reusable pool.
Eligible SPA projections during calibration use workers owned by the search.
Smaller queries execute in the caller.
For many small in-memory blocks, Joblib can send several blocks to a worker
in one submission. The solver still processes each block separately and returns
the coordinates in input row order.

During calibration each eligible process block also checks its warning
environment and returns an observation to the caller. Very small values of
`projection_batch_size` repeat that work more often and can make calibration
slower. For caller-side observation across calibration and final refitting,
use `projection_workers=1` on each SPA candidate. See
[selection objective and report fields](#selection-objective-and-report-fields).

SPA workers execute in separate Python processes with their own warning
filters. A callback in a worker can issue a convergence warning that the
caller never receives. A warning can also arise when a worker reconstructs
an input before the solver starts. To inspect the coverage of a direct
`FeatureSPA.transform` or `NMFClassifier.transform` call, wrap that call
in `projection_warning_coverage()`:

```python
from supervised_nmf import projection_warning_coverage

with projection_warning_coverage() as coverage:
    coordinates = model.transform(X)
if coverage.incomplete:
    print("Worker warnings may be missing from this projection.")
```

The receipt remains readable if the transform raises. Each scope accumulates
the package SPA projections it observes. Wrap one call for an individual
result. When synchronous code starts an event loop on the same thread, a
scope also covers work that inherits it while that loop runs. This can include
a side task. A scope opened inside an existing asyncio task follows that
task and its direct awaits when the runtime exposes a reliable task identity.
If the runtime cannot identify the task, the receipt can include other work
that inherits its context on the same loop and thread. If the loop itself
cannot be identified, the scope can include inherited work on that thread.
An incomplete receipt
means a projection block was handed off for worker execution or its execution
could not be verified after a failed
handoff. A small query or Joblib's synchronous fallback can run in the
caller even when multiple workers were requested. Application-managed
threads, tasks and processes can create a receipt for their own operations.
Use `projection_workers=1` when a callback needs the caller's original object
and warning filters for work performed on the calling thread. A callback can
still start its own thread or subprocess. A clear receipt says nothing about
warnings in that delegated work. The application controls how its worker
returns those warnings.

Held-out `evaluate_classifier` records coverage in its execution scope
automatically. Work a custom predictor delegates to unrelated application
threads, processes or tasks with their own contexts falls outside that scope. An
otherwise successful evaluation with incomplete coverage has status
`provisional_worker_warning_coverage`. The report sets
`diagnostics["projection_worker_warning_coverage"]` to `"incomplete"`,
including when prediction fails. It preserves warnings already observed,
the original failure and stronger evidence such as observed nonconvergence.
The coverage field records uncertainty about worker warnings.

Compatible calls reuse workers automatically, including across models; no
pool or cached fitted basis is serialized with an estimator. First use pays
startup cost, and joblib retires idle workers. `projection_native_threads=1`
limits numerical threads during projection. On exit, threadpoolctl restores
the previously observed effective thread counts. With MKL, threadpoolctl 3.7.0
restores the calling thread's count as a local setting. If the application
later changes MKL's global budget, it can resume inheriting that budget on
this thread by calling `mkl_set_num_threads_local(0)` there.
[Intel MKL thread-local settings](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-1/mkl-set-num-threads-local.html)

The controller discovers NumPy/SciPy libraries at first NNLS or
projection use, which can occur during basis fitting.
Some native thread-limit controls affect shared process state. Standalone
`FeatureSPA.transform` uses the same ownership check as classifier projection,
including when two estimators request different limits. Each loky worker
process manages its own limits.
Eligible process calls can prepare a shared reduction in the parent and bind
it against each worker's current context. Calls with more chunks than requested
workers may create a preparation; a single wave uses this path only when a
matching preparation already exists. This single-wave distinction applies to
built-in integer worker controls; other accepted integer types can use the
conservative cold-parent path. With built-in integer controls, a cold single-wave
call keeps the ordinary worker route. Joblib's original `"1M"` mapping threshold remains constant across
models and reuse decisions. Without an admitted shared preparation, each
eligible worker call performs its own QR setup. Numerical admission still
applies separately inside each worker and scaling group; a final chunk with
fewer than 32 rows can use the current solver even for a large full query.

For SPA, you can use `model.set_params(projection_workers=8)` without
refitting. This changes the projection budget independently of
`knn_n_jobs`. For outer CV, budget approximately
`CV workers * projection workers * native threads` simultaneous numerical
threads. For many concurrent CV fits, keep projection workers at one.
All counts must be positive integers. NumPy integer scalars work with the same
counts as Python integers. The native libraries accept thread limits up to
`np.iinfo(np.intc).max`.
Current constructors set all four execution controls, and current-format
persistence retains them. Fit and transform use those attributes directly;
accessing a missing control raises `AttributeError` instead of silently
selecting SciPy or default resource limits. Existing input and value validation
still applies. The constructor defaults to `"auto"`. Explicit
`projection_solver="scipy"` selects the direct solver with the numerical
checks, exact refinement and recovery rules described above.
Missing projection controls from older releases are not filled during loading. See the
[persistence support boundary](#model-persistence).

### Saved decisions

For [checked KNN](#checked-knn) with no explicit threshold, more than half of the
neighbor votes (or total distance-based voting weight) selects `classes_[1]`.
Exact ties select `classes_[0]`. Both `weights="uniform"` and
`weights="distance"` are supported; uniform remains the package default.
Neither weighting choice changes the nonnegative NMF representation.
Odd `n_neighbors` avoids binary count ties with uniform votes, but does not
guarantee the absence of weighted ties or equal-distance neighbor boundaries.

**Extreme queries under the stock policy.** A very distant query can make all computed
distances round to the same value. For example, both distances from
`2**80` to the training coordinates 0 and 1 round to `2**80` in float64.
The nearer point is 1. For a stock dense Euclidean KNN head,
`NMFClassifier` checks a query row when a nonzero coordinate magnitude
is at least 256 times the largest training magnitude in that coordinate.
For a coordinate absent from the training data the comparison uses
the largest magnitude across all training coordinates. The comparison
uses the fitted head's units, including SD scaling. This screen targets
large scale differences. It cannot detect every near tie.

The estimator retains its normal call, including warnings and errors.
For a flagged row it considers every training point and omits the
common squared query norm when comparing distances. Coordinates that
are constant across training points can also be omitted when screening
neighbors. They still count toward distance weights. Rounding bounds
can exclude separated points. For large groups of remaining points the
check can subtract a common distance bound and screen again within
smaller groups. It resolves uncertain comparisons with
exact arithmetic on the stored coordinates. Equal distances on these
rows use training order. This rule is independent of the labels.
When every training point has one vote, the correction counts the
classes once for all flagged rows without ranking the points.
For distance weighting, exact matches take priority. Otherwise the
calculation narrows bounds on the inverse-distance votes until the
requested results are certified. Label-only calls can stop once the
winner is known. Probability-only calls can stop once the rounded
scores are known. A combined call can reuse the checked winner alongside
the scores for that same projection. Equal votes retain class order. A strict majority can have a displayed
probability of 0.5, so an explicit threshold can give a different label.

These checks can add work on distant queries, especially for many
candidates or nearly equal weighted votes. Shared NMF grids route
affected batches through the selected head. Direct calls to a standalone
sklearn classifier or to `classifier_` can produce different answers.
The check covers stock numeric pandas and Polars transform output,
including the fitted SD scaler. A tree inherited from a different metric
keeps that metric even when the receiving classifier reports Euclidean.
The uniform brute-force path can use a metric changed after fitting.
When its current and fitted settings disagree on Euclidean distance,
the estimator retains the native result. Stock string options include
string enums with ordinary comparisons. Integer neighbor counts can
use Python or NumPy integers and ordinary integer enums. Custom
comparisons, conversions, fitted attributes that use properties,
prediction methods and callable weights keep their native behavior.
With a custom scaler or output hook, all three prediction methods leave
the decision to the fitted head. The check happens before the scaler runs.

**In-range brute-force queries under the stock policy.** A large coordinate shared by training
and query rows can hide differences in another feature. For example,
adding a common coordinate of `2**30` leaves Euclidean distances
unchanged, but the squared norms now include `2**60`. Subtracting twice
the dot product from the sum of those norms can erase the difference
between squared distances of 16 and 25 in floating point. The 256-fold
check does not trigger on a shared coordinate alone. Brute-force KNN
can then return an incorrect probability or even the opposite class
when the five nearest neighbors agree. For suspected cases, check
distances by subtracting the coordinates in the fitted head's units
before squaring.

To compare the weighting choices, tune `weights` jointly with `n_neighbors`
using training-only CV, keeping screening and factorization inside each fold.
Keep the majority boundary fixed unless the application explicitly requires a
different decision objective. The general `calibration_search` helper supports
this joint grid; `calibration_knn_grid` requires a fixed weighting choice and
only varies `n_neighbors` among classifier parameters. Use identical folds for
separate fixed-weight searches if comparing their scores.

`decision_threshold=None` applies the fitted decision rule, including
checked votes, the stock safeguard when applicable and logistic decisions
whose probabilities round to 0.5. For KNN and logistic regression, an
explicit threshold uses the strict rule
`P(positive_label) > threshold`.
The default positive label is `classes_[1]`; probabilities always retain the
order in `classes_`. The cutoff must lie in [0, 1], or be exactly
`np.nextafter(0.0, -np.inf)` to represent the study's all-positive sentinel.
Threshold one yields all-negative predictions. Probabilities are unchanged.

The threshold and positive label freeze during fit as `decision_threshold_`
and `positive_label_` and survive serialization. Set them from training-only
calibration before fitting the final estimator; the package does not select a
cutoff from new labels. Changing their constructor settings requires refitting
to change the fitted decision policy. `predict_with_probabilities` returns
labels and probabilities with one projection. The shared KNN calibration
helper honors fixed thresholds, but threshold grids require the general
`calibration_search` helper.

The threshold and positive-label options were released in version 0.2.0.
They do not revise saved study results or establish an accuracy improvement.

`NMFClassifier` sets `decision_threshold` and `positive_label` during
construction; fitting reads these attributes directly. Successful fits record `decision_threshold_` and
`mu_projection_`. `predict`, `predict_with_probabilities` and
`predict_with_decision_function` require the fitted threshold field;
`predict_proba` and `decision_function` do not use it.
Standard `transform` requires the fitted `mu_projection_` field, including
its explicit `None` value for SPA and CD. Applying an explicit
threshold also requires `positive_class_index_`, including in shared NMF KNN
calibration. Accessing a missing required field raises `AttributeError` instead
of supplying a policy; existing input, fitted-state and label checks retain
their order and may fail first. Explicit `decision_threshold=None` and
`mu_projection="batch"` remain valid settings; the current requested projection
default is `"auto"`. Changes to these constructor
policy settings apply to the next fit, while predictions use fitted policies.
Diagnostic reports continue to omit unavailable optional metadata.

### Checked KNN

Checked voting is the proposed future default for supported direct KNN
fits. The warning period starts with the first public release that issues
the warning. The plan calls for at least one complete minor release series,
with a target of two public feature releases spanning at least six months.
A switch requires a separate decision. No date is set.

Omitting `knn_policy` and passing `None` have the same meaning. The next fit
uses the default of the release performing it, including after loading or
cloning. Pin an explicit policy if the next fit must use a particular rule.
An existing fit continues to use its fitted policy.

To opt in now, use `NMFClassifier(knn_policy="checked", knn_n_jobs=1)`.
Use `knn_policy="auto"` for the same decision rule on KNN in a grid
that also considers logistic regression or linear SVM. Both choices
reject unsupported KNN configurations without substituting stock voting.
Keep `knn_n_jobs=1` as a Python or NumPy integer. [SPA projection
workers](#spa-projection-execution) and native threads are independent.
SPA, CD and MU support this rule with
`knn_normalization="none"` or `"sd"` and `weights="uniform"`, `None` or
`"distance"`. The policy and checked weight names accept ordinary
Python and NumPy strings, including choices from a one-dimensional NumPy
grid. The fitted head uses dense binary Euclidean KNN with
`algorithm="brute"`. Checked KNN requires the original fitted head.
Call the **outer** estimator's `predict`, `predict_proba`,
`predict_with_probabilities` or `score`. Calling `classifier_` directly
bypasses the checked rule and any fitted threshold.

For callable weights, scikit-learn's automatic tree selection,
`knn_n_jobs=None` or parallel neighbor queries, choose
`knn_policy="stock"` before fitting. For [package calibration and
evaluation](#calibration-and-reporting), pass the checked estimator
directly or pin any wrapped NMF KNN to stock. Unsupported configurations
can raise errors even if a particular query would run serially.

The guarantee applies to successful calls on the finite values supplied
to KNN **after** any SD scaling. Training starts from `training_coordinates_`,
which can contain joint-fit CD or MU coefficients. Each prediction projects
once and, for SD, applies the training scaler once. The scaled training
array can retain float32 while the scaled query is float64. Checked voting
widens any float32 values to float64 exactly at this point. It cannot
recover information lost in the inputs, factorization, projection or scaling.

1. Select exactly `n_neighbors` rows by mathematical Euclidean distance.
   Original training order breaks equal-distance ties, including ties at
   the cutoff. Reordering tied rows can change the answer.
2. Count uniform votes or sum inverse distances. For distance weighting,
   if any selected rows match the query exactly, only those matches vote,
   with equal weight.
3. With `decision_threshold=None`, compare the unrounded totals. An exact
   vote tie selects `classes_[0]`. Each returned class share is independently
   rounded to the nearest float64, ties to even, in `classes_` order. A
   strict winner can therefore have the same `[0.5, 0.5]` scores as a tie.
   With an explicit threshold, select the fitted positive class only if
   its **rounded** score exceeds the threshold. Equality selects the other
   class. `predict_proba` uses neither the threshold nor the positive index.

Checked fits record `knn_backend_="portable"` for the implementation.
For some batches with 8–32 coordinates and up to eight neighbors,
checked KNN uses float32 estimates to narrow the search. Those estimates
alone can establish membership only when the gap at the cutoff exceeds
a conservative error bound. Close candidates receive higher-precision
checks, with training order resolving exact cutoff ties. Exact matches,
weights and scores still use the original stored coordinates after any
scaling. Close cutoffs can require additional work.

For two coordinates and at most 64 neighbors, checked KNN can use a spatial
index of the stored coordinates. The following thresholds count rows in the
fitted head and queries in a single prediction call.

| Fitted rows | When the index is built | Smallest batch that can reuse it |
| --- | --- | --- |
| 4,096–8,191 | From 64 queries when pruning looks useful, otherwise from 80 | 32 |
| 8,192–65,536 | During fitting | 1 |
| 65,537–131,072 | From 24 distinct queries when pruning looks useful, otherwise from 28 queries | 1 |

For early construction, at least half of the probes must show enough
variation in squared distance to a sample of training points. For the
larger row range, frequent or consecutive duplicates in a sample can
defer construction so a short scan can discard repeated rows. The samples
affect scheduling only. Shared calibration uses the regular thresholds
of 80 and 28 when it needs a deferred index.

The first qualifying call can cost more than a repeat. A deferred index
is held outside the model for the lifetime of the fitted head and is
omitted from saved models. The index uses about 21 additional bytes per row
plus temporary working space. The batch thresholds are scheduling choices.
Savings vary with geometry, repeated queries and the cost of exact ties.
The index skips a group only if its nearest possible member is strictly
farther than at least `n_neighbors` retained points after accounting for
rounding. If the coordinates change, the old bounds and row positions are
never used. At the regular thresholds of 80 and 28 queries, a prediction
can replace stale data with an index or, in the upper row range, retained
positions. Restoring the old coordinates can then cost another build.
If deferred setup runs out of memory or pruning cannot help, a full scan
remains available. Failure to build the index during fitting raises
`CheckedKNNError`. Other prediction errors can also stop the call.
In duplicate-heavy batches, checked KNN may instead
discard copies of a training point after its first `n_neighbors` occurrences.
Those earlier rows always precede the discarded copies at equal distance.
For 65,537–131,072 rows, a prediction can keep the retained row positions
instead of a spatial index from 28 queries and reuse them from one query.
Reuse requires identical coordinates in the same order and a neighborhood
no larger than the one used to select the rows. Each vote reads the
current labels.
Shared calibration selects duplicate rows separately for each neighborhood.

For short requests in this upper interval, a group of exact matches can
settle the vote before ranking. Inverse weights need at least one match
and uniform weights need a full neighborhood. A coordinate range or a
code derived from both coordinates can narrow the search. Only equality
of both coordinates counts as a match. The vote uses the first matching
rows in training order, up to the requested neighborhood size. If any
query remains unresolved, the extra checks can add work before ranking.
Outside shared calibration, a short scan of the full table for 1–27
queries can keep completed votes and rank each remaining distinct query
once. A batch of up to 32 queries can group identical probes before
ranking, even when using the index. If a longer request cannot obtain
an index, it can scan in blocks of 32. Both signs of zero denote the
same coordinate. Identical sets of eligible neighbors can share duplicate
removal within the call. Long runs
of identical training rows can be shortened to the first requested
number of neighbors in each run. When one coordinate is constant among
eligible rows, the other can determine the order. Both coordinates
still enter the final inverse-distance weights. No query-specific
selections are retained between calls.

For indexed predictions with 65,537–131,072 training rows, a query
whose distance bounds overflow or retain too many candidates can use
the same distance refinements as a short request. Other queries in the
block can still use the index. Within one vote, rejected queries share
duplicate removal. The scan keeps at most 64 completed results at a time
for bitwise identical probes in later blocks. No result survives the call.

Shared checked calibration fits the smallest declared neighborhood once per
representation and fold. Groups with only counts above 64 skip index construction.
In mixed groups, counts above 64 bypass the index. A uniform vote over every
training row needs just one class count per query batch.

Checked decisions require round-to-nearest-even arithmetic with gradual underflow.
Unsupported arithmetic, failed checks or errors from query diagnostics can
stop prediction. Checked calls never substitute a stock vote. A full scan can
be substantially slower than stock tree search on large low-dimensional
training sets. Near ties, large weighted neighborhoods and requests for
probabilities can add further work. Use `predict` for labels alone or
`predict_with_probabilities` to share a projection when you need both.
For timing comparisons, finish CV first and record its wall time separately.
Time one complete fit or prediction at a time, with one application worker
and one native thread. Separate first use from repeated predictions.
These checks address numerical correctness. Held-out accuracy can rise or
fall even after retuning. Compare policies on representative data kept out
of calibration and fitting. Keep training order fixed when comparing votes
because it determines which neighbors enter at an exact cutoff tie.

### Screening and anchor details

Both estimators use the same screening default:

| Estimator | Default screening | Active selection parameter |
| --- | --- | --- |
| `NMFClassifier()` | `"absolute"` | `score_threshold=2.0`, an inclusive cutoff on the absolute pooled-t score |
| `BinaryScreening()` | `"absolute"` | `score_threshold=2.0`, the same absolute pooled-t rule |

Use percentile screening for a relative feature budget and absolute screening
for a pooled-t cutoff whose retained count varies with the training data.
Retaining more features increases downstream work; tighter selection can
discard useful features or leave too few for the requested rank. Standalone
`BinaryScreening` accepts only `"percentile"` and `"absolute"`; omit that step
to skip screening. `NMFClassifier` separately offers `screening="none"` to
retain every input feature. A fitted standalone mask survives parameter
changes and serialization: `set_params` affects the next fit, while `transform`
uses the saved mask.

Absolute screening needs no mode override; percentile screening is explicit:

```python
from supervised_nmf import BinaryScreening

absolute_screen = BinaryScreening(score_threshold=2.0)
percentile_screen = BinaryScreening(screening="percentile", percentile=10.0)
```

Changing `percentile` or `score_threshold`, including through `set_params` or
a parameter grid, does not switch `screening`. Both values must be valid, but
only the parameter for the selected mode affects feature selection. For example,
`BinaryScreening(percentile=20.0)` still uses absolute screening. To retain a
percentile, set `screening="percentile"`.

For a classifier pipeline with a screening step named `screen`, compare modes
with separate grid dictionaries so that each parameter is active:

```python
screening_grid = [
    {"screen__screening": ["percentile"], "screen__percentile": [5.0, 10.0, 25.0]},
    {"screen__screening": ["absolute"], "screen__score_threshold": [1.0, 2.0, 3.0]},
]
```

Pass the complete pipeline and grid to the search so screening is fitted inside
each training fold. Neither mode guarantees that any features survive or that
enough remain for a requested factorization rank.

The calibration helpers record `screening_diagnostics`, including the active
mode and selection parameter for recognized `NMFClassifier` and
`BinaryScreening` configurations. They emit one aggregate warning per calibration
grid call if a grid explicitly supplies a known screening parameter that is
inactive in one or more candidates. For example, a percentile grid under
`screening="absolute"` does not tune the screen; under `screening="none"`, both
selection parameters are inactive. For mixed-mode grids, the diagnostics retain
which configurations are affected. Use separate grid dictionaries as above to
avoid this ambiguity. The check does not switch modes, prune candidates, or
warn merely because an estimator retains its unused constructor defaults.
Each rank-search stage is a separate calibration grid call.

`BinaryScreening` is a sklearn transformer with `fit`, `transform`, and
`get_support`. It exposes signed `t_scores_`, squared `scores_`, selected indices,
class counts and constant/infinite-score counts. In version 0.3.0,
statistics subtract each training feature's minimum before dividing by the
remaining spread. This preserves represented small variation behind a large
offset. `statistic_offsets_` and `statistic_scales_` record these operations;
scaled variance/standard-error diagnostics are provided. Older fitted objects
can lack `statistic_offsets_`; transforming them requires only their saved mask.
The returned data are never multiplied by the screening scores.

Absolute thresholds must be finite and nonnegative. Globally constant columns
are excluded even at threshold zero. Different classwise constants have infinite
absolute scores. Percentile screening calculates its cutoff on ranks of the
computed `abs(t_scores_)`, using the original feature count. Eligible features
above the cutoff are retained. At the cutoff, lower input-column indices fill
any remaining places up to `int(n_features_in_ * percentile / 100)`.
Mathematically equal statistics can round to different magnitudes, in which
case the larger computed magnitude ranks first. Screening raises if no feature
survives. Near-zero variances are used as computed.

#### Screening execution layouts

Screening uses an internal layout specialization without changing the pooled-t
formula, selection rules or returned feature values. After validation, aligned,
native-endian float32/float64 NumPy arrays with canonical Fortran strides, more
than 128 columns and no simultaneous C-contiguity can use it. For float32 inputs
whose float64 working array is at most 1 MiB, the already-required widening
allocation uses C order. Larger working arrays retain the full translated
snapshot and compute statistics in bounded column blocks. Blocking requires
NumPy's underflow policy to be `"ignore"` and sklearn's `assume_finite=False`;
other policies retain the original calculation route. The small widening branch
is independent of those blocking guards. Widths at most 128, C arrays and other
layouts retain their original arithmetic. These internal boundaries are fixed
engineering choices, not a universal performance crossover or new public setting.

This optimization serves inputs that already have the qualifying layout.
Ordinary CV row gathers such as `X[train]` produce C arrays, and compatible
calibration searches reuse statistics within a fold. Do not convert inputs to
Fortran order solely on the assumption that screening will become faster: the
conversion has a cost, and small or bypassed cases can retain overhead. The
[development decision](../research/engineering/development-protocol.md#screening-statistics-for-fortran-order-inputs)
records measured gains, costs and the scope of the numerical checks.

### Standalone SPA coordinates

`FeatureSPA` is the separately defined feature-anchor transformer, with
`anchor_indices_`, conditioning diagnostics, and a fixed `components_` basis.
Its `normalize=True` option normalizes training feature columns only during
anchor selection. See [the mathematical specification](methodology.md).

**Anchor-selection limitation:** after supervised screening, SPA chooses anchors
without using the labels. With L1 column normalization, its first anchor maximizes
empirical coefficient of variation; later choices maximize residual norms after
projection. Surviving background features with high CV can therefore dominate
the selected anchors. Retaining all signal features does not guarantee that the
low-rank representation preserves their classification information. This also
applies when `NMFClassifier` projects both training and query observations.
See the [mathematical qualifications](theory-implementation.md#spa-anchor-selection-and-screening-false-positives)
and [retrospective diagnostic](../research/wang-simulation-validation.md#october-20-anchor-and-information-diagnostic).

Version 0.5.0 makes `FeatureSPA.fit_transform(X)` use the
same fixed-basis NNLS map as `fit(X).transform(X)`. A generic sklearn pipeline
therefore trains its next step on the same representation used for prediction.
The original anchor columns remain available separately:

| Operation | Output |
| --- | --- |
| `spa.fit_transform(X_train)` | Training observations projected by NNLS against the newly fitted `components_` |
| `spa.fit(X_train).transform(X_train)` | Training observations projected by NNLS against the fitted `components_` |
| `spa.transform(X_query)` | Query observations projected against that same fitted basis |
| `spa.fit_coordinates_` | Original-scale anchor columns used to fit the basis |

The basis is fitted with the anchor coordinates held fixed. Projection then
holds the basis fixed and solves for coordinates. Projected training coordinates
can differ materially from the anchors on noisy data. Exact projection cannot
increase reconstruction error against that fixed basis, but does not guarantee
better classification. Numerical tolerances still apply. Standalone
`reconstruction_err_` continues to describe the anchor-coordinate factorization;
neither `fit_transform` nor `transform` replaces it or `fit_coordinates_` with
projected results. To measure the returned representation's reconstruction,
evaluate its product with `components_` against the supplied training data.

Newly fitted `NMFClassifier(solver="spa")` models use fixed-basis projection for
classifier training and prediction for all accepted `training_coordinates`
settings. The standalone correction adds one training projection to generic
pipelines that previously used anchors; prediction work is unchanged. The
default SPA classifier already used projected training coordinates and does not
gain a second projection during `fit`. Archived releases and historical studies
retain their recorded coordinate convention. Loading does not retrain or
re-encode a saved classifier; see the [persistence support boundary](#model-persistence).

When composing screening, SPA and a classifier manually, project both sets of
observations. For example, with nonnegative training and validation arrays:

```python
from sklearn.neighbors import KNeighborsClassifier
from supervised_nmf import BinaryScreening, FeatureSPA

screen = BinaryScreening(screening="absolute", score_threshold=2.0)
X_train_selected = screen.fit_transform(X_train, y_train)
spa = FeatureSPA(n_components=2)
Z_train = spa.fit_transform(X_train_selected)
head = KNeighborsClassifier(n_neighbors=3).fit(Z_train, y_train)

Z_validation = spa.transform(screen.transform(X_validation))
predictions = head.predict(Z_validation)
```

The cutoff, rank and neighbor count above are illustrative; enough features and
independent anchors must survive screening for the requested rank. For CV,
refit the screen, basis and classifier inside every training fold, then transform
that fold's validation observations with those fitted objects. Do not precompute
screening or SPA coordinates on the full dataset before splitting into folds.

## Calibration and reporting

`calibration_search`, `calibration_knn_grid` and `calibration_rank_search`
generate five folds by default. To reuse an ordered partition, pass it as
`folds` and omit `cv`. Pass `groups` to keep each subject together during
fold generation or to check subject separation in supplied folds.
The defaults are `seed=0` for fold generation and `threads=1`. Fix the
estimator's `random_state` separately for reproducible initialization.

`threads` limits supported native numerical thread pools; it does not launch
parallel CV candidates or folds. Those loops execute serially in these helpers.
SPA's projection workers and per-worker native-thread limits are separate and
can override the surrounding limit, so `threads` is not a global concurrency
ceiling. Budget both levels explicitly; see
[SPA projection execution](#spa-projection-execution).

The [quickstart tuning guide](../README.md#training-only-tuning) uses
`calibration_search(..., refit=False)` for independent candidate fits. It
returns the CV report with `estimator=None`. For a resumable CV ranking across
several neighbor counts, the [shared KNN example](../examples/shared_knn_tuning.py)
scores each count on the same fold-specific representation.
Review numerical qualification and boundary/refinement diagnostics, complete
the declared training-only search, and freeze settings before final evaluation.
Constructor defaults and the small grids below are illustrative starting values.

Each CV fold fits its own screen, representation and classifier on that fold's
training rows. Validation rows use the fitted mask, basis and any fitted scaler.
Candidate values are also cloned before configuration, so an ordinary estimator
supplied as a replacement pipeline step does not carry fitted state between
folds or mutate the caller's grid objects. The final full-training refit starts
fresh. Shared-KNN calibration reuses a representation only within its training
fold and compatible representation settings.

For [checked KNN](#checked-knn), supply a direct `NMFClassifier` to the
package helpers. Pin `knn_policy="stock"` on wrapped or subclassed NMF
KNN estimators. During the warning period, implicit KNN still requests
stock voting. If a wrapper, an imputer or a search first reveals an
implicit fit inside a fold, the warning can arrive as the outer search
returns. After a parallel fit, the caller can also identify implicit KNN
in retained fitted children and recorded search draws. Work discarded
in a separate worker can escape detection. Turning warnings
into errors can then raise after the search has saved work.
The helpers reject reachable wrapped KNN choices of
`"checked"` or `"auto"`. They can also detect hidden checked fits and
predictions in the current execution context, including while converting
deferred labels. Detection and warning deduplication cannot cover
arbitrary calls made by custom code in independent contexts, threads or
processes.

Use one effective policy across the KNN candidates in each search,
including each model's search in `run_comparison`. A direct classifier
grid can mix KNN, logistic regression and linear SVM under `"auto"`.
General calibration applies candidate overrides before resolving the
policy and uses the selected settings on refit. For shared grids and
rank searches, set the policy on the estimator and leave it out of the
grid. `evaluate_classifier` uses the fitted settings
even after `set_params` queues a different policy for the next fit.

A stock pipeline can include a disabled checked step or an unused checked
remainder in a `ColumnTransformer`. The preflight uses effective replacements,
input names, positions and masks. It preserves the input schema through
`None` and `"passthrough"` steps. Nested bagging carries distinct reachable
feature counts to the next column selector. For successive halving with
`max_features` as the resource, ordinary finite grids use the scheduled
counts, preserving the numeric types of the factor and resource bounds.
If an outer search varies the schedule, preflight combines the
reachable widths. A distribution that can change an input width, more
than 4,096 combinations of schedule settings or more than 4,096 iteration
powers leave the width uncertain. A distribution that supplies the policy,
a whole estimator or its search space can also hide a checked choice.
A sampled resource name can change an inner search's schedule, even
when the inner grid replaces the estimator. It can also change an iterative imputer's
`max_iter` from zero to a positive count and enable its estimator.
Use explicit choices in these cases. For a nested search, use a plain
dictionary for its grid. Scikit-learn can fit an ordered mapping that the
package cannot record as a reusable estimator configuration.
Randomized searches recognize
declared sampling methods even on lists. An unrelated seed distribution
leaves the requested number of draws known. A list or tuple subclass
with custom iteration, indexing or length can hide different choices on
a policy or estimator axis. Custom grid views, step containers or column
selections can likewise leave choices unresolved. Use ordinary lists,
tuples and plain dictionaries for these choices. Custom attribute lookup or
a conditional method can obscure whether sampling takes place. Preflight
checks both draw counts when the finite length is known. Otherwise it
treats the affected choices or counts as uncertain without invoking the
lookup. If a checked branch may run
because of an unknown width, a callback or an earlier transformation,
remove that branch before calibration. Preflight does not run user code to
predict the selected columns.

An unresolved choice raises a distinct error even if the sampler always
returns stock estimators. For example, a sampler's configuration alone
cannot tell preflight what its `rvs` method will return. Preflight leaves
the random stream untouched. For a nested randomized search over the
last step of a stock pipeline named `head`, replace a constant estimator
sampler with a finite grid such as
`{"head": [NMFClassifier(knn_policy="stock", screening="none", random_state=13)]}`.
A policy axis can likewise use `{"head__knn_policy": ["stock"]}`.
If all axes become finite, sampling switches to draws without replacement.
Revisit the draw count, probabilities and seed when making this change.

Checked searches record `knn_decision` in the checkpoint identity, including
the rule, backend, implementation and relevant runtime settings. In a
mixed search, `checked_indices` identifies the checked candidates. Start
a new checkpoint when these settings change. Completed checked predictions
record the execution route under `knn_decision` in the fold record or
evaluation diagnostics. Replay checks the fitted width and
effective neighbor count independently of their display text. General
calibration keeps the observed dimensions with each candidate and checks
them against every recorded fold and the selected evaluation. A checked
fit converts integral neighbor counts to a Python integer. The integer
and index conversions must agree when both are available.
For a categorical rank in a standalone shared grid, the recorded width of
the fitted representation supplies the dimension during replay. Bounded
rank searches still require compatible integer and index conversions.
A checked execution failure interrupts calibration and cannot
qualify a candidate or trigger a majority-class substitution.

Keep `y` fixed throughout `calibration_search`, including in callbacks or
other code that shares the target array. For object labels, equality matters
as well as the displayed value. Replacing a string with a subclass that displays
the same text but compares differently can change which observations count
toward balanced accuracy and which candidate wins.

`calibration_search` requires finite class labels for native floating-point
targets, including when scikit-learn's `assume_finite=True` skips its own
input checks. The search rejects NaN and infinity before fitting or writing a
checkpoint. With scikit-learn 1.9.0, 1.9.1 or 1.10.0, both accuracy
objectives qualify fold scores against the original native floating-point class
labels. Both classes occur in every validation fold. Scikit-learn requires each
value to survive conversion to a signed 64-bit integer and back to the original
float dtype. A fractional value, even one representable step from an integer,
fails this check. The search records the local conversion result at the
platform-sensitive upper boundary `+2**63`. If estimator code changes the
caller's labels and the metric subsequently returns a score for a disqualified
request, the fold records a failure and the candidate has no mean score.
The training-majority fallback uses the original class counts and labels.

These guarantees follow sklearn's ordinary cloning contract. The calibration
helpers reject frozen estimators and custom `__sklearn_clone__` overrides: their
retained state is not fully described by constructor parameters, so it cannot
be safely identified for these searches. They are not silently unfrozen.
Learned preprocessing performed before calling CV is not undone. Keep it
inside the estimator pipeline, and supply groups when observations belong to
the same person or other dependent unit.

Rank expansion retains actual candidate objects internally. JSON report entries
for estimator-valued parameters are display descriptions, not executable
estimators to reconstruct from text. Resume uses the supplied original grid.

### Reading a completed calibration result

**Check the refit before using reserved data.** A valid full-data fit can
select different features and anchors from the fold fits. In one SPA example
every fold scored 100%, yet the refitted linear SVM classified only 58.48%
of its training rows correctly. [Run the training-only refit check](spa-refit.md)
to compare the two scores and inspect the selected columns.

| Call | Checkpoint argument | How to identify the selection |
| --- | --- | --- |
| `calibration_search(..., refit=False)` | Optional `checkpoint_path` | `selected_candidate_index` identifies the CV winner, or is `None` if no candidate qualified. `result.estimator` is `None` and `is_fallback` is `False`. |
| `calibration_search(..., refit=True)` | Optional `checkpoint_path` | `selected_candidate_index` identifies the first candidate in CV order that passes the full-training refit checks. If none passes, the search emits `CalibrationFallbackWarning`, the index is `None`, `is_fallback` is `True`, and `result.estimator` is a fitted training-majority classifier. |
| `calibration_knn_grid` | Required `checkpoint_dir` | The first entry in `ranked_candidate_indices` is the CV winner. An empty list means no candidate qualified. |
| `calibration_rank_search` | Required `checkpoint_dir` | `selected_candidate_index` identifies the CV winner across the evaluated stages, or is `None` if no candidate qualified. The top-level indices span all stages. Each stage also has its own local indices. |

For `calibration_search`, set `report = result.report`. For either specialized
search, use the returned dictionary as `report`. This gives the qualified CV
order, with earlier candidates first when their scores tie.

A custom prediction method on an exact `NMFClassifier` can call the stock
rowwise MU projection more than once in a calibration fold. A positive
iteration-cap count in any observed call disqualifies that fold and candidate,
even if the last projection converged and no warning reached the fold recorder.
The fold retains the score computed from the returned predictions. Its
`diagnostics["last_transform_converged"]` and other `last_transform_*`
fields continue to describe the projection selected for the prediction report.
If a prediction returns deferred labels, calibration also observes stock
rowwise MU calls made while converting those labels to an array. When the
public prediction had no projection and conversion completes one on the fitted
classifier, the diagnostics describe that projection. A conversion callback
can also return cached labels, so observing a projection does not establish
that its coordinates determined the labels.

Under versions 2 through 4 of `identity["mu_rowwise_cap_policy"]`, the fold's
optional `mu_rowwise_query_evidence` lists stock rowwise calls with a
cap or a convergence warning observed locally or during replay, in execution order.
Each entry with a cap gives `capped_rows` and `query_rows` for that call.
`reported` identifies the entry supplying the latest projection diagnostics.
`warnings` contains the locally captured messages. A corresponding integer in
`replayed` indexes the same warning observed in the fold log during replay.
A null entry means the recorder could not identify that replay. The
half-open interval `[warning_start, warning_stop)` bounds the fold warning
indices observed during the projection. An optional `replay_windows` entry
gives the local warning position, the first outer index, and the records
observed while replaying that one warning. These details are retained when
the outer display changed or the recorder saw additional or replacement
warnings. A callback or a peer can emit more than one record during a replay,
so the observed window alone cannot establish their origin. A null local
position means the fold observed a convergence warning during replay
and has no corresponding local message position. This can happen when
the replay started with another warning category or a deferred projection
raised before it finished rendering its messages.
A projection can therefore have a replay window even with no local convergence
warnings or capped rows. Version 1 archives retain the latest projection's cap
evidence. Earlier warning-only archives and version 1 archives use their
recorded rules when read. Their contents do not establish how many earlier
projections reached the cap.

Exact-classifier checkpoints written with policy version 3 or later can
record work performed while converting returned labels. If a custom
predictor supplies a score without a completed projection on the fitted
classifier, `nmf_custom_predict_without_projection` can be true and
`last_transform_performed` false. If the reported projection first took
place during conversion and used a solver other than rowwise MU,
`nmf_output_projection_replay` can describe its local warning messages and
their replay in the fold. The optional `nmf_output_warning_observation`
records convergence warnings observed during label conversion that have
no corresponding replay record. A callback may use another fitted model or
issue a warning while formatting a message. This observation identifies
when the fold saw the warning. Only a rowwise MU query record on the fitted
classifier supplies its capped-row count.

New exact-classifier checkpoints use `rowwise-mu-query-cap-v4`. A convergence
warning can come from a fitted KNN head, from a custom `predict` method, or
from another model that method calls before returning labels. The fold keeps
the warning and any measured score. Its optional
`nmf_predict_warning_observation` records where the warning appeared in the
fold log. A warning from another model can make the fold
nonconverged even when the fitted classifier performed no validation projection.
The optional `nmf_score_warning_observation` records convergence warnings
observed during scoring outside label conversion. Those warnings remain in
the fold log and can also make the fold nonconverged. The reader uses these
observations when loading a completed report or resuming an interrupted
search. Earlier checkpoints retain the evidence their writers recorded.
If an older checkpoint was rejected because it lacks the origin of a solver
warning, rerun the search with a fresh checkpoint path.

A custom transform can return coordinates and publish only some
`last_transform_*` fields, or none. When the stock projection record is
absent, `nmf_custom_projection_report` identifies the custom dispatch
and lists the diagnostic fields it supplied. The fold retains its score,
warnings, and fit diagnostics. If looking up `predict` raises before the
method runs, a failed fold can record `dispatch="predict_lookup"` along
with the original exception.

If the projection selected for a custom `predict` report failed,
`last_transform_error` retains its error. When the predictor handles that
error, `nmf_custom_predict_projection_error` records whether it returned
labels or raised a different exception. Returned labels can still produce a
score. A reported projection failure disqualifies the fold. If the predictor
returns labels from an earlier completed projection, the diagnostics can
describe that earlier projection.
Formatting a fold exception can itself emit a convergence warning. The fold
keeps that warning in its log. The reader checks the fit and projection
against the warnings recorded before exception formatting began.

```python
qualified = sorted(
    (row for row in report["candidates"] if row["valid"]),
    key=lambda row: (-row["mean_score"], row["index"]),
)
cv_order = [row["index"] for row in qualified]
```

When a general search writes a checkpoint, the file contains the report
with its `checkpoint_sha256` field. The shared-grid and bounded-rank
`report.json` files store the report under `payload` with the checksum
in the sibling `sha256` field.

### Reading a completed CV report

`supervised_nmf.evaluation.load_calibration_report(path)` returns the saved
report dictionary from a completed schema-2 `calibration_search` checkpoint
created with `refit=False`. This example looks up the winning parameters
and their recorded mean validation score.

```python
from supervised_nmf.evaluation import load_calibration_report

report = load_calibration_report("results/calibration-cv.json")
winner = report["selected_candidate_index"]
if winner is None:
    print("No candidate qualified.")
else:
    row = report["candidates"][winner]
    print(row["parameters"], row["mean_score"])
```

The file path is the only required input. You can read an existing completed CV-only
checkpoint even if it records `resume_eligible=False` or the callback's
original random generator is unavailable. The reader checks the checksum,
the stored request fingerprint, and whether the recorded fold results,
candidate scores and selected candidate agree. These checks establish
internal consistency. Establishing who produced the file requires a trusted
source. Reproducing the scores requires the original data, configuration
and computational environment.

Each archived fold score describes the labels the scorer received for that
candidate. If those labels changed during calibration, the archive alone
cannot establish what the candidate would have scored on the original labels.

If the recorded evidence leaves a decisive claim unresolved, the reader raises
`ValueError` identifying the claim. For example, early writers saved a warning's
class name and message. A solver and a callback could produce identical text
under different warning classes. If that distinction could change which
candidate won, or whether anyone qualified, the archive cannot establish
the result. A candidate already ruled out by an independent failed fold
does not create that ambiguity. Current writers record the warning
classification and the point in the fold when eligibility was decided.
They also save the truth values actually tested on the estimator and its
classifier. This matters for callbacks, because a value that appears as
zero in JSON could have evaluated to true during the fit. Reading the
report uses the recorded decision without invoking the callback.

To check the exact file against an independently retained SHA-256, use
`load_calibration_report(path, expected_sha256=original_file_digest)`.
The digest applies to the bytes read from disk. A mismatch raises
`ValueError`. A match still requires the same checks on the saved scores,
candidate ranking, class labels and refinement advice. The embedded
`checkpoint_sha256` covers a different representation.

For stock logistic regression on scikit-learn 1.9.0, 1.9.1 and 1.10.0,
calibration records whether the original estimator and each fold's clone
had fit callbacks when fitting began. For a callback-free clone with its
original configuration, the reader checks the L-BFGS iteration count
against the declared cap. This includes `solver="auto"` when it selects
L-BFGS on 1.10.0.

A callback can change the cap during fit, restore it afterward, or replace
the fitted iteration count. The reader preserves the observed diagnostics
for these folds. It also preserves them when the original configuration
changed during calibration or an older archive omitted callback enrollment.
Fold scores, convergence decisions and candidate selection are still checked.

For a search with registered scikit-learn fit callbacks on an
estimator, including a pipeline step or a grid replacement, use a fresh
checkpoint path or comparison directory for each run. Enrollment
alone cannot identify a callback's behavior or state. This also applies
when reopening completed results through `calibration_search` or
`run_comparison`. Use `load_calibration_report` to inspect a completed
CV-only archive with its original fold results.

The reader checks fold coverage, recomputes means and sample standard
deviations, and applies the original lowest-index tie rule. When the archived
class dtype and scikit-learn version establish the floating-point check above,
the reader applies it to every saved fold score, including scores retained by
failed folds. Older reports with a score that depends on the unrecorded local
conversion at `+2**63` raise `ValueError`. If an old report omits the target
dtype and its displayed values could represent either unscorable native floats
or object labels, the reader cannot verify a saved score. A version-3 retained
class-count record provides independent evidence of a native numeric target.
Older writers displayed every nonfinite floating label as `null`. A finite
class beside that display can still disprove a score. If the original value
and float format leave the score uncertain, the reader raises `ValueError`.
This includes a historical float16 target whose infinity actually survived
the scorer's conversion. Archives containing only unscored failures remain
readable when their remaining evidence checks pass.

For balanced accuracy, the reader checks that the recorded scores are attainable with a shared
validation-fold composition. Current reports identify how the writer
collected the evidence. When a numeric label conversion drops rows, the
writer saves the retained counts and correct predictions used to check the
score. If either set of scorer inputs is an object array, uses a custom scalar
type, or has a label cache that can run caller-defined comparisons, the writer scores one confusion
matrix and saves each nonempty row's count and number of correct predictions.
An object label can affect lookup even when both inputs start without a cache.
If an older report omitted the matrix and its score does not fit the recorded
validation counts, the reader cannot verify that score.
The writer also records correct counts for large folds when reversing the
scorer's rounding can be inconclusive. If the reader exhausts its numerical
search without verifying that the score is attainable, it raises an error.
Earlier reports can also lack the class dtype needed to interpret duplicate
or reversed numeric class displays. For fixed-width byte labels, the reader
checks the byte values behind the displayed strings and their ordering.

When the recorded labels establish how observations map to native Unicode
classes, a custom predictor can lose observations during scoring. Each
retained class count must still fit within that class's validation count.
For object-array predictions, current reports also record whether the values
are ordinary strings. A caller-defined string can change how scikit-learn
looks up a label while it builds the confusion matrix. In that case a single
true class can genuinely contribute to more than one row. If an older report
needs that explanation and lacks the observation that distinguishes ordinary
strings from caller-defined values, the reader reports the uncertainty.
When both scorer inputs contain ordinary strings and neither has a label
cache, the confusion matrix must account for every validation observation.
Each class that occurs only in the predictions requires at least one incorrect
prediction. These checks also apply to an ordinary-string fold when
caller-defined labels elsewhere in the request obscure its class counts.
An ordinary decision tree fitted on the fold's two string classes can predict
only those classes. If its true validation labels have no cached label list,
the matrix must include every observation even when the predictions have a
cache. A cache on the true labels can produce a genuine single-row matrix.
For scikit-learn 1.9.0, 1.9.1 and 1.10.0 the reader also checks whether a reported
score is possible for the recorded dtypes. A native byte target can explain
a failed fold. A byte prediction can sometimes score when it is a column and
caller-defined label keys match its values to the target.

The current writer records the prediction dtype before calling the scorer.
For each balanced-accuracy score it also records the state of the target's
label cache at that fold. A custom estimator can change a shared cache during
fitting even when the target values and validation split stay the same.
The earlier `confusion-matrix-v1` writer recorded the prediction dtype after scoring. A custom
label comparison could change that dtype even when the score was valid. If
such a report records a dtype that conflicts with its score, the reader raises
`ValueError` because the file does not establish which dtype the scorer saw.
This check applies to every score the report returns, including a score saved
before a later step in the same fold failed.

Earlier writers could consult a cached label list after scikit-learn had
discarded that cache during scoring. On NumPy 2.2.6 with scikit-learn 1.9.0
or 1.9.1, an old reduced count alone cannot verify a score that is impossible
on the full validation fold. A stock tree with floating labels could also
encounter a caller-defined comparison while looking up cached labels. The
reader requires independent support for the score if that ambiguity matters.
It raises an error when the score contradicts the recorded counts.

Current checkpoints bind the observed screening diagnostics to the request
fingerprint. The reader checks the winning candidate's inactive parameters
and advice against that observation. Fold evidence version 6 also records
the ordered numeric coordinates used to produce each winning parameter's
refinement advice, including NaN, positive and negative infinity, and whether
the grid offered `None`. These observations are saved with the completed
CV result. They preserve distinctions that the public JSON display renders
as `null`. The reader checks the advice against the observations and the
recoverable grid declarations. Older files remain readable when their saved
evidence settles the advice. For example, the recorded scikit-learn version
can establish how a stock pipeline applied its screening parameters.
If a hidden screening override or an unknown coordinate order could change
the recommendation, the reader reports the unresolved parameter.

Reading a report leaves the checkpoint untouched and performs no fitting or
resumption. A malformed, detectably inconsistent or unsupported report raises
`ValueError`. File-access errors such as `FileNotFoundError` propagate to
the caller. Use the originating workflow for partial checkpoints, refit
checkpoints, shared-grid and bounded-rank reports, and comparison manifests.
When `calibration_search` reopens a checkpoint, it checks the saved scoring
objective, class labels and counts, and fold indices against the live request
before reusing a fold or updating the file. For example, a checkpoint
displaying `[0.5, 1.5]` for a request with classes `[0.0, 1.0]` raises
`ValueError`. A completed CV-only checkpoint also goes through the archive
reader's checks. Its recorded tuning time must be finite and nonnegative, and
its thread-pool inventory may be empty. A valid restart returns the saved
report without fitting or rewriting the checkpoint.

### Input preparation and CV usage conditions

For decoded 8-bit face images, pass floating-point pixel values divided by
255 to CV when using the recommended image convention: one image per row,
one pixel/channel value per column. Apply the same conversion to later query
images. The package does not divide by 255 automatically. Here, input before
learned preprocessing does not mean that values must remain in the 0–255 range.

- **Fixed input conversion is safe before CV.** Division by the known constant
  255 learns nothing from any observations or labels. Put learned operations,
  including screening, basis fitting and any learned scaling, inside the
  estimator pipeline so that each fold fits them using its training rows only.
  Screening all observations before calling CV leaks information that the
  package cannot undo.
- **Provide groups for dependent observations.** For subject-disjoint face
  evaluation, supply person IDs and keep each person in one partition of every
  training/validation or final-test split. The helpers enforce separation for
  supplied groups; they cannot infer identities from image pixels or detect
  incorrect identity metadata.
- **Separate selection from performance estimation.** Reserve final test data
  before exploring settings and leave it untouched until the procedure is
  frozen. The winning inner-CV score can be optimistic because it was used to
  select settings. Alternatively, use outer CV that repeats the entire tuning
  procedure within each outer training split; evaluate only on that split's
  untouched outer validation observations. Preserve subject separation at both
  levels where applicable.
- **Keep custom components within the same training-only contract.** Their
  `fit` methods may learn from the supplied training rows, but must not read
  validation data/labels or externally fitted state through globals, closures
  or files. Custom callable parameters must behave as fixed functions. The
  implementation/source checks below do not inspect all external dependencies.

### Scalar controls for calibration and evaluation

`calibration_search`, `evaluate_classifier`, `calibration_knn_grid`,
`calibration_rank_search` and `run_comparison` accept ordinary Python and NumPy
integer scalars for `threads`. Accepted values become Python integers before
native execution and checkpoint identity construction. Counts must be positive
and fit the native signed C-int argument (`np.iinfo(np.intc).max`, normally
2,147,483,647). This is an argument-representation bound, not a recommendation
to request large pools or a bound based on the machine's CPU count. Python and
NumPy booleans, datetime/timedelta values, floats, arrays, strings and `None`
are rejected. Separate projection-worker controls still apply; `threads` does
not impose a global process/thread budget.

General calibration accepts Python `bool` and NumPy `bool_` for `refit`,
normalizing to Python `bool`. Numeric `0`/`1`, strings, arrays, `None` and other
truthy objects are not Boolean flags. Invalid thread counts and refit flags
are rejected before fold generation can consume RNG state, before native
runtime setup and before checkpoint output.

The seed contracts remain deliberately different:

| API | Split-seed contract |
| --- | --- |
| General calibration and `build_cv_folds`, generated folds | The existing sklearn random-state contract, including integer seeds, `None` and `numpy.random.RandomState`. |
| General calibration and `build_cv_folds`, explicit folds | The supplied folds determine the partition; seed is unused for splitting. Its supplied value remains in general calibration's checkpoint identity. |
| Shared-grid and rank search | A fixed, nonboolean Python/NumPy integer from `0` through `2**32-1`, including with explicit folds. Temporal values are rejected. |
| `run_comparison` | The generated-fold generic contract, checked without drawing random numbers before output creation or native-runtime setup. |

For reproducible restarts, give the splitter and each estimator independent
integer seeds. General calibration can also recognize a supported private
`RandomState` reconstructed at the same starting state. An advanced split
generator can select different folds. The supplied split seed is also part
of the request when folds are explicit.

An estimator can use NumPy's global random state through `random_state=None`
or by holding the global generator itself. Skipping a completed fit can skip
draws that a later fit needs. A restart can refuse to reuse results when it
cannot establish the starting state for the requested work. Start a fresh
search in this case. Recovery does not rewind the calling process. A custom
fit that calls `default_rng(None)` draws fresh system entropy on each fit.
Pass an explicit integer seed if that fit must be reproducible.

A callback can declare its dependency on NumPy's global random state through
a default, bound argument or captured variable named `random_state`, `rng` or
`seed` with the value `None`. Recovery may decline a wrapped callback when it
cannot establish which arguments the fit used.

For supported estimator-owned NumPy generators, recovery checks the draw state,
the seed sequence used to spawn children, and shared references that affect
the fit. A fresh search can use configurations whose generator state cannot
be verified for recovery. For example, a generator initialized from a mutable
seed array can create child streams during a fresh run. On NumPy 2.x, if a
supported estimator takes a generator and the comparison will be extended
later, initialize the generator from an integer, such as
`np.random.default_rng(123)`.

On NumPy 1.26, copying a generator can preserve its next ordinary draws
while losing the seed sequence used for child streams. A fresh calibration
can fit and save its results with a live NumPy `RandomState` or `Generator`.
Reopening that CV checkpoint requires verifiable RNG state for the estimator
and its callbacks, including when a callback captures an RNG that the
executed branch never uses. An integer seed on the classifier controls only
the classifier. For restartable fits, remove unused captures and pass each
randomized estimator its own integer seed. For example, a custom transformer
can construct a local RNG from its `random_state` integer in `fit`, store the
projection it draws, and apply that same projection in `transform`.

A function used as an estimator parameter can keep its closure and default
arguments across fits. When these hold a generator, sharing a container or a
seed-pool view can change what the fit draws. The reader distinguishes
supported sharing patterns. If a captured view exposes other parent storage,
or a retained object has state the reader cannot verify, plan to repeat the
fit in a fresh location. When a custom callback reads a fitted attribute or
storage outside its declared array values, the caller must reconstruct that
state too. A successful read alone cannot establish that it was reconstructed.

If a callback advances a private generator during a saved representation fold,
restart that shared-grid or rank study in a fresh directory. In a model
comparison, loading an earlier model skips its draws during fitting and
validation. A later model that depends on the skipped draws can require a
fresh comparison, even if it already has its own saved evaluation. Independent
integer seeds avoid this dependency. A callback's array view or a generator
stored in a NumPy dtype's metadata or field title can also link two models.
When the reader cannot verify their independence, rerun the comparison from
scratch. This applies both to reading the later model on its own and to
appending a model whose constructor or grid may use a buffer changed by the
skipped work. The same restart restriction applies to a fit with a custom
Python object as a NumPy string dtype's missing-value sentinel.
For ordinary string dtypes, the checkpoint distinguishes a missing element
from a literal string with the same display value and records the exact
scalar sentinel, including floating-point NaN bits.
Use a stock NumPy splitter or an integer seed for restartable comparisons.
A `RandomState` subclass can change estimator inputs during `shuffle`.
Restoring its saved partition skips those changes.

`run_comparison` saves one common
partition for its first model and uses it for every subsequent model, including
models appended in later calls. Earlier releases drew folds for each model.
With `seed=None` or a mutable `RandomState` split seed, later models can
therefore receive different folds and produce different results after upgrading.
Reading a compatible completed evaluation also reuses the saved partition.
Integer seed normalization
does not alter estimator constructor parameters, Boolean class labels, or
`positive_label` semantics.

These changes reject general calibration's former accidental acceptance of
Boolean thread counts and shared/rank search's accidental acceptance of certain
timedeltas. Valid ordinary integer controls keep their numerical behavior.
Older-source checkpoints remain historical evidence; source guards are not
bypassed or migrated.

### Reusable candidate and checkpoint identity

Calibration helpers identify configurations structurally, independently of
their display text. Identity binds nested estimator classes and constructor
parameters, exact ordinary NumPy array contents/dtypes/shapes, scalar types,
containers, supported RNG states, and inspectable callable configuration.
Dictionary order is preserved because a dict-valued custom parameter may use
ordered operations. Equivalent fresh estimator objects can resume without
depending on memory addresses printed by `repr`.

The base estimator and replacements supplied in the grid both contribute
implementation-source hashes, including inherited class implementations.
`calibration_search` checks these implementation files before and after each
new fold fit and each final candidate refit. If a check detects a source
change, the search raises an error before saving the affected fit result.
Changed source or configuration requires a new checkpoint location.
Identity schema 2 removes the old
display-only `parameters` and `candidates` entries from the calibration identity;
candidate report entries still contain readable parameter descriptions. Old
checkpoints remain historical evidence and are not migrated to the new identity.

Unsupported opaque or cyclic values and array subclasses carrying extra state
raise an error before fitting. Save custom Python estimators and user-defined
functions in an importable source file so the search can inspect their
implementations. These restrictions do not change ordinary estimator
`fit`/`predict` calls. Source-file tracking is not a dependency sandbox: mutable
globals, external data/services, imported helper implementations not traversed
through the configuration, runtime monkeypatches and old class objects retained
across module reloads are outside this guarantee. Keep custom implementations
fixed and self-contained, and start a fresh search when such dependencies change.
Custom callable parameters must behave as fixed functions; cloning does not
isolate stateful closures or mutable globals, and constructor configuration must
remain unchanged while a search is running.

#### Recovering a search with custom transformations

With a checkpoint, `calibration_search` compares the estimator and grid at
calibration entry with their state just before publishing each fold. This also
applies to the calibrations started by `run_comparison`. When the check first
observes a change, it saves `resume_eligible=False` together with the affected
fold. The report gives its zero-based `resume_ineligibility_candidate_index`
and `resume_ineligibility_fold`, and explains the decision in
`resume_ineligibility_reason`. The current call can still finish.

- To obtain a fitted estimator after a marked fold, rerun the **entire search**
  with a new checkpoint path or comparison output directory. Even an
  output-neutral change, such as incrementing a captured list counter, can
  require this rerun.
- A compatible, completed `refit=False` checkpoint still returns its
  checksummed CV report. A compatible saved model evaluation still supplies
  its archived predictions and carries the same marker fields with the
  `calibration_` prefix. When reopening through `calibration_search` or
  `run_comparison`, reconstruct the estimator and grid as they were at
  calibration entry. Reusing a callback instance
  mutated by an earlier call can fail the entry fingerprint check.
  `calibration_search` checks the fit RNG before returning a CV archive,
  even with `refit=False`. On NumPy 1.26 a callback capturing a live
  NumPy RNG can therefore require a fresh checkpoint path even for a
  completed CV report. To inspect the saved CV results directly, see
  [Reading a completed CV report](#reading-a-completed-cv-report).
- When the folds were clean and a change occurred only during the final refit,
  restart from the original configuration. The search reuses the folds and
  repeats the refit.

The entry fingerprint includes the contents of ordinary NumPy arrays and
scalars. For structured parameters it records how NumPy exposes each field,
including its scalar type, byte order, offset, alignment and lookup names.
This applies to nested fields and fixed-size subarrays. For example, a
transformer can read a named field as an attribute on an `np.record` scalar.
For a function that captures a plain `np.void` or `np.record` scalar, the
fingerprint also records its NumPy flags. Two callbacks that select different
features based on `scalar.flags.writeable` need distinct representation fits.
For supported NumPy buffers, the identity also records the scalar's position,
the layout and contents of the backing allocation, and sharing with other
captured views. This matters when a callback reads another record through
`scalar.base`. Changing any of these properties can require a fresh checkpoint.

The scalar's chain of ordinary NumPy arrays can contain up to four arrays,
including a contiguous allocation of at most 4 KiB, using supported
non-object dtypes. A directly linked array view can share that allocation.
An indirect view, for example one created through a memoryview, can obscure
whether the callback sees the same storage. A callback with larger or
unverifiable backing storage can run in a fresh search. This includes a
callback that retrieves a record scalar stored in an object field of its own
backing array. An object array with named fields can also return the stored
scalar directly when indexed. Iterating over ordinary records with object-valued fields
remains supported when the stored values themselves can be identified.
The shared grid fits distinct opaque declarations independently
and can still share a fit across neighbor counts for the same declaration.
To make such a search restartable, capture the small value the callback
actually needs, such as its feature index or a Boolean writeability flag.
If a shared-grid callback changes a supported scalar or its backing data
during a committed fold, restarting in a fresh directory ensures that the
callback runs again. Rank search checks committed folds across all stages
before it resumes.

A fresh calibration or shared KNN grid can use a custom `np.void` subclass
even when the class was defined interactively and its source is unavailable.
A shared grid accepts the subclass as a dtype or as a class.
It can also use a record scalar with extra Python
attributes, including one stored in dtype metadata. In these cases each
separately supplied representation receives its own fit. Neighbor counts
can share a fit when they use the same parameter objects. Recovery requires
a fresh search because the scalar's Python state can affect the result.

At fold publication the check tracks Python configuration structure,
Python scalar values and the contents of supported NumPy RNG states. Outside
those RNG states, it checks the dtype, array shape and supported captured
layout or flags. It also checks the bounded backing storage of captured record
scalars. Other ordinary non-object buffer contents are skipped. Replacing a
number, a fixed-width string, a date or a field in a non-object structured array can
escape detection if shape and dtype stay the same. Equal-length byte
replacements, mutable globals and state shared across models can also escape
detection. A checkpoint without a marker can therefore yield different results
if a callback consumes external state. Skipping completed folds or a cached
model also skips the random draws that happened in that work.

For a random feature map, give each estimator an independent integer seed.
Learn the map in `fit` and apply that fitted map to each validation row in
`transform`. For example, scikit-learn's `GaussianRandomProjection` stores
its sampled matrix as `components_`. Both pipelines below can reconstruct
their own maps when a later call adds a model or resumes an interrupted fit.

```python
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection
from sklearn.tree import DecisionTreeClassifier
from supervised_nmf.evaluation import run_comparison

models = {}
for name, seed in [("map_a", 101), ("map_b", 202)]:
    model = Pipeline([
        ("map", GaussianRandomProjection(n_components=4, random_state=seed)),
        ("tree", DecisionTreeClassifier(random_state=seed)),
    ])
    models[name] = model, {"tree__max_depth": [2, 4]}

results = run_comparison(models, X_train, y_train, X_validation, y_validation,
                         output_dir="runs/random-maps", seed=42)
```

Keep `comparison-folds.json`, `comparison-folds-receipt.json` and the
per-model records together. The receipt identifies the saved fold plan. Each
model evaluation identifies the estimator and grid configuration recorded
when its calibration began. The directory reserves `comparison.json` and
`<model>-cv.json` or `<model>-evaluation.json` for names made of ASCII
letters, digits, underscores and hyphens. Start a new comparison in a fresh
directory if an older comparison lacks its plan or receipt. To finish a job
started before upgrading, use its original source and environment. With the
upgraded package, use a fresh checkpoint path or comparison directory.

Each call writes `comparison.json` for the models supplied to that call.
If A already has results, calling with B alone keeps A's per-model files and
writes a summary listing only B. Pass both A and B to produce a combined
summary using their compatible saved evaluations.

### Selection objective and report fields

In version 0.5.0, `calibration_search`, `calibration_knn_grid`,
`calibration_rank_search`, and `run_comparison` accept `scoring="accuracy"`
by default. This selects by ordinary accuracy: the fraction of correctly
classified validation observations. Set `scoring="balanced_accuracy"`
explicitly to select by mean class recall. These are the two supported strings;
other names and callable scorers are rejected. Class prevalence does not change
the objective automatically.

Each candidate must qualify in every required fold. Its selection score is the
equal-weight arithmetic mean of the fold scores, so it can differ from a pooled
out-of-fold score when fold sizes differ. Candidates are ranked by higher mean
score, preserving their declared order on ties. Bounded rank exploration uses
the same objective throughout and keeps the incumbent on equal scores.

Reports name the selected objective as `scoring`. Fold records contain `score`
and the corresponding metric field (`accuracy` or `balanced_accuracy`). Candidate
records contain `mean_score` and `mean_accuracy` or `mean_balanced_accuracy`.
The selected candidate's CV mean is `selected_mean_score`. Unqualified candidates
have no usable mean; a search without a qualified selection reports a null
selected mean. Metric-specific aliases name only the metric actually used:
accuracy scores are never stored under `balanced_accuracy` keys.

For a direct SPA model with a linear SVM, [compare `selected_mean_score`
with the refit's training score](spa-refit.md) using the same metric.
The mean describes the validation folds. The full-data refit learns its
own representation and can perform quite differently.

In the original research workspace, three private helpers requested balanced
accuracy for both initial calibration and refinement to match the criterion
used to select winners. The study scripts were `scripts/dataset_search_support.py`,
`scripts/validate_celeba_unscreened.py` and `scripts/validate_celeba_screened_cd.py`.
Their protocol captures sorted complete threadpool records, including duplicates,
so enumeration order alone did not prevent reuse. Reuse still required matching
library paths, versions, thread counts and source. A source change required a new
search directory. The frozen protocols retained their original runtime scope.

In the public source, the [CelebA grid reviewer](../scripts/review_celeba_cv.py),
[CelebA default selector](../scripts/select_celeba_default.py) and
[four-solver reporter](../scripts/report_four_solver_benchmarks.py) audit saved
shared-KNN CV results under their declared balanced-accuracy objectives.
Current receipts require integer schema tags, Boolean qualification flags,
an explicit no-refit record, and matching generic and metric-specific fold,
candidate and selected scores. Numeric scores must be finite and within [0, 1];
Boolean values are not scores. Invalid candidate means and an unavailable
selected mean remain null. Failed or nonconverged folds may omit scores or
retain a matching numeric/null pair.

Historical receipts retain their existing read-only checks and recorded metric
names. Receipt auditing does not convert artifacts, refit models or relax
source/runtime requirements for checkpoint reuse. The public calibration
functions above continue to support both declared scoring choices.

Selection scores describe training CV, not independent held-out performance.
`evaluate_classifier` still reports both ordinary accuracy and balanced accuracy,
plus class-specific measures, from the supplied evaluation predictions.
`run_comparison` forwards `scoring` to each method's calibration and records that
selection objective separately from its development-validation metrics.

Calibration defaults to ordinary accuracy. Pass `scoring="balanced_accuracy"`
to weight the two classes equally. Changing the scorer or package source
requires a fresh checkpoint path or comparison directory.

The following compact API example uses the default `refit=True`, which fits
a selected configuration on all supplied training data after CV. It illustrates
the call sequence, not a completed tuning protocol. Do not run its evaluation
step on a final reserved cohort until the training-only review and freeze above.

```python
from supervised_nmf.evaluation import calibration_search, evaluate_classifier

calibrated = calibration_search(
    classifier,
    {"score_threshold": [1.0, 2.0, 3.0], "n_components": [2, 4],
     "n_neighbors": [3, 5, 9]},
    X_train, y_train, cv=5, seed=42, threads=1, scoring="accuracy",
    checkpoint_path="runs/my-development-search.json",
)
if calibrated.report["is_fallback"]:
    raise RuntimeError("Calibration returned a majority fallback, not a qualified NMF model.")
print(calibrated.report["scoring"], calibrated.report["selected_mean_score"])
validation = evaluate_classifier(calibrated, X_validation, y_validation)
```

The cutoff grid above uses the absolute-screening `classifier` configured at
the start of this page. New calibration runs record warning coverage during
each fold's training and validation prediction and during each candidate's
full-data refit. In `calibration_search`, validation coverage includes work
done when the returned labels are converted to an array. The call and the
conversion each have their own observation scope. A context saved during
`predict` expires at return, and a separate task can have its own scope.
The prediction timer ends when `predict` returns. The scoring metric runs
after the conversion scope closes.

### Calibration workers

For ordinary SPA projections, calibration can qualify a fold or full-data
refit while using the requested worker processes. Each eligible numerical
block returns its own convergence-warning observation with its coordinates.
During a search, the first eligible process projection starts a private Loky
pool. Compatible projections can reuse it across folds and refit. An unrelated
job's previous convergence warning in the application's pool therefore does
not disqualify these candidates. The search releases its workers when it exits.
Two simultaneous searches can each allocate their requested workers.

Calibration checks the options that reach Joblib's executor factory. A
redundant idle timeout can still use private workers when it matches the
resolved timeout and the transport is verified. If a backend supplies
`prewarm=False` during setup, calibration can count the blocks on a
verified private queue.

Joblib reconstructs projection inputs before the numerical block starts
observing warnings. On both private and shared workers, calibration checks
the startup options and the array readers that each batch uses. Arrays
sent directly and arrays read from temporary files can use different
readers in the same batch. Reusing a file requires evidence about how it
was written and a check of the current reader. If the only uncertainty
concerned a reader, a later transfer in the same managed context can
qualify after calibration verifies the original file, its supported
numeric array format and the current reader. This check uses the stored
snapshot and assumes Joblib retains control of the file throughout the
read. The earlier observation remains incomplete. A custom serializer
that can replace a reader during dispatch also leaves coverage incomplete.
Replacing a reader that the batch never uses does not by itself
disqualify the result.

A missing observation or an unverified transfer leaves coverage
incomplete. These checks assume that the inspected bindings stay stable
during serialization and that workers use matching dependency code.

Explicit worker initializers, their arguments and custom serialization
settings use Joblib's ordinary dispatch. This includes an explicit
`initializer=None` or `initargs=()` supplied during backend configuration.

Ordinary dispatch can queue behind busy application jobs or wait for them
to finish before replacing the shared workers. The application's next
submission can then run with the replacement workers' startup settings.
Avoid making those jobs wait for calibration to finish. If they depend on
the search, use `projection_workers=1` for caller-side projection.

Setup performed only inside an existing application worker, including a local
solver patch or warning filter, does not carry over to a newly started search
worker. Startup configuration in the new worker and warnings during the actual
projection still affect coverage. A direct fit or prediction outside calibration
continues to use the ordinary projection route. To observe projection in the
calling process, set `projection_workers=1`.

For ordinary NumPy file mappings, eligible calibration work sends the values
visible in each projection block to the workers. This also works with NumPy
integer byte offsets and mappings for which NumPy records no filename, such
as those opened from a bytes path or a temporary file. It preserves copy-on-write
changes and the logical order of strided rows, including overlapping NumPy
sliding windows. Sliding windows over ordinary arrays and arrays built with
`np.ndarray` or `np.frombuffer` over a standard-library `mmap` use Joblib's
ordinary array transport. Calibration leaves the caller's data and write
permissions intact. If it cannot verify the worker queue's serialization
rules, the projection runs with the configured transport and its warning
coverage remains incomplete. This includes a batch whose custom serializer
can issue a warning while rebuilding Joblib’s nested backend, before the
numerical block starts. A reducer registered for an unused backend leaves
the batch eligible. Calibration checks the selected serializer while Joblib
writes the batch. Keep cloudpickle’s module-by-value registrations stable
until serialization finishes, since cloudpickle consults them again as it
writes individual classes.

Calibration records `worker_observed` when every dispatched block returns
a clean observation. A `ConvergenceWarning` delivered to the observer makes
that block incomplete. Other warning categories retain their worker-side
behavior. A block also remains incomplete when a custom projection control
can run application code, tracing or the warning configuration at block entry
prevents observation, or the observer finds evidence of a prior convergence
warning in the registries it checks. An occupied CPython monitoring tool ID or
an enabled global event also leaves the block provisional, including when
a tool subscribes only to local events under its own ID.

On CPython 3.12 and 3.13, a monitoring tool can release its ID while
leaving a callback active on a particular function. Calibration checks the
SPA block, its projection and solver entry points, and SciPy's `nnls` and
`lsq_linear` functions and their Python wrappers. A callback on another
dependency function can
escape those checks. Clearing the tool's events and callbacks in each worker
before releasing its ID prevents this leftover state. CPython 3.14 and later
perform that cleanup when the tool releases its ID.

Monitoring can also start and finish during projection, after the entry
checks. This can happen even in a freshly started worker. If a callback
repeats a convergence warning from its own registry, Python's worker-side
warning policy can suppress it before delivery. The worker can then report
`worker_observed` while serial calibration records the warning and rejects
the refit. The two searches can deploy different classifiers even when their
fold scores and training coordinates are identical. To capture SPA projection
warnings in the process running calibration, set `projection_workers=1` for
every SPA candidate, including during the final refit. This setting controls
only SPA projection.

An application can register its own numerical library controller with
`threadpoolctl`. Its callbacks can keep a private warning history or filter
warnings while setting thread limits. Calibration leaves a block provisional
when it may run an unrecognized controller or NumPy's floating-point error
handling can call an application callback or logger. The block still runs
with its requested limits, and the callback keeps its usual warning behavior. A gap
in any required block takes precedence over clean observations from other
blocks.

On first use in a worker, the observer checks how `threadpoolctl` finds native
providers. It recognizes the direct registry lookup used in 3.7.0 and the
cached lookup used in 3.8.0 from the installed methods and their bindings.
Changing the reported patch version alone does not exclude a candidate.
When the observer first verifies either lookup's `_check_prefix` method,
it accepts extra trailing names in the compiled name table only if it can
prove the instructions never use them. Both the installed definition and
the running method must match the reviewed prefix loop. Replacing the
method or its code after verification invalidates that observation for
subsequent discovery.
Cached matches can still refer to a provider removed from the registry, so
the observer checks those matches during discovery. When reusing a controller
in the same process, it checks the active libraries and thread limiter.
If the installed definitions are unavailable or the observer cannot verify
a required method, the block still runs and its coverage remains incomplete.
Later clean blocks cannot qualify that earlier work.

An otherwise valid scored fold with incomplete or unknown applicable SPA
coverage retains its individual score and receives the status
`provisional_worker_warning_coverage`. It cannot qualify the candidate for
selection. An otherwise successful full-data refit with this status advances
the search to the next qualified candidate. The same coverage requirement
applies to heads that share an SPA representation. In a shared KNN grid,
worker activity during a head's prediction or conversion of its returned
labels counts toward validation coverage. A separate projection started by
the scoring metric after those labels are available does not disqualify
the head.

A validation fold can also carry `knn_worker_warning_coverage="potentially_incomplete"`
when its fitted BallTree used a Python distance function and the package finds
evidence that the query dispatched work to processes. A warning from that distance
function can stay in the worker. Calibration keeps the measured score and treats
an otherwise valid fold as provisional. In a shared-neighbor grid this applies
to the neighbor counts whose validation queries produced the evidence. A
worker query observed during shared preprocessing also qualifies folds that
use those validation coordinates. If a
process job was observed but its connection to the distance calculation is
unclear, `knn_worker_warning_attribution="unverified"` records that uncertainty
and the score remains eligible unless another condition disqualifies it.

The report's `provisional_score_leader` gives the candidate index and mean
score of the highest-scoring candidate disqualified solely by coverage, when
all its required folds produced scores. The mean uses the same fold weights
and declaration-order tie rule as the qualified ranking. If coverage leaves
the search without a winner, `coverage_selection_reason` records whether the
gap affected CV, full-data refitting, or occurred alongside other exclusions.
A grid whose process jobs leave warning coverage incomplete can score
perfectly on every fold and still return the
training-majority fallback. With `refit=False` it can return no selection.
The report preserves those scores so the reader can assess that consequence.
Checkpoints keep the qualification rules and selections recorded by their
writer. A new-policy search requires compatible phase evidence to resume.

If `coverage_selection_reason` is `"insufficient_cv_warning_coverage"`
because workers could not verify native provider discovery, run a fresh
search with `projection_workers=1` to keep SPA projection in the caller.
This does not change KNN worker settings. After a package source change,
use a new checkpoint path to recompute eligibility. You can still read a
compatible completed CV-only report with `load_calibration_report`.
Its original scores and exclusions are preserved.

Any failed or nonconverged required fold disqualifies its candidate. The report
retains each attempt, parameters, warnings, folds, selected dimensions, and
timings. If no candidate qualifies in CV or all qualifying candidates fail
the full-training refit, standalone `calibration_search(..., refit=True)`
returns a classifier that predicts the training majority and emits
`supervised_nmf.evaluation.CalibrationFallbackWarning`. Use this category
to filter the warning or turn it into an exception. With checkpointing enabled,
the search saves the completed report before issuing the warning. A retry
can reuse those CV folds and runs the final refit stage again. With `refit=False`,
`selected_parameters=None` identifies the absence of a qualified candidate.

Process-local contention raises `supervised_nmf.ConcurrentOperationError`
directly. If an independent call caused the conflict, retry after it
finishes. If the search itself started concurrent fits in threads, an
unchanged retry can repeat the conflict. See [cross-validation with
scikit-learn](#cross-validation-with-scikit-learn).

`CalibrationFallbackWarning` applies only to standalone refitting.
`run_comparison` returns a report with an `is_fallback` field for each model,
so callers can identify the substitution on fresh and resumed comparisons.
Pass the model record to `format_evaluation_summary` to display the fallback
alongside its metrics.

For logistic regression, pass `NMFClassifier(classifier="logistic", screening="absolute")` and replace
`n_neighbors` with `logistic_C`, for example `[0.01, 0.1, 1.0, 10.0, 100.0]`.
Each fold fits its own screening, NMF, scaler and classifier. A logistic
convergence warning disqualifies a candidate just as a factorization warning
does; raising the logistic cap requires a recorded numerical configuration.
Optional KNN SD scaling is fitted separately within each training fold.

For linear SVM, use `calibration_search` with
`NMFClassifier(classifier="linear_svm")` and the grid key `svm_C`. Keep
one [SVM policy](#linear-svm-qualification) across all candidates, folds
and the final refit. Use separate searches to compare policies. A failed
or unqualified fold excludes its candidate under either policy. If the
leading candidate fails to qualify on all training data, calibration tries
the remaining qualified candidates in rank order. Check `final_fit_attempts`
and `is_fallback` before using the result.

The report records the effective policy in `identity["svm_policy"]` for
supported SVM searches. Fold and refit records keep the prediction head's
`diagnostics["svm_diagnostics"]`. A standard pipeline can also fit an SVM
inside an earlier `NMFClassifier` transformation. This head must follow the
same policy and qualify too. Its evidence appears in `svm_prefix_fits`
under the step's JSON Pointer path. Standalone held-out evaluation reports
the prediction head. If an enclosing fit fails after fitting a head,
`rejected_svm_fit` can preserve that evidence without qualifying the attempt.
Loading and resuming check the recorded policy, warnings and repair evidence,
including size limits where the saved dimensions establish a contradiction.
For example, a stock rank-one NMF step followed by an SVM with a fitted
intercept requires two parameters. The check uses the effective grid rank
through nested pipelines and passthrough steps. An intervening transform
of unknown output width prevents this inference.
New SVM evidence uses version 5. The reader checks the correction
method against the fitted dimensions and reconstructs the work and
iteration limits from the recorded counts and centered probe decision.
Counts alone cannot establish which rows were active or whether the
scores triggered the probe. The reader applies the original rules to
older reports. Version 4 reserved the centered probe up front whenever
`n*p <= 1,000,000`, even without an intercept. Version 3 refused SVD
correction above the full-design limit. Start a new checkpoint after
changing the policy, tolerance or package source.

### Resuming a calibration search

Checkpoints can resume only when data, parameters, scoring, versions, folds and package
source hashes match. Changing code or settings requires a new run. The source
examples create unique run directories and expose `--resume` for compatible runs.

Source hashes describe the files on disk. Python can keep executing code it
imported before those files changed. Start each study process from a fixed
installation or a verified source snapshot. Keep that copy and the custom
estimators, callbacks, execution backends and helpers it uses fixed for the
life of the process. You can edit a separate development checkout while the
study runs. To reuse saved model results, keep the recorded implementation
files at their original paths. The paths reported for loaded numerical
libraries must also match. Moving a recorded implementation or library can
require a fresh run even when the copied files have identical contents.

After all writers have stopped, you can move an otherwise compatible run's
saved outputs. For `calibration_search`, move the checkpoint file and pass
its new location as `checkpoint_path`. For `calibration_knn_grid` and
`calibration_rank_search`, move the entire checkpoint directory and pass its
new location as `checkpoint_dir`. For `run_comparison`, move the entire
comparison directory and pass its new location as `output_dir`. Keep the
directory contents and their relative paths intact.

If code or a tracked dependency changes in the active environment, restart
the study processes from a clean installation or snapshot of the intended
version. Use a new checkpoint path or run directory for the changed study.
Recompute affected results produced or reused after the change and regenerate
reports derived from them.

Even for numeric input arrays, checkpoint compatibility includes the installed
Pillow distribution version or its recorded absence. A custom transformer or
execution backend can use Pillow during fitting or prediction. If the recorded
version or presence changes, start a new checkpointed run.

`examples/celeba_parameter_study.py` additionally offers example-specific
`--final-fit-recovery off|all` (default `off`). `all` commits completed selected
fits before evaluation and terminal held/failed outcomes; a compatible completed
final result still takes precedence. It restores only your own trusted local
joblib/pickle checkpoints, with source, data and active-runtime checks, and adds
ordinary-run verification and storage costs. The choice is bound to the run and
must match on resume. It cannot continue an interrupted solver. This does not
change general calibration's checkpoint format or guarantees. See the
[full recovery contract](celeba-parameter-study-recovery.md) for option guidance,
commit precedence, attempt accounting and the exact finalization-lock scope.
Eligible raw KNN retains complete native state through public protocol-5
serialization with one verified training-cache buffer, without another fit.
Loading copies that matrix into an owned read-only snapshot. Keep the cache
verified and unchanged through this copy; the restored model has no later
training-cache dependency. Unsupported layouts use complete joblib before
commit; an incompatible committed reference is an error. Original fit and
prediction timers retain their numerical boundaries. Allocation and copying
are included in model loading; total workflow time also includes checkpoint
work, and cache effects can change measured numerical durations. In the latest
focused raw-KNN comparison, fresh `all` aggregation averaged 81.68 ms longer
in MKL and 150.79 ms longer in AOCL than the frozen pre-change default.
AOCL prediction means were about 1.1% higher, with substantial uncertainty.
Recovery comparisons used complete-joblib restoration as their reference,
not refitting. An earlier small 26-result workload roughly doubled its final
aggregation time when recovery was enabled. See the
[recovery guide](celeba-parameter-study-recovery.md) for component differences,
uncertainty bounds and workload limits. Choose `all` for the value of preserving
completed fits, with its ordinary overhead disclosed.

General calibration owns its checkpoint file from the first read through the
final write and return, including final refitting and fallback. A competing
process or thread using the same destination receives `RuntimeError` promptly.
Retry after the active call finishes. Each checkpoint file has its own writer
lock, including files in the same directory. Even with separate checkpoints,
threads in one process can receive `ConcurrentOperationError` when their
warning captures or native thread limits conflict. `checkpoint_path=None`
creates no checkpoint, temporary file or lock marker. For a custom Python
estimator, the search fingerprint in the returned report still uses a hash of
its source file. To use the estimator interactively, define it in a `.py`
module and import it into your session.

`save_data_manifest` likewise protects its complete create-or-verify operation,
so a competing creator cannot silently replace a different manifest.

The adjacent `.<filename>.lock` marker is reserved and intentionally remains
after completion or interruption. Its existence does not indicate a busy
checkpoint: the operating system owns and releases the lock. Do not delete or
replace the marker. Shared-grid and rank-search directory locks retain their
existing `.study.lock` convention. Coordination covers cooperating callers
using the same destination, including ordinary parent-directory aliases.
Final symlinks and hard links are not treated as interchangeable replacement
destinations; network and cloud-synchronized filesystems require their own
locking qualification. This does not make multi-file comparisons transactional.

`write_json` stages each complete report in its own exclusively created sibling
temporary file before atomic replacement. Direct concurrent calls still use
last-replacement-wins semantics; they do not merge report state or acquire a
calibration lock. Ordinary failures attempt cleanup of only that call's temporary
file. A temporary file left by abrupt termination does not block subsequent
writes. Atomic replacement preserves complete-file visibility; it does not
promise durability through power loss. Checkpoints from earlier package source
remain incompatible and are not migrated by this change.

### Groups, folds and sample identifiers

`calibration_search`, `calibration_knn_grid` and `calibration_rank_search`
accept `groups`, `folds` and `data_ids`. All three use the same fold-count
rules as `supervised_nmf.validation.build_cv_folds`. When you omit `cv`,
the helpers generate five folds if `folds` is absent or `None`, or infer
the count from the supplied splits. Supply at least two splits. An explicit
`cv` must be an integer of at least two and must match the number of supplied
splits. For example, three supplied splits with `cv=5` raise `ValueError`.
Passing `cv=None` also raises `ValueError`.

To use a scikit-learn splitter, pass its training and validation indices
through `folds`.

```python
from sklearn.model_selection import GroupKFold
from supervised_nmf.evaluation import calibration_search

splitter = GroupKFold(n_splits=3)
folds = list(splitter.split(X_train, y_train, groups_train))
result = calibration_search(
    estimator, param_grid, X_train, y_train,
    folds=folds, groups=groups_train, refit=False,
)
```

The list lets multiple searches and restarts reuse exactly the same ordered
partition. A fresh split iterator also works for a single call. On Python
configurations with process-wide warning filters, calibration acquires the
warning guard before consuming a supplied iterator. If another thread owns
the guard at that point, the call raises `ConcurrentOperationError` and you
can retry with the same untouched iterator after that thread finishes. Passing
`groups_train` to calibration lets it check subject separation independently.
Each split may be a training/validation index pair or a dictionary
with `training_indices` and `validation_indices`. Each row must appear in
validation exactly once, with the remaining rows used for training. Every
validation fold must contain both classes, and every training fold needs at
least two observations per class. Checkpoints bind the supplied IDs and the
ordered folds. See [tuning improvements](../research/engineering/tuning-improvements.md).

Evaluation metadata is optional, but independence is checked only when the
corresponding metadata is supplied:

```python
from supervised_nmf.evaluation import format_evaluation_summary

validation = evaluate_classifier(
    calibrated, X_validation, y_validation,
    sample_ids=validation_ids, train_sample_ids=training_ids,
    groups=validation_subjects, train_groups=training_subjects,
    train_y=y_train,
)
print(format_evaluation_summary(validation))
```

Passing the full calibration result lets the evaluation report and its
formatted summary identify a substituted classifier. The fitted estimator
alone carries no record of why calibration selected it.

Training/evaluation IDs and subjects must not overlap. Each corresponding pair
(`sample_ids`/`train_sample_ids` and `groups`/`train_groups`) must use the same
identifier type: both numeric or both string. Python/NumPy integers and finite
floating-point IDs can be mixed; nonblank strings retain their exact values.
Boolean values (including NumPy booleans and Boolean arrays), complex values
(including zero imaginary parts), temporal values, and other objects such as
`Decimal` or `Fraction` are rejected with `ValueError`. The same policy applies
to calibration `data_ids`/`groups` and cross-validation subject IDs. Validation
does not round numeric identities: large integers stay distinct, while
`1` and `1.0` remain the same identifier for duplicate/overlap checks.
Numeric identity uses exact represented values, including mixed NumPy
scalars and Python integers. Internal comparison keys prevent NumPy hashing
or mixed-type rounding from missing an overlap or merging distinct groups;
the original identifiers remain unchanged in returned metadata and reports.
This policy also governs automatically generated group-disjoint folds.
A string/numeric mismatch raises an error before prediction. A mask already
converted to an integer array by the caller has lost its Boolean origin and
is treated as the supplied integer IDs.

Sample IDs and subject IDs may use different types from each other. Prepare
each pair with a consistent encoding before evaluation.
These checks compare the supplied identifiers; they cannot verify real-world
identity or reconcile different spellings within the same identifier type.

Extended-precision `np.longdouble` IDs retain their precision in validation,
evaluation reports and calibration checkpoints. Reports encode these scalars as
tagged JSON objects rather than converting them to Python floats. For example,
`np.longdouble("-1.5")` becomes:

```json
{"__supervised_nmf_scalar__": "longdouble-v1", "significand": "-3", "exponent": -1}
```

The exact value is `int(significand) * 2**exponent`, interpreted with exact
arithmetic. Nonzero significands are odd decimal strings; signed zeros use
`"0"` or `"-0"` with exponent zero. This representation distinguishes adjacent
values without depending on storage padding or narrowing to float64. Actual
`np.longdouble` precision remains platform-dependent. Ordinary integer, string,
and float16/32/64 JSON representations are unchanged.

The `__supervised_nmf_scalar__` key is reserved for scalar output tags. These
objects are report/checkpoint representations, not accepted input identifiers;
pass original numeric IDs to evaluation and calibration APIs. Reusing the same
IDs produces the same checkpoint identity, and changing an adjacent value is
detected. Existing source/runtime compatibility checks still apply; this change
does not migrate checkpoints created with different package source.

For general report values, extended complex scalars use `clongdouble-v1` with
`real` and `imag` fields encoded as above. Nonfinite real values/components
become JSON `null`, matching the ordinary nonfinite-float policy. Complex and
nonfinite identifiers remain invalid.

### Identifier validation costs

Numeric identifier validation uses an owned snapshot so validation, comparisons
and returned values refer to the same captured input. Eligible evaluation
checks reuse Python numeric sets or sorted native values. Mixed native values
may use a common floating-point comparison format only when precision,
normal/subnormal range and integer-format or actual integer bounds prove that
conversion exact. Otherwise the existing exact-key fallback remains. These
internal representations do not narrow the original IDs in reports or change
the accepted identifier types, numeric equality, or validation/error order.
Array and scalar subclasses retain their existing fallback behavior.

Exact stock `np.longdouble` scalars avoid redundant intermediate scalar copies
in report serialization and eligible identifier-key conversion. Key conversion
chooses its ordinary or native loop from the first value of a validated
one-dimensional NumPy object array, without scanning the full array first. Later
values still receive individual type checks on the native path, so scalar
subclasses retain their conversion, warning and error behavior. Inputs beginning
with an ordinary scalar keep the ordinary conversion loop. Exact numeric keys,
original report scalars and the tagged JSON representation remain unchanged.

This removes repeated work for homogeneous long-double identifiers, but retains
tradeoffs: short ordinary calls can pay dispatch overhead, and a native first
value followed mostly by ordinary values can add per-value checks. Complete
evaluation and calibration calls may also be faster or slower. Choose identifier
types for their meaning and required precision; no public option or new dtype
requirement is introduced by this optimization.

Group bookkeeping also uses a bounded exact-key route for eligible requests
with at most eight combined evaluation/training rows, and avoids sorting when
an owned native group array is proved uniform. Different endpoints reject
uniformity cheaply; equal endpoints still require checking the whole array.
These internal choices add no public option and do not imply an optimal cutoff
or a speedup for every input. Nonuniform scans, small snapshots and fallback
conversion retain costs. Identifier handling does not change model fitting,
predictions, support thresholds or the meaning of reported metrics.

The earlier isolated WSL investigation is historical evidence for its own
source, not a measurement of these current routes. It found substantial gains
in long-double evaluation workloads, while repeated conversion of 10,000
wider-precision keys alone cost roughly 1.3–1.6 ms more and first use added a few
microseconds in a two-ID request. The later Windows AOCL/physical Ubuntu MKL
investigation measured the native comparison and group routes separately,
including adverse ordinary and complete-transaction costs. See the
[current design and evidence](../research/engineering/development-protocol.md#exact-identifier-evaluation-and-group-bookkeeping).
Exact identity and source/runtime resume requirements take precedence over
narrowing values for speed.

### Evaluation outputs

Training labels determine the majority-class reference; evaluation labels
never choose that class.
`min_class_support=10` and `min_groups=5` flag small evaluation samples without
altering predictions or excluding rows. The summary includes accuracy and balanced
accuracy, per-class precision and recall, evaluation and supplied training class
counts, available subject counts, timing, and numerical-stage diagnostics.
Missing training counts and unavailable metrics are reported explicitly.

In `report["metrics"]`, the scalar fields `precision`, `recall` and `f1`
describe the class named by `positive_class` (`classes_[1]`). To read these
values for a specific class, such as the target of a fitted decision threshold,
select the row in `report["metrics"]["per_class"]` whose `label` matches that
class.

`format_evaluation_summary` identifies the positive class for the reported
metrics from `metrics["positive_class"]` when the report supplies it. For
example, with fitted classes `["case", "control"]`, average precision and the
saved ranking scores refer to `"control"`. If the fitted classifier predicts
`"case"` when its probability exceeds `0.4`, the summary also gives `"case"`
and `0.4` as the separate decision rule. The labeled per-class rows give
precision and recall for each class.

Tuning and final fitting costs remain separate from prediction. Final fitting
can include unsuccessful refit attempts; the fitted estimator's total already
includes its screening, factorization, training projection and classifier stages.
These totals overlap and must not be added. Individual-operation latency and
batch throughput are distinct; sums of stage medians or concurrent worker times
do not establish total elapsed time.

For a CPU timing comparison, finish CV before timing the selected model. Run
each final fit and held-out prediction with one application worker and one
native BLAS/OpenMP thread. Use the same prediction batch size for every method.
Schedule one timed job at a time on each physical host, including across seeds
and Python environments. Report CV wall time and its worker/thread settings
separately. CV can use the available parallel budget.

The simulation and CelebA comparison examples use
`run_comparison(..., threads=cv_threads, serial_final=True)`. With this policy
the comparison finishes CV for every declared method before fitting any final
model. The simulation example also finishes CV for all declared replications
before final fitting begins. Start a fresh serial comparison to change the
method list or CV worker settings. The final clone
uses serial settings for Joblib, KNN and SPA projection, including when the CV
grid selected a parallel setting. The report records timing intervals and the
native pools observed. Use a fresh output directory when switching timing
policies. For a restart from backup, restore the study directory, its CV
timing journal (where provided), and its model records from the same snapshot.
Independent runs of the same protocol have different elapsed times.
In a serial comparison, `final_fit_seconds` gives the duration of
the fit that produced the evaluated estimator. `cumulative_final_fit_seconds`
also includes failed attempts and refits following an interruption. A caught
interrupt saves its measured duration. If the thread-pool check fails after
a fit, its attempt records the unverified interval and the run stops. A
subsequent successful run includes that cost in the cumulative duration.
If a process ends before it can save
the duration, `tuning_seconds_complete` or
`cumulative_final_fit_seconds_complete` is false and the corresponding
number is the measured subtotal. `first_final_fit_started_utc` is null when
an earlier fit may have started before its timestamp was saved. Each CV interval records its Joblib
settings and native thread limit. Custom
estimators with their own worker pools need their own serial
configuration. Serial comparisons and their example launchers reserve the host for the current user
while they run. On a host with an existing study scheduler, set
`SUPERVISED_NMF_TIMING_LOCK` to its absolute lock-file path for all timing
launchers in every environment. The parent directory must exist. On Unix
the drivers acquire an exclusive `flock` on this file. Launch them with the
lock available to acquire. After forcibly terminating a coordinator, wait
for its CV worker processes to exit before starting another timed run.
Coordinate other accounts and unrelated jobs when timing on a shared machine.

Numerical-phase diagnostics on `NMFClassifier` now include
`factorization_converged_` and `training_projection_converged_`, with their
corresponding `*_convergence_warnings_` attributes.

For a direct `NMFClassifier`, the report's `diagnostics` also records
`decision_threshold`, `positive_label`, `positive_class_index`, and
`mu_projection` from the corresponding fitted attributes. These describe the
saved fit even if `set_params` has changed constructor settings for a future
refit. The threshold label and class index identify the probability column used
by an explicit threshold; they are inactive when `decision_threshold` is `None`,
which selects the fitted head's ordinary decision rule. Evaluation metrics and
ranking scores continue to use `classes_[1]` regardless of these settings.

An explicit `mu_projection=None` means that the MU policy is inapplicable.
`"batch"` and `"rowwise"` describe the fitted MU projection policy, not the
particular numerical kernel or recovery path executed by a prediction.
Missing fitted attributes, including unavailable legacy fields, are omitted
rather than inferred from constructor settings; explicit `None` is retained
as JSON `null`. Loading does not synthesize missing legacy fitted fields. These fields
are available in diagnostic dictionaries, including failed evaluation and
calibration records. The text summary shows the fitted threshold label and
cutoff when both are available and the active threshold targets a different
class from the reported evaluation positive class.

Held-out evaluation recognizes standard scikit-learn pipelines and refitted
grid and randomized searches that delegate to a fitted `NMFClassifier`.
For the supported steps below, fit convergence and classifier iterations
describe that fitted model. A model that reached its iteration
limit with a convergence warning keeps its provisional status when evaluated
through the search. Predictions and scores use the supplied wrapper's public
methods.

For a pipeline with only a final estimator or ordinary identity steps, and
for a search around such a pipeline or the NMF itself, feature indices refer
to the evaluation input. This includes a stock `FunctionTransformer()` under
default, pandas, or Polars output. It also includes
`FunctionTransformer(feature_names_out="one-to-one")` under default output.
A transformer's local output setting takes precedence over the global one.
A refitted search uses its winning transformer's settings for this distinction.

With default output, the report includes diagnostics from the latest projection
during that call. A plain `FunctionTransformer()` can warn when pandas or
Polars output is requested. An identity transformer can also invoke user code
when it reads the columns of a caller-provided named table. In either case,
the report retains fitted convergence, classifier iterations and feature
selection, and omits latest-transform details. The NMF fit times describe its own fit and
exclude the search's cross-validation time. For supported preprocessing
steps such as ordinary scaling, median imputation, PCA, a column selection,
or a fitted `BinaryScreening` step, `diagnostics["n_features_in"]` describes
the wrapper's input when available. Grouping supported steps inside a
standard preprocessing `Pipeline` preserves this reporting behavior.
A leading `BinaryScreening` step named
`screen` also reports its selection in the original columns.
Read the NMF's selected indices and fit times from
`diagnostics["final_estimator"]`; the indices refer to the columns that
reached the NMF.

After preprocessing, a standard pipeline can report the latest held-out
projection when the evaluator observes a stock prediction on the fitted NMF
and finds that same result array with the same values when the public method
returns and when evaluation reads the outputs. Writes that restore those
values between observations cannot be distinguished. For these arrays the
metrics and saved predictions use the values observed before fit diagnostics
are read.
When the wrapper returns a probability array subclass, validation and ranking
use that score object. If evaluation can verify NumPy's standard list
representation for the numeric values, it copies the scores after computing
the metrics. For a masked array with standard NumPy data and mask access it
also copies the mask, so masked entries remain `null` in the saved probabilities.
Other score objects keep their public serialization behavior when the evaluator
assembles the report, after it reads fit diagnostics.
A pipeline with `MinMaxScaler`, for example, can report a successful training fit and a failed CD or MU
projection on new observations. When labels and scores require separate public
calls, the latest projection describes the last call. An observed rowwise MU
cap in an earlier prediction that supplied a returned output still qualifies
the evaluation. A preprocessing step or a KNN weights callback can project
other rows on the same fitted NMF and discard them. Such work cannot establish
the convergence of the projection used for the returned output. A wrapper
that replaces or modifies the result still supplies its own predictions.
The latest projection is shown as unavailable when its convergence cannot
be attributed to that call.

A refitted search checks the original template's scikit-learn tags, then
predicts with its winning estimator. For example, a search can start with
`FunctionTransformer(validate=True)` or `FunctionTransformer(func=np.log1p)`
and select `FunctionTransformer()`. Its report then uses the winning identity
step's feature coordinates and the fitted classifier's convergence flag and
iteration count. A standard pipeline can also replace a logistic-regression
head, `None`, or `"passthrough"` with a fitted NMF.

Some templates run user code while scikit-learn reads their tags. After
successful public predictions through a supported winning pipeline, the
report can still describe the stored NMF fit under
`diagnostics["refitted_estimator"]`. Its feature indices refer to the NMF's
own input. A recorded fit failure to converge makes the result
`provisional_nonconvergence`. This fit record does not identify which model
a callback used inside a public call. The report omits latest-transform
details on this path.

On this stored-fit reporting path, the raw selection counts and indices for a
leading fitted screen describe its stored mask at the boundaries of the public
prediction calls.
When the evaluator reports these fields, it includes
`diagnostics["raw_selection_scope"] = "stored_at_public_call_boundaries"`.
A callback can select different columns and restore the stored mask before
returning. In that case the reported indices describe the restored mask, and
the columns used for that prediction cannot be inferred from the report.
If an observation finds a replacement screen, a different mask, or a new
column-changing step before the screen, the evaluator omits those raw fields
and their scope label. A stable terminal NMF still supplies its own fit record
in its own feature coordinates.

On this stored-fit reporting path, if the winner changes across the observed public calls, the report
keeps their predictions and metrics, marks the result
`provisional_refit_changed`, and omits the single-model fit record.
A tag hook that raises before delegation produces a failed evaluation
with the public error. After such a failure, the report can omit an input
width that would require running a user-defined property. When preprocessing
uses a custom transformer, an ordinary pipeline with the same stored terminal
NMF can still report its fitted numerical phases. Overall fit uses the
pipeline's own convergence flag when present. Classifier fit and classifier
iterations describe the fitted prediction head. KNN has no iteration count.
For a nested pipeline or refitted search, a failed terminal NMF fit also
qualifies the evaluation when the same fitted model supplied all returned
prediction outputs, even if their held-out projections converged.
If evaluation observes a change in the pipeline's stored estimator across
the public calls, it omits the single-model fit record. A successful pair of
predictions keeps its measured metrics and receives status
`provisional_estimator_changed`.

### Prediction policies during evaluation

`evaluate_classifier` preserves the supplied estimator's label and score
policies. `predict_with_probabilities` is preferred when available.
`predict_with_decision_function` is used only when `predict_proba` is unavailable;
otherwise, available probabilities take precedence over decision margins for
ranking metrics. Explicit combined methods keep their own label contract.
The package does not replace a custom decision rule with probability argmax.

For an explicit combined method, `prediction_operation` records
`predict_with_probabilities_call` or `predict_with_decision_function_call`.
This identifies the single public prediction call. An unmodified fitted
`NMFClassifier` with its stock coordinate path shares one projection across
both outputs. A custom combined method or coordinate transform can change
how many projections run.

When the evaluator runs a pipeline's preprocessing and head itself, a
`joint_label_and_probability_prediction` or `joint_label_and_margin_prediction`
operation ends in `_one_projection` for one shared pass through the active
preprocessing stages. Both outputs use the result of that pass. The suffix
`_no_projection` means the evaluator called zero preprocessing stages, as
in a head-only pipeline or one with only `None` or `"passthrough"` before
the head. A pass can include several stages, and a stage or a callback can
perform additional computations internally.

Older reports used `_one_projection` for explicit combined methods and for
eligible pipelines with an empty preprocessing pass. To establish a count
for one of those reports, consult the implementation or recorded calls.

Evaluation isolates inputs to in-place operations such as
`StandardScaler(copy=False)`. When labels and scores require separate
pipeline calls, each starts with the original feature values. The report
fingerprints the validated evaluation data before prediction, including when
prediction later fails. An estimator can still modify its own fitted state or
arrays it retained separately during fitting.
Private NumPy copies preserve values and read-only status. A custom method
that inspects memory layout or writes through overlapping views can observe
the layout of the copy. If an unnamed numeric projection contains a resource
that cannot be copied, the head receives its values in an independent NumPy
array. A head that needs a custom container can supply a copyable projection.

When a stock brute-force KNN receives its own fitted array, scikit-learn
can treat the diagonal as self-distances. Evaluation preserves this behavior
for a verified native query, including through transparent pipeline steps.
For a stock scikit-learn 1.9.0, 1.9.1 or 1.10.0 brute cosine KNN with
`weights="distance"`, the native `predict` and `predict_proba` methods each
call `kneighbors` independently. When one of those two methods is replaced,
the verified stock method can still receive the fitted array. The replacement
receives a private copy. This also applies when an NMF projection returns
the fitted KNN coordinates themselves. A replacement `kneighbors` affects
both calls, so each receives a private copy. When evaluation calls both head
methods under another scikit-learn version or weighting policy, it requires
both to pass the native checks before borrowing the fitted array. An NMF
classifier with an explicit fitted threshold takes its labels from the
probability call alone.
Other estimators receive private feature values. For a wrapper that relies
on recognizing the exact fitted array, evaluate its fitted KNN directly
on the corresponding coordinates to obtain native self-distances.

Eligible pipelines with inherited prediction methods share preprocessing
once, including subclasses that customize only fitting. Custom outer
prediction or score methods use the supplied pipeline's public APIs.
Within eligible pipelines, custom head prediction methods are called
natively. Sharing preprocessing does not reproduce the side effects of
two separate transformations.

For generic adapters, stock KNN may reuse probability votes when its native
decision is safely preserved. Uncertain distance-weighted votes use native
prediction on the whole coordinate batch. Callable weights/metrics and explicit NumPy
error or callback policies retain native head operations. The same
numerical-policy restriction applies to eligible linear-SVM margin reuse.
These checks add no public option and do not change fitted thresholds.

Warnings describe the work actually performed. Invalid scores still
produce a failed report without predictions or metrics. Under the default
numerical policy, warning order or multiplicity for invalid stock scores
can differ from separate public prediction and scoring calls. Reuse can
avoid duplicate warnings from calculations performed only once. Native
fallback for uncertain votes and custom policies can cost more than an
unqualified shortcut; ordinary qualified inputs retain shared work.

For SVM, `evaluate_classifier` uses real decision margins for AUROC and average
precision. The report sets `ranking_score_type="decision_margin"`, stores the
scores in `predictions["positive_class_decision_margin"]` and leaves
`predictions["positive_class_probability"]` as `None`. With a probability head,
the score type is `"probability"` and the margin field is `None`. Ranking
scores always refer to `classes_[1]`; class weights do not make SVM margins
calibrated probabilities. The summary states when ranking metrics use margins
rather than probabilities.

The commands below exercise a paired development comparison:

```powershell
python examples/compare_simulation.py --quick --knn-policy checked --output runs
python examples/compare_simulation.py --scenario xor --seeds 1 2 3 --knn-policy checked --output runs
python examples/compare_simulation.py --quick --classifier linear_svm --svm-policy recover --output runs
```

`--quick` is a correctness smoke test. The ordinary grids are starting points
for tuning. Use `--grid-json` for expanded sklearn-style parameter grids keyed
by model name, and record the reason for each expansion.
Refinement diagnostics flag boundaries and interior intervals; they do not
automatically certify that tuning is complete. Neither command freezes defaults.

For numeric selections, Python and NumPy booleans are excluded from the
reported numeric range. If the declared candidates for that parameter
include an explicit `None`, its numeric diagnostic entry also records
`includes_none: true`, including when there is only one numeric value.
This optional field records a declared alternative, even if it failed
qualification; it does not mean that `None` qualified or won. The field is
omitted otherwise. A selected `None`, boolean or string retains its
categorical diagnostic. Full candidate records remain the source for
qualification and selection evidence.

Set rank, the applicable screening parameter, and classifier parameter in each method's
explicit grid. Tune unscreened NMF independently, and use the same saved folds
for paired method comparisons. `comparison_models()` includes independently
tuned `screened_mu_absolute` and `screened_mu_percentile` alongside the existing
CD, SPA, PCA and screening-only comparisons. The raw KNN, majority-class and
unscreened-CD baselines remain available. In KNN comparisons,
`comparison_models()` uses implicit stock voting for the NMF models,
including `unscreened_cd_nmf`. Use `comparison_models(knn_policy="checked")`
to opt in or `comparison_models(knn_policy="stock")` to keep stock voting
explicitly. Raw, screening-only and screened PCA baselines retain native
scikit-learn KNN.

The simulation and CelebA comparison examples accept `--knn-policy stock`,
`--knn-policy checked` or `--knn-policy auto` with `--classifier knn`.
They record explicit choices in `configuration.json`. A per-model grid
can override the constructor choice. Use `"auto"` for a grid that switches
between KNN and other heads. The comparison factory ignores the KNN option
when initialized for logistic regression or linear SVM. If a grid switches
one of those models to KNN, set `knn_policy` in the grid.

New CD/MU comparison estimators use training-mean units, including
`unscreened_cd_nmf`. To compare the earlier
input convention, set `nmf_input_scaling="raw"` on the corresponding estimators
before tuning. Reproducing a frozen study also requires its archived source,
split and configuration. CD, SPA and MU, and
percentile and absolute screening, remain separate alternatives.
`comparison_models(classifier="logistic")` substitutes scaled logistic
regression for KNN in each representation path, including raw features, and
tunes its inverse regularization strength independently. The ordinary C grid
is `[0.01, 0.1, 1.0, 10.0, 100.0]`; the quick grid is `[1.0]` and is only a
smoke check. Logistic model names have a `_logistic` suffix; the raw-feature
model is `raw_logistic`. NMF estimators use the grid key `logistic_C`, while
the standard sklearn baseline pipelines use `logistic__C`.

`comparison_models(classifier="linear_svm")` provides the same representation
paths with unscaled primal squared-hinge SVMs and a separate C grid.
Names use `_linear_svm`, including `raw_linear_svm`. The ordinary and quick
C grids match those listed above. Set C in the grid. Use `svm_max_iter` and
`svm_tol` to obtain qualified fits and `svm_class_weight` to weight the loss.

| Model | C grid key | Policy grid key |
| --- | --- | --- |
| `NMFClassifier` | `svm_C` | `svm_policy` |
| Baseline pipeline | `linear_svm__C` | `linear_svm__svm_policy` |

The [simulation](../examples/compare_simulation.py) and
[CelebA](../examples/celeba_classification.py) examples both accept
`--classifier linear_svm` with `--svm-policy recover` (default) or
`--svm-policy direct`. The other SVM options are `--svm-max-iter` (default
`20000`), `--svm-tol` (default `1e-5`) and `--svm-class-weight` (`none` or
`balanced`, default `none`, converted to Python `None`). KNN and logistic
runs ignore these options and keep their existing configuration fields.

A per-model `--grid-json` entry replaces that model's grid. Its parameter
values take precedence over the constructor defaults supplied on the command
line. An omitted policy inherits the command-line choice. All branches for
one model must resolve to a single policy. Different models can use different
policies. For example, to keep native coefficients on the raw baseline only,
use `--svm-policy recover` with this grid file.

```json
{
  "raw_linear_svm": {
    "linear_svm__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "linear_svm__svm_policy": ["direct"]
  }
}
```

For SVM runs, `configuration.json` saves the command-line `svm_policy`,
the other SVM settings, `grid_override` and the per-model
`effective_svm_policy` map. A missing policy or changed configuration
prevents resume. The estimator, candidate, data, source and runtime
fingerprint checks also remain in force.

If an NMF grid switches a KNN or logistic comparison to a linear SVM,
that search also appears in `effective_svm_policy`. Its SVM policy defaults
to `recover` unless the grid specifies `direct`. The SVM command-line
defaults apply only with `--classifier linear_svm`. Configurations without
any SVM search retain their previous fields.

A completed declared grid is evidence for that grid, not proof that tuning is
finished. Inspect boundary winners and nearby intervals on training CV, record
revised grids where needed, and keep official test evaluation behind the protocol
freeze. The [CelebA study plan](../research/celeba-study.md) describes the four main
parameters and the attribute-specific evaluation requirements.

## Explicit grids with shared representations

When resuming a shared grid or rank search, the package checks each saved
neighbor score against its requested metric and validation fold before
ranking candidates. For example, accuracy on ten rows must be a multiple
of 0.1. Even a record with a matching checksum can fail this check. The
Linux completed-work shortcut can defer a nonfinite or extremely small
positive score to ordinary replay. Ordinary replay raises `ValueError` for
an invalid score before computing summary statistics. Shared replay uses
the current class counts to check balanced accuracy. On large folds it can
examine many ways of distributing correct predictions between classes,
rounding each recall before taking the mean. For many possible pairs,
it tries a few spread across the range first. A miss still requires checking
all remaining possibilities. General calibration reports
keep a bounded search and can require recorded correct counts. Use a fresh
checkpoint directory to rerun a corrupted study.

The [runnable SPA/KNN example](../examples/shared_knn_tuning.py) compares two
ranks and four neighbor counts with one projection worker per fit. It ranks
candidates by balanced accuracy on the training folds.

```python
from supervised_nmf.study import calibration_knn_grid

report = calibration_knn_grid(
    classifier,
    {"score_threshold": [1.0, 2.0, 3.0], "n_components": [2, 4],
     "n_neighbors": [3, 5, 9]},
    X_train, y_train, cv=5, seed=42, threads=1, scoring="accuracy",
    checkpoint_dir="runs/my-explicit-grid",
)
```

This example also uses the absolute-screening `classifier` configured above.
The function evaluates the declared grid and returns a JSON-compatible report,
with provisional CV ranking and grid-refinement diagnostics. It performs no
full-training refit, validation evaluation, majority fallback, or default
selection. All required folds must qualify for a candidate to be ranked.
The `scoring` choice and generic/metric-specific score fields follow
[the calibration report contract](#selection-objective-and-report-fields).

For fixed representation parameters and a fixed training fold, it fits the
representation once and reuses the exact training coordinates and validation-fold
projection across neighbor counts. A shared representation failure invalidates
every associated neighbor count; a KNN-specific failure invalidates that
candidate. Computational accounting counts the shared fit once. Representation
random states must be fixed integers. Supported estimators are `NMFClassifier`,
raw `KNeighborsClassifier`, and standard sklearn pipelines ending in KNN;
other KNN settings stay fixed within this grid.
Use `calibration_search` for logistic regression or linear SVM, including
pipelines that fit an SVM in a transformation before the final KNN. The
shared KNN helper does not enforce SVM policy across pipeline steps.
For SD KNN, the fitted training-fold scaler is reused across neighbor counts.
`knn_normalization` stays fixed within one shared grid; changing the metric
requires a separate declared comparison.

**Checked grids** share the fitted training
coordinates and the validation projection. Each feasible neighbor count
applies the optional scaler to that projection once and makes its own
checked decision, including any fixed
threshold. The same rule applies in rank expansions. With at least 16
feasible counts below the training size, a fold can sort and reuse
estimates of squared distance for unchanged coordinates. The temporary
arrays retain at most 12 MiB per fold. Every count still verifies its own
neighborhood and vote. A reusable distance table that fits within the
fold budget takes precedence over a deferred index. Preparation of shared
estimates or a deferred index is charged to
`knn_reuse_setup_seconds`. Each count's `prediction_seconds` excludes this
setup and includes its checks and decision.

**Stock grids** apply any SD scaler once to the shared validation
representation. Since version 0.3.0 they also share Euclidean neighbor queries among
compatible fitted KNN heads. Callable weights, other metrics, sparse inputs,
unknown backends and uncertain distance/vote boundaries use each selected-k
public estimator on the whole original query batch. This internal adapter
does not add a user setting or change tie rules. Its sklearn fitted-state
compatibility is checked conservatively.

Current source checks the complete shared distance matrix for finite values
once per immutable group. Under the ordinary NumPy error policy, it checks
neighbor boundaries before vote arithmetic, reuses votes for requested counts
with clean boundaries, and avoids repeating completed boundary qualification.
Nondefault NumPy error policies retain the original vote/guard order. Optional
vote-cache construction failures use the original per-count calculation.
Weighted accumulation can differ in its final floating-point bits; the existing
vote and threshold guards still select native execution on uncertainty.

When an early boundary check selects public fallback, per-head
`neighbor_query_reuse` diagnostics set `vote_checks_performed=False` and leave
`near_vote_rows`, `near_threshold_rows`, `invalid_vote_rows`, `vote_guard` and
`uncertain_rows` as JSON `null`. These fields were not computed.
`near_boundary_rows` records the observed boundary count, and
`uncertainty_lower_bound_rows` is a lower bound on the total uncertain rows.
Report consumers must not interpret an uncomputed count as zero.

This reduces repeated qualification and vote work; a duplicate-heavy batch
can still pay for a shared query followed by native per-count calls on the
whole original query batch. It does not guarantee faster complete calibration:
small or sparse grids and full workflows retain measured costs and variability.
The [development record](../research/engineering/development-protocol.md#guarded-neighbor-reuse-in-explicit-grids)
describes the decision and its limits. Use a new checkpoint directory after a
source change; historical checkpoints are not migrated to the new identity.

Report schema 3 adds `knn_reuse_setup_seconds` and `knn_shared_query_seconds`
to `compute_seconds`. Shared queries are charged once per fold/backend group;
per-head `prediction_seconds` records voting, guards and any public fallback.
A completed resume retains historical compute totals and performs no new
representation fits or neighbor queries. Those totals are not resume runtime.
Source and schema identities prevent reuse of old checkpoints under this change.

Shared KNN calibration uses the training coordinates from the original fit. If
scikit-learn does not expose usable fitted coordinates, calibration raises
`RuntimeError` and leaves the affected fold available to retry. Completed folds
can be reused once the coordinates are available under the same source and
runtime identity. The shared grid fits the pipeline once per representation
and fold using `n_neighbors=1` for stock KNN or the smallest declared
count for checked KNN. It requires one final KNN fit on the fold
labels after preprocessing. On validation rows it calls each active
intermediate step's `transform` in prediction order. An intermediate step
can supply `fit_transform` and `transform` without a separate `fit` method.

A scikit-learn fit callback can inspect the neighbor count and change only
one candidate's fit. The shared grid checks for `set_callbacks` registrations
after applying each candidate's parameters, including step replacements and
setters. If it finds a registration, it raises `RuntimeError` before fitting
or accessing its checkpoint directory.

For configuration instances, the check follows the values of the dictionary
returned by public `get_params(deep=False)`. This also applies to containers
and NumPy subclasses with additional parameters, and to objects without a
`fit` method. If the method rejects `deep=False` and its signature confirms
that the keyword is unsupported, the check skips it. If the signature is
unavailable or a compatible method raises an error, the error propagates.
This prevents an inspection failure from silently allowing checkpoint reuse.
The check also follows the references below.

- Members of lists, tuples (including named tuples), sets, frozensets, and
  deques. For dictionaries it follows keys, values, and a `defaultdict`'s
  factory. It also reads mapping proxies over finite, side-effect-free mappings,
  the backing mappings of `ChainMap`, and the `data` of `UserList` and `UserDict`.
- Object references in NumPy arrays, scalars, and dtypes, and the components of slices.
- Defaults and closures of Python functions, owners of bound methods, and the
  callable and arguments bound by `functools.partial`.

Use `calibration_search(..., refit=False, checkpoint_path=None)` with the same
folds to run the complete pipeline independently for each neighbor count. Use
it when a callback is reachable only through another container, opaque callable,
global, class or module namespace, or undeclared object attribute, or when user code installs callbacks
during fitting, transformation, or prediction.

Checksummed fold records can be reused only with matching data, folds, grid, scoring,
estimator, source and runtime identity. A report describes the declared grid and
does not certify completed tuning. Record subsequent grid decisions and numerical
qualification before freezing the final study.

### Full-training neighbor counts

For `weights="uniform"`, choosing `n_neighbors` equal to the number of training
rows in a fold makes every training row contribute one vote. The resulting
class probabilities are that fold's class frequencies. This is a legal grid
endpoint, not a recommendation to choose it: select neighbor counts through
the declared training-only comparison. The full-training count can differ
between folds; a count exceeding a fold's training size remains invalid.

**Checked KNN** counts class labels directly for a full uniform vote.
It still validates each query and performs any required diagnostics.

**Stock KNN** can reuse this result in eligible dense Euclidean grids
without a redundant full-size prediction query. In the fixed shared-grid call sequence, a brute
query can request only enough neighbors to serve the smaller counts and their
boundary checks. A sole full-size head still performs a real one-neighbor
query before producing the full-training votes. Native input validation,
probabilities, class ordering, tie decisions and explicit thresholds are
preserved. The implementation does not replace query validation with an
unconditional class-frequency result.

This internal optimization has no public switch. It requires qualified native
methods, numeric state, error policy and callback behavior. Scikit-learn
1.9.1 and 1.10.0 qualify for the full-membership shortcut with Joblib 1.6.0.
The checks compare the live classifier and its
direct operations with the source in the installed distribution. Other pairs,
including scikit-learn 1.9.0 with Joblib 1.6.0, can still share an ordinary
full-width neighbor query when eligible. Otherwise, each classifier makes
its own prediction at its selected neighbor count.
Custom backends or methods, unsafe coordinate magnitudes and distance-weighted
heads do not acquire this shortcut merely because their neighbor count equals
the training size. With BallTree, each fitted head makes its own prediction at
the selected neighbor count. Widening that search can change which branches
the tree visits. In the ordinary serial Joblib configuration (`n_jobs=None`
or `1`), KDTree heads fitted by the grid on the same numeric array can
share a full-width query. A multiworker head admitted under the warning
policy above queries its selected width so its scheduler receives the
expected calls. An unsafe or indeterminate schedule raises
`ConcurrentOperationError` before dispatching the selected query. Pipeline
calibration fits each neighbor classifier before preprocessing the validation
fold, as an independent pipeline fit would. If validation changes the stored
coordinates used by the fitted heads, each KDTree queries its selected neighbor
count using its fitted index. If a pipeline provides a prebuilt neighbor
index during training, calibration fits
each candidate from that index. This preserves the distance metric stored in
a KDTree or BallTree. Each KDTree head fitted from an index queries its
selected neighbor count. In an explicit Joblib context, with a custom dispatch
backend, or when calibration cannot verify the functions that schedule a
KDTree query, each classifier predicts at its selected neighbor count. This
preserves warnings and errors specific to that count. When instrumentation
needs to observe every candidate's native prediction, use `calibration_search`
with the same folds to fit and query the candidates independently. Grids without a
successfully fitted full-size head skip this extra planning setup.

Per-head `neighbor_query_reuse` records can identify the vote basis as
`native_query_training_histogram` or `short_query_training_histogram`.
When full-membership proof resolves an otherwise uncertain vote, the record
sets `full_membership_certified=True` and
`reason="uniform_full_membership_certified"`; the original uncertainty counts
remain available. Those fields do not report a new fit or a changed tie rule.

Fold `neighbor_queries` records describe attempted shared-query widths in
`shared_query_neighbor_counts`. A failed optional short attempt can be followed
by the original full shared query or the selected head's public prediction.
The records retain `short_query_attempt_seconds`, attempt warnings/errors and
`short_query_upgrade_reason` when applicable. Shared `query_seconds` already
includes each shared attempt: do not add `short_query_attempt_seconds` again.
Native per-head fallback remains charged inside that head's prediction time.

Complete-call benefits depend on whether this endpoint occurs and how much
neighbor work it saves. Ordinary grids, guarded fallback and completed resumes
can retain overhead; this is not a speedup for every input. Completed resumes
perform no new queries, retain historical compute totals and still validate
source/runtime identity. Use a new checkpoint directory after a source change.
The [development decision](../research/engineering/development-protocol.md#uniform-knn-full-training-membership)
records the measured benefit, retained costs and compatibility tradeoff.

Recognized NMFClassifier and screening/PCA/KNN layouts also share training-fold
screening statistics across cutoff and rank settings. The report counts
`screening_statistics_seconds` and `screening_selection_seconds` separately.
Empty screens and impossible ranks remain explicit failed candidates with a
`failure_stage`; no threshold or rank is silently substituted. Generic pipeline
layouts retain their ordinary fit path when at least one requested neighbor
count is feasible for the fold.

For each representation and fold, if every requested `n_neighbors` exceeds the
actual training-fold size, the helper records a failed fold with
`failure_stage="neighbor_feasibility"` and `preflight_rejected=True` before
screening, fitting or validation projection. Skipped operations have zero
recorded work and no fitted diagnostics or warnings. This neighbor-count failure
takes precedence over errors or warnings that those unexecuted operations
might have produced. A count equal to the training-fold size remains allowed.

The declared candidates and all fold records remain in the report. A group with
at least one feasible neighbor count still fits its shared representation. If
the representation is valid, oversized counts fail individually. If it fails
or does not converge, its outcome takes precedence for every count in that
fold. Any head fits already performed retain their recorded time. With unequal
fold sizes, feasible folds
still execute and retain their diagnostics even if a candidate fails elsewhere.
A candidate must be valid on every fold to qualify; successful folds are never
averaged into a valid score for an otherwise failed candidate. Completed failure
receipts follow the ordinary source-bound resume rules. This check is specific
to `calibration_knn_grid`; generic search does not infer a training-size rule
from an arbitrary estimator parameter named `n_neighbors`.

### Execution order for restartable grids

`calibration_knn_grid(..., execution_order="representation")` is the default:
it evaluates all folds for one representation group before advancing to the
next group. Set `execution_order="fold"` explicitly to evaluate all representation
groups within a fold before advancing to the next fold, when the grid qualifies:

```python
fold_report = calibration_knn_grid(
    classifier,
    {"n_components": [2, 4, 8], "n_neighbors": [3, 5, 9]},
    X_train, y_train, cv=5, seed=42, threads=1,
    execution_order="fold",
    checkpoint_dir="runs/my-fold-first-grid",
)
print(fold_report["execution_order"])
# {"requested": "fold", "resolved": "fold", "fallback_reason": None}
```

This example uses the screened `classifier` with fixed integer randomness from
above. Fold-first execution is intended for long, restartable grids with
multiple ranks or other representation settings. Completing those settings
within each fold can reduce repeated screening after partial resumes. It
changes intermediate progress: individual candidates can take longer to have
all their CV folds complete. Candidate selection, tie-breaking and final report
records retain canonical representation-then-fold order.

The fold-first option applies only when every representation group qualifies:
an exact built-in `NMFClassifier` with screening enabled, or a recognized exact
screen/KNN or screen/PCA/KNN pipeline, with plain constructor values, fixed
integer randomness and supported built-in KNN settings. Subclasses, custom
transforms, callable weights or metrics, estimator-valued hooks, and pipeline
memory or metadata hooks are outside this gate. Otherwise accepted
configurations keep the original order when they do not qualify; this option
does not bypass ordinary estimator or search validation.

The report's `execution_order` dictionary records `requested`, `resolved` and
`fallback_reason`. The same dictionary is saved under `execution_order` in
the payload of the checkpoint's `identity.json`. A successful opt-in has `resolved="fold"`
and `fallback_reason=None`. For a fold-first request, a single representation
group resolves to `"representation"` with
`fallback_reason="single_representation"`; an unsupported configuration resolves
to `"representation"` with
`fallback_reason="unsupported_configuration"`. The default request resolves
to `"representation"` with no fallback reason. Changing the requested order
requires a new checkpoint directory, even when both requests would resolve to
the same order. Only `"representation"` and `"fold"` are accepted values.

This option changes scheduling only; it does not itself persist screening
statistics or change the fold-receipt commit boundary. Compute totals add
historical committed work
to newly committed work. Screening actually repeated after a restart is new
computation and is counted once when its fold receipt commits; interrupted
attempts without committed receipts remain outside those totals. A complete
resume already performs zero screening or representation fits. A single
representation offers no scheduling advantage. Benefits depend on the grid and
interruption history; short workflows can be slower, and no universal runtime
improvement is promised.

### Early recovery of screening statistics

`calibration_knn_grid(..., screening_statistics_recovery="off")` keeps the
default receipt-based restart behavior. Set `screening_statistics_recovery="early"`
to save eligible training-fold screening statistics before the corresponding
representation fit and fold receipt complete:

```python
report = calibration_knn_grid(
    classifier,
    {"n_components": [2, 4], "n_neighbors": [3, 5, 9]},
    X_train, y_train, cv=5, seed=42, threads=1, scoring="accuracy",
    checkpoint_dir="runs/my-recoverable-grid",
    screening_statistics_recovery="early",
)
recovery = report["screening_statistics_recovery"]
```

Use this opt-in for restartable screened grids when preserving statistics from
an interruption before a fold receipt is useful. It can help even with one
representation; it is independent of `execution_order`. It does not save a
fitted NMF/PCA representation or avoid its unfinished fit. Ordinary successful
runs pay extra serialization, metadata and source/runtime-guard costs; completed
resumes still check metadata. Neither setting promises faster total execution.
Only `"off"` and `"early"` are accepted. The requested policy is part of checkpoint
identity, so changing it requires a new checkpoint directory.

Persistence is limited to recognized exact screened `NMFClassifier`, screen/KNN
and screen/PCA/KNN layouts with ordinary parameters, fixed integer randomness
and supported built-in KNN settings. Custom subclasses/transforms, pipeline
memory or metadata hooks, callable metrics/weights and other unsupported
configurations retain their ordinary computation. Early reuse also requires
default NumPy error handling without a callback and standard finite checks;
statistics that emitted warnings are not published. Unsupported fitted-state
encodings also retain ordinary computation. In particular, object-dtype
class arrays containing NumPy string scalars bypass persistence with
`codec_unsupported`; object arrays whose elements are exact Python strings
can be persisted and restored when the other eligibility conditions hold.
The report records `eligible`, `bypass_reason` and current-call
bypass/publication information.
Existing checkpoint and metadata validation still apply when reuse is bypassed.

Each committed event has immutable JSON accounting metadata and a separate
learned-array payload. A successful statistics event can survive an interruption
before its representation receipt, and a later call can restore it. With valid
metadata, an unavailable or invalid learned payload can be recomputed as a new
event; the old event, consumers and recorded cost remain unchanged. Allocation
failures and invalid accounting authority are not silently treated as cache misses.
Missing or invalid metadata is an error. In particular, all expected existing
receipt references are checked under the checkpoint lock before new fold attempts
or fitting, even when an earlier receipt is missing. Input validation and runtime
initialization still precede this preflight. This option does not repair lost accounting
authority. A completed-only call validates metadata without opening the learned
payloads; that is not a claim that unused payload bytes were verified.

The final JSON rename commits the event. Recovery relies on atomic renames
within the checkpoint directory and on subsequent file lookups seeing their
outcome. On Windows, a permission error during a rename can trigger up to
five retries, with up to 1.55 seconds of scheduled waiting per file. If a
failed JSON rename leaves its destination present or its status uncertain,
calibration stops before saving the affected fold receipt. It also stops if
it cannot record the link between a committed event and its fold. Restart
with the same checkpoint directory so calibration can verify the saved event
and account for the fit once. Temporary files and payloads without committed
JSON are retained as interruption evidence and ignored on restart.

If calibration cannot record the time spent reading a checkpoint or complete
the bookkeeping for a restored screening event, it raises
`StatisticsRecoveryError`. Restart with the same directory to retry the read.
If the read is already aborting, its original error or interruption propagates.

Original `compute_seconds`, `tuning_seconds`, `screening_statistics_fits` and
fold work flags retain their committed-receipt meaning. The additional
`screening_statistics_recovery` report records each unique event and its
consumers. Its `union_statistics_seconds` and `union_tuning_seconds` remove
receipt-backed event costs once before adding all durable events, including
events without a completed consumer. They are alternative historical accounting
totals, not extra costs to add to the original totals. `current_call` separately
records actual statistics fits, restored/published events and recovery timers.
Interrupted attempt records remain separate evidence of uncommitted work.
These overlapping/historical clocks are not a wall-time partition.

Data, grid, fold, estimator, policy, source and runtime identity must still match.
No cross-source checkpoint migration, generic estimator serialization or
power-loss durability is promised. The [development decision](../research/engineering/development-protocol.md#early-recovery-of-screening-statistics)
records the tested benefits, costs and recovery boundaries. This option belongs
to `calibration_knn_grid`; `calibration_rank_search` retains its existing default
`off` calls and does not expose it.

## Reconstruction diagnostics

For large, low-rank float64 fits, report-only reconstruction norms can use
128-row blocks. The input shape must be 8,192–32,768 rows by 1,024–4,096
features, with rank 1–32 and matching coordinate/component shapes. The runtime
and all three arrays must satisfy one of these configurations:

- All detected BLAS pools are one-thread MKL, and the arrays are C- or
  F-contiguous.
- On Windows, exactly one BLAS pool is detected as AOCL/BLIS with prefix
  `aocl-libblis` and version
  `AOCL-BLAS 5.3.0 Build 20260511`, using one thread, and all arrays are
  C-contiguous.
- On Windows, exactly two BLAS pools are detected: one MKL and one AOCL/BLIS
  with prefix `aocl-libblis`, version `AOCL-BLAS 5.3.0 Build 20260511`, and
  architecture `zen3`. Both use one thread, all arrays are C-contiguous, and
  both the observation count and feature count are divisible by eight.

Larger fits can also use blocks. The extended range covers 8,192–162,112 rows
and 1,024–4,608 features, up to 162,112 × 4,096 matrix elements and rank 1–32.
It applies when either dimension exceeds the original range. All three operands
must be plain, contiguous float64 NumPy arrays, and NumPy must be using its
default floating-point error policy.

- On Linux with one single-threaded MKL pool, a C-contiguous input uses
  128-row blocks. A column-major input uses blocks of features.
- On Windows, the two-pool MKL and AOCL/BLIS configuration described above
  uses 32-row blocks. The layout and alignment requirements still apply.

The check uses the thread counts in effect when the fit reports its error,
after projection thread controls have ended. On Windows the mixed-pool rule
reflects the tested NumPy AOCL configuration. The inventory alone cannot
identify which library NumPy uses. Screened arrays can be column-major and
then use the full product on this mixed runtime.

Blocking uses the supplied layout directly. Other shapes, layouts and runtimes
use the full product. In the extended range, extreme or nonfinite factor
values, an unsafe block calculation, or a large combined norm also trigger
the full expression. This fallback can require full-size temporary storage.

The result is the Frobenius norm of the reconstruction residual. Changing
the block shape can change floating-point rounding, especially for a nearly
exact fit. The estimator computes this diagnostic after fitting. Optimizer
steps, stopping decisions and predictions use the fitted factors directly.

## Bounded rank exploration

`supervised_nmf.search.calibration_rank_search` explores a rank parameter
in a supported KNN estimator. Like `calibration_knn_grid`, it requires
`checkpoint_dir` and accepts `scoring="accuracy"` or `"balanced_accuracy"`.
The shared grid also accepts `execution_order` and
`screening_statistics_recovery`. Bounded rank search uses their defaults
internally. Its stages, winner comparison, and refinement decisions
use that same selected objective. It adds `rank_parameter=None`, `max_expansions=2`, and
`max_rank=None`. The rank parameter is inferred only when exactly one
`n_components` grid parameter is declared. An upper-boundary winner may be
tested at doubled rank with its other parameters fixed. New ranks are bounded
by known fold-local dimensions and an optional user cap. Original grid entries
are preserved, including infeasible ones.

Bounded search accepts positive integer ranks, including custom integral
values that can be cloned, identified for checkpointing, and fitted by the
estimator. The initial estimator must expose the parameter name. Each grid
entry must assign it to the package's NMF classifier or to a PCA, NMF, or
FeatureSPA pipeline step, including when the grid replaces the step.
Boolean values and NumPy durations are invalid for ranks and expansion limits.
For a custom integral value, Python indexing and integer conversion must
agree when both are available. PCA uses indexing to slice components, while
other supported estimators can use integer conversion to store their rank.

Candidate records retain the declared parameter display. Rank comparisons and
refinement bounds use the numerical values, including declared ranks that
exceeded a fold's dimensions. For example, if rank 1 qualifies and rank 9
does not, the report retains both bounds and marks the upper rank unresolved.
When the grid includes two PCA steps, for example, `rank_parameter` selects
which step to expand. The final refinement report keeps the other step's
range from the full initial grid, including when a later stage wins.
In a standalone shared grid, a parameter name used by both a factorizer and
an unrelated transformer is reported as categorical. Its settings do not
share a numerical rank scale.
When reporting a supported representation, a setting with no usable numeric
coordinate retains its fit result but does not supply a numeric bound. A
selected setting of this kind is reported as categorical. Finite extended-
precision PCA fractions retain their precision in the report. Checkpoint
reuse requires the same scikit-learn `skip_parameter_validation` setting:
changing it can make a previously failed PCA setting eligible.

The returned report contains each stage, its candidates, the selected settings,
`scoring`, `selected_mean_score`, `stop_reason`, and
`unresolved_upper_rank_boundary`. Exhausted budgets, user
caps, and unresolved failed upper candidates do not certify completed search.
Even when `search_complete` is true for this upper-rank policy,
`tuning_complete` remains false: screening and neighbor choices have not been
jointly reoptimized and no global optimum is claimed. This helper supports the
shared evaluator's KNN layouts and performs no refit or outer evaluation.

An accepted pipeline containing `FeatureSPA` uses fixed-basis NNLS coordinates
for both its training and validation observations. Rank search refits that map
inside each training fold and preserves the fitted coordinates supplied to the
classifier when reusing the representation across neighbor choices. See
[standalone SPA coordinates](#standalone-spa-coordinates).

Run `python examples/grouped_tuning.py --output runs/grouped-example` for a
small synthetic subject-separated example. Calibration, final fitting and
evaluation each use one native numerical thread.

## Local CelebA data

```powershell
python examples/celeba_classification.py --dir PATH/img_align_celeba `
  --attributes PATH/list_attr_celeba.txt `
  --partitions PATH/list_eval_partition.txt `
  --attribute Smiling --quick
```

Replace these example paths with the supplied data location. Attributes may also
be a CSV with an image ID column. Empty CSV data records (zero fields) after a
valid header are ignored. Whitespace-only CSV records, quoted empty/whitespace
fields and delimiter-only empty fields retain their existing validation; they
are not treated as empty records. Quoted multiline fields are parsed intact.
Official whitespace text also ignores whitespace-only data lines. A valid
header with no labels still fails, and leading empty records do not replace
the required first header. CSV malformed-row numbers count logical data records
after the header, including ignored empty records, rather than physical lines.

The loader checks IDs, labels, required images and official partition codes.
It samples uniformly within each partition. This development example uses only
training and validation images. It checks that their image IDs are disjoint.
Checking whether the same person appears in both partitions requires a separate
identity audit. The final-test attempt in the original
[default-selection study](../research/celeba-default-results.md) ended before it produced
test predictions. A separate [October 12 official-partition study](../research/validation.md#october-12-official-partition-evaluation)
evaluated held-out test images with identity and exact-image-duplicate exclusions.
