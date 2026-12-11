# Methodology and changes from the research scripts

Author: Chang Cheng. This package is based on his dissertation and original
research scripts, preserved in `provenance/original/`.

## Retained behavior

Rows are observations; columns are nonnegative features. Binary labels supervise
univariate pooled-variance screening. Retained columns keep their original
nonnegative values. The historical estimator uses Frobenius NMF, coordinate
descent, NNDSVDa initialization, and Euclidean KNN on the returned coefficients.
The historical path fits the selected features in raw units and leaves coefficients
and basis vectors unnormalized. Use `nmf_input_scaling="raw"` with the recorded
solver, screening, coordinate and head settings for that input convention. The fitted
feature mask and basis are reused for new observations. The historical simulation
generator preserves the original random draw order with a local RandomState.

## Explicit changes and reasons

| Change | Reason and effect |
| --- | --- |
| Reusable sklearn-style estimators | Extract the script pipeline without coupling training to plotting, console output, or dataset paths. |
| SPA with absolute-score screening as the default | The revised CelebA selection policy prioritizes absolute screening among accuracy-qualified methods, then measured cost. The completed [four-solver comparison](../research/nmf-solver-comparison.md#development-results) also selects SPA under its declared rule; its status remains `selected_for_audit`. The original time-first decision and revised policy are recorded in the [results](../research/celeba-default-results.md). CD and historical percentile screening remain available. |
| MU solver alongside SPA and CD | `NMFClassifier(solver="mu")` uses the same unregularized Frobenius objective and NNDSVDa initialization as the MU comparison. Screening, KNN, and the SPA default are unchanged. ANLS-BPP remains experimental. Adding MU to the API does not provide additional benchmark evidence or establish theoretical superiority. |
| One training-derived input scale for CD and MU | Fresh fits divide the screened inputs by their mean and save it for projection. This makes the solver inputs dimensionless and preserves relative feature weights. See [CD and MU input units](api.md#cd-and-mu-input-units). |
| Optional logistic final classifier | `classifier="logistic"` replaces KNN with training-coordinate standardization and L2-regularized logistic regression. This is an explicit extension of the original classification stage. KNN remains the default; the factorization and screening definitions are unchanged. Matched logistic versions of NMF, PCA, screening-only and raw-feature comparisons support assessment of Wang's R7/R14 concerns. Their inclusion does not establish comparative performance. |
| Numerical cap increased to 20,000, tolerance unchanged at 1e-4 | Six formerly limited CD folds converged above 10,000 iterations. The classifier and comparison convenience defaults now match the qualified study allowance. This changes permitted work, not equations or stopping tolerance; previously truncated outputs need not be identical. |
| Absolute pooled-t cutoff alongside percentile selection | Supports threshold-based screening with an inclusive boundary. Historical percentile screening remains a separate option. |
| Stable float64 screening statistics | Per-feature rescaling prevents overflow/underflow without changing the pooled-t statistic mathematically. The selector returns the features in their supplied units. CD/MU apply their input-unit policy after screening. Finite-precision differences from f_classif remain possible. |
| Explicit globally constant and classwise-constant feature handling | Globally constant features provide no class information; classwise constants at different values have infinite separation scores. No variance floor silently changes the statistic. Near-zero denominators remain visible through score diagnostics. |
| Empty selections and infeasible ranks are reported as failed fits | Prevent invalid NNDSVDa configurations or silent feature additions. A CV candidate with a failed required fold cannot be ranked using only its successes. |
| Consistent NMF settings within tuning and final fit | Removes the original simulation's 300-versus-400 iteration mismatch. Iteration caps do not certify convergence. |
| Warnings and numerical diagnostics retained | Makes failed and nonconverged attempts auditable instead of suppressing them. |
| Independent baseline tuning and PCA/screening-only comparisons | Prevents unscreened NMF from inheriting a rank optimized for the screened pipeline; tests the contribution of factorization. |
| Broader metrics, timing, and run records | Separates classification under imbalance, model-selection expense, fit expense, and numerical reliability. |
| Official CelebA partition loader | Replaces selecting the first sorted files then randomly splitting. This is a new evaluation protocol, not historical reproduction. Grayscale resizing and intensity scale are retained. |
| Fixed-basis SPA training coordinates | Since v0.3.0, the default `NMFClassifier` projects SPA training observations against the fitted basis, matching its prediction map. Version 0.5.0 extends that policy to standalone `FeatureSPA.fit_transform` and newly fitted SPA classifiers with explicit `training_coordinates="fit_transform"`. CD/MU retain their fitted training coefficients unless `"transform"` is requested. Historical accuracy and timing results apply to the convention actually evaluated; retraining from an anchor-coordinate policy can change both. See the [current coordinate policy](api.md#training-coordinates) and [historical migration notes](releases/release-0.3.0.md#spa-training-coordinates-migration). |
| Controlled simulation extensions | Independent within-block noise factors vary signal/background correlations; an explicit all-features mode tests cross-block correlation. The exact original generator remains separate. XOR is an additional marginal-screening failure case. |
| Explicit per-method parameter grids | Tune NMF/PCA rank, the applicable screening parameter, and the chosen classifier's parameters: KNN neighbors/weighting, logistic inverse regularization, or linear-SVM regularization. Use the same training folds and record grid revisions and numerical qualification before final evaluation. |

## SPA procedure and scope

`FeatureSPA` uses features as candidate anchor columns, preserving the orientation
in the revised dissertation. Training column L1 normalization is used for anchor
selection. Successive projections select linearly independent residual columns.
The original-scale selected columns supply fixed anchor coefficients;
nonnegative least squares estimates their basis across retained features.
Training and new observations are then encoded by nonnegative least squares
against that fixed basis.

The anchor columns remain available in `FeatureSPA.fit_coordinates_`, with
their factorization residual in `reconstruction_err_`. Version 0.5.0
returns projected coordinates from standalone
`FeatureSPA.fit_transform`, consistent with `fit(X).transform(X)`. The default
`NMFClassifier` has used fixed-basis projections for classifier training and
prediction since v0.3.0; newly fitted SPA models now resolve explicit
`training_coordinates="fit_transform"` to the same map. The October 3–6
classification studies used the earlier anchor-derived training coordinates.
Their frozen results and source records retain that convention.

Selection normalization does not normalize observations or CD coefficients.
Comparisons report each solver's normalization convention.
Selected-column conditioning and rank deficiency are checked. Exact separable
fixtures can test mathematical orientation and reconstruction; arbitrary noisy
data do not thereby inherit a separable-recovery guarantee.

Reference: Gillis and Vavasis, *Fast and Robust Recursive Algorithms for Separable
Nonnegative Matrix Factorization*, https://arxiv.org/abs/1208.1237.

## CD and MU input units

Let $X$ be the screened training matrix and $s$ its arithmetic mean across
all entries. CD and MU by default fit $X/s$ and return coordinates $W$ and
a solver basis $H$. The classifier exposes $sH$ for reconstructing the
selected inputs. The squared Frobenius objective in the original units is
$s^2$ times the solver objective. Each classifier head consumes $W$.

For a common positive multiplier $c$, the screened mean of $cX$ is $cs$.
With the same screen and initialization, the solver therefore sees the same
input in exact arithmetic. This matters for finite CD/MU fits because NNDSVDa
fills zeros with the input mean while its SVD factors scale with the square
root of the multiplier. In raw units a change of units can shift the start,
stopping iteration and predictions. Screening and finite-precision arithmetic
can still change outcomes. Independently rescaling individual features also changes
their relative contribution to the objective.

Each cross-validation fold estimates its own mean after screening. Query
observations reuse the fitted mean. A refit in the new coordinate system may
change a tuned head, including the effective regularization of a linear SVM.
Recalibrate the configuration using training data when changing the unit policy.

## MU procedure and scope

The public `solver="mu"` path uses scikit-learn multiplicative updates with
Frobenius loss, NNDSVDa initialization, and no factor regularization. NNDSVDa
fills zeros in the initial factors with the input mean; it avoids using the
zero-filled NNDSVD initialization with multiplicative updates. The existing
`max_iter`, `tol`, and `random_state` parameters apply.

By default, KNN fits the training coefficients returned by `fit_transform`.
The explicit `training_coordinates="transform"` option instead recomputes
training coordinates against the fitted basis. New observations always use the
fitted feature mask and fixed basis. Both options retain the coefficient scales
and the screening-to-factorization-to-KNN pipeline.

MU uses a different convergence criterion from CD. Objective decrease and a
successful numerical fit do not establish global factor recovery or statistical
consistency. The final risk decomposition and coefficient-stability analysis
remain conditional on their stated assumptions for MU, SPA, and CD alike.

## Logistic classification extension

`classifier="logistic"` fits a `StandardScaler` followed by scikit-learn
logistic regression with L2 regularization and the `lbfgs` solver. Scaling is
learned from the classifier's training coordinates within each training fold,
then reused without refitting for new observations. It does not change the
NMF objective, basis, coefficient map or reconstruction diagnostic.
The default KNN path retains its original unscaled coordinates.

`logistic_C` controls inverse regularization strength. The separate
`logistic_max_iter` and `logistic_tol` settings control classifier convergence;
they do not alter the factorization controls. Optional balanced class weights
are computed from training labels only. Comparisons should record whether
weights were used and tune each representation/classifier combination on the
same folds. Raw-feature and PCA logistic baselines use the same final scaling
and classifier convention.

Classifier convergence warnings are retained separately and included in the
complete fit's convergence assessment. Classifier fit time includes scaling;
tuning and prediction time remain separate. The completed solver-selection
studies used KNN. Logistic-regression implementation checks do not replace
matched development comparisons, final evaluation, or a classifier-specific
theoretical analysis.

## Limits of claims

Prediction accuracy, complete support inclusion, reconstruction error, factor
identification and runtime are different outcomes. Retaining 25 of 250 true
features cannot establish full-support recovery. CD and SPA cannot share recovery
claims solely because both return nonnegative factors. The final theory remains
conditional on its population, reference, numerical and classifier assumptions.
Neither choosing a cutoff by CV nor switching to a linear classifier proves
statistical consistency.

Final Theorem 7.4.4 explicitly allows fitting the representation and uniform
KNN on the same training observations, with training-based screening, CV and
final refitting. It does not require an extra representation/classifier split.
Within each CV fold, validation observations still remain excluded from all
learned fitting. The theorem controls expected ordinary risk under its
configuration and sampling conditions; Corollary 7.4.2 proves consistency for
a specified exactly separable model and procedure. See the
[final-dissertation theory mapping](theory-implementation.md) for the corrected
numbering, assumptions and scope of classifier/solver extensions.

