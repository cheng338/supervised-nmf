# Changelog

This package originated in Chang Cheng's supervised NMF research scripts
accompanying his dissertation. This file summarizes published releases and
subsequent development changes; detailed release notes and historical study
records retain their original scope.

Release dates are GitHub publication dates in America/Indianapolis time.

## 0.7.0 — Unreleased

See the [release notes](docs/releases/release-0.7.0.md) for upgrade guidance.

- **KNN model persistence.** Saving an estimator with a pending checked or
  automatic KNN policy now requires a policy-aware reader to prevent silent
  changes to the next fit.
- **KNN migration warning.** Omitted `knn_policy` and `knn_policy=None`
  retain stock KNN and issue one `FutureWarning` per public KNN fit or
  package search. A future default of checked voting for supported direct
  KNN fits requires a separate decision after a public warning period.
  The warning does not apply to logistic regression, linear SVM or
  native scikit-learn baselines.
- Opt in with `knn_policy="checked"` for KNN or `knn_policy="auto"` for
  searches that also consider other heads. Use the outer estimator with
  `knn_n_jobs=1` (Python or NumPy integer). Parallel SPA projection
  remains available. Checks use the coordinates after scaling. Training
  order resolves distance ties and a strict winner can have a rounded
  probability of 0.5. Repeated weighted predictions can take longer.
- Pin `knn_policy="stock"` for legacy voting, callable weights, parallel or
  inherited neighbor queries, or wrapped NMF KNN in package calibration.
  Even with the 256-fold safeguard, stock KNN can misclassify in-range
  queries. Changing policies can change CV rankings. Recalibrate and refit
  with fresh checkpoints. See [checked KNN](docs/api.md#checked-knn) for
  supported settings and thresholds.
- Checked KNN can narrow the search for up to eight neighbors with
  bounded float32 estimates on batches with 8–32 coordinates. Close
  cutoffs receive additional checks. Voting still uses the stored
  coordinates after any scaling.
- Two-coordinate checked KNN can build its index earlier for prediction
  batches with 64–79 queries at 4,096–8,191 training rows or 24–27 queries
  at 65,537–131,072 rows. The first call can pay for construction. See the
  [scheduling conditions](docs/api.md#checked-knn) for exceptions.
- With 65,537–131,072 training rows, indexed two-coordinate checked KNN
  can refine distant queries without a full exact ranking. Other queries
  in the same block can still use their own pruning bounds.
- Four-coordinate checked KNN can accumulate squared distances one
  coordinate at a time and skip inverse weights for certified unanimous
  neighborhoods. Training-order ties and score thresholds are unchanged.
- For large training sets with 8–256 coordinates, checked KNN can avoid
  a second distance scan when cancellation produces a negative estimate
  but the error bound still separates the nearest neighbors. Exact hits,
  cutoff ties and inverse weights retain their existing rules.
- Package calibration rejects wrapped checked choices and distinguishes
  unresolved choices from known checked ones. A sampler that always
  returns stock estimators can be refused if preflight cannot determine
  that from its configuration. Finite choices can change the sampling law.

- Shared KNN grid and rank searches reject inconsistent or impossible saved
  scores before aggregation. Corrupt scores can now raise `ValueError`
  before any floating-point error from computing their variance. Resuming
  general calibration also requires verifiable balanced accuracy scores.
- Calibration preserves named inputs when a pipeline or column transformer
  uses NumPy strings for `"passthrough"`, `"drop"` or a built-in imputation
  strategy. Candidates that previously failed after losing column names
  can now win, changing the selected model or replacing a majority-class
  fallback.

- Stock NMF KNN predictions with supported built-in weights check extreme
  queries against all fitted points. Callable weights keep native voting.
  This recovers neighbors lost when distinct distances round together.
  On these rows, training order resolves equal distances and weighted
  voting distinguishes close majorities before rounding probabilities.
- Sensitive SPA fits and transforms reuse a verified exact inverse on
  repeated faces and combine packed integer products in fewer steps.
  The checks retain the individual targets and iteration limits.
- SPA reduces repeated work in ordinary fits by screening separated
  anchor norms and projections, grouping common NNLS pivots and
  checking bounded solutions without a full residual array. Close
  decisions retain the full checks and solver retry limits.
- SPA can refine two-component projections after discarding unused
  dimensions, even when zero padding takes the design over the dense
  work limit. It checks exact copies of selected anchors at higher ranks
  and can project wider input ranges with reversible variable scaling
  and mandatory exact verification. Repeated exact solves can reuse
  determinant-scaled inverses within a call. Refit to apply the anchor
  corrections.

- SPA checks for nearly identical training projections and weak mixing
  weights at ranks above two. It also checks individual queries near a
  zero coefficient. At all ranks above one, SPA checks whether a query
  residual could amplify a small error in the fitted basis. Refit to
  apply the training checks. Large NNLS problems can recover exact
  column matches missed by the initial solver and solve independent
  groups within the work limits. Overdetermined problems can receive
  a final exact check when a successful bounded least-squares retry
  fails verification, including after reduction to independent groups.
  Tall two-column projections can reuse packed design products across
  binary queries within a call.

- Two-component SPA now checks for tiny or uncertain NNLS coefficients
  that can change predictions after scaling. It also checks for closely
  spaced training anchors and refines the basis and projections together
  when needed. Refit existing models to use the complete correction.
  A feature with no overlap with either anchor can retain a verified
  zero coefficient pair. SPA also checks for nearly parallel fitted
  columns when the anchors themselves have disjoint support. It checks
  for unequal column lengths and weak mixing weights, retains basis
  checks when a feature exceeds the common scaling range, and detects
  distinct observations that project close together even when their
  anchors are far apart. These checks reduce sensitivity to batch and
  worker partitions. They can increase fit and prediction time. Binary
  targets can use exact counts or sums of selected design entries.

- Exact SPA NNLS refinement uses a direct two-column solve when the
  iteration budget permits. Large solves can share integer products
  across targets and accumulate them over feature slices. This avoids
  switching a whole block to slower scalar arithmetic when it exceeds
  the packing limit. Individual targets that require scalar arithmetic
  no longer force later eligible targets onto the scalar path. Each
  worker can use additional temporary space for mixed blocks.

- Automatic SPA projection now tries up to two batched NNLS pivots on
  eligible bases with 8–24 components and at most 64 features. Unresolved
  queries use checked SciPy solves with the original iteration limit. This
  can speed up varied queries. When many queries share the same active
  components, explicit `projection_solver="batched"` can be faster.

- SPA now refines NNLS coefficients on nearly dependent designs. Exchanging
  two identical features could otherwise change a prediction. The check
  covers both basis fitting and projection. Unresolved cases raise
  `FloatingPointError`. See the [API guide](docs/api.md) for work limits.

- SPA now checks final SciPy NNLS solutions during basis fitting and
  projection. Incorrect coefficients could silently change a prediction
  when the same query appeared in a different batch. Outside exact refinement,
  failed checks trigger one independent bounded least-squares solve and verification.

- Parallel SPA calibration now honors startup and serialization options
  supplied during worker configuration. Verified private projections can
  stay isolated when Joblib explicitly overrides a factory timeout default.
  This prevents an unrelated job's warnings from changing candidate
  selection in those cases. A backend supplying `prewarm=False` during
  setup also keeps fully observed private projections eligible.
  Calibration now keeps scores provisional when it cannot verify the
  array readers used before worker warning observation begins.
  A later read of the same temporary array can qualify if calibration
  verifies the file and its reader. Earlier results remain provisional. See
  [calibration worker behavior](docs/api.md#calibration-workers).

- When large terms cancel in a linear SVM fit, recovery can use a remaining
  SVD step to correct the residual while keeping the original penalty.
- Linear SVM recovery can now correct flagged fits with at most 128
  parameters when the full design exceeds the size limit. The solver
  budgets the active rows for each solve and checks the proposed model
  on all positive-weight training rows. A verified fit can qualify for calibration
  where the search previously fell back to the majority class. The solver
  charges for a centered check only when verification needs it. New SVM
  checkpoints use evidence version 5. Start a fresh search to use the
  change. See [linear SVM qualification](docs/api.md#linear-svm-qualification).

## 0.6.8 — Unreleased

See the [release notes](docs/releases/release-0.6.8.md) for upgrade guidance.

- `NMFClassifier` now raises a stage-specific `FloatingPointError` for
  nonfinite CD or MU factors, projected coordinates and unresolved
  reconstruction errors. When squaring the residual overflows, a scaled
  norm can recover a reporting error without refitting. Recovered fits
  record the correction and may qualify for calibration. Positive-tolerance
  MU still rejects nonfinite joint errors because they affect stopping.

- When `cv` is omitted, supplying fewer than two splits now raises
  `folds must contain at least two splits.` The minimum is unchanged.

- New linear SVMs in `NMFClassifier` and comparison models default to
  `svm_policy="recover"`. Verified corrections to the unscaled training
  problem can change coefficients, margins and labels. Use `"direct"` to
  keep native coefficients. Both policies add training checks that can
  exclude candidates and change the selected model. The simulation and
  CelebA comparisons expose `--svm-policy` and save each search's policy.
  See [linear SVM qualification](docs/api.md#linear-svm-qualification)
  for warnings, costs and limits.
- Linear SVM training checks now detect useful short steps before large
  observations start incurring loss and flag more near-zero decision
  errors. Centered checks can identify lost differences at large offsets.
  A dual bound can skip iterative work on small dense fits. Eligible
  wider fits can use bounded matrix-free LSQR beyond the SVD width limit.
  Both policies can do more work and flag additional fits. Only
  `recover` can publish a verified correction. New checkpoints record
  SVM evidence version 3 and require a fresh calibration search. See
  [choosing SPA units](docs/api.md#choosing-units-for-spa) for explicit
  conversion and training-only scaling examples.
- Previously fitted SVMs keep their predictions and recorded evidence on
  load. Otherwise loadable models without a saved policy use `"direct"` on
  clone or refit unless you change it. To adopt recovery, set
  `svm_policy="recover"` and recalibrate C on training data with a fresh
  checkpoint. See [model persistence](docs/api.md#model-persistence).

- Parallel SPA calibration recognizes the native provider lookup used by
  threadpoolctl 3.7.0 even when the reported patch version differs. This
  prevents a cold worker from excluding an otherwise qualified candidate
  solely because of the version label. Provider callbacks and cached matches
  still require verifiable warning coverage.

- Eligible parallel SPA projections during calibration run in search-owned
  Loky workers. A convergence warning from an unrelated fit in the application's
  reusable workers can no longer exclude those candidates. Calibration still
  requires warning evidence from the blocks that computed the coordinates.
  See [calibration warning coverage](docs/api.md#selection-objective-and-report-fields).

## 0.6.7 — Unreleased

See the [release notes](docs/releases/release-0.6.7.md) for upgrade guidance.

- Support scikit-learn 1.10 for KNN evaluation, SPA and KNN warning
  reporting, calibration checkpoints, and the default metadata routing in
  pipeline calibration. The minimum scikit-learn version remains 1.9.0.

- New CD/MU fits use one mean learned from the screened training matrix for
  factorization and projection. Use `nmf_input_scaling="raw"` for the earlier
  unit convention or repeat training-only calibration when switching to
  the new default. SPA continues to use raw inputs. Classifier bases and
  reconstruction errors are reported in input units. See [CD and MU input units](docs/api.md#cd-and-mu-input-units).
- SPA calibration can qualify a fold or full-data refit that uses process workers
  when every dispatched SPA projection block returns a clean convergence-warning
  observation and the other selection criteria pass. Calibration records this
  coverage as `worker_observed`. An otherwise valid fold or successful
  refit remains provisional if required
  warning coverage is incomplete or unknown. Python can suppress a warning
  before the worker observes it. Checking many small projection blocks can
  slow calibration. See [Selection objective and report fields](docs/api.md#selection-objective-and-report-fields).
- When `cv` is omitted, `build_cv_folds`, `calibration_search`,
  `calibration_knn_grid` and `calibration_rank_search` infer the count from
  the splits supplied in `folds`. Supply at least two splits. With both `cv` and `folds`
  omitted, the default is five. An explicit `cv` must be an integer of at
  least two and match the count when splits are supplied. See
  [Groups, folds and sample identifiers](docs/api.md#groups-folds-and-sample-identifiers).

## 0.6.6 — Unreleased

- Newly fitted `NMFClassifier` KNN heads use one worker by default. Set
  `knn_n_jobs` when fitting to select a different count or to inherit a
  Joblib setting. Previously fitted heads keep their saved worker count.
- Extend warning protection through prediction method lookup and output
  conversion. When Python warning filters are shared across threads,
  overlapping requests can still interfere with warning delivery.
  The [release notes](docs/releases/release-0.6.6.md)
  explain how to serialize requests or run independent CV folds with Loky.
- Report when workers may have issued warnings during SPA projection or a
  recognized BallTree query with a Python distance function. Calibration
  retains the affected fold scores and excludes provisional candidates from
  selection. Direct callers can inspect SPA dispatch with
  `projection_warning_coverage()`.
- Count rows that reach the iteration limit during rowwise MU projection.
  Held-out evaluation and calibration can now detect a limit even when a
  later projection converges or the caller misses the warning. New calibration
  checkpoints record evidence for these decisions.
- Report held-out projection convergence through supported preprocessing
  pipelines when the evaluator can identify the prediction that supplied the
  returned output. Evaluation reports also distinguish a call returning both
  labels and scores from a verified shared preprocessing pass.
- Include the available rank range and training dimensions in errors for an
  invalid `n_components` in `NMFClassifier`.

## 0.6.5 — Unreleased

- Report the fitted NMF classifier's convergence and iteration count through
  supported scikit-learn pipelines and refitted searches. After preprocessing,
  the report identifies which feature indices refer to the final estimator's
  input. See the [release notes](docs/releases/release-0.6.5.md) for the
  diagnostic fields and evaluation statuses.
- Preserve the completed prediction's projection diagnostics when a callback
  performs another transform or a custom predictor catches an error from a
  later attempt and returns the earlier prediction.
- Make SPA `NMFClassifier.fit_transform` honor a replacement transform,
  including a bound method borrowed from another fitted classifier.
- Allow eligible parallel KNN tree queries when workers can import NumPy or
  SciPy warning classes from an absolute directory on `PYTHONPATH` or from a
  base interpreter's enabled user site.
- Report both input problems when negative features accompany more than two
  recognizable classes in `NMFClassifier` or `BinaryScreening`.

## 0.6.4 — 2026-12-02

- Allow eligible parallel KNN tree queries during prediction and calibration
  in virtual environments created with `--system-site-packages`. Version 0.6.3
  could raise `ConcurrentOperationError` when warning classes came from the
  shared base installation.
- Speed up repeated parallel queries on large fitted KNN trees. With an
  inherited Joblib worker count and default transport settings, workers can
  reuse a snapshot of the tree. Each call checks the fitted buffers for edits
  before reuse. See the [release notes](docs/releases/release-0.6.4.md) for
  the measured timings and the cost of the first call.
- Fix SPA projection with NumPy integer execution settings. Large queries
  could lose rows when block indices overflowed, and a NumPy integer thread
  count could fail at the native thread limiter. A projection call now
  reuses its validated counts across internal steps.
- Reduce parallel scheduling overhead for eligible small SPA blocks and
  speed up repeated low-rank SPA prediction by grouping matching NNLS
  subproblems more efficiently.

## 0.6.3 — 2026-12-01

See the [release notes](docs/releases/release-0.6.3.md) for guidance on KNN
prediction and cross-validation with scikit-learn.

- Allow a stock Euclidean tree in the default NMF classifier to use an
  inherited Joblib worker count for prediction and calibration on Python
  runtimes with process-wide warning filters. When the caller leaves the
  backend open, eligible tree queries use Loky processes at that width.
- On scikit-learn 1.9.0 and 1.9.1, when one prediction method of a
  distance-weighted brute-force cosine KNN is replaced, the other stock
  method keeps its fitted-array results with NumPy string weights or metrics.
- Document how to surface failed folds in `GridSearchCV` and `cross_val_score`
  and how to run folds serially or in separate Loky processes.
- Explain why calibration needs the source file for a custom Python estimator
  even when the search runs without a checkpoint.
- Clarify which class the reported precision, recall and F1 describe and
  where to find those metrics for another class.
- Report the six estimator checks and the environment-wide `pip check` outcome
  separately in the environment verifier's console output and saved receipt.
- Place the timing lock in pytest's temporary directory for the session unless
  the caller sets `SUPERVISED_NMF_TIMING_LOCK`.

## 0.6.2 — 2026-11-30

See the [release notes](docs/releases/release-0.6.2.md) for guidance on
concurrent calls, fitted feature names and custom calibration folds.

- Protect Python warning delivery and native numerical thread limits during
  overlapping package calls. A caller can catch `supervised_nmf.ConcurrentOperationError`
  and retry. KNN prediction checks whether the requested workers can run safely.
- Add `NMFClassifier.get_feature_names_out()` for fitted SPA, CD and MU
  coordinates. The classifier's standard transforms return NumPy arrays.
- Identify the positive class for ranking metrics in evaluation summaries.
  When the recorded fitted cutoff targets the other class, show its label and value.
- Preserve the evaluation input when a pipeline transforms a NumPy array in
  place. Labels and scores now use the same original feature values, and the
  report fingerprints the original data.
- When an application replaces a KNN prediction or neighbor-query method,
  evaluation respects the head's label rule and any fitted decision threshold.
- Preserve native distance-weighted KNN decisions near ties when the neighbor
  count is a narrow NumPy integer, such as `np.int8(127)`.
- Clarify fold-count errors in the public fold builder and all three calibration
  searches. Document how to pass a reusable grouped partition through `folds=`.
- Add a screened KNN baseline to the quick start and the scikit-learn
  attribution for two identified passages to `THIRD_PARTY_NOTICES`.
- Remove a shared KNN shortcut specific to Joblib 1.5.3, below the package's
  existing minimum of 1.6.0.

## 0.6.1 — 2026-11-26

See the [release notes](docs/releases/release-0.6.1.md) for upgrade guidance.

- Raise the minimum supported NumPy version from 1.26.0 to 1.26.3.
- Batched NNLS uses the original cross product with absolute-valued targets
  for its optimality check when taking the absolute value changes the target
  layout or alignment. This preserves the reference decision for strided inputs.
- Calibration and comparison checkpoint errors now explain how to restart
  when an estimator or callback holds a random generator whose state cannot
  be verified.
- Add `supervised_nmf.evaluation.load_calibration_report(path)` to read a
  completed CV-only calibration checkpoint, including one marked ineligible
  for resumption. The reader raises an error when the saved evidence leaves
  a decisive score, selection or refinement claim unresolved. An optional
  SHA-256 verifies the file's bytes. New CV reports retain the convergence
  checks used for selection and the numeric coordinates used for refinement.
- Raise the minimum supported SciPy version from 1.11.0 to 1.15.0. Exclude
  SciPy 1.16.0 and 1.16.1 because repeated NNLS calls leak memory.
- Raise the minimum supported scikit-learn version from 1.6.1 to 1.9.0.
  This fixes prediction with string labels for caller-supplied, uniform-weight
  Manhattan KNN classifiers using brute-force search.
- Raise the minimum supported threadpoolctl version from 3.1 to 3.7.0.
  MKL limits now apply to the calling Python thread. This release also removes
  a spurious OpenMP warning that could stop Windows AOCL fits when warnings
  were treated as errors.
- Raise the minimum supported Joblib version from 1.3 to 1.6.0. This fixes
  resource-tracker errors during process-based projection on CPython 3.15.
- Require pytest 9.0.3 or later in the test extra. Exclude 9.1.0 because
  its fixture parametrization regression prevents collection of 32 solver tests.
- Set pandas minimums in the test extra to 2.1.2 on Python 3.11–3.12,
  2.2.3 on Python 3.13, 2.3.3 on Python 3.14 and 3.0.6 on Python 3.15
  and later. Pandas remains optional for ordinary installations.
- Lower the Matplotlib minimum in the `study` extra from 3.8 to 3.7.3
  on Python 3.11–3.12. With NumPy 2, the effective minimum is 3.8.4.
  Require 3.9.2 on Python 3.13, 3.10.5 on 3.14 and 3.11.2 on 3.15 and later.
- Require Pillow 13.0.0 or later in the `examples` and `study` extras.
  This fixes excessive memory use when the CelebA loader opens a JPEG
  with malformed EXIF metadata.

## 0.6.0 — 2026-11-23

See the [release notes](docs/releases/release-0.6.0.md) for upgrade guidance.

- Require scikit-learn 1.6.1 or later and remove the upper version bound.
  Version 1.6.1 fixed cross-validation with metadata routing enabled when
  callers omit `params` or pass `None`.
  [scikit-learn 1.6.1 release notes](https://scikit-learn.org/1.6/whats_new/v1.6.html#version-1-6-1)
- Standalone calibration now emits `CalibrationFallbackWarning` when it
  substitutes a training-majority classifier. Pass the calibration result to
  `evaluate_classifier` to carry that information into the evaluation report.
  Formatted comparison records also identify the fallback.
- Shared KNN calibration stops before committing a fold if the fitted training
  coordinates are unavailable or a pipeline's final KNN fit cannot be shared.
  A restart with the same source and runtime can reuse earlier completed folds.
  Shared grids check each candidate's constructor parameters, supported containers,
  and function captures for registered scikit-learn fit callbacks. A detected
  callback stops the grid before fitting or accessing checkpoints. Use
  `calibration_search(..., refit=False, checkpoint_path=None)` to run callbacks,
  including those held in opaque user code.
  Validation now follows the fitted pipeline's prediction order for intermediate
  steps that provide `fit_transform` and `transform` without a separate `fit`.
- Estimators fitted on uniquely named string columns check those names and
  their order at prediction or transformation. Calibration and comparison
  checkpoints also record the column schema. Standalone FeatureSPA supports
  named component output, and BinaryScreening reports the selected input names.
  The classifier now keeps its component coordinates as arrays for all three
  solvers even under a global scikit-learn table-output setting.
- The comparison examples use one worker and one native thread for final
  fitting and prediction. Their CV thread limit remains configurable. New
  timing records identify the host, effective numerical pools and interval.
  Serial comparisons complete CV before final fitting and retain separate
  measurements for the selected fit and cumulative refit work on restart.
- Preserve the selected classifier's predictions and fold scores when KNN
  calibration encounters a replaced prediction or query method. KDTree
  calibration also preserves selected-width warnings and errors when the
  functions that schedule its neighbor queries have been replaced. Serial
  brute-force grids that request all training neighbors can also reuse the
  full-neighborhood vote with scikit-learn 1.9.0 and Joblib 1.5.3.
- Allow MU projection to use the standard SciPy reduction when optional
  implementation details are unavailable. NumPy 2.5.2 with SciPy 1.18.0
  also qualifies for workspace reuse during logarithmic MU recovery.
- Reduce temporary storage and reporting time for larger low-rank fits on
  supported single-threaded Linux MKL and Windows MKL/AOCL configurations.
- Wide float64 rowwise MU projections can skip a direct residual calculation
  when the error bounds determine the stopping decision even after cancellation.
  Uncertain decisions still use the original active rows.
- Protect early screening-statistics recovery when a rename reports an error
  after publishing the event. Restart can recover the fit without charging
  it twice. Windows now retries transient rename denials. A new event also
  preserves the files of an earlier event if their identifiers collide.
- Preserve the original error or interruption when reading saved screening
  statistics. If recovery cannot record its read time or restore count, the
  study can be restarted without a spurious failed-fold receipt.

- Use numerical rank values for bounded calibration decisions and range
  reports. A custom integer rank could previously fit and score successfully
  and then fail during comparison. Rank expansion now checks the actual
  representation in each candidate when a grid replaces a pipeline step.
  For pipelines with multiple rank parameters, the final report retains the
  original grid bounds and classifications for the other steps.
  Calibration checkpoints also distinguish scikit-learn's parameter-validation
  modes, which can change fold eligibility.

- Fit each KNN calibration candidate before transforming validation data.
  A pipeline that edited its saved training array during validation could
  otherwise receive incorrect fold scores and select the wrong neighbor count.
  Raw fold records now omit an earlier neighbor-count error when the shared
  representation subsequently reports nonconvergence.

- Preserve a pipeline's fitted neighbor index when calibrating KNN. Rebuilding
  the index from its coordinates could change the distance metric, fold scores
  and selected neighbor count.

- Preserve the selected BallTree classifier's predictions when calibrating
  neighbor counts. On data with widely separated coordinate scales, sharing
  a wider search could change fold scores and select a different count.
  Tree-backed calibration also preserves warnings and failures from custom
  Joblib backends. Neighbor counts in calibration grids must be integers;
  NumPy durations now raise a validation error.

- Distinguish structured NumPy parameters by their scalar class and field
  layout in calibration checkpoints and shared-grid searches. For example,
  a callback can read a named field as an attribute on `np.record`. Shared
  grids and checkpoint readers also distinguish captured record scalars by
  their NumPy flags and supported backing storage.

- Check random-state ownership when reusing calibration, rank-search or
  comparison results. A restart can recognize equivalent supported private
  generators and reject saved fits that skipped draws needed by a later model.
  See the [API guide](docs/api.md#reusable-candidate-and-checkpoint-identity).

- The CelebA parameter-study example now checks the original run records,
  grid, and sample counts before resuming CV. A mistyped `--resume` path
  exits before creating a run or a data cache. See the
  [resume guide](docs/celeba-parameter-study-recovery.md).

- Recover fixed-basis MU projection coordinates when a positive update
  denominator silently underflows. Preserve the solver's callback order and
  return values when callers replace `numpy.dot`. See the
  [prediction batch documentation](docs/api.md#prediction-batches) for the
  effect of instrumentation on extreme inputs.

- Save a common CV partition for all models in a development comparison,
  including models appended on restart. Bind each saved evaluation to the
  estimator and grid configuration observed at calibration entry. Earlier
  releases drew folds for each model. With `seed=None` or a mutable
  `RandomState` split seed, later models can therefore produce different
  results after upgrading. Each call lists its models in `comparison.json`.
  Appending B alone keeps A's per-model files and lists only B in the summary.
  Supply A and B together for a combined summary.
- Record the first candidate and fold where checkpointed calibration observes
  a configuration change. A marked search can finish, and compatible completed
  CV reports and saved predictions remain readable. Fitting again from marked
  folds requires repeating the search in a fresh location. To read an archive
  through the API, reconstruct the original entry configuration, including
  any callback state. See [Recovering a search with custom transformations](docs/api.md#recovering-a-search-with-custom-transformations).
- Finish jobs started before upgrading with their original source and
  environment, or start again after upgrading with a fresh checkpoint path or
  comparison directory.

## 0.5.1 — 2026-11-18

- Start the Linux source test suite with one OpenMP, MKL and OpenBLAS thread
  so tests of completed checkpoints can exercise in-process reuse. A separate
  test covers the scheduler's decision when native pools start with two threads.
- Test cached scikit-learn pipelines with screening-statistics recovery set to
  `"off"` and `"early"`. Compare held-out predictions on matched cache misses
  and hits, and check when the screening step refits.
- Date historical study results and runtime profiles and identify which
  study tools the public source includes. The distribution metadata now
  provides a shorter installation and usage guide with versioned links.
  The source archive retains the complete README and API guide for offline use.

See the [release notes](docs/releases/release-0.5.1.md).

## 0.5.0 — 2026-11-18

See the [release notes](docs/releases/release-0.5.0.md) for changes to defaults, migration guidance and measured costs.

- Speed up SPA basis fitting and projection by applying the first batched
  NNLS pivot to all pending right-hand sides together.

- Reduce repeated source hashing in `calibration_search`, including checkpointed searches.
  Each check reads the source files and reuses a SHA-256 digest only when
  the freshly read bytes match exactly. Checkpoint reports also serialize
  long lists of integer fold indices with fewer conversions.

- Share CelebA study runtime identity observation between full initialization
  and later checks, preserving numerical behavior. Recovery still verifies
  the recorded source and runtime before reusing a fit. See the
  [maintenance decision and timing tradeoffs](research/engineering/development-protocol.md#shared-runtime-identity-observation).

- Keep prepared-QR construction and transport export in their owning class,
  preserving validation order, immutable buffer ownership, process reuse
  and numerical behavior.

- Bind current CelebA and Fashion-MNIST study helpers to their sibling source
  files. Reject helpers from another checkout and loaded helpers whose source
  has changed, with guidance to restart the interpreter. Preserve shared
  recovery ownership, lazy helper loading, numerical calculations and saved
  schemas; see [study helper imports](research/engineering/development-protocol.md#study-helper-imports-and-source-changes).

- Clear partial learned state after ordinary fit failures in `FeatureSPA`
  and `BinaryScreening`, including screening-statistics reuse. Preserve
  successful calculations and the original exception; see
  [failed fits](docs/api.md#failed-fits).

- Preserve native weighted-KNN decisions and custom head/pipeline prediction
  policies during generic evaluation. Share eligible preprocessing and score
  calculations, retaining native calls for uncertain weighted votes and
  explicit numerical error handlers. Document the
  [evaluation prediction contract](docs/api.md#prediction-policies-during-evaluation),
  including warnings from reused calculations.

- Correct prepared-QR reuse when qualified parent and worker native libraries
  are enumerated in different orders. Preserve all state and ownership checks;
  keep immutable factor buffers up to 1 MiB as bytes during transport and retain
  read-only mapping for larger buffers. Model persistence is unchanged. See
  [QR reuse](docs/api.md#reusing-prepared-qr-factors).
- Defer classifier initialization until first access so projection-only workers
  avoid unused classifier setup. Public imports return the same class; errors
  from classifier-only imports now arise on first access. Document this
  [import behavior](docs/api.md#package-imports) and when to keep the existing
  one-worker projection default. No solver or resource default changes.

- Reduce redundant scalar copying in exact long-double identifier conversion
  and report serialization. Select the ordinary or native key loop once while
  preserving precision, scalar-subclass behavior and saved representations.
  Benefits and costs depend on identifier mixtures and the complete workflow;
  see the [identifier contract](docs/api.md#identifier-validation-costs).

- Reduce repeated mean and normalization work in eligible C-order screening
  statistics, preserving screening rules, selected values, fitted diagnostics,
  and warning/error behavior. Unsupported contexts retain the existing path;
  no public option or dependency minimum changes. Benefits and costs depend on
  shape, layout and the complete workflow; see the
  [screening reuse decision](research/engineering/development-protocol.md#guarded-c-layout-screening-reuse).

- Reduce temporary allocation and reduction work in eligible logarithmic MU
  projection and recovery using an owned workspace. Preserve numerical order,
  warning/error behavior and scalar fallback; unsupported implementations keep
  the existing calculation. No option or default changes. Benefits and costs
  depend on the workload; see [MU reductions](docs/api.md#guarded-logarithmic-mu-reductions).

- Retry transient Windows replacement denials when saving shared study receipts
  and progress files. Preserve existing progress retry limits, file contents,
  and failure reporting.

- The private three-label study tooling added bounded retries for transient
  Windows file-replacement failures when saving receipts. It preserved receipt
  checksums and durable staging and continued to raise on persistent failures.

- Restore NMF projection timing in Fashion-MNIST pipeline profiles, including
  failed projection attempts, while preserving classifier projection behavior.

- Prevent concurrent projection diagnostic receipts from sharing a filename
  by creating each file atomically. Numerical calculations are unchanged.

- Reuse verified fixed-basis QR preparations across eligible SPA predictions
  and process workers on qualified MKL runtimes. Keep QR opt-in and the default
  `"auto"` unchanged; unsupported contexts retain ordinary execution. Factors
  live in a transient external weak cache, with unchanged model-owned state and
  no persisted preparation. Benefits, startup and small-workload costs remain
  workload-dependent; see [QR reuse](docs/api.md#reusing-prepared-qr-factors).

- Reduce repeated full-neighborhood work in eligible uniform-weight KNN
  calibration grids. Preserve native validation, predictions, tie rules and
  warning/error behavior; record every attempted shared query once. Grids
  without a successfully fitted full-size head avoid unused planning setup.
  No option or default changes. Gains and costs depend on the workload; see
  [full-training neighbor counts](docs/api.md#full-training-neighbor-counts).

- Add `calibration_knn_grid(..., screening_statistics_recovery="early")` to
  preserve eligible screening statistics before a fold receipt completes;
  the default remains `"off"`. Validate saved event consumers before extending
  partial checkpoints, retain immutable historical costs, and recompute
  unavailable learned payloads only when their metadata remains valid.
  Ordinary runs and metadata checks retain added costs; see the
  [recovery contract](docs/api.md#early-recovery-of-screening-statistics).

- Reduce repeated runtime-initialization and library-discovery work in the
  CelebA parameter study while retaining fresh recovery identity checks.
  Serialize disjoint same-process finalizations through reentrant ownership,
  keep completed-result reuse outside that ownership, and preserve retained
  controller discovery after registration changes. Numerical algorithms and
  the default recovery policy remain unchanged. Gains and costs depend on the
  workflow; see the
  [finalization decision](research/engineering/development-protocol.md#celeba-finalization-initialization-and-ownership).

- Reduce repeated sample/group identifier work during evaluation using owned
  native comparisons, proved exact mixed-format promotion and guarded small or
  uniform-group routes. Preserve identifier precision, original report scalars
  and validation/error behavior; no public option or solver change is added.
  Benefits and costs remain workload-dependent; see the
  [identifier evaluation decision](research/engineering/development-protocol.md#exact-identifier-evaluation-and-group-bookkeeping).

- Reduce screening work for eligible Fortran-order inputs using bounded
  statistics blocks and the existing float32 widening allocation. Preserve
  screening rules, selected values and fitted diagnostics; no public option is
  added. Gains and costs depend on shape and layout; see the
  [screening layout decision](research/engineering/development-protocol.md#screening-statistics-for-fortran-order-inputs).

- Reduce copying work for eligible experimental ANLS-BPP fitted/returned factors
  and final reconstruction-report workspaces. Preserve independent C-order
  factor arrays, solver arithmetic and stopping rules; other layouts retain
  their existing copies. No public option is added. Whole-workflow effects
  remain workload-dependent; see the
  [copying decision](research/engineering/development-protocol.md#experimental-anls-factor-and-report-copying).

- Reuse eligible completed H-solve residuals and gradients within experimental
  ANLS-BPP training. Preserve solver results, stopping and warning/error behavior;
  bypass reuse for rank-one inputs with at most 16,384 elements. No public option
  is added. Benefits and costs remain workload-dependent; see the
  [training-state reuse decision](research/engineering/development-protocol.md#experimental-anls-training-state-reuse).

- Reduce fingerprinting work in eligible rank-one experimental ANLS-BPP repeat
  detection using a CRC32 index with unchanged full-factor bit verification.
  Preserve stopping rules and retained arrays; no option is added. Whole-fit
  effects remain workload-dependent; see the
  [indexing decision](research/engineering/development-protocol.md#exact-rank-one-repeat-indexing).

- Reduce repeated work in eligible MU recovery by retaining completed row
  prefixes, reusing guarded setup within a call and using smaller logarithmic
  panels for C-contiguous right operands. Preserve ordered scalar recovery for
  the remaining rows and the existing warning/error contract. Public defaults
  are unchanged and no option is added. Gains and costs depend on the workload;
  see the [recovery decision](research/engineering/development-protocol.md#interrupted-mu-recovery-and-panel-refinement).

- Reduce Linux default-study CLI startup for eligible multiworker checkpoint
  runs using an empty-preload `forkserver`. New output directories retain
  `spawn`; original workers still validate every checkpoint. Imported defaults,
  calls requesting one worker and the parameter-study launcher are unchanged. No new
  public option is added. See the [startup policy](research/celeba-study.md#process-startup-for-current-runs).

- Reduce redundant implementation-source discovery in reusable search checks.
  Preserve fresh per-check source hashes, configuration validation and existing
  checkpoint guards; custom source layouts retain their original discovery path.
  See the [development decision](research/engineering/development-protocol.md#implementation-source-discovery-for-reusable-searches).

- Correct supporting study utilities to request balanced accuracy explicitly,
  capture projection diagnostics per call, and profile MU prediction without
  changing its dispatch. Close arrays opened by screening/worker utilities on
  success and failure while preserving caller-owned arrays and mapped views
  until their last use. Core estimator implementations and public defaults are
  unchanged.
- Update current-consumer test fixtures to use the installed package identity;
  retain historical qualification checks as explicitly marked, opt-in tests.
  Correct test import isolation, owned-process cleanup and portable fixture
  paths. See the [test scope](research/validation.md#current-regressions-and-archived-qualification)
  for the qualification boundaries and measured utility cleanup costs.

- Reduce repeated distance, boundary and vote work in compatible shared-KNN
  calibration grids. Preserve the native selected-k fallback for uncertain
  batches and the original calculation order under nondefault NumPy error
  policies. Uncomputed vote diagnostics are explicitly null. Complete-workflow
  timings remain mixed; see the [reuse guidance](docs/api.md#explicit-grids-with-shared-representations).

- Reduce completed CelebA resume startup on Linux when only one worker is
  effective. Reuse still validates checkpoint contents and source/runtime
  identity; incomplete or ineligible work uses the existing process route.
  Multiworker runs retain their process parallelism. See the
  [startup policy](research/celeba-study.md#process-startup-for-current-runs).
- Accelerate exact sample/group identifier checks and report serialization.
  Preserve extended precision, scalar-subclass behavior and saved representations;
  discover the native floating-point format only when needed. Small requests
  and wider-precision key conversion can retain overhead; see the
  [identifier contract](docs/api.md#identifier-validation-costs).

- Change `NMFClassifier.mu_projection` to `"auto"`: newly fitted MU models use
  per-observation initialization and stopping; SPA/CD resolve to no MU policy.
  Retain explicit `"batch"` for callers accepting request-composition sensitivity.
  Existing fitted policies remain unchanged until refit. The default SPA solver
  and MU/CD training-coordinate policy are unchanged.
- Accelerate rowwise MU with guarded ordinary-row and singleton execution,
  layout-safe logarithmic panels, and independent vector recovery with ordered
  serial replay on failure. Preserve output dtype and numerical diagnostics;
  document small-request and failure-path costs, without promising bitwise
  batch invariance or higher accuracy. See [MU projection policies](docs/api.md#prediction-batches).

- The private dataset and CelebA study helpers began requesting balanced
  accuracy explicitly for initial calibration and refinement. They sorted
  threadpool records in new protocols and retained exact source/runtime checks.
  The public calibration functions default to accuracy. See the
  [selection objective](docs/api.md#selection-objective-and-report-fields).
- The private three-label reporter began validating declarations and using
  explicit amended schedules for scope and repeat counts. It marked reports
  with reconstructed scope as provisional, withheld affirmative planned-study
  inference, preserved saved metadata and recorded how scope was determined.
  See the [reporting contract](research/three-label-refinement-reuse.md#declared-reporting-scope).

- Remove the combined four-solver runner's environment-directory-name restriction
  while preserving source, executable and runtime identity requirements for
  resume.
- The private three-label and shared-screening launch guides now identify the
  frozen source and runtime as the scope of their instructions. For current
  subject-separated fitting and evaluation, see the [grouped tuning example](examples/grouped_tuning.py)
  and [public API](docs/api.md).

- Publish four-solver orchestration JSON through private temporary files and
  bounded retries when replacement is denied. Preserve the previous complete
  file on publication denial, retain interrupted evidence, and keep exact-source
  resume requirements. Document retry costs, reader availability and durability
  limits in the [status-file publication guide](research/nmf-solver-comparison.md#status-file-publication-for-new-runs).

- Retire the legacy schema-1 four-solver numerical-repair migration command.
  Preserve historical source and receipts, read-only provenance checks, and
  ordinary study resume with identical data, settings, source and runtime.
  See the [four-solver workflow](research/nmf-solver-comparison.md).
- The private three-label refinement tool began verifying the original ledger
  before activating reused artifacts. It rejected a missing or changed recorded
  ledger, or a newly appearing unrecorded ledger, before writing activation
  outputs. It preserved legitimate no-ledger searches, historical charges and
  failed-operation evidence. See the
  [refinement reuse contract](research/three-label-refinement-reuse.md).

- Reject inconsistent current shared-KNN CV receipts in the CelebA and
  four-solver audit tools. Check schema types, qualification/refit flags and
  agreement between generic and balanced-accuracy scores, retaining legitimate
  failed/nonconverged records and historical read-only checks. See
  [report fields](docs/api.md#selection-objective-and-report-fields).

- Require NMF constructor and fitted prediction-policy fields where they are
  used, instead of supplying defaults for missing attributes. Apply the same
  fitted-policy requirement in shared NMF KNN calibration. Preserve explicit
  `None` and explicit batch settings, fitted-versus-pending settings, current model
  persistence and optional diagnostic metadata. See
  [saved decisions](docs/api.md#saved-decisions).

- Require the four projection execution attributes in `NMFClassifier` and
  `FeatureSPA` instead of supplying legacy values when fields are missing.
  Preserve constructor defaults, explicit SciPy selection, numerical fallbacks
  and current model persistence. See the
  [projection controls](docs/api.md#spa-projection-execution).

- Remove automatic legacy-state field filling when `NMFClassifier` and
  `FeatureSPA` models are loaded. Preserve current-format pickle/joblib
  round trips, copying, cloning and refitting. Cross-release artifacts are
  unsupported; successful loading does not guarantee they remain usable.
  See the [model-persistence contract](docs/api.md#model-persistence).

- Put release building, wheel checking and environment reporting behind explicit
  `main()` entry points, so importing the three utilities does not execute them.
- Let `compare_classifiers.py --threads` accept positive native C-int counts above
  eight. Keep the default of one and reject invalid counts before data or output
  work.

- Require the CelebA parameter study's declared chunk-report inventory and one
  finalization owner. Add `--final-fit-recovery all` for completed fits and
  terminal outcomes from a trusted local study. Preserve complete native state
  without refitting, using a public verified-cache buffer for eligible raw
  KNN and complete joblib state for other layouts. Restore the raw matrix as
  an owned read-only snapshot, count copying inside model loading, and reject
  incompatible committed references.
  Keep recovery `off` by default to avoid its verification and storage costs.
  Document ordinary-run overhead, measured restore costs, prediction-time
  increases and uncertainty; use the option when preserving costly completed
  fits is worthwhile.
  Preserve completed-result precedence, original fit accounting and interrupted
  evidence, with strict errors for incompatible committed recovery state.
  Existing runs are not migrated. See the [restart contract](docs/celeba-parameter-study-recovery.md).

- Apply the grouped-tuning example's budget of one native thread to its selected
  model's final fit, matching calibration and evaluation. Restore the caller's
  previous thread limits when final fitting returns or raises an error.
- Prepare CelebA default-study caches privately and verify each cache before
  publication. Prevent competing writers and recover verified completed work
  after interruption, including a completed largest training array. Add
  `--recover-incomplete` to preserve and rebuild legacy final directories with
  missing or malformed manifests; keep this option off by default and retain
  hard errors for committed integrity failures. Compatible completed caches
  keep their existing arrays and manifests. See the
  [restart policy](research/celeba-default-results.md#preparing-and-restarting-caches).
- Skip shared-grid screening, representation fitting and validation projection
  when every requested neighbor count exceeds a fold's training size. Record
  the neighbor-feasibility failure and zero skipped work, retaining all declared
  candidates, feasible-fold diagnostics and checkpoint accounting. This early
  failure takes precedence over errors or warnings from unexecuted fitting.
- Reject class labels ending in NUL before screening, fitting, scoring,
  evaluation and checkpoint reuse can silently misinterpret them. Preserve
  ordinary and embedded-NUL labels, validate original sequences before their
  information is lost, and document safe encoding and prior-conversion limits.
  Existing fitted models retaining unsupported labels require refitting.
- Add opt-in fold-first execution to shared KNN grids for eligible restartable
  multi-representation studies. Preserve representation-first execution by
  default, record requested/resolved order and fallback reasons, and bind the
  choice to checkpoint identity. Keep canonical final reports and committed-work
  accounting without adding persistent screening state.
- Return the existing closed-form coordinates directly for rank-one MU
  logarithmic recovery with `tol=0`. Skip unused setup and iterations, including
  their incidental underflow warnings/errors, while retaining output-range
  checks and the existing behavior of other projection paths.
- Describe the current AOCL workaround's product routing and scoped storage
  reuse separately from its original validation evidence. Identify the retained
  local scripts and study inputs needed by historical reproduction commands.
- Validate four-solver reporting margins, numerical slack and derived regret
  calculations before ranking. Reject unsupported zero/invalid margins and
  nonfinite calculations with clear errors. Resolve explicit sensitivity margins
  independently of the primary limits, preserving the frozen positive-margin
  protocols and their ordinary decisions.
- Keep experimental ANLS-BPP transforms from changing fitted state. Provide
  caller-owned query diagnostics and use them in experimental study reporting,
  preventing stale failure records and cross-caller diagnostic attribution.
  Preserve solver behavior, warnings, returned coordinates and historical reports;
  ignore legacy model-side query fields when qualifying current study calls.
- Normalize Python/NumPy integer thread counts consistently across calibration,
  evaluation and comparison helpers, rejecting Boolean/temporal values and counts
  outside the native integer range before runtime or file activity. Accept NumPy
  Boolean refit flags and validate them before generating folds. Validate shared/
  rank fixed seeds before side effects and reject temporal seed values. Preserve
  and document general calibration's existing random-state compatibility.
- Prevent competing calibration calls from overwriting checkpoint progress by
  holding per-file ownership through the full call, including refit and fallback.
  Protect manifest creation/verification and isolate atomic JSON writes with
  exclusive temporary files. Competing checkpoint writers fail promptly;
  independent destinations remain independent. Retain source compatibility
  checks and persistent lock markers.
- Use absolute pooled-t screening by default in both screening APIs, and ordinary
  accuracy by default in calibration. Balanced accuracy remains explicit. Explain
  inactive screening controls and omit them from refinement recommendations.
- Apply the same fixed-basis NNLS map in SPA training and prediction, including
  standalone `FeatureSPA.fit_transform`. Reuse already computed training
  projections in the standard SPA classifier's `fit_transform`.
- Match native KNN decisions at weighted rounding ties and fall back to public
  neighbor prediction when shared-distance qualification is unsafe.
- Clone estimator-valued search parameters for every fit, retain live candidate
  objects during rank expansion, and bind reusable computations to typed
  configurations and implementation sources. Unsupported opaque or custom-cloning
  states fail explicitly. Old checkpoints remain historical evidence.
- Adapt maintained study runners and readers to the new scoring and identity
  contracts, retaining explicitly declared historical objectives. Relocation of
  identical implementation files is allowed only for read-only receipt audits;
  checkpoint-resume identity remains exact.
- Update the theory guide to the final dissertation and document training-only
  transformations, training-sample reuse, and the limits of the theoretical claims.

## 0.4.3 — 2026-11-02

See the [release notes](docs/releases/release-0.4.3.md) for compatibility and validation details.

- Consistently reject Boolean, complex and temporal sample/group identifiers
  across scalar and array representations before fitting or prediction.
  Unsupported identifier objects raise `ValueError`. Python/NumPy integer,
  finite floating-point and nonblank string identities are preserved; large
  Python integers no longer fail a NumPy finiteness check. Document the
  identifier policy.
- Use exact internal numeric keys for identifier uniqueness, overlap checks,
  subject counts and grouped CV. Mixed NumPy scalars and Python integers
  no longer miss equal IDs through inconsistent hashes or merge distinct
  groups through rounded comparisons. Original IDs and report encodings
  remain unchanged.
- Fix recursive serialization of NumPy extended-precision scalars during report
  construction and checkpoint writing. Tagged JSON preserves finite long-double
  values exactly, including adjacent values, extreme magnitudes and signed zero;
  extended complex report values also serialize without recursion. Ordinary
  scalar encodings and identifier validation rules are unchanged.
- Initialize the numerical-library inventory before freezing general
  calibration checkpoint identities, matching shared-grid calibration.
  Lazy BLAS/OpenMP initialization no longer makes an otherwise identical
  resume incompatible; actual source/runtime changes still reject
  reuse. This also applies to comparison identities; initialization occurs
  before their calibration fit/tuning timers.

- Expand padding-workspace ownership, reuse and failure-recovery tests.
  Keep maintained AOCL operand tests focused on behavior without pinning
  one historical implementation hash. Clarify the historical benchmark
  wrappers' environment restrictions and the scope of portable runners.

## 0.4.2 — 2026-11-02

See the [release notes](docs/releases/release-0.4.2.md) for compatibility and validation details.

- Reject mismatched numeric/string identifier types between training and
  evaluation sample IDs or subject IDs before prediction, so overlap checks
  cannot silently miss differently represented identifiers. Integer and
  floating-point identifiers remain compatible.
- Include the fitted decision threshold, positive label, positive-class index
  and MU projection policy in evaluation diagnostics when available. Reports
  use fitted choices rather than later constructor-parameter changes.
- Correct tuning-refinement reports to exclude Python and NumPy booleans from
  numeric ranges and record a declared `None` alternative with `includes_none`.
- Correct the CelebA stage profiler to expect training reprojection for SPA
  with `training_coordinates="auto"`, including when that stage was not reached.
- Extend the selected backend's matrix-product policy to explicit products in
  the experimental ANLS-BPP solver and its diagnostics. AOCL uses protected
  products; MKL retains direct multiplication. This does not repair or replace
  installed native libraries.
- Reduce redundant AOCL operand copying, use protected column-core/fringe
  products for eligible operands, and reuse scoped native output workspaces.
  Retain the full reduction dimension, protected outer dimensions and required
  output ownership. Experimental ANLS fitting also reuses its fixed training
  transpose and prepared immutable right-hand operand.
- Reuse the existing cross product in admitted nonnegative batched-NNLS
  qualification, and reuse owned residual and roundoff workspaces in qualified
  paths. Original-design numerical checks and SciPy fallback remain in place.
- Disclose changed AOCL overflow behavior in experimental NNLS: rejected
  overflowing products can produce different warning counts and, with NumPy's
  `over="raise"`, a `FloatingPointError` instead of the later `ValueError`.
  Overflow is not accepted as a successful solve.
- Extend blocked reconstruction-error reporting to the qualified mixed Windows
  AOCL 5.3/MKL configuration with Zen3 dispatch, one native thread and eligible
  aligned dimensions. This changes report computation, not fitting or stopping.
- Stop experimental rank-one ANLS-BPP sweeps when an accepted factor pair repeats
  exactly and `tol > 0`. The fit remains unconverged, emits `ConvergenceWarning`,
  and records `convergence_reason_="repeated_iterate"` and scalar `cycle_event_`
  metadata. The original projected-gradient criterion, `tol=0` behavior and
  higher-rank stopping rules are unchanged. See the
  [repeat policy and measured costs](research/nmf-solver-comparison.md#experimental-anls-stopping-and-repeated-iterates).
- Reduce redundant finite checks and combine protected reconstruction with
  residual subtraction in the experimental projected-gradient diagnostic,
  preserving its nonfinite checks and the solver's stopping calculation. See
  the [diagnostic measurements](research/nmf-solver-comparison.md#experimental-diagnostic-cost--november-2-2026).
- Add linear-SVM controls to the simulation and CelebA example CLIs, with
  per-model grid overrides and settings recorded for resume. SVM decision
  margins remain distinct from probabilities.
- Ignore genuinely empty CSV data records in CelebA attribute files while
  retaining validation of whitespace-only records, explicit empty fields and
  quoted multiline records.
- Expand the [API guide](docs/api.md) and docstrings with defaults, reasons to
  choose each opt-in, tradeoffs, refit requirements and separate concurrency
  controls. Add this changelog, a README link and source-distribution inclusion.

The AOCL workaround remains limited to covered products; native operations
inside other libraries, including MU, are not comprehensively protected.
Performance evidence is workload- and environment-specific, with measured
costs as well as gains; these changes do not establish a universal speedup.
The default solver, screening and classifier remain SPA, absolute screening
and KNN. Experimental ANLS-BPP remains outside the public solver choices.

## 0.4.1 — 2026-10-29

- Add a temporary AOCL-specific workaround for a reproduced native
  matrix-multiplication crash in explicit SPA NNLS products. Pad outer
  dimensions while preserving the reduction dimension, numerical qualification
  and SciPy fallback; MKL retains direct multiplication. The workaround does
  not repair the installed AOCL library or cover every internal native operation.
- Clarify training-only tuning and current-package comparison guidance without
  reinterpreting frozen historical studies.

See the [release notes](docs/releases/release-0.4.1.md) and
[workaround retirement policy](research/engineering/aocl-nnls-workaround.md#retirement-policy).

## 0.4.0 — 2026-10-29

- Add explicit `mu_projection="rowwise"` for per-observation MU initialization
  and stopping; `"batch"` remains the default and the compatibility choice for older serialized
  models. Record the resolved policy in `mu_projection_`. Apply the same policy
  to training reprojection with `training_coordinates="transform"`.
- Add the standard scikit-learn transformer interface and `fit_transform` to
  `NMFClassifier`.
- Fix mixed-dtype CD/MU prediction and add guarded float64 MU range recovery.
- Move prediction diagnostics into per-call evaluation results. Prediction no
  longer updates estimator `last_transform_*` attributes; callers that inspect
  those attributes must use the evaluation report instead.

See the [release notes and migration guidance](docs/releases/release-0.4.0.md).

## 0.3.3 — 2026-10-26

- Add guarded batched SPA basis fitting and optional `projection_solver="qr"`,
  with original-design qualification and reference fallback.
- Handle exact-zero MU queries and improve float32 and logarithmic MU projection
  recovery for qualified numerical cases.
- Correct resumable-study fingerprints when native libraries load lazily.
- Expand class-support and timing reports; require pytest 9 or later for the
  source test launcher. Classifier choices and defaults remain unchanged.

See the [release notes](docs/releases/release-0.3.3.md).

## 0.3.2 — 2026-10-20

- Simplify source-distribution inclusion to directory patterns and remove the
  additional archive-rebuild and unlisted-file checks introduced in 0.3.1.
- Clarify research documentation. Numerical behavior, public APIs, defaults
  and dependency requirements are unchanged.

See the [release notes](docs/releases/release-0.3.2.md).

## 0.3.1 — 2026-10-20

- Remove the portable PC-throughput benchmark and its dedicated tests from
  public source and source distributions; installed wheels never included it.
- Add an explicit source-file manifest and distribution checks, and clean up
  documentation. Numerical behavior and public APIs are unchanged. The
  additional packaging checks are subsequently simplified in 0.3.2.

See the [release notes](docs/releases/release-0.3.1.md).

## 0.3.0 — 2026-10-20

- Make `training_coordinates="auto"` the default. SPA classification now uses
  fixed-basis training reprojection, matching the prediction coordinate map.
  Explicit `"fit_transform"` retains the historical convention; retraining with
  the new default can change predictions.
- Raise the minimum Python version from 3.10 to 3.11.
- Add optional SD-scaled KNN coordinates, a linear-SVM classifier head and a
  shared prediction/decision-margin method.
- Improve screening stability at large offsets, add reversible NNLS range
  scaling and expand factor-recovery reporting.
- Reuse neighbors across KNN-grid candidates and add bounded reconstruction-error
  computation for qualified reporting workloads.

See the [release notes and migration guidance](docs/releases/release-0.3.0.md).

## 0.2.0 — 2026-10-09

- Add guarded batched SPA projection, reusable projection processes and native
  thread controls. Explicit `projection_solver="scipy"` selects historical
  rowwise projection; older serialized models retain that behavior.
- Add fitted probability thresholds and positive labels, plus
  `predict_with_probabilities` to share projection work.
- Release SPA anchor workspaces earlier and make `joblib>=1.3` a direct dependency.

See the [release notes](docs/releases/release-0.2.0.md).

## 0.1.0 — 2026-10-07

- Publish the first formal release of the 0.1.0a2 implementation.
- Update citation, README and version metadata; numerical behavior is unchanged
  from 0.1.0a2.

See the [GitHub release](https://github.com/cheng338/supervised-nmf/releases/tag/v0.1.0).

## 0.1.0a2 — 2026-10-06

- Publish the early prerelease of the supervised-NMF package, including
  `NMFClassifier`, `BinaryScreening` and `FeatureSPA`, SPA/MU/CD factorization,
  and KNN or logistic-regression classification.
- Add subject-aware/custom folds, checkpoint-bound sample identities, bounded
  rank exploration, reused fold-local screening statistics, imbalance summaries
  and numerical-stage diagnostics.
- Improve SPA anchor updates through BLAS and prepare NNLS layouts once per
  transform. Retain SPA, absolute screening and KNN defaults with the historical
  `training_coordinates="fit_transform"` convention.

See the [GitHub prerelease](https://github.com/cheng338/supervised-nmf/releases/tag/v0.1.0a2)
and [tuning improvements](research/engineering/tuning-improvements.md).
