# Overview

`supervised-nmf` implements supervised nonnegative matrix factorization for
binary classification of dense, nonnegative data. It is based on Chang
Cheng’s original research scripts accompanying his dissertation.

- **Supervised NMF classification** (`NMFClassifier`) screens features using
  the training labels, fits a nonnegative representation, and classifies new
  observations in those coordinates using k-nearest neighbors (KNN), logistic
  regression or a linear support vector machine (SVM). The estimator follows
  scikit-learn’s `fit`, `transform` and `predict` interface.
- **Feature screening** (`BinaryScreening`) selects columns by an absolute
  pooled-t cutoff or a retained percentile. It can be used independently in a
  scikit-learn pipeline.
- **Feature-anchor factorization** (`FeatureSPA`) selects anchor features and
  encodes observations by nonnegative least squares against the fitted basis.
- **Baseline comparisons** evaluate screened PCA, screening alone, raw features
  and unscreened coordinate-descent NMF with the selected classifier.

The supervised NMF method is described in Chapter 7 of:

> Cheng, Chang (2026). *Ensemble Kernel Distance-Weighted Discrimination and
> Supervised Nonnegative Matrix Factorization for Classification*. Doctoral
> dissertation, Purdue University Graduate School.
> [DOI 10.25394/PGS.34548831.v1](https://doi.org/10.25394/PGS.34548831.v1)

See [CITATION.cff](CITATION.cff) for the software citation and
[source provenance](provenance/README.md) for the original scripts.

Copyright 2026 Chang Cheng. **All Rights Reserved.** A distribution license for
the original work has yet to be selected. See [LICENSE](LICENSE) and the
[third-party notices](THIRD_PARTY_NOTICES).

# Installation

Use Python 3.11 or later. To install **0.7.0** from source, run this command
in the checkout or unpacked source distribution you want to use.
Both include the examples, tests and study scripts. Use the [API reference](docs/api.md)
bundled with that source.

```sh
python -m pip install .
```

Use `python -m pip install ".[examples]"` from the source directory for image
examples. The `study` extra also installs Matplotlib.

To install the 0.7.0 wheel, run this command in the directory containing
the downloaded file. Published releases are listed on the
[releases page](https://github.com/cheng338/supervised-nmf/releases).

```sh
python -m pip install ./supervised_nmf-0.7.0-py3-none-any.whl
```

# Quick start

Each row is an observation and each column a feature. Supply a finite,
nonnegative matrix and two classes of training labels. This example generates
its data locally, holds out a stratified test set, and predicts five labels.

```python
from sklearn.model_selection import train_test_split

from supervised_nmf import NMFClassifier
from supervised_nmf.datasets import make_original_simulation

data = make_original_simulation(n_samples=200, n_features=100, signal_ratio=0.1)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42
)

model = NMFClassifier(random_state=42).fit(X_train, y_train)
print(model.predict(X_test[:5]))
```

**KNN migration in 0.7.0.** The example above uses stock KNN.
Omitting `knn_policy` or passing `None` keeps stock voting and issues one
`FutureWarning` per public KNN fit or package search. Rounding can select
the wrong class even within the stock 256-fold scale safeguard. Checked
voting is the proposed future default for supported direct KNN fits.
No switch date has been set. The policy option and safeguard postdate 0.6.8.

- Choose `NMFClassifier(knn_policy="checked", random_state=42)` for
  [checked KNN](docs/api.md#checked-knn). Call the outer estimator to
  verify neighbors and votes after any scaling. Calling `classifier_`
  directly bypasses the checks. Training order breaks equal-distance ties.
  A strict weighted winner can have a rounded probability of 0.5, so an
  explicit threshold of 0.5 can change the label. Voting uses one worker
  and can be slower, especially for repeated distance-weighted predictions.
  SPA projection can still run in parallel.
- Choose `knn_policy="stock"` for legacy voting, callable weights,
  parallel or inherited neighbor queries, or wrapped NMF KNN in package
  calibration. Callable weights bypass the extreme-query safeguard.
- Choose `knn_policy="auto"` to use checked KNN in a search that also
  considers logistic regression or linear SVM. Those heads stay unchanged.

Each explicit choice avoids the migration warning. Use the same policy for
tuning and the final fit. When switching policies, [recalibrate and
refit](docs/api.md#model-persistence) with fresh checkpoints. Keep the
original software for reproducing old runs. See the [migration and rollback
notes](docs/releases/release-0.7.0.md).

[Compare this untuned fit with screened KNN](#compare-with-screened-knn)
on the same split.

To inspect the fit, use `model.selected_features_` for the retained feature
indices, `model.components_` for the basis in the original feature space, and
`model.transform(X_test)` for the test observations’ coordinates.
`model.predict_proba(X_test)` returns probabilities in `model.classes_` order
for KNN and logistic regression. For the linear SVM, use
`model.decision_function(X_test)` for decision margins.
See the [classifier reference](docs/api.md#classifier) for fitted attributes
and [fit diagnostics](docs/api.md#fit-diagnostics) for convergence and warnings.
If several application threads call the model, see
[coordinating independent requests](docs/api.md#coordinating-independent-requests) for the shared-lock example.

## Training-only tuning

The defaults use an absolute pooled-t cutoff of 2.0, two components and five
neighbors. Tune all three on the training set for a new dataset. Each
cross-validation fold must learn its own feature mask, basis and classifier.
If several rows belong to one subject, keep that subject together when
reserving the test set and pass the training subject IDs through `groups` for
cross-validation.
For `GridSearchCV` or `cross_val_score`, see the
[serial and process-based CV examples](docs/api.md#cross-validation-with-scikit-learn).

Using the training split above, this example searches a small grid without
writing checkpoints. By default, `calibration_search` ranks candidates by mean fold accuracy. Set
`scoring="balanced_accuracy"` to give each class equal weight in the score.
Keep `y_train` fixed throughout the search so every candidate is scored
against the same labels in each validation fold.

```python
from supervised_nmf.evaluation import calibration_search

result = calibration_search(
    NMFClassifier(random_state=42, projection_workers=1),
    {
        "score_threshold": [0.0, 2.0],
        "n_components": [2, 4],
        "n_neighbors": [3, 5, 9],
    },
    X_train, y_train, cv=5, seed=42, threads=1, refit=False,
)
params = result.report["selected_parameters"]
if params is None:
    raise RuntimeError("No candidate qualified in every training fold.")
print(params)
```

For a larger, resumable CV search across several neighbor counts, the
[shared KNN example](examples/shared_knn_tuning.py) fits each SPA rank once per
fold and scores all four neighbor counts on those coordinates. It uses one
projection worker and a fixed seed. Rerun it with the same checkpoint directory
to reuse the completed folds. Use a fresh directory when changing the data or grid.

With `refit=False`, the result above contains the CV report only. Review warnings,
failures and winners at the edge of the grid before settling on the settings.
Then fit the chosen model on all training observations and check its convergence.
For SPA with a linear SVM and `refit=True`, [check the refit on training
data](docs/spa-refit.md) before opening the reserved test set. A fresh fit can
choose different anchors even when every fold scored well.
Evaluate the frozen procedure on the reserved test set. Compare with screening alone, PCA
or raw features using the same splits to see what factorization contributes.
The [calibration guide](docs/api.md#calibration-and-reporting) covers automatic
refitting, fallback models and checkpoint reuse. The
[grouped example](examples/grouped_tuning.py) works through subject-separated
tuning and final evaluation.

## Compare with screened KNN

The `model` from the quick start runs KNN on two SPA coordinates. The
baseline below uses scikit-learn's native KNN on the screened features
regardless of `knn_policy`. Both use an absolute pooled-t cutoff of 2.0
and five neighbors.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from supervised_nmf import BinaryScreening

screened_knn = make_pipeline(
    BinaryScreening(score_threshold=2.0),
    KNeighborsClassifier(n_neighbors=5),
)
screened_knn.fit(X_train, y_train)
print(f"SPA + KNN accuracy: {model.score(X_test, y_test):.0%}")
print(f"Screening + KNN accuracy: {screened_knn.score(X_test, y_test):.0%}")
```

These accuracies describe this simulated split. For a new dataset, tune each
model on the same training folds before scoring either on the reserved test set.

# Solvers and classifiers

| Solver | How it represents an observation |
| --- | --- |
| `"spa"` (default) | Selects anchor features and uses nonnegative least squares to encode training and new observations against the fitted basis. |
| `"mu"` | Fits NMF by multiplicative updates. By default, it projects each new observation with its own initialization and stopping decision. |
| `"cd"` | Fits NMF by coordinate descent. Like MU, it uses the coordinates from the joint fit for training by default. |

Since 0.6.7, CD and MU divide the screened features by a single mean learned
from the training rows and reuse that mean for prediction. If you switch an
existing analysis to this default, recalibrate its settings on the training
data. Set `nmf_input_scaling="raw"` to fit in the units used by 0.6.6.
SPA uses raw inputs. See [CD and MU input units](docs/api.md#cd-and-mu-input-units).

The default classifier is KNN with uniform votes and unscaled coordinates.
Choose `classifier="logistic"` for logistic regression with training-fitted
standardization, or `classifier="linear_svm"` for a linear SVM on unscaled
coordinates. Tune the neighbor count or regularization strength alongside the
rank and screening settings. The [classifier options](docs/api.md#classifier)
explain percentile screening, KNN scaling, decision thresholds and other
controls. See [training coordinates](docs/api.md#training-coordinates) and
[prediction batches](docs/api.md#prediction-batches) when choosing a projection
policy for repeated or batched predictions.

## Linear SVM fits

New linear SVMs start with scikit-learn's `LinearSVC`. The default
`svm_policy="recover"` keeps a satisfactory fit and can correct a flagged
fit after verifying improvement on the same training objective. Coefficients,
margins and labels can change. Set `svm_policy="direct"` to keep the native
coefficients. Both policies check the fit and can change which candidate
wins. A native convergence warning rules out both correction and selection.

Keep feature units consistent from training through prediction. Use
`calibration_search` to tune `svm_C` on training folds. Repeat the search
if you change units or policy. Check `model.svm_diagnostics_` after fitting and
`result.report["is_fallback"]` after automatic refitting. See
[linear SVM qualification](docs/api.md#linear-svm-qualification) for costs
and limits and [model persistence](docs/api.md#model-persistence) for
refitting older models. The [SPA units examples](docs/api.md#choosing-units-for-spa)
show how to convert measurements or learn a common scale within each fold.

# Examples and further reading

From a source checkout or unpacked source archive, run the classification,
shared KNN tuning or grouped tuning example. In 0.7.0, add
`--knn-policy checked` to opt in or `--knn-policy stock` to retain stock
voting without the warning. Use fresh output paths when changing policies.

```sh
python examples/quickstart.py
python examples/shared_knn_tuning.py --checkpoint-dir runs/shared-knn-example
python examples/grouped_tuning.py --output runs/grouped-example
```

- [Documentation index](docs/README.md) and [API reference](docs/api.md) — guides by task and detailed estimator settings.
- [Methodology](docs/methodology.md) and [theory](docs/theory-implementation.md) — how screening and factorization work, and the assumptions behind factor recovery.
- [Validation studies](research/README.md) — comparisons with simpler baselines, including the solver settings and data splits used in each study. Accuracy from an earlier study applies to its recorded configuration.
- [Runtime compatibility](docs/compatibility.md) and [model persistence](docs/api.md#model-persistence) — numerical backends and loading fitted models.
- [Resume a calibration search](docs/api.md#resuming-a-calibration-search) or [recover a CelebA parameter study](docs/celeba-parameter-study-recovery.md). For the CelebA example’s optional final-fit recovery, load only model files from your own trusted local run.

# Tests and local builds

From the source directory, install the study and test extras and run the
project’s test launcher.

```sh
python -m pip install -e ".[study,test]"
python scripts/check.py
```

On Linux, the launcher sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to `1` before pytest starts. Set the same variables
before starting Python when running checkpoint-reuse tests directly or in an
IDE. To check the installed package on synthetic data, run
`python -I scripts/verify_snmf_environment.py --output environment-check.json`
from the source directory, using a new output filename. The console summary
and saved receipt report `estimator_checks_passed` for the tested solver and
classifier combinations and `pip_check_passed` for the whole environment.
The command exits successfully only when both pass. If the estimator checks
pass and `pip_check_passed` is false, read `pip_check` (stdout) and `pip_check_stderr`
for the cause. A conflict between unrelated installed packages can fail this check.

To build and inspect both distributions, start with a clean checkout of the
public release and install its build tools in the active environment.

```sh
python -m pip install "setuptools>=77" wheel
python scripts/build_release.py
python -I scripts/check_wheel.py
```

# Changelog

The [0.7.0 release notes](docs/releases/release-0.7.0.md) explain the KNN
warning, numerical corrections and when to recalibrate or refit.
See the [changelog](CHANGELOG.md) for details and earlier versions.
