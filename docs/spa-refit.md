# Check an SPA refit with a linear SVM

A candidate can win every validation fold and still perform poorly after
refitting. Each fold learns its own screening mask, SPA basis and classifier.
With `refit=True`, [calibration](api.md#reading-a-completed-calibration-result)
learns all three again on the full training set. A successful refit means
the fit passed its checks. Its accuracy can differ from the fold mean.

## Compare the scores before opening the test set

Run this check immediately after `calibration_search` with a direct, unmodified
`NMFClassifier(solver="spa", classifier="linear_svm")`. Pass the original
one-dimensional training labels in **exactly the fitted row order**. A length
check cannot detect a permutation. No test rows or test labels are needed.

```python
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.svm import LinearSVC
from supervised_nmf import FeatureSPA, NMFClassifier


def check_spa_refit(result, y_train):
    report, model = result.report, result.estimator
    index = report["selected_candidate_index"]
    mean = report["selected_mean_score"]
    if report["is_fallback"] or index is None or mean is None:
        raise ValueError("No qualified selection. Inspect the calibration report.")
    if model is None:
        raise ValueError("No fitted model. Run calibration with refit=True.")
    if (type(model) is not NMFClassifier
            or type(model.decomposition_) is not FeatureSPA
            or type(model.classifier_) is not LinearSVC
            or model.training_coordinates_mode_ != "transform"):
        raise TypeError("This check requires a direct SPA model with a linear SVM.")

    y = np.asarray(y_train)
    if y.shape != (len(model.training_coordinates_),):
        raise ValueError("Supply one label per training row in fitted order.")
    metric = {"accuracy": accuracy_score,
              "balanced_accuracy": balanced_accuracy_score}[report["scoring"]]
    labels = model.classifier_.predict(model.training_coordinates_)
    training = metric(y, labels)
    folds = report["candidates"][index]["folds"]
    anchors = model.selected_features_[model.decomposition_.anchor_indices_]

    print("Metric", report["scoring"])
    print("Fold scores", [fold["score"] for fold in folds])
    print(f"CV mean {mean:.2%}   Refit training score {training:.2%}")
    print(f"CV minus training {100 * (mean - training):+.2f} percentage points")
    print("Features per fold", [f["diagnostics"]["n_selected_features"] for f in folds])
    print("Features on refit", model.n_features_selected_)
    print("Refit anchor columns", anchors.tolist())
```

The training score is **resubstitution**. It measures how the fitted SVM
classifies the same projected rows it learned from. The check uses the
selected scoring metric and avoids a second projection. It does not exercise
prediction on new inputs. A high training score can hide overfitting.

The fold widths count screened features. The refit anchor IDs are zero-based
positions in the original input, in pivot order. The report does not store
fold anchor IDs. To inspect those, fit the selected settings on each original
training fold and apply the same index mapping to each fitted model.

## Reproduce a large gap

Run the next block after defining the function above. This deliberately
chosen simulation creates a 150,000 × 200 matrix, uses 90,000 rows for the
search and leaves the remaining rows unused. It illustrates a failure mode
without estimating how often it occurs.

```python
from sklearn.model_selection import train_test_split
from supervised_nmf.datasets import make_original_simulation
from supervised_nmf.evaluation import calibration_search

data = make_original_simulation(
    n_samples=150_000, n_features=200, signal_ratio=0.1, random_state=2026
)
train, _ = train_test_split(np.arange(len(data.target)), train_size=90_000,
                            random_state=83)
X_train, y_train = data.data[train], data.target[train]
result = calibration_search(
    NMFClassifier(solver="spa", classifier="linear_svm", random_state=42),
    {"n_components": [5, 10, 15, 20]},
    X_train, y_train, cv=3, seed=224, scoring="accuracy", threads=1, refit=True,
)
check_spa_refit(result, y_train)
```

On the tested checkout, ranks 15 and 20 tied at 100% and the earlier grid
entry won. The rank-15 training score after refitting was **58.48%**, a gap
of **41.52 percentage points**. The three folds retained 29, 31 and 34
features. The full fit retained 36. All 20 informative columns survived
screening every time, yet the folds chose 6, 4 and 1 informative anchors
and the full fit chose none. SPA chooses anchors by
[geometry](theory-implementation.md#spa-anchor-selection-and-screening-false-positives).
Other retained columns still contribute to the projection.

For a successful comparison, change the simulation and split seeds to 42
and the calibration seed to 0. In that run both scores were 100%. Exact
results can vary across numerical environments.

## Investigate a large gap

Pause before evaluating on reserved data. Review the fold scores, screening
widths, anchor choices and convergence records. Repeat the complete search
and refit on training-only splits, varying rank and screening cutoff together.
Compare against a classifier on the screened inputs alone. Neither a larger
rank nor a particular level of anchor overlap guarantees a better refit.

Keep training scores out of candidate ranking. Decide on the procedure using
training data, freeze it, then evaluate once on untouched data. For an
independent estimate during development, use outer folds that repeat the
entire search and refit inside each training partition.
