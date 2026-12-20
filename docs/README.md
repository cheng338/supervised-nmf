# Documentation

## Using supervised-nmf

- [Install the package](../README.md#installation) and [fit your first classifier](../README.md#quick-start).
- [Choose a solver and classifier](../README.md#solvers-and-classifiers) or look up [estimator settings](api.md#classifier).
- [Choose input units for CD or MU](api.md#cd-and-mu-input-units) and [review the changes introduced in 0.6.8](releases/release-0.6.8.md).
- [Coordinate prediction across threads](api.md#concurrent-prediction) or [run cross-validation in separate processes](api.md#cross-validation-with-scikit-learn).
- [Tune on training data](api.md#calibration-and-reporting), [resume a calibration search](api.md#resuming-a-calibration-search) and [interpret evaluation results](api.md#evaluation-outputs).
- [Check an SPA refit with a linear SVM](spa-refit.md) before evaluating on reserved data.
- [Upgrade to 0.7.0, choose a KNN policy or roll back](releases/release-0.7.0.md).
- [Save and load fitted models](api.md#model-persistence) and check [runtime compatibility](compatibility.md).
- Read the [methodology](methodology.md) and [mathematical assumptions](theory-implementation.md).

## Studies and release history

The [research index](../research/README.md) groups study records by subject and links to engineering evidence.

- The [validation guide](../research/validation.md) records the data, settings and results for the study comparisons.
- [CelebA parameter study recovery](celeba-parameter-study-recovery.md) covers interrupted study runs and optional final-fit recovery in that example.
- The [changelog](../CHANGELOG.md) links to release notes.
