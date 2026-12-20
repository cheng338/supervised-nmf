"""Shared classifier settings for the simulation and CelebA comparisons."""

import json

from sklearn.model_selection import ParameterGrid

from supervised_nmf import NMFClassifier, evaluation
from supervised_nmf._calibration_report import _svm_grid
from supervised_nmf._identity import configuration_identity
from supervised_nmf._knn_policy import search_decision


def add_knn_policy(parser, *, selectable_classifier=False):
    help_text = ("NMF KNN voting only. Omission keeps stock with a migration warning. "
                 "Choose stock to keep legacy voting or checked for serial KNN with standard weights. "
                 "The auto policy selects checked for KNN and leaves other heads unchanged. "
                 "When changing policy, recalibrate with fresh checkpoints and refit.")
    if selectable_classifier:
        help_text += (" Applies with --classifier knn. For other classifier families, "
                      "set knn_policy in any grid switching an NMF model to KNN.")
    parser.add_argument("--knn-policy", choices=("stock", "checked", "auto"), help=help_text)


def add_svm_options(parser):
    parser.add_argument("--svm-max-iter", type=int, default=20000,
                        help="Native linear-SVM iteration cap, independent of the NMF cap (default 20000).")
    parser.add_argument("--svm-tol", type=float, default=1e-5,
                        help="Linear-SVM stopping tolerance (default 1e-5).")
    parser.add_argument("--svm-class-weight", choices=("none", "balanced"), default="none",
                        help="Linear-SVM class weighting (default none).")
    parser.add_argument("--svm-policy", choices=("recover", "direct"), default="recover",
                        help="With --classifier linear_svm, allow bounded recovery (default) or keep native "
                             "coefficients (direct). A grid that switches KNN or logistic to SVM inherits "
                             "recover. Each model grid can set one fixed policy per search.")


def models_for_seed(config, seed):
    """Apply the saved CLI defaults first, then each model's replacement grid."""
    options = {key: config[key] for key in (
        "quick", "max_iter", "tol", "classifier", "knn_policy", "logistic_max_iter", "logistic_tol",
        "logistic_class_weight", "svm_max_iter", "svm_tol", "svm_class_weight", "svm_policy"
    ) if key in config}
    models = evaluation.comparison_models(random_state=seed, **options)
    overrides = config["grid_override"]
    unknown = set(overrides) - set(models)
    if unknown:
        raise ValueError(f"Unknown grid model names: {sorted(unknown)}")
    for name, grid in overrides.items():
        models[name] = (models[name][0], grid)
    return models


def _validate_policies(models):
    """Check both policy contracts and return the effective SVM settings."""
    policies = {}
    for name, (estimator, grid) in models.items():
        candidates = list(ParameterGrid(grid))
        if type(estimator) is NMFClassifier:
            search_decision(estimator, candidates)
        configuration = configuration_identity({"estimator": estimator, "candidates": candidates})
        policy, _ = _svm_grid({"estimator": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
                               "structural_configuration": configuration})
        if policy is not None:
            policies[name] = policy
    return policies


def prepare_comparison(args, config, seed):
    """Complete the run configuration and check compatibility before any data access."""
    if args.classifier == "knn" and args.knn_policy is not None:
        config["knn_policy"] = args.knn_policy
    if args.classifier == "linear_svm":
        config.update(svm_max_iter=args.svm_max_iter, svm_tol=args.svm_tol, svm_policy=args.svm_policy,
                      svm_class_weight=None if args.svm_class_weight == "none" else "balanced")
    if args.resume:
        previous = json.loads((args.resume / "configuration.json").read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("Resume settings differ from the existing configuration.")
        settings = {key: value for key, value in previous.items() if key != "effective_svm_policy"}
        if settings != config:
            raise ValueError("Resume settings differ from the existing configuration.")
    models = models_for_seed(config, seed)
    # A replacement grid can activate either KNN or SVM regardless of the CLI head.
    searches = models if args.classifier == "linear_svm" else {
        name: models[name] for name in config["grid_override"]}
    policies = _validate_policies(searches)
    if policies or args.classifier == "linear_svm":
        config["effective_svm_policy"] = policies
    if args.resume and previous != config:
        raise ValueError("Resume settings differ. Effective SVM policies are missing or changed.")
    return models
