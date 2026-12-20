"""Tune SPA rank and KNN neighbor count on a fixed training split."""
import argparse
import json
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _comparison_cli import add_knn_policy
from supervised_nmf import NMFClassifier
from supervised_nmf.datasets import make_original_simulation
from supervised_nmf.study import calibration_knn_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_knn_policy(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory for this grid's fold checkpoints and report.")
    args = parser.parse_args()

    seed = 73
    data = make_original_simulation(n_samples=6000, n_features=96, signal_ratio=0.25, random_state=seed)
    X_train, _, y_train, _ = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=seed,
    )
    estimator = NMFClassifier(solver="spa", classifier="knn", random_state=seed, projection_workers=1,
                              knn_policy=args.knn_policy)
    report = calibration_knn_grid(
        estimator, {"n_components": [4, 8], "n_neighbors": [3, 5, 7, 9]},
        X_train, y_train, cv=3, seed=seed, threads=1, scoring="balanced_accuracy",
        checkpoint_dir=args.checkpoint_dir,
    )
    if report["selected_parameters"] is None:
        raise SystemExit(f"No candidate qualified. See {args.checkpoint_dir / 'report.json'}")
    print(json.dumps({
        "knn_policy": args.knn_policy,
        "selected_parameters": report["selected_parameters"],
        "mean_cv_balanced_accuracy": report["selected_mean_score"],
        "new_representation_fits": report["new_representation_fits"],
        "report": str(args.checkpoint_dir / "report.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
