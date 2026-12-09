"""Train and export the activity classifier from a sensor CSV."""

import argparse

from activity.data import load
from activity.evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from activity.export import export_model
from activity.windows import FEATURES, make_windows


def main(argv=None) -> dict:
    """Evaluate the classifier, then fit and export it using all windows."""
    parser = argparse.ArgumentParser(description="Train and export an activity classifier.")
    parser.add_argument("csv", help="Path to the sensor CSV")
    parser.add_argument("--out", default="model.json", help="Path for the exported model")
    parser.add_argument("--step", type=int, default=100, help="Samples between window starts")
    args = parser.parse_args(argv)

    windows = make_windows(load(args.csv), size=100, step=args.step)
    labels = windows["activity"]
    model = make_model()

    scores = group_cv_scores(model, windows, n_splits=5)
    predictions = out_of_fold(model, windows, n_splits=5)
    _, low, high = bootstrap_ci(labels, predictions, windows["subject_id"], level=0.95)
    cv_mean, cv_std = float(scores.mean()), float(scores.std())
    print(f"5-fold subject-grouped macro-F1: {cv_mean:.3f} ± {cv_std:.3f} (mean ± std)")
    print(f"95% subject bootstrap confidence interval: [{low:.3f}, {high:.3f}]")

    model.fit(windows[FEATURES], labels)
    export_model(model, args.out)
    return {"cv_mean": cv_mean, "cv_std": cv_std, "ci": (low, high)}


if __name__ == "__main__":
    main()
