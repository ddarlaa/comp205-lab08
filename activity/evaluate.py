"""Evaluate the activity classifier on held-out subjects."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from activity.windows import FEATURES


def make_model() -> Pipeline:
    """Build a classifier that fits its scaler as part of training."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def group_cv_scores(model, windows: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Return one macro-F1 score per subject-grouped fold."""
    return cross_val_score(
        model,
        windows[FEATURES],
        windows["activity"],
        groups=windows["subject_id"],
        cv=GroupKFold(n_splits=n_splits),
        scoring="f1_macro",
    )


def out_of_fold(model, windows: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Predict in input order, holding each window's subject out of training."""
    return cross_val_predict(
        model,
        windows[FEATURES],
        windows["activity"],
        groups=windows["subject_id"],
        cv=GroupKFold(n_splits=n_splits),
    )


def bootstrap_ci(
    y_true, y_pred, groups, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Estimate a macro-F1 confidence interval by resampling whole subjects."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    point = f1_score(y_true, y_pred, average="macro")

    subjects, subject_codes = np.unique(groups, return_inverse=True)
    n_subjects = len(subjects)
    rows_by_subject = [np.flatnonzero(subject_codes == i) for i in range(n_subjects)]
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.choice(n_subjects, size=n_subjects, replace=True)
        # Concatenation includes the rows again for each repeated subject.
        rows = np.concatenate([rows_by_subject[subject] for subject in draw])
        scores[i] = f1_score(y_true[rows], y_pred[rows], average="macro")

    tail = 100 * (1 - level) / 2
    low, high = np.percentile(scores, [tail, 100 - tail])
    return float(point), float(low), float(high)
