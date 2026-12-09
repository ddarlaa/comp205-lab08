"""Build acceleration features from windows within each recording."""

import numpy as np
import pandas as pd


FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]


def window_features(part: pd.DataFrame) -> dict:
    """Summarize the three acceleration readings in one window."""
    ax, ay, az = (
        pd.to_numeric(part[axis]).astype(float) for axis in ("ax", "ay", "az")
    )
    mag = np.sqrt(ax**2 + ay**2 + az**2)
    return {
        "mag_mean": mag.mean(),
        "mag_std": mag.std(ddof=1),
        "mag_range": mag.max() - mag.min(),
        "ax_mean": ax.mean(),
        "ay_mean": ay.mean(),
        "az_mean": az.mean(),
    }


def make_windows(df: pd.DataFrame, size: int = 100, step: int = 100) -> pd.DataFrame:
    """Return one feature row for each complete window in each recording."""
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    rows = []
    for recording_id, recording in df.groupby("recording_id", sort=True):
        for start in range(0, len(recording) - size + 1, step):
            part = recording.iloc[start : start + size]
            first = part.iloc[0]
            rows.append(
                {
                    "recording_id": recording_id,
                    "subject_id": first["subject_id"],
                    "activity": first["activity"],
                    "start": start,
                    **window_features(part),
                }
            )

    columns = ["recording_id", "subject_id", "activity", "start", *FEATURES]
    return pd.DataFrame(rows, columns=columns)
