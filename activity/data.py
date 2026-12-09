"""Load and clean sensor readings for the activity pipeline."""

import numpy as np
import pandas as pd


LABELS = ["sitting", "standing", "walking", "stairs"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the sensor readings without changing the input DataFrame."""
    axes = ["ax", "ay", "az"]
    clean = df.drop_duplicates().sort_values(["recording_id", "t_ms"])
    clean = clean.dropna(subset=axes).copy()
    clean["activity"] = (
        clean["activity"]
        .map(lambda label: label.strip().lower(), na_action="ignore")
        .replace({"walk": "walking", "sit": "sitting", "stand": "standing", "stair": "stairs"})
    )
    clean["acc_mag"] = np.linalg.norm(clean[axes].to_numpy(dtype=float), axis=1)
    return clean.loc[clean["acc_mag"] <= 50].reset_index(drop=True)


def load(path) -> pd.DataFrame:
    """Read a sensor CSV and return its cleaned DataFrame."""
    return prepare(pd.read_csv(path))
