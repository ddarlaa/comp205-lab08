"""Export fitted activity models in the Lab 7 JSON format."""

import json

from sklearn.pipeline import Pipeline

from activity.windows import FEATURES


def model_to_dict(pipeline: Pipeline) -> dict:
    """Return the fitted parameters in feature and class order."""
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    return {
        "features": FEATURES.copy(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": classifier.classes_.tolist(),
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
    }


def export_model(pipeline: Pipeline, path) -> None:
    """Write the fitted model parameters as UTF-8 JSON."""
    params = model_to_dict(pipeline)
    with open(path, "w", encoding="utf-8") as output:
        json.dump(params, output, allow_nan=False)
