"""Score Spambase feature vectors with the validation-selected policy."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Headerless CSV in Spambase feature order")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT / "results/models.joblib",
        help="Model bundle saved by spamfilter.train",
    )
    args = parser.parse_args()

    bundle = joblib.load(args.bundle)
    width = len(bundle["features"])
    try:
        features = pd.read_csv(args.input, header=None, float_precision="round_trip").to_numpy(dtype=float)
    except (OSError, ValueError) as error:
        parser.error(f"Could not read the feature CSV ({error})")
    if features.shape[1] != width or (features < 0).any() or not np.isfinite(features).all():
        parser.error(f"Each row must contain {width} finite, nonnegative numbers")

    selection = bundle["selection"]
    name = selection["chosen_model"]
    threshold = selection["thresholds"][name][str(selection["primary_cost_ratio"])]
    scores = bundle["models"][name].predict_proba(features)[:, 1]
    predictions = pd.DataFrame(
        {"spam_probability": scores, "spam": (scores >= threshold).astype(int)}
    )
    predictions.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
