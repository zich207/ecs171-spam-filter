"""Summarize training data and run focused follow-up analyses of the fitted policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from spamfilter.data import ROOT, FEATURES, load_clean, split_data
from spamfilter.metrics import decision_losses, evaluate, paired_loss_interval, select_threshold
from spamfilter.train import model_specifications


COLLECTION_WORDS = ["hp", "hpl", "george", "650"]
COLLECTION_FEATURES = [f"word_freq_{word}" for word in COLLECTION_WORDS]
EDA_FEATURES = ["word_freq_remove", "word_freq_free", "char_freq_$", *COLLECTION_FEATURES]
MODELS = ("Logistic regression", "Random forest")


def training_summary(train):
    records = []
    for label, group in train.groupby("spam"):
        metadata = {
            "label": int(label),
            "emails": len(group),
            "word_char_zero_fraction": float((group[FEATURES[:54]] == 0).to_numpy().mean()),
            "collection_word_any": float((group[COLLECTION_FEATURES] > 0).any(axis=1).mean()),
        }
        metadata.update({name: float((group[name] > 0).mean()) for name in EDA_FEATURES})
        capitals = group["capital_run_length_longest"]
        metadata.update({"longest_capital_median": float(capitals.median()),
                         "longest_capital_q90": float(capitals.quantile(.9))})
        records.append(metadata)
    return pd.DataFrame(records)


def evaluate_collection_ablation(clean, splits, seed):
    columns = [name for name in FEATURES if name not in COLLECTION_FEATURES]
    x, y = clean[columns].to_numpy(), clean.spam.to_numpy()
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    specifications = model_specifications(seed)
    policies = {}
    for name in MODELS:
        estimator, grid = specifications[name]
        search = GridSearchCV(estimator, grid, scoring="average_precision", cv=cv, n_jobs=2)
        search.fit(x[train], y[train])
        validation_scores = search.predict_proba(x[validation])[:, 1]
        cutoff = select_threshold(y[validation], validation_scores, 10)
        policies[name] = (search, cutoff)

    records = []
    for name, (search, cutoff) in policies.items():
        metrics = evaluate(y[test], search.predict_proba(x[test])[:, 1], cutoff, 10)
        records.append({"model": name, "n_features": len(columns),
                        "cv_average_precision": float(search.best_score_),
                        "parameters": json.dumps(search.best_params_, sort_keys=True), **metrics})
    return pd.DataFrame(records)


def compare_policies(predictions, selection, seed):
    labels = predictions.label.to_numpy()
    forest = predictions["Random forest"].to_numpy()
    logit = predictions["Logistic regression"].to_numpy()
    forest_cutoff = selection["thresholds"]["Random forest"]["10"]
    logit_cutoff = selection["thresholds"]["Logistic regression"]["10"]
    forest_loss = decision_losses(labels, forest, forest_cutoff)
    return {
        "forest_validation_vs_default": paired_loss_interval(
            labels, forest_loss - decision_losses(labels, forest, .5), seed=seed
        ),
        "forest_validation_vs_logistic_validation": paired_loss_interval(
            labels, forest_loss - decision_losses(labels, logit, logit_cutoff), seed=seed
        ),
        "bernoulli_calibrated_same_decision": bool(np.array_equal(
            predictions["Bernoulli NB"] >= selection["thresholds"]["Bernoulli NB"]["10"],
            predictions["Calibrated Bernoulli NB"] >= selection["thresholds"]["Calibrated Bernoulli NB"]["10"],
        )),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    results = parser.parse_args().results
    selection = json.loads((results / "frozen_selection.json").read_text())
    seed = selection["seed"]
    clean, _ = load_clean()
    splits = split_data(clean, seed)
    predictions = pd.read_csv(results / "test_predictions.csv", float_precision="round_trip")
    test_rows = clean.iloc[splits["test"]]
    if not np.array_equal(predictions[["raw_row_id", "label"]], test_rows[["raw_row_id", "spam"]]):
        raise ValueError("Stored test row IDs or labels differ from the data split")
    training_summary(clean.iloc[splits["train"]]).to_csv(results / "training_eda.csv", index=False)
    comparisons = compare_policies(predictions, selection, seed)
    (results / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    ablation = evaluate_collection_ablation(clean, splits, seed)
    ablation.to_csv(results / "collection_ablation.csv", index=False)
    print(ablation[["model", "threshold", "average_precision", "fp", "fn", "cost_per_email"]].to_string(index=False))


if __name__ == "__main__":
    main()
