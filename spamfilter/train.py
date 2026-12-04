"""Fit models and choose policies on development data before scoring the test set."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
import importlib.metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.inspection import permutation_importance

from .data import ROOT, FEATURES, load_clean, split_data
from .metrics import evaluate, paired_cost_interval, select_threshold
from .export import export_model


def continuous(estimator):
    return Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler()), ("model", estimator)])


def model_specifications(seed):
    return {
        "Bernoulli NB": (BernoulliNB(binarize=0.0), {"alpha": [.1, 1., 10.]}),
        "Gaussian NB": (continuous(GaussianNB()), {"model__var_smoothing": [1e-9, 1e-6, 1e-3]}),
        "Logistic regression": (
            continuous(LogisticRegression(max_iter=3000, random_state=seed)),
            {"model__C": [.1, 1., 10.]},
        ),
        "Random forest": (
            RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
            {"max_depth": [None, 12], "min_samples_leaf": [1, 3], "max_features": ["sqrt", .7]},
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=171)
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    clean, audit = load_clean()
    splits = split_data(clean, args.seed)
    X, y = clean[FEATURES].to_numpy(), clean.spam.to_numpy()
    train, val, test = (splits[k] for k in ["train", "validation", "test"])
    audit["splits"] = {name: {"n": len(ix), "spam": int(y[ix].sum()), "ham": int((y[ix] == 0).sum())} for name, ix in splits.items()}
    (out/"data_audit.json").write_text(json.dumps(audit, indent=2))
    assignment = pd.DataFrame({"raw_row_id": clean.raw_row_id, "split": ""})
    for name, ix in splits.items(): assignment.loc[ix, "split"] = name
    assignment.to_csv(out/"split_assignment.csv", index=False)
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    models, selection = {}, {}
    specifications = model_specifications(args.seed)
    for name, (model, grid) in specifications.items():
        print("Tuning", name, flush=True)
        search = GridSearchCV(model, grid, scoring="average_precision", cv=cv, n_jobs=2, return_train_score=False)
        search.fit(X[train], y[train])
        models[name] = search.best_estimator_
        selection[name] = {"parameters": search.best_params_, "cv_average_precision": float(search.best_score_)}
        pd.DataFrame(search.cv_results_).to_csv(out/(name.lower().replace(" ", "_")+"_cv.csv"), index=False)
    print("Fitting sigmoid calibration on training folds", flush=True)
    calibrated = CalibratedClassifierCV(clone(models["Bernoulli NB"]), method="sigmoid", cv=cv, ensemble=False, n_jobs=2)
    calibrated.fit(X[train], y[train])
    models["Calibrated Bernoulli NB"] = calibrated
    selection["Calibrated Bernoulli NB"] = {"parameters": selection["Bernoulli NB"]["parameters"], "calibration": "sigmoid, five-fold training-only OOF, ensemble=False"}
    ratios = [1, 5, 10, 20]
    policies = {}
    validation_metrics = {}
    validation_predictions = pd.DataFrame({
        "raw_row_id": clean.raw_row_id.iloc[val].to_numpy(), "label": y[val],
    })
    for name, model in models.items():
        p = model.predict_proba(X[val])[:, 1]
        validation_predictions[name] = p
        policies[name] = {str(r): select_threshold(y[val], p, r) for r in ratios}
        validation_metrics[name] = evaluate(y[val], p, policies[name]["10"])
    chosen = min(models, key=lambda name: (validation_metrics[name]["cost_per_email"], validation_metrics[name]["fp"], -validation_metrics[name]["average_precision"], name))
    print("Frozen deployment choice:", chosen, flush=True)
    frozen = {"seed": args.seed, "cost_ratios": ratios, "primary_cost_ratio": 10, "cv_metric": "average_precision", "selection": selection, "thresholds": policies, "validation_metrics": validation_metrics, "chosen_model": chosen}
    (out/"frozen_selection.json").write_text(json.dumps(frozen, indent=2))
    validation_predictions.to_csv(out/"validation_predictions.csv", index=False)
    # All choices above precede the first test prediction below.
    rows, predictions = [], pd.DataFrame({"raw_row_id": clean.raw_row_id.iloc[test].to_numpy(), "label": y[test]})
    for name, model in models.items():
        p = model.predict_proba(X[test])[:, 1]
        predictions[name] = p
        for ratio in ratios:
            for policy, threshold in [("default", .5), ("bayes", ratio/(ratio+1)), ("validation", policies[name][str(ratio)])]:
                rows.append({"model": name, "policy": policy, **evaluate(y[test], p, threshold, ratio)})
        rows.append({"model": name, "policy": "paper_0.999", **evaluate(y[test], p, .999, 10)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out/"test_metrics.csv", index=False)
    predictions.to_csv(out/"test_predictions.csv", index=False)
    interval = paired_cost_interval(y[test], predictions[chosen], policies[chosen]["10"], .5, seed=args.seed)
    (out/"paired_bootstrap.json").write_text(json.dumps(interval, indent=2))
    ablations = []
    # Use the same training CV procedure and a separate validation threshold for each subset.
    for label, columns in [("Words only", list(range(48))), ("Words and punctuation", list(range(54))), ("All features", list(range(57)))]:
        model, grid = specifications["Logistic regression"]
        search = GridSearchCV(model, grid, scoring="average_precision", cv=cv, n_jobs=2)
        search.fit(X[train][:, columns], y[train])
        threshold = select_threshold(y[val], search.predict_proba(X[val][:, columns])[:, 1], 10)
        ablations.append({"features": label, "n_features": len(columns), "C": search.best_params_["model__C"], **evaluate(y[test], search.predict_proba(X[test][:, columns])[:, 1], threshold, 10)})
    pd.DataFrame(ablations).to_csv(out/"feature_ablation.csv", index=False)
    # Validation-only importance keeps test data out of interpretation decisions.
    importance = permutation_importance(models[chosen], X[val], y[val], scoring="average_precision", n_repeats=8, random_state=args.seed, n_jobs=2)
    pd.DataFrame({"feature": FEATURES, "mean_ap_drop": importance.importances_mean, "std_ap_drop": importance.importances_std}).sort_values("mean_ap_drop", ascending=False).to_csv(out/"permutation_importance.csv", index=False)
    joblib.dump({"models": models, "selection": frozen, "features": FEATURES}, out/"models.joblib")
    examples = []
    pchosen = predictions[chosen].to_numpy()
    for label, target in [("Legitimate email", 0), ("Spam email", 1)]:
        candidates = np.flatnonzero(y[test] == target)
        pick = candidates[np.argmin(np.abs(pchosen[candidates] - (.05 if target == 0 else .95)))]
        examples.append({"name": label, "label": target, "raw_row_id": int(clean.raw_row_id.iloc[test[pick]]), "features": X[test[pick]].tolist()})
    borderline = int(np.argmin(np.abs(pchosen - policies[chosen]["10"])))
    examples.append({"name": "Near the decision threshold", "label": int(y[test[borderline]]), "raw_row_id": int(clean.raw_row_id.iloc[test[borderline]]), "features": X[test[borderline]].tolist()})
    bundle = {"chosen_model": chosen, "features": FEATURES, "thresholds": policies, "models": {name: export_model(model) for name, model in models.items()}, "examples": examples}
    (out/"browser_models.json").write_text(json.dumps(bundle, separators=(",", ":")))
    # Predictions on all models form an independent Python/JS parity fixture.
    fixture = {"X": X[test[:50]].tolist(), "expected": {name: model.predict_proba(X[test[:50]])[:, 1].tolist() for name, model in models.items()}}
    (out/"inference_parity.json").write_text(json.dumps(fixture))
    environment = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib"]}
    environment.update({"python": platform.python_version(), "elapsed_seconds": round(time.perf_counter()-started, 2)})
    (out/"environment.json").write_text(json.dumps(environment, indent=2))
    print(metrics[(metrics.cost_ratio == 10) & metrics.policy.isin(["default", "validation"])][["model", "policy", "precision", "recall", "fp", "fn", "cost_per_email"]].to_string(index=False), flush=True)


if __name__ == "__main__": main()
