"""Export fitted estimators to JSON for the browser demo."""


def export_model(model):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB, GaussianNB
    from sklearn.pipeline import Pipeline
    if isinstance(model, CalibratedClassifierCV):
        calibrated = model.calibrated_classifiers_[0]
        sigmoid = calibrated.calibrators[0]
        return {"kind": "sigmoid", "a": float(sigmoid.a_), "b": float(sigmoid.b_), "base": export_model(calibrated.estimator)}
    if isinstance(model, Pipeline):
        result = export_model(model[-1])
        result["transform"] = "log1p_standardize"
        scaler = model.named_steps["scale"]
        result["mean"] = scaler.mean_.tolist()
        result["scale"] = scaler.scale_.tolist()
        return result
    if isinstance(model, BernoulliNB):
        return {"kind": "bernoulli", "log_prior": model.class_log_prior_.tolist(), "log_feature": model.feature_log_prob_.tolist()}
    if isinstance(model, GaussianNB):
        return {"kind": "gaussian", "prior": model.class_prior_.tolist(), "mean_feature": model.theta_.tolist(), "variance": model.var_.tolist()}
    if isinstance(model, LogisticRegression):
        return {"kind": "logistic", "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}
    if isinstance(model, RandomForestClassifier):
        trees = []
        for estimator in model.estimators_:
            t = estimator.tree_
            values = t.value[:, 0, :]
            probabilities = values[:, 1] / values.sum(axis=1)
            trees.append({"left": t.children_left.tolist(), "right": t.children_right.tolist(), "feature": t.feature.tolist(), "threshold": t.threshold.tolist(), "probability": probabilities.tolist()})
        return {"kind": "forest", "trees": trees}
    raise TypeError(type(model))
