"""Plot the training distributions and model comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from spamfilter.data import ROOT, load_clean, split_data


WIDTH = 7.16
COLUMN = 3.46
INK = "#20272d"
BLUE = "#0072b2"
ORANGE = "#d55e00"
TEAL = "#00846b"
PURPLE = "#745196"
GRAY = "#66737e"
GRID = "#dbe0e3"

MODEL_COLORS = {
    "Bernoulli NB": ORANGE,
    "Gaussian NB": GRAY,
    "Logistic regression": TEAL,
    "Random forest": BLUE,
    "Calibrated Bernoulli NB": PURPLE,
}
POLICIES = {
    "default": ("Default", GRAY, "s"),
    "bayes": ("Posterior rule", ORANGE, "^"),
    "validation": ("Validation-selected", BLUE, "o"),
    "paper_0.999": ("Paper cutoff", PURPLE, "D"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.4, "axes.labelsize": 7.5,
    "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .65,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.0,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def save(fig, path):
    with plt.rc_context({"pdf.compression": 9}):
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def panel(axis, tag, title):
    axis.set_title(r"$\bf{" + tag + "}$   " + title, loc="left", pad=8)


def plot_eda(train, summary, path):
    fig, (presence, runs) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.25), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    features = ["word_freq_remove", "word_freq_free", "char_freq_$", "word_freq_hp",
                "word_freq_hpl", "word_freq_george", "word_freq_650"]
    positions = np.arange(len(features))
    for label, name, color, offset in [(0, "Legitimate", BLUE, -.19), (1, "Spam", ORANGE, .19)]:
        fractions = summary.loc[label, features].to_numpy(dtype=float)
        presence.barh(positions + offset, fractions * 100, height=.34, label=name, color=color)
        capitals = np.sort(train.loc[train.spam == label, "capital_run_length_longest"])
        runs.step(capitals, np.arange(1, len(capitals) + 1) / len(capitals), color=color, where="post")
        runs.axvline(np.median(capitals), color=color, lw=.7, alpha=.66, ls=":")

    presence.set(yticks=positions, yticklabels=["remove", "free", "$", "hp", "hpl", "george", "650"],
                 xlim=(0, 65), xlabel="Emails with nonzero value (%)")
    presence.invert_yaxis()
    presence.xaxis.grid(color=GRID, linewidth=.5)
    presence.set_axisbelow(True)
    presence.legend(loc="lower right", ncol=1)
    panel(presence, "a", "Token and character presence")

    upper_run = max(1000, train["capital_run_length_longest"].max()) * 1.05
    runs.set(xscale="log", xlim=(1, upper_run), ylim=(0, 1.02),
             xlabel="Longest capital run (characters)", ylabel="Cumulative fraction")
    runs.set_xticks([1, 10, 100, 1000], labels=["1", "10", "100", "1,000"])
    runs.grid(axis="y", color=GRID, linewidth=.5)
    panel(runs, "b", "Capital run length")
    fig.subplots_adjust(left=.08, right=.985, bottom=.22, top=.85, wspace=.34)
    save(fig, path)


def calibration_bins(y, scores, bins=10):
    index = np.minimum((np.asarray(scores) * bins).astype(int), bins - 1)
    return [(scores[index == k].mean(), y[index == k].mean(), int(np.sum(index == k)))
            for k in range(bins) if np.any(index == k)]


def plot_scores(predictions, path):
    fig, (pr, calibration, histogram) = plt.subplots(1, 3, figsize=(WIDTH, 2.37))
    y = predictions.label.to_numpy()
    for name in ["Gaussian NB", "Bernoulli NB", "Logistic regression", "Random forest"]:
        precision, recall, _ = precision_recall_curve(y, predictions[name])
        pr.step(recall, precision, where="post", color=MODEL_COLORS[name], label=name, lw=1.0)
    pr.set(xlim=(.48, 1.004), ylim=(.4, 1.012), xlabel="Recall", ylabel="Precision",
           xticks=[.5, .6, .7, .8, .9, 1], yticks=[.4, .6, .8, 1])
    pr.legend(loc="lower left", fontsize=6.4, handlelength=1.4)
    pr.grid(axis="y", color=GRID, linewidth=.5)
    panel(pr, "a", "Precision and recall")

    calibration.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=.9)
    for name, display, marker in [
        ("Bernoulli NB", "Bernoulli", "s"), ("Calibrated Bernoulli NB", "Sigmoid NB", "D"),
        ("Random forest", "Forest", "o")
    ]:
        points = np.array(calibration_bins(y, predictions[name].to_numpy()))
        color = MODEL_COLORS[name]
        calibration.plot(points[:, 0], points[:, 1], color=color, lw=.75, label=display)
        calibration.scatter(points[:, 0], points[:, 1], facecolor="white", edgecolor=color,
                            linewidth=.75, s=10 + 17 * points[:, 2] / points[:, 2].max(),
                            marker=marker, zorder=3)
    calibration.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="Mean score",
                    ylabel="Observed spam fraction", xticks=[0, .5, 1], yticks=[0, .5, 1])
    calibration.legend(loc="lower right", fontsize=6.4, handlelength=1.3)
    panel(calibration, "b", "Reliability")

    scores = predictions["Gaussian NB"].to_numpy()
    edges = np.linspace(0, 1, 11)
    for label, color, display in [(0, BLUE, "Legitimate"), (1, ORANGE, "Spam")]:
        counts, _ = np.histogram(scores[y == label], bins=edges)
        histogram.stairs(counts, edges, color=color, linewidth=1.2, label=display)
    histogram.set(xlim=(0, 1), xticks=[0, .5, 1], xlabel="Gaussian NB score", ylabel="Test emails")
    histogram.grid(axis="y", color=GRID, linewidth=.5)
    histogram.legend(loc="upper center", fontsize=6.4, handlelength=1.3)
    panel(histogram, "c", "Score concentration")
    fig.subplots_adjust(left=.07, right=.987, bottom=.2, top=.835, wspace=.48)
    save(fig, path)


def plot_policies(metrics, comparisons, path):
    forest = metrics.loc[metrics.model == "Random forest"]
    fig, (sensitivity, errors, intervals) = plt.subplots(
        1, 3, figsize=(WIDTH, 2.42), gridspec_kw={"width_ratios": [1, 1, 1.05]}
    )
    for key in ["default", "bayes", "validation"]:
        name, color, marker = POLICIES[key]
        rows = forest.loc[forest.policy == key].sort_values("cost_ratio")
        sensitivity.plot(rows.cost_ratio, rows.cost_per_email, lw=1.05, color=color,
                         marker=marker, ms=3.6, label=name)
    sensitivity.set(xlabel=r"False-positive cost $\lambda$", ylabel="Loss per email",
                    xticks=[1, 5, 10, 20], ylim=(0, .38))
    sensitivity.legend(loc="upper left", fontsize=6.2, handlelength=1.4)
    sensitivity.grid(axis="y", color=GRID, linewidth=.5)
    panel(sensitivity, "a", "Sensitivity to cost")

    points = forest.loc[forest.cost_ratio == 10].set_index("policy")
    keys = ["default", "validation", "bayes", "paper_0.999"]
    x = np.arange(len(keys))
    false_positives, false_negatives = points.loc[keys, "fp"], points.loc[keys, "fn"]
    errors.bar(x, false_negatives, color=BLUE, alpha=.88, label="Missed spam")
    errors.bar(x, 10 * false_positives, bottom=false_negatives, color=ORANGE,
               label=r"Legitimate flagged $\times 10$")
    labels = [f"{cutoff:.3f}".lstrip("0").rstrip("0") for cutoff in points.loc[keys, "threshold"]]
    errors.set(xticks=x, xticklabels=labels, xlabel="Forest cutoff",
               ylabel="Test loss units", ylim=(0, 396))
    errors.legend(loc="upper left", fontsize=6.2, handlelength=1.4)
    errors.grid(axis="y", color=GRID, linewidth=.5)
    errors.set_axisbelow(True)
    panel(errors, "b", r"Error costs at $\lambda=10$")

    intervals.axvline(0, color=GRAY, ls=":", lw=.9)
    for y, key, title, color in [
        (1, "forest_validation_vs_default", "vs forest .50", BLUE),
        (0, "forest_validation_vs_logistic_validation", "vs tuned logit", TEAL),
    ]:
        values = comparisons[key]
        mean, low, high = values["difference"], values["lower"], values["upper"]
        intervals.errorbar(mean, y, xerr=[[mean - low], [high - mean]],
                           fmt="o", ms=4, capsize=3, color=color, lw=1.15)
        intervals.text(-.148, y + .16, title, fontsize=7.0)
    intervals.set(xlabel="Difference in loss per email", xlim=(-.153, .031), ylim=(-.47, 1.51),
                  yticks=[], xticks=[-.15, -.10, -.05, 0])
    intervals.spines["left"].set_visible(False)
    panel(intervals, "c", "Paired loss differences")
    fig.subplots_adjust(left=.075, right=.989, bottom=.205, top=.828, wspace=.51)
    save(fig, path)


def plot_importance(importance, path):
    terms = importance.head(8).iloc[::-1]
    labels = [term.replace("word_freq_", "").replace("char_freq_", "") for term in terms.feature]
    colors = [ORANGE if label in {"hp", "hpl", "george", "650"} else BLUE for label in labels]
    fig, axis = plt.subplots(figsize=(COLUMN, 1.77))
    axis.barh(labels, terms.mean_ap_drop, xerr=terms.std_ap_drop, color=colors, height=.58,
              error_kw={"linewidth": .85, "capsize": 2.0, "ecolor": INK})
    axis.axvline(0, color=GRAY, lw=.7)
    axis.set(xlabel="Validation AP loss after permutation", xlim=(-.0035, .02),
             xticks=[0, .005, .010, .015, .020])
    axis.grid(axis="x", color=GRID, linewidth=.5)
    axis.set_axisbelow(True)
    fig.subplots_adjust(left=.17, right=.976, bottom=.25, top=.99)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    selection = json.loads((args.results / "frozen_selection.json").read_text())
    comparisons = json.loads((args.results / "paired_comparisons.json").read_text())
    clean, _ = load_clean()
    train = clean.iloc[split_data(clean, selection["seed"])["train"]]

    def load_csv(name):
        return pd.read_csv(args.results / (name + ".csv"), float_precision="round_trip")

    plot_eda(train, load_csv("training_eda").set_index("label"), args.output / "training_distributions.pdf")
    plot_scores(load_csv("test_predictions"), args.output / "score_diagnostics.pdf")
    plot_policies(load_csv("test_metrics"), comparisons, args.output / "forest_decisions.pdf")
    plot_importance(load_csv("permutation_importance"), args.output / "feature_importance.pdf")


if __name__ == "__main__":
    main()
