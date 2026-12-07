"""Plot the study results in grayscale for the README and presentation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from analysis import ALL, CLASSIFIERS, FEATURE_SETS, ROOT, detection_data


BLACK = "#181818"
GRAY = "#5b5b5b"
GRID = "#e4e4e4"
MARKERS = ("o", "s", "^")


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelcolor": BLACK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": BLACK,
        "xtick.color": GRAY,
        "ytick.color": BLACK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def auc_axis(ax, low=0.45):
    ax.set_xlim(low, 1.01)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.grid(axis="x", color=GRID)
    if low < 0.5:
        ax.axvline(0.5, color="#a0a0a0", linestyle="--", linewidth=1.1)


def feature_groups(detection, directory):
    group_rows = detection[
        detection["model"].isin(CLASSIFIERS) & detection["features"].isin(FEATURE_SETS)
    ]
    scores = group_rows.pivot(index="features", columns="model", values="auc")
    groups = scores.drop(ALL).mean(axis=1).sort_values(ascending=False).index.tolist()
    scores = scores.loc[[ALL, *groups]]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    fig.subplots_adjust(left=0.22, right=0.965, bottom=0.17, top=0.82)
    positions = np.arange(len(scores))
    ax.axhspan(-0.45, 0.45, color="#f1f1f1", zorder=0)
    for i, (model, marker) in enumerate(zip(CLASSIFIERS, MARKERS)):
        ax.plot(scores[model], positions + (i - 1) * 0.20, marker=marker, markersize=8,
                markeredgewidth=1.25, markeredgecolor=BLACK, color=BLACK,
                markerfacecolor=(BLACK, "white", "#a6a6a6")[i], linestyle="none", label=model)
    auc_axis(ax, low=min(0.45, scores.min().min() - 0.02))
    ax.set_ylim(len(positions) - 0.48, -0.52)
    labels = {"Nonlinear": "Nonlinear dynamics", "Jitter": "Jitter (pitch)",
              "Shimmer": "Shimmer (loudness)"}
    ax.set_yticks(positions, [labels.get(group, group) for group in scores.index])
    ax.set_xlabel("Speaker-level ROC AUC", labelpad=8)
    ax.legend(ncol=3, fontsize=11, loc="lower left", bbox_to_anchor=(-0.025, 1.04),
              columnspacing=1.15, handletextpad=0.15)
    save(fig, directory, "feature_groups")


def compact_models(detection, directory):
    subsets = ["Top 1", "Top 3", "Top 5", ALL]
    reduced = detection[detection["model"].eq("Logistic")].set_index("features").loc[subsets]
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    fig.subplots_adjust(left=0.15, right=0.91, bottom=0.21, top=0.96)
    positions = np.arange(len(reduced))
    auc_axis(ax, low=min(0.50, reduced["auc_lo"].min() - 0.03))
    for index, row in enumerate(reduced.itertuples()):
        ax.errorbar(row.auc, index, xerr=[[row.auc - row.auc_lo], [row.auc_hi - row.auc]],
                    color=(BLACK if index == 0 else "#7a7a7a"), fmt="o", markersize=7,
                    capsize=4, elinewidth=2, markeredgecolor=BLACK,
                    markerfacecolor=(BLACK if index == 0 else "white"))
        ax.annotate(f"{row.auc:.3f}", xy=(row.auc_hi, index), xytext=(8, 0),
                    textcoords="offset points", va="center", fontweight="bold", fontsize=11)
    ax.set_xlim(ax.get_xlim()[0], 1.035)
    ax.set_yticks(positions, subsets)
    ax.set_ylim(len(positions) - 0.44, -0.50)
    ax.set_xlabel("Speaker-level ROC AUC", labelpad=9)
    save(fig, directory, "compact_models")


def split_audit(results, directory):
    scores = results.pivot(index="model", columns="split", values="auc").loc[list(CLASSIFIERS)]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.21, top=0.80)
    positions = np.arange(len(scores))
    for i, row in enumerate(scores.itertuples()):
        ax.plot([row.Speaker, row.Recording], [i, i], color="#a0a0a0", linewidth=2)
    ax.plot(scores["Speaker"], positions, "o", color=BLACK, markersize=9, label="Speaker split")
    ax.plot(scores["Recording"], positions, "o", color=BLACK, markersize=9,
            markerfacecolor="white", markeredgewidth=1.5, label="Recording split")
    auc_axis(ax, low=0.6)
    ax.set_ylim(len(positions) - 0.50, -0.50)
    ax.set_yticks(positions, scores.index)
    ax.set_xlabel("Recording-level ROC AUC", labelpad=8)
    ax.legend(ncol=2, fontsize=11, loc="lower left", bbox_to_anchor=(-0.028, 1.06),
              columnspacing=1.25, handletextpad=0.25)
    save(fig, directory, "split_audit")


def ppe_distribution(data_dir, directory):
    data, _, codes, labels = detection_data(data_dir / "parkinsons.data")
    ppe = data["PPE"].groupby(codes).mean().to_numpy()
    fig, ax = plt.subplots(figsize=(6.7, 2.5))
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.31, top=0.96)
    rng = np.random.default_rng(347)
    for label, color in ((0, "#777777"), (1, BLACK)):
        values = ppe[labels == label]
        y = label + rng.uniform(-0.16, 0.16, values.size)
        ax.scatter(values, y, color=color, s=30, alpha=0.86, linewidths=0)
        ax.plot([np.median(values)] * 2, [label - 0.29, label + 0.29], color=BLACK, linewidth=2)
    ax.set_yticks([0, 1], ["Controls", "Parkinson’s"])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Mean pitch period entropy per speaker", labelpad=9)
    save(fig, directory, "ppe_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_parkinsons")
    args = parser.parse_args()
    directory = args.results_dir / "figures"
    directory.mkdir(exist_ok=True)
    setup()
    detection = pd.read_csv(args.results_dir / "detection_metrics.csv")
    feature_groups(detection, directory)
    compact_models(detection, directory)
    split_audit(pd.read_csv(args.results_dir / "split_audit.csv"), directory)
    ppe_distribution(args.data_dir, directory)
    print(f"Wrote figures to {directory}")


if __name__ == "__main__":
    main()
