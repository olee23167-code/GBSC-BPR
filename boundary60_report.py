"""Phase and trade-off plots of the original paired profiles."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from boundary60 import METHODS, PHASES, RESULTS
from scale60 import SETS
from scale60_report import SHORT

FIGURES = RESULTS / "figures"
EXHIBIT = ("NC-Soft", "NC-Lean", "NC-Sparse", "NC-Residual", "BPR-NC", "BPR-32", "GB-Anchor", "kNN-SC")


def read():
    with (RESULTS / "boundary60_summary.csv").open(encoding="utf-8", newline="") as file:
        return {(r["dataset"], r["method"]): r for r in csv.DictReader(file)}


def value(data, dataset, method, key):
    return float(data[dataset, method][key])


def save(figure, name):
    figure.savefig(FIGURES / (name + ".png"), dpi=280, bbox_inches="tight")
    plt.close(figure)


def plots():
    data = read()
    methods = ("NC-Soft", "NC-Lean", "NC-Sparse", "NC-Residual", "BPR-NC", "BPR-32", "GB-Anchor")
    names = ("Read", "Feature", "Split", "Graph", "Eigen", "Assign")
    shades = (.96, .83, .7, .57, .44, .31)
    patterns = ("", "///", "...", "xx", "\\\\", "--")
    for datasets, suffix in [(SETS[:2], "1"), (SETS[2:], "2")]:
        fig, axes = plt.subplots(2, 1, figsize=(5.1, 4.25), layout="constrained")
        for title, ax in zip(datasets, axes):
            left = np.zeros(len(methods))
            for phase, name, shade, hatch in zip(PHASES, names, shades, patterns):
                durations = [value(data, title, m, phase+"_mean") for m in methods]
                ax.barh(methods, durations, left=left, color=str(shade), label=name, hatch=hatch,
                        edgecolor="black", linewidth=.3)
                left += durations
            ax.invert_yaxis()
            ax.set_title(title)
            ax.tick_params(labelsize=8)
        axes[0].legend(ncol=3, fontsize=7, frameon=False)
        axes[1].set_xlabel("Mean seconds per phase")
        save(fig, "bpr_phases_" + suffix)

    fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.6), layout="constrained")
    methods = ("NC-Sparse", "BPR-NC", "BPR-32", "GB-Anchor", "kNN-SC")
    markers = ("s", "o", "^", "x", "D")
    for title, ax in zip(SETS, axes.flat):
        base = value(data, title, "NC-Soft", "end_to_end_s_median")
        ax.axhline(0, color="black", linewidth=.6, alpha=.5)
        for m, marker in zip(methods, markers):
            x = base / value(data, title, m, "end_to_end_s_median")
            y = value(data, title, m, "worst_ari_delta")
            ax.scatter(x, y, color="black", s=22, marker=marker, label=m, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=6, frameon=False, ncol=2, loc="best")
    fig.supxlabel("Median speedup vs. NC-Soft")
    fig.supylabel("Worst paired ARI difference")
    save(fig, "bpr_tradeoff")


if __name__ == "__main__":
    plots()
