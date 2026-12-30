"""Supplementary plots for structural anchors."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anchor60 import METHODS, PHASES, RESULTS
from scale60 import SETS
from scale60_report import SHORT

FIGURES = RESULTS / "figures"


def read():
    with (RESULTS / "anchor60_summary.csv").open(encoding="utf-8", newline="") as stream:
        return {(r["dataset"], r["method"]): r for r in csv.DictReader(stream)}


def number(results, name, method, field):
    return float(results[name, method][field])


def save(fig, name):
    fig.savefig(FIGURES / (name + ".png"), dpi=280, bbox_inches="tight")
    plt.close(fig)


def plots():
    data = read()
    variants = ("Shape-Anchor", "Pool-Anchor", "Structure-Anchor", "Gated-Anchor")
    positions = np.arange(len(SETS))
    fig, ax = plt.subplots(figsize=(5.3, 3.0), layout="constrained")
    for i, (method, shade, hatch) in enumerate(zip(variants, (".85", ".63", ".42", ".25"), ("", "///", "xx", ".."))):
        changes = [number(data, name, method, "mean_delta_ari") for name in SETS]
        ax.bar(positions + .17 * (i - 1.5), changes, width=.17, color=shade, hatch=hatch,
               edgecolor="black", linewidth=.5, label=method)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(positions, [SHORT[d] for d in SETS], fontsize=9)
    ax.set_ylabel("Mean paired ARI change vs. GB-Anchor")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=.2, axis="y")
    save(fig, "anchor60_ari")

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.3), layout="constrained", sharey=True)
    labels = ("Read", "Feature", "Split", "Graph", "Eigen", "Assign")
    patterns = ("", "///", "..", "xx", "\\\\", "--")
    for name, ax in zip(SETS, axes.flat):
        left = np.zeros(len(METHODS))
        for i, (phase, label, hatch) in enumerate(zip(PHASES, labels, patterns)):
            values = [number(data, name, m, phase + "_mean") for m in METHODS]
            ax.barh(METHODS, values, left=left, label=label, color=str(.93 - .10*i),
                    edgecolor="black", linewidth=.25, hatch=hatch)
            left += values
        ax.set_title(name, fontsize=9)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(alpha=.15, axis="x")
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(ncol=3, fontsize=6, frameon=False)
    fig.supxlabel("Mean phase time (s)")
    save(fig, "anchor60_phases")


if __name__ == "__main__":
    plots()
