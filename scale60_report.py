"""Scale curves and CIFAR-10 examples."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scale60 import CORE, ROOT, SETS, SIZES

FIG = ROOT / "results" / "figures"
SHORT = {"MNIST": "MNIST", "Fashion-MNIST": "Fashion", "KMNIST": "KMNIST", "CIFAR-10": "CIFAR-10"}
METHODS = ("GBSC", "Center", "Local", "CL-GBSC", "NC-Hard", "NC-Soft", "kNN-SC", "KMeans", "Prototype-SC")
CURVES = ("GBSC", "CL-GBSC", "NC-Soft", "kNN-SC", "KMeans")
MARKERS = ("o", "v", "s", "x", "^")
PHASES = ("load_s", "feature_s", "partition_s", "graph_s", "spectral_s", "assign_s")
PHASE_NAMES = ("Data read", "Feature", "Ball split", "Graph", "Eigen", "Assign")
HATCHES = ("", "///", "\\\\", "xxx", "...", "---")


def summary():
    path = ROOT / "results" / "scale60_summary.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(row["dataset"], int(row["n"]), row["method"]): row for row in rows}


def save(figure, name):
    figure.savefig(FIG / (name + ".png"), dpi=260, bbox_inches="tight")
    plt.close(figure)


def plot_size(table, dataset):
    fig, axes = plt.subplots(3, 1, figsize=(5.05, 5.0), sharex=True, layout="constrained")
    measures = ("ari_mean", "end_to_end_s_median", "peak_mib_max")
    labels = ("ARI", "End-to-end seconds", "Peak working set (MiB)")
    for axis, metric, label in zip(axes, measures, labels):
        for method, marker, line in zip(CURVES, MARKERS, ("--", "-", "-", ":", "-.")):
            values = [float(table[dataset, n, method][metric]) for n in SIZES]
            axis.plot(SIZES, values, marker=marker, linestyle=line, color="black", lw=1.2, label=method)
        axis.set_ylabel(label)
        axis.grid(alpha=.20)
    axes[1].set_yscale("log")
    axes[2].set_xticks(SIZES, ["2k", "10k", "30k", "60k"])
    axes[2].set_xlabel("Images")
    axes[0].legend(ncol=2, frameon=False, fontsize=7, loc="best")
    save(fig, "scale60_" + dataset)


def plot_stages(table, dataset):
    names = ("KMeans", "kNN-SC", "GBSC", "CL-GBSC", "NC-Hard", "NC-Soft", "Prototype-SC")
    fig, axis = plt.subplots(figsize=(5.1, 2.9), layout="constrained")
    left = np.zeros(len(names))
    for i, (metric, label, hatch) in enumerate(zip(PHASES, PHASE_NAMES, HATCHES)):
        values = [float(table[dataset, 60000, method][metric + "_mean"]) for method in names]
        axis.barh(names, values, left=left, color=str(.93 - i * .085), hatch=hatch,
                  label=label, edgecolor="black", linewidth=.3)
        left += values
    axis.invert_yaxis()
    axis.set_xlabel("Mean elapsed seconds per phase")
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.2), frameon=False, fontsize=8)
    save(fig, "stages60_" + dataset)


def plot_cross(table):
    fig, axes = plt.subplots(2, 2, figsize=(5.25, 4.4), sharey=False, layout="constrained")
    for dataset, axis in zip(SETS, axes.flat):
        for method, marker in zip(CURVES, MARKERS):
            row = table[dataset, 60000, method]
            axis.scatter(float(row["peak_mib_max"]), float(row["ari_mean"]),
                         marker=marker, label=method, color="black")
        axis.set_title(dataset, fontsize=9)
        axis.grid(alpha=.20)
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.supxlabel("Peak working set (MiB)")
    fig.supylabel("ARI")
    save(fig, "scale60_pareto")


def plot_cifar():
    folder = ROOT / "datasets" / "CIFAR-10"
    images = np.load(folder / "images.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    picks = [int(np.flatnonzero(labels == c)[0]) for c in range(10)]
    classes = ("Plane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")
    modes = ("CL-GBSC", "NC-Soft", "kNN-SC")
    matrix = np.zeros((len(modes), 10, 10), dtype=float)
    chosen = []
    for method, conf in zip(modes, matrix):
        with np.load(ROOT / "results" / f"scale60_CIFAR_{method}.npz") as predictions:
            np.add.at(conf, (predictions["y"], predictions["labels"]), 1)
            conf /= conf.sum(axis=1, keepdims=True)
            selected = np.searchsorted(predictions["indices"], picks)
            chosen.append(predictions["labels"][selected])
    fig, axes = plt.subplots(2, 5, figsize=(5.2, 2.65), layout="constrained")
    for c, axis in enumerate(axes.flat):
        axis.imshow(images[picks[c]].transpose(1, 2, 0))
        axis.set_title(classes[c] + "\n" + "/".join(str(row[c]) for row in chosen), fontsize=7)
        axis.axis("off")
    save(fig, "scale60_cifar_examples")
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 2.1), layout="constrained")
    maximum = matrix.max()
    for method, conf, axis in zip(modes, matrix, axes):
        artist = axis.imshow(conf, cmap="Greys", vmin=0, vmax=maximum)
        axis.set_title(method, fontsize=8)
        axis.set_xticks([0, 4, 9])
        axis.set_yticks([0, 4, 9])
    fig.supxlabel("Matched cluster")
    fig.supylabel("True class")
    fig.colorbar(artist, ax=axes, shrink=.63)
    save(fig, "scale60_cifar_confusion")


def plots():
    table = summary()
    FIG.mkdir(exist_ok=True)
    for dataset in SETS:
        plot_size(table, dataset)
        plot_stages(table, dataset)
    plot_cross(table)
    plot_cifar()


if __name__ == "__main__":
    plots()
