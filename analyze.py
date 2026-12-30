"""Validate result coverage, summarize replicates, and draw paper figures."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = ("ari", "nmi", "acc", "seconds", "graph_nodes", "graph_entries", "zero_gap_share")
EXPECTED = {"main": 180, "robustness": 288, "sensitivity": 72, "granularity": 72,
            "features": 48, "scale": 108, "neighborhood": 88}
DATASETS = ("Digits", "MNIST", "Fashion-MNIST", "KMNIST")


def read(section):
    with (RESULTS / f"{section}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def avg(rows, key):
    return mean(float(row[key]) for row in rows)


def aggregate(section):
    rows = read(section)
    if len(rows) != EXPECTED[section]:
        raise ValueError(f"{section}: {len(rows)} rows instead of {EXPECTED[section]}")
    keys = ("dataset", "method", "n", "corruption", "severity", "feature", "min_ball", "alpha", "local_k")
    if len(grouped(rows, (*keys, "seed"))) != len(rows):
        raise ValueError(f"Duplicate runs in {section}")
    summary = []
    for group_key, group in grouped(rows, keys).items():
        entry = dict(zip(keys, group_key))
        entry["runs"] = len(group)
        for metric in METRICS:
            values = [float(row[metric]) for row in group if row[metric] != ""]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {metric} in {section}")
            entry[metric + "_mean"] = mean(values) if values else ""
            entry[metric + "_sd"] = stdev(values) if len(values) > 1 else ""
            if metric == "seconds":
                entry["seconds_median"] = median(values)
        summary.append(entry)
    with (RESULTS / f"{section}_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def finish(figure, name):
    figure.savefig(FIGURES / (name + ".png"), dpi=280, bbox_inches="tight")
    plt.close(figure)


def robustness():
    rows = grouped(read("robustness"), ("dataset", "corruption", "severity", "method"))
    clean = grouped(read("main"), ("dataset", "method"))
    clean = {key: [r for r in group if int(r["seed"]) < 3] for key, group in clean.items()}
    methods = ("GBSC", "Center", "CL-GBSC", "kNN-SC")
    styles = (("o", ":"), ("s", "--"), ("^", "-"), ("x", "-."))
    for kind in ("gaussian", "occlusion"):
        figure, axes = plt.subplots(2, 2, figsize=(5.4, 4.1), sharey=True, layout="constrained")
        for axis, name in zip(axes.flat, DATASETS):
            for method, (marker, linestyle) in zip(methods, styles):
                ys = [avg(clean[(name, method)], "ari")]
                ys += [avg(rows[(name, kind, s, method)], "ari") for s in ("0.15", "0.3")]
                axis.plot([0, .15, .30], ys, color="black", marker=marker, linestyle=linestyle, label=method)
            axis.set_title(name)
            axis.set_xticks([0, .15, .30])
            axis.set_ylim(0, 1)
            axis.grid(alpha=.18)
        figure.supylabel("Adjusted Rand index")
        figure.supxlabel("Gaussian standard deviation" if kind == "gaussian" else "Nominal occluded area fraction")
        axes[0, 0].legend(fontsize=7, frameon=False, loc="best")
        finish(figure, kind)


def sensitivity():
    rows = grouped(read("sensitivity"), ("dataset", "alpha", "local_k"))
    figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True, layout="constrained")
    for axis, name in zip(axes, ("MNIST", "Fashion-MNIST")):
        for k, symbol in zip(("3", "7", "15"), ("s", "o", "^")):
            grid = (.25, .5, .75, 1.)
            axis.plot(grid, [avg(rows[name, str(a), k], "ari") for a in grid],
                      color="black", marker=symbol, label=f"k={k}")
        axis.set_xticks(grid)
        axis.set_title(name)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    figure.supxlabel("Center-distance mixing coefficient")
    figure.supylabel("ARI")
    finish(figure, "sensitivity")


def scaling():
    rows = grouped(read("scale"), ("dataset", "n", "method"))
    figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.8), sharey=True, layout="constrained")
    for axis, name in zip(axes, ("MNIST", "Fashion-MNIST")):
        for method, marker in zip(("KMeans", "Dense-SC", "kNN-SC", "GBSC", "CL-GBSC"), ("o", "x", "^", "v", "s")):
            sizes = [size for size in (1000, 2000, 5000, 10000) if (name, str(size), method) in rows]
            timings = [median(float(r["seconds"]) for r in rows[(name, str(size), method)]) for size in sizes]
            axis.loglog(sizes, timings, marker=marker, color="black", label=method, alpha=.72)
        axis.set_title(name)
        axis.set_xticks([1000, 2000, 5000, 10000], ["1k", "2k", "5k", "10k"])
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=7)
    figure.supxlabel("Images")
    figure.supylabel("Median fit time (s)")
    finish(figure, "scale")


def examples():
    figure, axes = plt.subplots(4, 6, figsize=(5.3, 3.8), layout="constrained")
    for row, name in enumerate(DATASETS):
        with np.load(RESULTS / f"predictions_{name}.npz") as sample:
            for col, index in enumerate(range(6)):
                axis = axes[row, col]
                axis.imshow(sample["images"][index], cmap="gray", vmin=0, vmax=1)
                axis.set_title(f'{sample["y"][index]}/{sample["gbsc"][index]}/{sample["proposed"][index]}', fontsize=8)
                axis.set_xticks([])
                axis.set_yticks([])
            axes[row, 0].set_ylabel(name, fontsize=8)
    finish(figure, "examples")


def main():
    FIGURES.mkdir(exist_ok=True)
    for section in EXPECTED:
        aggregate(section)
    robustness()
    sensitivity()
    scaling()
    examples()


if __name__ == "__main__":
    main()
