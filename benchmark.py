"""Reproducible transductive image clustering benchmark."""
import argparse
import csv
import gzip
import json
import platform
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from legacy_gbsc import affinity, aligned_labels, ball_stats, kmeans, spectral

ROOT = Path(__file__).parent
DATASETS = ("Digits", "MNIST", "Fashion-MNIST", "KMNIST")
VARIANTS = {"GBSC": (0., None), "Center": (.5, None), "Local": (0., 7), "CL-GBSC": (.5, 7)}
POINT = ("KMeans", "Ward", "Dense-SC", "kNN-SC")
MAIN = (*POINT, "Prototype-SC", *VARIANTS)


def read_idx(path, dimensions):
    with gzip.open(path, "rb") as stream:
        magic = struct.unpack(">I", stream.read(4))[0]
        shape = struct.unpack(">" + "I" * dimensions, stream.read(4 * dimensions))
        if magic != 2048 + dimensions:
            raise ValueError(f"Unexpected IDX header in {path}")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def data(name):
    if name == "Digits":
        digits = load_digits()
        folder = ROOT / "datasets" / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "digits.npz"
        if not path.exists():
            np.savez_compressed(path, images=digits.images.astype(np.uint8), labels=digits.target)
        with np.load(path) as archive:
            return archive["images"] / 16., archive["labels"]
    folder = ROOT / "datasets" / name
    return (read_idx(folder / "t10k-images-idx3-ubyte.gz", 3) / 255.,
            read_idx(folder / "t10k-labels-idx1-ubyte.gz", 1))


def prepare(images, seed, corruption, amount, raw):
    rng = np.random.default_rng(seed + 4819)
    if corruption == "gaussian":
        images = np.clip(images + rng.normal(0, amount, size=images.shape), 0, 1)
    if corruption == "occlusion":
        images = images.copy()
        width = max(1, round(images.shape[1] * np.sqrt(amount)))
        starts = rng.integers(0, images.shape[1] - width + 1, size=(len(images), 2))
        for image, (row, col) in zip(images, starts):
            image[row:row+width, col:col+width] = 0
    x = images.reshape(len(images), -1)
    return x if raw else PCA(n_components=40, svd_solver="randomized", random_state=seed).fit_transform(x)


def split(x, indices):
    points = x[indices]
    if len(points) <= 1024:
        distances = squareform(pdist(points, "sqeuclidean"))
        first, second = np.unravel_index(distances.argmax(), distances.shape)
        left = distances[:, first] <= distances[:, second]
    else:
        center = points.mean(axis=0, keepdims=True)
        first = cdist(points, center, "sqeuclidean").argmax()
        to_first = cdist(points, points[[first]], "sqeuclidean")[:, 0]
        second = to_first.argmax()
        left = to_first <= cdist(points, points[[second]], "sqeuclidean")[:, 0]
    return indices[left], indices[~left]


def partition_membership(x, minimum):
    def refine(pending, radius_cutoff=None):
        leaves = []
        while pending:
            indices = pending.pop()
            _, radius, dm = ball_stats(x[indices])
            if len(indices) >= 2 * minimum and (radius_cutoff is None or radius > radius_cutoff):
                children = split(x, indices)
                if min(map(len, children)) >= minimum:
                    weighted = sum(len(child) * ball_stats(x[child])[2] for child in children) / len(indices)
                    if radius_cutoff is not None or weighted < dm - 1e-12:
                        pending.extend(children)
                        continue
            leaves.append(indices)
        return leaves

    leaves = refine([np.arange(len(x))])
    radii = [ball_stats(x[indices])[1] for indices in leaves]
    leaves = refine(leaves, 2 * max(np.mean(radii), np.median(radii)))
    owner = np.empty(len(x), dtype=int)
    for index, indices in enumerate(leaves):
        owner[indices] = index
    if not np.array_equal(np.sort(np.concatenate(leaves)), np.arange(len(x))):
        raise RuntimeError("Invalid granular-ball partition.")
    return owner, leaves


def partition(x, minimum):
    owner, leaves = partition_membership(x, minimum)
    stats = [ball_stats(x[indices]) for indices in leaves]
    centers, radii, _ = zip(*stats)
    d = cdist(centers, centers)
    r = np.asarray(radii)
    gap = np.maximum(d - r[:, None] - r[None, :], 0.)
    overlap = np.mean(gap[np.triu_indices(len(leaves), 1)] <= 1e-12)
    return owner, d, gap, overlap


def knn_graph(x):
    distances, indices = NearestNeighbors(n_neighbors=16, n_jobs=1).fit(x).kneighbors()
    scales = np.maximum(distances[:, 6], np.median(distances) * .1 + 1e-12)
    weights = np.exp(-.5 * distances**2 / (scales[:, None] * scales[indices]))
    n = len(x)
    graph = csr_matrix((weights.ravel(), (np.repeat(np.arange(n), indices.shape[1]), indices.ravel())),
                       shape=(n, n))
    return graph.maximum(graph.T)


def sparse_sc(x, seed):
    graph = knn_graph(x)
    n = len(x)
    scale = diags(np.asarray(graph.sum(axis=1)).ravel() ** -.5)
    laplacian = eye(n, format="csr") - scale @ graph @ scale
    rng = np.random.default_rng(seed)
    _, vectors = eigsh(laplacian, k=10, which="SA", tol=1e-7, v0=rng.normal(size=n))
    labels = kmeans(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12), 10, seed)
    return labels, graph.nnz


def fit(x, seed, minimum, names, override=None):
    n = len(x)
    ball_methods = [name for name in names if name in VARIANTS or name == "Prototype-SC"]
    ball_time = 0.
    if ball_methods:
        start = perf_counter()
        owner, center, gap, overlap = partition(x, minimum)
        nodes = len(center)
        ball_time = perf_counter() - start
        if nodes < 10:
            raise ValueError(f"Need at least 10 balls, found {nodes}")
    for name in names:
        start = perf_counter()
        compression_time = 0.
        zero_share = None
        if name == "KMeans":
            labels, graph_nodes, entries = kmeans(x, 10, seed), 0, 0
        elif name == "Ward":
            labels = AgglomerativeClustering(n_clusters=10).fit_predict(x)
            graph_nodes, entries = 0, 0
        elif name == "Dense-SC":
            labels = spectral(affinity(squareform(pdist(x))), 10, seed)
            graph_nodes, entries = n, n * n
        elif name == "kNN-SC":
            labels, entries = sparse_sc(x, seed)
            graph_nodes = n
        elif name == "Prototype-SC":
            model = MiniBatchKMeans(n_clusters=nodes, n_init=3, batch_size=1024, random_state=seed).fit(x)
            prototypes = model.cluster_centers_
            membership = model.labels_
            used, membership = np.unique(membership, return_inverse=True)
            labels = spectral(affinity(cdist(prototypes[used], prototypes[used]), 7), 10, seed)[membership]
            graph_nodes, entries = len(used), len(used) ** 2
        else:
            alpha, neighbors = override if override is not None else VARIANTS[name]
            weights = affinity((1 - alpha) * gap + alpha * center, neighbors)
            labels = spectral(weights, 10, seed)[owner]
            graph_nodes, entries = nodes, nodes * nodes
            zero_share, compression_time = overlap, ball_time
        if len(labels) != n or not np.all((labels >= 0) & (labels < 10)):
            raise RuntimeError(f"Invalid predictions from {name}")
        yield name, labels, perf_counter() - start + compression_time, graph_nodes, entries, zero_share


def run(section, quick, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    seeds = range(1 if quick else 5)
    rng_size = 300 if quick else 2000
    names = DATASETS[:1] if quick else DATASETS
    cases = []
    for name in names:
        n = 1797 if name == "Digits" and not quick else rng_size
        if section == "main":
            cases.extend((name, n, seed, "none", 0., 8, None, MAIN, False) for seed in seeds)
        if section == "robustness":
            for kind, level in [("gaussian", .15), ("gaussian", .30), ("occlusion", .15), ("occlusion", .30)]:
                cases.extend((name, n, seed, kind, level, 8, None,
                              ("KMeans", "kNN-SC", *VARIANTS), False) for seed in seeds if seed < 3)
        if section == "sensitivity" and name in ("MNIST", "Fashion-MNIST"):
            for alpha in (.25, .5, .75, 1.):
                for k in (3, 7, 15):
                    cases.extend((name, n, seed, "none", 0., 8, (alpha, k), ("CL-GBSC",), False)
                                 for seed in seeds if seed < 3)
        if section == "granularity":
            for minimum in (4, 8, 16):
                cases.extend((name, n, seed, "none", 0., minimum, None,
                              ("GBSC", "CL-GBSC"), False) for seed in seeds if seed < 3)
        if section == "features":
            cases.extend((name, n, seed, "none", 0., 8, None,
                          ("KMeans", "kNN-SC", "GBSC", "CL-GBSC"), True) for seed in seeds if seed < 3)
        if section == "scale" and name in ("MNIST", "Fashion-MNIST"):
            for scale_n in (1000, 2000, 5000, 10000):
                methods = ("KMeans", "kNN-SC", "GBSC", "CL-GBSC")
                if scale_n <= 2000:
                    methods = (*methods, "Dense-SC")
                cases.extend((name, scale_n, seed, "none", 0., 8, None, methods, False)
                             for seed in seeds if seed < 3)
    if not cases:
        raise ValueError(f"No cases selected for {section}")
    cache = {}
    previous = None
    file = output / f"{section}.csv"
    for case_index, (name, n, seed, kind, level, minimum, override, methods, raw) in enumerate(cases):
        if name not in cache:
            cache[name] = data(name)
        images, y = cache[name]
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.permutation(len(y))[:n])
        target = y[chosen]
        start = perf_counter()
        x = prepare(images[chosen], seed, kind, level, raw)
        preprocess = perf_counter() - start
        selected = {}
        for method, labels, elapsed, nodes, entries, overlap in fit(x, seed, minimum, methods, override):
            aligned = aligned_labels(target, labels, 10)
            selected[method] = aligned
            alpha, k = override or VARIANTS.get(method, (None, None))
            rows.append(dict(dataset=name, n=n, seed=seed, corruption=kind, severity=level,
                             feature="pixels" if raw else "PCA40", min_ball=minimum, method=method,
                             alpha=alpha, local_k=k, ari=adjusted_rand_score(target, labels),
                             nmi=normalized_mutual_info_score(target, labels), acc=np.mean(target == aligned),
                             seconds=elapsed, preprocess_seconds=preprocess, graph_nodes=nodes,
                             graph_entries=entries, zero_gap_share=overlap))
        if section == "main" and seed == 0:
            np.savez_compressed(output / f"predictions_{name}.npz", indices=chosen, images=images[chosen],
                                y=target, gbsc=selected["GBSC"], proposed=selected["CL-GBSC"])
        if name != previous or case_index == len(cases) - 1:
            print(f"{section}: {case_index + 1}/{len(cases)} {name}", flush=True)
            previous = name
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)
    print(f"{section}: {len(rows)} verified records in {file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sections", nargs="+", choices=("main", "robustness", "sensitivity", "granularity", "features", "scale"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        args.output.mkdir(parents=True, exist_ok=True)
        config = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, os=platform.platform(), processor=platform.processor(),
                      threads=1, quick=args.quick)
        (args.output / "environment.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        for section in args.sections:
            run(section, args.quick, args.output)


if __name__ == "__main__":
    main()
