"""Supplemental test of neighborhood-preserving ball graphs and soft back-projection."""
import csv
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from benchmark import DATASETS, ROOT, aligned_labels, data, knn_graph, kmeans, partition, prepare


def coarse_vectors(weights):
    degree = weights.sum(axis=1)
    if (degree <= 0).any():
        raise ValueError("Isolated coarse node.")
    scale = 1 / np.sqrt(degree)
    laplacian = np.eye(len(weights)) - scale[:, None] * weights * scale[None, :]
    _, vectors = eigh(laplacian, subset_by_index=(0, 9))
    # Convert normalized-Laplacian coordinates to random-walk coordinates.
    return scale[:, None] * vectors


def cluster(x, seed):
    start = perf_counter()
    owner, _, gap, overlap = partition(x, 8)
    n, nodes = len(x), len(gap)
    neighbors = knn_graph(x)
    membership = csr_matrix((np.ones(n), (np.arange(n), owner)), shape=(n, nodes))
    weights = (membership.T @ neighbors @ membership).toarray()
    vectors = coarse_vectors(weights)
    lifted = vectors[owner]
    setup = perf_counter() - start
    for name in ("NC-Hard", "NC-Soft"):
        start = perf_counter()
        if name == "NC-Hard":
            embedding = vectors
        else:
            degrees = np.asarray(neighbors.sum(axis=1)).ravel()
            embedding = .5 * lifted + .5 * ((neighbors @ lifted) / degrees[:, None])
        embedding = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
        labels = kmeans(embedding, 10, seed)
        if name == "NC-Hard":
            labels = labels[owner]
        yield name, labels, setup + perf_counter() - start, nodes, neighbors.nnz, overlap


def main():
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with (results / "neighborhood.tmp").open("w", encoding="utf-8", newline="") as stream:
        fields = ("dataset", "n", "seed", "corruption", "severity", "feature", "min_ball", "method",
                  "alpha", "local_k", "ari", "nmi", "acc", "seconds", "preprocess_seconds",
                  "graph_nodes", "graph_entries", "point_graph_entries", "zero_gap_share")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name in DATASETS:
            images, labels = data(name)
            n = 1797 if name == "Digits" else 2000
            for kind, severity in (("none", 0.), ("gaussian", .30), ("occlusion", .30)):
                for seed in range(5 if kind == "none" else 3):
                    chosen = np.sort(np.random.default_rng(seed).permutation(len(labels))[:n])
                    y = labels[chosen]
                    start = perf_counter()
                    x = prepare(images[chosen], seed, kind, severity, False)
                    preprocess = perf_counter() - start
                    for method, predicted, elapsed, nodes, edges, overlap in cluster(x, seed):
                        writer.writerow(dict(dataset=name, n=n, seed=seed, corruption=kind,
                                             severity=severity, feature="PCA40", min_ball=8, method=method,
                                             ari=adjusted_rand_score(y, predicted),
                                             nmi=normalized_mutual_info_score(y, predicted),
                                             acc=np.mean(y == aligned_labels(y, predicted, 10)),
                                             seconds=elapsed, preprocess_seconds=preprocess, graph_nodes=nodes,
                                             graph_entries=nodes ** 2, point_graph_entries=edges,
                                             zero_gap_share=overlap))
            stream.flush()
            print("neighborhood:", name, flush=True)
    (results / "neighborhood.tmp").replace(results / "neighborhood.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
