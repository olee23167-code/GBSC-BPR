"""Paired 60k benchmark for sparse boundary-residual lifting."""
import argparse
import csv
import json
import os
import subprocess
import sys
from statistics import mean, median
from time import perf_counter

from scale60 import ROOT, SETS

METHODS = ("NC-Soft", "NC-Lean", "NC-Sparse", "NC-Residual", "BPR-NC", "BPR-32", "GB-Anchor", "kNN-SC")
PHASES = ("load_s", "feature_s", "partition_s", "graph_s", "spectral_s", "assign_s")
RESULTS = ROOT / "results"
RAW = RESULTS / "boundary60.jsonl"


def cross_projection(owner, neighbors, values, nodes, *, weight_moment=False):
    """Symmetrize with max, then aggregate crossing edges without point CSR."""
    import numpy as np
    from scipy.sparse import csr_matrix, diags

    n = len(owner)
    rows = np.repeat(np.arange(n, dtype=np.int64), neighbors.shape[1])
    cols = neighbors.ravel()
    pair = np.minimum(rows, cols) * n + np.maximum(rows, cols)
    order = np.argsort(pair, kind="stable")
    sorted_pairs = pair[order]
    first = np.r_[0, np.flatnonzero(np.diff(sorted_pairs)) + 1]
    edges = np.maximum.reduceat(values.ravel()[order], first).astype(np.float64)
    positive = edges > 0
    pair = sorted_pairs[first][positive]
    edges = edges[positive]
    left, right = np.divmod(pair, n)
    degree = np.bincount(left, edges, minlength=n) + np.bincount(right, edges, minlength=n)
    ball_left, ball_right = owner[left], owner[right]
    cross = ball_left != ball_right
    a, b, weight = left[cross], right[cross], edges[cross]
    c, d = ball_left[cross], ball_right[cross]
    projection = csr_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[d, c])), shape=(n, nodes))
    cross_degree = np.asarray(projection.sum(axis=1)).ravel()
    diagonal = 2 * np.bincount(ball_left[~cross], edges[~cross], minlength=nodes)
    coarse = csr_matrix((np.r_[weight, weight], (np.r_[c, d], np.r_[d, c])),
                        shape=(nodes, nodes)) + diags(diagonal)
    result = (coarse, projection, degree, cross_degree, 2 * len(edges))
    if weight_moment:
        # Sum squared weights BEFORE grouping neighbors by their target ball.
        sq = edges**2
        moment = np.bincount(left, sq, minlength=n) + np.bincount(right, sq, minlength=n)
        return (*result, moment)
    return result


def eigensolve(coarse, sparse, seed):
    import numpy as np
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    from scale60 import eigenvectors

    if not sparse:
        return eigenvectors(coarse.toarray(), False, seed)[:2]
    degree = np.asarray(coarse.sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Isolated coarse node.")
    scale = 1. / np.sqrt(degree)
    normalizer = diags(scale)
    symmetric = (normalizer @ coarse @ normalizer).astype(np.float64)
    init = np.random.default_rng(seed).normal(size=len(scale))
    _, vectors = eigsh(symmetric, k=10, which="LA", tol=1e-10, ncv=32, v0=init, maxiter=3500)
    return vectors, scale


def anchor_projection(x, leaves):
    """Shared-partition anchor graph inspired by GB-ASC."""
    import numpy as np
    from scipy.sparse import csr_matrix, diags
    from usearch.index import Index

    centers = np.ascontiguousarray([x[leaf].mean(axis=0) for leaf in leaves], dtype=np.float32)
    nodes = len(centers)
    index = Index(ndim=x.shape[1], metric="l2sq", dtype="f32", connectivity=16,
                  expansion_add=64, expansion_search=64)
    index.add(np.arange(nodes), centers, threads=1)
    hits = index.search(x, 5, threads=1)
    dist = np.maximum(np.asarray(hits.distances, dtype=np.float64), 0)
    # Adaptive neighbor weights use the fifth distance as their local cutoff.
    weights = np.maximum(dist[:, 4, None] - dist[:, :4], 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    anchor = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(x)), 4), hits.keys[:, :4].ravel())),
                        shape=(len(x), nodes))
    degree = np.asarray(anchor.sum(axis=0)).ravel()
    inverse = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    normalized = anchor @ diags(inverse)
    return normalized, (normalized.T @ normalized).tocsr()


def fit(x, method, seed, times):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    from benchmark import kmeans, partition_membership
    from scale60 import fit as reference_fit, knn_graph, neighbor_weights, normalize

    if method in ("NC-Soft", "kNN-SC"):
        labels, nodes, entries, point_edges, _, neighbors = reference_fit(x, method, seed, times)
        return labels, nodes, entries, point_edges, None, neighbors

    t = perf_counter()
    owner, leaves = partition_membership(x, 8)
    nodes = len(leaves)
    times["partition_s"] = perf_counter() - t
    t = perf_counter()
    if method == "GB-Anchor":
        lift, gram = anchor_projection(x, leaves)
        times["graph_s"] = perf_counter() - t
        t = perf_counter()
        start = np.random.default_rng(seed).normal(size=nodes)
        values, vectors = eigsh(gram, k=10, which="LA", tol=1e-10, v0=start)
        times["spectral_s"] = perf_counter() - t
        t = perf_counter()
        embedding = (lift @ vectors) / np.sqrt(np.maximum(values, 1e-12))
        labels = kmeans(normalize(embedding), 10, seed)
        times["assign_s"] = perf_counter() - t
        return labels, nodes, gram.nnz, 0, lift.nnz, None

    residual = method in ("NC-Residual", "BPR-NC", "BPR-32")
    sparse = method in ("NC-Sparse", "BPR-NC", "BPR-32")
    if residual:
        neighbors, values = neighbor_weights(x, 32 if method == "BPR-32" else 64)
        coarse, projection, degree, cross_degree, point_edges = cross_projection(owner, neighbors, values, nodes)
        retained = projection.nnz
    else:
        point_graph, neighbors = knn_graph(x)
        z = csr_matrix((np.ones(len(x)), (np.arange(len(x)), owner)), shape=(len(x), nodes))
        coarse = (z.T @ point_graph @ z).tocsr()
        point_edges = retained = point_graph.nnz
    times["graph_s"] = perf_counter() - t
    t = perf_counter()
    vectors, factor = eigensolve(coarse, sparse, seed)
    times["spectral_s"] = perf_counter() - t
    t = perf_counter()
    coordinates = factor[:, None] * vectors
    lifted = coordinates[owner]
    if residual:
        correction = projection @ coordinates
        correction -= cross_degree[:, None] * lifted
        lifted += (.5 / degree)[:, None] * correction
    else:
        degree = np.asarray(point_graph.sum(axis=1)).ravel()
        lifted = .5 * lifted + .5 * (point_graph @ lifted) / degree[:, None]
    labels = kmeans(normalize(lifted), 10, seed)
    times["assign_s"] = perf_counter() - t
    return labels, nodes, coarse.nnz if sparse else nodes ** 2, point_edges, retained, neighbors


def worker(dataset, seed, method, size, fitter=fit, label_directory="boundary60_labels"):
    import numpy as np
    import psutil
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from threadpoolctl import threadpool_limits
    from scale60 import features, load_case, recall_at_16
    from benchmark import aligned_labels

    times = dict.fromkeys(PHASES, 0.)
    process = psutil.Process()
    start_peak = process.memory_info().peak_wset
    with threadpool_limits(limits=1):
        start = perf_counter()
        images, target, indices = load_case(dataset, size, seed)
        times["load_s"] = perf_counter() - start
        section = perf_counter()
        x = features(images, indices, seed)
        del images
        times["feature_s"] = perf_counter() - section
        labels, nodes, entries, edges, retained, neighbors = fitter(x, method, seed, times)
        elapsed = perf_counter() - start
        peak = process.memory_info().peak_wset
        if len(labels) != size or not np.all((0 <= labels) & (labels < 10)):
            raise RuntimeError("Invalid cluster labels")
        if size == 60000:
            predictions = RESULTS / label_directory
            predictions.mkdir(exist_ok=True)
            np.save(predictions / f"{dataset}_{seed}_{method}.npy", labels.astype(np.uint8), allow_pickle=False)
        print(json.dumps(dict(
            dataset=dataset, n=size, seed=seed, method=method, **times,
            end_to_end_s=elapsed, peak_mib=peak / 2**20, startup_peak_mib=start_peak / 2**20,
            ari=adjusted_rand_score(target, labels), nmi=normalized_mutual_info_score(target, labels),
            acc=float(np.mean(target == aligned_labels(target, labels, 10))), graph_nodes=nodes,
            graph_entries=entries, point_edges=edges, retained_entries=retained,
            recall_at_16=(recall_at_16(x, neighbors, seed) if method in ("BPR-NC", "BPR-32", "kNN-SC") else None),
        ), allow_nan=False), flush=True)


def records():
    return [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()] if RAW.exists() else []


def check_identity():
    """Check asymmetric edges, empty cross rows, and competing directed weights."""
    import numpy as np
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(2026)
    errors = []
    for _ in range(12):
        n, nodes = 64, 8
        owner = np.repeat(np.arange(nodes), n // nodes)
        neighbors = np.array([rng.choice(np.r_[:i, i+1:n], size=5, replace=False) for i in range(n)])
        neighbors[:8] = np.array([np.r_[:i, i+1:8][:5] for i in range(8)])
        values = rng.uniform(.05, 1., size=neighbors.shape)
        values[8:, :] *= neighbors[8:] >= 8
        directed = csr_matrix((values.ravel(), (np.repeat(np.arange(n), 5), neighbors.ravel())), shape=(n,n))
        w = directed.maximum(directed.T)
        w.eliminate_zeros()
        z = csr_matrix((np.ones(n), (np.arange(n), owner)), shape=(n,nodes))
        a, projection, degree, cross, entries = cross_projection(owner, neighbors, values, nodes)
        coordinates = rng.normal(size=(nodes, 6))
        h = coordinates[owner]
        original = .5 * h + .5 * (w @ h) / np.asarray(w.sum(axis=1))
        projected = h + .5 * ((projection @ coordinates) - cross[:, None] * h) / degree[:, None]
        np.testing.assert_allclose(a.toarray(), (z.T @ w @ z).toarray(), atol=1e-12)
        np.testing.assert_allclose(projected, original, atol=1e-12)
        assert w.nnz == entries and np.all(cross[:8] == 0)
        errors.append(np.max(np.abs(original - projected)))
    result = dict(graphs=len(errors), max_absolute_lifting_error=float(max(errors)),
                  absolute_tolerance=1e-12)
    (RESULTS / "boundary60_identity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


def plan(datasets=SETS, seeds=(0, 1), methods=METHODS):
    return [(d, s, m) for d in datasets for s in seeds for m in methods]


def run(datasets, seeds, methods):
    RESULTS.mkdir(exist_ok=True)
    finished = {(r["dataset"], r["seed"], r["method"]) for r in records()}
    env = os.environ.copy()
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"), "1"))
    targets = plan(datasets, seeds, methods)
    for i, (dataset, seed, method) in enumerate(targets, 1):
        if (dataset, seed, method) in finished:
            continue
        args = [sys.executable, __file__, "--worker", dataset, str(seed), method, "60000"]
        result = subprocess.run(args, env=env, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=600)
        if result.returncode:
            raise RuntimeError(f"{dataset}/{seed}/{method}:\n{result.stderr}")
        row = json.loads(result.stdout.strip().splitlines()[-1])
        with RAW.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{i}/{len(targets)} {dataset} seed {seed} {method}: "
              f"ARI {row['ari']:.4f}, {row['end_to_end_s']:.2f}s, {row['peak_mib']:.0f} MiB", flush=True)


def summarize():
    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    rows = records()
    keys = [(r["dataset"], r["seed"], r["method"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(plan()):
        raise ValueError(f"Coverage mismatch. {len(keys)} records. Missing: {set(plan())-set(keys)}")
    predictions = RESULTS / "boundary60_labels"
    for row in rows:
        dataset, seed, method = row["dataset"], row["seed"], row["method"]
        path_stem = f"{dataset}_{seed}_"
        reference = np.load(predictions / (path_stem + "NC-Soft.npy"), allow_pickle=False)
        labels = np.load(predictions / (path_stem + method + ".npy"), allow_pickle=False)
        row["ari_agreement"] = adjusted_rand_score(reference, labels)
        if (row["n"] != 60000 or len(labels) != row["n"] or row["end_to_end_s"] <= 0
                or sum(row[p] for p in PHASES) > row["end_to_end_s"] + 1e-6
                or not 0 < row["startup_peak_mib"] <= row["peak_mib"]
                or not -1 <= row["ari"] <= 1 or not 0 <= row["acc"] <= 1 or not 0 <= row["nmi"] <= 1):
            raise ValueError(f"Invalid metrics {row}")
    summaries = []
    for dataset in SETS:
        ref = {r["seed"]: r for r in rows if r["dataset"] == dataset and r["method"] == "NC-Soft"}
        for method in METHODS:
            group = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            summary = dict(dataset=dataset, method=method, trials=len(group))
            for metric in ("ari", "nmi", "acc", "ari_agreement", "graph_nodes", "graph_entries",
                           "retained_entries", "point_edges", "recall_at_16", *PHASES):
                values = [r[metric] for r in group if r[metric] is not None]
                summary[metric + "_mean"] = mean(values) if values else None
            summary["end_to_end_s_median"] = median(r["end_to_end_s"] for r in group)
            summary["peak_mib_max"] = max(r["peak_mib"] for r in group)
            summary["worst_ari_delta"] = min(r["ari"] - ref[r["seed"]]["ari"] for r in group)
            summaries.append(summary)
    for filename, table in [("boundary60_runs.csv", rows), ("boundary60_summary.csv", summaries)]:
        with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"Verified {len(rows)} paired profiles and prediction files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SETS, default=SETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1), default=(0, 1))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--check-identity", action="store_true")
    args = parser.parse_args()
    if args.worker:
        name, seed, method, size = args.worker
        worker(name, int(seed), method, int(size))
    elif args.summarize:
        summarize()
    elif args.check_identity:
        check_identity()
    else:
        run(args.datasets, args.seeds, args.methods)


if __name__ == "__main__":
    main()
