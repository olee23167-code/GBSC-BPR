"""Structure-aware granular-ball anchor graph and paired 60k ablations."""
import argparse
import csv
import json
import os
import subprocess
import sys
from statistics import mean, median
from time import perf_counter

from boundary60 import PHASES, RESULTS, fit as original_fit, worker
from scale60 import SETS

METHODS = ("GB-Anchor", "BPR-NC", "Shape-Anchor", "Pool-Anchor", "Structure-Anchor", "Gated-Anchor")
RAW = RESULTS / "anchor60.jsonl"
SHRINKAGE = .25
POOL = .25
LABEL_DIR = "anchor60_labels"


def shape_anchor(x, leaves):
    import numpy as np
    from scipy.sparse import csr_matrix, diags
    from usearch.index import Index

    centers = np.ascontiguousarray([x[leaf].mean(axis=0) for leaf in leaves], dtype=np.float32)
    axis_variance = np.asarray([x[leaf].var(axis=0) for leaf in leaves])
    local_scale = np.maximum(axis_variance.mean(axis=1, keepdims=True), 1e-12)
    precision = 1 / (1 - SHRINKAGE + SHRINKAGE * axis_variance / local_scale)
    precision /= precision.mean(axis=1, keepdims=True)
    nodes = len(centers)
    index = Index(ndim=x.shape[1], metric="l2sq", dtype="f32", connectivity=16,
                  expansion_add=64, expansion_search=64)
    index.add(np.arange(nodes), centers, threads=1)
    candidates = np.asarray(index.search(x, 5, threads=1).keys, dtype=np.int64)
    if (candidates < 0).any() or (candidates >= nodes).any():
        raise RuntimeError("Invalid anchor candidates")
    distances = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, len(x), 2048):
        stop = min(start + 2048, len(x))
        chosen = candidates[start:stop]
        displacement = x[start:stop, None, :] - centers[chosen]
        distances[start:stop] = np.sum(displacement**2 * precision[chosen], axis=2)
    order = np.argsort(distances, axis=1, kind="stable")
    ranked = np.take_along_axis(candidates, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    weights = np.maximum(distances[:, 4, None] - distances[:, :4], 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    anchor = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(x)), 4), ranked[:, :4].ravel())),
                        shape=(len(x), nodes))
    degree = np.asarray(anchor.sum(axis=0)).ravel()
    inverse = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    normalized = anchor @ diags(inverse)
    return normalized, (normalized.T @ normalized).tocsr()


def pool_operator(lift, gram, owner, nodes, strength=POOL, gated=False):
    """Add the Gram of size-normalized, within-ball mean anchor profiles."""
    import numpy as np
    from scipy.sparse import csr_matrix
    counts = np.bincount(owner, minlength=nodes)
    collector = csr_matrix((1 / np.sqrt(counts[owner]), (owner, np.arange(len(owner)))),
                           shape=(nodes, len(owner)))
    pooled = collector @ lift
    if gated:
        profile_energy = np.asarray(lift.power(2).sum(axis=1)).ravel()
        ball_energy = np.bincount(owner, profile_energy, minlength=nodes)
        common_energy = np.asarray(pooled.power(2).sum(axis=1)).ravel()
        coherence = np.divide(common_energy, ball_energy,
                              out=np.zeros_like(ball_energy), where=ball_energy > 0)
        # Identical profiles attain one. A ball below 0.5 receives no smoothing.
        strengths = strength * np.clip(2 * coherence - 1, 0, 1) ** 2
        gram = (lift.T @ lift.multiply((1 - strengths[owner])[:, None]) +
                pooled.T @ pooled.multiply(strengths[:, None])).tocsr()
    else:
        strengths = np.full(nodes, strength)
        gram = (1 - strength) * gram + strength * (pooled.T @ pooled)
    return gram, collector, pooled, np.sqrt(1 - strengths)


def fit(x, method, seed, times):
    import numpy as np
    from scipy.sparse.linalg import eigsh
    from benchmark import kmeans, partition_membership
    from boundary60 import anchor_projection
    from scale60 import normalize

    if method in ("GB-Anchor", "BPR-NC"):
        return original_fit(x, method, seed, times)
    t = perf_counter()
    owner, leaves = partition_membership(x, 8)
    nodes = len(leaves)
    times["partition_s"] = perf_counter() - t
    t = perf_counter()
    shape = method in ("Shape-Anchor", "Structure-Anchor", "Gated-Anchor")
    pool = method in ("Pool-Anchor", "Structure-Anchor", "Gated-Anchor")
    lift, gram = shape_anchor(x, leaves) if shape else anchor_projection(x, leaves)
    if pool:
        gram, collector, pooled, roots = pool_operator(lift, gram, owner, nodes, gated=method == "Gated-Anchor")
    times["graph_s"] = perf_counter() - t
    t = perf_counter()
    initial = np.random.default_rng(seed).normal(size=nodes)
    values, vectors = eigsh(gram, k=10, which="LA", tol=1e-10, v0=initial)
    times["spectral_s"] = perf_counter() - t
    t = perf_counter()
    embedding = lift @ vectors
    retained = lift.nnz
    if pool:
        # Because the within-ball averaging operator is a projector, this is its exact square root blend.
        root = roots[owner, None] if method == "Gated-Anchor" else roots[0]
        embedding = root * embedding + (1 - root) * (collector.T @ (pooled @ vectors))
        retained += pooled.nnz
    embedding /= np.sqrt(np.maximum(values, 1e-12))
    labels = kmeans(normalize(embedding), 10, seed)
    times["assign_s"] = perf_counter() - t
    return labels, nodes, gram.nnz, 0, retained, None


def verify_pool():
    """Verify the projected Gram and its square-root lifting on a fixed small model."""
    import numpy as np
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(16)
    m, n = 6, 36
    owner = np.repeat(np.arange(m), n // m)
    q = rng.random((n, m))
    q[q < .4] = 0
    q = csr_matrix(q)
    errors = {}
    for gated in (False, True):
        g, c, cq, roots = pool_operator(q, q.T @ q, owner, m, gated=gated)
        root = roots[owner, None]
        projected = q.multiply(root) + (c.T @ cq).multiply(1 - root)
        expected = projected.T @ projected
        np.testing.assert_allclose(expected.toarray(), g.toarray(), atol=1e-12, rtol=0)
        errors["gated" if gated else "uniform"] = float(np.max(np.abs(expected.toarray() - g.toarray())))
    error = max(errors.values())
    (RESULTS / "anchor60_identity.json").write_text(
        json.dumps(dict(max_absolute_error=error, modes=errors, tolerance=1e-12,
                        shape_shrinkage=SHRINKAGE, pooling_weight=POOL), indent=2), encoding="utf-8")
    print(f"Gram identity absolute error: {error:.3e}", flush=True)


def plan():
    # Counterbalance method order between the two fixed seeds.
    return [(d, s, m) for d in SETS for s in (0, 1) for m in (METHODS if s == 0 else METHODS[::-1])]


def records():
    if not RAW.exists():
        return []
    return [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()]


def run():
    done = {(r["dataset"], r["seed"], r["method"]) for r in records()}
    env = os.environ.copy()
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"), "1"))
    cases = plan()
    for index, (dataset, seed, method) in enumerate(cases, 1):
        if (dataset, seed, method) in done:
            continue
        args = [sys.executable, __file__, "--worker", dataset, str(seed), method, "60000"]
        response = subprocess.run(args, env=env, capture_output=True, encoding="utf-8",
                                  errors="replace", timeout=600)
        if response.returncode:
            raise RuntimeError(f"{dataset}/{seed}/{method}:\n{response.stderr}")
        row = json.loads(response.stdout.strip().splitlines()[-1])
        with RAW.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{index}/{len(cases)} {dataset} seed {seed} {method}: ARI={row['ari']:.5f}, "
              f"{row['end_to_end_s']:.2f}s, {row['peak_mib']:.0f} MiB", flush=True)


def summarize():
    import numpy as np
    from sklearn.metrics import adjusted_rand_score

    rows = records()
    keys = {(r["dataset"], r["seed"], r["method"]) for r in rows}
    if len(keys) == len(rows) and keys == {case for case in plan() if case[2] != "Gated-Anchor"}:
        print("The original 40 runs are complete. Run anchor60.py again for the eight gated profiles.", flush=True)
        return
    if len(keys) != len(rows) or keys != set(plan()):
        raise ValueError(f"Expected the fixed paired plan, found {len(rows)} records. Missing: {set(plan())-keys}")
    label_root = RESULTS / LABEL_DIR
    for r in rows:
        filename = f"{r['dataset']}_{r['seed']}_"
        labels = np.load(label_root / (filename + r["method"] + ".npy"), allow_pickle=False)
        reference = np.load(label_root / (filename + "GB-Anchor.npy"), allow_pickle=False)
        r["anchor_partition_agreement"] = adjusted_rand_score(reference, labels)
        if (r["n"] != 60000 or labels.shape != (60000,)
                or not 0 < r["startup_peak_mib"] <= r["peak_mib"]
                or not 0 < r["end_to_end_s"] or sum(r[key] for key in PHASES) > r["end_to_end_s"] + 1e-6
                or not -1 <= r["ari"] <= 1 or not 0 <= r["nmi"] <= 1 or not 0 <= r["acc"] <= 1):
            raise ValueError(f"Invalid experiment row: {r}")
    summary = []
    for dataset in SETS:
        base = {r["seed"]: r for r in rows if r["dataset"] == dataset and r["method"] == "GB-Anchor"}
        for method in METHODS:
            group = [r for r in rows if (r["dataset"], r["method"]) == (dataset, method)]
            result = dict(dataset=dataset, method=method, n=60000, trials=len(group))
            for key in (*PHASES, "ari", "nmi", "acc", "graph_nodes", "graph_entries",
                        "retained_entries", "anchor_partition_agreement"):
                result[key + "_mean"] = mean(r[key] for r in group)
            for key in ("ari", "nmi", "acc"):
                deltas = [r[key] - base[r["seed"]][key] for r in group]
                result["mean_delta_" + key] = mean(deltas)
                result["worst_delta_" + key] = min(deltas)
            result["end_to_end_s_median"] = median(r["end_to_end_s"] for r in group)
            result["peak_mib_max"] = max(r["peak_mib"] for r in group)
            summary.append(result)
    for filename, group in (("anchor60_runs.csv", rows), ("anchor60_summary.csv", summary)):
        with (RESULTS / filename).open("w", newline="", encoding="utf-8") as file:
            out = csv.DictWriter(file, fieldnames=list(group[0]))
            out.writeheader()
            out.writerows(group)
    print(f"Validated {len(rows)} runs across {len(summary)} dataset/method pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.worker:
        dataset, seed, method, size = args.worker
        worker(dataset, int(seed), method, int(size), fitter=fit, label_directory=LABEL_DIR)
    elif args.summarize:
        summarize()
    elif args.check:
        verify_pool()
    else:
        run()


if __name__ == "__main__":
    main()
