"""Isolated-process end-to-end measurement on up to 60,000 images."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

ROOT = Path(__file__).parent
SETS = ("MNIST", "Fashion-MNIST", "KMNIST", "CIFAR-10")
SIZES = (2000, 10000, 30000, 60000)
BALLS = {"GBSC": (0., None), "Center": (.5, None), "Local": (0., 7), "CL-GBSC": (.5, 7)}
CORE = ("GBSC", "Center", "Local", "CL-GBSC", "NC-Hard", "NC-Soft",
        "kNN-SC", "KMeans", "Prototype-SC")
CIFAR_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CIFAR_PY_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_PY_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def prepare_cifar():
    import numpy as np
    folder = ROOT / "datasets" / "CIFAR-10"
    archive = folder / "cifar-10-binary.tar.gz"
    python_format = not archive.exists()
    if python_format:
        archive = folder / "cifar-10-python.tar.gz"
    expected = CIFAR_PY_MD5 if python_format else CIFAR_MD5
    canonical = CIFAR_PY_URL if python_format else CIFAR_URL
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != expected:
            raise RuntimeError("CIFAR-10 archive does not match the official MD5.")
        handle.seek(0)
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    meta = folder / "sources.json"
    if all((folder / name).is_file() for name in ("images.npy", "labels.npy")) and meta.exists():
        if json.loads(meta.read_text(encoding="utf-8"))["sha256"] == sha:
            return
    images = np.lib.format.open_memmap(folder / "images.tmp", mode="w+", dtype="uint8", shape=(60000, 3, 32, 32))
    labels = np.empty(60000, dtype="uint8")
    with tarfile.open(archive, "r:gz") as bundle:
        names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
        members = {Path(member.name).name: member for member in bundle.getmembers() if member.isfile()}
        for i, name in enumerate(names):
            indices = slice(i * 10000, (i + 1) * 10000)
            if python_format:
                # Deserialization is limited to the previously verified canonical archive.
                import pickle
                with bundle.extractfile(members[name]) as stream:
                    batch = pickle.load(stream, encoding="bytes")
                labels[indices] = batch[b"labels"]
                images[indices] = batch[b"data"].reshape(-1, 3, 32, 32)
            else:
                with bundle.extractfile(members[name + ".bin"]) as stream:
                    flat = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10000, 3073)
                labels[indices] = flat[:, 0]
                images[indices] = flat[:, 1:].reshape(-1, 3, 32, 32)
    if not np.array_equal(np.bincount(labels), np.full(10, 6000)):
        raise RuntimeError("CIFAR-10 class counts do not match source.")
    images.flush()
    del images
    (folder / "images.tmp").replace(folder / "images.npy")
    np.save(folder / "labels.npy", labels, allow_pickle=False)
    mirror_file = folder / "download-url.txt"
    origin = mirror_file.read_text(encoding="utf-8-sig").strip() if mirror_file.exists() else canonical
    meta.write_text(json.dumps(dict(url=canonical, obtained_from=origin, md5=expected, sha256=sha, samples=60000,
                                  shape=[60000, 3, 32, 32], split=[50000, 10000]), indent=2), encoding="utf-8")


def load_case(dataset, n, seed):
    import numpy as np
    from benchmark import read_idx
    directory = ROOT / "datasets" / dataset
    if dataset == "CIFAR-10":
        images = np.load(directory / "images.npy", mmap_mode="r")
        labels = np.load(directory / "labels.npy", mmap_mode="r")
    else:
        images = read_idx(directory / "train-images-idx3-ubyte.gz", 3)
        labels = read_idx(directory / "train-labels-idx1-ubyte.gz", 1)
    sample = np.sort(np.random.default_rng(seed).permutation(len(labels))[:n])
    if len(sample) != n:
        raise ValueError(f"{dataset} only contains {len(labels)} usable images")
    return images, labels[sample], sample


def features(images, indices, seed):
    import numpy as np
    from sklearn.decomposition import PCA
    color = images.ndim == 4
    values = np.empty((len(indices), 320 if color else 784), dtype="float32")
    for start in range(0, len(indices), 2048):
        stop = min(start + 2048, len(indices))
        batch = images[indices[start:stop]]
        if color:
            small = batch.reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5), dtype="float32")
            gray = small.mean(axis=1)
            gradients = np.stack(np.gradient(gray, axis=(1, 2)), axis=1)
            values[start:stop] = np.concatenate((small, gradients), axis=1).reshape(-1, 320)
        else:
            values[start:stop] = batch.reshape(-1, 784)
    values /= 255.
    pca = PCA(n_components=40, svd_solver="randomized", random_state=seed, copy=False)
    return np.ascontiguousarray(pca.fit_transform(values), dtype="float32")


def neighbor_weights(x, expansion=64):
    import numpy as np
    from usearch.index import Index
    n = len(x)
    keys = np.arange(n, dtype=np.int64)
    index = Index(ndim=x.shape[1], metric="l2sq", dtype="f32", connectivity=16,
                  expansion_add=expansion, expansion_search=expansion)
    index.add(keys, x, threads=1)
    matches = index.search(x, 17, threads=1)
    ordered = np.asarray(matches.keys, dtype=np.int64)
    sq = np.asarray(matches.distances, dtype=np.float32)
    # Put a query's own key last, then retain exactly 16 other hits.
    order = np.argsort(ordered == keys[:, None], axis=1, kind="stable")[:, :16]
    neighbors = np.take_along_axis(ordered, order, axis=1)
    distances = np.sqrt(np.maximum(np.take_along_axis(sq, order, axis=1), 0))
    if (neighbors < 0).any() or (neighbors >= n).any() or (neighbors == keys[:, None]).any():
        raise RuntimeError("Invalid approximate-neighbor list.")
    scales = np.maximum(distances[:, 6], np.median(distances) * .1 + 1e-12)
    values = np.exp(-.5 * distances**2 / (scales[:, None] * scales[neighbors]))
    return neighbors, values


def knn_graph(x):
    import numpy as np
    from scipy.sparse import csr_matrix
    neighbors, values = neighbor_weights(x)
    n = len(x)
    graph = csr_matrix((values.ravel(), (np.repeat(np.arange(n), 16), neighbors.ravel())), shape=(n, n))
    return graph.maximum(graph.T), neighbors


def eigenvectors(weights, sparse, seed):
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    degree = np.asarray(weights.sum(axis=1)).reshape(-1)
    if (degree <= 0).any():
        raise RuntimeError("Graph contains isolated nodes.")
    scale = degree ** -.5
    if sparse:
        transform = diags(scale)
        matrix = transform @ weights @ transform
        rng = np.random.default_rng(seed)
        # Largest normalized-adjacency eigenvectors equal lowest Laplacian eigenvectors.
        _, vectors = eigsh(matrix, k=10, which="LA", tol=2e-4, ncv=32,
                           maxiter=3000, v0=rng.normal(size=len(degree)).astype(matrix.dtype))
    else:
        matrix = scale[:, None] * weights * scale[None, :]
        bounds = (len(degree) - 10, len(degree) - 1)
        try:
            _, vectors = eigh(matrix, subset_by_index=bounds)
        except np.linalg.LinAlgError:
            # Some nearly tied eigenvalues cause the default MRRR driver to fail.
            _, vectors = eigh(matrix, subset_by_index=bounds, driver="evx", overwrite_a=True)
    return vectors, scale, degree


def normalize(spectral):
    import numpy as np
    return spectral / np.maximum(np.linalg.norm(spectral, axis=1, keepdims=True), 1e-12)


def fit(x, method, seed, times):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.spatial.distance import cdist, pdist, squareform
    from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
    from benchmark import affinity, kmeans, partition
    n = len(x)
    t = perf_counter()
    if method in ("KMeans", "Ward"):
        labels = (kmeans(x, 10, seed) if method == "KMeans" else
                  AgglomerativeClustering(n_clusters=10).fit_predict(x))
        times["assign_s"] = perf_counter() - t
        return labels, 0, 0, 0, None, None
    point_graph = None
    neighbors = None
    members = None
    overlap = None
    try_ball = method in BALLS or method in ("NC-Hard", "NC-Soft", "Prototype-SC")
    if try_ball:
        members, center, gap, overlap = partition(x, 8)
    times["partition_s"] = perf_counter() - t
    t = perf_counter()
    if method == "Dense-SC":
        weights = affinity(squareform(pdist(x)))
    elif method == "Prototype-SC":
        model = MiniBatchKMeans(n_clusters=len(center), random_state=seed, batch_size=1024,
                                n_init=3).fit(x)
        used, members = np.unique(model.labels_, return_inverse=True)
        prototypes = model.cluster_centers_[used]
        weights = affinity(cdist(prototypes, prototypes), 7)
    elif method in BALLS:
        alpha, local_k = BALLS[method]
        weights = affinity((1-alpha) * gap + alpha * center, local_k)
    else:
        point_graph, neighbors = knn_graph(x)
        if method == "kNN-SC":
            weights = point_graph
        else:
            z = csr_matrix((np.ones(n), (np.arange(n), members)), shape=(n, len(center)))
            weights = (z.T @ point_graph @ z).toarray()
    times["graph_s"] = perf_counter() - t
    t = perf_counter()
    vectors, scale, _ = eigenvectors(weights, method == "kNN-SC", seed)
    times["spectral_s"] = perf_counter() - t
    t = perf_counter()
    if method == "NC-Soft":
        lifted = (scale[:, None] * vectors)[members]
        degree = np.asarray(point_graph.sum(axis=1)).ravel()
        embedding = .5 * lifted + .5 * (point_graph @ lifted) / degree[:, None]
        labels = kmeans(normalize(embedding), 10, seed)
    else:
        labels = kmeans(normalize(vectors), 10, seed)
        if members is not None:
            labels = labels[members]
    times["assign_s"] = perf_counter() - t
    nodes = weights.shape[0]
    stored = weights.nnz if method == "kNN-SC" else nodes ** 2
    return labels, nodes, stored, 0 if point_graph is None else point_graph.nnz, overlap, neighbors


def recall_at_16(x, neighbors, seed):
    import numpy as np
    from scipy.spatial.distance import cdist
    queries = np.random.default_rng(seed + 900).choice(len(x), 64, replace=False)
    distances = cdist(x[queries], x, "sqeuclidean")
    distances[np.arange(len(queries)), queries] = np.inf
    true = np.argpartition(distances, 15, axis=1)[:, :16]
    return mean(len(set(a) & set(b)) / 16 for a, b in zip(true, neighbors[queries]))


def worker(dataset, n, seed, method):
    import numpy as np
    import psutil
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from threadpoolctl import threadpool_limits
    from benchmark import aligned_labels

    process = psutil.Process()
    memory = process.memory_info()
    baseline_peak = getattr(memory, "peak_wset", None)
    if baseline_peak is None:
        raise RuntimeError("The benchmark requires Windows PeakWorkingSetSize.")
    times = dict(load_s=0., feature_s=0., partition_s=0., graph_s=0., spectral_s=0., assign_s=0.)
    with threadpool_limits(limits=1):
        start = perf_counter()
        source, y, indices = load_case(dataset, n, seed)
        times["load_s"] = perf_counter() - start
        t = perf_counter()
        x = features(source, indices, seed)
        del source
        times["feature_s"] = perf_counter() - t
        pred, nodes, stored, point_edges, overlap, neighbors = fit(x, method, seed, times)
        end = perf_counter()
        peak = process.memory_info().peak_wset
        if len(pred) != n or not (0 <= pred.min() <= pred.max() < 10):
            raise RuntimeError("Invalid prediction shape or labels")
        result = dict(dataset=dataset, n=n, seed=seed, method=method, **times,
                      end_to_end_s=end-start, peak_mib=peak / 2**20, startup_peak_mib=baseline_peak / 2**20,
                      graph_nodes=nodes, graph_entries=stored, point_graph_entries=point_edges,
                      zero_gap_share=overlap, ari=adjusted_rand_score(y, pred),
                      nmi=normalized_mutual_info_score(y, pred), acc=float(np.mean(y == aligned_labels(y, pred, 10))),
                      recall_at_16=recall_at_16(x, neighbors, seed) if method == "kNN-SC" else None)
        if dataset == "CIFAR-10" and n == 60000 and seed == 0 and method in ("CL-GBSC", "NC-Soft", "kNN-SC"):
            np.savez_compressed(ROOT / "results" / f"scale60_CIFAR_{method}.npz",
                                indices=indices, y=y, labels=aligned_labels(y, pred, 10))
    print(json.dumps(result, allow_nan=False), flush=True)


def cases(datasets, n_override=None, method_override=None, seed_override=None):
    for size in ((n_override,) if n_override else (60000, 2000, 10000, 30000)):
        for dataset in datasets:
            seeds = (seed_override,) if seed_override is not None else (0, 1) if size in (2000, 60000) else (0,)
            methods = (method_override,) if method_override else (*CORE, "Ward", "Dense-SC") if size <= 2000 else CORE
            for seed in seeds:
                for method in methods:
                    yield dataset, size, seed, method


def controller(args):
    path = ROOT / "results" / args.log
    path.parent.mkdir(exist_ok=True)
    existing = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                existing[(item["dataset"], item["n"], item["seed"], item["method"])] = item
    env = os.environ.copy()
    env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                      "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")})
    plan = list(cases(args.datasets, args.n, args.method, args.seed))
    for index, case in enumerate(plan, 1):
        if case in existing:
            continue
        cmd = [sys.executable, __file__, "--worker", *map(str, case)]
        result = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", env=env,
                                capture_output=True, timeout=600, check=False)
        if result.returncode:
            raise RuntimeError(f"{case}: worker failed\n{result.stderr}\n{result.stdout}")
        item = json.loads(result.stdout.strip().splitlines()[-1])
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
        print(f"{index:3d}/{len(plan)} {case[0]:14s} n={case[1]:5d} seed={case[2]} {case[3]:12s} "
              f"ARI={item['ari']:.3f} {item['end_to_end_s']:.2f}s {item['peak_mib']:.0f} MiB", flush=True)


def summarize():
    from collections import defaultdict
    output = ROOT / "results"
    expected = set(cases(SETS))
    rows = {}
    for file in (output / "scale60_gray.jsonl", output / "scale60_cifar.jsonl"):
        for line in file.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key = tuple(record[k] for k in ("dataset", "n", "seed", "method"))
            if key in rows:
                raise RuntimeError(f"Duplicate profile: {key}")
            end = record["end_to_end_s"]
            phases = sum(record[name] for name in ("load_s", "feature_s", "partition_s",
                                                   "graph_s", "spectral_s", "assign_s"))
            if (not 0 < end or phases > end + 1e-6
                    or not 0 < record["startup_peak_mib"] <= record["peak_mib"]
                    or not -1 <= record["ari"] <= 1 or not 0 <= record["acc"] <= 1
                    or not 0 <= record["nmi"] <= 1 or not 0 <= record["graph_nodes"] <= record["n"]):
                raise RuntimeError(f"Invalid metrics in profile {key}")
            rows[key] = record
    if rows.keys() != expected:
        raise RuntimeError(f"Expected {len(expected)} profiles, found {len(rows)}. Missing: {expected-rows.keys()}")
    groups = defaultdict(list)
    for (dataset, n, _, method), row in sorted(rows.items()):
        groups[dataset, n, method].append(row)
    summaries = []
    for (dataset, n, method), runs in groups.items():
        record = dict(dataset=dataset, n=n, method=method, seeds=len(runs))
        for metric in ("ari", "acc", "nmi", "end_to_end_s", "peak_mib", "load_s", "feature_s",
                       "partition_s", "graph_s", "spectral_s", "assign_s", "graph_nodes",
                       "graph_entries", "point_graph_entries", "zero_gap_share", "recall_at_16"):
            vals = [r[metric] for r in runs if r[metric] is not None]
            record[metric + "_mean"] = mean(vals) if vals else None
            record[metric + "_sd"] = stdev(vals) if len(vals) > 1 else None
            if metric in ("end_to_end_s", "peak_mib"):
                record[metric + "_median"] = median(vals)
                record[metric + "_max"] = max(vals)
        summaries.append(record)
    for name, data in (("scale60_runs.csv", list(rows.values())), ("scale60_summary.csv", summaries)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"Validated {len(rows)} isolated-process records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-cifar", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--datasets", nargs="+", choices=SETS, default=SETS[:3])
    parser.add_argument("--log", default="scale60_gray.jsonl")
    parser.add_argument("--n", type=int, choices=SIZES)
    parser.add_argument("--method", choices=(*CORE, "Ward", "Dense-SC"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.worker:
        dataset, n, seed, method = args.worker
        worker(dataset, int(n), int(seed), method)
    elif args.prepare_cifar:
        prepare_cifar()
    elif args.summarize:
        summarize()
    else:
        if args.method in ("Dense-SC", "Ward") and args.n != 2000:
            parser.error("Dense-SC and Ward are restricted to n=2000.")
        controller(args)


if __name__ == "__main__":
    main()
