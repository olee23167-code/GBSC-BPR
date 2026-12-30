"""Shared GBSC numerical primitives. The current splitter is in benchmark.py."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def ball_stats(points):
    center = points.mean(axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    return center, distances.max(), distances.mean()


def affinity(distances, neighbors=None):
    positive = distances[distances > 1e-12]
    sigma = np.median(positive) if positive.size else 1.0
    if neighbors is None:
        weights = np.exp(-0.5 * (distances / sigma) ** 2)
    else:
        # The first sorted entry is the diagonal zero. Other zeros are genuine ties.
        rank = min(neighbors, len(distances) - 1)
        scale = np.partition(distances, rank, axis=1)[:, rank]
        scale = np.maximum(scale, sigma * 0.1)
        weights = np.exp(-0.5 * distances ** 2 / np.outer(scale, scale))
    np.fill_diagonal(weights, 0)
    return weights


def kmeans(x, clusters, seed):
    return KMeans(n_clusters=clusters, n_init=10, random_state=seed).fit_predict(x)


def spectral(weights, clusters, seed):
    degrees = weights.sum(axis=1)
    if (degrees <= 0).any():
        raise ValueError("Spectral graph contains an isolated node.")
    scale = 1 / np.sqrt(degrees)
    laplacian = np.eye(len(weights)) - scale[:, None] * weights * scale[None, :]
    _, embedding = eigh(laplacian, subset_by_index=(0, clusters - 1))
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    return kmeans(embedding / np.maximum(norms, 1e-12), clusters, seed)


def aligned_labels(y, predicted, clusters):
    counts = np.zeros((clusters, clusters), dtype=int)
    np.add.at(counts, (y, predicted), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapping = np.empty(clusters, dtype=int)
    mapping[cols] = rows
    return mapping[predicted]
