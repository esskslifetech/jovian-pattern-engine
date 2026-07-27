"""Pattern clustering."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .feature_extractor import FeatureExtractor
from ..core.logger import get_logger

log = get_logger("ml.clusterer")


@dataclass
class ClusterResult:
    labels: np.ndarray
    centroids: np.ndarray
    method: str
    n_clusters: int
    noise_count: int


class PatternClusterer:
    def __init__(self):
        self.feat = FeatureExtractor()

    def cluster(self, patterns, method: str = "dbscan", **kwargs) -> ClusterResult:
        from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
        from sklearn.preprocessing import StandardScaler
        X = self.feat.extract_batch(patterns)
        if len(X) == 0:
            return ClusterResult(np.array([]), np.zeros((0, 0)), method, 0, 0)
        # Normalize features so large-scale dimensions (e.g. frequency in Hz)
        # don't dominate the distance.
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        if method == "kmeans":
            n = kwargs.get("n_clusters", 3)
            km = KMeans(n_clusters=n, n_init=10, random_state=42).fit(X)
            return ClusterResult(km.labels_, km.cluster_centers_, method, n, 0)
        if method == "dbscan":
            eps = kwargs.get("eps", 0.5)
            ms = kwargs.get("min_samples", 2)
            db = DBSCAN(eps=eps, min_samples=ms).fit(X)
            labels = db.labels_
            n_clusters = int(labels.max() + 1) if labels.max() >= 0 else 0
            n_noise = int((labels == -1).sum())
            centroids = np.zeros((max(n_clusters, 1), X.shape[1]))
            for c in range(n_clusters):
                centroids[c] = X[labels == c].mean(axis=0)
            return ClusterResult(labels, centroids, method, n_clusters, n_noise)
        if method == "agglomerative":
            n = kwargs.get("n_clusters", 3)
            ag = AgglomerativeClustering(n_clusters=n).fit(X)
            centroids = np.zeros((n, X.shape[1]))
            for c in range(n):
                centroids[c] = X[ag.labels_ == c].mean(axis=0)
            return ClusterResult(ag.labels_, centroids, method, n, 0)
        raise ValueError(f"Unknown method {method}")
