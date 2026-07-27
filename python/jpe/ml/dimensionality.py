"""Dimensionality reduction for 2D/3D visualization."""
from __future__ import annotations
import numpy as np

from ..core.logger import get_logger

log = get_logger("ml.dimensionality")


class DimensionalityReducer:
    def __init__(self, method: str = "tsne"):
        self.method = method

    def reduce(self, X: np.ndarray, n_components: int = 2, **kwargs):
        if len(X) == 0:
            return np.zeros((0, n_components), dtype=np.float32)
        if self.method == "tsne":
            from sklearn.manifold import TSNE
            perp = min(kwargs.get("perplexity", 30), len(X) - 1)
            perp = max(2, int(perp))
            tsne = TSNE(n_components=n_components, perplexity=perp,
                        random_state=42, init="pca", learning_rate="auto")
            return tsne.fit_transform(X).astype(np.float32)
        if self.method == "umap":
            try:
                import umap
            except ImportError:
                from sklearn.manifold import TSNE
                log.warning("umap not available, falling back to TSNE")
                return DimensionalityReducer("tsne").reduce(X, n_components, **kwargs)
            n_neighbors = min(kwargs.get("n_neighbors", 15), len(X) - 1)
            n_neighbors = max(2, int(n_neighbors))
            u = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                           random_state=42)
            return u.fit_transform(X).astype(np.float32)
        if self.method == "pca":
            from sklearn.decomposition import PCA
            nc = min(n_components, X.shape[1], X.shape[0])
            p = PCA(n_components=nc, random_state=42)
            return p.fit_transform(X).astype(np.float32)
        raise ValueError(f"Unknown method {self.method}")
