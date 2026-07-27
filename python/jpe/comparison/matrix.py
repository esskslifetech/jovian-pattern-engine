"""N x N comparison matrix."""
from __future__ import annotations
import numpy as np
from typing import Optional
from .comparator import PatternComparator, ComparisonResult
from ..pattern.pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("comparison.matrix")


class ComparisonMatrix:
    """Stores NxN similarity matrix between patterns."""

    def __init__(self):
        self.patterns: list[Pattern] = []
        self.matrix: Optional[np.ndarray] = None
        self.results: list[ComparisonResult] = []

    def build(self, patterns: list[Pattern], comparator: Optional[PatternComparator] = None,
              full: bool = True) -> None:
        """Build the comparison matrix.

        When ``full`` is True, every pair gets a full multi-metric
        ComparisonResult (slower). When False, only the cosine
        similarity is computed for the matrix (very fast) — useful for
        thousands of patterns. The ComparisonResult list will be empty
        in that mode.
        """
        comparator = comparator or PatternComparator()
        self.patterns = list(patterns)
        n = len(patterns)
        self.matrix = np.eye(n, dtype=np.float32)
        self.results = []
        log.info(f"Building {n}x{n} comparison matrix (full={full})…")
        # Pre-compute feature vectors
        feats = np.stack([p.to_feature_vector() for p in patterns])
        # Cosine similarity matrix (vectorized)
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        feats_n = feats / norms
        cos_matrix = feats_n @ feats_n.T
        # Convert to 0..1 similarity
        sim = np.clip((cos_matrix + 1.0) / 2.0, 0, 1).astype(np.float32)
        self.matrix = sim
        if not full:
            log.info("Fast comparison matrix done (cosine only)")
            return
        # Full per-pair comparison
        for i in range(n):
            for j in range(i + 1, n):
                res = comparator.compare(patterns[i], patterns[j])
                self.results.append(res)
                # Override with the full composite score
                self.matrix[i, j] = self.matrix[j, i] = res.composite
        log.info("Comparison matrix done")

    def top_k(self, k: int = 10) -> list[ComparisonResult]:
        sorted_res = sorted(self.results, key=lambda r: -r.composite)
        return sorted_res[:k]
