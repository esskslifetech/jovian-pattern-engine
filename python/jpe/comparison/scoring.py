"""Composite scoring from multiple similarity metrics."""
from __future__ import annotations
from typing import Mapping
import numpy as np


def composite_score(scores: Mapping[str, float],
                     weights: Mapping[str, float]) -> float:
    """Combine scores into a single 0-1 similarity.

    Lower-is-better metrics (DTW, spectral_flux) are converted to
    similarities via a soft exponential decay. Higher-is-better metrics
    (cosine, cross_correlation, chroma) are used as-is.
    """
    total_weight = 0.0
    total = 0.0
    for metric, raw in scores.items():
        w = float(weights.get(metric, 0.1))
        if metric in ("dtw", "spectral_flux"):
            sim = float(np.exp(-raw / 10.0))   # 0..1 similarity
        elif metric in ("cosine", "cross_correlation", "chroma"):
            sim = float((raw + 1.0) / 2.0)     # -1..1 -> 0..1
            sim = max(0.0, min(1.0, sim))
        else:
            sim = float(raw)
        total += w * sim
        total_weight += w
    if total_weight == 0:
        return 0.0
    return float(total / total_weight)
