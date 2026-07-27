"""Pattern comparator: pairwise comparison using multiple metrics."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import numpy as np

from ..pattern.pattern_model import Pattern
from ..core.config import config
from ..core.logger import get_logger
from ..dsp import DTW, CrossCorrelator, ChromaCompare, SpectralFlux
from .scoring import composite_score

log = get_logger("comparison.comparator")


@dataclass
class ComparisonResult:
    pattern_a_id: str
    pattern_b_id: str
    scores: dict = field(default_factory=dict)
    composite: float = 0.0
    details: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


class PatternComparator:
    """Compare two patterns using multiple methods and produce a composite score."""

    def __init__(self, methods: Optional[list[str]] = None,
                  weights: Optional[dict] = None):
        self.methods = methods or config.comparison_methods
        self.weights = weights or config.composite_weights

        self._dtw = DTW()
        self._xcorr = CrossCorrelator()
        self._chroma = ChromaCompare()
        self._flux = SpectralFlux

    def compare(self, a: Pattern, b: Pattern) -> ComparisonResult:
        scores: dict = {}
        details: dict = {}
        fa = a.to_feature_vector()
        fb = b.to_feature_vector()
        if "dtw" in self.methods:
            dtw = self._dtw.compute(fa.tolist(), fb.tolist(),
                                     band_width=config.dtw_band_width)
            scores["dtw"] = float(dtw.dtw_distance)
            details["dtw_path"] = dtw.warping_path[:100]
        if "cross_correlation" in self.methods:
            xc = self._xcorr.correlate(fa, len(fa), fb, len(fb))
            scores["cross_correlation"] = float(xc.peak_value)
        if "spectral_flux" in self.methods:
            sa = a.spectral_signature if a.spectral_signature is not None else fa
            sb = b.spectral_signature if b.spectral_signature is not None else fb
            scores["spectral_flux"] = float(self._flux.distance(sa, len(sa), sb, len(sb)))
        if "chroma" in self.methods:
            sa = a.spectral_signature
            sb = b.spectral_signature
            if sa is not None and sb is not None:
                ca = self._chroma.compute_chroma(sa, len(sa), 1.0)
                cb = self._chroma.compute_chroma(sb, len(sb), 1.0)
                scores["chroma"] = float(self._chroma.similarity(ca, cb))
            else:
                scores["chroma"] = 0.0
        if "cosine" in self.methods:
            scores["cosine"] = a.compare(b)
        comp = composite_score(scores, self.weights)
        return ComparisonResult(
            pattern_a_id=a.id, pattern_b_id=b.id,
            scores=scores, composite=comp, details=details,
        )
