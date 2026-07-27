"""Feature extraction for ML."""
from __future__ import annotations
import numpy as np

from ..pattern.pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("ml.features")


class FeatureExtractor:
    """Combine librosa-style features with custom Jovian features."""

    def extract(self, pattern: Pattern) -> np.ndarray:
        sig = pattern.spectral_signature
        if sig is None or len(sig) == 0:
            return np.zeros(80, dtype=np.float32)
        # Use a richer vector
        sig_n = sig / (np.linalg.norm(sig) + 1e-9)
        # Statistical moments
        bins = np.arange(len(sig), dtype=np.float32)
        centroid = float(np.sum(bins * sig_n) / (np.sum(sig_n) + 1e-9))
        spread = float(np.sqrt(np.sum(((bins - centroid) ** 2) * sig_n) /
                                (np.sum(sig_n) + 1e-9)))
        skewness = float(np.sum(((bins - centroid) ** 3) * sig_n) /
                          (np.sum(sig_n) * (spread ** 3) + 1e-9))
        kurt = float(np.sum(((bins - centroid) ** 4) * sig_n) /
                      (np.sum(sig_n) * (spread ** 4) + 1e-9))
        # Use full spectrum split into 12 pitch classes (chroma-like)
        if len(sig) >= 12:
            chroma = np.array([sig[i::12].sum() for i in range(12)], dtype=np.float32)
            chroma = chroma / (chroma.sum() + 1e-9)
        else:
            chroma = np.zeros(12, dtype=np.float32)
        # Band energies
        if len(sig) >= 4:
            bands = np.array_split(sig, 8)
            band_energies = np.array([b.sum() for b in bands], dtype=np.float32)
            band_energies = band_energies / (band_energies.sum() + 1e-9)
        else:
            band_energies = np.zeros(8, dtype=np.float32)
        # Temporal metadata
        dur = pattern.duration_s
        bw = pattern.bandwidth_hz
        cf = pattern.center_freq_hz
        per = pattern.periodicity
        meta = np.array([dur, bw, cf, per, pattern.emission_type != "Unknown"],
                         dtype=np.float32)
        return np.concatenate([
            sig_n, chroma, band_energies,
            np.array([centroid, spread, skewness, kurt], dtype=np.float32),
            meta,
        ])

    def extract_batch(self, patterns: list[Pattern]) -> np.ndarray:
        if not patterns:
            return np.zeros((0, 89), dtype=np.float32)
        rows = [self.extract(p) for p in patterns]
        return np.stack(rows).astype(np.float32)
