"""Pattern data model."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
import uuid
import json
import numpy as np

from ..core.constants import EMISSION_TYPES


@dataclass
class Pattern:
    """A detected pattern within (or across) audio files."""
    id: str = field(default_factory=lambda: f"P-{uuid.uuid4().hex[:8]}")
    name: str = ""
    source_file: str = ""
    time_start: float = 0.0
    time_end: float = 0.0
    freq_low: float = 0.0
    freq_high: float = 0.0
    emission_type: str = "Unknown"
    periodicity: float = 0.0
    feature_vector: Optional[np.ndarray] = None
    spectral_signature: Optional[np.ndarray] = None
    thumbnail: Optional[np.ndarray] = None
    peaks: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    tags: list = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if not self.name:
            self.name = f"Pattern {self.id[-4:]}"

    @property
    def duration_s(self) -> float:
        return self.time_end - self.time_start

    @property
    def bandwidth_hz(self) -> float:
        return self.freq_high - self.freq_low

    @property
    def center_freq_hz(self) -> float:
        return 0.5 * (self.freq_low + self.freq_high)

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.feature_vector is not None:
            d["feature_vector"] = self.feature_vector.tolist()
        if self.spectral_signature is not None:
            d["spectral_signature"] = self.spectral_signature.tolist()
        if self.thumbnail is not None:
            d["thumbnail"] = self.thumbnail.tolist()
        d["created_at"] = self.created_at.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Pattern":
        d = dict(d)
        if "feature_vector" in d and d["feature_vector"] is not None:
            d["feature_vector"] = np.asarray(d["feature_vector"], dtype=np.float32)
        if "spectral_signature" in d and d["spectral_signature"] is not None:
            d["spectral_signature"] = np.asarray(d["spectral_signature"], dtype=np.float32)
        if "thumbnail" in d and d["thumbnail"] is not None:
            d["thumbnail"] = np.asarray(d["thumbnail"], dtype=np.float32)
        if "created_at" in d and isinstance(d["created_at"], str):
            d["created_at"] = datetime.fromisoformat(d["created_at"])
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "Pattern":
        return cls.from_dict(json.loads(s))

    def to_feature_vector(self) -> np.ndarray:
        if self.feature_vector is not None:
            return self.feature_vector
        sig = self.spectral_signature
        if sig is None or len(sig) == 0:
            sig = np.array([0.0], dtype=np.float32)
        # Resample to fixed length 64
        if len(sig) != 64:
            xs = np.linspace(0, 1, len(sig))
            new_xs = np.linspace(0, 1, 64)
            sig = np.interp(new_xs, xs, sig).astype(np.float32)
        return sig

    def compare(self, other: "Pattern") -> float:
        """Cosine similarity of feature vectors.

        WARNING: this is feature-space similarity, not data-space similarity.
        Two patterns with very different frequency content can still have
        high feature-vector similarity if their statistical envelopes are
        similar (e.g. both low-energy, both centered in their own band).
        For data-space comparison, use compare_spectral() or
        compare_raw() (which re-loads the audio).
        """
        a = self.to_feature_vector()
        b = other.to_feature_vector()
        na = np.linalg.norm(a) + 1e-12
        nb = np.linalg.norm(b) + 1e-12
        return float(np.dot(a, b) / (na * nb))

    def compare_spectral(self, other: "Pattern") -> float:
        """Cosine similarity of the 64-bin averaged spectral signatures.

        This is the right metric for "do these patterns have similar
        frequency content?". Returns 0.0 if either signature is empty.
        """
        sa = self.spectral_signature
        sb = other.spectral_signature
        if sa is None or sb is None or len(sa) == 0 or len(sb) == 0:
            return 0.0
        sa = np.asarray(sa, dtype=np.float32)
        sb = np.asarray(sb, dtype=np.float32)
        if sa.shape != sb.shape:
            n = min(len(sa), len(sb))
            sa, sb = sa[:n], sb[:n]
        na = np.linalg.norm(sa) + 1e-12
        nb = np.linalg.norm(sb) + 1e-12
        return float(np.dot(sa, sb) / (na * nb))
