"""Pattern matching: find patterns in long signals / cross-file."""
from __future__ import annotations
import numpy as np

from .pattern_model import Pattern
from ..core.logger import get_logger
from ..dsp import CrossCorrelator, DTW, Spectrogram, STFT, WindowType

log = get_logger("pattern.matcher")


class PatternMatcher:
    """Find occurrences of a pattern in a larger signal or another file."""

    def __init__(self, fft_size: int = 2048, hop_size: int = 512):
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.stft = STFT(fft_size, hop_size, WindowType.Hann)
        self.spec = Spectrogram(log_scale=True)
        self.xcorr = CrossCorrelator()
        self.dtw = DTW()

    def find_in_audio(self, template: Pattern, audio: np.ndarray,
                       sr: int, threshold: float = 0.6) -> list:
        """Find occurrences of `template`'s spectral signature in `audio`."""
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        # Build reference signature (same length as the template's)
        ref = template.spectral_signature
        if ref is None or len(ref) == 0:
            return []
        # Compute spectrogram of audio
        stft_mag = self.stft.compute(audio, len(audio), sr)
        db = self.spec.generate(stft_mag, sr, self.hop_size)
        # Slide window over the spectrogram, compute similarity
        win = len(ref)
        if win > db.shape[1]:
            return []
        out = []
        ref_n = ref / (np.linalg.norm(ref) + 1e-9)
        for i in range(db.shape[1] - win + 1):
            window = db[:, i:i + win].mean(axis=1)
            window = window / (np.linalg.norm(window) + 1e-9)
            sim = float(np.dot(ref_n, window))
            if sim >= threshold:
                out.append({
                    "time_s": i * self.hop_size / sr,
                    "duration_s": win * self.hop_size / sr,
                    "similarity": sim,
                })
        return out

    def match_two(self, a: Pattern, b: Pattern) -> dict:
        """Return multiple similarity scores between two patterns."""
        fa = a.to_feature_vector()
        fb = b.to_feature_vector()
        # DTW on feature vectors
        dtw = self.dtw.compute(fa.tolist(), fb.tolist(), band_width=50)
        # Cross-correlation
        xc = self.xcorr.correlate(fa, len(fa), fb, len(fb))
        return {
            "dtw_distance": dtw.dtw_distance,
            "cross_correlation_peak": xc.peak_value,
            "cosine": float(np.dot(fa, fb) / ((np.linalg.norm(fa) + 1e-9) * (np.linalg.norm(fb) + 1e-9))),
        }
