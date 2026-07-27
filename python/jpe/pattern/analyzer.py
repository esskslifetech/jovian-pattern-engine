"""Pattern analyzer: orchestrates detection pipeline."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np

from ..core.config import config
from ..core.constants import EMISSION_TYPES
from ..core.logger import get_logger
from ..dsp import (
    STFT, Spectrogram, PeakDetector, PatternExtractor,
    OnsetDetector, ModulationTracker, HarmonicAnalyzer,
    WindowType,
)
from ..audio.loader import AudioLoader
from ..audio.preprocessor import Preprocessor
from ..audio.segmenter import Segmenter, AudioSegment
from .pattern_model import Pattern

log = get_logger("pattern.analyzer")


class PatternAnalyzer:
    """High-level analysis pipeline.

    Load -> preprocess -> segment -> STFT -> spectrogram ->
    extract patterns -> compute feature vector -> classify emission.
    """

    def __init__(self,
                 fft_size: int = None,
                 hop_size: int = None,
                 window: WindowType = WindowType.Hann,
                 peak_threshold_db: float = None,
                 target_sr: int = None):
        self.fft_size = fft_size or config.default_fft_size
        self.hop_size = hop_size or config.default_hop_size
        self.window = window
        self.peak_threshold_db = peak_threshold_db or config.peak_threshold_db
        self.target_sr = target_sr or config.target_sample_rate

        self.stft = STFT(self.fft_size, self.hop_size, window)
        self.spec = Spectrogram(log_scale=True, mel_bins=0)
        self.extractor = PatternExtractor(
            peak_threshold_db=self.peak_threshold_db,
            min_pattern_duration_frames=3,
        )
        self.peak_det = PeakDetector(self.peak_threshold_db)
        self.onset = OnsetDetector(threshold=0.3, min_gap_ms=20)
        self.mod = ModulationTracker(self.target_sr)
        self.harm = HarmonicAnalyzer()

    def analyze_segment(self, audio: np.ndarray, sr: int,
                         start_offset_s: float = 0.0,
                         max_patterns: int = 0) -> list:
        """Analyze a single audio segment (or whole file).

        If `max_patterns > 0`, only the top-N patterns by peak strength are
        returned (useful for very noisy signals that would otherwise
        produce thousands of patterns).
        """
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if len(audio) < self.fft_size:
            log.warning(f"Audio too short ({len(audio)} samples); skipping")
            return []

        # 1) STFT
        stft_mag = self.stft.compute(audio, len(audio), sr)
        # 2) dB spectrogram (RAW dB, not normalized 0..1) for peak detection
        db_spec = self.spec.generate(stft_mag, sr, self.hop_size)
        # 3) extract patterns using raw dB
        raw_patterns = self.extractor.extract(db_spec, sr, self.hop_size)
        log.info(f"Extracted {len(raw_patterns)} raw patterns")
        # Normalized version for thumbnails / display
        norm_spec = self.spec.normalize(db_spec)
        # 4) Build Pattern objects
        patterns: list[Pattern] = []
        for rp in raw_patterns:
            seg_audio = audio[int(rp.time_start * sr): int(rp.time_end * sr)]
            spec_sig = self._spectral_signature(seg_audio, sr)
            feat = self._feature_vector(seg_audio, sr, spec_sig)
            # Thumb: a small crop of the normalized spectrogram
            f0_idx = int(rp.freq_low / (sr / 2) * norm_spec.shape[0])
            f1_idx = int(rp.freq_high / (sr / 2) * norm_spec.shape[0])
            t0_idx = int(rp.time_start / (self.hop_size / sr))
            t1_idx = int(rp.time_end / (self.hop_size / sr))
            f0_idx = max(0, f0_idx); f1_idx = min(norm_spec.shape[0], f1_idx + 1)
            t0_idx = max(0, t0_idx); t1_idx = min(norm_spec.shape[1], t1_idx + 1)
            thumb = norm_spec[f0_idx:f1_idx, t0_idx:t1_idx].copy() \
                if (f1_idx > f0_idx and t1_idx > t0_idx) else None

            p = Pattern(
                id=rp.id,
                name=f"Pattern {rp.id[-4:]}",
                source_file="",
                time_start=rp.time_start + start_offset_s,
                time_end=rp.time_end + start_offset_s,
                freq_low=rp.freq_low,
                freq_high=rp.freq_high,
                emission_type=self._classify_emission(rp, seg_audio, sr),
                periodicity=rp.periodicity_s,
                feature_vector=feat,
                spectral_signature=spec_sig,
                thumbnail=thumb,
                peaks=[
                    {
                        "frequency_hz": pk.frequency_hz,
                        "magnitude_db": pk.magnitude_db,
                        "frame_index": pk.frame_index,
                        "time_s": pk.time_s + start_offset_s,
                        "q_factor": pk.q_factor,
                    } for pk in rp.peaks
                ],
            )
            patterns.append(p)
        log.info(f"Returning {len(patterns)} Pattern objects")
        if max_patterns > 0 and len(patterns) > max_patterns:
            # Keep top N by strongest peak magnitude
            patterns.sort(key=lambda p: max(
                (pk["magnitude_db"] if isinstance(pk, dict) else pk.magnitude_db)
                for pk in p.peaks
            ), reverse=True)
            patterns = patterns[:max_patterns]
            log.info(f"Capped to top {max_patterns} patterns by peak strength")
        return patterns

    def analyze_file(self, path: Path | str,
                      segment: bool = True) -> list:
        """Load, preprocess, segment, and analyze an audio file."""
        loader = AudioLoader()
        audio, sr = loader.load(path)
        pp = Preprocessor(self.target_sr)
        audio, sr = pp.process(audio, sr, normalize=True, remove_dc=True,
                                resample=True, bandpass=None)
        if not segment or len(audio) < sr * 0.5:
            return self.analyze_segment(audio, sr)
        seg = Segmenter(sample_rate=sr)
        segments = seg.segment(audio)
        if not segments:
            return self.analyze_segment(audio, sr)
        log.info(f"File split into {len(segments)} segments")
        all_patterns: list[Pattern] = []
        for i, s in enumerate(segments):
            seg_audio = audio[s.start_sample:s.end_sample]
            patterns = self.analyze_segment(seg_audio, sr, start_offset_s=s.start_s)
            for p in patterns:
                p.source_file = str(path)
                p.metadata["segment_index"] = i
                if not p.tags:
                    p.tags = [f"seg{i}"]
            all_patterns.extend(patterns)
        return all_patterns

    def _spectral_signature(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if len(audio) < 64:
            return np.zeros(64, dtype=np.float32)
        from scipy.signal import welch
        f, psd = welch(audio, fs=sr, nperseg=min(1024, len(audio)))
        if psd.max() > 0:
            psd = psd / psd.max()
        # Resample to fixed length 64
        if len(psd) != 64:
            xs = np.linspace(0, 1, len(psd))
            new_xs = np.linspace(0, 1, 64)
            psd = np.interp(new_xs, xs, psd)
        return psd.astype(np.float32)

    def _feature_vector(self, audio: np.ndarray, sr: int,
                        spec_sig: np.ndarray) -> np.ndarray:
        """Concatenate spectral + temporal features into a single vector."""
        feats = []
        # Spectral signature (64)
        feats.append(spec_sig)
        # Spectral centroid
        if len(audio) > 0 and spec_sig.sum() > 0:
            bins = np.arange(64, dtype=np.float32)
            centroid = float(np.sum(bins * spec_sig) / (np.sum(spec_sig) + 1e-9))
            spread = float(np.sqrt(np.sum(((bins - centroid) ** 2) * spec_sig) /
                                   (np.sum(spec_sig) + 1e-9)))
        else:
            centroid, spread = 0.0, 0.0
        feats.append(np.array([centroid, spread], dtype=np.float32))
        # Zero crossing rate
        zc = float(((audio[:-1] * audio[1:]) < 0).sum() / max(len(audio) - 1, 1))
        feats.append(np.array([zc], dtype=np.float32))
        # RMS
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-9))
        feats.append(np.array([rms], dtype=np.float32))
        return np.concatenate(feats).astype(np.float32)

    def _classify_emission(self, rp, audio: np.ndarray, sr: int) -> str:
        """Heuristic Jupiter emission-type classifier."""
        dur = rp.time_end - rp.time_start
        bw = rp.freq_high - rp.freq_low
        if len(audio) > 0 and dur > 0:
            # Frequency drift = spectral sweeping (S-burst signature)
            peak_freqs = [pk["frequency_hz"] if isinstance(pk, dict) else pk.frequency_hz
                          for pk in rp.peaks]
            if len(peak_freqs) >= 2:
                drift = (peak_freqs[-1] - peak_freqs[0]) / dur
                if abs(drift) > 500 and dur < 0.2:
                    return "S-burst"
                if dur > 0.5 and bw < 1000:
                    return "L-burst"
            if dur < 0.1 and bw < 200:
                return "N-burst"
            if bw > 5000:
                return "Broadband"
        return "Unknown"
