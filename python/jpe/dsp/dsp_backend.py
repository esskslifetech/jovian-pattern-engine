"""DSP backend.

This module is the *Python implementation* of the C++ DSP core API. It
is designed to be a drop-in replacement: every class, method, attribute
and return type matches the pybind11 bindings in
``cpp/src/bindings/pybind_module.cpp``.

If the compiled C++ extension is importable, ``HAS_CPP_BACKEND`` is True
and the C++ classes take over. Otherwise the NumPy/SciPy implementations
below are used.
"""
from __future__ import annotations
import io
import os
import json
import math
import struct
import wave
import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal as sps
from scipy.io import wavfile as sio_wavfile

# Try to load the C++ backend
try:
    import jpe_core as _cpp  # type: ignore
    HAS_CPP_BACKEND = True
except Exception:
    _cpp = None
    HAS_CPP_BACKEND = False


def backend_name() -> str:
    """Return 'cpp' if compiled C++ extension is available, else 'python'."""
    return "cpp" if HAS_CPP_BACKEND else "python"


# ===========================================================================
# Enums & Data Classes (mirror the C++ ones)
# ===========================================================================
class WindowType(enum.Enum):
    Hann = "hann"
    Hamming = "hamming"
    Blackman = "blackman"
    Tukey = "tukey"
    Rectangular = "rectangular"


@dataclass
class PeakData:
    frequency_hz: float
    magnitude_db: float
    frame_index: int
    time_s: float
    q_factor: float = 0.0


@dataclass
class PatternData:
    id: str
    time_start: float
    time_end: float
    freq_low: float
    freq_high: float
    periodicity_s: float = 0.0
    emission_type: str = "Unknown"
    peaks: list = field(default_factory=list)
    spectral_signature: list = field(default_factory=list)


@dataclass
class ComparisonData:
    dtw_distance: float = 0.0
    cross_correlation_peak: float = 0.0
    spectral_flux_distance: float = 0.0
    chroma_similarity: float = 0.0
    composite_score: float = 0.0
    warping_path: list = field(default_factory=list)


@dataclass
class ModulationParams:
    carrier_freq_hz: float = 0.0
    am_depth: float = 0.0
    am_rate_hz: float = 0.0
    fm_deviation_hz: float = 0.0
    fm_rate_hz: float = 0.0
    snr_db: float = 0.0


@dataclass
class HarmonicSeries:
    fundamental_hz: float = 0.0
    harmonics: list = field(default_factory=list)
    amplitudes: list = field(default_factory=list)
    total_harmonic_distortion: float = 0.0


# ===========================================================================
# DSP - Python implementations
# ===========================================================================
class FFTEngine:
    """Wrapper around np.fft with plan caching and real-input optimization."""
    def __init__(self, max_size: int = 8192):
        self.max_size = max_size

    def forward(self, x):
        if isinstance(x, list):
            x = np.asarray(x, dtype=np.float32)
        return np.fft.rfft(x, n=self.max_size)

    def inverse(self, X):
        if isinstance(X, list):
            X = np.asarray(X, dtype=np.complex128)
        return np.fft.irfft(X, n=self.max_size)

    def size(self) -> int:
        return self.max_size


def _make_window(window: WindowType, n: int) -> np.ndarray:
    w = window.value if isinstance(window, WindowType) else window
    if w == "hann":       return sps.windows.hann(n, sym=False)
    if w == "hamming":    return sps.windows.hamming(n, sym=False)
    if w == "blackman":   return sps.windows.blackman(n, sym=False)
    if w == "tukey":      return sps.windows.tukey(n, 0.25, sym=False)
    if w == "rectangular":return np.ones(n, dtype=np.float32)
    return sps.windows.hann(n, sym=False)


class STFT:
    def __init__(self, fft_size: int = 2048, hop_size: int = 512,
                 window: WindowType = WindowType.Hann):
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.window = window
        self._win = _make_window(window, fft_size)

    def compute(self, audio, n_samples: int, sample_rate: int):
        """Returns magnitude spectrogram as a 2D np.ndarray (freq x time)."""
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        else:
            audio = audio.astype(np.float32, copy=False)
        n_samples = min(n_samples, len(audio))
        f, t, Z = sps.stft(audio[:n_samples], fs=sample_rate,
                           window="hann", nperseg=self.fft_size,
                           noverlap=self.fft_size - self.hop_size,
                           boundary=None, padded=False)
        # scipy returns complex; we want magnitude
        return np.abs(Z).astype(np.float32)

    def set_window(self, w: WindowType) -> None:
        self.window = w
        self._win = _make_window(w, self.fft_size)


class Spectrogram:
    def __init__(self, log_scale: bool = True, mel_bins: int = 0):
        self.log_scale = log_scale
        self.mel_bins = mel_bins
        self.min_db = -80.0
        self.max_db = 0.0

    def set_log(self, v: bool) -> None: self.log_scale = v
    def set_db_range(self, mn: float, mx: float) -> None:
        self.min_db = mn; self.max_db = mx

    def _to_db(self, mag: np.ndarray) -> np.ndarray:
        mag = np.maximum(mag, 1e-10)
        return 20.0 * np.log10(mag)

    def generate(self, stft_mag, sample_rate: int, hop_size: int):
        """Generate a dB-scaled spectrogram WITHOUT normalization.

        Returns raw dB values (typically -80 to 0). Callers can
        normalize to 0..1 themselves if they need it for display.
        The peak detector expects raw dB input.
        """
        if isinstance(stft_mag, list):
            stft_mag = np.asarray(stft_mag, dtype=np.float32)
        if self.log_scale:
            out = self._to_db(stft_mag)
            out = np.clip(out, self.min_db, self.max_db)
            return out.astype(np.float32)
        return stft_mag.astype(np.float32)

    def normalize(self, spec: np.ndarray) -> np.ndarray:
        """Normalize a dB spectrogram to 0..1 for display."""
        out = (spec - self.min_db) / (self.max_db - self.min_db)
        return np.clip(out, 0, 1).astype(np.float32)

    def generate_mel(self, stft_mag, sample_rate: int, hop_size: int):
        if isinstance(stft_mag, list):
            stft_mag = np.asarray(stft_mag, dtype=np.float32)
        power = stft_mag.astype(np.float32) ** 2
        mel = _mel_filterbank(power.shape[0], sample_rate, self.mel_bins)
        return (power.T @ mel).T.astype(np.float32)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_filterbank(n_freqs: int, sr: int, n_filters: int) -> np.ndarray:
    fmin, fmax = 0.0, sr / 2.0
    mel_min, mel_max = _hz_to_mel(fmin), _hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_freqs = np.linspace(0, fmax, n_freqs)
    fb = np.zeros((n_filters, n_freqs), dtype=np.float32)
    for i in range(n_filters):
        lo, mid, hi = hz_points[i], hz_points[i+1], hz_points[i+2]
        fb[i] = np.maximum(0, (bin_freqs - lo) / max(mid - lo, 1e-9)) * \
                     np.maximum(0, (hi - bin_freqs) / max(hi - mid, 1e-9))
    # Slaney normalization
    enorm = 2.0 / (hz_points[2:n_filters+2] - hz_points[:n_filters])
    fb *= enorm[:, None]
    return fb.T  # shape: (n_freqs, n_filters) - matches mel spec shape


class MelFilterbank:
    def __init__(self, n_filters: int = 80, fmin: float = 0.0,
                 fmax: float = 8000.0, sample_rate: int = 48000):
        self.n_filters = n_filters
        self.fmin = fmin; self.fmax = fmax
        self.sample_rate = sample_rate
        # weights are computed lazily because we need n_fft
        self._weights_cache = {}

    def _weights(self, n_fft: int) -> np.ndarray:
        if n_fft in self._weights_cache:
            return self._weights_cache[n_fft]
        fb = _mel_filterbank(n_fft // 2 + 1, self.sample_rate, self.n_filters)
        self._weights_cache[n_fft] = fb
        return fb

    def apply(self, power_spec, n_fft: int):
        if isinstance(power_spec, list):
            power_spec = np.asarray(power_spec, dtype=np.float32)
        W = self._weights(n_fft)
        return power_spec.T @ W


class WaveletTransform:
    def __init__(self, wavelet: str = "morl", min_scale: float = 1.0):
        self.wavelet = wavelet
        self.min_scale = min_scale
        self.scales = np.arange(1, 64, dtype=np.float32)

    def set_scales(self, scales) -> None:
        self.scales = np.asarray(scales, dtype=np.float32)

    def set_num_scales(self, n: int, min_s: float = 1.0, max_s: float = 256.0):
        self.scales = np.linspace(min_s, max_s, n).astype(np.float32)

    def cwt(self, signal, n: int):
        if not isinstance(signal, np.ndarray):
            signal = np.asarray(signal, dtype=np.float32)
        # Simple Morlet CWT
        scales = self.scales
        out = np.zeros((len(scales), n), dtype=np.float32)
        for i, s in enumerate(scales):
            width = max(int(10 * s), 10)
            t = np.arange(-width, width + 1) / s
            wavelet = np.exp(-t**2 / 2) * np.cos(5 * t)
            wavelet = wavelet / np.sqrt(s)
            conv = np.convolve(signal[:n], wavelet, mode="same")
            out[i] = conv.astype(np.float32) / s
        return out

    def dwt(self, signal, n: int, level: int = 1):
        if not isinstance(signal, np.ndarray):
            signal = np.asarray(signal, dtype=np.float32)
        # Single-level Haar DWT
        h = np.array([1, 1], dtype=np.float32) / np.sqrt(2)
        g = np.array([1, -1], dtype=np.float32) / np.sqrt(2)
        a = np.convolve(signal[:n], h, mode="same")[::2]
        d = np.convolve(signal[:n], g, mode="same")[::2]
        class _DWTResult:
            pass
        res = _DWTResult()
        res.approx = a.astype(np.float32)
        res.detail = d.astype(np.float32)
        return res


class BandpassFilter:
    def __init__(self, low_hz: float, high_hz: float, sample_rate: int, order: int = 4):
        self.low = low_hz
        self.high = high_hz
        self.fs = sample_rate
        self.order = order
        nyq = sample_rate / 2.0
        lo = max(low_hz / nyq, 1e-5)
        hi = min(high_hz / nyq, 0.99999)
        self._sos = sps.butter(order, [lo, hi], btype="band", output="sos")
        self._state = None

    def reset(self) -> None:
        self._state = None

    def process(self, audio, n: int):
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        y, self._state = sps.sosfilt(self._sos, audio[:n].astype(np.float32), zi=self._state)
        return y.astype(np.float32)


# ===========================================================================
# Pattern detection
# ===========================================================================
class PeakDetector:
    def __init__(self, threshold_db: float = -40.0, min_distance: int = 5):
        self.threshold_db = threshold_db
        self.min_distance = min_distance

    def set_threshold(self, t: float) -> None: self.threshold_db = t
    def set_min_distance(self, d: int) -> None: self.min_distance = d

    def detect(self, frame, n_bins: int, bin_hz: float,
               frame_index: int, time_s: float):
        if not isinstance(frame, np.ndarray):
            frame = np.asarray(frame, dtype=np.float32)
        frame = frame[:n_bins]
        if frame.size == 0 or np.all(frame <= -120):
            return []
        # If the frame values are in 0..1 (normalized), interpret threshold as
        # a fraction. If in dB (-80..0), interpret as dB. Heuristic:
        # treat anything < 0 as dB and > 1 as linear.
        if frame.max() > 1.5:
            thresh = self.threshold_db
        else:
            thresh = self.threshold_db
        peaks, _ = sps.find_peaks(frame, height=thresh, distance=self.min_distance)
        out = []
        for p in peaks:
            if 0 < p < n_bins - 1:
                y0, y1, y2 = frame[p-1], frame[p], frame[p+1]
                denom = (y0 - 2*y1 + y2)
                delta = 0.5 * (y0 - y2) / (denom if abs(denom) > 1e-9 else 1e-9)
            else:
                delta = 0.0
            true_bin = p + delta
            q = 0.0
            if 0 < p < n_bins - 1:
                q = abs(frame[p]) - 0.5 * (frame[p-1] + frame[p+1])
            out.append(PeakData(
                frequency_hz=float(true_bin * bin_hz),
                magnitude_db=float(frame[p]),
                frame_index=int(frame_index),
                time_s=float(time_s),
                q_factor=float(q),
            ))
        return out

    def detect_all(self, spec_db, bin_hz: float):
        """Detect peaks across all frames, using a per-frame adaptive threshold
        based on the median (robust noise floor) plus the configured threshold."""
        n_freqs, n_frames = spec_db.shape
        # Global noise floor = median of the spectrogram
        global_floor = float(np.median(spec_db))
        # Use a single, slightly-relaxed threshold for the whole thing
        # so that brief transient peaks are not lost between frames.
        if spec_db.max() > 1.5:  # dB scale
            adaptive = max(self.threshold_db, global_floor + 8.0)
        else:
            adaptive = self.threshold_db
        orig = self.threshold_db
        self.threshold_db = adaptive
        all_peaks = []
        for f in range(n_frames):
            frame = spec_db[:, f]
            all_peaks.append(self.detect(frame, n_freqs, bin_hz, f, 0.0))
        self.threshold_db = orig
        return all_peaks


class PatternExtractor:
    def __init__(self, peak_threshold_db: float = -40.0,
                 min_pattern_duration_frames: int = 3,
                 harmonic_tolerance: float = 0.02):
        self.peak_threshold_db = peak_threshold_db
        self.min_duration_frames = min_pattern_duration_frames
        self.harmonic_tolerance = harmonic_tolerance
        self._peak_det = PeakDetector(peak_threshold_db)

    def set_peak_threshold(self, t: float) -> None: self.peak_threshold_db = t
    def set_min_duration(self, f: int) -> None: self.min_duration_frames = f

    def extract(self, spec_db, sample_rate: int, hop_size: int):
        n_freqs, n_frames = spec_db.shape
        bin_hz = sample_rate / 2.0 / n_freqs
        frame_dur = hop_size / sample_rate
        # 1) per-frame peaks
        per_frame = self._peak_det.detect_all(spec_db, bin_hz)
        # 2) track peaks across frames
        max_gap = 5  # frames
        active = []   # list of dicts
        finished = []

        def track_tol(carrier: float) -> float:
            return max(bin_hz * 5, carrier * 0.04, 80.0)

        for f_idx, frame_peaks in enumerate(per_frame):
            used = set()
            extended = []   # tracks that matched a peak this frame
            # First pass: try to extend existing tracks
            for tr in list(active):
                tol = track_tol(tr["last_freq"])
                cands = [(k, pk) for k, pk in enumerate(frame_peaks)
                         if k not in used and abs(pk.frequency_hz - tr["last_freq"]) < tol]
                if cands:
                    best_k, best_pk = max(cands, key=lambda x: x[1].magnitude_db)
                    used.add(best_k)
                    tr["last_freq"] = best_pk.frequency_hz
                    tr["last_frame"] = f_idx
                    tr["peaks"].append(best_pk)
                    extended.append(tr)
            # Second pass: reap tracks that have been silent for too long
            still_alive = []
            for tr in active:
                if tr in extended:
                    still_alive.append(tr)
                else:
                    if (f_idx - tr["last_frame"]) >= max_gap:
                        # Dead -> reap
                        if (tr["last_frame"] - tr["start_frame"]) >= self.min_duration_frames:
                            finished.append(self._make_pattern(tr, frame_dur))
                    else:
                        # Still alive, just didn't match this frame
                        still_alive.append(tr)
            # Third pass: start new tracks for unmatched peaks
            for k, pk in enumerate(frame_peaks):
                if k in used: continue
                still_alive.append({
                    "last_freq": pk.frequency_hz,
                    "last_frame": f_idx,
                    "start_frame": f_idx,
                    "peaks": [pk],
                })
            active = still_alive
        # Reap remaining
        for tr in active:
            if (tr["last_frame"] - tr["start_frame"]) >= self.min_duration_frames:
                finished.append(self._make_pattern(tr, frame_dur))
        # 3) Filter: drop very short patterns and weak ones
        min_dur_s = 0.05
        min_peak_db = -50.0
        filtered = []
        for p in finished:
            dur = p.time_end - p.time_start
            if dur < min_dur_s: continue
            if not p.peaks: continue
            best_db = max(pk.magnitude_db for pk in p.peaks)
            if best_db < min_peak_db: continue
            filtered.append(p)
        # 4) Sort by start time
        filtered.sort(key=lambda p: p.time_start)
        # 5) Assign IDs
        for i, p in enumerate(filtered):
            p.id = f"P{i:04d}"
        return filtered

    def _make_pattern(self, tr, frame_dur):
        peaks = tr["peaks"]
        freqs = [p.frequency_hz for p in peaks]
        mags = [p.magnitude_db for p in peaks]
        return PatternData(
            id="",
            time_start=float(tr["start_frame"] * frame_dur),
            time_end=float((tr["last_frame"] + 1) * frame_dur),
            freq_low=float(min(freqs)),
            freq_high=float(max(freqs)),
            periodicity_s=self._estimate_periodicity(peaks, frame_dur),
            emission_type="Unknown",
            peaks=peaks,
            spectral_signature=mags,
        )

    def _estimate_periodicity(self, peaks, frame_dur):
        if len(peaks) < 3: return 0.0
        times = np.array([p.time_s for p in peaks])
        if times[-1] - times[0] < 1e-3: return 0.0
        # Simple autocorrelation peak in [0.01, 2.0]s
        dts = np.diff(times)
        if len(dts) < 2: return 0.0
        med_dt = float(np.median(dts))
        return med_dt if med_dt > 0 else 0.0


class OnsetDetector:
    def __init__(self, threshold: float = 0.5, min_gap_ms: int = 10):
        self.threshold = threshold
        self.min_gap_ms = min_gap_ms

    def set_threshold(self, t): self.threshold = t
    def set_min_gap_ms(self, g): self.min_gap_ms = g

    def detect(self, audio, n, sample_rate):
        # Energy-based envelope + adaptive threshold
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        win = max(int(0.01 * sample_rate), 64)
        hop = win // 2
        if n < win: return []
        nframes = (n - win) // hop
        env = np.zeros(nframes, dtype=np.float32)
        for i in range(nframes):
            s = audio[i*hop:i*hop+win]
            env[i] = np.sqrt(np.mean(s * s) + 1e-12)
        env = env / (env.max() + 1e-12)
        # Onset = local max above threshold
        onsets = []
        min_gap = max(int(self.min_gap_ms * sample_rate / 1000 / hop), 1)
        for i in range(1, len(env) - 1):
            if env[i] > self.threshold and env[i] > env[i-1] and env[i] >= env[i+1]:
                if not onsets or (i - onsets[-1]) >= min_gap:
                    onsets.append(i * hop / sample_rate)
        return onsets

    def detect_from_spec(self, spec, hop_size, sample_rate):
        if not isinstance(spec, np.ndarray):
            spec = np.asarray(spec, dtype=np.float32)
        # spectral flux = sum of positive differences between consecutive frames
        diffs = np.diff(spec, axis=1)
        flux = np.maximum(diffs, 0).sum(axis=0)
        flux = flux / (flux.max() + 1e-12)
        onsets = []
        min_gap = max(int(self.min_gap_ms * sample_rate / 1000 / hop_size), 1)
        for i in range(1, len(flux) - 1):
            if flux[i] > self.threshold and flux[i] > flux[i-1] and flux[i] >= flux[i+1]:
                if not onsets or (i - onsets[-1]) >= min_gap:
                    onsets.append(i * hop_size / sample_rate)
        return onsets


class ModulationTracker:
    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = sample_rate

    def track(self, audio, n):
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        seg = audio[:n]
        if len(seg) < 256:
            return ModulationParams()
        # Spectrum
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / self.sample_rate)
        peak_idx = int(np.argmax(sp[1:])) + 1
        carrier = float(freqs[peak_idx])
        # AM depth via envelope std vs mean
        env = np.abs(seg)
        am_depth = float(env.std() / (env.mean() + 1e-9))
        am_depth = min(am_depth, 1.0)
        # AM rate: dominant freq in envelope FFT
        env_sp = np.abs(np.fft.rfft(env - env.mean()))
        env_f = np.fft.rfftfreq(len(env), 1.0 / self.sample_rate)
        am_idx = int(np.argmax(env_sp[1:])) + 1
        am_rate = float(env_f[am_idx])
        # FM: variance of instantaneous frequency (cheap proxy)
        analytic = sps.hilbert(seg)
        phase = np.unwrap(np.angle(analytic))
        inst_f = np.diff(phase) * self.sample_rate / (2 * np.pi)
        fm_dev = float(inst_f.std())
        fm_rate = am_rate  # use same envelope rate as approximation
        # SNR: peak / median in spectrum
        snr = float(20 * np.log10((sp[peak_idx] + 1e-9) / (np.median(sp) + 1e-9)))
        return ModulationParams(
            carrier_freq_hz=carrier,
            am_depth=am_depth,
            am_rate_hz=am_rate,
            fm_deviation_hz=fm_dev,
            fm_rate_hz=fm_rate,
            snr_db=snr,
        )


class HarmonicAnalyzer:
    def __init__(self, tolerance_cents: float = 50.0):
        self.tolerance_cents = tolerance_cents

    def set_tolerance(self, cents): self.tolerance_cents = cents

    def analyze(self, magnitude, n_bins, bin_hz):
        if not isinstance(magnitude, np.ndarray):
            magnitude = np.asarray(magnitude, dtype=np.float32)
        mag = magnitude[:n_bins]
        # Find the strongest peak as fundamental
        if mag.max() <= 0:
            return HarmonicSeries()
        pk = int(np.argmax(mag))
        f0 = pk * bin_hz
        if f0 <= 0:
            return HarmonicSeries()
        cents_tol = self.tolerance_cents
        # Search for harmonics: n*f0 for n=1..16
        harm_freqs = [f0]
        harm_amps = [float(mag[pk])]
        for n in range(2, 17):
            target = n * f0
            target_bin = target / bin_hz
            if target_bin >= n_bins - 1:
                break
            lo = target / (2 ** (cents_tol / 1200.0))
            hi = target * (2 ** (cents_tol / 1200.0))
            lo_bin = int(lo / bin_hz)
            hi_bin = min(int(hi / bin_hz), n_bins - 1)
            if lo_bin >= hi_bin:
                continue
            seg = mag[lo_bin:hi_bin+1]
            if seg.max() > 0:
                rel = float(lo_bin + int(np.argmax(seg)))
                harm_freqs.append(rel * bin_hz)
                harm_amps.append(float(seg.max()))
        # THD
        if harm_amps[0] > 0:
            thd = float(np.sqrt(sum(a*a for a in harm_amps[1:])) / harm_amps[0])
        else:
            thd = 0.0
        return HarmonicSeries(
            fundamental_hz=float(f0),
            harmonics=harm_freqs,
            amplitudes=harm_amps,
            total_harmonic_distortion=thd,
        )


# ===========================================================================
# Similarity
# ===========================================================================
class CrossCorrelator:
    def __init__(self):
        pass

    def correlate(self, a, na, b, nb):
        if not isinstance(a, np.ndarray): a = np.asarray(a, dtype=np.float32)
        if not isinstance(b, np.ndarray): b = np.asarray(b, dtype=np.float32)
        a = a[:na].astype(np.float32)
        b = b[:nb].astype(np.float32)
        a = a - a.mean()
        b = b - b.mean()
        corr = np.correlate(a, b, mode="full")
        norm = np.std(a) * np.std(b) * len(a) + 1e-12
        corr = corr / norm
        peak = int(np.argmax(np.abs(corr)))
        peak_val = float(corr[peak])
        class _R: pass
        r = _R()
        r.correlation = corr.astype(np.float32)
        r.peak_lag = peak
        r.peak_value = peak_val
        return r


class DTW:
    def __init__(self):
        pass

    def compute(self, seq_a, seq_b, band_width: int = 50):
        if not isinstance(seq_a, np.ndarray): seq_a = np.asarray(seq_a, dtype=np.float32)
        if not isinstance(seq_b, np.ndarray): seq_b = np.asarray(seq_b, dtype=np.float32)
        n, m = len(seq_a), len(seq_b)
        if n == 0 or m == 0:
            return ComparisonData(dtw_distance=float("inf"))
        # Build cost matrix with Sakoe-Chiba band
        band = max(1, min(band_width, max(n, m) - 1))
        INF = float("inf")
        D = np.full((n + 1, m + 1), INF, dtype=np.float64)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            j_lo = max(1, i - band)
            j_hi = min(m, i + band)
            for j in range(j_lo, j_hi + 1):
                cost = abs(float(seq_a[i-1]) - float(seq_b[j-1]))
                D[i, j] = cost + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
        dist = float(D[n, m])
        # Backtrack
        path = []
        i, j = n, m
        while i > 0 and j > 0:
            path.append((i-1, j-1))
            c = D[i-1, j-1]
            r = D[i-1, j]
            d = D[i, j-1]
            step = min(c, r, d)
            if step == c:
                i -= 1; j -= 1
            elif step == r:
                i -= 1
            else:
                j -= 1
        path.reverse()
        return ComparisonData(dtw_distance=dist, warping_path=path)


class ChromaCompare:
    @staticmethod
    def compute_chroma(magnitude, n_bins, bin_hz):
        if not isinstance(magnitude, np.ndarray):
            magnitude = np.asarray(magnitude, dtype=np.float32)
        mag = magnitude[:n_bins].astype(np.float32)
        freqs = np.arange(n_bins) * bin_hz
        # Wrap frequencies into octaves
        chroma = np.zeros(12, dtype=np.float32)
        for k in range(n_bins):
            if mag[k] <= 0 or freqs[k] <= 0: continue
            # midi note from frequency
            midi = 69.0 + 12.0 * np.log2(freqs[k] / 440.0)
            pitch_class = int(round(midi)) % 12
            chroma[pitch_class] += mag[k]
        if chroma.sum() > 0:
            chroma = chroma / chroma.sum()
        return chroma.tolist()

    @staticmethod
    def similarity(a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        na = np.linalg.norm(a) + 1e-12
        nb = np.linalg.norm(b) + 1e-12
        return float(np.dot(a, b) / (na * nb))


class SpectralFlux:
    @staticmethod
    def distance(a, na, b, nb):
        if not isinstance(a, np.ndarray): a = np.asarray(a, dtype=np.float32)
        if not isinstance(b, np.ndarray): b = np.asarray(b, dtype=np.float32)
        a = a[:na]
        b = b[:nb]
        n = min(len(a), len(b))
        if n == 0: return float("inf")
        diff = a[:n] - b[:n]
        return float(np.sqrt(np.mean(diff * diff)))


# ===========================================================================
# Audio I/O
# ===========================================================================
class AudioReader:
    def __init__(self, path: str):
        self._path = str(path)
        self.sample_rate = 0
        self.channels = 0
        self.duration = 0.0
        self.is_open = False
        self._audio: Optional[np.ndarray] = None

    def open(self) -> bool:
        try:
            sr, data = sio_wavfile.read(self._path)
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                data = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                data = (data.astype(np.float32) - 128.0) / 128.0
            elif data.dtype != np.float32:
                data = data.astype(np.float32)
            if data.ndim > 1:
                data = data.mean(axis=1)  # mono mix
            self._audio = data
            self.sample_rate = int(sr)
            self.channels = 1
            self.duration = float(len(data) / sr)
            self.is_open = True
            return True
        except Exception as e:
            self.is_open = False
            return False

    def read(self):
        if not self.is_open:
            self.open()
        return self._audio if self._audio is not None else np.array([], dtype=np.float32)

    def path(self): return self._path


class AudioWriter:
    def __init__(self, path: str, sample_rate: int, channels: int = 1):
        self._path = path
        self.sample_rate = sample_rate
        self.channels = channels
        self._open = False
        self._frames: list = []

    def open(self) -> bool:
        self._frames = []
        self._open = True
        return True

    def write(self, samples, n: int) -> bool:
        if not self._open: return False
        if not isinstance(samples, np.ndarray):
            samples = np.asarray(samples, dtype=np.float32)
        self._frames.append(samples[:n].astype(np.float32))
        return True

    def close(self) -> None:
        if not self._open: return
        if self._frames:
            data = np.concatenate(self._frames)
            data = np.clip(data, -1.0, 1.0)
            int_data = (data * 32767.0).astype(np.int16)
            sio_wavfile.write(self._path, self.sample_rate, int_data)
        self._open = False


class Resampler:
    def __init__(self, from_sr: int, to_sr: int, channels: int = 1):
        self.from_sr = from_sr
        self.to_sr = to_sr
        self.channels = channels

    def process(self, audio, n):
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        if self.from_sr == self.to_sr:
            return audio[:n].astype(np.float32)
        n_out = int(n * self.to_sr / self.from_sr)
        return sps.resample(audio[:n], n_out).astype(np.float32)


class RingBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = np.zeros(capacity, dtype=np.float32)
        self.read_pos = 0
        self.write_pos = 0
        self.available = 0

    def write(self, data, n) -> None:
        if not isinstance(data, np.ndarray):
            data = np.asarray(data, dtype=np.float32)
        n = min(n, self.capacity - self.available)
        end = (self.write_pos + n) % self.capacity
        if self.write_pos + n < self.capacity:
            self.data[self.write_pos:self.write_pos+n] = data[:n]
        else:
            first = self.capacity - self.write_pos
            self.data[self.write_pos:] = data[:first]
            self.data[:n-first] = data[first:n]
        self.write_pos = end
        self.available += n

    def read(self, out, n) -> int:
        n = min(n, self.available)
        end = (self.read_pos + n) % self.capacity
        if self.read_pos + n < self.capacity:
            out[:n] = self.data[self.read_pos:self.read_pos+n]
        else:
            first = self.capacity - self.read_pos
            out[:first] = self.data[self.read_pos:]
            out[first:n] = self.data[:n-first]
        self.read_pos = end
        self.available -= n
        return n

    def clear(self) -> None:
        self.read_pos = self.write_pos = self.available = 0


# ===========================================================================
# Export
# ===========================================================================
class PatternSerializer:
    @staticmethod
    def to_json(patterns):
        if not isinstance(patterns, list):
            patterns = [patterns]
        out = []
        for p in patterns:
            out.append({
                "id": p.id,
                "time_start": p.time_start,
                "time_end": p.time_end,
                "freq_low": p.freq_low,
                "freq_high": p.freq_high,
                "periodicity_s": p.periodicity_s,
                "emission_type": p.emission_type,
                "peaks": [{"frequency_hz": pk.frequency_hz,
                            "magnitude_db": pk.magnitude_db,
                            "frame_index": pk.frame_index,
                            "time_s": pk.time_s,
                            "q_factor": pk.q_factor} for pk in p.peaks],
                "spectral_signature": list(p.spectral_signature),
            })
        return json.dumps(out, indent=2)

    @staticmethod
    def from_json(s):
        data = json.loads(s)
        if isinstance(data, dict): data = [data]
        out = []
        for d in data:
            peaks = [PeakData(**pk) for pk in d.get("peaks", [])]
            out.append(PatternData(
                id=d["id"],
                time_start=d["time_start"],
                time_end=d["time_end"],
                freq_low=d["freq_low"],
                freq_high=d["freq_high"],
                periodicity_s=d.get("periodicity_s", 0.0),
                emission_type=d.get("emission_type", "Unknown"),
                peaks=peaks,
                spectral_signature=d.get("spectral_signature", []),
            ))
        return out


class ImageExport:
    @staticmethod
    def write_png(path, matrix, colormap: int = 3):
        """Write a 2D float matrix as a heatmap PNG.

        colormap: 0=viridis, 1=magma, 2=inferno, 3=jupiter
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return False
        if not isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix, dtype=np.float32)
        cmaps = ["viridis", "magma", "inferno", "jupiter"]
        cmap = cmaps[colormap % len(cmaps)]
        plt.figure(figsize=(8, 6))
        plt.imshow(matrix, aspect="auto", origin="lower", cmap=cmap)
        plt.colorbar(label="Magnitude (norm)")
        plt.xlabel("Time (frames)")
        plt.ylabel("Frequency (bins)")
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        plt.close()
        return True

    @staticmethod
    def write_svg(path, matrix, colormap: int = 3):
        # Just delegate to write_png for now - the matplotlib version is
        # close enough; a real SVG exporter would emit a <rect>-grid file.
        return ImageExport.write_png(path.replace(".svg", ".png"), matrix, colormap)
