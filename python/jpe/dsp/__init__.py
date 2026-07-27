"""DSP module.

Mirrors the C++ DSP core (`cpp/include/jpe/dsp/`). When the C++
extension ``jpe_core`` is built and importable, it is preferred.
Otherwise a NumPy/SciPy-based fallback with the *same* Python API is used,
so the rest of the application is unchanged regardless of which backend
is active.
"""
from .dsp_backend import (
    FFTEngine, STFT, Spectrogram, WaveletTransform,
    MelFilterbank, BandpassFilter,
    PeakDetector, PatternExtractor, OnsetDetector,
    ModulationTracker, HarmonicAnalyzer,
    CrossCorrelator, DTW, ChromaCompare, SpectralFlux,
    AudioReader, AudioWriter, Resampler, RingBuffer,
    ImageExport, PatternSerializer,
    HAS_CPP_BACKEND,
    backend_name,
    WindowType, PeakData, PatternData, ComparisonData,
    ModulationParams, HarmonicSeries,
)

__all__ = [
    "FFTEngine", "STFT", "Spectrogram", "WaveletTransform",
    "MelFilterbank", "BandpassFilter",
    "PeakDetector", "PatternExtractor", "OnsetDetector",
    "ModulationTracker", "HarmonicAnalyzer",
    "CrossCorrelator", "DTW", "ChromaCompare", "SpectralFlux",
    "AudioReader", "AudioWriter", "Resampler", "RingBuffer",
    "ImageExport", "PatternSerializer",
    "HAS_CPP_BACKEND", "backend_name",
    "WindowType", "PeakData", "PatternData", "ComparisonData",
    "ModulationParams", "HarmonicSeries",
]
