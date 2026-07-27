"""Preprocess audio: normalize, DC removal, resample, bandpass filter."""
from __future__ import annotations
import numpy as np
from typing import Optional
from scipy import signal as sps
from scipy.io import wavfile as sio_wavfile

from ..core.config import config
from ..core.logger import get_logger

log = get_logger("audio.preprocessor")


class Preprocessor:
    """Normalize, denoise, resample Jupiter audio to a common internal rate."""

    def __init__(self, target_sr: int = 48000):
        self.target_sr = target_sr

    def process(self, audio: np.ndarray, sr: int,
                normalize: bool = True,
                remove_dc: bool = True,
                resample: bool = True,
                bandpass: Optional[tuple] = None) -> tuple[np.ndarray, int]:
        x = audio.astype(np.float32, copy=True)
        if remove_dc:
            x = x - x.mean()
        if normalize:
            peak = float(np.max(np.abs(x))) + 1e-9
            if peak > 0:
                x = x * (0.99 / peak)
        if bandpass is not None:
            lo, hi = bandpass
            nyq = sr / 2.0
            if lo > 0 and hi < nyq:
                sos = sps.butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
                x = sps.sosfilt(sos, x).astype(np.float32)
        if resample and sr != self.target_sr:
            n_out = int(len(x) * self.target_sr / sr)
            x = sps.resample(x, n_out).astype(np.float32)
            sr = self.target_sr
        return x, sr

    def process_file(self, path: str, **kwargs) -> tuple[np.ndarray, int]:
        sr, data = sio_wavfile.read(path)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        if data.ndim > 1:
            data = data.mean(axis=1)
        return self.process(data, sr, **kwargs)
