"""Audio file loader with validation."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Optional
import soundfile as sf

from ..core.logger import get_logger

log = get_logger("audio.loader")


class AudioLoader:
    """Loads audio files and validates them for JPE analysis."""

    SUPPORTED_FORMATS = {".wav", ".flac", ".ogg", ".aiff", ".au"}

    def __init__(self):
        self.last_path: Optional[Path] = None
        self.last_audio: Optional[np.ndarray] = None
        self.last_sr: int = 0
        self.last_duration: float = 0.0

    def load(self, path: str | Path) -> tuple[np.ndarray, int]:
        """Load an audio file. Returns (mono float32 array, sample_rate)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format {path.suffix}. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )
        data, sr = sf.read(str(path), always_2d=False)
        if data.dtype != np.float32:
            if np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.float32) / np.iinfo(data.dtype).max
            else:
                data = data.astype(np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32)
        self.last_path = path
        self.last_audio = data
        self.last_sr = int(sr)
        self.last_duration = float(len(data) / sr)
        log.info(
            f"Loaded {path.name}: sr={sr}, dur={self.last_duration:.2f}s, "
            f"samples={len(data)}"
        )
        return data, int(sr)

    def can_load(self, path: str | Path) -> bool:
        return Path(path).suffix.lower() in self.SUPPORTED_FORMATS
