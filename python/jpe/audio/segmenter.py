"""Audio segmentation by energy envelope."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class AudioSegment:
    start_sample: int
    end_sample: int
    start_s: float
    end_s: float
    rms: float
    label: str = ""

    def duration_s(self) -> float:
        return self.end_s - self.start_s


class Segmenter:
    """Energy-based segmentation. Useful for isolating Jupiter bursts."""

    def __init__(self, threshold_db: float = -30.0,
                 min_duration_ms: float = 50.0,
                 frame_ms: float = 20.0,
                 sample_rate: int = 48000):
        self.threshold_db = threshold_db
        self.min_duration_ms = min_duration_ms
        self.frame_ms = frame_ms
        self.sample_rate = sample_rate

    def segment(self, audio: np.ndarray) -> List[AudioSegment]:
        sr = self.sample_rate
        frame = max(int(self.frame_ms * sr / 1000), 64)
        hop = frame // 2
        n = len(audio)
        if n < frame:
            return [AudioSegment(0, n, 0.0, n / sr, 0.0, "full")]
        nframes = (n - frame) // hop
        if nframes <= 0:
            return [AudioSegment(0, n, 0.0, n / sr, 0.0, "full")]
        # RMS per frame
        rms = np.zeros(nframes, dtype=np.float32)
        for i in range(nframes):
            s = audio[i * hop: i * hop + frame]
            rms[i] = float(np.sqrt(np.mean(s * s) + 1e-12))
        # Convert to dB
        rms_db = 20 * np.log10(rms + 1e-9)
        # Threshold-relative: above mean of upper 10%
        ref = float(np.mean(np.sort(rms_db)[-max(1, nframes // 10):])) - 20
        threshold = max(self.threshold_db, ref)
        above = rms_db > threshold
        # Find contiguous runs
        segments: List[AudioSegment] = []
        min_frames = max(int(self.min_duration_ms * sr / 1000 / hop), 1)
        i = 0
        while i < nframes:
            if above[i]:
                j = i
                while j < nframes and above[j]:
                    j += 1
                if (j - i) >= min_frames:
                    s0 = i * hop
                    s1 = min(j * hop + frame, n)
                    seg_rms = float(np.sqrt(np.mean(audio[s0:s1] ** 2)))
                    segments.append(AudioSegment(
                        start_sample=s0,
                        end_sample=s1,
                        start_s=s0 / sr,
                        end_s=s1 / sr,
                        rms=seg_rms,
                    ))
                i = j
            else:
                i += 1
        return segments
