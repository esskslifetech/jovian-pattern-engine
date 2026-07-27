"""Convert patterns to MIDI (sonification / DAW import)."""
from __future__ import annotations
from pathlib import Path
import math

from ..pattern.pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("export.midi")


def _hz_to_midi(hz: float) -> int:
    if hz <= 0: return 60
    return max(0, min(127, int(round(69 + 12 * math.log2(hz / 440.0)))))


class MIDIExporter:
    """Write a Type-0 MIDI file representing patterns as notes."""

    def __init__(self, output_path: str | Path = "data/exports/patterns.mid",
                 ticks_per_beat: int = 480,
                 bpm: float = 120.0):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.ticks_per_beat = ticks_per_beat
        self.bpm = bpm

    def export(self, patterns: list[Pattern],
                 start_offset_s: float = 0.0) -> Path:
        """Write a list of patterns as MIDI notes."""
        events = []  # (tick, type, note, vel)
        for p in patterns:
            if p.center_freq_hz <= 0: continue
            note = _hz_to_midi(p.center_freq_hz)
            on_t = int((p.time_start + start_offset_s) * self.bpm / 60.0 * self.ticks_per_beat)
            off_t = int((p.time_end + start_offset_s) * self.bpm / 60.0 * self.ticks_per_beat)
            vel = min(127, max(40, int(80 + 40 * p.spectral_signature.mean() if p.spectral_signature is not None else 80)))
            events.append((on_t, "on", note, vel))
            events.append((off_t, "off", note, vel))
        events.sort()
        data = self._build_midi(events)
        self.output_path.write_bytes(data)
        log.info(f"Wrote {len(patterns)} patterns as MIDI to {self.output_path}")
        return self.output_path

    def _build_midi(self, events: list) -> bytes:
        """Build a Type-0 MIDI file from a list of (tick, type, note, vel) events."""
        import io, struct
        buf = io.BytesIO()
        # Header
        buf.write(b"MThd")
        buf.write(struct.pack(">I", 6))     # header length
        buf.write(struct.pack(">H", 0))     # format 0
        buf.write(struct.pack(">H", 1))     # n tracks
        buf.write(struct.pack(">H", self.ticks_per_beat))
        # Track
        track = io.BytesIO()
        last_tick = 0
        for t, kind, note, vel in events:
            delta = t - last_tick
            track.write(self._varlen(delta))
            if kind == "on":
                track.write(bytes([0x90, note & 0x7F, vel & 0x7F]))
            else:
                track.write(bytes([0x80, note & 0x7F, 0]))
            last_tick = t
        # End-of-track meta
        track.write(self._varlen(0))
        track.write(bytes([0xFF, 0x2F, 0x00]))
        # Tempo meta
        tempo = int(60_000_000 / self.bpm)
        track_data = io.BytesIO()
        track_data.write(self._varlen(0))
        track_data.write(bytes([0xFF, 0x51, 0x03]))
        track_data.write(struct.pack(">I", tempo)[1:])  # 24-bit
        # Combine
        body = track_data.getvalue() + track.getvalue()
        buf.write(b"MTrk")
        buf.write(struct.pack(">I", len(body)))
        buf.write(body)
        return buf.getvalue()

    @staticmethod
    def _varlen(value: int) -> bytes:
        buf = bytearray()
        buf.append(value & 0x7F)
        value >>= 7
        while value > 0:
            buf.append((value & 0x7F) | 0x80)
            value >>= 7
        return bytes(reversed(buf))
