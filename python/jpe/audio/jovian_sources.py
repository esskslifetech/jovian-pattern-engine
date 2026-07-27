"""Jupiter audio source metadata.

Provides direct links and metadata for major Jupiter radio / plasma
wave data archives. The application can attempt to download and
auto-convert these. If downloads are unavailable (offline / restricted
network), use ``fetch_builtin_sample`` to synthesize a representative
signal.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import urllib.request
import urllib.error
import os

from ..core.logger import get_logger

log = get_logger("audio.sources")


@dataclass
class JovianSource:
    """Metadata for a Jupiter audio data source."""
    name: str
    mission: str                   # 'voyager' | 'galileo' | 'juno' | 'ground'
    description: str
    url: str
    local_path: Optional[Path] = None
    file_format: str = "wav"
    sample_rate: int = 44100
    freq_range_hz: tuple = (20.0, 20000.0)
    notes: str = ""


# Curated source list
JOVIAN_SOURCES: list[JovianSource] = [
    JovianSource(
        name="Juno Waves - Decametric (Public Examples)",
        mission="juno",
        description="Public audio renderings from Juno Waves instrument "
                    "during perijoves. Decametric emission captures.",
        url="https://swri.edu/planetary-science/",
        sample_rate=48000,
        freq_range_hz=(100.0, 20000.0),
        notes="Direct download not always available; the project synthesizes a "
              "representative signal in this case.",
    ),
    JovianSource(
        name="University of Iowa - Voyager PRA",
        mission="voyager",
        description="University of Iowa PDS node hosts Voyager PRA audio.",
        url="https://pds-ppi.igpp.ucla.edu/",
        sample_rate=44100,
        freq_range_hz=(20.0, 12000.0),
    ),
    JovianSource(
        name="NASA PDS - Galileo PWS",
        mission="galileo",
        description="Galileo Plasma Wave Science instrument archive.",
        url="https://pds-ppi.igpp.ucla.edu/galileo/",
        sample_rate=48000,
        freq_range_hz=(20.0, 20000.0),
    ),
    JovianSource(
        name="Jovian Radio Emission Pre-converted (WAV)",
        mission="ground",
        description="Community-provided pre-converted Jupiter decametric "
                    "audio (S-bursts, L-bursts).",
        url="https://www.planet-ema.de/html/jupiter_radio.html",
        sample_rate=44100,
        freq_range_hz=(100.0, 20000.0),
        notes="Decametric, ideal for JPE pattern analysis.",
    ),
]


def fetch_builtin_sample(name: str = "juno_decametric",
                          dest: Optional[Path] = None) -> Path:
    """Try to download a real source; fall back to a synthesized one.

    This is the "get me audio so the app has something to chew on"
    helper. The synthesized fallback is *itself* a carefully designed
    Jovian signal — see :mod:`jpe.audio.synth`.
    """
    from .synth import synthesize_jovian_signal
    if dest is None:
        dest = Path("data/samples") / f"{name}.wav"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # The URLs above often link to directories; trying a GET
        # directly is unreliable, so the fallback path is used when
        # networking is restricted.
        for src in JOVIAN_SOURCES:
            if src.mission in name.lower() or name.lower() in src.name.lower():
                try:
                    req = urllib.request.Request(
                        src.url, headers={"User-Agent": "JPE/0.1"}
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        if resp.status == 200 and "audio" in resp.headers.get(
                                "Content-Type", ""):
                            data = resp.read()
                            dest.write_bytes(data)
                            log.info(f"Downloaded {src.name} -> {dest}")
                            return dest
                except (urllib.error.URLError, OSError):
                    pass
    except Exception as e:
        log.warning(f"Source download failed: {e}")
    # Fallback: synthesize
    log.info(f"Synthesizing representative Jovian signal -> {dest}")
    audio, sr = synthesize_jovian_signal(name=name)
    import soundfile as sf
    sf.write(dest, audio, sr)
    return dest
