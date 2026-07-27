"""Application configuration.

Loads jpe_config.yaml from the project root if present; otherwise uses
defaults. Exposes a singleton ``config`` and the ``JPEConfig`` class.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import os

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "jpe_config.yaml"


@dataclass
class JPEConfig:
    # ---- Analysis ----
    default_fft_size: int = 4096
    default_hop_size: int = 1024
    window_type: str = "hann"
    peak_threshold_db: float = -40.0
    min_pattern_duration: float = 0.05
    max_pattern_duration: float = 30.0
    target_sample_rate: int = 48000

    # ---- Comparison ----
    comparison_methods: list = field(default_factory=lambda: [
        "dtw", "cross_correlation", "spectral_flux", "chroma"
    ])
    dtw_band_width: int = 50
    composite_weights: dict = field(default_factory=lambda: {
        "dtw": 0.35,
        "cross_correlation": 0.25,
        "spectral_flux": 0.20,
        "chroma": 0.20,
    })

    # ---- Connection ----
    spectral_similarity_threshold: float = 0.80
    temporal_recurrence_threshold: float = 0.85
    enable_ml_clustering: bool = True
    clustering_method: str = "dbscan"
    clustering_eps: float = 1.5
    clustering_min_samples: int = 2

    # ---- Export ----
    default_image_format: str = "png"
    image_dpi: int = 200
    report_format: str = "html"

    # ---- GUI ----
    theme: str = "jupiter_dark"
    spectrogram_colormap: str = "jupiter"
    show_pattern_overlays: bool = True
    log_level: str = "info"
    window_width: int = 1600
    window_height: int = 1000

    # ---- Database ----
    database_path: str = "data/jpe_sessions.db"

    # ---- Internal sample data ----
    auto_load_synth_on_start: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path | str | None = None) -> None:
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        if _HAS_YAML:
            with open(path, "w") as f:
                yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        else:
            import json
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "JPEConfig":
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not path.exists():
            return cls()
        if _HAS_YAML:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        else:
            import json
            with open(path) as f:
                data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


config = JPEConfig.load()
