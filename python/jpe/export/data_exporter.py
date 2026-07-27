"""Data exporter: CSV / JSON / HDF5 for pattern metadata, features, matrices."""
from __future__ import annotations
from pathlib import Path
import json
import csv
import numpy as np

from ..pattern.pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("export.data")


class DataExporter:
    """Export pattern data in multiple formats."""

    def to_json(self, patterns: list[Pattern], output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump([p.to_dict() for p in patterns], f, indent=2, default=str)
        log.info(f"Wrote {len(patterns)} patterns (JSON) to {output_path}")
        return output_path

    def to_csv(self, patterns: list[Pattern], output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "id", "name", "source_file", "time_start", "time_end",
            "freq_low", "freq_high", "bandwidth_hz", "center_freq_hz",
            "emission_type", "periodicity", "duration_s", "n_peaks",
        ]
        with open(output_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for p in patterns:
                w.writerow({
                    "id": p.id, "name": p.name, "source_file": p.source_file,
                    "time_start": p.time_start, "time_end": p.time_end,
                    "freq_low": p.freq_low, "freq_high": p.freq_high,
                    "bandwidth_hz": p.bandwidth_hz, "center_freq_hz": p.center_freq_hz,
                    "emission_type": p.emission_type, "periodicity": p.periodicity,
                    "duration_s": p.duration_s, "n_peaks": len(p.peaks),
                })
        log.info(f"Wrote {len(patterns)} patterns (CSV) to {output_path}")
        return output_path

    def to_hdf5(self, patterns: list[Pattern], output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        import h5py
        with h5py.File(output_path, "w") as f:
            grp = f.create_group("patterns")
            for i, p in enumerate(patterns):
                pg = grp.create_group(p.id)
                pg.attrs["name"] = p.name
                pg.attrs["source_file"] = p.source_file
                pg.attrs["time_start"] = p.time_start
                pg.attrs["time_end"] = p.time_end
                pg.attrs["freq_low"] = p.freq_low
                pg.attrs["freq_high"] = p.freq_high
                pg.attrs["emission_type"] = p.emission_type
                pg.attrs["periodicity"] = p.periodicity
                if p.feature_vector is not None:
                    pg.create_dataset("feature_vector", data=p.feature_vector)
                if p.spectral_signature is not None:
                    pg.create_dataset("spectral_signature", data=p.spectral_signature)
                if p.thumbnail is not None:
                    pg.create_dataset("thumbnail", data=p.thumbnail)
        log.info(f"Wrote {len(patterns)} patterns (HDF5) to {output_path}")
        return output_path

    def comparison_matrix_csv(self, pattern_ids: list[str],
                                matrix: np.ndarray,
                                output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([""] + pattern_ids)
            for i, row_id in enumerate(pattern_ids):
                w.writerow([row_id] + [f"{v:.4f}" for v in matrix[i]])
        log.info(f"Wrote {matrix.shape} comparison matrix to {output_path}")
        return output_path
