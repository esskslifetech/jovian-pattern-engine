"""Visual diff between two patterns."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..pattern.pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("comparison.diff")


class DiffEngine:
    """Generates a side-by-side diff visualization between two patterns."""

    def __init__(self):
        pass

    def render(self, a: Pattern, b: Pattern, output_path: str) -> bool:
        sa = a.spectral_signature if a.spectral_signature is not None else np.zeros(64)
        sb = b.spectral_signature if b.spectral_signature is not None else np.zeros(64)
        n = max(len(sa), len(sb))
        if len(sa) != n:
            sa = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sa)), sa)
        if len(sb) != n:
            sb = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sb)), sb)
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        axes[0].plot(sa, label=a.name, color="#d4763c")
        axes[0].set_title(f"Spectral signature: {a.name}")
        axes[0].set_ylabel("Magnitude")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(sb, label=b.name, color="#7eb6d6")
        axes[1].set_title(f"Spectral signature: {b.name}")
        axes[1].set_ylabel("Magnitude")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        diff = sa - sb
        axes[2].bar(range(len(diff)), diff, color="#c9a227", alpha=0.7)
        axes[2].set_title("Difference (a - b)")
        axes[2].set_xlabel("Spectral bin")
        axes[2].set_ylabel("Δ Magnitude")
        axes[2].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote diff visualization to {output_path}")
        return True
