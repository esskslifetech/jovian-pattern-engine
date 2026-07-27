"""Image exporter: spectrograms, waveforms, graphs -> PNG/SVG/PDF."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ..core.logger import get_logger

log = get_logger("export.image")


# Register a custom "Jupiter" colormap
def _register_jupiter_colormap():
    """Deep browns -> orange -> cream. Maps 0..1 to RGB."""
    from matplotlib.colors import LinearSegmentedColormap
    jupiter = LinearSegmentedColormap.from_list(
        "jupiter",
        [
            (0.00, "#1a0e08"),
            (0.15, "#3a1e0e"),
            (0.35, "#8c3a16"),
            (0.55, "#d4763c"),
            (0.75, "#e8a14c"),
            (0.90, "#f3d5a0"),
            (1.00, "#fff2d6"),
        ],
        N=256,
    )
    try:
        plt.register_cmap("jupiter", jupiter)
    except Exception:
        pass
    try:
        plt.colormaps.register(cmap=jupiter, name="jupiter")
    except Exception:
        pass
    plt.cm.jupiter = jupiter  # type: ignore
    return jupiter


JUPITER_CMAP = _register_jupiter_colormap()


def _resolve_cmap(name: str):
    """Return a Colormap object, falling back gracefully."""
    name = (name or "viridis").lower()
    if name == "jupiter":
        return JUPITER_CMAP
    try:
        from matplotlib import colormaps
        return colormaps.get_cmap(name)
    except Exception:
        return colormaps.get_cmap("viridis")


class ImageExporter:
    """Save visualizations to PNG/SVG/PDF."""

    def __init__(self, dpi: int = 200, colormap: str = "jupiter"):
        self.dpi = dpi
        self.colormap = _resolve_cmap(colormap)

    def spectrogram(self, matrix: np.ndarray, output_path: str | Path,
                     title: str = "Spectrogram",
                     time_axis: Optional[np.ndarray] = None,
                     freq_axis: Optional[np.ndarray] = None,
                     fmt: str = "png") -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix, dtype=np.float32)
        # Auto-normalize to 0..1 (works for both raw dB and already-normalized)
        if matrix.max() - matrix.min() > 1.5:
            m_min, m_max = float(np.percentile(matrix, 5)), float(np.percentile(matrix, 99))
            if m_max - m_min < 1e-6: m_max = m_min + 1.0
            matrix = np.clip((matrix - m_min) / (m_max - m_min), 0, 1)
        else:
            matrix = np.clip(matrix, 0, 1)
        fig, ax = plt.subplots(figsize=(10, 5))
        if time_axis is None:
            time_axis = np.arange(matrix.shape[1])
        if freq_axis is None:
            freq_axis = np.arange(matrix.shape[0])
        extent = [time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]]
        im = ax.imshow(matrix, aspect="auto", origin="lower",
                        extent=extent, cmap=self.colormap)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Magnitude (norm.)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote spectrogram to {output_path}")
        return output_path

    def waveform(self, audio: np.ndarray, sr: int, output_path: str | Path,
                  title: str = "Waveform",
                  pattern_markers: list | None = None,
                  fmt: str = "png") -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        t = np.arange(len(audio)) / sr
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(t, audio, color="#d4763c", linewidth=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.set_xlim(0, t[-1])
        if pattern_markers:
            for m in pattern_markers:
                ax.axvspan(m.get("start", 0), m.get("end", 0),
                            alpha=0.25, color="#c9a227",
                            label=m.get("label", ""))
        if pattern_markers:
            ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote waveform to {output_path}")
        return output_path

    def comparison_view(self, a, b, a_audio, b_audio, sa, sb,
                          output_path: str | Path,
                          composite: float = 0.0,
                          fmt: str = "png") -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
        ax_w1 = fig.add_subplot(gs[0, 0])
        ax_w2 = fig.add_subplot(gs[0, 1])
        ax_s1 = fig.add_subplot(gs[1, 0], sharex=ax_w1)
        ax_s2 = fig.add_subplot(gs[1, 1], sharex=ax_w2)
        ax_d = fig.add_subplot(gs[2, :])
        t1 = np.arange(len(a_audio)) / sa
        t2 = np.arange(len(b_audio)) / sb
        ax_w1.plot(t1, a_audio, color="#d4763c", linewidth=0.4)
        ax_w1.set_title(f"A: {a.name}"); ax_w1.set_ylabel("Amplitude")
        ax_w2.plot(t2, b_audio, color="#7eb6d6", linewidth=0.4)
        ax_w2.set_title(f"B: {b.name}")
        # Spectrograms
        for ax, audio, sr, pat in [
            (ax_s1, a_audio, sa, a),
            (ax_s2, b_audio, sb, b),
        ]:
            if len(audio) > 256:
                f, t, Sxx = __import__("scipy.signal", fromlist=["spectrogram"]).spectrogram(
                    audio, fs=sr, nperseg=min(1024, len(audio)//4)
                )
                ax.pcolormesh(t, f, 10*np.log10(Sxx + 1e-9), shading="auto", cmap=self.colormap)
            ax.set_ylabel("Hz")
        # Diff
        n = max(len(a.spectral_signature or []), len(b.spectral_signature or []))
        sa_arr = np.zeros(n); sb_arr = np.zeros(n)
        if a.spectral_signature is not None:
            sa_arr[:len(a.spectral_signature)] = a.spectral_signature
        if b.spectral_signature is not None:
            sb_arr[:len(b.spectral_signature)] = b.spectral_signature
        ax_d.bar(np.arange(n), sa_arr - sb_arr, color="#c9a227", alpha=0.7)
        ax_d.set_title(f"Spectral difference (composite = {composite:.3f})")
        ax_d.set_xlabel("Spectral bin")
        fig.suptitle(f"Comparison: {a.name} ↔ {b.name}", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote comparison view to {output_path}")
        return output_path

    def pattern_graph(self, graph, output_path: str | Path,
                       title: str = "Pattern Connection Graph",
                       fmt: str = "png") -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        import networkx as nx
        G = graph.graph
        fig, ax = plt.subplots(figsize=(10, 8))
        if len(G) == 0:
            ax.text(0.5, 0.5, "(no patterns)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=20, color="#999")
            ax.set_axis_off()
        else:
            pos = nx.spring_layout(G, seed=42, k=0.6)
            # Color edges by type
            edge_types = {}
            for u, v, d in G.edges(data=True):
                edge_types.setdefault(d.get("type", "unknown"), []).append((u, v, d))
            colors = {
                "spectral": "#d4763c",
                "temporal_recurrence": "#7eb6d6",
                "ml_cluster": "#9bc46b",
                "harmonic": "#c9a227",
                "modulation": "#b070a0",
                "cross_file": "#5fa8a8",
                "unknown": "#888",
            }
            for t, edges in edge_types.items():
                nx.draw_networkx_edges(
                    G, pos, edgelist=[(u, v) for u, v, _ in edges],
                    edge_color=colors.get(t, "#888"),
                    width=[max(0.5, d.get("weight", 0.5) * 2) for _, _, d in edges],
                    alpha=0.7, ax=ax,
                )
            nx.draw_networkx_nodes(G, pos, node_size=300,
                                    node_color="#e8a14c", edgecolors="#0a0a0f",
                                    ax=ax)
            labels = {nid: G.nodes[nid].get("name", nid)[-8:] for nid in G.nodes}
            nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)
            # Legend
            handles = [plt.Line2D([0], [0], color=c, label=t)
                        for t, c in colors.items() if edge_types.get(t)]
            if handles:
                ax.legend(handles=handles, loc="best", fontsize=8)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote pattern graph to {output_path}")
        return output_path

    def cluster_map(self, X_2d, labels, output_path: str | Path,
                     title: str = "Pattern Cluster Map",
                     fmt: str = "png") -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 7))
        unique = np.unique(labels)
        cmap = plt.get_cmap("tab10", len(unique))
        for i, c in enumerate(unique):
            mask = labels == c
            label = f"Cluster {c}" if c >= 0 else "Noise"
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                        color=cmap(i), s=40, alpha=0.7, label=label,
                        edgecolors="#0a0a0f", linewidth=0.4)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Wrote cluster map to {output_path}")
        return output_path
