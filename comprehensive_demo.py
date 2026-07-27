"""Comprehensive end-to-end JPE demo.

Builds a project, loads multiple Jovian-style audio sources, runs
analysis, compares all patterns, builds a connection graph, clusters,
generates visualizations and exports, and finally produces an HTML
report. This exercises every layer of the system.
"""
import sys
import os
import time as _time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))

from jpe.core.project import Project
from jpe.core.logger import setup_logging
from jpe.audio.jovian_sources import fetch_builtin_sample
from jpe.audio.synth import synthesize_jovian_signal
from jpe.pattern.analyzer import PatternAnalyzer
from jpe.comparison.comparator import PatternComparator
from jpe.comparison.matrix import ComparisonMatrix
from jpe.pattern.connector import PatternConnector
from jpe.ml import FeatureExtractor, PatternClusterer, DimensionalityReducer
from jpe.ml.dimensionality import DimensionalityReducer as DR
from jpe.export.image_exporter import ImageExporter
from jpe.export.data_exporter import DataExporter
from jpe.export.midi_exporter import MIDIExporter
from jpe.export.report_generator import ReportGenerator
from jpe.dsp import STFT, Spectrogram, PeakDetector
from jpe.audio.loader import AudioLoader
import numpy as np
import soundfile as sf


setup_logging("info")

print("=" * 70)
print(" Jovian Pattern Engine — Comprehensive Demo")
print("=" * 70)
t0 = _time.time()

# Step 1: Build project
print("\n[1/9] Building project…")
project = Project(name="JPE Comprehensive Demo")
print(f"  Project: {project.name} (id={project.id})")

# Step 2: Generate multiple Jovian audio sources
print("\n[2/9] Generating Jovian-style audio sources…")
samples_dir = Path("data/samples")
samples_dir.mkdir(parents=True, exist_ok=True)
# Use well-behaved signals for the demo
sources = ["s_burst", "test_tones"]
for name in sources:
    path = fetch_builtin_sample(name, dest=samples_dir / f"{name}.wav")
    print(f"  {name}: {path}")

# Step 3: Load all 3 into the project
print("\n[3/9] Loading all 3 audio files into the project…")
for name in sources:
    path = samples_dir / f"{name}.wav"
    entry = project.add_audio_file(path, mission=name.split("_")[0])
    print(f"  {entry.path.name}: sr={entry.sample_rate}, dur={entry.duration:.2f}s")

# Step 4: Analyze each file
print("\n[4/9] Analyzing each file…")
for name in sources:
    path = samples_dir / f"{name}.wav"
    # Use 2048 FFT for speed (still good resolution)
    analyzer = PatternAnalyzer(fft_size=2048, hop_size=512, peak_threshold_db=-45.0)
    patterns = analyzer.analyze_file(path)
    for p in patterns:
        p.metadata["mission"] = name
        if not p.tags:
            p.tags = [name]
    project.add_patterns(patterns)
    print(f"  {name}: {len(patterns)} patterns")

print(f"  Total patterns in catalog: {len(project.catalog)}")

# Step 5: Pairwise comparison
print("\n[5/9] Pairwise comparison…")
matrix = project.compare_all()
print(f"  Performed {len(matrix.results)} comparisons")
top = matrix.top_k(5)
print(f"  Top 5 most similar pairs:")
for r in top:
    a = project.catalog[r.pattern_a_id]
    b = project.catalog[r.pattern_b_id]
    print(f"    {a.name} ↔ {b.name}: composite={r.composite:.3f}")

# Step 6: Connection graph
print("\n[6/9] Building connection graph (multiple methods)…")
g = project.build_connection_graph(methods=["spectral_similar", "temporal_recur"])
print(f"  Graph: {len(g.nodes)} nodes, {len(g.edges)} edges")
# Stats by connection type
from collections import Counter
type_counts = Counter(e.connection_type for e in g.edges)
for t, c in type_counts.most_common():
    print(f"    {t}: {c} edges")
print(f"  Communities: {len(g.communities())}")

# Step 7: ML clustering & dimensionality reduction
print("\n[7/9] ML clustering + 2D projection…")
patterns = project.catalog.all()
cl = PatternClusterer().cluster(patterns, "dbscan", eps=1.5)
print(f"  DBSCAN: {cl.n_clusters} clusters, {cl.noise_count} noise points")
X = FeatureExtractor().extract_batch(patterns)
X_tsne = DR("tsne").reduce(X, 2)
X_pca = DR("pca").reduce(X, 2)

# Step 8: Export visualizations
print("\n[8/9] Exporting visualizations and data…")
out = Path("data/exports")
out.mkdir(parents=True, exist_ok=True)
# Spectrogram of the test_tones source
audio, sr = AudioLoader().load(samples_dir / "test_tones.wav")
stft = STFT(2048, 512)
spec = stft.compute(audio, len(audio), sr)
db = Spectrogram(log_scale=True).generate(spec, sr, 512)
db_norm = Spectrogram().normalize(db)
freq = np.linspace(0, sr/2, db_norm.shape[0])
time = np.arange(db_norm.shape[1]) * 512 / sr
ImageExporter().spectrogram(db_norm, out / "spectrogram.png",
                              title="Jovian test signal",
                              time_axis=time, freq_axis=freq)
# Connection graph
ImageExporter().pattern_graph(g, out / "connection_graph.png",
                                title="Pattern connection graph")
# Cluster maps
ImageExporter().cluster_map(X_pca, cl.labels, out / "cluster_pca.png",
                              title="Patterns - PCA")
ImageExporter().cluster_map(X_tsne, cl.labels, out / "cluster_tsne.png",
                              title="Patterns - t-SNE")
# Diff for a top pair
if top:
    from jpe.comparison.diff_engine import DiffEngine
    a = project.catalog[top[0].pattern_a_id]
    b = project.catalog[top[0].pattern_b_id]
    DiffEngine().render(a, b, out / "diff_top_pair.png")
# Data exports
DataExporter().to_csv(patterns, out / "patterns.csv")
DataExporter().to_json(patterns, out / "patterns.json")
DataExporter().comparison_matrix_csv(
    [p.id for p in patterns], matrix.matrix, out / "comparison_matrix.csv"
)
# MIDI sonification
MIDIExporter(out / "patterns.mid").export(patterns[:20])
# Report
image_paths = {
    "Spectrogram": out / "spectrogram.png",
    "Connection graph": out / "connection_graph.png",
    "Cluster map (PCA)": out / "cluster_pca.png",
    "Cluster map (t-SNE)": out / "cluster_tsne.png",
    "Diff (top pair)": out / "diff_top_pair.png",
}
report = ReportGenerator().generate("JPE Comprehensive Demo",
                                       patterns, project.comparisons, g,
                                       image_paths)
print(f"  Exported:")
for p in sorted(out.glob("*.png")):
    print(f"    {p.name}  ({p.stat().st_size // 1024} KB)")
for p in sorted(out.glob("*.csv")) + sorted(out.glob("*.json")) + sorted(out.glob("*.mid")) + sorted(out.glob("*.html")):
    print(f"    {p.name}  ({p.stat().st_size // 1024} KB)")

# Step 9: Database stats
print("\n[9/9] Database statistics…")
s = project.db.stats()
for tbl, count in s.items():
    print(f"  {tbl}: {count} rows")

# Close
project.close()

elapsed = _time.time() - t0
print("\n" + "=" * 70)
print(f" Demo complete in {elapsed:.1f}s")
print("=" * 70)
