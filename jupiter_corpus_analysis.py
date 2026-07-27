"""Jupiter corpus analysis — LOW MEMORY version.

Processes each file in sequence, frees memory between, and uses
small per-file pattern caps to keep total count manageable.
"""
import sys
import os
import time as _time
from pathlib import Path
import json
import gc
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
cpp_path = ROOT / "cpp" / "build" / "python" / "jpe"
if any(cpp_path.glob("jpe_core*.so")):
    sys.path.insert(0, str(cpp_path))

from jpe.core.logger import setup_logging
setup_logging("warning")

from jpe.core.project import Project
from jpe.audio.loader import AudioLoader
from jpe.audio.preprocessor import Preprocessor
from jpe.pattern.analyzer import PatternAnalyzer
from jpe.comparison.comparator import PatternComparator
from jpe.pattern.connector import PatternConnector
from jpe.ml import FeatureExtractor, PatternClusterer, DimensionalityReducer
from jpe.export.image_exporter import ImageExporter
from jpe.export.data_exporter import DataExporter
from jpe.export.midi_exporter import MIDIExporter
from jpe.export.report_generator import ReportGenerator
from jpe.dsp import STFT, Spectrogram
from jpe import dsp

print("=" * 78)
print(" Jovian Pattern Engine — REAL Jupiter Audio Corpus Analysis")
print("=" * 78)
print(f"Backend: {dsp.backend_name()}")
print()

SAMPLES_DIR = ROOT / "data" / "samples" / "real_jupiter"
EXPORTS_DIR = ROOT / "data" / "exports" / "jupiter_corpus"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FILE_DIR = EXPORTS_DIR / "per_file"
PER_FILE_DIR.mkdir(parents=True, exist_ok=True)

MAX_PATTERNS_PER_FILE = 80
MAX_AUDIO_SECONDS = 10

def _mem_mb():
    try:
        return __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1024
    except ModuleNotFoundError:
        # Windows doesn't have resource module, use psutil if available
        try:
            import psutil
            return psutil.Process().memory_info().rss / 1024 / 1024
        except ImportError:
            return 0  # Skip memory tracking if psutil not available

t_start = _time.time()

# ---- Step 1: discover ----
print("[1] Discovering Jupiter audio files…")
all_wav_files = sorted(SAMPLES_DIR.glob("*.wav"))
# Curated set covering all major emission types and missions
# (we have 15 files but memory is tight, so use 10)
CURATED = [
    "cassini_tweeks.wav",
    "jovian_chorus.wav",
    "jovian_whistlers.wav",
    "juno_plasma_eq.wav",
    "jupiter_L_burst_io_stereo.wav",
    "jupiter_hiss_25mhz.wav",
    "jupiter_io_stereo_22_23mhz.wav",
    "jupiter_s_burst_io_stereo.wav",
    "voyager1_bow_shock_a.wav",
    "voyager2_magnetosphere.wav",
]
wav_files = [f for f in all_wav_files if f.name in CURATED]
print(f"    Found {len(all_wav_files)} files, using {len(wav_files)} curated\n")

# ---- Step 2+3: load + extract patterns, one file at a time ----
print(f"[2] Loading, normalizing (48kHz mono), and extracting patterns "
      f"(max {MAX_PATTERNS_PER_FILE}/file)…\n")

project = Project(name="Jupiter Audio Corpus")
pre = Preprocessor(target_sr=48000)
analyzer = PatternAnalyzer(fft_size=2048, hop_size=512,
                            peak_threshold_db=-50.0)
analyzer.extractor.min_duration_frames = 5
all_patterns_by_file = {}

for f in wav_files:
    t0 = _time.time()
    try:
        loader = AudioLoader()
        audio, sr = loader.load(f)
        project.add_audio_file(f, mission="mixed")
        audio, sr = pre.process(audio, sr, normalize=True, remove_dc=True,
                                 resample=True, bandpass=None)
        if len(audio) > sr * MAX_AUDIO_SECONDS:
            audio = audio[:sr * MAX_AUDIO_SECONDS]
        patterns = analyzer.analyze_segment(audio, sr,
                                              max_patterns=MAX_PATTERNS_PER_FILE)
        for p in patterns:
            p.source_file = f.name
            if "voyager" in f.name.lower(): p.metadata["mission"] = "Voyager"
            elif "cassini" in f.name.lower(): p.metadata["mission"] = "Cassini"
            elif "juno" in f.name.lower(): p.metadata["mission"] = "Juno"
            elif "radiojove" in f.name.lower(): p.metadata["mission"] = "RadioJOVE"
            else: p.metadata["mission"] = "Ground"
            if not p.tags: p.tags = [f.stem]
        project.add_patterns(patterns)
        all_patterns_by_file[f.name] = patterns
        print(f"    {f.name:<40} {len(patterns):>4} patterns "
              f"({len(audio)/sr:.1f}s, {sr}Hz)  [{_time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"    {f.name}: ERROR {e}")
    finally:
        # Memory cleanup disabled - user has sufficient RAM
        # try: del audio
        # except: pass
        # gc.collect()
        pass

all_patterns = project.catalog.all()
total_patterns = len(all_patterns)
print(f"\n    TOTAL patterns extracted: {total_patterns}")
print(f"    Memory after: {_mem_mb():.0f} MB")

# Drop thumbnails immediately to save memory - DISABLED
# for pat in all_patterns:
#     pat.thumbnail = None
# gc.collect()
# print(f"    After dropping thumbnails: {_mem_mb():.0f} MB")
print(f"    Thumbnail dropping disabled (preserving data)")

# ---- Step 4: per-file pattern info ----
print("\n[3] Per-file pattern info (top 5 per file):")
print("-" * 78)
for fname, patterns in all_patterns_by_file.items():
    if not patterns: continue
    print(f"\n  📁 {fname}  ({len(patterns)} patterns)")
    patterns.sort(key=lambda p: p.time_start)
    for i, p in enumerate(patterns[:5]):
        print(f"     [{i}] {p.id} | t={p.time_start:6.2f}-{p.time_end:6.2f}s | "
              f"f={p.freq_low:7.0f}-{p.freq_high:7.0f} Hz | "
              f"{p.emission_type:<14} | peaks={len(p.peaks):>3} | "
              f"dur={p.duration_s:.2f}s")
    if len(patterns) > 5:
        print(f"     ... and {len(patterns)-5} more")

# ---- Step 5: catalogs ----
print("\n[4] Exporting catalogs (CSV + JSON)…")
de = DataExporter()
de.to_csv(all_patterns, EXPORTS_DIR / "all_patterns.csv")
de.to_json(all_patterns, EXPORTS_DIR / "all_patterns.json")
print(f"    ✓ all_patterns.csv ({len(all_patterns)} rows)")
print(f"    ✓ all_patterns.json")

for fname, patterns in all_patterns_by_file.items():
    safe = fname.replace('.wav', '')
    de.to_csv(patterns, PER_FILE_DIR / f"{safe}_patterns.csv")
    de.to_json(patterns, PER_FILE_DIR / f"{safe}_patterns.json")
print(f"    ✓ per-file catalogs in {PER_FILE_DIR.name}/")

# ---- Step 6: per-file visualizations ----
print("\n[5] Generating per-file spectrograms (with pattern overlays)…")
ie = ImageExporter(dpi=120)
for f in wav_files:
    fname = f.name
    patterns = all_patterns_by_file.get(fname, [])
    if not patterns: continue
    # Re-load audio (we freed it earlier)
    loader = AudioLoader()
    audio, sr = loader.load(f)
    audio, sr = pre.process(audio, sr, normalize=True, remove_dc=True,
                             resample=True, bandpass=None)
    if len(audio) > sr * MAX_AUDIO_SECONDS:
        audio = audio[:sr * MAX_AUDIO_SECONDS]
    stft = STFT(2048, 512)
    spec = stft.compute(audio, len(audio), sr)
    db = Spectrogram().generate(spec, sr, 512)
    db_norm = Spectrogram().normalize(db)
    freq = np.linspace(0, sr/2, db_norm.shape[0])
    time = np.arange(db_norm.shape[1]) * 512 / sr
    safe = fname.replace('.wav', '')
    ie.spectrogram(db_norm, PER_FILE_DIR / f"{safe}_spectrogram.png",
                    title=f"{safe}  ({len(patterns)} patterns, "
                          f"{Path(fname).stem[:30]})",
                    time_axis=time, freq_axis=freq)
    # Memory cleanup disabled
    # del audio, spec, db, db_norm
    # gc.collect()
print(f"    ✓ {len(wav_files)} spectrograms")
# print(f"    Memory: {_mem_mb():.0f} MB")

# ---- Step 7: vectorized cosine similarity (memory-efficient) ----
print(f"\n[6] Pairwise cosine similarity across {total_patterns} patterns…")
t0 = _time.time()
feats = np.stack([p.to_feature_vector() for p in all_patterns])
print(f"    Feature matrix: {feats.shape}  ({feats.nbytes/1024/1024:.1f} MB)")
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
feats_n = feats / norms
sim_matrix = (feats_n @ feats_n.T + 1.0) / 2.0
np.fill_diagonal(sim_matrix, 1.0)
print(f"    Matrix built in {_time.time()-t0:.1f}s  ({sim_matrix.nbytes/1024/1024:.1f} MB)")
print(f"    Memory: {_mem_mb():.0f} MB")

# Top-K pairs
n = total_patterns
triu_idx = np.triu_indices(n, k=1)
triu_sims = sim_matrix[triu_idx]
order = np.argsort(-triu_sims)[:30]
print(f"\n    Top 30 most-similar pattern pairs (🌐 = cross-file):")
cross_file = 0
for k, idx in enumerate(order):
    i, j = triu_idx[0][idx], triu_idx[1][idx]
    pa, pb = all_patterns[i], all_patterns[j]
    is_cross = pa.source_file != pb.source_file
    if is_cross: cross_file += 1
    flag = "🌐" if is_cross else "  "
    print(f"     {flag} {triu_sims[idx]:.3f}  {pa.id} "
          f"({Path(pa.source_file).stem[:20]:<20} {pa.emission_type:<10})  ↔  "
          f"{pb.id} ({Path(pb.source_file).stem[:20]:<20} {pb.emission_type:<10})")
print(f"\n    Cross-file similar pairs: {cross_file} of top 30")

# Save cross-file pairs to disk
print(f"\n    Top 25 CROSS-FILE similar pairs (by cosine):")
cross_pairs = []
for idx in range(len(triu_idx[0])):
    i, j = triu_idx[0][idx], triu_idx[1][idx]
    pa, pb = all_patterns[i], all_patterns[j]
    if pa.source_file != pb.source_file:
        cross_pairs.append((triu_sims[idx], pa, pb))
cross_pairs.sort(key=lambda x: x[0], reverse=True)
for sim, pa, pb in cross_pairs[:25]:
    print(f"     🌐 {sim:.3f}  {pa.id} ({Path(pa.source_file).stem[:25]:<25} "
          f"{pa.emission_type:<10})  ↔  "
          f"{pb.id} ({Path(pb.source_file).stem[:25]:<25} {pb.emission_type:<10})")

with open(EXPORTS_DIR / "cross_file_matches.json", "w") as f:
    json.dump([{
        "score": float(s),
        "pattern_a": {"id": pa.id, "source": pa.source_file, "type": pa.emission_type,
                       "time": [pa.time_start, pa.time_end], "freq": [pa.freq_low, pa.freq_high]},
        "pattern_b": {"id": pb.id, "source": pb.source_file, "type": pb.emission_type,
                       "time": [pb.time_start, pb.time_end], "freq": [pb.freq_low, pb.freq_high]},
    } for s, pa, pb in cross_pairs[:100]], f, indent=2)
print(f"    ✓ cross_file_matches.json (top 100)")

DataExporter().comparison_matrix_csv(
    [f"{p.id[:6]}_{Path(p.source_file).stem[:12]}" for p in all_patterns],
    sim_matrix, EXPORTS_DIR / "comparison_matrix.csv"
)
print(f"    ✓ comparison_matrix.csv")

# Free cosine matrix memory - DISABLED
# del sim_matrix, feats, feats_n, triu_idx, triu_sims, order
# gc.collect()
# print(f"    Memory: {_mem_mb():.0f} MB")

# ---- Step 8: detailed comparison for top 5 pairs ----
print(f"\n[7] Detailed multi-metric comparison (top 5 pairs, full DTW + xcorr)…")
comparator = PatternComparator()
top_pairs_data = []
# Recompute top-5 from sim
feats2 = np.stack([p.to_feature_vector() for p in all_patterns])
norms2 = np.linalg.norm(feats2, axis=1, keepdims=True) + 1e-9
feats_n2 = feats2 / norms2
sim2 = (feats_n2 @ feats_n2.T + 1.0) / 2.0
np.fill_diagonal(sim2, 1.0)
triu_idx2 = np.triu_indices(total_patterns, k=1)
triu_sims2 = sim2[triu_idx2]
order2 = np.argsort(-triu_sims2)[:5]
for idx in order2:
    i, j = triu_idx2[0][idx], triu_idx2[1][idx]
    pa, pb = all_patterns[i], all_patterns[j]
    res = comparator.compare(pa, pb)
    top_pairs_data.append((pa, pb, res))
    is_cross = "🌐" if pa.source_file != pb.source_file else "  "
    print(f"     {is_cross} {pa.id} ({Path(pa.source_file).stem[:25]})  ↔  "
          f"{pb.id} ({Path(pb.source_file).stem[:25]})")
    print(f"         composite = {res.composite:.3f}")
    for m, v in res.scores.items():
        print(f"           {m:<22} = {v:+.4f}")
# Memory cleanup disabled
# del sim2, feats2, feats_n2, triu_idx2, triu_sims2, order2
# gc.collect()

# ---- Step 9: connection graph ----
print("\n[8] Building global connection graph (cross-file aware)…")
t0 = _time.time()
connector = PatternConnector(spectral_threshold=0.55, temporal_threshold=0.70)
g = connector.find_connections(
    all_patterns,
    methods=["spectral_similar", "temporal_recur", "cross_file", "ml_cluster"]
)
print(f"    Graph: {len(g.nodes)} nodes, {len(g.edges)} edges  ({_time.time()-t0:.1f}s)")
print()
from collections import Counter
type_counts = Counter(e.connection_type for e in g.edges)
for t, c in type_counts.most_common():
    print(f"      {t:<22} {c:>5} edges")
print(f"\n    Communities: {len(g.communities())}")
for i, comm in enumerate(g.communities()[:5]):
    if len(comm) >= 3:
        files = set()
        types = Counter()
        for nid in comm:
            for p in all_patterns:
                if p.id == nid:
                    files.add(Path(p.source_file).stem[:30])
                    types[p.emission_type] += 1
        print(f"      Comm {i}: {len(comm)} patterns, types={dict(types)}")
        for f in sorted(files):
            print(f"           {f}")

(EXPORTS_DIR / "connections.json").write_text(json.dumps(g.to_json(), indent=2))
ie.pattern_graph(g, EXPORTS_DIR / "connection_graph.png",
                  title="Jupiter audio corpus — connection graph")
print(f"    ✓ connections.json + connection_graph.png")

# ---- Step 10: ML ----
print("\n[9] ML clustering + 2D projection…")
fe = FeatureExtractor()
X = fe.extract_batch(all_patterns)
print(f"    Feature matrix: {X.shape}")
cl = PatternClusterer().cluster(all_patterns, "dbscan", eps=2.5, min_samples=3)
print(f"    DBSCAN: {cl.n_clusters} clusters, {cl.noise_count} noise")

X2d = DimensionalityReducer("tsne").reduce(X, 2, perplexity=min(30, len(all_patterns)-1))
ie.cluster_map(X2d, cl.labels, EXPORTS_DIR / "cluster_tsne.png",
                title=f"Patterns — t-SNE ({cl.n_clusters} clusters)")

X2d_pca = DimensionalityReducer("pca").reduce(X, 2)
ie.cluster_map(X2d_pca, cl.labels, EXPORTS_DIR / "cluster_pca.png",
                title=f"Patterns — PCA")

try:
    X2d_umap = DimensionalityReducer("umap").reduce(X, 2)
    ie.cluster_map(X2d_umap, cl.labels, EXPORTS_DIR / "cluster_umap.png",
                    title=f"Patterns — UMAP")
except Exception as e:
    print(f"    UMAP: {e}")

# Color by mission (use mission names so legend is readable)
mission_map = {"Voyager": 0, "Cassini": 1, "Juno": 2, "RadioJOVE": 3, "Ground": 4}
mission_names = {v: k for k, v in mission_map.items()}
labels_mission = np.array([mission_map.get(p.metadata.get("mission", "Ground"), 4)
                              for p in all_patterns])
# Custom colormap for missions
from matplotlib import cm
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 7))
unique = np.unique(labels_mission)
cmap = plt.get_cmap("tab10")
for i, c in enumerate(unique):
    mask = labels_mission == c
    label = mission_names.get(c, f"Cluster {c}")
    ax.scatter(X2d[mask, 0], X2d[mask, 1],
                color=cmap(i), s=40, alpha=0.7, label=label,
                edgecolors="#0a0a0f", linewidth=0.4)
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
ax.set_title("Patterns colored by mission (t-SNE)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(EXPORTS_DIR / "cluster_by_mission.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ cluster_by_mission.png (with mission names)")

# Memory cleanup disabled
# del X, X2d, X2d_pca
# gc.collect()

# ---- Step 11: stats ----
print("\n[10] Pattern statistics:")
type_stats = Counter(p.emission_type for p in all_patterns)
print("    By emission type:")
for t, c in type_stats.most_common():
    print(f"      {t:<22} {c:>4}")
mission_stats = Counter(p.metadata.get("mission", "?") for p in all_patterns)
print("    By mission:")
for m, c in mission_stats.most_common():
    print(f"      {m:<22} {c:>4}")

# ---- Step 12: HTML report ----
print("\n[11] Building HTML report…")
image_paths = {
    "Spectrogram (Voyager 1 bow shock)":
        PER_FILE_DIR / "voyager1_bow_shock_a_spectrogram.png",
    "Spectrogram (Jovian chorus)":
        PER_FILE_DIR / "jovian_chorus_spectrogram.png",
    "Spectrogram (Jupiter S-burst + Io storm)":
        PER_FILE_DIR / "jupiter_s_burst_io_stereo_spectrogram.png",
    "Spectrogram (Juno plasma waves)":
        PER_FILE_DIR / "juno_plasma_eq_spectrogram.png",
    "Spectrogram (Jupiter L-burst + Io storm)":
        PER_FILE_DIR / "jupiter_L_burst_io_stereo_spectrogram.png",
    "Connection graph (all patterns)":
        EXPORTS_DIR / "connection_graph.png",
    "Cluster map (t-SNE)": EXPORTS_DIR / "cluster_tsne.png",
    "Cluster map (PCA)": EXPORTS_DIR / "cluster_pca.png",
    "Cluster by mission": EXPORTS_DIR / "cluster_by_mission.png",
}
rg = ReportGenerator()
report = rg.generate("Jupiter Audio Corpus — Real Data",
                       all_patterns, project.comparisons, g, image_paths)
print(f"    ✓ {report.name}")

# ---- Step 13: MIDI ----
print("\n[12] MIDI sonification (top 20 longest patterns)…")
sorted_p = sorted(all_patterns, key=lambda p: p.duration_s, reverse=True)[:20]
MIDIExporter(EXPORTS_DIR / "jupiter_patterns.mid").export(sorted_p)
print(f"    ✓ jupiter_patterns.mid")

# ---- Summary ----
elapsed = _time.time() - t_start
print()
print("=" * 78)
print(f" DONE in {elapsed:.1f}s")
print("=" * 78)
print(f"  Audio files:      {len(wav_files)}")
print(f"  Total patterns:   {total_patterns}")
print(f"  Graph:            {len(g.nodes)} nodes / {len(g.edges)} edges")
print(f"                    types={dict(type_counts)}")
print(f"  Communities:      {len(g.communities())}")
print(f"  DBSCAN clusters:  {cl.n_clusters}")
print(f"  Cross-file pairs: {cross_file} of top 30")
print(f"  Peak memory:      {_mem_mb():.0f} MB")
print()
print("Output files:")
for p in sorted(EXPORTS_DIR.glob("*")):
    if p.is_file():
        sz = p.stat().st_size
        if sz > 1024*1024: sz_str = f"{sz//(1024*1024)} MB"
        else: sz_str = f"{sz//1024} KB"
        print(f"  {str(p.relative_to(ROOT)):<60}  {sz_str:>10}")
print()
per_files = sorted(PER_FILE_DIR.glob("*"))
print(f"Per-file outputs ({len(per_files)} files):")
for p in per_files[:10]:
    if p.is_file():
        print(f"  {p.relative_to(ROOT)}")
if len(per_files) > 10:
    print(f"  ... and {len(per_files) - 10} more")

project.close()
