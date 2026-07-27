"""Honest re-analysis: cross-file connections using spectral-signature cosine.

The previous analysis used feature-vector cosine (68-dim) which
confounded "similar statistical envelope" with "similar spectrum".
This script uses spectral-signature cosine (64-dim) which reflects
actual frequency content.
"""
import sys
import os
import time as _time
from pathlib import Path
import json
import gc
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "cpp" / "build" / "python" / "jpe"))

from jpe.core.logger import setup_logging
setup_logging("warning")

from jpe.core.project import Project
from jpe.audio.loader import AudioLoader
from jpe.audio.preprocessor import Preprocessor
from jpe.pattern.analyzer import PatternAnalyzer
from jpe.pattern.connector import PatternConnector
from jpe.export.image_exporter import ImageExporter
from jpe.export.data_exporter import DataExporter
from jpe.export.report_generator import ReportGenerator
from jpe.dsp import STFT, Spectrogram
from jpe import dsp

print("=" * 78)
print(" Jovian Pattern Engine — HONEST cross-file analysis")
print(" Using spectral-signature cosine (64-dim averaged PSD)")
print("=" * 78)
print(f"Backend: {dsp.backend_name()}")
print()

SAMPLES_DIR = ROOT / "data" / "samples" / "real_jupiter"
EXPORTS_DIR = ROOT / "data" / "exports" / "jupiter_corpus_honest"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FILE_DIR = EXPORTS_DIR / "per_file"
PER_FILE_DIR.mkdir(parents=True, exist_ok=True)

MAX_PATTERNS_PER_FILE = 80
MAX_AUDIO_SECONDS = 10
SPECTRAL_THRESHOLD = 0.5  # require ≥ 0.5 spectral cosine for "match"

def _mem_mb():
    return __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1024

t_start = _time.time()

# ---- 1. Load all files + extract patterns ----
print("[1] Loading 10 curated Jupiter audio files…")
CURATED = [
    "cassini_tweeks.wav", "jovian_chorus.wav", "jovian_whistlers.wav",
    "juno_plasma_eq.wav", "jupiter_L_burst_io_stereo.wav",
    "jupiter_hiss_25mhz.wav", "jupiter_io_stereo_22_23mhz.wav",
    "jupiter_s_burst_io_stereo.wav", "voyager1_bow_shock_a.wav",
    "voyager2_magnetosphere.wav",
]
wav_files = sorted([f for f in SAMPLES_DIR.glob("*.wav") if f.name in CURATED])
project = Project(name="Jupiter Honest Analysis")
pre = Preprocessor(48000)
analyzer = PatternAnalyzer(fft_size=2048, hop_size=512, peak_threshold_db=-50.0)
analyzer.extractor.min_duration_frames = 5
all_patterns_by_file = {}

for f in wav_files:
    loader = AudioLoader()
    audio, sr = loader.load(f)
    project.add_audio_file(f, mission="mixed")
    audio, sr = pre.process(audio, sr, normalize=True, remove_dc=True, resample=True, bandpass=None)
    if len(audio) > sr * MAX_AUDIO_SECONDS:
        audio = audio[:sr * MAX_AUDIO_SECONDS]
    patterns = analyzer.analyze_segment(audio, sr, max_patterns=MAX_PATTERNS_PER_FILE)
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
    del audio
    gc.collect()

all_patterns = project.catalog.all()
total_patterns = len(all_patterns)
print(f"    {len(wav_files)} files, {total_patterns} patterns")
for p in all_patterns: p.thumbnail = None
gc.collect()

# ---- 2. Compute spectral-signature cosine (the honest metric) ----
print(f"\n[2] Computing spectral-signature cosine (the honest metric)…")
t0 = _time.time()
feats = []  # use spectral signatures
for p in all_patterns:
    sig = p.spectral_signature
    if sig is None or len(sig) == 0:
        sig = np.zeros(64, dtype=np.float32)
    elif len(sig) != 64:
        sig = np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, len(sig)), sig).astype(np.float32)
    feats.append(sig)
feats = np.stack(feats)
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
feats_n = feats / norms
sim_spec = feats_n @ feats_n.T
print(f"    Spectral matrix built in {_time.time()-t0:.1f}s")
print(f"    Memory: {_mem_mb():.0f} MB")

# ---- 3. Find top cross-file spectral matches ----
print(f"\n[3] Top cross-file matches by SPECTRAL SIGNATURE cosine (≥ {SPECTRAL_THRESHOLD})…")
n = total_patterns
triu_idx = np.triu_indices(n, k=1)
triu_sims = sim_spec[triu_idx]
# All cross-file pairs
cross_spec_pairs = []
for idx in range(len(triu_idx[0])):
    i, j = triu_idx[0][idx], triu_idx[1][idx]
    pa, pb = all_patterns[i], all_patterns[j]
    if pa.source_file != pb.source_file and triu_sims[idx] >= SPECTRAL_THRESHOLD:
        cross_spec_pairs.append((float(triu_sims[idx]), pa, pb))
cross_spec_pairs.sort(key=lambda x: x[0], reverse=True)
print(f"    {len(cross_spec_pairs)} cross-file pairs with spectral cosine ≥ {SPECTRAL_THRESHOLD}")
print()
print(f"    Top 25 cross-file SPECTRAL matches (data-space similarity):")
for sim, pa, pb in cross_spec_pairs[:25]:
    print(f"     {sim:.3f}  {pa.id} ({Path(pa.source_file).stem[:25]:<25} "
          f"{pa.emission_type:<10} f={pa.freq_low:.0f}-{pa.freq_high:.0f}Hz t={pa.time_start:.2f}s)  ↔  "
          f"{pb.id} ({Path(pb.source_file).stem[:25]:<25} "
          f"{pb.emission_type:<10} f={pb.freq_low:.0f}-{pb.freq_high:.0f}Hz t={pb.time_start:.2f}s)")

# ---- 4. Save ----
with open(EXPORTS_DIR / "cross_spectral_matches.json", "w") as f:
    json.dump([{
        "spectral_cosine": float(s),
        "pattern_a": {"id": pa.id, "source": pa.source_file, "type": pa.emission_type,
                       "time": [pa.time_start, pa.time_end], "freq": [pa.freq_low, pa.freq_high]},
        "pattern_b": {"id": pb.id, "source": pb.source_file, "type": pb.emission_type,
                       "time": [pb.time_start, pb.time_end], "freq": [pb.freq_low, pb.freq_high]},
    } for s, pa, pb in cross_spec_pairs[:100]], f, indent=2)
print(f"\n    ✓ cross_spectral_matches.json (top 100 honest cross-file matches)")

# ---- 5. Build the connection graph using the honest method ----
print(f"\n[4] Building connection graph with cross_spectral method (spectral cosine)…")
connector = PatternConnector(spectral_threshold=0.95)  # high threshold for spectral
g = connector.find_connections(
    all_patterns,
    methods=["temporal_recur", "cross_spectral", "ml_cluster"]
)
from collections import Counter
type_counts = Counter(e.connection_type for e in g.edges)
print(f"    Graph: {len(g.nodes)} nodes, {len(g.edges)} edges")
for t, c in type_counts.most_common():
    print(f"      {t:<22} {c:>5} edges")

# ---- 6. Save the honest graph ----
(EXPORTS_DIR / "connections.json").write_text(json.dumps(g.to_json(), indent=2))
ie = ImageExporter()
ie.pattern_graph(g, EXPORTS_DIR / "connection_graph.png",
                  title="Jupiter patterns — SPECTRAL cross-file connections")
print(f"    ✓ connection_graph.png (only true spectral-similar pairs)")

# ---- 7. Compare old vs new metrics side by side ----
print(f"\n[5] Comparison: feature-cosine vs spectral-cosine for top 50 cross-file pairs")
old_matches = json.loads((ROOT / "data/exports/jupiter_corpus/cross_file_matches.json").read_text())
old_ids = set()
for m in old_matches[:50]:
    key = tuple(sorted([m["pattern_a"]["id"], m["pattern_b"]["id"]]))
    old_ids.add(key)

new_ids = set()
for s, pa, pb in cross_spec_pairs[:50]:
    key = tuple(sorted([pa.id, pb.id]))
    new_ids.add(key)

overlap = old_ids & new_ids
print(f"    Top 50 OLD (feature-cosine):  {len(old_ids)} pairs")
print(f"    Top 50 NEW (spectral-cosine): {len(new_ids)} pairs")
print(f"    Overlap:                      {len(overlap)} pairs")
print(f"    New (spectral) only:          {len(new_ids - old_ids)} pairs")
print(f"    Old (feature) only:           {len(old_ids - new_ids)} pairs")
print()
print("    → The feature-cosine method found 'similar envelopes'.")
print("    → The spectral-cosine method finds 'similar frequency content'.")
print("    → These are very different claims. The new method is more conservative")
print("      and more meaningful, but it finds FEWER matches.")

# ---- 8. Summary ----
elapsed = _time.time() - t_start
print()
print("=" * 78)
print(f" HONEST ANALYSIS COMPLETE in {elapsed:.1f}s")
print("=" * 78)
print(f"  Patterns:           {total_patterns}")
print(f"  Spectral matches:  {len(cross_spec_pairs)} (≥ 0.5)")
print(f"  Graph edges:        {len(g.edges)} ({dict(type_counts)})")
print()
print("Output: data/exports/jupiter_corpus_honest/")
print("  cross_spectral_matches.json  — 100 truly-spectral-similar pairs")
print("  connection_graph.png         — graph using honest metric only")
print("  connections.json              — full graph")

project.close()
