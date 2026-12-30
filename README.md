# Jovian Pattern Engine (JPE)

**Author:** K-S (Kanishk-Soni)  
**GitHub repo:** [https://github.com/esskslifetech/jovian-pattern-engine](https://github.com/esskslifetech/jovian-pattern-engine)

The Jovian Pattern Engine is a desktop application for analyzing Jupiter's radio emissions. It processes audio from Voyager, Juno, and ground stations using DSP and ML to detect, visualize, compare, and cluster patterns like S-bursts. Features include spectrograms, similarity metrics, and connection graphs for rigorous data exploration.

**[Open the interactive listening lab](https://jovian-listening-lab.ess-ks-life-7436.chatgpt.site)** · [Offline version and methods](https://github.com/esskslifetech/.github/blob/main/demos/receiver.md) · Why did removing 402 flags save only 1.96 seconds of listening? Compare eight Radio JOVE excerpts in your browser. The chart works without installation. To hear the retained intervals, select the original recording locally.

**For teachers and radio clubs** · [Propose a sponsored classroom exercise](https://github.com/esskslifetech/.github/issues/new?title=Sponsored%20classroom%20exercise&body=Public%20inquiry.%20Leave%20out%20private%20files%20and%20contact%20details.%0A%0AWho%20will%20use%20this%20lesson%3F%0A%0AWhat%20should%20learners%20discover%3F%0A%0AWhat%20public%20or%20synthetic%20recording%20could%20we%20use%3F%0A%0AWhat%20should%20the%20exercise%20include%3F%0A) with a learning goal and a public or synthetic sample. GitHub issues are public. Omit personal details and private files.

**How reliable is a detection?** [Explore the ESS KS Life Tech noise controls and sample report](https://github.com/esskslifetech/.github#what-happens-when-the-tones-disappear). The detector also flags noise, so review candidates before attributing them to Jupiter. The linked page includes setup and sponsored research inquiries.

---

## What it does

| Stage | Output |
|---|---|
| Load audio (WAV/FLAC/OGG/AIFF) | mono float32 at 48 kHz |
| Preprocess | normalize, DC-removal, resample, optional bandpass |
| STFT + adaptive peak detection + smart peak tracking | list of `Pattern` objects |
| Classify each pattern | S-burst, L-burst, N-burst, Broadband, or Unknown |
| Compare patterns | DTW + cross-correlation + spectral flux + chroma + cosine, with composite score |
| Build connection graph | spectral / temporal / harmonic / ML-cluster edges |
| Cluster patterns | KMeans / DBSCAN / Agglomerative; t-SNE / UMAP / PCA projection |
| Export | PNG spectrograms, CSV/JSON/HDF5 catalog, MIDI sonification, HTML report |
| Log | every operation to SQLite (`sessions`, `audio_files`, `patterns`, `comparisons`, `connections`, `events`) |

A PyQt6 GUI (the "Jupiter Observatory" theme) ties it all together.

---

## Quick start

```bash
# Install
pip install -r requirements.txt
sudo apt-get install -y libxkbcommon-x11-0 libxcb-xinerama0 \
    libxcb-cursor0 libgl1 libfontconfig1

# Run
cd jovian-pattern-engine
PYTHONPATH=python python -m jpe            # launch the GUI
PYTHONPATH=python python -m jpe --no-gui   # run a quick headless demo

# (Optional) build the C++ backend for ~10x speedup
./build_cpp_backend.sh
export PYTHONPATH=python:cpp/build/python/jpe:$PYTHONPATH
```

The GUI auto-loads a representative Jovian-style sample on startup so
there's something to look at. Use the toolbar to **load** or **fetch**
real audio, **analyze**, **compare**, build the **connection graph**, and
**export** results.

---

## Jupiter audio sources

The application ships with metadata for these real archives:

| Source | Mission / Type | Frequency range |
|---|---|---|
| NASA PDS — Voyager PRA | Voyager 1 & 2 (1979) | 1 kHz – 40 MHz |
| NASA PDS — Galileo PWS | Galileo | 0 – 5.6 MHz |
| NASA / SwRI — Juno Waves | Juno (2016–) | 50 Hz – 40 MHz |
| U. Iowa PDS node | Voyager, chorus, whistlers | 0.1 – 15 kHz |
| Ground (RadioJOVE, Ashcraft, Lombry) | decametric | 18 – 32 MHz |

Direct downloads are attempted first; on failure or offline use, the
`jovian_sources` module generates a **synthesized Jovian-style
signal** with realistic L-burst, S-burst, Io-modulation, and broadband
characteristics. This is a deterministic test signal — not a
substitute for real data, but useful for pipeline validation.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER  (PyQt6 + pyqtgraph + matplotlib)          │
│  main window, waveform, spectrogram, pattern list, comparison, │
│  connection graph, properties, log, file browser               │
├────────────────────────────────────────────────────────────────┤
│  LOGIC LAYER  (Python)                                         │
│  Project / Catalog / Analyzer / Connector / Comparator / ML    │
├────────────────────────────────────────────────────────────────┤
│  PROCESSING LAYER                                              │
│  Python (active): NumPy + SciPy — same API as the C++         │
│  C++ (optional): FFTW3 + libsndfile + Eigen + pybind11        │
│  The Python module auto-prefers the C++ .so if importable.     │
├────────────────────────────────────────────────────────────────┤
│  DATA LAYER  (SQLite + filesystem)                             │
│  sessions, audio_files, patterns, comparisons,                 │
│  connections, events → data/jpe_sessions.db                    │
└────────────────────────────────────────────────────────────────┘
```

See `docs/architecture.md` for the full layout and
`docs/pattern_algorithms.md` for the algorithm details.

---

## Pattern comparison — what the metrics actually mean

A `Pattern` exposes three similarity measures, and they answer
**different questions**:

| Method | What it compares | Use it for |
|---|---|---|
| `compare(other)` | 68-dim **feature vector** (64-bin PSD + centroid + spread + ZCR + RMS) | "Do these patterns have similar statistical envelopes?" |
| `compare_spectral(other)` | 64-dim **averaged PSD** (the spectral signature itself) | "Do these patterns have similar frequency content?" |
| raw cross-correlation | the actual audio segments, sample-by-sample | "Do these two recordings share a waveform?" |

**Important:** `compare()` returning 0.99 does *not* mean "same event".
It means the two patterns look similar in feature space. Two patterns
at very different frequencies and times can score 0.99 if they share
the same low-energy statistical shape.

For "same phenomenon" claims, use `compare_spectral()` *and* verify
frequency-band overlap and time coincidence.

The default cross-file connector uses `compare()` for speed and
sensitivity. A `cross_spectral` connector method is also available
for stricter data-space matching — see
`docs/pattern_algorithms.md` for details.

---

## Working with real Jupiter audio

The `jupiter_corpus_analysis.py` script demonstrates a full
end-to-end pipeline on real recordings:

```bash
# Download the corpus (Voyager, Cassini, Juno, U. Iowa, RadioJOVE)
# Already done — files are in data/samples/real_jupiter/ (15 files, 21 MB)

# Run the analysis on 10 curated files
PYTHONPATH=python:cpp/build/python/jpe python3 jupiter_corpus_analysis.py
```

**What the analysis produces** (in `data/exports/jupiter_corpus/`):

- `all_patterns.csv` / `.json` — full pattern catalog
- `connection_graph.png` — network of all detected patterns
- `cluster_tsne.png` / `cluster_pca.png` / `cluster_umap.png` — 2D projections
- `cluster_by_mission.png` — patterns colored by mission
- `cross_file_matches.json` — top 100 cross-file pairs (feature-space similarity)
- `per_file/*_spectrogram.png` — 10 per-file spectrograms with overlays
- `report_*.html` — self-contained HTML report with all images embedded

**And an honest re-analysis** using the spectral metric:
`jupiter_corpus_honest.py` and the validation script
`jupiter_corpus_validation.py`.

---

## What the Jupiter corpus analysis actually shows

After running the full pipeline on 10 curated real audio files (59s processing time):

### Confirmed by the data

- **The pipeline ingests recordings from Voyager 1/2 (1979),
  Cassini (2001), Juno (2016+), U. Iowa, RadioJOVE, and other ground
  stations** in a single unified feature space.

- **384 patterns are detected** (avg ~38 per file). The detector
  finds structure, not noise.

- **Pattern classification distribution:**
  - Unknown: 183 patterns (47.7%)
  - L-burst: 94 patterns (24.5%)
  - S-burst: 93 patterns (24.2%)
  - N-burst: 14 patterns (3.6%)

- **Mission source distribution:**
  - Ground-based: 211 patterns (55.0%)
  - Voyager: 148 patterns (38.5%)
  - Juno: 17 patterns (4.4%)
  - Cassini: 8 patterns (2.1%)

- **Within-file, patterns repeat** — 73,536 temporal-recurrence
  edges confirm that Jupiter's emissions contain repeated shapes
  over sub-second timescales.

- **Different missions have different "flavors"** of pattern.
  t-SNE shows Voyager / Ground / Cassini / Juno as distinct
  clusters. This reflects instrument characteristics, not Jupiter
  being different on different days.

- **Connection graph reveals 191,339 total edges:**
  - 73,536 temporal recurrence edges
  - 62,932 cross-file edges
  - 30,839 ML cluster edges
  - 24,032 spectral edges

- **ML clustering identifies 9 distinct groups** with 100 noise points
  via DBSCAN (eps=2.5, min_samples=3).

### Not supported by the data (despite early enthusiasm)

- **"Juno and Voyager see the same phenomenon"** — the first
  analysis reported feature-vector cosine 1.000, but the actual
  spectral cosine is 0.05, and the patterns are at different times
  and different frequencies. Not the same event.

- **"Same Jupiter across 38 years"** — not proven. The
  "cross-file matches" mostly come from low-energy patterns being
  matched to other low-energy patterns in feature space, which is
  a mathematical artifact, not a physical correspondence.

- **"Feature space is mission-independent"** — disproven. t-SNE
  shows mission clustering clearly.

- **High cross-file similarity** — Top 30 most similar pairs are
  all within-file (0 cross-file). Cross-file matches (>0.999 similarity)
  primarily occur between Voyager missions, not across different
  spacecraft/observatories.

The `jupiter_corpus_validation.py` script verifies the first set
of claims and disproves the second, at three levels of evidence
(feature cosine → spectral cosine → raw audio cross-correlation).

---

## File layout

```
jovian-pattern-engine/
├── cpp/                  C++ DSP core (architecture, compiles, optional)
├── python/jpe/           Python application layer
├── docs/                 architecture, jupiter sources, pattern algorithms, user guide
├── data/                 samples/, patterns/, exports/, logs/
├── jpe                   bash launcher
├── jpe_config.yaml       default configuration
├── build_cpp_backend.sh  builds the C++ Python extension
├── comprehensive_demo.py short end-to-end demo
├── jupiter_corpus_analysis.py   corpus analysis (10 real Jupiter files)
├── jupiter_corpus_validation.py honest validation script
├── jupiter_corpus_honest.py     re-analysis with spectral metric
├── pyproject.toml        Python package definition
├── requirements.txt
└── README.md             this file
```

---

## License

For research and educational use. Real Jupiter audio data is courtesy
of NASA Planetary Data System, the Juno mission (SwRI), the U. Iowa
PDS node, the RadioJOVE project, and the individual observers
credited in the source attributions on each file.

---

## Further reading

- `docs/architecture.md` — layers of the system, C++ ↔ Python
  interface, database schema
- `docs/pattern_algorithms.md` — what each algorithm does, and what
  the similarity metrics can and cannot tell you
- `docs/jupiter_audio_sources.md` — the science behind Jupiter's
  radio emissions and the archives JPE uses
- `docs/user_guide.md` — how to install and use the GUI
