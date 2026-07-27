# User guide

**Author:** K-S (Kanishk-Soni)  
**GitHub repo:** [https://github.com/esskslifetech/jovian-pattern-engine](https://github.com/esskslifetech/jovian-pattern-engine)

How to install, run, and use the JPE GUI: loading audio, running
analysis, comparing patterns, building the connection graph, and
exporting results. Includes a section on what the similarity
metrics can and cannot tell you.

## Installation

```bash
git clone <repo>
cd jovian-pattern-engine
pip install -r requirements.txt
```

System packages (Debian/Ubuntu):

```bash
sudo apt-get install -y libxkbcommon-x11-0 libxcb-xinerama0 \
    libxcb-cursor0 libgl1 libfontconfig1
```

## Launching

```bash
PYTHONPATH=python python -m jpe            # GUI
PYTHONPATH=python python -m jpe --no-gui   # headless demo
```

The GUI window uses the "Jupiter Observatory" theme — deep-space dark
with Jupiter-orange highlights.

## Step-by-step workflow

### 1. Load a Jupiter audio source

Three ways:
- **Menu → File → Load audio…** (Ctrl+O)
- **Toolbar → 📁 Load** button
- **File browser dock** (left) — double-click a local sample
- **Menu → File → Fetch Jupiter sample…** (Ctrl+J) — built-in sources

The file browser shows:
- *Jupiter sources* — curated list with metadata
- *Local samples* — anything in `data/samples/`

### 2. Analyze the audio

- **Menu → Analyze → Run analysis…** (Ctrl+R)
- Pick FFT size, hop size, peak threshold, window, and whether to
  auto-segment long files. Defaults work for most signals.

Patterns appear in:
- The **Patterns panel** (right) — list view
- The **Spectrogram tab** (center) — overlay boxes
- The **Log panel** (bottom) — extraction events

### 3. Inspect a pattern

Click on a pattern in the list:
- **Properties panel** shows ID, source, type, time range, frequency
  range, duration, periodicity, peak count, plus a thumbnail of the
  pattern's spectrogram.
- The pattern is highlighted on the spectrogram.

### 4. Compare patterns

- **Menu → Compare → Compare all pairs** (Ctrl+Shift+C) — builds the
  N×N comparison matrix.
- Switch to the **Compare tab** to:
  - Pick two patterns in the A/B lists and see side-by-side scores
  - Click *Compare A ↔ B* to compute DTW, cross-correlation, spectral
    flux, chroma similarity, and the composite score
  - See the spectral difference plot
  - Click *Compare all pairs* for the full pairwise list
  - Click *Export comparison view* to save a PNG

### 5. Build the connection graph

- **Menu → Connect → Build connection graph…** (or the **🕸 Connect**
  toolbar button).
- Pick a method: `spectral_similar`, `temporal_recur`, `cross_file`,
  `harmonic`, `modulation`, `ml_cluster`, or `cross_spectral`
  (the data-space version, see warning below).
- The graph is shown in the **Connections tab** as a force-directed
  layout, with nodes (patterns) and edges (connections) color-coded
  by type.

### 6. Cluster and project

- **Menu → Compare → Cluster patterns (DBSCAN)** — clusters the
  pattern catalog and saves a cluster map.
- **Menu → Compare → Project to 2D (t-SNE)** — t-SNE projection of
  pattern feature vectors.

### 7. Export

**Menu → Export**:
- *Export current spectrogram as PNG…*
- *Export catalog (CSV / JSON / HDF5)…*
- *Export connection graph…*
- *Export MIDI (sonification)…*
- *Generate HTML report…*

The HTML report includes all patterns, top comparisons, connection
summary, and embedded images — a self-contained analysis document.

## Important: pattern similarity caveats

The GUI's default comparison uses `Pattern.compare()`, which is
**feature-vector cosine** (68-dim). This is fast and sensitive but
**does not prove "same event"**.

For rigorous cross-file or cross-mission comparison:

1. Use `compare_spectral()` (64-dim averaged PSD cosine) instead.
2. Check that matched patterns have **overlapping frequency bands**.
3. Check that matched patterns are at **compatible times** (or in
   compatible instrument time bases).
4. For top candidates, compute the **raw audio cross-correlation**
   of the segments.

See `docs/pattern_algorithms.md` and the `jupiter_corpus_validation.py`
script for an example of this validation.

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| Ctrl+O | Load audio |
| Ctrl+J | Fetch Jupiter sample |
| Ctrl+R | Run analysis |
| Ctrl+Shift+C | Compare all pairs |
| Ctrl+S | Save project |
| Ctrl+Q | Exit |

## Database

All operations are logged to `data/jpe_sessions.db` (SQLite):

- **sessions** — one row per project
- **audio_files** — loaded files
- **patterns** — every detected pattern
- **comparisons** — every pairwise score
- **connections** — every discovered relationship
- **events** — every user action

You can inspect the database with any SQLite client.

## Tips

- For *noisy* signals (broadband emissions), lower the peak threshold
  to -50 dB or below. For *clean* signals, raise it to -30 dB.
- Larger FFT size = better frequency resolution, worse time
  resolution. For S-bursts (short, sweeping), use 1024. For
  L-bursts, use 2048–4096.
- Auto-segmentation splits long files by energy. Disable it for
  files with continuous emissions.
- All operations are non-destructive — you can clear the catalog,
  re-run analysis with different parameters, and compare freely.

## Common workflows

### Analyze a single file
1. **📁 Load** → pick a file
2. **🔍 Analyze** → click *Run analysis* (or use defaults)
3. Click on patterns in the list to inspect
4. **📊 Export** spectrogram, catalog, or report

### Cross-mission comparison
For honest cross-mission claims (not just feature-space matches),
use `jupiter_corpus_analysis.py` and `jupiter_corpus_validation.py`.
These scripts show how to validate matches at the data-space level
(spectral cosine, raw cross-correlation) before drawing conclusions.
