# Architecture

How JPE is layered, from GUI down to SQLite, and how the C++ and
Python DSP backends share an API.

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

## Layers in detail

### Presentation — `python/jpe/gui/`

PyQt6 + pyqtgraph (interactive) + matplotlib (publication-quality).

- `main_window.py` — orchestrator, menu bar, toolbar, status bar,
  tabbed workspace with 5 central tabs (Waveform, Spectrogram,
  Patterns, Compare, Connections) and 4 dockable panels (File browser,
  Properties, Patterns, Log).
- `themes/jupiter_theme.py` — "Jupiter Observatory" QSS (deep space
  dark, Jupiter-orange accents).
- `panels/` — one widget per logical panel.

### Logic — `python/jpe/`

- `core/project.py` — session container (audio files + patterns +
  comparisons + connection graph + DB).
- `audio/loader.py` — multi-format audio loader.
- `audio/preprocessor.py` — normalize, DC-removal, resample,
  bandpass filter.
- `audio/segmenter.py` — energy-based segmentation.
- `audio/synth.py` — synthesized Jovian-style signals for testing.
- `pattern/analyzer.py` — full pipeline (STFT → spectrogram → peak
  detection → tracking → feature vector → classification).
- `pattern/pattern_model.py` — `Pattern` dataclass.
- `pattern/catalog.py` — pattern collection with load/save.
- `pattern/connector.py` — connection-graph builder (5 edge types).
- `comparison/comparator.py` — multi-metric pairwise comparison.
- `comparison/matrix.py` — N×N similarity matrix (vectorized).
- `ml/{feature_extractor,clusterer,dimensionality,classifier}.py`
  — sklearn-based ML stack.

### Processing — `cpp/` and `python/jpe/dsp/`

The Python DSP module implements the **same API** as the C++ headers
in `cpp/include/jpe/`. The C++ skeleton is buildable (see
`build_cpp_backend.sh`); the Python backend is the production
default.

**Same classes, same methods, same return types** — only the
implementation differs (NumPy vs FFTW3 + Eigen).

### Data

- `logging/database.py` — SQLite with 6 tables (see schema below).
- `logging/pattern_logger.py` — JSONL event log + DB.
- `logging/session_log.py` — per-session human-readable log.
- `data/samples/` — local audio files.
- `data/exports/` — generated PNG/CSV/JSON/MIDI/HTML.
- `data/logs/` — session and event logs.

## Database schema

```sql
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    project_name TEXT,
    started_at TIMESTAMP,
    ended_at TIMESTAMP,
    notes TEXT
);
CREATE TABLE audio_files (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id),
    file_path TEXT,
    source_mission TEXT,
    sample_rate INTEGER,
    duration_seconds REAL,
    loaded_at TIMESTAMP
);
CREATE TABLE patterns (
    id TEXT PRIMARY KEY,
    audio_file_id TEXT REFERENCES audio_files(id),
    session_id TEXT REFERENCES sessions(id),
    name TEXT,
    time_start REAL,
    time_end REAL,
    freq_low REAL,
    freq_high REAL,
    emission_type TEXT,
    periodicity REAL,
    feature_vector BLOB,
    metadata_json TEXT,
    created_at TIMESTAMP
);
CREATE TABLE comparisons (
    id TEXT PRIMARY KEY,
    pattern_a_id TEXT REFERENCES patterns(id),
    pattern_b_id TEXT REFERENCES patterns(id),
    dtw_distance REAL,
    correlation_peak REAL,
    spectral_flux_dist REAL,
    chroma_similarity REAL,
    composite_score REAL,
    details_json TEXT,
    compared_at TIMESTAMP
);
CREATE TABLE connections (
    id TEXT PRIMARY KEY,
    pattern_a_id TEXT REFERENCES patterns(id),
    pattern_b_id TEXT REFERENCES patterns(id),
    connection_type TEXT,
    weight REAL,
    discovered_at TIMESTAMP
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT REFERENCES sessions(id),
    timestamp TIMESTAMP,
    event_type TEXT,
    description TEXT,
    details_json TEXT
);
```

## Analysis pipeline (per audio file)

```
load → preprocess → segment (optional) → STFT → dB spectrogram
   → adaptive peak detection → smart peak tracking
   → build Pattern objects (with feature vector, spectral
     signature, thumbnail, emission classification)
   → add to project catalog + log to DB

Then cross-pattern:

   ┌────────────┬──────────────┬──────────────┐
   ↓            ↓              ↓
 compare      cluster       connect
   ↓            ↓              ↓
 matrix     kmeans/dbscan  5 edge types
   ↓            ↓              ↓
   └────── export (PNG/CSV/JSON/HDF5/MIDI/HTML) ──────┘
```

## C++ ↔ Python interface

The C++ headers (`cpp/include/jpe/*.hpp`) define the contract. The
Python module (`python/jpe/dsp/dsp_backend.py`) implements it. The
pybind11 module (`cpp/src/bindings/pybind_module.cpp`) exposes 27 C++
classes to Python with the same method names and signatures.

When `jpe_core.so` is importable, `jpe.dsp` returns the C++ classes.
Otherwise the NumPy backend is used. Swapping backends is a
one-line change (`jpe.dsp.HAS_CPP_BACKEND = True`).
