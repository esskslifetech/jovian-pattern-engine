# Pattern detection algorithms

What each algorithm in the JPE pipeline actually does — STFT, peak
detection, peak tracking, pattern classification, comparison, and
the connection graph. Includes an important note on the difference
between feature-space and data-space similarity.

## Pipeline overview

```
audio → STFT → dB spectrogram → peak detection → peak tracking
                                                 ↓
                                          per-track pattern → filter
```

The full pipeline lives in `python/jpe/dsp/dsp_backend.py`.

## 1. STFT — Short-Time Fourier Transform

`python/jpe/dsp/dsp_backend.py::STFT`

Default: 2048-point FFT, 512-sample hop, Hann window.

`scipy.signal.stft` with `nperseg=fft_size`,
`noverlap=fft_size - hop_size`, `boundary=None`, `padded=False`.

Returns complex magnitude per (frequency, time) bin.

## 2. dB spectrogram

`20 * log10(|STFT|)` clipped to `[-80, 0] dB`.

The peak detector operates on **raw dB** values (not normalized to
0..1) so the threshold (`peak_threshold_db`, default -40 dB) is in
physically meaningful units. A separate `normalize()` method
provides a 0..1 version for display and thumbnails.

## 3. Peak detection

`python/jpe/dsp/dsp_backend.py::PeakDetector`

For each time frame:
1. Apply `scipy.signal.find_peaks` with `height=threshold_db` and
   `distance=min_distance` (default 5 bins).
2. Parabolic interpolation for sub-bin frequency accuracy.
3. Q-factor (sharpness) computed as `|peak| - 0.5*(left+right)`.

The threshold is **adaptive** based on the global median of the
spectrogram — if the noise floor is at -60 dB, the effective
threshold becomes `max(-40, -60 + 8) = -52` dB. This prevents the
detector from finding noise peaks in quiet signals while still
being sensitive in quiet regions of loud signals.

## 4. Peak tracking

`python/jpe/dsp/dsp_backend.py::PatternExtractor`

Each frame's peaks are matched to active tracks:

1. For each active track, find all peaks in `track_tolerance` Hz
   (`max(bin_hz*5, carrier*0.04, 80)`) of the track's last frequency.
2. Pick the **strongest** peak in that band (not necessarily the
   closest) — this is important for tracks near L-bursts where multiple
   tones compete.
3. If a matching peak exists, extend the track.
4. If a track has been silent for `max_gap=5` frames, reap it.
5. Otherwise keep the track alive in `active` (don't drop just
   because one frame had no match — important for the smart
   reaping behavior).
6. Start new tracks for unmatched peaks.

## 5. Pattern finalization

Reaped tracks become `PatternData` objects. The minimum duration is
50 ms (3+ frames at the default hop). The minimum peak magnitude is
-50 dB.

For each pattern we compute:
- `id` (P0000, P0001, …)
- `time_start`, `time_end` (s)
- `freq_low`, `freq_high` (Hz)
- `periodicity_s` (median inter-peak time)
- `peaks` (list of PeakData)
- `spectral_signature` (averaged spectrum, 64 bins)
- `feature_vector` (concatenated spectral + temporal features, 68-dim)
- `thumbnail` (crop of the normalized spectrogram around the pattern)
- `emission_type` (heuristic classifier)

## 6. Emission-type classifier

A heuristic rule-based classifier in `PatternAnalyzer._classify_emission`:

- If frequency drift > 500 Hz and duration < 0.2 s → **S-burst**
- If duration > 0.5 s and bandwidth < 1000 Hz → **L-burst**
- If duration < 0.1 s and bandwidth < 200 Hz → **N-burst**
- If bandwidth > 5000 Hz → **Broadband**
- Otherwise → **Unknown**

A more sophisticated ML-based classifier is available via
`jpe.ml.classifier.EmissionClassifier` (KNN over feature vectors).

## 7. Comparison

`jpe.comparison.comparator.PatternComparator` combines:

- **DTW** (Dynamic Time Warping) — non-linear time alignment
- **Cross-correlation** — normalized, peak value in [-1, 1]
- **Spectral flux** — L2 distance between spectra
- **Chroma similarity** — cosine over 12-element chroma vectors

The composite score is a weighted average mapped to [0, 1]:

```
similarity(metric) = exp(-value/10)        for "lower is better" metrics
similarity(metric) = (value + 1) / 2       for "higher is better" metrics

composite = Σ w_m * similarity(m) / Σ w_m
```

## 8. Connection graph

`jpe.pattern.connector.PatternConnector` builds a NetworkX graph with
edges classified by type:

| Type | Method |
|---|---|
| `spectral` | cosine sim of `spectral_signature` ≥ threshold |
| `temporal_recurrence` | same DBSCAN cluster (DBSCAN over feature vectors) |
| `cross_file` | `compare()` (feature vector) ≥ threshold, from different files. See warning below. |
| `cross_spectral` | `compare_spectral()` (spectral signature) ≥ threshold, from different files. Stricter. |
| `harmonic` | center frequencies are integer multiples (within 5%) |
| `modulation` | similar periodicity (ratio < 1.2) |
| `ml_cluster` | same DBSCAN/clustering label (over feature vectors) |

### Important: what "cross-file" means

The `cross_file` and `cross_spectral` edge types have **different
semantics**:

- **`cross_file`** uses `Pattern.compare()` — the 68-dim **feature
  vector** cosine. This is fast and finds patterns with similar
  *statistical envelopes* (low-energy, similar shape, similar
  RMS). It can connect patterns at very different times and
  frequencies.

- **`cross_spectral`** uses `Pattern.compare_spectral()` — the 64-dim
  *averaged PSD* cosine. This is the actual frequency content. It
  requires more spectral overlap.

**Neither method proves "same event".** Two patterns at compatible
frequencies and similar shapes might be the same kind of emission
detected by different instruments. Two patterns at the same time
in the same file with high cosine are likely related. Cross-file
"matches" are the weakest claim and always need additional
verification (frequency-band overlap, time coincidence, raw
cross-correlation) before being treated as physical correspondences.

## 9. ML pipeline

- **Feature extraction** (89-dim vector per pattern): spectrum +
  chroma + band energies + statistical moments + temporal metadata
- **Clustering**: KMeans / DBSCAN / Agglomerative
- **Dimensionality reduction**: t-SNE / UMAP / PCA for 2D/3D
  visualization

The feature extractor standardizes features before clustering so
high-magnitude dimensions (like center frequency in Hz) don't
dominate the distance metric.
