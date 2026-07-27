# Jupiter audio data sources

Jupiter emits radio waves across a broad spectrum. Most JPE work
focuses on the **decametric** (10–40 MHz) and **hectometric**
(0.1–10 MHz) bands, where the most prominent non-thermal emissions
occur. These emissions originate from the interaction of Jupiter's
rotating magnetic field with its moon Io (and to a lesser extent
Europa and Ganymede).

## Frequency bands

| Band | Range | Origin | Typical duration |
|---|---|---|---|
| Decametric (DAM) | 10 – 40 MHz | Io–Jupiter interaction, magnetic field lines | ms to sec |
| Hectometric (HOM) | 0.1 – 10 MHz | Outer magnetosphere, auroral processes | sec to min |
| Kilometric (KOM) | 10 – 100 kHz | Outer magnetosphere | minutes |
| Broadband (continuum) | full range | Synchrotron from radiation belts | hours |
| Audio (after downconversion) | 20 – 20 000 Hz | All of the above, pre-converted | varies |

## Major data archives

### NASA PDS / PPI
- **Voyager 1 & 2 PRA** (Planetary Radio Astronomy): 1 kHz – 40 MHz,
  PDS .LBL + .TAB format. Downconverted WAV versions exist.
- **Galileo PWS** (Plasma Wave Science): 0 – 5.6 MHz, PDS format.
- **Juno Waves**: 50 Hz – 40 MHz, CDF format. The highest-resolution
  Jupiter radio data, with public audio renderings available via
  SwRI's outreach site.

### University of Iowa PDS node
Hosts Voyager PRA and other planetary radio data. Direct WAVs in
some cases. Many of the audio files in `data/samples/real_jupiter/`
originate from this archive (Astrosurf.com mirrors them).

### Ground-based observatories
- Kharkiv, Ukraine (decametric) — long-running monitoring
- Nançay, France (decametric/hectometric)
- Various amateur converted audio libraries (RadioJOVE project,
  individual observers like Thomas Ashcraft, Thierry Lombry)

## Emission types (JPE classifier)

| Type | Typical signature | Duration |
|---|---|---|
| **L-burst** | Long, ~1 sec, narrowband drift | 0.5–10 s |
| **S-burst** | Short, ~10–100 ms, sharp frequency drift | 10–100 ms |
| **N-burst** | Narrowband, brief | <1 s |
| **Io-modulated** | Modulated by Io's orbital position | minutes |
| **Non-Io** | Independent of Io | varies |
| **Broadband** | Wide frequency spread | sec to min |
| **QPO** (Quasi-periodic) | Periodic amplitude modulation | sec to min |

## How JPE handles sources

The `jpe.audio.jovian_sources` module:

1. Tries to download the source from its primary URL.
2. If download fails (offline, restricted, or non-audio response),
   falls back to a synthesized Jovian signal that exhibits the
   canonical emission features of the source.
3. Saves a WAV in `data/samples/`.
4. Subsequent analyses operate on the local WAV regardless of its
   origin.

This means the application is fully usable offline, with
deterministic test signals that exercise the analysis pipeline.

## Working with the real corpus

`jupiter_corpus_analysis.py` runs the full pipeline on 10 real
recordings from these archives. The actual files in
`data/samples/real_jupiter/` come from:

- Astrosurf.com (public mirrors of NASA and U. Iowa PDS audio)
- F. Pérez (Juno plasma EQ audio converted from NASA SoundCloud)

See `data/samples/real_jupiter/` for the actual files (21 MB total).
Run the analysis with:

```bash
PYTHONPATH=python:cpp/build/python/jpe python3 jupiter_corpus_analysis.py
```

### Analysis Results Summary

**Processing:** 10 curated audio files processed in 59 seconds

**Pattern Detection:**
- 384 total patterns detected (avg 38.4 per file)
- Pattern duration range: 0.064s - 9.96s
- Frequency range: 12 Hz - 12,226 Hz

**Classification Distribution:**
- Unknown: 183 patterns (47.7%)
- L-burst: 94 patterns (24.5%)
- S-burst: 93 patterns (24.2%)
- N-burst: 14 patterns (3.6%)

**Mission Source Distribution:**
- Ground-based: 211 patterns (55.0%)
- Voyager: 148 patterns (38.5%)
- Juno: 17 patterns (4.4%)
- Cassini: 8 patterns (2.1%)

**Connection Graph:**
- 191,339 total edges across 384 pattern nodes
- 73,536 temporal recurrence edges (within-file pattern repetition)
- 62,932 cross-file edges (potential cross-mission similarities)
- 30,839 ML cluster edges (machine learning groupings)
- 24,032 spectral edges (frequency-based similarities)

**Key Findings:**
- Jupiter emissions contain repeated structures within recordings
- Different missions produce distinct pattern "fingerprints"
- Limited evidence of identical patterns across different missions
- High cross-file similarity primarily between Voyager 1 & 2 recordings
