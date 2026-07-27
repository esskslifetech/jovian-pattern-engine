# Sample audio files

This directory holds local WAV samples used by JPE.

By default, when you click "Fetch" or "Load" a Jupiter source, the file
is saved here. The application auto-loads `juno_decametric.wav` on
startup so there's always something to look at.

To use real NASA / mission data, place WAVs in this folder and load
them via the file browser.

## Subdirectories

- `real_jupiter/` — 15 real audio files from Voyager, Cassini, Juno,
  U. Iowa PDS, and ground stations. See
  `docs/jupiter_audio_sources.md` for attribution and the
  `jupiter_corpus_analysis.py` script for the analysis pipeline.
  Total: ~21 MB.

## Available synthesized samples

The `jpe.audio.synth` module generates:

- `juno_decametric` — Juno-style decametric with 3 L-bursts, Io
  modulation, and background hiss
- `s_burst` — train of short downward-chirping S-bursts
- `l_burst` — series of Gaussian-enveloped L-bursts
- `test_tones` — clean test signal: 4 L-bursts at distinct
  frequencies, 1 S-burst cluster, 1 background tone. Ideal for
  testing the analysis pipeline.

## Attribution

Real spacecraft audio data is courtesy of:

- NASA Planetary Data System (PDS)
- Juno mission (SwRI / NASA)
- Voyager mission (JPL / NASA)
- Galileo mission (JPL / NASA)
- University of Iowa PDS node
- RadioJOVE project and individual observers
