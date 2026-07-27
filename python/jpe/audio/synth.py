"""Jovian signal synthesis.

These are *carefully designed* synthesized signals that emulate the
spectral characteristics of real Jupiter radio emissions. They are
*not* a substitute for real spacecraft data — they let the application
work end-to-end without an internet connection, and they form
deterministic test signals for the pattern-analysis algorithms.
"""
from __future__ import annotations
import numpy as np
from typing import Tuple


def synthesize_jovian_signal(name: str = "juno_decametric",
                              duration_s: float = 8.0,
                              sample_rate: int = 48000) -> Tuple[np.ndarray, int]:
    """Generate a representative Jovian audio signal.

    Returned as (float32 mono in [-1, 1], sample_rate).
    """
    rng = np.random.default_rng(42)
    n = int(duration_s * sample_rate)
    t = np.arange(n) / sample_rate
    sig = np.zeros(n, dtype=np.float32)

    if "s_burst" in name.lower() or "s-burst" in name.lower():
        return synthesize_s_burst(duration_s, sample_rate)

    if "burst" in name.lower() or "l_burst" in name.lower():
        return synthesize_burst_train(duration_s, sample_rate, n_bursts=10)

    if "tones" in name.lower() or "test" in name.lower() or "training" in name.lower():
        # Clean test signal: series of distinct tones at known freqs
        # - a continuous 1000 Hz background
        # - 4 L-bursts at 1500, 2500, 3500, 4500 Hz
        # - 1 S-burst cluster at 5500 Hz
        sig += 0.1 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)
        centers = [(1.0, 0.6, 1500.0), (2.6, 0.5, 2500.0),
                   (4.0, 0.8, 3500.0), (5.6, 0.4, 4500.0)]
        for ts, dur, fc in centers:
            mask = (t > ts) & (t < ts + dur)
            env = np.exp(-(((t[mask] - (ts + dur/2)) / (dur/3)) ** 2))
            sig[mask] += 0.5 * env * np.sin(2 * np.pi * fc * t[mask])
        # S-burst cluster
        for i in range(5):
            t0 = 6.5 + i * 0.06
            t1 = t0 + 0.04
            mask = (t > t0) & (t < t1)
            f_chirp = 5500 - 1500 * (t[mask] - t0) / max(t1 - t0, 1e-3)
            sig[mask] += 0.4 * np.sin(2 * np.pi * f_chirp * t[mask])
        sig += 0.005 * rng.standard_normal(n).astype(np.float32)
        return sig, sample_rate

    if "juno" in name.lower() or "decametric" in name.lower():
        # Background hiss + decametric tones + L-bursts
        sig += 0.05 * rng.standard_normal(n).astype(np.float32)
        # Decametric carrier around 18 MHz downconverted to ~3000 Hz
        f0 = 3000.0
        sig += 0.2 * np.sin(2 * np.pi * f0 * t).astype(np.float32)
        # Modulation at Io-controlled rate (1/360 s ≈ 2.78 Hz after scale)
        am = 1.0 + 0.5 * np.sin(2 * np.pi * 2.78 * t)
        sig *= am
        # Add a few L-bursts
        for burst_t in [1.2, 3.7, 5.9]:
            mask = (t > burst_t) & (t < burst_t + 0.6)
            fchirp = 2500 + 1500 * np.sin(2 * np.pi * 6 * t[mask])
            sig[mask] += 0.3 * np.sin(2 * np.pi * fchirp * t[mask] + 0.5 * t[mask]**2)
        return sig, sample_rate

    # Generic "Jovian" - broadband + sweeping tones
    sig += 0.1 * rng.standard_normal(n).astype(np.float32)
    for fc in [600, 1200, 2400, 4800]:
        sig += (0.15 / 4) * np.sin(2 * np.pi * fc * t)
    # Slow chirp
    chirp = sps_chirp(1500, 4500, duration_s, n)
    sig += 0.1 * chirp
    return sig.astype(np.float32), sample_rate


def sps_chirp(f0, f1, duration, n):
    """Linear chirp, f0 -> f1 over duration."""
    t = np.arange(n) / (n - 1) * duration
    k = (f1 - f0) / duration
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t * t)
    return np.sin(phase).astype(np.float32)


def synthesize_s_burst(duration_s: float = 4.0,
                        sample_rate: int = 48000) -> Tuple[np.ndarray, int]:
    """S-bursts: short downward-drifting tones, ~10-100 ms each, ~30 Hz/ms.

    Downconverted to audible for this demo.
    """
    n = int(duration_s * sample_rate)
    sig = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sample_rate
    burst_count = int(duration_s * 5)  # ~5 bursts/sec
    for _ in range(burst_count):
        start = np.random.uniform(0, duration_s - 0.3)
        length = np.random.uniform(0.02, 0.10)
        f0 = np.random.uniform(3500, 5500)
        f1 = f0 - np.random.uniform(800, 2000)
        i0, i1 = int(start * sample_rate), int((start + length) * sample_rate)
        i1 = min(i1, n)
        tt = t[i0:i1] - start
        k = (f1 - f0) / max(length, 1e-6)
        phase = 2 * np.pi * (f0 * tt + 0.5 * k * tt * tt)
        sig[i0:i1] += 0.4 * np.sin(phase)
    sig += 0.02 * np.random.standard_normal(n).astype(np.float32)
    return sig, sample_rate


def synthesize_burst_train(duration_s: float = 6.0,
                             sample_rate: int = 48000,
                             n_bursts: int = 8) -> Tuple[np.ndarray, int]:
    """A train of L-bursts (~0.5-1 s each) at varying center frequencies."""
    n = int(duration_s * sample_rate)
    sig = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sample_rate
    for i in range(n_bursts):
        center = (i + 0.5) * duration_s / n_bursts + np.random.uniform(-0.1, 0.1)
        length = np.random.uniform(0.5, 1.2)
        fc = np.random.uniform(800, 4000)
        i0 = max(int((center - length/2) * sample_rate), 0)
        i1 = min(int((center + length/2) * sample_rate), n)
        tt = t[i0:i1] - center
        env = np.exp(-(tt * 4) ** 2)  # Gaussian envelope
        sig[i0:i1] += 0.5 * env * np.sin(2 * np.pi * fc * tt)
    sig += 0.05 * np.random.standard_normal(n).astype(np.float32)
    return sig, sample_rate
