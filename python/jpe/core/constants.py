"""Jupiter-specific constants and reference data.

Frequency bands based on the standard Jupiter radio emission taxonomy
(Lebreton et al. 2013, Zarka 1998) and the mission instrument specs
from NASA PDS.
"""

# ---------------------------------------------------------------------------
# Frequency bands
# ---------------------------------------------------------------------------
JOVIAN_RADIO_BANDS = {
    "decametric":     (10e6,   40e6),   # 10-40 MHz
    "hectometric":    (100e3,  10e6),   # 100 kHz - 10 MHz
    "kilometric":     (10e3,   100e3),  # 10-100 kHz
    "dekametric":     (1e3,    10e3),   # 1-10 kHz
    "audio_band":     (20.0,   20000.0),  # Audible (for pre-converted data)
}

# Standard downconversion / sample rates used by various missions
VOYAGER_PRA_SR  = 44100   # After Voyager PRA downconversion
GALILEO_PWS_SR  = 48000
JUNO_WAVES_SR   = 48000
GROUND_DAM_SR   = 44100   # Ground-based decametric

# ---------------------------------------------------------------------------
# Emission types
# ---------------------------------------------------------------------------
EMISSION_TYPES = [
    "L-burst",       # Long, ~1 sec
    "S-burst",       # Short, ~10-100 ms
    "N-burst",       # Narrowband
    "Io-modulated",  # Io-controlled
    "Non-Io",        # Independent of Io
    "Broadband",     # Continuum
    "Quasi-periodic",  # QPO
    "Unknown",
]

# ---------------------------------------------------------------------------
# Physical constants for Jupiter
# ---------------------------------------------------------------------------
JUPITER_FREQS = {
    "rotation_period_hours": 9.925,          # System III
    "rotation_period_s":     35730.0,
    "io_period_days":        1.769,
    "europa_period_days":    3.551,
    "ganymede_period_days":  7.155,
    "callisto_period_days":  16.689,
    "synodic_period_io":     1.220,          # Io-Jupiter radio synodic
    "io_control_longitude":  200.,           # degrees
    "radius_km":             69911.,
    "oblateness":            0.06487,
}

# Useful physical / mathematical constants
C = 2.99792458e8           # Speed of light, m/s
JOVIAN_RADIUS_M = 69_911_000.0  # meters
