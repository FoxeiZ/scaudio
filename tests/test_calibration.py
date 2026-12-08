"""Unit tests for Stage A chirp generation, cross-correlation, and delay math."""

from __future__ import annotations

import numpy as np

from scaudio.broadcaster.calibration import (
    compute_delay_compensations,
    estimate_chirp_lag,
    generate_log_chirp,
)


def test_chirp_taper_and_bounds() -> None:
    """Verify generated chirp starts/ends near zero and stays within amplitude."""
    chirp = generate_log_chirp(48_000, duration_s=0.25, amplitude=0.4)
    assert chirp.shape == (12_000,)
    assert abs(float(chirp[0])) < 1e-5
    assert abs(float(chirp[-1])) < 1e-2
    assert float(np.max(np.abs(chirp))) <= 0.4001


def test_estimate_chirp_lag_with_noise_and_two_slots() -> None:
    """Verify FFT cross-correlation recovers integer and fractional chirp delays."""
    sr = 48_000
    chirp = generate_log_chirp(sr, duration_s=0.25, amplitude=0.5)
    rng = np.random.default_rng(42)
    rec = (0.01 * rng.standard_normal(int(2.0 * sr))).astype(np.float32)

    lag_a = 15_234
    lag_b = 51_900
    rec[lag_a : lag_a + chirp.size] += chirp * 0.7
    rec[lag_b : lag_b + chirp.size] += chirp * 0.6

    res_a = estimate_chirp_lag(rec, chirp, sr, search_start_sample=14_000, search_end_sample=35_000)
    res_b = estimate_chirp_lag(rec, chirp, sr, search_start_sample=48_000, search_end_sample=75_000)

    assert abs(res_a.lag_samples - lag_a) < 0.1
    assert abs(res_b.lag_samples - lag_b) < 0.1
    assert res_a.snr > 10.0
    assert res_b.snr > 10.0


def test_compute_delay_compensations() -> None:
    """Verify slowest sink gets zero delay and faster sinks get positive compensation."""
    comps = compute_delay_compensations({"phone-a": 2160.2, "phone-b": 3840.7})
    assert comps["phone-b"] == 0
    assert comps["phone-a"] == 1680
