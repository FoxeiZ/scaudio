from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy import signal

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ChirpMatchResult:
    """Result of cross-correlating a recorded mic capture against a reference chirp."""

    lag_samples: float
    lag_ms: float
    peak_corr: float
    snr: float


def generate_log_chirp(
    sample_rate: int,
    duration_s: float = 0.25,
    f0_hz: float = 900.0,
    f1_hz: float = 6500.0,
    amplitude: float = 0.45,
) -> NDArray[np.float32]:
    """Generate a tapered exponential sine sweep for acoustic latency measurement."""
    n_samples = max(1, round(sample_rate * duration_s))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    k = np.log(f1_hz / f0_hz) / duration_s
    phase = 2.0 * np.pi * f0_hz * (np.exp(k * t) - 1.0) / k
    wave = np.sin(phase)

    fade_len = min(n_samples // 4, round(0.01 * sample_rate))
    if fade_len > 1:
        window = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len, dtype=np.float64) / float(fade_len)))
        wave[:fade_len] *= window
        wave[-fade_len:] *= window[::-1]

    return (amplitude * wave).astype(np.float32)


def _fft_correlate_valid(signal_a: NDArray[np.float64], signal_b: NDArray[np.float64]) -> NDArray[np.float64]:
    correlate_fn = cast(
        "Callable[[NDArray[np.float64], NDArray[np.float64], str, str], NDArray[np.float64]]",
        signal.correlate,
    )
    return np.asarray(correlate_fn(signal_a, signal_b, "valid", "fft"), dtype=np.float64)


def chirp_to_stereo_int16(chirp_mono: NDArray[np.float32]) -> NDArray[np.int16]:
    """Convert a mono float32 chirp to interleaved stereo int16."""
    stereo = np.repeat(chirp_mono[:, None], 2, axis=1)
    clipped = np.clip(stereo, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype(np.int16).reshape(-1)


def estimate_chirp_lag(
    recording: NDArray[np.float32],
    reference_chirp: NDArray[np.float32],
    sample_rate: int,
    search_start_sample: int = 0,
    search_end_sample: int | None = None,
) -> ChirpMatchResult:
    """Estimate sub-sample chirp arrival offset inside a recording via FFT cross-correlation."""
    if reference_chirp.size == 0:
        msg = "reference_chirp must not be empty"
        raise ValueError(msg)

    end = recording.size if search_end_sample is None else min(recording.size, search_end_sample)
    start = max(0, search_start_sample)
    segment = recording[start:end].astype(np.float64)
    ref = reference_chirp.astype(np.float64)

    if segment.size < ref.size:
        msg = f"recording window ({segment.size}) shorter than chirp ({ref.size})"
        raise ValueError(msg)

    segment = segment - float(np.mean(segment))
    ref = ref - float(np.mean(ref))

    corr = _fft_correlate_valid(segment, ref)
    abs_corr = np.abs(corr)
    peak_idx = int(np.argmax(abs_corr))
    peak_val = float(abs_corr[peak_idx])

    # exclude main lobe (+/- half chirp width) when estimating correlation noise floor
    guard = max(8, ref.size // 4)
    mask = np.ones(abs_corr.size, dtype=bool)
    mask[max(0, peak_idx - guard) : min(abs_corr.size, peak_idx + guard + 1)] = False
    noise_vals = abs_corr[mask] if np.any(mask) else abs_corr
    noise_rms = float(np.sqrt(np.mean(noise_vals * noise_vals))) + 1e-12
    snr = peak_val / noise_rms

    # parabolic interpolation on magnitude for sub-sample peak timing
    sub_offset = 0.0
    if 0 < peak_idx < abs_corr.size - 1:
        y0 = float(abs_corr[peak_idx - 1])
        y1 = float(abs_corr[peak_idx])
        y2 = float(abs_corr[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            sub_offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    lag_samples = float(start + peak_idx) + sub_offset
    return ChirpMatchResult(
        lag_samples=lag_samples,
        lag_ms=(lag_samples / float(sample_rate)) * 1000.0,
        peak_corr=peak_val,
        snr=snr,
    )


def compute_delay_compensations(latencies_samples: dict[str, float]) -> dict[str, int]:
    """Compute per-sink delay compensation in samples relative to the slowest sink."""
    if not latencies_samples:
        return {}
    max_latency = max(latencies_samples.values())
    return {sink_id: max(0, round(max_latency - lat)) for sink_id, lat in latencies_samples.items()}
