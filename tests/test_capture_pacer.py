"""Unit tests for AudioCaptureSource 48 kHz pacing during WASAPI loopback idle."""

from __future__ import annotations

import time

from scaudio.broadcaster.audio_capture import AudioCaptureSource, FramePacer, WasapiDeviceInfo


def test_capture_source_idle_pacing_matches_48khz() -> None:
    """Verify read_chunk emits 240-frame chunks at ~5 ms cadence when loopback is silent."""
    dev = WasapiDeviceInfo(
        index=0,
        name="Synthetic Loopback",
        max_input_channels=2,
        max_output_channels=0,
        default_sample_rate=48_000,
        is_loopback=True,
    )
    src = AudioCaptureSource(dev, target_rate=48_000, target_channels=2, packet_frames=240)

    t0 = time.perf_counter()
    for _ in range(20):  # 20 * 5 ms = 100 ms expected
        chunk = src.read_chunk()
        assert chunk.size == 480
    elapsed = time.perf_counter() - t0

    # blocking 15 ms timeout takes ~300+ ms; wall-clock 5 ms pacer finishes in ~90-140 ms
    assert elapsed < 0.16, f"idle capture paced too slowly ({elapsed:.3f}s for 100ms of audio)"


def test_frame_pacer_reports_skipped_frames_on_stall() -> None:
    """Verify FramePacer advances master clock sample count across >50 ms host stalls."""
    pacer = FramePacer(packet_frames=240, sample_rate=48_000)
    assert pacer.wait_next_tick(now_ns=1_000_000_000) == 0
    assert pacer.wait_next_tick(now_ns=1_005_000_000) == 0
    # 500 ms stall from expected 1_010_000_000 -> ~24,000 skipped frames
    skipped = pacer.wait_next_tick(now_ns=1_510_000_000)
    assert skipped == 24_000
