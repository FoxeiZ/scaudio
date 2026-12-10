"""Unit tests for Stage B drift servo and broadcaster sink deduplication."""

from __future__ import annotations

import socket

import numpy as np

from scaudio.broadcaster.audio_capture import WasapiDeviceInfo
from scaudio.broadcaster.broadcaster import BroadcasterEngine
from scaudio.broadcaster.calibration import generate_log_chirp
from scaudio.common.protocol import decode_control_json, encode_audio_packet, encode_control_json
from scaudio.receiver.receiver import AudioStatsSnapshot, DriftServoPipeline, ReceiverApp, build_parser


class FakeAudioBackend:
    """Simulates AAudio hardware consumption with configurable clock skew."""

    def __init__(
        self,
        sample_rate: int = 48_000,
        clock_skew_ppm: float = 0.0,
        frames_per_burst: int = 192,
        hw_queued_frames: int = 192,
    ) -> None:
        self._sample_rate = sample_rate
        self._clock_skew_ppm = clock_skew_ppm
        self._frames_per_burst = frames_per_burst
        self._hw_queued_frames = hw_queued_frames
        self._queued_frames = 0.0
        self._frames_read_f = 0.0
        self._frames_read = 0
        self._ppm = 0.0
        self.underruns = 0
        self.flush_count = 0

    def write_i16(self, pcm_bytes: bytes, num_frames: int) -> int:
        del pcm_bytes
        self._queued_frames += float(num_frames)
        return num_frames

    def write_zeros(self, num_frames: int) -> int:
        self._queued_frames += float(num_frames)
        return num_frames

    def flush(self) -> None:
        self._queued_frames = 0.0
        self.flush_count += 1

    def set_rate_ppm(self, ppm: float) -> None:
        self._ppm = ppm

    def advance_time(self, dt_s: float) -> None:
        """Advance simulated DAC clock including hardware skew and resampler ratio."""
        hw_rate = float(self._sample_rate) * (1.0 + self._clock_skew_ppm * 1e-6)
        resampler_ratio = 1.0 + self._ppm * 1e-6
        consumed = hw_rate * dt_s * resampler_ratio
        if consumed > self._queued_frames:
            self.underruns += int(consumed - self._queued_frames)
            self._queued_frames = 0.0
        else:
            self._queued_frames -= consumed
        self._frames_read_f += hw_rate * dt_s
        self._frames_read = round(self._frames_read_f)

    def get_stats(self) -> AudioStatsSnapshot:
        return AudioStatsSnapshot(
            frames_read=self._frames_read,
            frames_written=self._frames_read + self._hw_queued_frames,
            ring_queued_frames=round(self._queued_frames),
            hw_queued_frames=self._hw_queued_frames,
            underrun_frames=self.underruns,
            xrun_count=0,
            actual_sample_rate=self._sample_rate,
            actual_channels=2,
            frames_per_burst=self._frames_per_burst,
            sharing_mode=1,
            last_error=0,
        )

    def close(self) -> None:
        return None


def test_drift_servo_tracks_slow_and_fast_clocks() -> None:
    """Verify PI servo compensates -55 ppm slow and +65 ppm fast DAC crystals."""
    for skew_ppm in (-55.0, 65.0):
        backend = FakeAudioBackend(clock_skew_ppm=skew_ppm)
        servo = DriftServoPipeline(backend, base_buffer_ms=35.0)
        rng = np.random.default_rng(123)
        pcm = b"\x00" * (240 * 2 * 2)

        now_ns = 1_000_000_000
        master_idx = 0
        last_err = 0.0
        for step in range(12_000):  # 60 seconds at 5 ms packet cadence
            jitter_ns = int(rng.uniform(0.0, 2.0) * 1_000_000.0)
            servo.on_audio_packet(master_idx, 240, pcm, now_ns + jitter_ns)
            master_idx += 240
            backend.advance_time(0.005)
            now_ns += 5_000_000
            if step % 10 == 0:
                last_err, _ = servo.step_servo(now_ns)
            if step == 10:
                backend.underruns = 0

        # steady-state ppm must oppose hardware crystal skew (expected ~ -skew_ppm)
        assert abs(servo.last_ppm + skew_ppm) < 12.0
        assert abs(last_err) < 48.0  # within 1 ms
        assert backend.underruns == 0


def test_delay_compensation_requests_realign() -> None:
    """Verify large Stage A delay compensation updates target and triggers realignment."""
    backend = FakeAudioBackend()
    backend.underruns = 50_000
    servo = DriftServoPipeline(backend, base_buffer_ms=35.0, warmup_packets=1)
    assert servo.active_underruns(backend.underruns) == 0

    pcm = b"\x00" * (240 * 2 * 2)
    servo.on_audio_packet(0, 240, pcm, 1_000_000_000)
    assert backend.flush_count == 1
    assert servo.active_underruns(backend.underruns) == 0

    backend.underruns += 120
    assert servo.active_underruns(backend.underruns) == 120

    servo.set_delay_compensation(1680)
    assert servo.target_buffer_frames == 1680 + 1680
    servo.on_audio_packet(240, 240, pcm, 1_005_000_000)
    assert backend.flush_count == 2
    assert servo.active_underruns(backend.underruns) == 0


def test_stream_restart_resets_clock_origin() -> None:
    """Verify restarting broadcaster from sample 0 resets clock origin instead of skewing buffer."""
    backend = FakeAudioBackend()
    servo = DriftServoPipeline(backend, base_buffer_ms=55.0, warmup_packets=1)
    pcm = b"\x00" * (240 * 2 * 2)

    # first broadcaster run up to sample 48000 (t = 1s..2s)
    now_ns = 1_000_000_000
    for idx in range(0, 48_000, 240):
        servo.on_audio_packet(idx, 240, pcm, now_ns)
        backend.advance_time(0.005)
        now_ns += 5_000_000

    # simulate 10s idle pause, then new broadcaster starts from master_sample_idx = 0
    now_ns += 10_000_000_000
    err = 0.0
    for idx in range(0, 4_800, 240):
        servo.on_audio_packet(idx, 240, pcm, now_ns)
        backend.advance_time(0.005)
        now_ns += 5_000_000
        err, _ = servo.step_servo(now_ns)

    assert abs(err) < 48.0


def test_burst_floor_prevents_ring_starvation_on_large_burst() -> None:
    """Verify ring prefill covers 2.5x large AAudio burst without subtracting hw_queued."""
    backend = FakeAudioBackend(frames_per_burst=960, hw_queued_frames=1920)
    servo = DriftServoPipeline(backend, base_buffer_ms=35.0, warmup_packets=1)
    pcm = b"\x00" * (240 * 2 * 2)

    servo.on_audio_packet(0, 240, pcm, 1_000_000_000)
    # ring must hold >= 2.5 * 960 = 2400 frames so a 20 ms (960-frame) callback never underruns
    assert backend.get_stats().ring_queued_frames >= 2400
    backend.advance_time(0.020)
    assert backend.underruns == 0


def test_drift_servo_self_heals_after_sustained_stall_desync() -> None:
    """Verify servo snaps back to calibrated target instead of staying desynced after a stall."""
    backend = FakeAudioBackend(frames_per_burst=256, hw_queued_frames=512)
    servo = DriftServoPipeline(backend, base_buffer_ms=35.0, warmup_packets=1)
    servo.set_delay_compensation(4507)  # target = 6187
    pcm = b"\x00" * (240 * 2 * 2)

    now_ns = 1_000_000_000
    master_idx = 0
    for _ in range(20):
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        backend.advance_time(0.005)
        now_ns += 5_000_000
        servo.step_servo(now_ns)

    # case A: simulate host/network stall where phone starved 1.3s and master_idx did not advance
    backend.advance_time(1.3)
    now_ns += 1_300_000_000

    err = 0.0
    for step in range(400):
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        backend.advance_time(0.005)
        now_ns += 5_000_000
        if step % 10 == 0:
            err, _ = servo.step_servo(now_ns)

    assert servo.target_buffer_frames == 6187
    assert abs(backend.get_stats().ring_queued_frames - 6187) < 480
    assert abs(err) < 480.0

    # case B: moderate 300ms packet loss (gap=14400 <= 24000) must not overfill ring buffer
    backend.advance_time(0.3)
    now_ns += 300_000_000
    master_idx += 14_400
    for step in range(400):
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        backend.advance_time(0.005)
        now_ns += 5_000_000
        if step % 10 == 0:
            err, _ = servo.step_servo(now_ns)

    assert abs(backend.get_stats().ring_queued_frames - 6187) < 480
    assert abs(err) < 480.0


def test_broadcaster_deduplicates_static_sink_on_hello() -> None:
    """Verify hello from a statically configured sink IP replaces placeholder without duplication."""
    engine = BroadcasterEngine(initial_sinks=[("sink-1", "127.0.0.1")], audio_port=0, control_port=0)
    try:
        hello = encode_control_json({"cmd": "hello", "sink_id": "m2101k6g", "audio_port": 0})
        engine._handle_control_packet(hello, ("127.0.0.1", 48101))
        sinks = engine.list_sinks()
        assert len(sinks) == 1
        assert sinks[0].sink_id == "m2101k6g"
    finally:
        engine.stop()


def test_receiver_poll_drains_queued_udp_burst() -> None:
    """Verify _poll_audio_packet drains multiple queued burst packets in one tick."""
    backend = FakeAudioBackend()
    app = ReceiverApp(
        sink_id="test-rx",
        backend=backend,
        audio_port=0,
        control_port=0,
        broadcaster_ip="127.0.0.1",
    )
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        audio_port = int(app._audio_sock.getsockname()[1])
        pcm = b"\x00" * (240 * 2 * 2)
        for seq in range(15):
            pkt = encode_audio_packet(2, 48_000, seq * 240, seq, 240, pcm)
            tx.sendto(pkt, ("127.0.0.1", audio_port))

        drained = app._poll_audio_packet()
        assert drained == 15
    finally:
        tx.close()
        app.stop()


def test_realign_with_queued_burst_does_not_overfill_ring() -> None:
    """Verify realigning while a multi-packet burst is queued targets exact buffer depth."""
    backend = FakeAudioBackend(frames_per_burst=256, hw_queued_frames=512)
    servo = DriftServoPipeline(backend, base_buffer_ms=35.0, warmup_packets=1)
    pcm = b"\x00" * (240 * 2 * 2)

    now_ns = 1_000_000_000
    servo.on_audio_packet(0, 240, pcm, now_ns)
    servo.set_delay_compensation(8633, force_realign=True, cal_id=1)  # target = 10313

    # simulate a 60-packet (300 ms) queued burst arriving right after realignment is requested
    burst = [(240 + i * 240, 240, pcm) for i in range(60)]
    now_ns += 300_000_000
    servo.on_audio_burst(burst, now_ns)

    assert backend.get_stats().ring_queued_frames == servo.target_buffer_frames

    # subsequent steady packets must stay near zero drift error without cascading resets
    flushes_after = backend.flush_count
    master_idx = 240 + 60 * 240
    err = 0.0
    for step in range(40):
        backend.advance_time(0.005)
        now_ns += 5_000_000
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        if step % 10 == 0:
            err, _ = servo.step_servo(now_ns)

    assert backend.flush_count == flushes_after
    assert abs(err) < 480.0


def test_underrun_recovery_burst_trims_overflow_to_target() -> None:
    """Verify a 400 ms stall burst trims late packets instead of triggering sustained drift resets."""
    backend = FakeAudioBackend(frames_per_burst=256, hw_queued_frames=512)
    servo = DriftServoPipeline(backend, base_buffer_ms=35.0, warmup_packets=1)
    servo.set_delay_compensation(8633, force_realign=True, cal_id=1)  # target = 10313
    pcm = b"\x00" * (240 * 2 * 2)

    now_ns = 1_000_000_000
    master_idx = 0
    for _ in range(25):
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        backend.advance_time(0.005)
        now_ns += 5_000_000
        servo.step_servo(now_ns)

    # simulate 400 ms Wi-Fi burst pause (< 600 ms stall limit): ring drains and 80 packets queue up
    backend.advance_time(0.400)
    now_ns += 400_000_000
    burst = [(master_idx + i * 240, 240, pcm) for i in range(80)]
    master_idx += 80 * 240
    servo.on_audio_burst(burst, now_ns)

    assert abs(backend.get_stats().ring_queued_frames - servo.target_buffer_frames) <= 240

    flushes_after = backend.flush_count
    err = 0.0
    for step in range(40):
        backend.advance_time(0.005)
        now_ns += 5_000_000
        servo.on_audio_packet(master_idx, 240, pcm, now_ns)
        master_idx += 240
        if step % 10 == 0:
            err, _ = servo.step_servo(now_ns)

    assert backend.flush_count == flushes_after
    assert abs(err) < 480.0


def test_broadcaster_resends_delay_on_calibrated_sink_reconnect() -> None:
    """Verify a calibrated sink receives its saved delay_comp when it reconnects with hello."""
    rx_ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_ctrl.bind(("127.0.0.1", 0))
    rx_ctrl.settimeout(1.0)
    rx_port = int(rx_ctrl.getsockname()[1])

    engine = BroadcasterEngine(audio_port=0, control_port=0)
    try:
        hello = encode_control_json({"cmd": "hello", "sink_id": "phone-a", "audio_port": 48100})
        engine._handle_control_packet(hello, ("127.0.0.1", rx_port))
        with engine._lock:
            engine._cal_seq = 1
            engine._cal_latencies["phone-a"] = 12_000.0
            engine._sinks["phone-a"].delay_comp_samples = 4800

        # simulate restarted receiver sending hello after reconnect
        engine._handle_control_packet(hello, ("127.0.0.1", rx_port))
        data, _ = rx_ctrl.recvfrom(4096)
        msg = decode_control_json(data)
        assert msg["cmd"] == "set_delay"
        assert msg["delay_samples"] == 4800
        assert msg["realign"] is True
        assert msg["cal_id"] == 1
    finally:
        rx_ctrl.close()
        engine.stop()


def test_broadcaster_late_join_calibration_updates_only_faster_newcomer() -> None:
    """Verify late-joining faster sink gets queued and calibrated without disturbing slower sink."""
    rx_slow = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_slow.bind(("127.0.0.1", 0))
    rx_slow.settimeout(0.2)
    rx_fast = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_fast.bind(("127.0.0.1", 0))
    rx_fast.settimeout(1.0)

    engine = BroadcasterEngine(audio_port=0, control_port=0)
    try:
        engine._cal_mic_device = WasapiDeviceInfo(0, "Dummy Mic", 1, 0, 48_000, False)
        engine._handle_control_packet(
            encode_control_json({"cmd": "hello", "sink_id": "slow", "audio_port": 48100}),
            ("127.0.0.1", int(rx_slow.getsockname()[1])),
        )
        with engine._lock:
            engine._cal_seq = 1
            engine._cal_latencies["slow"] = 16_000.0
            engine._sinks["slow"].delay_comp_samples = 0

        # late-joining faster sink registers after initial calibration
        engine._handle_control_packet(
            encode_control_json({"cmd": "hello", "sink_id": "fast-late", "audio_port": 48100}),
            ("127.0.0.1", int(rx_fast.getsockname()[1])),
        )
        assert "fast-late" in engine._pending_cal_sinks

        # feed synthetic calibration recording with a single chirp for fast-late at lag 12_000
        sr = 48_000
        lead = int(0.40 * sr)
        slot = int(0.85 * sr)
        chirp = generate_log_chirp(sr, duration_s=0.25, amplitude=0.5)
        rec = np.zeros(int(1.6 * sr), dtype=np.float32)
        chirp_pos = lead + 12_000
        rec[chirp_pos : chirp_pos + chirp.size] = chirp

        late_sink = [s for s in engine.list_sinks() if s.sink_id == "fast-late"]
        engine._process_calibration_recording(rec, chirp, 0, late_sink, lead, slot, min_snr=8.0)

        msg = decode_control_json(rx_fast.recvfrom(4096)[0])
        assert msg["cmd"] == "set_delay"
        assert abs(int(msg["delay_samples"]) - 4000) <= 2

        # slower sink had unchanged delay_comp (0) and must not receive a duplicate set_delay
        try:
            rx_slow.recvfrom(4096)
            slow_notified = True
        except TimeoutError:
            slow_notified = False
        assert not slow_notified
    finally:
        rx_slow.close()
        rx_fast.close()
        engine.stop()


def test_receiver_cli_parses_perf_mode() -> None:
    """Verify receiver CLI parses AAudio performance mode options."""
    parser = build_parser()
    assert parser.parse_args([]).perf_mode == "low-latency"
    assert parser.parse_args(["--perf-mode", "normal"]).perf_mode == "normal"
    assert parser.parse_args(["--perf-mode", "power-saving"]).perf_mode == "power-saving"


def test_receiver_stop_is_idempotent() -> None:
    """Verify calling ReceiverApp.stop() multiple times does not raise ValueError."""
    backend = FakeAudioBackend()
    app = ReceiverApp(sink_id="test-rx", backend=backend, audio_port=0, control_port=0)
    app.stop()
    app.stop()
