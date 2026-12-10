"""Termux Android audio receiver with ctypes AAudio bridge and Stage B PI drift servo."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import logging
import selectors
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from scaudio.common.protocol import (
    DEFAULT_AUDIO_PORT,
    DEFAULT_CHANNELS,
    DEFAULT_CONTROL_PORT,
    DEFAULT_SAMPLE_RATE,
    PTYPE_AUDIO_PCM,
    PTYPE_CTRL_JSON,
    PTYPE_CTRL_PING,
    decode_audio_packet,
    decode_control_json,
    decode_ping,
    encode_control_json,
    encode_pong,
    peek_packet_type,
)

LOGGER = logging.getLogger("scaudio.receiver")
_UDP_RCVBUF_BYTES = 2 * 1024 * 1024
_UDP_POLL_TIMEOUT_S = 0.05
_MAX_BURST_DRAIN_PACKETS = 128
_PERF_MODES: dict[str, int] = {
    "normal": 0,
    "power-saving": 1,
    "low-latency": 2,
}


class ScAudioStats(ctypes.Structure):
    """Mirrors C ScAudioStats struct in aaudio_bridge.c."""

    _fields_ = [
        ("frames_read", ctypes.c_int64),
        ("frames_written", ctypes.c_int64),
        ("timestamp_frame", ctypes.c_int64),
        ("timestamp_ns", ctypes.c_int64),
        ("ring_write_pos", ctypes.c_uint64),
        ("ring_read_pos", ctypes.c_uint64),
        ("underrun_frames", ctypes.c_uint64),
        ("xrun_count", ctypes.c_int32),
        ("actual_sample_rate", ctypes.c_int32),
        ("actual_channels", ctypes.c_int32),
        ("frames_per_burst", ctypes.c_int32),
        ("sharing_mode", ctypes.c_int32),
        ("last_error", ctypes.c_int32),
    ]


@dataclass(frozen=True, slots=True)
class AudioStatsSnapshot:
    """Typed snapshot of hardware and ring-buffer audio counters."""

    frames_read: int
    frames_written: int
    ring_queued_frames: int
    hw_queued_frames: int
    underrun_frames: int
    xrun_count: int
    actual_sample_rate: int
    actual_channels: int
    frames_per_burst: int
    sharing_mode: int
    last_error: int


class AudioBackend(Protocol):
    """Abstract audio output backend so Stage B sync logic is unit-testable without Android hardware."""

    def write_i16(self, pcm_bytes: bytes, num_frames: int) -> int:
        """Write interleaved int16 frames and return frames accepted."""
        ...

    def write_zeros(self, num_frames: int) -> int:
        """Write zero-filled frames and return frames accepted."""
        ...

    def flush(self) -> None:
        """Drop queued frames."""
        ...

    def set_rate_ppm(self, ppm: float) -> None:
        """Adjust fractional resampling rate offset in parts-per-million."""
        ...

    def get_stats(self) -> AudioStatsSnapshot:
        """Read hardware and ring-buffer counters."""
        ...

    def close(self) -> None:
        """Release audio resources."""
        ...


class CtypesAAudioBackend:
    """ctypes wrapper around aaudio_bridge.so."""

    def __init__(
        self,
        lib_path: Path,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        min_ring_frames: int = 32768,
        perf_mode: str = "low-latency",
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._configure_signatures()
        self._stats_buf = ScAudioStats()
        mode_code = _PERF_MODES.get(perf_mode, 2)
        if hasattr(self._lib, "sc_audio_open_ex"):
            ctx = self._lib.sc_audio_open_ex(sample_rate, channels, min_ring_frames, mode_code)
        else:
            ctx = self._lib.sc_audio_open(sample_rate, channels, min_ring_frames)
        if not ctx:
            msg = f"sc_audio_open failed for rate={sample_rate}, channels={channels}"
            raise RuntimeError(msg)
        self._ctx: int = int(ctx)
        stats = self.get_stats()
        sharing = "EXCLUSIVE" if stats.sharing_mode == 0 else "SHARED"
        LOGGER.info(
            "opened AAudio stream: rate=%d ch=%d burst=%d sharing=%s perf=%s",
            stats.actual_sample_rate,
            stats.actual_channels,
            stats.frames_per_burst,
            sharing,
            perf_mode,
        )

    def _configure_signatures(self) -> None:
        self._lib.sc_audio_open.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
        self._lib.sc_audio_open.restype = ctypes.c_void_p
        if hasattr(self._lib, "sc_audio_open_ex"):
            self._lib.sc_audio_open_ex.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32]
            self._lib.sc_audio_open_ex.restype = ctypes.c_void_p

        self._lib.sc_audio_write_i16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        self._lib.sc_audio_write_i16.restype = ctypes.c_int32

        self._lib.sc_audio_write_zeros.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._lib.sc_audio_write_zeros.restype = ctypes.c_int32

        self._lib.sc_audio_flush.argtypes = [ctypes.c_void_p]
        self._lib.sc_audio_flush.restype = None

        self._lib.sc_audio_set_rate_ppm.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self._lib.sc_audio_set_rate_ppm.restype = None

        self._lib.sc_audio_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ScAudioStats)]
        self._lib.sc_audio_get_stats.restype = None

        self._lib.sc_audio_close.argtypes = [ctypes.c_void_p]
        self._lib.sc_audio_close.restype = None

    def write_i16(self, pcm_bytes: bytes, num_frames: int) -> int:
        """Push interleaved int16 PCM bytes into the lock-free ring buffer."""
        return int(self._lib.sc_audio_write_i16(self._ctx, pcm_bytes, num_frames))

    def write_zeros(self, num_frames: int) -> int:
        """Push zero-filled frames into the lock-free ring buffer."""
        return int(self._lib.sc_audio_write_zeros(self._ctx, num_frames))

    def flush(self) -> None:
        """Reset the ring buffer read pointer."""
        self._lib.sc_audio_flush(self._ctx)

    def set_rate_ppm(self, ppm: float) -> None:
        """Set fractional resampling offset in ppm."""
        self._lib.sc_audio_set_rate_ppm(self._ctx, float(ppm))

    def get_stats(self) -> AudioStatsSnapshot:
        """Snapshot AAudio hardware and ring-buffer counters."""
        raw = self._stats_buf
        self._lib.sc_audio_get_stats(self._ctx, ctypes.byref(raw))
        ring_queued = max(0, int(raw.ring_write_pos) - int(raw.ring_read_pos))
        hw_queued = max(0, int(raw.frames_written) - int(raw.frames_read))
        return AudioStatsSnapshot(
            frames_read=int(raw.frames_read),
            frames_written=int(raw.frames_written),
            ring_queued_frames=ring_queued,
            hw_queued_frames=hw_queued,
            underrun_frames=int(raw.underrun_frames),
            xrun_count=int(raw.xrun_count),
            actual_sample_rate=int(raw.actual_sample_rate),
            actual_channels=int(raw.actual_channels),
            frames_per_burst=int(raw.frames_per_burst),
            sharing_mode=int(raw.sharing_mode),
            last_error=int(raw.last_error),
        )

    def close(self) -> None:
        """Close the AAudio stream and free native context."""
        if self._ctx:
            self._lib.sc_audio_close(self._ctx)
            self._ctx = 0


def _trim_leading_frames(pcm_bytes: bytes, frame_count: int, overlap: int) -> tuple[bytes, int]:
    if overlap <= 0:
        return (pcm_bytes, frame_count)
    if overlap >= frame_count:
        return (b"", 0)
    channels = len(pcm_bytes) // (frame_count * 2)
    return (pcm_bytes[overlap * channels * 2 :], frame_count - overlap)


class DriftServoPipeline:
    """Stage B jitter-buffer manager and PI clock-drift feedback loop."""

    def __init__(
        self,
        backend: AudioBackend,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        base_buffer_ms: float = 35.0,
        kp_ppm_per_frame: float = 4.0,
        ki_ppm_per_frame_s: float = 0.6,
        max_ppm: float = 150.0,
        err_window_samples: int = 40,
        warmup_packets: int = 10,
    ) -> None:
        self._backend = backend
        self._sample_rate = sample_rate
        self._base_buffer_frames = round((base_buffer_ms / 1000.0) * sample_rate)
        self._burst_frames = max(0, backend.get_stats().frames_per_burst)
        self._delay_comp_frames = 0
        self._kp = kp_ppm_per_frame
        self._ki = ki_ppm_per_frame_s
        self._max_ppm = max_ppm
        self._warmup_packets = max(1, warmup_packets)
        self._packets_seen = 0
        self._last_packet_ns = 0

        self._t0_est_ns: float | None = None
        self._written_master_end: int | None = None
        self._err_window_size = max(1, err_window_samples)
        self._err_window: deque[float] = deque(maxlen=self._err_window_size)
        self._integral_ppm = 0.0
        self._last_ppm = 0.0
        self._last_servo_ns = 0
        self._realign_requested = False
        self._underrun_baseline: int | None = None
        self._last_cal_id: int | None = None

    @property
    def target_buffer_frames(self) -> int:
        """Return ring buffer target floored at 2.5x hardware burst plus Stage A delay compensation."""
        burst_floor = round(2.5 * self._burst_frames)
        return max(self._base_buffer_frames, burst_floor) + self._delay_comp_frames

    @property
    def last_ppm(self) -> float:
        """Return the most recent PI rate correction in ppm."""
        return self._last_ppm

    def active_underruns(self, raw_underruns: int) -> int:
        """Return underrun frames accumulated since active stream alignment."""
        if self._underrun_baseline is None:
            return 0
        return max(0, raw_underruns - self._underrun_baseline)

    def set_delay_compensation(
        self,
        delay_samples: int,
        *,
        force_realign: bool = False,
        cal_id: int | None = None,
    ) -> None:
        """Apply Stage A per-sink delay compensation and request clean buffer realignment."""
        if cal_id is not None and cal_id == self._last_cal_id:
            return
        if cal_id is not None:
            self._last_cal_id = cal_id
        clamped = max(0, int(delay_samples))
        delta = abs(clamped - self._delay_comp_frames)
        self._delay_comp_frames = clamped
        if force_realign or delta > 96:
            self._realign_requested = True
        LOGGER.info("updated delay_comp=%d frames (target=%d frames)", clamped, self.target_buffer_frames)

    def _is_discontinuity(self, master_sample_idx: int, rx_now_ns: int, prev_packet_ns: int) -> tuple[bool, int, int]:
        stall_ns = rx_now_ns - prev_packet_ns if prev_packet_ns > 0 else 0
        target_ns = round(self.target_buffer_frames * 1_000_000_000 / self._sample_rate)
        stall_limit_ns = max(600_000_000, target_ns + 300_000_000)
        assert self._written_master_end is not None
        gap = master_sample_idx - self._written_master_end
        gap_limit = max(self.target_buffer_frames, 2400)
        is_disc = stall_ns > stall_limit_ns or gap > gap_limit or gap < -2400
        return (is_disc, gap, stall_ns)

    def on_audio_packet(self, master_sample_idx: int, frame_count: int, pcm_bytes: bytes, rx_now_ns: int) -> None:
        """Ingest one UDP PCM packet, update clock-origin estimate, and push into audio backend."""
        prev_packet_ns = self._last_packet_ns
        self._last_packet_ns = rx_now_ns
        if self._written_master_end is not None and not self._realign_requested:
            is_disc, gap, stall_ns = self._is_discontinuity(master_sample_idx, rx_now_ns, prev_packet_ns)
            if is_disc:
                LOGGER.warning(
                    "stream discontinuity (gap=%d frames, stall=%.1f ms), resetting clock origin and realigning",
                    gap,
                    stall_ns / 1_000_000.0,
                )
                self._reset_stream_state()

        self._packets_seen += 1
        self._update_clock_origin(master_sample_idx + frame_count, rx_now_ns)

        if self._packets_seen < self._warmup_packets:
            return

        if self._written_master_end is None or self._realign_requested:
            self._realign_stream(master_sample_idx, frame_count, pcm_bytes)
            return

        gap = master_sample_idx - self._written_master_end
        if gap > 0:
            self._backend.write_zeros(gap)
            self._written_master_end += gap
        elif gap < 0:
            # drop duplicate or already-written leading frames
            pcm_bytes, frame_count = _trim_leading_frames(pcm_bytes, frame_count, -gap)
            if frame_count <= 0:
                return

        accepted = self._backend.write_i16(pcm_bytes, frame_count)
        self._written_master_end += accepted

    def on_audio_burst(self, packets: list[tuple[int, int, bytes]], rx_now_ns: int) -> None:
        """Ingest a drained burst of UDP audio packets without stacking stale prefill."""
        if not packets:
            return
        if len(packets) == 1:
            m_idx, fcount, pcm = packets[0]
            self.on_audio_packet(m_idx, fcount, pcm, rx_now_ns)
            return

        if self._written_master_end is None or self._realign_requested:
            # only anchor alignment on the newest packet so older queued packets never overfill prefill
            m_idx, fcount, pcm = packets[-1]
            self.on_audio_packet(m_idx, fcount, pcm, rx_now_ns)
            return

        prev_packet_ns = self._last_packet_ns
        is_disc, gap, stall_ns = self._is_discontinuity(packets[0][0], rx_now_ns, prev_packet_ns)
        if is_disc:
            LOGGER.warning(
                "stream discontinuity (gap=%d frames, stall=%.1f ms), resetting clock origin and realigning",
                gap,
                stall_ns / 1_000_000.0,
            )
            self._reset_stream_state()
            m_idx, fcount, pcm = packets[-1]
            self.on_audio_packet(m_idx, fcount, pcm, rx_now_ns)
            return

        queued_now = self._backend.get_stats().ring_queued_frames
        end_idx = packets[-1][0] + packets[-1][1]
        burst_span = max(0, end_idx - self._written_master_end)
        overflow_tol = max(1920, round(0.25 * float(self.target_buffer_frames)))
        if (queued_now + burst_span) > (self.target_buffer_frames + overflow_tol):
            self._realign_burst_window(packets, rx_now_ns)
            return

        for m_idx, fcount, pcm in packets:
            self.on_audio_packet(m_idx, fcount, pcm, rx_now_ns)

    def _realign_burst_window(self, packets: list[tuple[int, int, bytes]], rx_now_ns: int) -> None:
        end_idx = packets[-1][0] + packets[-1][1]
        window_start = end_idx - self.target_buffer_frames
        kept = [pkt for pkt in packets if pkt[0] >= window_start]
        if not kept:
            kept = [packets[-1]]

        self._last_packet_ns = rx_now_ns
        self._update_clock_origin(end_idx, rx_now_ns)
        self._backend.flush()
        self._err_window.clear()
        self._integral_ppm = 0.0
        self._last_ppm = 0.0
        self._backend.set_rate_ppm(0.0)
        self._realign_requested = False

        cursor = window_start
        for m_idx, fcount, pcm in kept:
            if m_idx > cursor:
                cursor += self._backend.write_zeros(m_idx - cursor)
            slice_pcm, slice_frames = _trim_leading_frames(pcm, fcount, max(0, cursor - m_idx))
            if slice_frames > 0:
                cursor += self._backend.write_i16(slice_pcm, slice_frames)

        self._written_master_end = cursor
        self._underrun_baseline = self._backend.get_stats().underrun_frames

    def _reset_stream_state(self) -> None:
        self._backend.flush()
        self._t0_est_ns = None
        self._written_master_end = None
        self._packets_seen = 0
        self._err_window.clear()
        self._integral_ppm = 0.0
        self._last_ppm = 0.0
        self._backend.set_rate_ppm(0.0)
        self._underrun_baseline = None

    def step_servo(self, now_ns: int) -> tuple[float, float]:
        """Compute buffer error against master clock and update fractional resampler ppm."""
        if self._t0_est_ns is None or self._written_master_end is None:
            return (0.0, 0.0)
        if (now_ns - self._last_packet_ns) > 250_000_000:
            self._last_servo_ns = now_ns
            return (0.0, self._last_ppm)

        if self._last_servo_ns == 0:
            self._last_servo_ns = now_ns
            return (0.0, self._last_ppm)

        dt_s = max(0.005, min(0.5, (now_ns - self._last_servo_ns) / 1_000_000_000.0))
        self._last_servo_ns = now_ns

        stats = self._backend.get_stats()
        m_now = ((float(now_ns) - self._t0_est_ns) * float(self._sample_rate)) / 1_000_000_000.0
        m_dac = float(self._written_master_end - stats.ring_queued_frames)
        buffered_frames = m_now - m_dac
        error_frames = buffered_frames - float(self.target_buffer_frames)
        self._err_window.append(error_frames)
        filtered_err = sum(self._err_window) / float(len(self._err_window))

        drift_reset_limit = max(1440.0, 0.75 * float(self.target_buffer_frames))
        if len(self._err_window) >= self._err_window_size and abs(filtered_err) > drift_reset_limit:
            LOGGER.warning("sustained buffer drift (%.1f frames), resetting clock origin and realigning", filtered_err)
            self._reset_stream_state()
            return (0.0, 0.0)

        # positive error means receiver buffer is deeper than target -> consume slightly faster (ppm > 0)
        self._integral_ppm = max(
            -self._max_ppm * 0.7,
            min(self._max_ppm * 0.7, self._integral_ppm + self._ki * filtered_err * dt_s),
        )
        ppm = max(-self._max_ppm, min(self._max_ppm, self._kp * filtered_err + self._integral_ppm))
        self._last_ppm = ppm
        self._backend.set_rate_ppm(ppm)
        return (filtered_err, ppm)

    def _update_clock_origin(self, master_sample_idx: int, rx_now_ns: int) -> None:
        sample_t0_ns = float(rx_now_ns) - (float(master_sample_idx) * 1_000_000_000.0 / float(self._sample_rate))
        if self._t0_est_ns is None:
            self._t0_est_ns = sample_t0_ns
            return
        if sample_t0_ns < self._t0_est_ns:
            # fast-track downward to follow the true minimum Wi-Fi transit floor
            self._t0_est_ns = 0.5 * self._t0_est_ns + 0.5 * sample_t0_ns
        else:
            # leak upward very slowly to track crystal offset while ignoring jitter spikes
            self._t0_est_ns = 0.9995 * self._t0_est_ns + 0.0005 * sample_t0_ns

    def _realign_stream(self, master_sample_idx: int, frame_count: int, pcm_bytes: bytes) -> None:
        self._backend.flush()
        self._err_window.clear()
        self._integral_ppm = 0.0
        self._last_ppm = 0.0
        self._backend.set_rate_ppm(0.0)
        self._realign_requested = False

        # regulate ring queue directly so hardware burst callbacks never starve
        prefill_zeros = max(0, self.target_buffer_frames - frame_count)
        if prefill_zeros > 0:
            self._backend.write_zeros(prefill_zeros)
        accepted = self._backend.write_i16(pcm_bytes, frame_count)
        self._written_master_end = master_sample_idx + accepted
        self._underrun_baseline = self._backend.get_stats().underrun_frames


class ReceiverApp:
    """UDP receiver daemon coordinating audio ingestion, control messages, and telemetry."""

    def __init__(
        self,
        sink_id: str,
        backend: AudioBackend,
        audio_port: int = DEFAULT_AUDIO_PORT,
        control_port: int = DEFAULT_CONTROL_PORT,
        broadcaster_ip: str | None = None,
        base_buffer_ms: float = 35.0,
    ) -> None:
        self._sink_id = sink_id
        self._backend = backend
        self._audio_port = audio_port
        self._control_port = control_port
        self._broadcaster_ip = broadcaster_ip
        self._servo = DriftServoPipeline(backend, base_buffer_ms=base_buffer_ms)

        self._audio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._audio_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _UDP_RCVBUF_BYTES)
        except OSError as exc:
            LOGGER.warning("failed to set SO_RCVBUF=%d: %s", _UDP_RCVBUF_BYTES, exc)
        else:
            actual_rcvbuf = self._audio_sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            LOGGER.info("audio UDP SO_RCVBUF=%d bytes", actual_rcvbuf)
        self._audio_sock.bind(("", self._audio_port))
        self._audio_sock.setblocking(False)
        self._audio_sel: selectors.BaseSelector = selectors.DefaultSelector()
        self._audio_sel.register(self._audio_sock, selectors.EVENT_READ)

        self._ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._ctrl_sock.bind(("", self._control_port))
        self._ctrl_sock.settimeout(_UDP_POLL_TIMEOUT_S)

        self._stop_event = threading.Event()
        self._ctrl_thread: threading.Thread | None = None
        self._stopped = False

    def run(self, duration_s: float | None = None) -> None:
        """Run UDP audio receive loop and periodic PI servo updates."""
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="scaudio-rx-ctrl", daemon=True)
        self._ctrl_thread.start()
        if self._broadcaster_ip:
            self._send_hello(self._broadcaster_ip)

        start_ns = time.monotonic_ns()
        next_servo_ns = start_ns + 50_000_000
        next_telem_ns = start_ns + 500_000_000

        try:
            while not self._stop_event.is_set():
                now_ns = time.monotonic_ns()
                if duration_s is not None and (now_ns - start_ns) >= int(duration_s * 1_000_000_000):
                    break
                self._poll_audio_packet()
                now_ns = time.monotonic_ns()
                if now_ns >= next_servo_ns:
                    err, ppm = self._servo.step_servo(now_ns)
                    LOGGER.debug("servo err=%.1f frames ppm=%.2f", err, ppm)
                    next_servo_ns = now_ns + 50_000_000
                if now_ns >= next_telem_ns:
                    self._send_telemetry()
                    next_telem_ns = now_ns + 500_000_000
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop threads and release sockets and AAudio stream."""
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=1.0)
            self._ctrl_thread = None
        with contextlib.suppress(OSError, KeyError, ValueError):
            self._audio_sel.unregister(self._audio_sock)
        self._audio_sel.close()
        self._audio_sock.close()
        self._ctrl_sock.close()
        self._backend.close()
        LOGGER.info("receiver stopped")

    def _poll_audio_packet(self) -> int:
        try:
            ready = self._audio_sel.select(timeout=_UDP_POLL_TIMEOUT_S)
        except (OSError, ValueError):
            return 0
        if not ready:
            return 0

        packets: list[tuple[int, int, bytes]] = []
        while len(packets) < _MAX_BURST_DRAIN_PACKETS and not self._stop_event.is_set():
            try:
                data, addr = self._audio_sock.recvfrom(4096)
            except (BlockingIOError, OSError):
                break
            self._collect_audio_datagram(data, addr, packets)
            try:
                if not self._audio_sel.select(timeout=0.0):
                    break
            except (OSError, ValueError):
                break

        if packets:
            self._servo.on_audio_burst(packets, time.monotonic_ns())
        return len(packets)

    def _collect_audio_datagram(
        self,
        data: bytes,
        addr: tuple[str, int],
        out_packets: list[tuple[int, int, bytes]],
    ) -> None:
        if self._broadcaster_ip is None:
            self._broadcaster_ip = addr[0]
            self._send_hello(addr[0])
        if peek_packet_type(data) != PTYPE_AUDIO_PCM:
            return
        pkt = decode_audio_packet(data)
        out_packets.append((pkt.master_sample_idx, pkt.frame_count, pkt.pcm_bytes))

    def _control_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                data, addr = self._ctrl_sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            self._handle_control(data, addr)

    def _handle_control(self, data: bytes, addr: tuple[str, int]) -> None:
        ptype = peek_packet_type(data)
        if ptype == PTYPE_CTRL_PING:
            t2_ns = time.monotonic_ns()
            ping = decode_ping(data)
            pong = encode_pong(ping.t1_pc_ns, t2_ns, time.monotonic_ns())
            self._ctrl_sock.sendto(pong, addr)
            return
        if ptype != PTYPE_CTRL_JSON:
            return
        msg = decode_control_json(data)
        if msg.get("cmd") == "set_delay":
            raw_delay = msg.get("delay_samples", 0)
            delay_samples = int(raw_delay) if isinstance(raw_delay, (int, float, str)) else 0
            raw_cal_id = msg.get("cal_id")
            cal_id = int(raw_cal_id) if isinstance(raw_cal_id, (int, float, str)) else None
            self._servo.set_delay_compensation(
                delay_samples,
                force_realign=bool(msg.get("realign", False)),
                cal_id=cal_id,
            )

    def _send_hello(self, ip: str) -> None:
        pkt = encode_control_json({"cmd": "hello", "sink_id": self._sink_id, "audio_port": self._audio_port})
        self._ctrl_sock.sendto(pkt, (ip, self._control_port))
        LOGGER.info("sent hello to %s:%d as %s", ip, self._control_port, self._sink_id)

    def _send_telemetry(self) -> None:
        stats = self._backend.get_stats()
        buf_frames = stats.ring_queued_frames
        if self._broadcaster_ip:
            pkt = encode_control_json(
                {
                    "cmd": "telemetry",
                    "sink_id": self._sink_id,
                    "buffer_frames": buf_frames,
                    "target_frames": self._servo.target_buffer_frames,
                    "ppm": round(self._servo.last_ppm, 2),
                    "xruns": stats.xrun_count,
                    "underruns": self._servo.active_underruns(stats.underrun_frames),
                    "frames_read": stats.frames_read,
                }
            )
            self._ctrl_sock.sendto(pkt, (self._broadcaster_ip, self._control_port))


def configure_logging(verbose: bool) -> None:
    """Configure console logging with timestamp, level, and message."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the Android Termux receiver."""
    parser = argparse.ArgumentParser(prog="scaudio-rx", description="Termux AAudio network receiver")
    parser.add_argument("--sink-id", default="android-1", help="identifier reported to broadcaster")
    parser.add_argument("--broadcaster", default=None, help="optional broadcaster IP for initial hello")
    parser.add_argument("--audio-port", type=int, default=DEFAULT_AUDIO_PORT)
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    parser.add_argument("--buffer-ms", type=float, default=35.0, help="minimum ring buffer target in ms")
    parser.add_argument(
        "--perf-mode",
        choices=tuple(_PERF_MODES),
        default="low-latency",
        help="AAudio performance mode (normal/power-saving lower CPU wakeups)",
    )
    parser.add_argument("--duration", type=float, default=None, help="optional run duration in seconds")
    parser.add_argument(
        "--lib", default=str(Path(__file__).with_name("aaudio_bridge.so")), help="path to aaudio_bridge.so"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Receiver CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(bool(args.verbose))

    backend = CtypesAAudioBackend(Path(str(args.lib)), perf_mode=str(args.perf_mode))
    app = ReceiverApp(
        sink_id=str(args.sink_id),
        backend=backend,
        audio_port=int(args.audio_port),
        control_port=int(args.control_port),
        broadcaster_ip=str(args.broadcaster) if args.broadcaster else None,
        base_buffer_ms=float(args.buffer_ms),
    )
    try:
        app.run(duration_s=args.duration)
    except KeyboardInterrupt:
        LOGGER.info("interrupted by user")
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
