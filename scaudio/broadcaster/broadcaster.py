from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from scaudio.broadcaster.audio_capture import FramePacer, MicRecorder, WasapiDeviceInfo
from scaudio.broadcaster.calibration import (
    ChirpMatchResult,
    chirp_to_stereo_int16,
    compute_delay_compensations,
    estimate_chirp_lag,
    generate_log_chirp,
)
from scaudio.common.protocol import (
    DEFAULT_AUDIO_PORT,
    DEFAULT_CHANNELS,
    DEFAULT_CONTROL_PORT,
    DEFAULT_PACKET_FRAMES,
    DEFAULT_SAMPLE_RATE,
    PTYPE_CTRL_JSON,
    PTYPE_CTRL_PONG,
    decode_control_json,
    decode_pong,
    encode_audio_packet,
    encode_control_json,
    encode_ping,
    peek_packet_type,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

LOGGER = logging.getLogger("scaudio.broadcaster")
_WMM_VIDEO_TOS = 0xA0  # DSCP CS5 / WMM AC_VI to prioritize real-time audio over background traffic


class PcmChunkSource(Protocol):
    """Protocol for fixed-size 48 kHz stereo int16 chunk producers."""

    def read_chunk(self, timeout_s: float = 0.015) -> NDArray[np.int16]:
        """Return the next interleaved int16 chunk."""
        ...

    def consume_skipped_frames(self) -> int:
        """Return and clear any frames skipped during a host stall."""
        ...


class SineToneSource:
    """Paced stereo sine-wave generator for smoke testing without WASAPI capture."""

    def __init__(
        self,
        freq_hz: float = 440.0,
        amplitude: float = 0.25,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        packet_frames: int = DEFAULT_PACKET_FRAMES,
    ) -> None:
        self._freq_hz = freq_hz
        self._amplitude = amplitude
        self._sample_rate = sample_rate
        self._channels = channels
        self._packet_frames = packet_frames
        self._sample_idx = 0
        self._pacer = FramePacer(packet_frames=packet_frames, sample_rate=sample_rate)
        self._skipped_frames = 0

    def consume_skipped_frames(self) -> int:
        """Return and clear frames skipped during a host stall."""
        skipped = self._skipped_frames
        self._skipped_frames = 0
        return skipped

    def read_chunk(self, timeout_s: float = 0.015) -> NDArray[np.int16]:
        """Generate the next paced stereo int16 sine chunk."""
        del timeout_s
        skipped = self._pacer.wait_next_tick()
        if skipped > 0:
            self._skipped_frames += skipped
            self._sample_idx += skipped

        idx = np.arange(self._sample_idx, self._sample_idx + self._packet_frames, dtype=np.float64)
        self._sample_idx += self._packet_frames
        mono = self._amplitude * np.sin(2.0 * np.pi * self._freq_hz * idx / float(self._sample_rate))
        stereo = np.repeat(mono[:, None], self._channels, axis=1)
        return np.rint(np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(-1)


def _empty_telemetry() -> dict[str, float | int | str]:
    return {}


@dataclass
class SinkState:
    """Connected Android sink state and calibration offset."""

    sink_id: str
    ip: str
    audio_port: int = DEFAULT_AUDIO_PORT
    control_port: int = DEFAULT_CONTROL_PORT
    delay_comp_samples: int = 0
    last_seen_ns: int = field(default_factory=time.perf_counter_ns)
    last_telemetry: dict[str, float | int | str] = field(default_factory=_empty_telemetry)


@dataclass
class _CalibrationSlot:
    """Scheduled per-sink chirp injection window in master_sample_idx coordinates."""

    sink_id: str
    start_sample: int
    chirp_stereo_i16: NDArray[np.int16]


class BroadcasterEngine:
    """Streams timestamped UDP PCM audio to registered sinks and runs Stage A calibration."""

    def __init__(
        self,
        initial_sinks: list[tuple[str, str]] | None = None,
        audio_port: int = DEFAULT_AUDIO_PORT,
        control_port: int = DEFAULT_CONTROL_PORT,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        packet_frames: int = DEFAULT_PACKET_FRAMES,
    ) -> None:
        self._audio_port = audio_port
        self._control_port = control_port
        self._sample_rate = sample_rate
        self._channels = channels
        self._packet_frames = packet_frames
        self._audio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with contextlib.suppress(OSError):
            self._audio_sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, _WMM_VIDEO_TOS)
            self._ctrl_sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, _WMM_VIDEO_TOS)
        self._ctrl_sock.bind(("", self._control_port))
        self._ctrl_sock.settimeout(0.2)

        self._lock = threading.Lock()
        self._sinks: dict[str, SinkState] = {}
        for sink_id, ip in initial_sinks or []:
            self._sinks[sink_id] = SinkState(
                sink_id=sink_id,
                ip=ip,
                audio_port=audio_port,
                control_port=control_port,
            )

        self._stop_event = threading.Event()
        self._cal_wakeup = threading.Event()
        self._master_sample_idx = 0
        self._seq = 0
        self._cal_seq = 0
        self._cal_active = False
        self._cal_slots: list[_CalibrationSlot] = []
        self._cal_mic_device: WasapiDeviceInfo | None = None
        self._cal_delay_s = 1.5
        self._cal_latencies: dict[str, float] = {}
        self._pending_cal_sinks: set[str] = set()
        self._ctrl_thread: threading.Thread | None = None
        self._cal_thread: threading.Thread | None = None

    @property
    def master_sample_idx(self) -> int:
        """Return the current broadcaster master sample index."""
        with self._lock:
            return self._master_sample_idx

    def start_control_listener(self) -> None:
        """Start background listener for sink hellos, pongs, and telemetry."""
        if self._ctrl_thread is not None:
            return
        self._stop_event.clear()
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="scaudio-ctrl", daemon=True)
        self._ctrl_thread.start()
        LOGGER.info("control listener bound on UDP port %d", self._control_port)

    def enable_auto_calibration(
        self,
        mic_device: WasapiDeviceInfo,
        cal_delay_s: float = 1.5,
        *,
        wait_timeout_s: float = 10.0,
    ) -> None:
        """Start background Stage A calibration for initial and late-joining sinks."""
        with self._lock:
            self._cal_mic_device = mic_device
            self._cal_delay_s = max(0.5, cal_delay_s)
        if self._cal_thread is not None:
            self._cal_wakeup.set()
            return
        self._cal_thread = threading.Thread(
            target=self._auto_calibration_loop,
            args=(wait_timeout_s,),
            name="scaudio-cal",
            daemon=True,
        )
        self._cal_thread.start()

    def stop(self) -> None:
        """Signal shutdown and close sockets."""
        self._stop_event.set()
        self._cal_wakeup.set()
        if self._cal_thread is not None:
            self._cal_thread.join(timeout=2.0)
            self._cal_thread = None
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=1.0)
            self._ctrl_thread = None
        self._audio_sock.close()
        self._ctrl_sock.close()
        LOGGER.info("broadcaster sockets closed")

    def list_sinks(self) -> list[SinkState]:
        """Snapshot registered sink states."""
        with self._lock:
            return list(self._sinks.values())

    def send_delay_compensation(
        self,
        sink: SinkState,
        delay_samples: int,
        *,
        realign: bool = True,
        cal_id: int | None = None,
    ) -> None:
        """Send target delay compensation in samples to a sink (retried 3x for UDP reliability)."""
        payload: dict[str, Any] = {"cmd": "set_delay", "delay_samples": int(delay_samples), "realign": realign}
        if cal_id is not None:
            payload["cal_id"] = cal_id
        pkt = encode_control_json(payload)
        for idx in range(3):
            if self._stop_event.is_set():
                return
            try:
                self._ctrl_sock.sendto(pkt, (sink.ip, sink.control_port))
            except OSError:
                if self._stop_event.is_set():
                    return
                raise
            if idx < 2 and self._stop_event.wait(0.03):
                return
        LOGGER.info(
            "sent set_delay=%d samples (%.2f ms) to %s (%s)",
            delay_samples,
            delay_samples / 48.0,
            sink.sink_id,
            sink.ip,
        )

    def run_stream_loop(self, source: PcmChunkSource, duration_s: float | None = None) -> None:
        """Continuously read PCM chunks and fan out UDP packets to all sinks."""
        self.start_control_listener()
        self._ping_all_sinks()
        start_ns = time.perf_counter_ns()
        next_log_ns = start_ns + 2_000_000_000

        while not self._stop_event.is_set():
            if duration_s is not None and (time.perf_counter_ns() - start_ns) >= int(duration_s * 1_000_000_000):
                break
            chunk = source.read_chunk()
            skipped = source.consume_skipped_frames()
            if skipped > 0:
                with self._lock:
                    self._master_sample_idx += skipped
                LOGGER.warning("broadcaster stalled; advanced master_sample_idx by %d frames", skipped)
            self._broadcast_chunk(chunk)
            now_ns = time.perf_counter_ns()
            if now_ns >= next_log_ns:
                self._ping_all_sinks()
                self._log_sink_summary()
                next_log_ns = now_ns + 2_000_000_000

    def _ping_all_sinks(self) -> None:
        pkt = encode_ping(time.perf_counter_ns())
        for sink in self.list_sinks():
            self._ctrl_sock.sendto(pkt, (sink.ip, sink.control_port))

    def _broadcast_chunk(self, chunk: NDArray[np.int16]) -> None:
        with self._lock:
            sinks = list(self._sinks.values())
            sample_idx = self._master_sample_idx
            seq = self._seq
            self._master_sample_idx += self._packet_frames
            self._seq += 1
            cal_active = self._cal_active
            cal_slots = list(self._cal_slots) if cal_active else []

        if not sinks:
            return
        if not cal_active:
            pkt = encode_audio_packet(
                self._channels,
                self._sample_rate,
                sample_idx,
                seq,
                self._packet_frames,
                chunk.tobytes(),
            )
            for sink in sinks:
                self._audio_sock.sendto(pkt, (sink.ip, sink.audio_port))
            return

        self._broadcast_calibration_chunk(sinks, cal_slots, sample_idx, seq)

    def _broadcast_calibration_chunk(
        self,
        sinks: list[SinkState],
        cal_slots: list[_CalibrationSlot],
        sample_idx: int,
        seq: int,
    ) -> None:
        zeros = np.zeros(self._packet_frames * self._channels, dtype=np.int16)
        for sink in sinks:
            payload_arr = self._extract_slot_chunk(cal_slots, sink.sink_id, sample_idx, zeros)
            pkt = encode_audio_packet(
                self._channels,
                self._sample_rate,
                sample_idx,
                seq,
                self._packet_frames,
                payload_arr.tobytes(),
            )
            self._audio_sock.sendto(pkt, (sink.ip, sink.audio_port))

    def _extract_slot_chunk(
        self,
        cal_slots: list[_CalibrationSlot],
        sink_id: str,
        sample_idx: int,
        zeros: NDArray[np.int16],
    ) -> NDArray[np.int16]:
        pkt_end = sample_idx + self._packet_frames
        for slot in cal_slots:
            if slot.sink_id != sink_id:
                continue
            chirp_frames = slot.chirp_stereo_i16.size // self._channels
            slot_end = slot.start_sample + chirp_frames
            ov_start = max(sample_idx, slot.start_sample)
            ov_end = min(pkt_end, slot_end)
            if ov_start >= ov_end:
                continue
            out = zeros.copy()
            dst_off = (ov_start - sample_idx) * self._channels
            src_off = (ov_start - slot.start_sample) * self._channels
            count = (ov_end - ov_start) * self._channels
            out[dst_off : dst_off + count] = slot.chirp_stereo_i16[src_off : src_off + count]
            return out
        return zeros

    def run_stage_a_calibration(
        self,
        mic_device: WasapiDeviceInfo,
        chirp_duration_s: float = 0.25,
        slot_spacing_s: float = 0.85,
        min_snr: float = 8.0,
        target_sinks: list[SinkState] | None = None,
    ) -> dict[str, ChirpMatchResult]:
        """Inject time-slotted chirps per sink, record USB mic, and push delay compensation."""
        sinks = self.list_sinks() if target_sinks is None else list(target_sinks)
        if not sinks:
            msg = "no sinks registered for calibration"
            raise RuntimeError(msg)

        ref_chirp = generate_log_chirp(self._sample_rate, duration_s=chirp_duration_s)
        chirp_stereo = chirp_to_stereo_int16(ref_chirp)
        lead_frames = int(0.40 * self._sample_rate)
        slot_frames = int(slot_spacing_s * self._sample_rate)
        total_s = 0.45 + len(sinks) * slot_spacing_s + 0.35

        recorder = MicRecorder(mic_device, target_rate=self._sample_rate)
        recorder.open_and_prime()
        try:
            with self._lock:
                self._cal_mic_device = mic_device
                mic_start_idx = self._master_sample_idx
                self._cal_slots = [
                    _CalibrationSlot(
                        sink_id=sink.sink_id,
                        start_sample=mic_start_idx + lead_frames + i * slot_frames,
                        chirp_stereo_i16=chirp_stereo,
                    )
                    for i, sink in enumerate(sinks)
                ]
                self._cal_active = True

            recording = recorder.record_mono(duration_s=total_s)
        finally:
            recorder.close()
            with self._lock:
                self._cal_active = False
                self._cal_slots = []

        return self._process_calibration_recording(
            recording, ref_chirp, mic_start_idx, sinks, lead_frames, slot_frames, min_snr
        )

    def _auto_calibration_loop(self, wait_timeout_s: float) -> None:
        deadline = time.monotonic() + wait_timeout_s
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            sinks = self.list_sinks()
            if sinks and all(bool(s.last_telemetry) for s in sinks):
                break
            self._stop_event.wait(0.2)

        if self._stop_event.wait(self._cal_delay_s):
            return

        with self._lock:
            mic_dev = self._cal_mic_device
        if mic_dev is not None and self.list_sinks():
            self.run_stage_a_calibration(mic_dev)

        while not self._stop_event.is_set():
            self._cal_wakeup.wait(timeout=0.5)
            self._cal_wakeup.clear()
            if self._stop_event.is_set():
                break
            self._run_pending_late_join_calibration()

    def _run_pending_late_join_calibration(self) -> None:
        with self._lock:
            mic_dev = self._cal_mic_device
            pending_ids = {
                sid for sid in self._pending_cal_sinks if sid in self._sinks and sid not in self._cal_latencies
            }
        if mic_dev is None or not pending_ids:
            return

        # allow late-joining receiver time to open AAudio and emit telemetry before chirping
        telem_deadline = time.monotonic() + 3.0
        while not self._stop_event.is_set() and time.monotonic() < telem_deadline:
            sinks_now = {s.sink_id: s for s in self.list_sinks()}
            if all(sid in sinks_now and bool(sinks_now[sid].last_telemetry) for sid in pending_ids):
                break
            self._stop_event.wait(0.2)

        if self._stop_event.wait(0.4):
            return

        targets = [s for s in self.list_sinks() if s.sink_id in pending_ids]
        if targets:
            LOGGER.info("running late-join calibration for %s", ", ".join(s.sink_id for s in targets))
            self.run_stage_a_calibration(mic_dev, target_sinks=targets)

    def _process_calibration_recording(
        self,
        recording: NDArray[np.float32],
        ref_chirp: NDArray[np.float32],
        mic_start_idx: int,
        sinks: list[SinkState],
        lead_frames: int,
        slot_frames: int,
        min_snr: float,
    ) -> dict[str, ChirpMatchResult]:
        del mic_start_idx
        results: dict[str, ChirpMatchResult] = {}
        new_latencies: dict[str, float] = {}
        for i, sink in enumerate(sinks):
            sched_offset = lead_frames + i * slot_frames
            win_start = max(0, sched_offset - int(0.02 * self._sample_rate))
            win_end = min(recording.size, sched_offset + slot_frames - int(0.05 * self._sample_rate))
            match = estimate_chirp_lag(recording, ref_chirp, self._sample_rate, win_start, win_end)
            latency_samples = match.lag_samples - float(sched_offset)
            results[sink.sink_id] = ChirpMatchResult(
                lag_samples=latency_samples,
                lag_ms=(latency_samples / float(self._sample_rate)) * 1000.0,
                peak_corr=match.peak_corr,
                snr=match.snr,
            )
            if match.snr < min_snr:
                LOGGER.warning(
                    "low calibration SNR (%.2f < %.2f) for sink %s",
                    match.snr,
                    min_snr,
                    sink.sink_id,
                )
            else:
                new_latencies[sink.sink_id] = latency_samples
            LOGGER.info(
                "calibration sink=%s lag=%.2f ms (%.1f samples) snr=%.2f",
                sink.sink_id,
                results[sink.sink_id].lag_ms,
                latency_samples,
                match.snr,
            )

        target_ids = {sink.sink_id for sink in sinks}
        with self._lock:
            self._pending_cal_sinks.difference_update(target_ids)
            self._cal_latencies.update(new_latencies)
            merged_latencies = dict(self._cal_latencies)
            self._cal_seq += 1
            cal_id = self._cal_seq

        comps = compute_delay_compensations(merged_latencies)
        to_notify: list[tuple[SinkState, int]] = []
        with self._lock:
            for sink in self._sinks.values():
                if sink.sink_id not in comps:
                    continue
                comp = comps[sink.sink_id]
                if sink.sink_id in target_ids or comp != sink.delay_comp_samples:
                    sink.delay_comp_samples = comp
                    to_notify.append((sink, comp))

        for sink, comp in to_notify:
            self.send_delay_compensation(sink, comp, cal_id=cal_id)
        return results

    def _control_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                data, addr = self._ctrl_sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            self._handle_control_packet(data, addr)

    def _handle_control_packet(self, data: bytes, addr: tuple[str, int]) -> None:
        ptype = peek_packet_type(data)
        if ptype == PTYPE_CTRL_PONG:
            pong = decode_pong(data)
            rtt_ms = (time.perf_counter_ns() - pong.t1_pc_ns) / 1_000_000.0
            LOGGER.debug("pong from %s:%d rtt=%.2f ms", addr[0], addr[1], rtt_ms)
            return
        if ptype != PTYPE_CTRL_JSON:
            return
        msg = decode_control_json(data)
        cmd = str(msg.get("cmd", ""))
        if cmd == "hello":
            self._register_sink_hello(msg, addr)
        elif cmd == "telemetry":
            sink_id = str(msg.get("sink_id", addr[0]))
            with self._lock:
                sink = self._sinks.get(sink_id)
                if sink is not None:
                    sink.last_seen_ns = time.perf_counter_ns()
                    sink.last_telemetry = msg

    def _register_sink_hello(self, msg: dict[str, object], addr: tuple[str, int]) -> None:
        sink_id = str(msg.get("sink_id", addr[0]))
        raw_audio_port = msg.get("audio_port", self._audio_port)
        audio_port = int(raw_audio_port) if isinstance(raw_audio_port, (int, float, str)) else self._audio_port
        resend_target: tuple[SinkState, int, int] | None = None
        wake_cal = False
        with self._lock:
            existing = self._sinks.get(sink_id)
            if existing is None:
                # avoid duplicate packet fan-out when a static IP sink later sends hello with its real sink_id
                for key, candidate in list(self._sinks.items()):
                    if candidate.ip == addr[0] and candidate.audio_port == audio_port:
                        existing = self._sinks.pop(key)
                        existing.sink_id = sink_id
                        self._sinks[sink_id] = existing
                        break
            if existing is None:
                target_sink = SinkState(
                    sink_id=sink_id,
                    ip=addr[0],
                    audio_port=audio_port,
                    control_port=addr[1],
                )
                self._sinks[sink_id] = target_sink
                LOGGER.info("registered sink %s at %s:%d (ctrl=%d)", sink_id, addr[0], audio_port, addr[1])
            else:
                existing.ip = addr[0]
                existing.audio_port = audio_port
                existing.control_port = addr[1]
                existing.last_seen_ns = time.perf_counter_ns()
                target_sink = existing

            if self._cal_seq > 0:
                if target_sink.sink_id in self._cal_latencies:
                    snapshot = SinkState(
                        sink_id=target_sink.sink_id,
                        ip=target_sink.ip,
                        audio_port=target_sink.audio_port,
                        control_port=target_sink.control_port,
                        delay_comp_samples=target_sink.delay_comp_samples,
                    )
                    resend_target = (snapshot, target_sink.delay_comp_samples, self._cal_seq)
                elif self._cal_mic_device is not None:
                    self._pending_cal_sinks.add(target_sink.sink_id)
                    wake_cal = True

        if resend_target is not None:
            snap, delay_comp, cal_id = resend_target
            threading.Thread(
                target=self.send_delay_compensation,
                args=(snap, delay_comp),
                kwargs={"realign": True, "cal_id": cal_id},
                name=f"scaudio-resend-{snap.sink_id}",
                daemon=True,
            ).start()
        if wake_cal:
            self._cal_wakeup.set()

    def _log_sink_summary(self) -> None:
        for sink in self.list_sinks():
            tel = sink.last_telemetry
            if not tel:
                LOGGER.debug("sink=%s ip=%s awaiting telemetry", sink.sink_id, sink.ip)
                continue
            LOGGER.info(
                "sink=%s buf=%s/%s frames ppm=%s xruns=%s underruns=%s",
                sink.sink_id,
                tel.get("buffer_frames", "?"),
                tel.get("target_frames", "?"),
                tel.get("ppm", "?"),
                tel.get("xruns", "?"),
                tel.get("underruns", "?"),
            )
