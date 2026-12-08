"""Windows WASAPI audio capture and microphone recording helpers."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyaudiowpatch as pa
from scipy import signal

from scaudio.common.protocol import DEFAULT_CHANNELS, DEFAULT_PACKET_FRAMES, DEFAULT_SAMPLE_RATE

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

LOGGER = logging.getLogger("scaudio.capture")
_PA_WASAPI = cast("int", pa.paWASAPI)
_PA_FLOAT32 = cast("int", pa.paFloat32)
_PA_CONTINUE = cast("int", pa.paContinue)


def _resample_poly_f32(samples: NDArray[np.float32], up: int, down: int, *, axis: int = 0) -> NDArray[np.float32]:
    resample_fn = cast("Callable[..., NDArray[np.float64 | np.float32]]", signal.resample_poly)
    return resample_fn(samples, up, down, axis=axis).astype(np.float32)


@dataclass(frozen=True, slots=True)
class WasapiDeviceInfo:
    """Metadata describing a Windows WASAPI endpoint."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: int
    is_loopback: bool


def list_wasapi_devices() -> list[WasapiDeviceInfo]:
    """Return all available Windows WASAPI audio endpoints."""
    audio = pa.PyAudio()
    try:
        wasapi_info = cast("dict[str, Any]", audio.get_host_api_info_by_type(_PA_WASAPI))
        wasapi_idx = int(wasapi_info["index"])
        devices: list[WasapiDeviceInfo] = []
        for idx in range(cast("int", audio.get_device_count())):
            info = cast("dict[str, Any]", audio.get_device_info_by_index(idx))
            if int(info["hostApi"]) != wasapi_idx:
                continue
            devices.append(
                WasapiDeviceInfo(
                    index=idx,
                    name=str(info["name"]),
                    max_input_channels=int(info["maxInputChannels"]),
                    max_output_channels=int(info["maxOutputChannels"]),
                    default_sample_rate=round(float(info["defaultSampleRate"])),
                    is_loopback=bool(info.get("isLoopbackDevice", False)),
                )
            )
        return devices
    finally:
        audio.terminate()


def find_wasapi_device(query: str, *, loopback: bool | None = None, require_input: bool = True) -> WasapiDeviceInfo:
    """Locate a WASAPI endpoint by numeric index or case-insensitive substring."""
    devices = list_wasapi_devices()
    if query.isdigit():
        target_idx = int(query)
        for dev in devices:
            if dev.index == target_idx:
                return dev
        msg = f"WASAPI device index {target_idx} not found"
        raise ValueError(msg)

    needle = query.lower()
    matches: list[WasapiDeviceInfo] = []
    for dev in devices:
        if require_input and dev.max_input_channels <= 0:
            continue
        if loopback is not None and dev.is_loopback != loopback:
            continue
        if needle in dev.name.lower():
            matches.append(dev)

    if not matches:
        msg = f"no WASAPI device matched {query!r} (loopback={loopback})"
        raise ValueError(msg)
    return matches[0]


def convert_pcm_to_target(
    samples: NDArray[np.float32],
    src_rate: int,
    src_channels: int,
    target_rate: int = DEFAULT_SAMPLE_RATE,
    target_channels: int = DEFAULT_CHANNELS,
) -> NDArray[np.int16]:
    """Convert float32 interleaved PCM to target sample rate, channel count, and int16."""
    if samples.size == 0:
        return np.zeros(0, dtype=np.int16)

    frames = samples.reshape(-1, src_channels)
    if src_channels == 1 and target_channels == 2:
        frames = np.repeat(frames, 2, axis=1)
    elif src_channels > target_channels:
        frames = frames[:, :target_channels]
    elif src_channels < target_channels:
        pad = np.zeros((frames.shape[0], target_channels - src_channels), dtype=np.float32)
        frames = np.concatenate([frames, pad], axis=1)

    if src_rate != target_rate:
        factor = gcd(src_rate, target_rate)
        up = target_rate // factor
        down = src_rate // factor
        frames = _resample_poly_f32(frames, up, down, axis=0)

    clipped = np.clip(frames, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype(np.int16).reshape(-1)


class FramePacer:
    """High-resolution wall-clock ticker for fixed-frame 48 kHz packet emission."""

    def __init__(
        self,
        packet_frames: int = DEFAULT_PACKET_FRAMES,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self._sample_rate = sample_rate
        self._period_ns = round((packet_frames / float(sample_rate)) * 1_000_000_000.0)
        self._next_tick_ns = 0

    def reset(self) -> None:
        """Reset pacer phase."""
        self._next_tick_ns = 0

    def wait_next_tick(self, now_ns: int | None = None) -> int:
        """Sleep until the next frame boundary, returning skipped frames on >50 ms stalls."""
        cur_ns = time.perf_counter_ns() if now_ns is None else now_ns
        if self._next_tick_ns == 0:
            self._next_tick_ns = cur_ns
        sleep_ns = self._next_tick_ns - cur_ns
        skipped_frames = 0
        if sleep_ns > 500_000 and now_ns is None:
            time.sleep((sleep_ns - 200_000) / 1_000_000_000.0)
        elif -sleep_ns > 50_000_000:
            # advance master clock for stalled wall-clock time without flooding packets
            skipped_frames = max(0, round(((-sleep_ns) / 1_000_000_000.0) * self._sample_rate))
            self._next_tick_ns = cur_ns
        self._next_tick_ns += self._period_ns
        return skipped_frames


class AudioCaptureSource:
    """Non-stalling Windows WASAPI capture stream producing fixed-size 48 kHz stereo chunks."""

    def __init__(
        self,
        device: WasapiDeviceInfo,
        target_rate: int = DEFAULT_SAMPLE_RATE,
        target_channels: int = DEFAULT_CHANNELS,
        packet_frames: int = DEFAULT_PACKET_FRAMES,
    ) -> None:
        self._device = device
        self._target_rate = target_rate
        self._target_channels = target_channels
        self._packet_frames = packet_frames
        self._src_rate = device.default_sample_rate
        self._src_channels = max(1, min(device.max_input_channels, 2))
        self._audio: pa.PyAudio | None = None
        self._stream: Any = None
        self._queue: queue.Queue[NDArray[np.int16]] = queue.Queue(maxsize=12)
        self._pending = np.zeros(0, dtype=np.int16)
        self._lock = threading.Lock()
        self._pacer = FramePacer(packet_frames=packet_frames, sample_rate=target_rate)
        self._skipped_frames = 0

    def start(self) -> None:
        """Open and start the WASAPI capture stream."""
        self._audio = pa.PyAudio()
        frames_per_buffer = max(128, round(self._src_rate * (self._packet_frames / self._target_rate)))
        self._pacer.reset()
        self._skipped_frames = 0
        self._stream = self._audio.open(
            format=_PA_FLOAT32,
            channels=self._src_channels,
            rate=self._src_rate,
            input=True,
            input_device_index=self._device.index,
            frames_per_buffer=frames_per_buffer,
            stream_callback=self._on_audio,
        )
        self._stream.start_stream()
        LOGGER.info(
            "started WASAPI capture on [%d] %s (%d Hz, %d ch -> %d Hz, %d ch)",
            self._device.index,
            self._device.name,
            self._src_rate,
            self._src_channels,
            self._target_rate,
            self._target_channels,
        )

    def stop(self) -> None:
        """Stop and release the WASAPI capture stream."""
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None
        if self._audio is not None:
            try:
                self._audio.terminate()
            finally:
                self._audio = None
        LOGGER.info("stopped WASAPI capture on [%d] %s", self._device.index, self._device.name)

    def _on_audio(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict[str, float],
        status_flags: int,
    ) -> tuple[None, int]:
        if in_data:
            raw = np.frombuffer(in_data, dtype=np.float32)
            converted = convert_pcm_to_target(
                raw,
                src_rate=self._src_rate,
                src_channels=self._src_channels,
                target_rate=self._target_rate,
                target_channels=self._target_channels,
            )
            self._enqueue_converted(converted)
        return (None, _PA_CONTINUE)

    def _enqueue_converted(self, converted: NDArray[np.int16]) -> None:
        chunk_samples = self._packet_frames * self._target_channels
        with self._lock:
            combined = converted if self._pending.size == 0 else np.concatenate([self._pending, converted])
            offset = 0
            while offset + chunk_samples <= combined.size:
                piece = combined[offset : offset + chunk_samples]
                if self._queue.full():
                    with contextlib.suppress(queue.Empty):
                        self._queue.get_nowait()
                self._queue.put_nowait(piece)
                offset += chunk_samples
            self._pending = combined[offset:]

    def consume_skipped_frames(self) -> int:
        """Return and clear frames skipped due to a host wall-clock stall."""
        skipped = self._skipped_frames
        self._skipped_frames = 0
        return skipped

    def read_chunk(self, timeout_s: float = 0.015) -> NDArray[np.int16]:
        """Read the next fixed-size PCM chunk at exact 48 kHz cadence, padding idle gaps."""
        del timeout_s
        self._skipped_frames += self._pacer.wait_next_tick()
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            # wasapi loopback stops invoking callbacks when output is silent; emit 5 ms silence on schedule
            return np.zeros(self._packet_frames * self._target_channels, dtype=np.int16)


class MicRecorder:
    """Pre-primed Windows input recorder so calibration start aligns tightly with master_sample_idx."""

    def __init__(self, device: WasapiDeviceInfo, target_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self._device = device
        self._target_rate = target_rate
        self._src_rate = device.default_sample_rate
        self._src_channels = max(1, min(device.max_input_channels, 2))
        self._frames_per_buffer = 480
        self._audio: pa.PyAudio | None = None
        self._stream: Any = None

    def open_and_prime(self) -> None:
        """Open the mic stream and discard initial startup frames before calibration begins."""
        self._audio = pa.PyAudio()
        self._stream = self._audio.open(
            format=_PA_FLOAT32,
            channels=self._src_channels,
            rate=self._src_rate,
            input=True,
            input_device_index=self._device.index,
            frames_per_buffer=self._frames_per_buffer,
        )
        # discard first buffer to flush Windows WASAPI input startup delay
        self._stream.read(self._frames_per_buffer, exception_on_overflow=False)

    def record_mono(self, duration_s: float) -> NDArray[np.float32]:
        """Record mono float32 audio for duration_s and resample to target_rate if needed."""
        if self._stream is None:
            msg = "MicRecorder must be opened via open_and_prime() before recording"
            raise RuntimeError(msg)
        total_src_frames = round(duration_s * self._src_rate)
        LOGGER.info(
            "recording %.2fs calibration audio from [%d] %s (%d Hz, %d ch)",
            duration_s,
            self._device.index,
            self._device.name,
            self._src_rate,
            self._src_channels,
        )
        chunks: list[NDArray[np.float32]] = []
        captured = 0
        while captured < total_src_frames:
            to_read = min(self._frames_per_buffer, total_src_frames - captured)
            raw_bytes = self._stream.read(to_read, exception_on_overflow=False)
            arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(-1, self._src_channels)
            mono = arr.mean(axis=1).astype(np.float32) if self._src_channels > 1 else arr[:, 0].copy()
            chunks.append(mono)
            captured += to_read

        mono_all = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if self._src_rate != self._target_rate and mono_all.size > 0:
            factor = gcd(self._src_rate, self._target_rate)
            mono_all = _resample_poly_f32(mono_all, self._target_rate // factor, self._src_rate // factor)
        return mono_all

    def close(self) -> None:
        """Close the mic stream and terminate PyAudio."""
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None
        if self._audio is not None:
            try:
                self._audio.terminate()
            finally:
                self._audio = None


def record_mic_mono(
    device: WasapiDeviceInfo,
    duration_s: float,
    target_rate: int = DEFAULT_SAMPLE_RATE,
) -> NDArray[np.float32]:
    """Record mono float32 audio from a Windows input device for calibration."""
    rec = MicRecorder(device, target_rate=target_rate)
    rec.open_and_prime()
    try:
        return rec.record_mono(duration_s)
    finally:
        rec.close()
