from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any, cast

MAGIC = b"SCAU"
PROTOCOL_VERSION = 1

DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_CHANNELS = 2
DEFAULT_PACKET_FRAMES = 360  # 7.5 ms per packet at 48 kHz (1440 B PCM + 26 B hdr = 1466 B, fits 1500 B MTU)
DEFAULT_AUDIO_PORT = 48_100
DEFAULT_CONTROL_PORT = 48_101

PTYPE_AUDIO_PCM = 1
PTYPE_CTRL_PING = 2
PTYPE_CTRL_PONG = 3
PTYPE_CTRL_JSON = 4

_BASE_HDR_STRUCT = struct.Struct("!4sBB")
_AUDIO_HDR_STRUCT = struct.Struct("!4sBBHIQIH")
_PING_STRUCT = struct.Struct("!4sBBQ")
_PONG_STRUCT = struct.Struct("!4sBBQQQ")


@dataclass(frozen=True, slots=True)
class AudioPacket:
    """Decoded timestamped PCM audio packet."""

    channels: int
    sample_rate: int
    master_sample_idx: int
    seq: int
    frame_count: int
    pcm_bytes: bytes


@dataclass(frozen=True, slots=True)
class PingPacket:
    """Clock-sync ping packet from broadcaster."""

    t1_pc_ns: int


@dataclass(frozen=True, slots=True)
class PongPacket:
    """Clock-sync pong packet from receiver."""

    t1_pc_ns: int
    t2_rx_ns: int
    t3_rx_ns: int


def encode_audio_packet(
    channels: int,
    sample_rate: int,
    master_sample_idx: int,
    seq: int,
    frame_count: int,
    pcm_bytes: bytes,
) -> bytes:
    """Serialize an int16 interleaved PCM audio packet."""
    expected_len = frame_count * channels * 2
    if len(pcm_bytes) != expected_len:
        msg = f"pcm_bytes length {len(pcm_bytes)} does not match expected {expected_len}"
        raise ValueError(msg)
    header = _AUDIO_HDR_STRUCT.pack(
        MAGIC,
        PROTOCOL_VERSION,
        PTYPE_AUDIO_PCM,
        channels,
        sample_rate,
        master_sample_idx,
        seq & 0xFFFFFFFF,
        frame_count,
    )
    return header + pcm_bytes


def decode_audio_packet(data: bytes) -> AudioPacket:
    """Deserialize an int16 interleaved PCM audio packet."""
    if len(data) < _AUDIO_HDR_STRUCT.size:
        msg = f"packet too short for audio header: {len(data)}"
        raise ValueError(msg)
    magic, version, ptype, channels, sample_rate, master_sample_idx, seq, frame_count = _AUDIO_HDR_STRUCT.unpack_from(
        data, 0
    )
    if magic != MAGIC or version != PROTOCOL_VERSION or ptype != PTYPE_AUDIO_PCM:
        msg = f"invalid audio packet header: magic={magic!r} version={version} ptype={ptype}"
        raise ValueError(msg)
    pcm_bytes = data[_AUDIO_HDR_STRUCT.size :]
    expected_len = frame_count * channels * 2
    if len(pcm_bytes) != expected_len:
        msg = f"truncated or oversized pcm payload: got {len(pcm_bytes)}, expected {expected_len}"
        raise ValueError(msg)
    return AudioPacket(
        channels=channels,
        sample_rate=sample_rate,
        master_sample_idx=master_sample_idx,
        seq=seq,
        frame_count=frame_count,
        pcm_bytes=pcm_bytes,
    )


def encode_ping(t1_pc_ns: int) -> bytes:
    """Serialize a clock-sync ping packet."""
    return _PING_STRUCT.pack(MAGIC, PROTOCOL_VERSION, PTYPE_CTRL_PING, t1_pc_ns)


def decode_ping(data: bytes) -> PingPacket:
    """Deserialize a clock-sync ping packet."""
    if len(data) != _PING_STRUCT.size:
        msg = f"invalid ping size: {len(data)}"
        raise ValueError(msg)
    magic, version, ptype, t1_pc_ns = _PING_STRUCT.unpack(data)
    if magic != MAGIC or version != PROTOCOL_VERSION or ptype != PTYPE_CTRL_PING:
        msg = "invalid ping header"
        raise ValueError(msg)
    return PingPacket(t1_pc_ns=t1_pc_ns)


def encode_pong(t1_pc_ns: int, t2_rx_ns: int, t3_rx_ns: int) -> bytes:
    """Serialize a clock-sync pong packet."""
    return _PONG_STRUCT.pack(MAGIC, PROTOCOL_VERSION, PTYPE_CTRL_PONG, t1_pc_ns, t2_rx_ns, t3_rx_ns)


def decode_pong(data: bytes) -> PongPacket:
    """Deserialize a clock-sync pong packet."""
    if len(data) != _PONG_STRUCT.size:
        msg = f"invalid pong size: {len(data)}"
        raise ValueError(msg)
    magic, version, ptype, t1_pc_ns, t2_rx_ns, t3_rx_ns = _PONG_STRUCT.unpack(data)
    if magic != MAGIC or version != PROTOCOL_VERSION or ptype != PTYPE_CTRL_PONG:
        msg = "invalid pong header"
        raise ValueError(msg)
    return PongPacket(t1_pc_ns=t1_pc_ns, t2_rx_ns=t2_rx_ns, t3_rx_ns=t3_rx_ns)


def encode_control_json(payload: dict[str, Any]) -> bytes:
    """Serialize a JSON control message."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return _BASE_HDR_STRUCT.pack(MAGIC, PROTOCOL_VERSION, PTYPE_CTRL_JSON) + body


def decode_control_json(data: bytes) -> dict[str, Any]:
    """Deserialize a JSON control message."""
    if len(data) < _BASE_HDR_STRUCT.size:
        msg = f"control packet too short: {len(data)}"
        raise ValueError(msg)
    magic, version, ptype = _BASE_HDR_STRUCT.unpack_from(data, 0)
    if magic != MAGIC or version != PROTOCOL_VERSION or ptype != PTYPE_CTRL_JSON:
        msg = "invalid control json header"
        raise ValueError(msg)
    decoded: Any = json.loads(data[_BASE_HDR_STRUCT.size :].decode("utf-8"))
    if not isinstance(decoded, dict):
        msg = "control payload must be a JSON object"
        raise ValueError(msg)
    return cast("dict[str, Any]", decoded)


def peek_packet_type(data: bytes) -> int | None:
    """Return packet type byte if header magic and version match."""
    if len(data) < _BASE_HDR_STRUCT.size:
        return None
    magic, version, ptype = _BASE_HDR_STRUCT.unpack_from(data, 0)
    if magic != MAGIC or version != PROTOCOL_VERSION:
        return None
    return int(ptype)
