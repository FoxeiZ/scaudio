"""Unit tests for scaudio.common.protocol binary framing."""

from __future__ import annotations

import pytest

from scaudio.common.protocol import (
    DEFAULT_CHANNELS,
    DEFAULT_PACKET_FRAMES,
    DEFAULT_SAMPLE_RATE,
    PTYPE_AUDIO_PCM,
    PTYPE_CTRL_JSON,
    PTYPE_CTRL_PING,
    PTYPE_CTRL_PONG,
    decode_audio_packet,
    decode_control_json,
    decode_ping,
    decode_pong,
    encode_audio_packet,
    encode_control_json,
    encode_ping,
    encode_pong,
    peek_packet_type,
)


def test_audio_packet_round_trip() -> None:
    """Verify PCM audio packet encode and decode preserve header and payload."""
    pcm = (bytes(range(256)) * 6)[: DEFAULT_PACKET_FRAMES * DEFAULT_CHANNELS * 2]
    raw = encode_audio_packet(
        channels=DEFAULT_CHANNELS,
        sample_rate=DEFAULT_SAMPLE_RATE,
        master_sample_idx=48_000,
        seq=123,
        frame_count=DEFAULT_PACKET_FRAMES,
        pcm_bytes=pcm,
    )
    assert len(raw) <= 1472
    assert peek_packet_type(raw) == PTYPE_AUDIO_PCM
    pkt = decode_audio_packet(raw)
    assert pkt.channels == DEFAULT_CHANNELS
    assert pkt.sample_rate == DEFAULT_SAMPLE_RATE
    assert pkt.master_sample_idx == 48_000
    assert pkt.seq == 123
    assert pkt.frame_count == DEFAULT_PACKET_FRAMES
    assert pkt.pcm_bytes == pcm


def test_audio_packet_length_validation() -> None:
    """Verify invalid PCM byte lengths raise ValueError."""
    with pytest.raises(ValueError, match="does not match expected"):
        encode_audio_packet(2, 48_000, 0, 1, 240, b"\x00" * 100)


def test_ping_pong_and_json_round_trip() -> None:
    """Verify ping, pong, and JSON control packets serialize cleanly."""
    ping_raw = encode_ping(1_234_567_890)
    assert peek_packet_type(ping_raw) == PTYPE_CTRL_PING
    assert decode_ping(ping_raw).t1_pc_ns == 1_234_567_890

    pong_raw = encode_pong(10, 20, 30)
    assert peek_packet_type(pong_raw) == PTYPE_CTRL_PONG
    pong = decode_pong(pong_raw)
    assert (pong.t1_pc_ns, pong.t2_rx_ns, pong.t3_rx_ns) == (10, 20, 30)

    ctrl_raw = encode_control_json({"cmd": "set_delay", "delay_samples": 1680})
    assert peek_packet_type(ctrl_raw) == PTYPE_CTRL_JSON
    assert decode_control_json(ctrl_raw) == {"cmd": "set_delay", "delay_samples": 1680}
