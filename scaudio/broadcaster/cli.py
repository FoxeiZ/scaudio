from __future__ import annotations

import argparse
import logging

from scaudio.broadcaster.audio_capture import AudioCaptureSource, find_wasapi_device, list_wasapi_devices
from scaudio.broadcaster.broadcaster import BroadcasterEngine, SineToneSource
from scaudio.common.protocol import DEFAULT_AUDIO_PORT, DEFAULT_CONTROL_PORT, DEFAULT_PACKET_FRAMES


def configure_logging(verbose: bool) -> None:
    """Configure console logging with timestamp, level, and message."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_sinks(sink_args: list[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for idx, entry in enumerate(sink_args):
        if "=" in entry:
            sink_id, ip = entry.split("=", 1)
            parsed.append((sink_id.strip(), ip.strip()))
        else:
            parsed.append((f"sink-{idx + 1}", entry.strip()))
    return parsed


def _cmd_devices() -> int:
    devices = list_wasapi_devices()
    for dev in devices:
        kind = "LOOPBACK" if dev.is_loopback else ("IN" if dev.max_input_channels > 0 else "OUT")
        logging.getLogger("scaudio.cli").info(
            "[%2d] %-8s %s (in=%d out=%d rate=%d)",
            dev.index,
            kind,
            dev.name,
            dev.max_input_channels,
            dev.max_output_channels,
            dev.default_sample_rate,
        )
    return 0


def _run_stream(
    args: argparse.Namespace, engine: BroadcasterEngine, source: AudioCaptureSource | SineToneSource
) -> int:
    if args.calibrate:
        mic_dev = find_wasapi_device(args.mic, loopback=False, require_input=True)
        engine.enable_auto_calibration(mic_dev, cal_delay_s=float(args.cal_delay))

    try:
        engine.run_stream_loop(source, duration_s=args.duration)
    except KeyboardInterrupt:
        logging.getLogger("scaudio.cli").info("interrupted by user")
    finally:
        if isinstance(source, AudioCaptureSource):
            source.stop()
        engine.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="scaudio", description="Multi-sink Wi-Fi audio broadcaster")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list Windows WASAPI audio devices")

    for name in ("stream", "test-tone"):
        cmd = sub.add_parser(name, help="stream audio to Android sinks")
        cmd.add_argument("--sinks", nargs="*", default=[], help="sink IP or id=IP pairs")
        cmd.add_argument("--audio-port", type=int, default=DEFAULT_AUDIO_PORT)
        cmd.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
        cmd.add_argument("--duration", type=float, default=None, help="optional stream duration in seconds")
        cmd.add_argument("--calibrate", action="store_true", help="run Stage A chirp calibration after startup")
        cmd.add_argument("--cal-delay", type=float, default=1.5, help="seconds to wait before calibration")
        cmd.add_argument("--mic", default="USB Condenser", help="USB microphone name substring or index")
        cmd.add_argument(
            "--packet-frames",
            type=int,
            default=DEFAULT_PACKET_FRAMES,
            help="frames per UDP audio packet (default: 360 = 7.5 ms)",
        )
        if name == "stream":
            cmd.add_argument("--source", required=True, help="WASAPI source device substring or index")
            cmd.add_argument("--loopback", action="store_true", help="capture an output device in loopback mode")
        else:
            cmd.add_argument("--freq", type=float, default=440.0, help="test tone frequency in Hz")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(bool(args.verbose))

    if args.command == "devices":
        return _cmd_devices()

    packet_frames = max(60, min(360, int(args.packet_frames)))
    sinks = _parse_sinks(list(args.sinks))
    engine = BroadcasterEngine(
        initial_sinks=sinks,
        audio_port=int(args.audio_port),
        control_port=int(args.control_port),
        packet_frames=packet_frames,
    )
    if args.command == "test-tone":
        source = SineToneSource(freq_hz=float(args.freq), packet_frames=packet_frames)
        return _run_stream(args, engine, source)

    dev = find_wasapi_device(str(args.source), loopback=bool(args.loopback), require_input=True)
    cap_source = AudioCaptureSource(dev, packet_frames=packet_frames)
    cap_source.start()
    return _run_stream(args, engine, cap_source)


if __name__ == "__main__":
    raise SystemExit(main())
