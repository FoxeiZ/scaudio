<div align="center">

# scaudio

**Proof-of-concept multi-sink Windows-to-Android Wi-Fi audio broadcaster with Stage A acoustic calibration and Stage B hardware AAudio clock-drift sync**

[![Status](https://img.shields.io/badge/Status-POC-yellow)](README.md)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Host](https://img.shields.io/badge/Host-Windows%20WASAPI-0078D4?logo=windows&logoColor=white)](scaudio/broadcaster/audio_capture.py)
[![Receiver](https://img.shields.io/badge/Receiver-Termux%20AAudio%20(API%2026%2B)-3DDC84?logo=android&logoColor=white)](scaudio/receiver/aaudio_bridge.c)
[![Audio](https://img.shields.io/badge/PCM-48kHz%2016--bit%20Stereo-orange)](scaudio/common/protocol.py)

</div>

---

### About & Disclaimer

> [!WARNING]
> This repository is a **Proof of Concept (POC)** and a mix of **human slop and AI slop**. I use AI tools here for prototyping, bug hunting, code auditing, and refactoring.
>
> This project started as a way to replace manually juggling Windows Audio Repeater instances across multiple phones over Wi-Fi and explore real-time audio sync internals (Windows WASAPI loopback, FFT acoustic cross-correlation, and Termux + `clang` `ctypes` bindings against `/system/lib64/libaaudio.so`). Because it directly targets low-level audio buffers over wireless LAN, **device-specific AAudio burst sizes, Wi-Fi power-saving jitter, or mixer latency quirks can happen**. Use 5 GHz Wi-Fi where possible and test at modest speaker volume before cranking gain.

---

### Introduction

`scaudio` streams a single Windows audio endpoint (or synthetic test tone) simultaneously to multiple Android devices over UDP, keeping speakers phase-aligned across heterogeneous hardware without needing root or custom APKs:

1. **Stage A (Acoustic Calibration):** Time-slotted exponential log-chirps (`900–6500 Hz`) are sent individually to each sink, recorded on a host USB microphone, and cross-correlated via FFT (`scipy.signal.correlate` with parabolic sub-sample interpolation). The broadcaster computes `max_latency - sink_latency` and pushes per-sink sample delays over UDP control messages.
2. **Stage B (Digital Drift Lock):** Each Android sink loads a lightweight C bridge (`aaudio_bridge.so`) wrapping Android's AAudio API. A lock-free SPSC ring buffer and PI feedback servo (`kp=4.0`, `ki=0.6`, clamped to `+/-150 ppm`) regulate buffer depth against hardware DAC consumption using a Catmull-Rom 4-point cubic fractional resampler, preventing long-term clock drift without ongoing calibration tones.

---

### Features & Usage

<details>
<summary>Device Discovery (Windows WASAPI)</summary>

```powershell
# list all WASAPI input, output, and loopback endpoints
uv run scaudio devices
```

</details>

<details>
<summary>WASAPI Loopback & Input Streaming</summary>

```powershell
# stream an output device via WASAPI loopback to one or more sinks
uv run scaudio stream --source "Headset" --loopback --sinks phone1=<device-ip> phone2=<device-ip>

# capture directly from a virtual audio cable / input endpoint (without --loopback)
uv run scaudio stream --source "CABLE Output" --sinks phone1=<device-ip> phone2=<device-ip>
```

</details>

<details>
<summary>Multi-Sink Acoustic Calibration (Stage A)</summary>

```powershell
# run Stage A chirp calibration after startup using a host USB mic
uv run scaudio stream --source "Headset" --loopback --calibrate --mic "Microphone" --sinks phone1=<device-ip> phone2=<device-ip>

# wait longer before triggering chirps and enable verbose telemetry logs
uv run scaudio -v stream --source "Headset" --loopback --calibrate --cal-delay 2.5 --mic "Microphone" --sinks phone1=<device-ip> phone2=<device-ip>
```

</details>

<details>
<summary>Synthetic Test Tone</summary>

```powershell
# stream a 440 Hz sine wave (or custom frequency) without a WASAPI capture source
uv run scaudio test-tone --freq 440 --sinks phone1=<device-ip> phone2=<device-ip>

# verify calibrated multi-sink alignment with a test tone
uv run scaudio test-tone --freq 440 --calibrate --mic "Microphone" --sinks phone1=<device-ip> phone2=<device-ip>
```

</details>

<details>
<summary>Android Termux Receiver (`scaudio-rx`)</summary>

```sh
# run directly inside Termux from the deployed scaudio repo root
python -m scaudio.receiver.receiver --sink-id phone1

# optionally send an initial hello packet to register dynamically with the broadcaster
python -m scaudio.receiver.receiver --sink-id phone1 --broadcaster <pc-ip> --buffer-ms 35.0
```

Supported receiver options:
- `--sink-id`: Identifier shown in broadcaster logs and telemetry (default: `android-1`).
- `--broadcaster`: Optional host IP for automatic `hello` registration.
- `--audio-port` / `--control-port`: UDP ports (defaults: `48100` / `48101`).
- `--buffer-ms`: Minimum ring buffer target in ms (floored at `2.5 * frames_per_burst`).
- `--perf-mode`: AAudio performance mode (`low-latency`, `normal`, or `power-saving`; `normal`/`power-saving` lower HAL/CPU wakeups at slightly higher hardware latency that Stage A can compensate).
- `--duration`: Optional run duration in seconds.
- `--lib`: Path to compiled `aaudio_bridge.so`.

</details>

<details>
<summary>Wire Protocol & Architecture</summary>

| Component | Module | Details |
| :--- | :--- | :--- |
| **Protocol** | [scaudio/common/protocol.py](scaudio/common/protocol.py) | `SCAU` v1 UDP framing (`48000 Hz`, `2 ch`, `360` frames / `7.5 ms` PCM = `1466 B` total datagram, fits 1500 B MTU) |
| **Capture** | [scaudio/broadcaster/audio_capture.py](scaudio/broadcaster/audio_capture.py) | Wall-clock `5 ms` `FramePacer` (advances `master_sample_idx` across host stalls) and pre-primed `MicRecorder` |
| **Broadcaster** | [scaudio/broadcaster/broadcaster.py](scaudio/broadcaster/broadcaster.py) | Multi-sink UDP fan-out, firewall-punching `CTRL_PING`, Stage A chirp slot scheduler, static-sink `hello` deduplication |
| **Calibration** | [scaudio/broadcaster/calibration.py](scaudio/broadcaster/calibration.py) | Tapered log-chirp generator and FFT cross-correlation lag estimator |
| **Receiver** | [scaudio/receiver/receiver.py](scaudio/receiver/receiver.py) | `ctypes` AAudio wrapper, Stage B PI drift servo, discontinuity/stall auto-realign |
| **Native Bridge** | [scaudio/receiver/aaudio_bridge.c](scaudio/receiver/aaudio_bridge.c) | Lock-free SPSC float ring buffer, cubic Hermite resampler, atomic `flush_target_pos`, `EXCLUSIVE` -> `SHARED` fallback |

</details>

---

### Compatibility & Requirements

- **PC Broadcaster:** Windows (WASAPI loopback/capture via `pyaudiowpatch`), Python `3.12+` managed by [uv](https://docs.astral.sh/uv/), and a USB microphone on the host if using `--calibrate`.
- **Android Receivers:** Android 8.0+ (`API 26+` NDK target, `aarch64` / `armv7` / `x86_64`) running [Termux](https://termux.dev/) with `python` and `clang` linking the system `/system/lib64/libaaudio.so`.

> [!TIP]
> Associate all Android receivers on **5 GHz Wi-Fi** (avoiding 2.4 GHz congestion/Bluetooth coexistence) and disable battery/background throttling on Termux so UDP packet arrival jitter stays under a few milliseconds.

<details>
<summary>Platform & networking notes</summary>

- **Windows Firewall hole-punching:** The broadcaster sends outbound `CTRL_PING` datagrams from its bound control socket (`48101`), allowing Windows Stateful Firewall to pass sink `CTRL_PONG` and telemetry replies without manual admin firewall rules.
- **Termux `clang` build constraints:** Termux defaults to API level 24 and a read-only `/tmp`. [build_bridge.sh](scaudio/receiver/build_bridge.sh) sets `TMPDIR=/data/data/com.termux/files/usr/tmp` (when present) and compiles with `--target=<arch>-linux-android26`.
- **AAudio burst floor:** Some devices open shared streams with large mixer bursts (e.g., `960` frames = `20 ms`). The receiver enforces `max(base_buffer_frames, round(2.5 * frames_per_burst))` plus Stage A delay compensation to avoid callback starvation.

</details>

---

### Setup & Running

#### 1. Host (Windows via `uv`)

```powershell
# install runtime + dev dependencies and register `scaudio` scripts
uv sync

# inspect available WASAPI devices
uv run scaudio devices
```

#### 2. Android Receiver (Termux)

Install `python` and `clang` in Termux, copy `scaudio/` into Termux (for example `~/scaudio/scaudio/`), build the native AAudio bridge on-device, and launch `receiver`:

```sh
# in Termux inside ~/scaudio
pkg update && pkg install -y python clang

# compile aaudio_bridge.so against /system/lib64/libaaudio.so
sh scaudio/receiver/build_bridge.sh

# start receiving audio
python -m scaudio.receiver.receiver --sink-id phone1
```

#### 3. Stream & Calibrate

```powershell
uv run scaudio stream --source "Headset" --loopback --calibrate --mic "Microphone" --sinks phone1=<device-ip> phone2=<device-ip>
```

---

### Development & Verification

```powershell
# lint check (strict rules, zero auto-mutation)
uv run ruff check --no-fix .

# format check
uv run ruff format --check .

# strict static type checking
uv run pyright

# unit test suite (synthetic protocol, pacer, calibration, and clock-skew servo tests)
uv run pytest -v
```

---

### Credits

This project builds on the following open-source projects and platform APIs:

- [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch): Windows WASAPI loopback and input capture bindings.
- [NumPy](https://numpy.org/) & [SciPy](https://scipy.org/): Signal resampling, tapered chirp synthesis, and FFT cross-correlation.
- [Android AAudio](https://developer.android.com/ndk/guides/audio/aaudio/aaudio): Low-latency native C audio output and hardware frame-position queries.
