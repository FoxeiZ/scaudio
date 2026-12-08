# Project Guidelines: scaudio

This document defines the development standards, architectural boundaries, operational rules, and verification requirements for all agents working in `scaudio` (multi-sink Windows-to-Android Wi-Fi audio broadcaster with acoustic calibration and digital clock-drift synchronization).

---

## 1. Commenting Guidelines

* **No Emojis:** Do not use any emojis anywhere in generated code, docstrings, log messages, or documentation.
* **Minimal Comments:** Avoid unnecessary or redundant comments. Comments should only explain complex logic or non-obvious design choices.
* **Lowercase One-Line Comments:** One-line comments must start with a lowercase letter (e.g., `# compute fractional delay`, not `# Compute fractional delay`).
  * *Exception:* If the first word references a capitalized class, variable, or specific code element (e.g., `# AAudioStream callback`), you may start with that capital letter.

---

## 2. Code Structure & Coding Standards

### Python (`scaudio/broadcaster/`, `scaudio/receiver/`, `scaudio/common/`, `tests/`)
* **Single Responsibility:** Break down large functions into smaller, single-responsibility functions with shallow nesting and early returns.
* **Strict Typing:** All functions must have fully typed parameters and return types, adhering to Pyright in strict mode (`typeCheckingMode = "strict"` in `pyproject.toml`). Avoid untyped structures.
* **Imports:** Use absolute imports for internal modules (`ban-relative-imports = "all"` enforced by Ruff). Order: standard library -> third-party -> project modules.
* **Module-Level Annotations:** Decorators, base classes, and annotations evaluated at class-definition time require runtime imports rather than `TYPE_CHECKING`-only imports.
* **Linting & Formatting:** Follow `pyproject.toml` Ruff configuration (`line-length = 120`, 4-space indentation, NumPy docstring conventions for public APIs).
* **Logging:** Use Python's standard `logging` module (never `print()` for operational logs). Configure console formatting to include timestamp, log level, and message, with zero emojis:
  * `INFO`: Significant lifecycle events (stream start/stop, calibration completion, sink connect/disconnect).
  * `DEBUG`: Fine-grained telemetry (jitter buffer depth, PI loop ppm adjustment, packet sequence gaps).
  * `WARNING`: Non-critical recoverable issues (packet loss spikes, reconnects).
  * `ERROR`: Unexpected exceptions with `exc_info=True`.

### Native C (`scaudio/receiver/` `aaudio_bridge`)
* **Formatting:** Follow `.clang-format` (`WebKit` base, 4-space indent, no tabs, attached braces, right-aligned pointers `T *p`).
* **Error Handling:** Report errors explicitly via status codes or `errno`; keep audio callbacks lock-free, allocation-free, and deterministic.
* **Device Isolation:** Never pull proprietary or system libraries (such as `/system/lib64/libaaudio.so`) into the repository or commit them. Link against system libraries on-device in Termux (`clang -shared -fPIC ... -laaudio`).

---

## 3. Environment & Package Management (`uv`)

* **Always Use `uv`:** Always invoke Python tools and scripts on Windows via `uv` (`uv run ...`, `uv sync`, `uv add <pkg>`). Never invoke `python` directly.
* **Verification Is Not a Fix Step:** Never combine lint/format verification with auto-fix mutation. Verification MUST use `--no-fix` / `--check` and be judged strictly by exit code and reported diagnostic count:
  * Lint check: `uv run ruff check --no-fix .`
  * Format check: `uv run ruff format --check .`
  * Type check: `uv run pyright`
  * Unit tests: `uv run pytest`
* **Apply Fixes Separately:** Run `uv run ruff check --fix .` or `uv run ruff format .` only as an explicit, separate step before re-running verification.
* **Run Verification Commands Separately:** Do not chain independent verification commands (`ruff`, `pyright`, `pytest`) with `;` or `&&` where earlier outputs or exit codes are obscured. Observe and report each command's individual exit code and summary line.

---

## 4. Script & Operational Rules

* **Strict Prohibition on Script-Based File Reading or Editing:**
  * Do not use Python or custom scripts to read, open, inspect, search, or edit files.
  * Always use `read_file`, `edit_file`, `write_file`, and standard search tools (`rg` or PowerShell `Select-String`).
* **Restore Scratch Edits From Backup:** Never use `git checkout -- <file>` to revert a temporary test edit. Copy the file to `<file>.revert_tmp`, apply the scratch edit, restore from backup, and delete `<file>.revert_tmp`.
* **Never `git stash` for Baselines:** Measure baselines from tool output or temporary copies instead.
* **Prove New Tests Guard Fixes:** For bug-fix tests, verify the new test fails when the defect is present or temporarily reintroduced before counting it as coverage.

---

## 5. Evidence & Verification Standards (Anti-Hallucination)

* **Tool Calls Are the Only Evidence:** Claims about repository files, symbols, device state, or test results are valid only if observed directly in a tool call in the current session.
* **Never Trust Compacted Summaries as Fact:** After context compaction or resuming from checkpoint/notes files, re-read every file you intend to modify or cite before quoting or editing it.
* **Markdown Links Are Not Verification:** Writing a file link proves nothing; only an actual file read, search match, or existence check (`Test-Path`) counts.
* **Existence Proof Before Planning:** Before writing any plan, task list, or checklist naming a file, verify it exists (or explicitly mark it as planned/to-be-created).
* **Cite Exact Identifiers & Contracts From Source:** Symbol names, packet struct fields, CLI flags, config keys, and AAudio/WASAPI signatures must come directly from inspected files or headers—never from memory.
* **`[x]` Means Verified, Not Decided:** Mark checklist items complete only with an attached verification command and its verbatim output or exit code.
* **Distinguish Absent From Removed:** Before claiming code or a file was deleted versus never existed, check history with `git log -- <path>` and `git log -S <symbol> -- <path>`.
* **Surface Contradictions Instead of Resolving Silently:** If docs, plans, or guidelines conflict with the codebase, stop and report the conflict rather than silently picking one side.
* **Sanitize Sensitive Data:** Never commit or paste raw device serials, private Wi-Fi SSIDs/IPs, tokens, credentials, or pulled device binaries into repo docs, tests, or commit messages. Use synthetic fixtures and placeholders (e.g., `<adb-serial>`, `<device-ip>`) instead.

---

## 6. Inquiry vs. Implementation Guardrail (Diagnostic Mode)

* **No Unapproved Production Modifications:** When asked an exploratory question, explanation, or bug/audio-sync investigation, do not edit, write, or delete tracked project files unless explicitly instructed to implement changes.
* **Permitted Read-Only & Disposable Diagnostics:** Read-only code inspection, `adb shell` diagnostics, audio device enumeration, and disposable scratch probes outside tracked project files are permitted during investigation.
* **Explicit Hard Stop After Diagnostics:** After investigating, report diagnosed facts and root cause with verbatim source or log evidence, present 1 to 3 actionable options with explicit trade-offs, and stop calling tools to await user confirmation.

---

## 7. Architecture Overview (Target)

* **`scaudio/broadcaster/` (Host Broadcaster, Python via `uv`):**
  * Captures a Windows WASAPI loopback or input endpoint (e.g., Virtual Audio Cable) at 48 kHz PCM.
  * Streams timestamped UDP audio packets (`seq`, `master_sample_idx`, `pcm_payload`) to multiple Android sinks over Wi-Fi.
  * **Stage A (Acoustic Calibration):** Triggers each sink to play an orthogonal frequency chirp, captures via the host USB microphone, computes FFT cross-correlation (`scipy.signal.correlate`) to measure end-to-end speaker-to-mic latency per sink, and assigns per-sink delay compensation (`max_latency - sink_latency`).
* **`scaudio/receiver/` (Termux Python + C `aaudio_bridge.so`):**
  * Runs inside Termux (`com.termux`) on each Android sink device.
  * Compiles a lightweight `clang` C shared library wrapping `/system/lib64/libaaudio.so`, loaded in Python via `ctypes` for low-latency DAC output and hardware `AAudioStream_getFramesRead()` frame timestamps.
  * **Stage B (Digital Drift Lock):** Maintains a jitter buffer for Wi-Fi variance, runs a PI feedback loop comparing `master_sample_idx` against hardware DAC frames read, and performs subtle fractional resampling (`+/-100 ppm`) to eliminate long-term clock drift without continuous audible calibration tones.
* **`tests/`:**
  * Unit tests using synthetic audio buffers, simulated clock skew, and mock UDP/AAudio interfaces.

---

## 8. Documentation Workflow (`.docs/`)

`.docs/` is a **separate Git repository**, listed in `.gitignore`. It never enters application history, so manage it exclusively with `git -C .docs ...` (never parent-repo `git add`).

Load `.agents/skills/docs-workflow/SKILL.md` before creating, editing, moving, or committing files inside `.docs/` or recording a traceback/correction.
Load `.agents/skills/device-testing-verification/SKILL.md` before running on-device Termux/AAudio deployment or multi-device audio sync verification.
