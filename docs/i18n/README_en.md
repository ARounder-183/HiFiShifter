# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter is a graphical vocal editing and synthesis tool. It supports multi-track audio clip processing and uses various vocoders to achieve pitch correction and parameter adjustment for vocal, integrating splicing and tuning for Jinriki VOCALOID production.

**The project is still under active development. Full-chain testing has not been completed, so there may be many bugs or instability issues.**

![Preview](../preview.png)

## Features

- **Track editing**: a DAW-like multi-track timeline with clip cropping, stretching, slip editing, fades and crossfades, grouping, take management, silence detection, ripple editing, tempo mapping (BPM / time signature / scale), metronome, recording and more.
- **Parameter editing**: adjust parameter lines such as pitch, volume, dynamics, pan, formant, breath and tension per track group with a piano-roll style parameter editor; supports draw / line / vibrato tools, multi-range editing and vibrato preset management, and child tracks can stack `Cents offset` / `Degree offset` / `Formant offset` to build harmonies.
- **Three vocoder algorithms**: nsf-hifigan (PC-NSF-HiFiGAN), World and VsLib — see [Algorithms](#algorithms).
- **Interoperability**: import REAPER (`.rpp`) and VocalShifter (`.vshp` / `.vsp`) projects, with two-way read/write of the REAPER and VocalShifter clipboards; MIDI can be imported as pitch reference clips / MIDI clips / pitch parameters / tempo maps, MIDI clips can be edited directly in the built-in MIDI note editor and copied to other DAWs as a Standard MIDI File, and audio clips and pitch lines can be exported to MIDI.
- **Import & export**: import common audio / video formats (the audio track is extracted from videos automatically); export the project and stems as `wav` / `mp3` / `flac`.
- **VST3 ARA plug-in and CLAP plug-in**: besides the standalone app, the installer packages for all three platforms include VST3 and CLAP plug-ins. The VST3 plug-in opens the same editing interface directly inside REAPER through ARA: the host handles clip geometry, BPM and fade audio, HiFiShifter handles parameter curves, and edits are applied back to the host automatically. The CLAP plug-in is the insert-effect form of the same editor (no ARA binding with REAPER). See the [plug-in chapter](USERMANUAL_en.md#8-vst3-ara-plug-in-and-clap-plug-in-reaper) of the user manual for details.
- **Miscellaneous**: built-in file browser and quick search, notepad, auto backup, multi-language UI (简体中文 / 繁體中文 / English / 日本語 / 한국어), light and dark themes, inference device selection and benchmarking.
- **Agent MCP**: the standalone app can act as a local MCP server so an agent can inspect and edit the project, work with MIDI, audition offline and export under explicit permission; read-only by default, with an optional access token (off by default) and visible undo history. See the [quick start](#agent-mcp-local-agent-access).

## Installation

Download the package for your operating system and architecture from the [Releases](https://github.com/ARounder-183/HiFiShifter/releases) page:

- **Windows**: NSIS installer (`installer`) or portable zip archive (`portable`), available for x86_64 and arm64. The installer includes the standalone app, VST3/CLAP plug-ins, and the shared model library.
- **macOS**: one `macos-universal` unified `pkg` (Intel and Apple Silicon in a single file) that installs `/Applications/HiFiShifter.app`, the VST3/CLAP plug-ins and the shared model library. The wizard lets you leave out the plug-in formats you do not need; the app and the model library are always installed. `/Applications/Uninstall HiFiShifter.app` removes the app, the plug-ins, the model library and the caches in one step, and the same `-uninstaller.zip` is published with the download; it never touches your projects, audio files or settings. The package is unsigned, so the first install needs manual approval; if macOS reports the file as "damaged", follow the steps in the [user manual](USERMANUAL_en.md#1-installation).
- **Linux**: native packages for each distribution (x86_64 / arm64). On Debian/Ubuntu install the `.deb` files — `sudo apt install ./hifishifter*.deb`, or double-click them in your file manager to open the software centre; on Fedora/RHEL install the `.rpm` files — `sudo dnf install ./hifishifter*.rpm`. The download holds five packages: `hifishifter` (the app and its desktop entry), `hifishifter-models` (the shared model library), `hifishifter-vst3`, `hifishifter-clap` and `hifs` (the optional Headless CLI command line, installed as `hifs`); installing all five in one command is the normal path. The plug-ins land in `/usr/lib/vst3` and `/usr/lib/clap`, so your DAW finds them after a rescan. Remove them with `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap` (the model package follows with `apt autoremove`) or the matching `dnf remove`; settings, projects and the models you added yourself (`~/.local/share/HiFiShifter/models-user`) are never touched. For a distribution without a package, the `-portable.tar.xz` bundle installs into your home folder (`./install-user.sh`, no root, `--yes` for unattended; `~/.local/bin/hifishifter-uninstall` removes it), and the AppImage inside it also runs on its own. The native packages declare their dependencies; the AppImage and the portable bundle need `webkit2gtk-4.1` from the host (shipped by Arch/CachyOS, Ubuntu 24.04+, Fedora 39+, Debian 13+, …; Ubuntu 22.04 only has webkit2gtk-4.0 and is not supported).

**VST3 ARA plug-in and CLAP plug-in**: all three platforms include both forms. Use the VST3 plug-in as an embedded ARA interface inside REAPER (currently verified primarily against REAPER); the CLAP plug-in works as an ordinary insert effect there. See the [plug-in chapter](USERMANUAL_en.md#8-vst3-ara-plug-in-and-clap-plug-in-reaper) of the user manual for installation, runtime dependencies and usage limitations.

GPU acceleration: Windows uses DirectML (DirectX 12), macOS (Apple Silicon) uses CoreML + WebGPU, and Linux x86_64 uses WebGPU (Dawn/Vulkan); other platforms fall back to CPU. You can switch the device and run the benchmark in-app via `Options → Inference Device`.

## How it works

HiFiShifter uses an offline rendering approach similar to UTAU, processing, rendering, and caching each audio clip on the timeline before feeding it into the playback system, resulting in faster processing for short clips.

HiFiShifter provides a unified rendering interface to facilitate future algorithm additions.

## Recommended workflow

Our recommended workflow is:

1. Prepare short clip sources needed for vocal using other DAWs or slicing software.
2. Complete audio splicing and tuning in HiFiShifter.

If you already work in REAPER, you can also use the [VST3 ARA plug-in](USERMANUAL_en.md#8-vst3-ara-plug-in-and-clap-plug-in-reaper) to do the splicing and tuning inside the REAPER project directly, without importing the audio into the standalone app.

HiFiShifter also supports the following operations to facilitate migration from other software:

1. Directly open VocalShifter projects.
2. Directly open Reaper projects.
3. Parse VocalShifter clipboard content, allowing parameters from VocalShifter to be pasted into HiFiShifter's parameter area.
4. Parse Reaper clipboard content, allowing Reaper items to be pasted directly into HiFiShifter.

## UI and algorithms

### Layout

HiFiShifter is roughly divided into the track panel at the top and the parameter panel at the bottom: the track panel handles clip editing and arrangement, while the parameter panel handles parameter tuning. Each panel can be docked, floated and rearranged (`View → Window / Layout`).

Tracks support nesting: drag one track under another to form a track group (root track + child tracks). A track group shares a single algorithm and a single set of parameter lines, which apply to every audio clip in the group by position. Press the track's Compose button `C` before editing parameters.

### Algorithms

HiFiShifter currently supports three algorithms:

- **World**: a classic vocoder. Supports editing of the `Pitch`, `Volume`, `Dynamics` and `Pan` parameters.
- **PC-NSF-HiFiGAN** (displayed as `nsf-hifigan` in the in-app algorithm list): OpenVPI's open-source HiFi-GAN vocoder specialized for singing voices, and the default algorithm. Supports editing of the `Pitch`, `Formant Shift`, `Breath Gain`, `Tension`, `Volume`, `Dynamics` and `Pan` parameters. `Breath Gain` and `Tension` depend on the `Harmonic Separation` switch: when enabled, each audio clip is split into harmonic and noise parts (using the hnsep model), which **adds extra rendering cost** (the first pass performs a separation for every clip and can be slow); when disabled, no separation is performed at all — these two parameters are greyed out, their curves remain visible but cannot be edited, and they take no part in synthesis.
- **VsLib** (displayed as `vslib` in the in-app algorithm list): the algorithm library provided by the official VocalShifter. Supports editing of the `Pitch`, `Formant Shift`, `Breathiness`, `Volume`, `Dynamics`, `Pan` and `Synth Mode` parameters. **Available only on Windows x86_64**; because the official library's source-audio input accepts only a WAV file path, this implementation must first write the in-memory PCM to a temporary WAV and have vslib analyze it again; the mixed result is read directly into memory via `VslibGetMixData`. The library remains an offline, pre-rendered path and is not suitable for real-time streaming.

For detailed operations on the track and parameter panels (fade editing, snap settings, vibrato presets, export and recording, etc.), please read the [user manual](USERMANUAL_en.md).

## Keyboard shortcuts

> All shortcuts can be customized in-app under `Options → Keyboard Shortcuts...`; the table below lists the defaults. On macOS, `Ctrl` corresponds to `⌘` and `Alt` to `⌥`. The macOS Delete key is `⌫`; default Delete / Backspace shortcuts use `⌫` (`Fn+Delete` is forward delete).

| Action                                            | Shortcut / Mouse                                                                                                                                                                |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Play / Pause (does not return to the start point) | `Space`                                                                                                                                                                         |
| Play / Stop (returns to the start point)          | `Enter`                                                                                                                                                                         |
| Toggle metronome                                  | `K`                                                                                                                                                                             |
| Pan the view                                      | Middle mouse button drag                                                                                                                                                        |
| Scroll the timeline                               | Mouse wheel (free two-axis scrolling)                                                                                                                                           |
| Scroll horizontally / vertically                  | `Shift` / `Alt` + mouse wheel                                                                                                                                                   |
| Zoom track height                                 | `Ctrl` + mouse wheel                                                                                                                                                            |
| Undo / Redo                                       | `Ctrl + Z` / `Ctrl + Shift + Z` (or `Ctrl + Y`)                                                                                                                                 |
| Cut / Copy / Paste                                | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                                                                                            |
| Delete selected clips                             | `Delete`                                                                                                                                                                        |
| Split clip (at playhead)                          | `S`                                                                                                                                                                             |
| Group / Ungroup                                   | `G` / `U`                                                                                                                                                                       |
| Cycle takes                                       | `T` (`Shift + T` for the previous one)                                                                                                                                          |
| Marquee multi-select                              | Hold the right mouse button and drag on empty timeline                                                                                                                          |
| Copy-drag                                         | Hold `Ctrl` while dragging a clip                                                                                                                                               |
| Stretch clip / Slip editing                       | Hold `Alt` and drag the clip's edge / body                                                                                                                                      |
| Temporarily toggle snap                           | Hold `Shift` while dragging                                                                                                                                                     |
| New project / Open project                        | `Ctrl + N` / `Ctrl + Shift + O`                                                                                                                                                 |
| Import media / Export audio                       | `Ctrl + O` / `Ctrl + E`                                                                                                                                                         |
| Save / Save as                                    | `Ctrl + S` / `Ctrl + Shift + S`                                                                                                                                                 |
| New track / Record                                | `Ctrl + T` / `Ctrl + R`                                                                                                                                                         |
| Mode toggle (select ↔ draw-type tools)            | `Alt+1`                                                                                                                                                                         |
| Quick search                                      | `Ctrl + F`                                                                                                                                                                      |
| Shift the whole param line up / down              | `=` / `-` (`[` / `]` for the selected range), `Shift` for large steps, `Ctrl` for fine steps                                                                                    |
| Multi-range selection in the param editor         | Hold `Ctrl` and drag to add a range; click an existing range to remove it                                                                                                       |
| Open the MIDI note editor                         | Double-click a MIDI clip (or `Edit MIDI` in its context menu)                                                                                                                   |
| MIDI notes: draw / delete / select                | Left-drag empty space to draw; double-click a note or `Alt` + left-drag to delete; click to select, `Ctrl`-click to toggle, `Shift`-click for a range, right-drag for a marquee |
| MIDI notes: move / copy / ignore snap             | Left-drag a note to move; `Ctrl`-drag copies; `Shift`-drag ignores snap                                                                                                         |
| MIDI snap toggle                                  | The magnet button in the toolbar (left click toggles, right click picks the division); it is **independent** of the timeline snap                                               |
| Toggle auto-scroll                                | `F` (the same state as the auto-scroll button on the main toolbar)                                                                                                              |

For the complete list of shortcuts and modifier keys, see the [user manual](USERMANUAL_en.md#3-track-view) or the in-app shortcut settings.

## Agent MCP (local agent access)

The standalone HiFiShifter app can act as a local MCP server, letting MCP-capable agents inspect the project, edit tracks and MIDI, audition offline and export. It is read-only by default; you explicitly grant connection and write permissions.

1. Open **Options → Agent MCP** and turn on **Allow the Agent to connect**. The service listens only on loopback. The preferred port (default 39393; 0 = automatic), access token (off by default) and **Start MCP when HiFiShifter starts** live under **Advanced settings**.
2. Use the **Connect the Agent** section to fill the Agent's visual MCP form (name, command, arguments, URL, authentication), or click **Copy connection configuration** for the full JSON: with an access token the Streamable HTTP config includes an `Authorization: Bearer ...` header (otherwise only `url`). Clients that only support stdio can use **Copy local-command config** under Advanced settings (`HiFiShifter --mcp-stdio` for the App; `hfs-mcp-bridge --mcp-plugin` bundled with the plug-in; the bridge injects the token when enabled).
3. Read access is always on. Turn on **Allow the Agent to edit the project** to edit; **More permissions…** adds **Allow the Agent to control playback and selection**, **Allow the Agent to overwrite existing files** and **Allowed folders** for preview, export and `.mid` read/write directories.
4. Under Advanced settings click **Test local service**. The main status chip shows when an agent is connected, editing or rendering. Every agent change appears in undo history labelled “Agent: …”, and **Undo** reverts it. Turning off **Allow the Agent to connect** or quitting the app invalidates the connection; with access tokens enabled, re-enabling rotates the token, so copy the config again.
5. For the full tool list, permissions and safety boundaries, ask the agent to call `hfs_get_guide(topic="start")` or read the [MCP guide](../../docs/mcp.md) and [API reference](../../docs/mcp-api-reference.md). Installers also ship local copies and the `skills/hfs-use` scripts; after installation, use **Options → Agent MCP → Open MCP docs**.

## Development

This section is for developers; regular users can skip it.

### 1. Clone the Repository

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. Install Dependencies

#### Windows

Make sure the following tools are installed:

- **Node.js** (20+ recommended, CI uses 24) and npm
- **Rust toolchain** (see `rust-toolchain.toml`)
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake** (required to build the SoundTouch library)

ONNX Runtime (DirectML) is automatically downloaded by the ort crate at build time — no extra configuration needed.

Alternatively, run `scripts/setup/install_deps_windows.ps1`, which installs NSIS / CMake / LLVM via Chocolatey and installs tauri-cli (Chocolatey must already be installed).

Install frontend dependencies:

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

Make sure the following tools are installed:

- **Node.js** (20+ recommended, CI uses 24) and npm
- **Rust toolchain** (see `rust-toolchain.toml` — the project auto-selects the correct platform stable toolchain)
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake**, **pkg-config**, and system build tools
- **GTK3, WebKit2GTK, ALSA** and other Tauri runtime dev libraries (see install script below)

Run the one-click install script:

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

This script installs system dependencies, Node.js (if missing), appimagetool, and frontend npm dependencies.

Install frontend dependencies (if not using the script):

```bash
npm --prefix frontend ci
```

### 3. Third-party Sources

SoundTouch, WORLD and Signalsmith Stretch are all built from source at compile time. They are **auto-cloned** on first build — no manual steps required.

For offline builds, you can pre-clone them manually, for example SoundTouch:

```bash
cd backend/src-tauri/third_party/soundtouch-static
git clone --depth 1 --branch 2.3.3 https://codeberg.org/soundtouch/soundtouch.git soundtouch
# Verify against the pin: expect e83424d5928ab8513d2d082779c275765dee31b9
# (scripts/env/plugin-sdks.json, soundtouch section; if it differs, delete soundtouch/ and re-clone):
git -C soundtouch rev-parse HEAD
```

#### Model weights (fetched on demand)

Only the manifest `backend/src-tauri/resources/models/models.json` is committed. The weights
themselves ship as the release asset `models-<manifest version>.zip` (their size is whatever the
manifest's `bytes` fields say) — the version is a content hash, so a stale download fails the
per-file check immediately. The build scripts call the
fetch script for you; it is idempotent and only scans the directory when everything is present:

```bash
python scripts/setup/fetch-models.py                # fetch when missing
python scripts/setup/fetch-models.py --check        # check only
python scripts/setup/fetch-models.py --source DIR   # offline: copy from an existing folder
```

Set `HIFISHIFTER_MODELS_BASE_URL` to point at a mirror.

### 4. Development and Build

```bash
# Development mode (hot reload)
cd backend
cargo tauri dev

# Build Release
# Windows / macOS (default features: onnx + vslib)
cargo tauri build

# Linux AppImage (vslib is Windows-only; exclude the default feature)
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# Or use the helper script: bash scripts/build/build-linux-appimage.sh

# Windows: merged installer (app + VST3 + model library) and portable ZIP
.\build.bat

# VST3 only / app only / repack the installer
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

What goes into the AppImage is decided in one place, `scripts/build/linux-appimage.sh`, shared by CI and local builds: libraries that the host must provide (WebKitGTK, GStreamer, GL, Wayland) are pruned from the bundle, `ldd` then asserts the binary really resolves them from the host, and the repacked image is smoke-tested through the Headless CLI. Run one step on its own with `bash scripts/build/linux-appimage.sh package <tauri-release-dir>` (or `verify <AppDir>`).

Double-clicking `build.bat` runs a full build (merged installer + portable ZIP); switches are documented in `scripts/build/build.ps1`.

You can switch the frontend startup mode via the `TAURI_UI_MODE` environment variable:

- `dev`: development mode (default, uses the Vite dev server with hot reload)
- `build`: build mode (builds the frontend static assets first, then starts)

Linux/macOS (bash/zsh):

```bash
cd backend
TAURI_UI_MODE=build cargo tauri dev
```

Windows PowerShell:

```powershell
cd backend
$env:TAURI_UI_MODE='build'; cargo tauri dev
```

**Note:** The first compilation will take a long time. Please be patient.

### 5. GPU Acceleration

HiFiShifter automatically enables GPU-accelerated inference on supported platforms. You can choose between Auto / CPU / GPU from the **Inference Device** menu in the menu bar, and compare per-device latency using **Run Benchmark...**.

| Platform                    | GPU Technology               | Description                                                                          |
| --------------------------- | ---------------------------- | ------------------------------------------------------------------------------------ |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | Proven, stable GPU path; supports NVIDIA / AMD / Intel Arc                           |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML leverages the Apple Neural Engine; WebGPU as a supplementary GPU backend      |
| macOS x86_64 (Intel)        | —                            | CPU only (uses the ort-tract alternative backend)                                    |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn accesses the GPU through the Vulkan API; falls back to CPU if no GPU is present |
| Linux ARM64                 | —                            | CPU only (no prebuilt WebGPU ONNX Runtime binary for this target)                    |

> **Note**: WebGPU is not enabled on Windows. Its Dawn/D3D12 backend can cause native crashes on some GPU/driver combinations. DirectML is the mature, stable GPU path for Windows.

ONNX Runtime binaries are automatically downloaded by the ort crate at build time via the `download-binaries` feature — no manual setup needed. GPU providers (DirectML / WebGPU / CoreML) are enabled automatically at compile time for each target platform; no extra `--features` flags are required.

**WSL2 users**:

- WSL2 does not expose hardware Vulkan to the Linux guest. WebGPU/Dawn can only use Lavapipe (CPU software rendering), which is extremely slow. For GPU acceleration, use the Windows native build (DirectML) instead.
- Due to missing FUSE support, the Tauri bundler's linuxdeploy step may fail (error: `failed to run linuxdeploy`). This is a known WSL2 limitation and does not affect the actual AppImage output — the AppDir is correctly assembled at `target/release/bundle/appimage/`. You can set `APPIMAGE_EXTRACT_AND_RUN=1` and run `appimagetool` manually to package. This issue does not exist on real Linux machines or in CI.

## Logs and Troubleshooting

The app automatically writes its run log to the platform-standard log directory — no command-line flags required:

| OS      | Log directory                      |
| ------- | ---------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- Inside the app, use **Help → Open Log Folder** to jump straight to the logs, or **Help → Export Diagnostics** to generate a diagnostics package (system info + all logs + inference-device benchmark results) to attach to an issue.
- Logs rotate automatically by size: 8 MiB per file, with up to 3 historical copies kept (`hifishifter.1.log` ~ `hifishifter.3.log`).
    - Frequently repeating errors / warnings are throttled automatically: a given log site emits at most one message per 10-second window, and suppressed messages are summarized in a `[throttled]` line before the next one.
- Frontend and backend errors are written to the same log file, so a single file tells the whole story.

Advanced options:

- Launch flag `--log-file=<path>`: write the log to a specific path; `--log-file=-` disables file logging.
- **Help > Log verbosity** is a submenu with only four radio items (None / Low / Medium / High, default Low); the first-level menu shows one line with the current level. It is the primary control; `HIFISHIFTER_LOG_VERBOSITY` / `--log-verbosity` override it, and legacy `HIFISHIFTER_LOG` maps to the same four levels.
- Environment variable `HIFISHIFTER_LOG_DIR`: override the default log directory.
- Environment variable `HIFISHIFTER_GDK_BACKEND=x11|wayland`: overrides the `x11` default baked into the AppImage. On Wayland desktops with blurry scaling or IME trouble, try `wayland`.
- Environment variable `HIFISHIFTER_SAFE_GL=1`: for broken GPU drivers. Disables the WebKit compositor and forces software rendering (the window appears, drawing is slower).
- Two graphics diagnostics lines are always logged at startup: `[linux] session:` (GTK backend / `DISPLAY` / `WAYLAND_DISPLAY` / AppImage) and `[linux] egl:` (EGL vendor and version). Please attach them to graphics-related issues.
- Run `HiFiShifter --benchmark` in a terminal: run the inference-device benchmark and print JSON results.

### Data directories

Besides the logs, the user data lives here (the standalone app and the plug-in share the same directories):

| Purpose                                                       | Windows                                        | macOS                                                         | Linux                                                            |
| ------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------- |
| Settings                                                      | `%APPDATA%\HiFiShifter`                        | `~/Library/Application Support/HiFiShifter`                   | `$XDG_CONFIG_HOME/HiFiShifter` (default `~/.config/HiFiShifter`) |
| Caches (waveform / render)                                    | `%LOCALAPPDATA%\HiFiShifter\cache`             | `~/Library/Caches/HiFiShifter`                                | `$XDG_CACHE_HOME/HiFiShifter` (default `~/.cache/HiFiShifter`)   |
| Imported media of unsaved sessions                            | `%LOCALAPPDATA%\HiFiShifter\unsaved\<session>` | `~/Library/Application Support/HiFiShifter/unsaved/<session>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<session>`                   |
| Shared model library (Windows only, written by the installer) | `%PROGRAMDATA%\HiFiShifter\models\<version>`   | —                                                             | —                                                                |

- Imported media of a saved project lives in a `<project name>_media` folder next to the project file; copy the project together with that folder.
- When upgrading from an older version, the first launch moves the old `com.arounder.hifishifter` directories to the new locations. If both the old and the new directory exist, they are **not merged** (both are left untouched) and a note is written to the log.

## Documentation

- User manual: [简体中文](../../docs/i18n/USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

For scripts and automation:

- Headless CLI (`hifs`): [docs/headless-cli.md](../../docs/headless-cli.md)
- Headless CLI scripting guide: [docs/headless-scripting.md](../../docs/headless-scripting.md)
- Headless agent protocol: [docs/headless-agent-protocol.md](../../docs/headless-agent-protocol.md)

For developers:

- Extension API: [docs/extension-api.md](../../docs/extension-api.md)
- UI text style guide (i18n Style Guide): [docs/i18n/style-guide.md](../../docs/i18n/style-guide.md)
- Model weights (fetching and publishing): [docs/models.md](../../docs/models.md)

## Acknowledgements

This project uses code or model architectures from the following open-source libraries:

- [WORLD](https://github.com/mmorise/World) - High-quality speech analysis and synthesis system
- [SoundTouch](https://www.surina.net/soundtouch/) - Audio time stretching and pitch shifting library (LGPL)
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - High-quality audio time stretching library (MIT)
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - Voice analysis and synthesis library
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - Singing voice vocoder (OpenVPI)
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - High-fidelity GAN vocoder
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - Harmonic / noise separation model (used for Harmonic Separation)

## License

The project's own code is released under the [MIT License](../../LICENSE). License texts and
notices for the bundled third-party components ship in [`licenses/`](../../licenses/README.md):
SoundTouch (LGPL-2.1, dynamically linked, unmodified upstream), ARA SDK and others (Apache-2.0),
and the DiffSinger vocoder weights (CC BY-NC-SA 4.0, non-commercial only). The Third-Party Notices
in [LICENSE](../../LICENSE) list every component.
