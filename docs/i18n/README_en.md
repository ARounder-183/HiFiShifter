# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter is a graphical vocal editing and synthesis tool. It supports multi-track audio clip processing and uses various vocoders to achieve pitch correction and parameter adjustment for human voice, integrating splicing and tuning for Jinriki VOCALOID production.

**The project is still under active development. Full-chain testing has not been completed, so there may be many bugs or instability issues.**

![Preview](../preview.png)

HiFiShifter provides four usage surfaces sharing the same Rust offline kernel and frontend interface:

- **Standalone App**: multi-track timeline, parameter editor, built-in file browser, recording and MIDI editing, for offline splicing and tuning.
- **VST3 / ARA2 plug-in**: reads host audio through ARA2 in DAWs such as REAPER and syncs edits directly back to the host project; can also import / export REAPER Take pitch envelopes.
- **CLAP plug-in**: the insert-effect form of the same editor; when the host does not provide ARA, use the **Capture** button in the toolbar to record what the host is playing.
- **Headless CLI `hifs`**: scripted editing, batch processing and rendering of project files, also runnable as a local MCP service.

## Installation

Download the package for your operating system and architecture from the [Releases](https://github.com/ARounder-183/HiFiShifter/releases) page.

- **Windows**: NSIS installer (`installer`) or portable archive (`portable`), available for x86_64 and arm64. The installer installs the standalone App, VST3/CLAP plug-ins and the shared model library in one go.
- **macOS**: one `macos-universal` three-in-one `.pkg` (Intel and Apple Silicon) that installs `/Applications/HiFiShifter.app`, the VST3/CLAP plug-ins and the shared model library. In the installation wizard you can select only the plug-in formats you need; the App and the model library are required. Once installed, `/Applications/Uninstall HiFiShifter.app` removes the App, plug-ins, model library and caches in one step (the matching `-uninstaller.zip` is also published); it does not touch your projects, audio files or settings. The package is unsigned, so the first install requires manual approval; if macOS reports that the file is damaged, follow the steps in the [User Manual](USERMANUAL_en.md#1-installation).
- **Linux**: native packages by distribution (x86*64 / arm64). On Debian/Ubuntu use `.deb`: `sudo apt install ./hifishifter*.deb`, or double-click in your file manager to open the software centre; on Fedora/RHEL use `.rpm`: `sudo dnf install ./hifishifter*.rpm`. The download contains five packages — `hifishifter` (the app and desktop entry), `hifishifter-models` (the shared model library), `hifishifter-vst3`, `hifishifter-clap`, and `hifs` (the optional Headless CLI, command name `hifs`); install them all in one go. The plug-ins are installed into `/usr/lib/vst3` and `/usr/lib/clap`, so rescan plug-ins in your DAW afterwards. To uninstall, use `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap` (the model library is then removed by `apt autoremove`) or the corresponding `dnf remove`; settings, projects and your own models (`~/.local/share/HiFiShifter/models-user`) are not deleted. If your distribution has no native package, use the portable bundle `HiFiShifter*...\_linux-<架构>-portable.tar.xz`: after extracting, `./install-user.sh` installs everything for the current user (`~/.local`, `~/.vst3`, `~/.clap`; `--yes` for unattended), and `~/.local/bin/hifishifter-uninstall` uninstalls it; the AppImage inside the bundle can also be run directly. Native packages declare their dependencies; the AppImage and portable bundle require `webkit2gtk-4.1` from the host (already provided by Arch/CachyOS, Ubuntu 24.04+, Fedora 39+, Debian 13+, etc.; Ubuntu 22.04 only has `webkit2gtk-4.0` and is not supported).

**VST3 / ARA2 and CLAP plug-ins**: the installers on all three platforms include both VST3 and CLAP plug-ins. In REAPER, use the VST3 plug-in as an embedded ARA2 editing interface (currently verified primarily against REAPER); the CLAP plug-in is the insert-effect form of the same editor and works through Capture mode in REAPER. See the plug-in chapter of the [User Manual](USERMANUAL_en.md#9-vst3clap-plug-ins-for-daw-hosts) for installation, runtime dependencies and known limitations.

GPU acceleration: Windows uses DirectML (DirectX 12), macOS (Apple Silicon) uses CoreML + WebGPU, Linux x86_64 uses WebGPU (Dawn/Vulkan), and other platforms fall back to CPU. You can switch the inference device and run a benchmark in-app via `Options → Inference Device`.

## How It Works

HiFiShifter uses an offline rendering approach similar to UTAU, processing, rendering and caching each audio clip on the timeline before feeding it into the playback system, so short clips are processed more quickly.

HiFiShifter provides a unified rendering interface to make it easier to add more algorithms in the future.

## Recommended Workflow

Our recommended workflow is:

1. Prepare the short clip sources needed for Jinriki VOCALOID using another DAW or slicing software.
2. Complete audio splicing and tuning in HiFiShifter.

If you already work in REAPER, you can also use the [VST3 / ARA2 plug-in](USERMANUAL_en.md#9-vst3clap-plug-ins-for-daw-hosts) to do the splicing and tuning directly inside your REAPER project, without importing the audio into the standalone App.

Of course, HiFiShifter also supports the following operations to ease migration from other software:

1. Open VocalShifter projects directly.
2. Open Reaper projects directly.
3. Parse VocalShifter clipboard content, so parameters from VocalShifter can be pasted into HiFiShifter's parameter area.
4. Parse Reaper clipboard content, so Reaper items can be pasted directly into HiFiShifter.

## Features

### Layout

HiFiShifter can be roughly divided into two functional areas: the track panel at the top and the parameter panel at the bottom. The track panel handles audio clip processing, while the parameter panel handles parameter tuning. Each panel can be docked, floated and rearranged (`View → Window / Layout`).

### Track Panel

HiFiShifter provides a largely complete track panel and audio clip feature set. Its operation is similar to most modern DAWs.

#### Audio Import

HiFiShifter supports three ways to import audio:

1. Drag audio from your system file manager directly onto a track.
2. Click the folder icon in the toolbar to open the built-in file browser and drag audio onto a track.
3. Press `Ctrl + F` to open quick search, then choose audio to import onto a track (the quick search folder follows the current folder of the built-in file browser).

#### Audio Editing

- **Snap to grid**: clip moves / trimming snap to the grid by default; hold `Shift` to temporarily disable snapping.
- **Trim / Stretch range**: drag the left or right edge of a clip to trim or extend it.
- **Stretch (Time Stretch)**: hold `Alt` + left mouse button and drag the left or right edge of a clip to time-stretch the audio.
- **Internal offset (Slip-Edit)**: hold `Alt` + left mouse button and drag the body of a clip to slide its internal contents left or right.
- **Fades**: drag the top-left / top-right corner of a clip to adjust fade-in / fade-out length; crossfades and fade curvature editing are also supported.
- **Gain (dB)**: drag the knob at the top-left of a clip (up / down) to adjust gain; the current dB is shown at the top-right of the clip.
- **Clip Mute (`M`)**: the `M` button at the top-left of a clip mutes that clip; muted clips turn grey overall.
- **Marquee multi-select**: hold the right mouse button and drag on empty timeline space to select multiple clips.
- **Copy-drag**: hold `Ctrl` while dragging a clip to create a copy at the target position, leaving the original clip in place (the copy is created on mouse release).
- **Glue**: right-click a clip to open the context menu and choose **Glue** (requires the same track and at least 2 clips).
- **Split**: with a clip selected, press `S` to split it at the playhead.
- **Copy / paste**: with clips selected, press `Ctrl + C` to copy them to the in-app clipboard. `Ctrl + V` aligns the leftmost start of the selected clips with the playhead while keeping the relative spacing of the other clips.
- **Other**: Take management, grouping, Silence Detection, ripple editing, tempo mapping (BPM / time signature / scale), metronome and recording.

Tracks support nesting: drag one track under another to make it a child track, forming a track group. Track groups are especially useful during parameter tuning below.

### Parameter Panel

HiFiShifter's parameter panel provides VocalShifter-like controls for adjusting parameters.

Note that each track has a special `C` button: only when this button is enabled can audio on that track be processed by parameter tuning.

During tuning, HiFiShifter works per track group, determined by the root track's `C` switch; a track group shares one algorithm and one set of parameter lines. Parameter lines apply to every audio clip in the group according to position.

Each algorithm in HiFiShifter offers different adjustable parameters, with `Pitch` being common to all.

On first open, HiFiShifter needs some time to analyze the pitch of clips. Once analysis finishes, the solid line in the panel shows the track group's current overall pitch, the dashed line shows its original overall pitch, and the coloured lines show each clip's own original pitch.

Other panels are similar to the pitch panel, except that they do not display each clip's own original pitch.

The small eye icon next to a panel controls its visibility when the panel is not selected.

The parameter editor supports draw / line / vibrato tools, multi-range editing and vibrato preset management; child tracks can stack `Cents offset` / `Degree offset` / `Formant offset` to build harmonies. MIDI can be imported as pitch reference clips / MIDI clips / pitch parameters / tempo maps, MIDI clips can be edited directly in the built-in MIDI note editor, and pitch lines can be exported as MIDI.

### Algorithms

HiFiShifter currently supports three algorithms for processing.

#### World Algorithm

A long-established vocoder. Supports editing of the `Pitch`, `Volume`, `Dynamics` and `Pan` parameters.

#### PC-NSF-HiFiGAN

OpenVPI's open-source HiFi-GAN vocoder specialized for singing voice (displayed as `nsf-hifigan` in the in-app algorithm list), and the default algorithm. Supports editing of the `Pitch`, `Formant Shift`, `Breath Gain`, `Tension`, `Growl`, `Volume`, `Dynamics` and `Pan` parameters.

Note that editing `Breath Gain`, `Tension` and `Growl` requires enabling the `Harmonic Separation` switch, which uses the hnsep model to split each audio clip into harmonic and noise components, **adding extra rendering cost** (the first pass performs a separation for every clip and can be slow); when disabled, these parameters are greyed out — their curves remain visible but cannot be edited, and they take no part in synthesis.

#### Vslib

The algorithm library provided by VocalShifter (displayed as `vslib` in the in-app algorithm list). Supports editing of the `Pitch`, `Formant Shift`, `Breathiness`, `Volume`, `Dynamics`, `Pan` and `Synth Mode` parameters.

**Available only on Windows x86_64**; because the official library's DLL supports only file I/O, compared with VocalShifter itself the in-memory PCM must first be written to a temporary WAV for vslib to analyze again, so processing takes longer. It remains an offline / pre-rendered path and is not suitable for real-time streaming.

For detailed operations on the track panel and parameter panel (fade editing, snap settings, vibrato presets, export and recording, etc.), please read the [User Manual](USERMANUAL_en.md).

### Interoperability, Export and Other Features

HiFiShifter can import REAPER (`.rpp`) and VocalShifter (`.vshp` / `.vsp`) projects, read and write the REAPER and VocalShifter clipboards in both directions; import common audio / video formats (audio tracks are extracted automatically from videos), and export projects and stems as `wav` / `mp3` / `flac` (with sample rate, bit depth, VBR / CBR, ID3 tags, dither and placeholder paths).

It also provides a built-in file browser and quick search, notebook and operation history, auto backup, a multi-language UI (简体中文 / 繁體中文 / English / 日本語 / 한국어), light and dark themes, inference device selection and benchmarking, and log export of diagnostics (see [Logs and Troubleshooting](#logs-and-troubleshooting)).

## Keyboard Shortcuts Quick Reference

> All shortcuts can be customized in-app under `Options → Keyboard Shortcuts...`; the table below lists the defaults. On macOS, `Ctrl` corresponds to `⌘` and `Alt` to `⌥`. The macOS Delete key is `⌫`; default Delete / Backspace shortcuts use `⌫` (`Fn+Delete` is forward delete).

| Action                                            | Shortcut / Mouse                                                                                                                                                                |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Play / Pause (does not return to the start point) | `Space`                                                                                                                                                                         |
| Play / Stop (returns to the start point)          | `Enter`                                                                                                                                                                         |
| Toggle metronome                                  | `K`                                                                                                                                                                             |
| Pan the view (timeline)                           | Middle mouse button drag                                                                                                                                                        |
| Scroll the timeline                               | Mouse wheel (free two-axis scrolling)                                                                                                                                           |
| Scroll horizontally / vertically                  | `Shift` / `Alt` + mouse wheel                                                                                                                                                   |
| Vertical zoom (track height / parameter axis)     | `Ctrl` + mouse wheel                                                                                                                                                            |
| Undo / Redo                                       | `Ctrl + Z` / `Ctrl + Shift + Z` (or `Ctrl + Y`)                                                                                                                                 |
| Cut / Copy / Paste                                | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                                                                                            |
| Delete selected clips                             | `Delete`                                                                                                                                                                        |
| Split clip (at playhead)                          | `S`                                                                                                                                                                             |
| Group / Ungroup                                   | `G` / `U`                                                                                                                                                                       |
| Cycle Take                                        | `T` (`Shift + T` for the previous one)                                                                                                                                          |
| Marquee multi-select                              | Hold the right mouse button and drag on empty timeline                                                                                                                          |
| Copy-drag                                         | Hold `Ctrl` while dragging a clip                                                                                                                                               |
| Stretch / Slip Edit                               | Hold `Alt` and drag a clip edge / body                                                                                                                                          |
| Temporarily toggle snap                           | Hold `Shift` while dragging                                                                                                                                                     |
| New project / Open project                        | `Ctrl + N` / `Ctrl + Shift + O`                                                                                                                                                 |
| Import media file / Export audio                  | `Ctrl + O` / `Ctrl + E`                                                                                                                                                         |
| Save / Save as                                    | `Ctrl + S` / `Ctrl + Shift + S`                                                                                                                                                 |
| New track / Record                                | `Ctrl + T` / `Ctrl + R`                                                                                                                                                         |
| Mode Toggle (select / draw)                       | `Tab`                                                                                                                                                                           |
| Quick search                                      | `Ctrl + F`                                                                                                                                                                      |
| Shift the whole param line up / down              | `=` / `-` (`[` / `]` for the selected range), `Shift` for large steps, `Ctrl` for fine steps                                                                                    |
| Multi-range selection in the param editor         | Hold `Ctrl` and drag to add a range; click an existing range to remove it                                                                                                       |
| Open the MIDI note editor                         | Double-click a MIDI clip (or choose **Edit MIDI...** in the right-click menu)                                                                                                   |
| MIDI notes: draw / delete / select                | Left-drag empty space to draw; double-click a note or `Alt` + left-drag to delete; click to select, `Ctrl`-click to toggle, `Shift`-click for a range, right-drag for a marquee |
| MIDI notes: move / copy / ignore snap             | Left-drag a note to move; `Ctrl`-drag to copy; `Shift`-drag to ignore snap                                                                                                      |
| MIDI snap toggle                                  | The magnet button in the toolbar (left click toggles, right click picks the division); it is **independent** of timeline snap                                                   |
| Toggle auto-scroll                                | `F` (the same state as the auto-scroll button on the main toolbar)                                                                                                              |

For the complete list of shortcuts and modifiers, see the [User Manual](USERMANUAL_en.md#3-track-view) or the in-app keyboard shortcuts settings.

## Agent MCP and Headless CLI

### Agent MCP (Local Agent Access)

The standalone HiFiShifter App can act as a local MCP service, letting MCP-capable Agents inspect the project, edit tracks and MIDI, audition offline and export. It is read-only by default; connection and write permissions are both enabled explicitly by you. The access token is off by default and can be enabled in settings. Plug-ins also provide a process-level MCP Hub for controlled edits to the current ARA document or Capture session, with permissions granted per target and no shared token or permissions with the App.

1. Open **Options → Agent MCP** and enable **Allow the Agent to connect**. The service listens only on the local loopback address. The preferred port (default 39393; set to 0 for automatic selection), access token (off by default) and **Start MCP when HiFiShifter starts** are under **Advanced settings** once expanded.
2. In the **Connect the Agent** section, fill in the Agent's visual MCP form: name, command and arguments (Local command), or URL and authentication (Via URL); click **Copy** next to a field to paste it directly. You can also click **Copy connection configuration** to copy the full JSON (including the `Authorization: Bearer ...` header when an access token is enabled, or only `url` when it is off). Clients that support only stdio can click **Copy local-command config** under Advanced settings (the App uses `HiFiShifter --mcp-stdio`; the plug-in uses the bundled `hfs-mcp-bridge --mcp-plugin`, automatically attaching the token when enabled).
3. Read-only by default. Enable **Allow the Agent to edit the project** to allow edits; under **More permissions...** you can additionally enable **Allow the Agent to control playback and selection** and **Allow the Agent to overwrite existing files**, and use **Allowed folders** to authorize directories for preview, export and `.mid` file reading and writing.
4. Under Advanced settings click **Test local service**. The status bar on the main window shows when an Agent is connected, editing or rendering; every Agent change appears in undo history labelled `Agent: ...` and can be reverted with **Undo**. Turning off **Allow the Agent to connect** or quitting the App invalidates the connection immediately; when an access token is enabled, re-enabling generates a new token, so copy the configuration again.
5. To learn about the full tool set, permissions and security boundaries, ask the Agent to call `hfs_get_guide(topic="start")`, or read the [MCP Guide](../mcp.md) and [API Reference](../mcp-api-reference.md). The installers also ship local copies and the `skills/hfs-use` scripts; after installation, click **Open MCP docs** under **Options → Agent MCP**.

### Headless CLI (`hifs`)

The installers optionally install `hifs`, which brings the same offline kernel, MCP tool contract and edit planner into a windowless process for scripted editing, batch processing and rendering:

- `hifs flow` / `hifs batch`: run a built-in or custom parameterized flow over one or more audio files, or execute tool steps from a manifest in batch.
- `hifs project new` / `hifs query` / `hifs edit`: create a project, query the timeline, apply project edit operations.
- `hifs render` / `hifs preview`: export a mixed audio file or render an audition fragment.
- `hifs mcp`: serve the shared MCP service over stdio or local HTTP (`surface: "headless"`).
- `hifs describe` / `hifs guide` / `hifs capabilities` / `hifs completions`: inspect the machine-readable capability list and embedded guide, or generate shell completion scripts.

See the [Headless CLI Manual](../headless-cli.md) and [Scripting Guide](../headless-scripting.md) for common flows and the machine-readable JSON envelope; see the [Headless Agent Protocol](../headless-agent-protocol.md) for the general Agent-facing operation protocol.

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
- **CMake** (used to build the SoundTouch library)

ONNX Runtime (DirectML) is downloaded automatically by the ort crate at build time — no extra configuration needed.

Alternatively, run `scripts/setup/install_deps_windows.ps1` to install NSIS / CMake / LLVM via Chocolatey and install tauri-cli (requires Chocolatey to be installed already).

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
- **Rust toolchain** (see `rust-toolchain.toml`; the project uses the toolchain version pinned in `rust-toolchain.toml`)
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake**, **pkg-config** and system build tools
- **GTK3, WebKit2GTK, ALSA** and other Tauri runtime development libraries (see the install script for details)

Run the one-click install script:

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

The script automatically installs system dependencies, Node.js (if missing), appimagetool and frontend npm dependencies.

Install frontend dependencies (if not using the script):

```bash
npm --prefix frontend ci
```

### 3. Third-party Sources

Third-party sources come in two categories:

- **Vendored**: the WORLD vocoder, Signalsmith Stretch (including signalsmith-linear) and the vslib import library are all in `backend/src-tauri/third_party/` and available as soon as you clone the repository; building requires no network access for them.
- **Fetched at build time**: SoundTouch (Codeberg) is shallow-cloned automatically on the first build; the ARA and VST3 SDKs (GitHub, licensed differently from this repository's MIT license, **not vendored**) are pinned to specific revisions by `scripts/env/plugin-sdks.json` and downloaded to `third_party/sdk/` (which is gitignored). Run the following once before the first VST3 plug-in build:

```powershell
.\scripts\setup\prepare-plugin-sdks.ps1
```

The script shallow-clones by revision and performs triple verification of repository + commit + tree; repeated runs are idempotent. The single source of truth for cache and mirror paths is `scripts/env/sdk-env.ps1` (which also defines the `ARA_SDK_DIR` / `ARA_VST3_SDK_DIR` environment variables required for building); both build scripts and CI read from it instead of hardcoding their own paths.

#### Building Without Network Access / When GitHub Is Unreachable

Fetching sources does not require live access to GitHub: as long as the sources are already local (in a cache or mirror), the fetch step never touches the network. For this purpose, a **local SDK mirror** is provided — a source cache you can copy as a whole (containing `ARA_SDK`, `vst3sdk` and `soundtouch`):

```powershell
# 1) Export a mirror on a machine with internet access (defaults to third_party/sdk-mirror, gitignored)
.\scripts\setup\export-sdk-mirror.ps1
#    Or write directly to a USB drive / network share: -MirrorDirectory E:\hfs-sdk-mirror

# 2) Point the offline machine at the mirror and build (HIFISHIFTER_OFFLINE=1 forbids all network fetches)
$env:HIFISHIFTER_SDK_MIRROR = 'E:\hfs-sdk-mirror'
$env:HIFISHIFTER_OFFLINE = '1'
.\build.bat
```

`HIFISHIFTER_OFFLINE=1` applies to SDK fetching, automatic SoundTouch cloning and `cargo` (via the local registry cache). Therefore an offline build also needs the Cargo dependency cache left by one online build and installed `frontend/node_modules`. When a cache or mirror does not match the pin, fetching fails fast and reports which command to run instead of letting git reach out to the network.

#### Model Weights (Fetched on Demand)

Only the manifest `backend/src-tauri/resources/models/models.json` is committed; the weights themselves are distributed as the release asset `models-<清单版本>.zip` (size is governed by the `bytes` field in the manifest; the version is a content hash, so fetching the wrong version fails the per-file verification immediately). The build scripts call the fetch script automatically — it is idempotent and only scans the directory when everything is already present:

```bash
python scripts/setup/fetch-models.py                # fetch when missing
python scripts/setup/fetch-models.py --check        # check only
python scripts/setup/fetch-models.py --source DIR   # offline: copy from an existing model folder
python scripts/setup/fetch-models.py --fetch-game    # GAME note chunk weights (optional)
```

`HIFISHIFTER_MODELS_BASE_URL` can point to a mirror site. You can also place custom weights in `models-user` under the local data directory to override the corresponding files without editing the manifest or repackaging.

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

# Linux native packages (deb + rpm) + portable bundle:
# HIFISHIFTER_EXTERNAL_MODELS=1 bash scripts/build/linux-appimage.sh package backend/target/release
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --appimage backend/target/release/bundle/appimage/HiFiShifter_*.AppImage
# Output is dist/HiFiShifter_v<版本>_<平台>-packages/: four debs, four rpms, AppImage, portable tar.xz and SHA256SUMS;
# package definitions live in scripts/release/linux-packages/, portable installer in scripts/release/linux-portable/.

# macOS three-in-one (.app + VST3/CLAP + shared model library):
# cargo tauri build --bundles app -- --locked --no-default-features --features onnx
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --app-bundle backend/target/release/bundle/macos/HiFiShifter.app
# Two outputs: -unified.pkg (installer wizard with component selection) and -uninstaller.zip (Uninstall HiFiShifter.app);
# the installer wizard text and .lproj pages are generated by scripts/release/build-macos-pkg.mjs from frontend/src/i18n.

# Windows: merged installer (App + VST3 + model library) + portable ZIP, all outputs in dist\
.\build.bat

# VST3 only / App only / repack the installer
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

What goes into the AppImage is decided in one place, `scripts/build/linux-appimage.sh`, shared by local builds and the build pipeline: libraries that **must be provided by the host** (WebKitGTK / GStreamer / GL / Wayland) are pruned from the bundle, `ldd` asserts that the executable really resolves to the host's copies, and the bundle is repacked. Local builds also run a Headless CLI launch smoke test by default; CI builds only and skips it with `HIFISHIFTER_SKIP_SMOKE=1`. To reuse a single step: `bash scripts/build/linux-appimage.sh package <Tauri 产物目录>` (or `verify <AppDir>` for assertions only).

Double-clicking `build.bat` performs a full build (merged installer + portable bundle); switches are described in `scripts/build/build.ps1`.

The frontend startup mode can be switched with the `TAURI_UI_MODE` environment variable:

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

**Note:** The first compilation takes a long time — please be patient.

**Code style and formatting**: the frontend is governed by Prettier (`npm run format` and `npm run format:check` inside `frontend/`; repository-level `scripts/` is governed by the root `.prettierrc.json` and the `format:scripts` gate), and Rust by `cargo fmt` (for both the workspace and `backend/hfs-gui`). **CI workflow `.yml` files are intentionally excluded from Prettier**: its YAML reflow does not get along with GitHub Actions expressions (`${{ }}`) or multiline `run` scripts; the rationale is recorded in the header comment of the root `.prettierignore`.

### 5. GPU Acceleration

HiFiShifter automatically enables GPU-accelerated inference on supported platforms. You can choose Auto / CPU / GPU from **Inference Device** in the menu bar and compare per-device inference latency with **Run Benchmark...**.

| Platform                    | GPU Technology               | Description                                                                          |
| :-------------------------- | :--------------------------- | :----------------------------------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | Mature, stable GPU path; supports NVIDIA / AMD / Intel Arc                           |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML leverages the Apple Neural Engine; WebGPU as a supplementary GPU backend      |
| macOS x86_64 (Intel)        | —                            | CPU only (uses the ort-tract alternative backend)                                    |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn accesses the GPU through the Vulkan API; falls back to CPU if no GPU is present |
| Linux ARM64                 | —                            | CPU only (no prebuilt WebGPU ONNX Runtime binary available)                          |

> **Note**: WebGPU is not currently enabled on Windows. Its Dawn/D3D12 backend has a native crash risk on some GPU/driver combinations. DirectML is the mature, stable GPU path on Windows.

ONNX Runtime binaries are downloaded automatically by the ort crate at build time via the `download-binaries` feature — no manual installation needed. GPU providers (DirectML / WebGPU / CoreML) are enabled automatically at compile time based on the target platform; no extra `--features` flags are required.

**WSL2 users**:

- WSL2 does not expose hardware Vulkan to the Linux guest. WebGPU/Dawn can only use Lavapipe (CPU software rendering), which is extremely slow. For GPU acceleration, use the native Windows build (DirectML) instead.
- Due to missing FUSE support, the Tauri bundler's linuxdeploy step may fail (error: `failed to run linuxdeploy`). This is a known WSL2 limitation and does not affect the actual AppImage output — the AppDir is correctly assembled at `target/release/bundle/appimage/`. You can set `APPIMAGE_EXTRACT_AND_RUN=1` and run `appimagetool` manually to package. This issue does not occur on real Linux machines or in CI.

### 6. Local Verification

GitHub Actions only builds and packages artifacts; **it does not run unit tests or static gates**. Run locally before committing:

```bash
python scripts/checks/run-fast-gates.py      # 19 cross-platform fast static gates
python scripts/checks/verify-changed.py --run # run unit tests and typechecks scoped to changes
```

On Windows use `python` or `py -3` instead of `python3`; see [docs/testing.md](../testing.md) and [docs/ci.md](../ci.md) for detailed test entrypoints.

## Logs and Troubleshooting

The app provides four radio options under **Help → Log verbosity** (None / Low / Medium / High, factory default **Low**); the first-level menu shows a single line with the current level, and expanding it reveals only these four items. Changes take effect immediately, without restarting the App or reopening the DAW. The standalone App and plug-ins share the same setting and log directory, but use different file names.

| Level           | Contents                                                                                                                   |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------- |
| None            | Strictly zero output: no log files or directories created, no stderr capture, no console echo, no frontend error reporting |
| Low (default)   | Failure signals: panics, command failures, host rejections, missing resources, frontend exceptions                         |
| Medium          | Low + session boundaries, user actions, key lifecycle events, setting changes, diagnostics export                          |
| High            | Medium + per-callback / per-block tracing, ORT / render cache details, frontend dev diagnostics (still rate-limited)       |

After selecting **None**, the Help menu can still read the setting and change it back. If the level is overridden by launch flags or an environment variable, the four radio items in the submenu are disabled.

Log files are written to the platform-standard log directory:

| OS      | Log directory                      |
| :------ | :--------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- Inside the app, use **Help → Open Log Folder** to jump straight to the logs; **Help → Export Diagnostics...** generates a diagnostics package in one step (system info + all logs + inference device benchmark results) to attach when filing an issue.
- Logs rotate automatically by size: 8 MiB maximum per file, keeping 3 historical files at **Low / Medium** and 5 at **High**; each line has a length limit, and buffered writes reduce I/O amplification.
    - Frequently repeating errors / warnings are throttled automatically: a given log site emits at most one message every 10 seconds, and the number of suppressed messages is recorded in a `[throttled]` summary line before the next emitted line.
- Frontend and backend errors are recorded together in the same log file for easy chronological correlation.

Advanced options:

- Launch flag `--log-file=<path>`: write logs to a specific path; `--log-file=-` explicitly disables file logging.
- Launch flag `--log-verbosity=off|low|medium|high`, or environment variable `HIFISHIFTER_LOG_VERBOSITY`: overrides the UI setting for troubleshooting (highest priority).
- Legacy environment variable `HIFISHIFTER_LOG=off|error|warn|info|debug|trace`: maps in order to None / Low / Low / Medium / High / High.
- Environment variable `HIFISHIFTER_LOG_DIR`: overrides the default log directory.
- Environment variable `HIFISHIFTER_GDK_BACKEND=x11|wayland`: overrides the `x11` default forced in the AppImage. If you experience blurry scaling or IME issues on a Wayland desktop, try `wayland`.
- Environment variable `HIFISHIFTER_SAFE_GL=1`: for broken GPU drivers when the interface fails to start; disables the WebKit compositor and forces software rendering (the UI appears, but drawing is slower).
- Startup logs always contain two graphics diagnostic lines: `[linux] session:` (GTK backend / `DISPLAY` / `WAYLAND_DISPLAY` / whether AppImage) and `[linux] egl:` (EGL vendor and version). Please attach both when filing graphics-related issues.
- Run `HiFiShifter --benchmark` in a terminal to run the inference device benchmark directly and print JSON results.

### Data Directories

Besides logs, other user data lives in the following locations (the standalone App and plug-ins share the same directories):

| Purpose                                  | Windows                                     | macOS                                                      | Linux                                                                                      |
| :--------------------------------------- | :------------------------------------------ | :--------------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| Settings                                 | `%APPDATA%\HiFiShifter`                     | `~/Library/Application Support/HiFiShifter`                | `$XDG_CONFIG_HOME/HiFiShifter` (default `~/.config/HiFiShifter`)                           |
| Caches (waveform / full render)          | `%LOCALAPPDATA%\HiFiShifter\cache`          | `~/Library/Caches/HiFiShifter`                             | `$XDG_CACHE_HOME/HiFiShifter` (default `~/.cache/HiFiShifter`)                             |
| Imported media of unsaved sessions       | `%LOCALAPPDATA%\HiFiShifter\unsaved\<会话>`   | `~/Library/Application Support/HiFiShifter/unsaved/<会话>`   | `$XDG_DATA_HOME/HiFiShifter/unsaved/<会话>`                                                  |
| Shared model library (installer-written) | `%PROGRAMDATA%\HiFiShifter\models\<版本>`     | `/Library/Application Support/HiFiShifter/models/<版本>`     | `$XDG_DATA_HOME/HiFiShifter/models/<版本>` or `/usr/local/share/HiFiShifter/models/<版本>`     |

- Imported media of a saved project lives in a `<工程名>_media` folder next to the project file; copy it together with the project.
- When upgrading from an older version, the first launch automatically moves the old `com.arounder.hifishifter` directories to the new locations; if both old and new directories exist, they are **not merged** (both are left as-is) and a note is written to the log.

## Documentation

- User Manual: [简体中文](USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

For scripting and automation:

- Headless CLI (`hifs`): [docs/headless-cli.md](../headless-cli.md)
- Headless CLI scripting guide: [docs/headless-scripting.md](../headless-scripting.md)
- Headless Agent protocol: [docs/headless-agent-protocol.md](../headless-agent-protocol.md)

For developers:

- Extension API: [docs/extension-api.md](../extension-api.md)
- UI text style guide (i18n Style Guide): [docs/i18n/style-guide.md](style-guide.md)
- MCP / Agent documentation governance and language policy: [docs/documentation-governance.md](../documentation-governance.md)
- Model weights (fetching and publishing): [docs/models.md](../models.md)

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

The project's original code is released under the [MIT License](../../LICENSE). Distributions ship the full license texts and notices for third-party components,
see [`licenses/`](../../licenses/README.md): SoundTouch (LGPL-2.1, dynamically linked, unmodified upstream version),
ARA SDK and others (Apache-2.0), and DiffSinger vocoder weights (CC BY-NC-SA 4.0, non-commercial use only).
The Third-Party Notices in [LICENSE](../../LICENSE) are the complete component list.
