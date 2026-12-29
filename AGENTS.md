# HiFiShifter — Agent Engineering Guide

HiFiShifter is a cross-platform vocal editing & synthesis workstation ("Jinriki-VOCALOID" arrangement + tuning) shipping as **four surfaces** over one shared Rust DSP/state kernel and one React/WebGL2 frontend:

1. **Standalone Desktop App** (`backend/src-tauri` — Tauri 2 + `cpal` audio engine + local Streamable HTTP / stdio MCP server). Also builds for Android/iOS from the same Tauri shell (`mobile.yml`).
2. **VST3 + ARA2 Plugin** (`backend/hifishifter-vst3` shell -> `backend/hifishifter-plugin` shared engine).
3. **CLAP Plugin** (`backend/hifishifter-clap` shell -> `backend/hifishifter-plugin` shared engine, supporting finalized ARA2 IDs + Capture mode).
4. **Headless CLI** (`backend/hifishifter-headless` — the `hifs` binary; `batch`/`flow`/`edit`/`render`/`mcp`/`guide` over the shared `hifishifter-editor-service` execution layer and `hifishifter-mcp-contract` vocabulary).

---

## 1. Critical Operational Fact: CI Does NOT Run Tests or Static Gates

GitHub Actions workflows (`.github/workflows/build.yml`, `frontend-build.yml`, `mobile.yml`) **only build and package artifacts** (see `docs/ci.md`). Unit tests, integration tests, and static gates do **not** run in CI. The only CI checks beyond compilation are installer/package assertions (macOS `.pkg`, Linux `.deb` / `.rpm` / portable round trip), tag-vs-version consistency, and `appstreamcli validate` on unpacked Linux metadata.

**Every agent MUST run local verification before committing or declaring a task complete:**

```bash
# 1. Mandatory cross-platform fast static gates (19 checks, <10s, no compilation):
#    FFI panic guards, lock/error baselines, IPC command wiring, native dialog filters,
#    UTF-8, logging levels/verbosity, MCP docs bundle/language, headless surface, AppStream:
python3 scripts/checks/run-fast-gates.py

# 2. Change-scoped minimal unit/typecheck router (always includes the 19 fast gates):
python3 scripts/checks/verify-changed.py --print-only
python3 scripts/checks/verify-changed.py --run

# 3. Full suite entrypoints (when touching cross-cutting kernel/plugin/UI contracts):
bash scripts/checks/run-frontend-gates.sh
pwsh scripts/checks/run-rust-gates.ps1
```

> **Python on Windows:** the commands above use `python3` (the macOS/Linux name). On Windows
> use `python` or the `py -3` launcher instead; the gate scripts are stdlib-only Python 3.
> `python3 scripts/checks/run-fast-gates.py --install-pre-push-hook` installs an optional
> git pre-push hook running the same gates.

> **Windows command shells:** this guide uses POSIX `bash`/`python3` spelling for commands;
> on Windows `cmd.exe` run the Python scripts with `python` and the `.ps1` scripts with
> `pwsh`.

---

## 2. Backend Workspace Map (`backend/Cargo.toml`)

`resolver = "2"`; all 16 members share one `Cargo.lock` and workspace-level `[profile.*]`
(`release`, `dist`, `dev-opt`; `[profile.release]` uses unwind, never `panic = "abort"`).
The three patched `third-party/ara2-bridge*` crates are path patches, and the testkit is
excluded from `--workspace` builds.

| Crate                        | Package Name                        | Role & Hard Boundaries                                                                                                                                                                                                 |
| :--------------------------- | :---------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hifishifter-kernel`         | `hifishifter-kernel`                | Pure offline core: `TimelineState`, parameter authority, World / PC-NSF-HiFiGAN / VsLib vocoders, Signalsmith / SoundTouch stretch, `mixdown`, `pitch_bridge`. **Never** depends on Tauri, `wry`, or audio device I/O. |
| `src-tauri`                  | `HiFiShifter` (`backend_lib`)       | Standalone Tauri 2 shell (desktop + mobile), `cpal` playback/recording engine, IPC commands (`src/commands.rs`), and App MCP adapter (`src/mcp/`).                                                                     |
| `hifishifter-plugin`         | `hifishifter-plugin`                | Format-neutral `rlib` shared by VST3 & CLAP: ARA document model, Capture projection, embedded WebView editor stack, REAPER native extension. **No `cdylib` exports here.**                                             |
| `hifishifter-plugin-core`    | `hifishifter-plugin-core`           | Format-neutral IDs, `MutexExt::lock_or_recover`, resource root resolution, sync primitives.                                                                                                                            |
| `hifishifter-vst3`           | `hifishifter-vst3`                  | Thin VST3 + ARA2 ABI `cdylib` shell (`GetPluginFactory`). Requires pinned `ARA_SDK_DIR` & `ARA_VST3_SDK_DIR`.                                                                                                          |
| `hifishifter-clap`           | `hifishifter-clap`                  | Thin CLAP `cdylib` shell (`clap_entry`). **Never** build in the same `cargo` invocation as `HiFiShifter` (`src-tauri`), or Cargo feature unification pulls `vslib` into CLAP's DLL import table.                       |
| `hifishifter-ara`            | `hifishifter-ara`                   | ARA2 companion binding helpers.                                                                                                                                                                                        |
| `hifishifter-capture`        | `hifishifter-capture`               | Real-time insert capture recorder, sidecar persistence, and loop-pass composite clip projection.                                                                                                                       |
| `hifishifter-host-link`      | `hifishifter-host-link`             | Lock-free two-file workspace handoff (`manifest.hfslink` + `edits.hfsedit` + sample-hashed float WAVs).                                                                                                                |
| `hifishifter-clipboard`      | `hifishifter-clipboard`             | Native OS + REAPER / VocalShifter / MIDI clipboard codecs.                                                                                                                                                             |
| `hifishifter-mcp`            | `hifishifter-mcp`                   | Streamable HTTP (`rmcp`) + `stdio` proxy, instance discovery, and typed tool schemas (`docs/schemas/`).                                                                                                                |
| `hifishifter-editor-service` | `hifishifter-editor-service`        | Tauri-free editor service shared by App MCP and `hifs`: `draft::apply`, export, path safety, preview. **No Tauri**.                                                                                                    |
| `hifishifter-mcp-contract`   | `hifishifter-mcp-contract`          | Typed MCP contract: `hfs_*` tool schemas, `AgentContract`, embedded guide text, normalization helpers. No transport/runtime.                                                                                           |
| `hifishifter-mcp-edit`       | `hifishifter-mcp-edit`              | Pure MCP edit planning shared by App and plug-in Hub; kernel only, no transport.                                                                                                                                       |
| `hifishifter-headless`       | `hifs` (lib `hifishifter-headless`) | The `hifs` CLI: `describe`/`query`/`edit`/`batch`/`flow`/`render`/`validate`/`mcp`/`guide`; thin layer over `hifishifter-editor-service`.                                                                              |
| `hfs-mcp-bridge`             | `hfs-mcp-bridge`                    | Tiny stdio→HTTP bridge shipped with the plug-ins (binary name stays `hfs-mcp-bridge`).                                                                                                                                 |

_(Separate out-of-workspace crate: `backend/hfs-gui` — standalone GUI helper process for Linux/Unix plugin embedding; remember to include its `Cargo.toml` when formatting.)_

## 3. Non-Negotiable Invariants ("Three Iron Laws" & Coordinate Axes)

1. **Panic Containment (`docs/thread-model.md`)**:
    - Every `extern "system"` / `extern "C"` / `extern "C-unwind"` host callback in `hifishifter-vst3`, `hifishifter-clap`, and `hifishifter-plugin` **must** wrap its body in `guard_ffi`, `boundary`, or audio-specific `catch_unwind`.
    - Every synchronous Tauri `#[tauri::command]` in `backend/src-tauri/src/commands.rs` **must** wrap its body in `common::guard_command` / `guard_json_command`.
    - `[profile.release]` uses unwind (never set `panic = "abort"`).
2. **Poison-Recovering Locks & Structured Error Codes**:
    - Production Rust code **must never** call `.lock().unwrap()` (baseline is `0` in `scripts/checks/baseline-lock-unwrap.txt`). Use `MutexExt::lock_or_recover()` or `.unwrap_or_else(|e| e.into_inner())`.
    - Never classify errors via `error.contains("...")` in production code (`scripts/checks/baseline-error-contains.txt`). Use structured `code` fields (`McpErrorCode`, `notebook_*`, `hifishifter-host-link` codes).
3. **Host Capability Gating (`docs/host-extension-boundary.md`)**:
    - Never branch on `EditorHost::app_name()` strings. Gate UI and plugin commands strictly on `HostCapabilities` (`HostBackend::Native` for REAPER vs `HostBackend::AraOnly`).
    - Do **not** answer `com.celemony.ara.plugin_extension.draft/1` in CLAP (crashes REAPER 7.85; details in `docs/host-extension-boundary.md` §3.1 “ARA 发现表的工程证据” and `backend/hifishifter-clap/src/ara.rs`).
4. **Time & Parameter Coordinate Axes** (see `.github/skills/hfs-coordinate-axes/SKILL.md`):
    - **Timeline clip positions/lengths**: project absolute seconds (`start_sec`, `length_sec`).
    - **Audio source windows**: media file seconds (`source_start_sec`, `source_end_sec`); never derive `playback_rate` by dividing looped source span by clip length!
    - **Parameter frame authority**: grid-cell semantics `[start + i*spf, start + (i+1)*spf)` via `param_authority::window_covers` (`5 ms` frame period). Curves belong to the **root track**, not individual clips.
    - **REAPER Take Pitch Envelope (`backend/hifishifter-kernel/src/pitch_bridge.rs`)**: horizontal axis is `u = (t_project - item_start) * |rate|` (`u = 0` at `SOFFS`); **never** add `SOFFS` to `u`.
5. **Frontend Surface & Form Detection (`frontend/AGENTS.md`)**:
    - `appForm()` / `surfaceProfileStore` is the single source of truth for desktop vs mobile form; no `innerWidth` / UA / pointer-media form checks (`scripts/checks/check-mobile-form-gate.py`).
    - Dual-backend IPC (`frontend/src/services/invoke.ts`) must be dispatched by `backend/src-tauri/src/commands.rs` and/or `backend/hifishifter-plugin/src/editor/commands.rs` (`scripts/checks/check-command-gating.py`).
    - 5-locale closed i18n dictionary (`en-US`, `zh-CN`, `zh-TW`, `ja-JP`, `ko-KR`); `@hs/ui` + `var(--qt-*)` tokens; no raw `console.log` / `console.debug` in production sources.

---

## 4. Parallel Subagent & Worktree Workflow

- Bootstrap isolated worktrees via `bash scripts/dev/setup-worktree.sh <branch-name> [base-ref]` (shares `frontend/node_modules`, `third_party/sdk`, and `backend/src-tauri/resources/models/*` via symlinks).
- Set an isolated `CARGO_TARGET_DIR` per parallel agent (e.g. `$WT_DIR/backend/target-agent`) when running concurrent Rust builds so Cargo file locks do not contend.
- In debug/test builds without the ~200 MB release ONNX weights, `backend/src-tauri/build.rs` automatically overrides `TAURI_CONFIG` `bundle.resources=[]`; release/dist builds still require `python3 scripts/setup/fetch-models.py` (plus `--fetch-game` for optional GAME chunk weights).
- After intentionally modifying MCP or headless schemas, regenerate committed JSON Schema snapshots with:
  `HFS_UPDATE_SCHEMAS=1 cargo test --manifest-path backend/Cargo.toml -p hifishifter-mcp --test schema_snapshot`
  `HFS_UPDATE_SCHEMAS=1 cargo test --manifest-path backend/Cargo.toml -p hifishifter-headless --test schema_snapshot`
- Agent-facing MCP/Skill documentation is canonical Simplified Chinese with English identifiers; see [`docs/documentation-governance.md`](docs/documentation-governance.md). Bump `GUIDE_VERSION` when changing `hfs_get_guide` content.

---

## 5. Subdirectory Guides & Domain Skills

- Plugin internals: [`backend/hifishifter-plugin/AGENTS.md`](backend/hifishifter-plugin/AGENTS.md)
- Frontend & render kernels: [`frontend/AGENTS.md`](frontend/AGENTS.md)
- App MCP: [`docs/mcp.md`](docs/mcp.md), [`docs/mcp-api-reference.md`](docs/mcp-api-reference.md)
- Headless CLI / Agent protocol: [`docs/headless-cli.md`](docs/headless-cli.md), [`docs/headless-agent-protocol.md`](docs/headless-agent-protocol.md), [`docs/headless-scripting.md`](docs/headless-scripting.md)
- CI & local testing: [`docs/ci.md`](docs/ci.md), [`docs/testing.md`](docs/testing.md)
- MCP / Agent 文档治理与语言策略: [`docs/documentation-governance.md`](docs/documentation-governance.md)
- Domain skills in `.github/skills/`: `hfs-ipc-command-wiring`, `hfs-coordinate-axes`, `hfs-plugin-ffi-safety`
- User-facing Agent workflow skill: [`skills/hfs-use/SKILL.md`](skills/hfs-use/SKILL.md)
