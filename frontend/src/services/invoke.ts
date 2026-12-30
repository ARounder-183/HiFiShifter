// 统一封装原生插件 / Tauri / pywebview 调用；插件复用原命名参数映射。
// - Tauri: window.__TAURI__.core.invoke / window.__TAURI__.invoke (named args)
// - pywebview: window.pywebview.api[method] (positional args)

import { reportFrontendError } from "./frontendErrorLog";
import { getPluginHost, PluginInvokeError } from "./pluginHost";
import { markBackendTerminal, sessionTerminal } from "./sessionGate";
import { frontendLog } from "./frontendLog";

declare global {
    interface Window {
        pywebview?: {
            api?: PyWebviewApi;
        };
        __TAURI__?: {
            core?: {
                invoke?: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
            };
            invoke?: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
        };
    }
}

/**
 * pywebview 兼容边界没有方法级类型表；命令参数与结果在这里统一当作 unknown，
 * 由 invoke() 在每个调用点按 T 收窄，而不是让 any 扩散进整个 services 层。
 */
type PyWebviewApi = Record<string, (...args: unknown[]) => Promise<unknown>>;

type InvokeMode = "plugin" | "tauri" | "pywebview";

export class BackendInvokeError extends Error {
    public readonly mode: InvokeMode;
    public readonly method: string;
    public readonly args?: unknown;
    /**
     * 失败是否**可恢复**。
     *
     * 【为什么需要它】此前调用方只能拿到一个错误对象，无法区分"稍后重试会好"与
     * "这个会话已经永久结束"。用户报障的 Cubase 场景是后者：后端把同一个终态错误
     * 答了 19,056 次。轮询方据 `terminal` **停止**重试，是这条信息的唯一用途。
     * 分类由插件后端随回执给出（`errorKind`），前端**不解析错误文本**。
     */
    public readonly kind: "terminal" | "transient";
    /**
     * 后端协议码（仅插件模式有值）。
     *
     * 【为什么需要它】`kind` 区分"可重试 / 永久结束"，但说不出是**哪一种**结束。
     * 界面要按码给出不同指引（"关窗重开" vs "宿主尚未接入 ARA"），而按错误文本分支
     * 是被明令禁止的（见 `pluginHost.ts` 的说明）。旧后端不带该字段时为 `null`。
     */
    public readonly code: number | null;

    constructor(params: {
        mode: InvokeMode;
        method: string;
        args?: unknown;
        cause?: unknown;
        kind?: "terminal" | "transient";
        code?: number | null;
    }) {
        super(`Backend invoke failed: ${params.mode}:${params.method}`, {
            cause: params.cause,
        });
        this.name = "BackendInvokeError";
        this.mode = params.mode;
        this.method = params.method;
        this.args = params.args;
        this.kind = params.kind ?? "transient";
        this.code = params.code ?? null;
    }
}

/**
 * 取出后端**原文**（沿 `cause` 链取最内层的一条 message）。
 *
 * 【为什么需要它】`BackendInvokeError.message` 是通用包装（`Backend invoke failed: plugin:x`），
 * 后端真正那句话在 `cause` 里；RTK 的 `miniSerializeError` 又会把 `cause` 丢掉。
 * 需要按文案分类的调用方（见 `features/session/clipEditFailure`）必须在 thunk 里
 * **趁错误还完整**时把原文取出来，随 `rejectWithValue` 一起传下去。
 *
 * 链上出现循环（`error.cause === error`）时立刻停下 —— 诊断信息不值得死循环。
 */
export function backendDetail(error: unknown): string | undefined {
    let current: unknown = error;
    let innermost: string | undefined;
    const seen = new Set<unknown>();
    for (let depth = 0; depth < 8 && current != null; depth += 1) {
        if (typeof current === "string") {
            if (current.trim()) innermost = current.trim();
            break;
        }
        if (typeof current !== "object") break;
        if (seen.has(current)) break;
        seen.add(current);
        const message = (current as { message?: unknown }).message;
        if (typeof message === "string" && message.trim()) {
            innermost = message.trim();
        }
        current = (current as { cause?: unknown }).cause;
    }
    return innermost;
}

/** 从任意错误对象里取出后端给出的分类；非插件错误一律视为 `transient`。 */
export function invokeErrorKind(error: unknown): "terminal" | "transient" {
    if (error instanceof BackendInvokeError) return error.kind;
    if (
        error &&
        typeof error === "object" &&
        "kind" in error &&
        (error as { kind?: unknown }).kind === "terminal"
    ) {
        return "terminal";
    }
    return "transient";
}

/** 从任意错误对象里取出后端协议码；取不到时为 `null`（旧后端 / 非插件错误）。 */
export function invokeErrorCode(error: unknown): number | null {
    if (error instanceof BackendInvokeError) return error.code;
    if (error instanceof PluginInvokeError) return error.code;
    return null;
}

let pywebviewAvailability: "unknown" | "available" | "unavailable" = "unknown";

async function waitForPyWebviewApi(timeoutMs: number): Promise<PyWebviewApi | null> {
    const already = window.pywebview?.api;
    if (already) {
        pywebviewAvailability = "available";
        return already as PyWebviewApi;
    }

    if (pywebviewAvailability === "unavailable") {
        return null;
    }

    const startedAt = performance.now();
    await new Promise<void>((resolve) => {
        let done = false;

        function finish() {
            if (done) return;
            done = true;
            if (typeof window !== "undefined") {
                window.removeEventListener("pywebviewready", onReady as EventListener);
                document.removeEventListener("pywebviewready", onReady as EventListener);
            }
            clearInterval(pollId);
            clearTimeout(timeoutId);
            resolve();
        }

        function onReady() {
            finish();
        }

        // Use the global timer functions rather than `window.setInterval`: in a
        // jsdom test the window can be torn down before the timeout fires, and a
        // window-scoped interval then throws `ReferenceError: window is not
        // defined` after every test has already passed.  Global timers keep the
        // ids valid so `finish()` can always clear them.
        const pollId = setInterval(() => {
            if (typeof window === "undefined") {
                clearInterval(pollId);
                return;
            }
            if (window.pywebview?.api) finish();
        }, 25);

        const timeoutId = setTimeout(
            () => {
                finish();
            },
            Math.max(0, timeoutMs),
        );

        if (typeof window !== "undefined") {
            window.addEventListener("pywebviewready", onReady as EventListener, {
                once: true,
            });
            document.addEventListener("pywebviewready", onReady as EventListener, {
                once: true,
            });
        }
    });

    const api = window.pywebview?.api as PyWebviewApi | undefined;
    if (api) {
        pywebviewAvailability = "available";
        return api;
    }

    // If pywebview didn't appear after essentially the whole requested wait, treat
    // it as unavailable to avoid stalling every call in browser/dev mode.
    //
    // 【为什么按 timeoutMs 判定】唯一调用方传 1500ms，而旧阈值写死 750ms ——
    // 等待至少 1500ms 后再比较 `>= 750` 恒为真：任何一次冷启动/大工程的 1.5s
    // 超时都会把 pywebview **永久**判死，此后所有调用直接失败不再重试。分级
    // 语义（"等待有意义时长仍未出现才判不可用"）要求阈值随本次等待时长联动。
    if (performance.now() - startedAt >= timeoutMs * 0.9) {
        pywebviewAvailability = "unavailable";
    }

    return null;
}

function getTauriInvoke(): (<T>(cmd: string, args?: Record<string, unknown>) => Promise<T>) | null {
    const tauriInvoke = window.__TAURI__?.core?.invoke ?? window.__TAURI__?.invoke;
    if (typeof tauriInvoke !== "function") return null;
    return tauriInvoke;
}

type BuildArgsResult = Record<string, unknown> | undefined | { __unwired: true };

/** 位置参数 → Tauri 命名参数（按各命令的手写映射表）。导出供回归测试锁定。 */
export function buildTauriArgs(method: string, args: unknown[]): BuildArgsResult {
    // 注意：Tauri invoke uses a named-argument object; pywebview uses positional args.
    switch (method) {
        case "set_transport": {
            const o: Record<string, unknown> = {};
            if (args[0] !== undefined) o.playheadSec = args[0];
            if (args[1] !== undefined) o.bpm = args[1];
            return o;
        }

        case "set_ui_locale":
            return { locale: args[0] };

        case "host_link_list":
            // 可选单参：不传目录时后端用默认根目录。不传就返回 undefined，让
            // Tauri 侧以"无命名参数"调用（与 `get_track_summary` 同一形态）。
            return args[0] === undefined ? undefined : { directory: args[0] };

        case "host_link_open":
            return { directory: args[0], force: args[1] ?? false };

        case "host_link_refresh":
            return { force: args[0] ?? false };
        case "plugin_refresh":
            return { force: args[0] ?? false };
        case "plugin_heap":
        case "import_native_audio_file":
        case "import_native_midi_file":
        case "resolve_native_file":
            // 两条都仅走 PluginHost 桥（后者还携带 File 附件，根本无法进 Tauri
            // IPC；后端分别在 protocol::PAGE_HEAP / client.rs 的
            // Some("import_native_audio_file") 与平台改写器处理）：载荷本身就是
            // 命名参数对象，原样透传。运行时不会经 buildTauriArgs，登记是为
            // 布线门禁的穷举契约服务 —— 调用点扫描现已覆盖 `?.invoke(` /
            // 跨行 `.invoke(`，这几处（含 plugin_ready）此前全部漏扫。
            return { ...((args[0] ?? {}) as Record<string, unknown>) };
        case "emit_ui_event":
            return { event: args[0], payload: args[1] };

        case "import_audio_item":
            return {
                audioPath: args[0],
                ...(args[1] !== undefined ? { trackId: args[1] } : {}),
                ...(args[2] !== undefined ? { startSec: args[2] } : {}),
                ...(args[3] !== undefined ? { mediaAudioStreamIndex: args[3] } : {}),
            };

        case "import_audio_bytes":
            return {
                fileName: args[0],
                base64Data: args[1],
                ...(args[2] !== undefined ? { trackId: args[2] } : {}),
                ...(args[3] !== undefined ? { startSec: args[3] } : {}),
            };

        case "set_mcp_enabled":
            return { enabled: args[0] };
        case "plugin_mcp_set_permissions":
            return { target_id: args[0], permissions: args[1] };
        case "plugin_mcp_set_preferences": {
            const patch = (args[0] ?? {}) as Record<string, unknown>;
            return {
                ...(patch.token_enabled !== undefined
                    ? { token_enabled: patch.token_enabled }
                    : {}),
            };
        }
        case "set_mcp_permissions": {
            const patch = (args[0] ?? {}) as Record<string, unknown>;
            return {
                ...(patch.editProject !== undefined ? { editProject: patch.editProject } : {}),
                ...(patch.controlUi !== undefined ? { controlUi: patch.controlUi } : {}),
                ...(patch.allowOverwrite !== undefined
                    ? { allowOverwrite: patch.allowOverwrite }
                    : {}),
                ...(patch.fileRoots !== undefined ? { fileRoots: patch.fileRoots } : {}),
            };
        }
        case "set_mcp_preferences": {
            const patch = (args[0] ?? {}) as Record<string, unknown>;
            return {
                ...(patch.tokenEnabled !== undefined ? { tokenEnabled: patch.tokenEnabled } : {}),
                ...(patch.startOnLaunch !== undefined
                    ? { startOnLaunch: patch.startOnLaunch }
                    : {}),
                // 0 is the Tauri command's sentinel for "clear the preference"
                // (a JSON null would be indistinguishable from an omitted field).
                ...(patch.preferredPort !== undefined
                    ? { preferredPort: patch.preferredPort === null ? 0 : patch.preferredPort }
                    : {}),
            };
        }
        case "acknowledge_mcp_view":
            return { revision: args[0] };
        case "reply_mcp_view":
            return { requestId: args[0], result: args[1] };

        case "add_track":
            return {
                name: args[0],
                parentTrackId: (args[1] ?? null) as unknown,
                index: args[2],
            };

        case "remove_track":
            return { trackId: args[0] };

        case "duplicate_track":
            return {
                trackId: args[0],
                ...(args[1] !== undefined ? { parentTrackId: args[1] } : {}),
                ...(args[2] !== undefined ? { targetIndex: args[2] } : {}),
            };

        case "move_track":
            return {
                trackId: args[0],
                targetIndex: args[1],
                parentTrackId: (args[2] ?? null) as unknown,
            };

        case "set_track_state":
            return {
                trackId: args[0],
                muted: args[1],
                solo: args[2],
                volume: args[3],
                composeEnabled: args[4],
                pitchAnalysisAlgo: args[5],
                color: args[6],
                name: args[7],
                ...(args[8] !== undefined ? { previewGestureId: args[8] } : {}),
            };

        case "select_track":
            return { trackId: args[0] };

        case "set_project_length":
            return { projectSec: args[0] };

        case "get_track_summary":
            return args[0] === undefined ? undefined : { trackId: args[0] };

        case "add_clip":
            return {
                trackId: (args[0] ?? null) as unknown,
                name: args[1],
                startSec: args[2],
                lengthSec: args[3],
                sourcePath: args[4],
            };

        case "create_clips_bulk":
            return { payload: args[0] };

        case "remove_clip":
            return { clipId: args[0] };

        case "remove_clips":
            return { clipIds: args[0] };

        // 两条移动命令都**不带**「锁定参数线」：那是用户偏好，由后端在决定曲线
        // 位置的地方现读设置（见 `api/timeline.ts` 的同一条注释）。
        case "move_clip":
            return {
                clipId: args[0],
                startSec: args[1],
                trackId: (args[2] ?? null) as unknown,
            };

        case "move_clips":
            return {
                moves: args[0],
            };

        case "get_clip_linked_params":
            return { clipId: args[0] };

        case "get_clip_pitch_data":
            return { clipIds: args[0] };

        case "analyze_clip_formants":
        case "get_clip_syllable_spans":
            return { clipId: args[0] };

        // 批量音节分析：数组 = 一次 IPC 收下整批；字符串保留为单条兼容入口。
        case "analyze_clip_syllables":
            return Array.isArray(args[0]) ? { clipIds: args[0] } : { clipId: args[0] };

        case "cancel_clip_syllable_analysis":
            return {};

        case "get_param_block_view":
            return { rootTrackId: args[0] };

        case "set_param_block_edits":
        case "restore_game_param_blocks":
            return args[0] as Record<string, unknown>;

        case "apply_clip_linked_params":
            return {
                clipId: args[0],
                linkedParams: args[1],
            };

        case "set_clip_state":
            return {
                clipId: args[0],
                name: args[1],
                startSec: args[2],
                lengthSec: args[3],
                takeGain: args[4],
                muted: args[5],
                sourceStartSec: args[6],
                sourceEndSec: args[7],
                playbackRate: args[8],
                clipPlaybackRate: args[9],
                reversed: args[10],
                loopEnabled: args[11],
                snapOffsetSec: args[12],
                fadeInSec: args[13],
                fadeOutSec: args[14],
                fadeInShape: args[15],
                fadeOutShape: args[16],
                fadeInDir: args[17],
                fadeOutDir: args[18],
                autoFadeInSec: args[19],
                autoFadeOutSec: args[20],
                color: args[21],
                formantMorph: args[22],
                checkpoint: args[23],
                fadeInS: args[24],
                fadeOutS: args[25],
                // 追加在末尾（与后端命令签名同序），避免中间插入导致其后全部错位。
                ...(args[26] !== undefined ? { itemGain: args[26] } : {}),
            };

        case "set_clips_state_bulk":
            return {
                updates: args[0],
                checkpoint: args[1],
                ...(args[2] !== undefined ? { previewGestureId: args[2] } : {}),
            };

        case "set_clip_active_take":
            return {
                clipId: args[0],
                takeId: args[1],
                checkpoint: args[2],
            };

        case "cycle_clip_takes":
            return {
                clipIds: args[0],
                direction: args[1],
                checkpoint: args[2],
            };

        case "pack_clips_into_takes":
            return {
                clipIds: args[0],
                checkpoint: args[1],
            };

        case "explode_clip_takes":
            return {
                clipId: args[0],
                checkpoint: args[1],
            };

        case "duplicate_clip_take":
            return {
                clipId: args[0],
                takeId: args[1],
                checkpoint: args[2],
            };

        case "remove_clip_take":
            return {
                clipId: args[0],
                takeId: args[1],
                checkpoint: args[2],
            };

        case "rename_clip_take":
            return {
                clipId: args[0],
                takeId: args[1],
                name: args[2],
                checkpoint: args[3],
            };

        case "set_clip_take_reversed":
            return {
                clipId: args[0],
                takeId: args[1],
                reversed: args[2],
                checkpoint: args[3],
            };

        case "set_clip_take_channel_mode":
            return {
                clipId: args[0],
                takeId: args[1],
                channelMode: args[2],
                checkpoint: args[3],
            };

        case "scan_and_convert_fake_stereo":
            // 两个参数都可选：缺省 = 整个工程 + 实扫。用条件展开而不是直接传
            // undefined，与同文件的 import_audio_item 保持一致的显式风格。
            return {
                ...(args[0] !== undefined ? { clipIds: args[0] } : {}),
                ...(args[1] !== undefined ? { dryRun: args[1] } : {}),
            };

        case "add_clip_take_from_media":
            return {
                clipId: args[0],
                sourcePath: args[1],
                name: args[2],
                checkpoint: args[3],
            };

        case "import_media_files_as_takes":
            return {
                paths: args[0],
                trackId: args[1],
                startSec: args[2],
            };

        case "duplicate_clips_bulk":
            return { payload: args[0] };

        case "replace_clip_source":
            return {
                clipIds: args[0],
                newSourcePath: args[1],
                replaceSameSource: args[2],
            };

        case "search_source_file_replacements":
            return {
                folderPath: args[0],
                clipIds: args[1],
                searchMode: args[2],
            };

        case "split_clip":
            return { clipId: args[0], splitSec: args[1] };

        case "split_clips_at":
            return { clipIds: args[0], splitSec: args[1] };

        case "close_track_gaps":
            return { trackId: args[0], fromSec: args[1] };

        case "analyze_clip_silence":
            return { clipIds: args[0], options: args[1] };

        case "remove_clip_silence":
            return { clipIds: args[0], options: args[1] };

        case "glue_clips":
            return { clipIds: args[0] };

        case "group_clips":
            return { clipIds: args[0] };

        case "ungroup_clips":
            return { clipIds: args[0] };

        case "toggle_group_disabled":
            return { groupId: args[0] };

        case "convert_clips_to_pitch_reference":
            return { clipIds: args[0] };

        case "update_pitch_reference":
            return { clipIds: args[0] };

        case "import_host_take_pitch":
        case "export_host_take_pitch":
            // `tolerant` 只给"批量作用域"用（见 `useHostPitchBridge`）：单条片段走
            // 时间轴右键时，映射不到宿主 take 必须**报错**而不是静默跳过 —— 用户点的是
            // 那一条，跳过它等于什么都没发生。
            return args[1] === undefined
                ? { clipIds: args[0] }
                : {
                      clipIds: args[0],
                      tolerant: (args[1] as { tolerant?: boolean }).tolerant === true,
                  };

        case "select_clip":
            return { clipId: args[0] };

        case "load_model":
            return { modelDir: args[0] };

        case "process_audio":
            return { audioPath: args[0] };

        case "set_pitch_shift":
            return { semitones: args[0] };

        case "save_synthesized":
            return { outputPath: args[0] };

        case "save_separated":
            return { outputDir: args[0] };

        case "export_audio_advanced":
            return { request: args[0] };

        case "preview_export_audio_plan":
            return { request: args[0] };

        case "quick_export_selected_clips":
            return { request: args[0] };

        case "set_metronome":
            return {
                enabled: args[0],
                gain: args[1],
                mode: args[2],
                accent: args[3],
                sound: args[4],
            };

        case "open_project":
            return {
                projectPath: args[0],
                ...(args[1] !== undefined ? { force: args[1] } : {}),
            };

        case "run_timed_auto_backup":
            return { pathTemplate: args[0] };

        case "set_project_base_scale":
            return { baseScale: args[0] };

        case "set_project_custom_scale":
            return { customScale: args[0] };

        case "set_project_timeline_settings":
            return {
                beatsPerBar: args[0],
                timeSignatureDenominator: args[1],
                gridSize: args[2],
            };

        case "set_project_stretch_settings":
            return {
                stretchAlgorithmOverride: args[0],
                hifiganMelStretchOverride: args[1],
            };

        case "set_project_notes":
            return { notesMarkdown: args[0] };

        case "save_project":
            return args[0] === undefined ? undefined : { notesMarkdown: args[0] };

        case "import_project":
            return {
                projectPath: args[0],
                ...(args[1] !== undefined ? { placeAtPlayhead: args[1] } : {}),
                ...(args[2] !== undefined ? { importTempoMap: args[2] } : {}),
            };

        case "copy_timeline_clips":
            return { clipIds: args[0] };

        case "copy_timeline_tracks":
            return { trackIds: args[0] };

        case "paste_timeline_clipboard":
            return args[0] === undefined ? undefined : { mode: args[0] };

        case "has_timeline_clipboard":
        case "clipboard_kind":
        case "has_reaper_clipboard":
        case "read_system_clipboard_object":
            return {};

        // 纯文本剪贴板：位置参数 → Tauri 命名参数。
        case "write_clipboard_text":
            return { text: args[0] };

        case "write_system_clipboard_object":
            return {
                payload: args[0],
                ...(args[1] !== undefined ? { textSummary: args[1] } : {}),
            };

        case "save_project_as":
            return {
                ...(args[0] !== undefined ? { notesMarkdown: args[0] } : {}),
                ...(args[1] !== undefined ? { format: args[1] } : {}),
            };

        case "pick_project_save_path":
            return {
                ...(args[0] !== undefined ? { format: args[0] } : {}),
                ...(args[1] !== undefined ? { defaultName: args[1] } : {}),
            };

        case "save_project_to_path":
            return {
                projectPath: args[0],
                ...(args[1] !== undefined ? { notesMarkdown: args[1] } : {}),
                ...(args[2] !== undefined ? { force: args[2] } : {}),
                ...(args[3] !== undefined ? { format: args[3] } : {}),
            };

        case "import_vocalshifter_project":
            return { vspPath: args[0] };

        case "import_reaper_project":
            return { rppPath: args[0] };

        case "paste_vocalshifter_clipboard":
            return {
                ...(args[0] !== undefined ? { selectionRanges: args[0] } : {}),
                ...(args[1] !== undefined ? { activeParam: args[1] } : {}),
            };

        case "paste_reaper_clipboard":
            return {
                ...(args[0] !== undefined ? { selectionStartFrame: args[0] } : {}),
                ...(args[1] !== undefined ? { selectionMaxFrames: args[1] } : {}),
            };

        case "open_audio_dialog_for_source":
            return { sourcePath: args[0], dialogTitle: args[1] };

        case "open_midi_dialog":
            return {};

        case "pick_midi_output_path":
            return {};

        case "save_output_to_location":
            return { path: args[0] };

        case "get_surface_insets":
            return {};

        case "set_system_bars":
            return { dark: args[0] === true };

        case "pick_files_bytes":
            return {
                extensions: args[0] ?? [],
                multiple: args[1] === true,
                ...(args[2] !== undefined ? { maxBytes: args[2] } : {}),
            };

        case "export_pitch_to_midi":
        case "preview_pitch_midi_export":
            return { request: args[0] };

        case "get_waveform_mipmap_binary":
            return { sourcePath: args[0], level: args[1] };

        case "preload_waveform_mipmap":
            return { sourcePath: args[0] };

        case "batch_get_waveform_mipmap":
            // levels 缺省传 null = 后端编码全部三级（旧行为）；批量预载传 [2]。
            return { sourcePaths: args[0], levels: args[1] ?? null };

        case "get_root_mix_waveform_peaks_segment":
        case "get_track_mix_waveform_peaks_segment":
            return {
                trackId: args[0],
                startSec: args[1],
                durationSec: args[2],
                columns: args[3],
            };

        case "convert_mix_param":
            return {
                trackId: args[0],
                from: args[1],
                ranges: args[2],
            };

        case "get_param_frames":
            return {
                trackId: args[0],
                param: args[1],
                startFrame: args[2],
                frameCount: args[3],
                stride: args[4],
                binary: args[5],
                // `withSentinel` 是 paramsApi.getParamFrames 的第 7 个位置参数，
                // 对应后端 `with_sentinel: Option<bool>`（edit_sentinel"未画帧"
                // 位图的开关）。漏映射会让 Tauri 侧永远收不到它，后端不返回
                // edit_sentinel，下游把缺失标志当 false，把"未画"帧物化成显式
                // 电平值（重分析后响度/基线漂移）。与 binary 同一类漏映射。
                ...(args[6] !== undefined ? { withSentinel: args[6] } : {}),
            };

        case "set_param_frames":
            return {
                trackId: args[0],
                param: args[1],
                startFrame: args[2],
                values: args[3],
                checkpoint: args[4],
                // `present` 是 paramsApi.setParamFrames 的第 6 个位置参数（显式编辑
                // 位图）。漏映射会让后端把整段数组当成"用户改过的每一帧"——
                // 未编辑帧被烘成显式编辑，之后分析更新 / 几何变化都不再跟随基线。
                ...(args[5] !== undefined ? { present: args[5] } : {}),
            };

        case "restore_param_frames":
            return {
                trackId: args[0],
                param: args[1],
                startFrame: args[2],
                frameCount: args[3],
                checkpoint: args[4],
            };

        case "stretch_track_linked_params":
            return {
                trackId: args[0],
                mappings: args[1],
                checkpoint: args[2],
            };

        case "get_static_param":
            return {
                trackId: args[0],
                param: args[1],
            };

        case "set_static_param":
            return {
                trackId: args[0],
                param: args[1],
                value: args[2],
                checkpoint: args[3],
            };

        case "list_directory":
            return {
                dirPath: args[0],
                // 条件展开：不传 options 时后端走默认（不列出隐藏项）。
                ...(args[1] !== undefined ? { options: args[1] } : {}),
            };

        case "create_directory":
            return { parentDir: args[0], name: args[1] };

        case "rename_path":
            return { path: args[0], newName: args[1] };

        case "delete_paths":
            return { paths: args[0], permanent: args[1] ?? false };

        case "get_audio_file_info":
            return { filePath: args[0] };

        case "get_media_audio_streams":
            return { filePath: args[0] };

        case "read_audio_preview":
            return {
                filePath: args[0],
                ...(args[1] !== undefined ? { maxFrames: args[1] } : {}),
            };

        case "voicebank_scan":
            return { directory: args[0] };
        case "voicebank_save":
            return {
                directory: args[0],
                phraseId: args[1],
                document: args[2],
                expectedLibraryRevision: args[3],
            };
        case "voicebank_audio":
            return { path: args[0] };
        case "voicebank_import":
            return {
                parts: args[0],
                trackId: args[1],
                target: args[2],
                advance: args[3],
                previousClipId: args[4] ?? null,
                advanceTo: args[5] ?? null,
            };

        case "search_files_recursive":
            return {
                dirPath: args[0],
                query: args[1],
                // 条件展开：老后端不认这个字段，未传时就不要凭空造一个 undefined。
                ...(args[2] !== undefined ? { options: args[2] } : {}),
            };

        case "stat_paths":
            return { paths: args[0] };

        case "collect_folder_media":
            return {
                dirs: args[0],
                ...(args[1] !== undefined ? { options: args[1] } : {}),
            };

        case "add_track_tree":
            return { nodes: args[0], insertIndex: args[1] ?? null };

        case "transliterate":
            return {
                texts: args[0],
                ...(args[1] !== undefined ? { options: args[1] } : {}),
            };

        case "get_processor_params":
            return { algo: args[0] };

        case "get_midi_tracks":
            return {
                midiPath: args[0],
                ...(args[1] != null ? { clipboardGuid: args[1] } : {}),
            };

        case "import_midi_to_pitch":
            return {
                midiPath: args[0],
                ...(args[1] !== undefined ? { trackIndices: args[1] } : {}),
                ...(args[2] !== undefined ? { selectionRanges: args[2] } : {}),
                ...(args[3] !== undefined ? { fillGaps: args[3] } : {}),
                ...(args[4] !== undefined ? { noteBpmMode: args[4] } : {}),
                ...(args[5] !== undefined ? { specifiedBpm: args[5] } : {}),
                ...(args[6] !== undefined ? { importMidiBpmAsProject: args[6] } : {}),
                ...(args[7] != null ? { clipboardGuid: args[7] } : {}),
                ...(args[8] !== undefined ? { closeLeadingGap: args[8] } : {}),
            };

        case "import_midi_as_clip":
            return {
                midiPath: args[0],
                ...(args[1] !== undefined ? { trackIndices: args[1] } : {}),
                ...(args[2] !== undefined ? { trackId: args[2] } : {}),
                ...(args[3] !== undefined ? { startSec: args[3] } : {}),
                ...(args[4] !== undefined ? { fillGaps: args[4] } : {}),
                ...(args[5] !== undefined ? { multiTrackMerge: args[5] } : {}),
                ...(args[6] !== undefined ? { noteBpmMode: args[6] } : {}),
                ...(args[7] !== undefined ? { specifiedBpm: args[7] } : {}),
                ...(args[8] !== undefined ? { importMidiBpmAsProject: args[8] } : {}),
                ...(args[9] != null ? { clipboardGuid: args[9] } : {}),
                ...(args[10] !== undefined ? { closeLeadingGap: args[10] } : {}),
                ...(args[11] !== undefined ? { importMidiAsTempoMap: args[11] } : {}),
                ...(args[12] !== undefined ? { importMidiTempo: args[12] } : {}),
                ...(args[13] !== undefined ? { importMidiTimeSignature: args[13] } : {}),
                ...(args[14] !== undefined ? { importMidiKeySignature: args[14] } : {}),
            };

        case "import_midi_as_take":
            return {
                midiPath: args[0],
                ...(args[1] !== undefined ? { trackIndices: args[1] } : {}),
                ...(args[2] !== undefined ? { trackId: args[2] } : {}),
                ...(args[3] !== undefined ? { startSec: args[3] } : {}),
                ...(args[4] !== undefined ? { multiTrackMerge: args[4] } : {}),
                ...(args[5] !== undefined ? { noteBpmMode: args[5] } : {}),
                ...(args[6] !== undefined ? { specifiedBpm: args[6] } : {}),
                ...(args[7] !== undefined ? { importMidiBpmAsProject: args[7] } : {}),
                ...(args[8] != null ? { clipboardGuid: args[8] } : {}),
                ...(args[9] !== undefined ? { closeLeadingGap: args[9] } : {}),
                ...(args[10] !== undefined ? { midiPitchSource: args[10] } : {}),
                ...(args[11] !== undefined ? { importMidiAsTempoMap: args[11] } : {}),
                ...(args[12] !== undefined ? { importMidiTempo: args[12] } : {}),
                ...(args[13] !== undefined ? { importMidiTimeSignature: args[13] } : {}),
                ...(args[14] !== undefined ? { importMidiKeySignature: args[14] } : {}),
            };

        case "import_midi_as_host_take":
            return {
                midiPath: args[0],
                ...(args[1] !== undefined ? { trackIndices: args[1] } : {}),
                ...(args[2] !== undefined ? { trackId: args[2] } : {}),
                ...(args[3] !== undefined ? { startSec: args[3] } : {}),
                ...(args[4] !== undefined ? { multiTrackMerge: args[4] } : {}),
                ...(args[5] !== undefined ? { noteBpmMode: args[5] } : {}),
                ...(args[6] !== undefined ? { specifiedBpm: args[6] } : {}),
                ...(args[7] !== undefined ? { importMidiBpmAsProject: args[7] } : {}),
                ...(args[8] != null ? { clipboardGuid: args[8] } : {}),
                ...(args[9] !== undefined ? { closeLeadingGap: args[9] } : {}),
                ...(args[10] !== undefined ? { midiPitchSource: args[10] } : {}),
                ...(args[11] !== undefined ? { importMidiAsTempoMap: args[11] } : {}),
                ...(args[12] !== undefined ? { importMidiTempo: args[12] } : {}),
                ...(args[13] !== undefined ? { importMidiTimeSignature: args[13] } : {}),
                ...(args[14] !== undefined ? { importMidiKeySignature: args[14] } : {}),
            };

        case "read_midi_file_notes":
            return {
                path: args[0],
                ...(args[1] !== undefined ? { fallbackBpm: args[1] } : {}),
            };

        case "read_midi_file_summary":
            // 拖放伪影只需要摘要：参数与 `read_midi_file_notes` 同形（路径 + 回退速度）。
            return {
                path: args[0],
                ...(args[1] != null ? { fallbackBpm: args[1] } : {}),
            };

        case "bake_midi_pitch_source":
            // 整个请求体原样透传：后端收一个 serde 结构。
            return { request: args[0] };

        case "set_midi_pitch_source":
            // 唯一请求形状：clipId / takeId / update / keepIndices / expectedContentHash。
            // keepIndices 与 expectedContentHash 是**顶层字段**，不是 update 的私货 ——
            // 后端只认这一种，避免两套形状各自返回 ok:true。
            return {
                clipId: args[0],
                takeId: args[1] ?? null,
                update: args[2],
                ...(args[3] !== undefined ? { keepIndices: args[3] } : {}),
                ...(args[4] !== undefined ? { expectedContentHash: args[4] } : {}),
            };

        case "attach_midi_pitch_source":
            /*
             * 取自 MIDI 片段：目标片段 + 源片段 + 源 take + 规则。
             *
             * 【options 必须显式传】后端对缺省值走 `unwrap_or_default()`，省略会把
             * 目标 take 现有的通道掩码与压平方式重置为出厂默认。调用方应先打开设置
             * 窗口，把用户确认的那份 options 一并传来。
             */
            return {
                clipId: args[0],
                sourceClipId: args[1],
                takeId: args[2] ?? null,
                ...(args[3] != null ? { options: args[3] } : {}),
            };

        case "set_midi_preview":
            return {
                clipId: args[0],
                takeId: args[1] ?? null,
                enabled: args[2],
                ...(args[3] !== undefined ? { gainDb: args[3] } : {}),
                ...(args[4] !== undefined ? { timbre: args[4] } : {}),
                ...(args[5] !== undefined ? { polyphony: args[5] } : {}),
                ...(args[6] !== undefined ? { channels: args[6] } : {}),
            };

        case "get_midi_take":
            return { clipId: args[0], takeId: args[1] ?? null };

        case "edit_midi_take":
            return { clipId: args[0], takeId: args[1] ?? null, patch: args[2] };

        case "create_midi_clip":
        case "create_midi_item":
            // 整个请求体原样透传：`init`（第一笔内容）是一个可选的结构，逐字段
            // 拆开只会让"新增一个字段"变成"两个文件各改一处、漏一处静默丢数据"。
            return args[0] as BuildArgsResult;

        case "replace_midi_take":
            return {
                clipId: args[0],
                midiPath: args[1],
                trackIndices: args[2],
                ...(args[3] !== undefined ? { noteBpmMode: args[3] } : {}),
                ...(args[4] !== undefined ? { specifiedBpm: args[4] } : {}),
                ...(args[5] !== undefined ? { importMidiBpmAsProject: args[5] } : {}),
                ...(args[6] != null ? { clipboardGuid: args[6] } : {}),
                ...(args[7] !== undefined ? { closeLeadingGap: args[7] } : {}),
                ...(args[8] !== undefined ? { multiTrackMerge: args[8] } : {}),
            };

        case "split_midi_clip_tracks":
            return { clipId: args[0], trackIndices: args[1] ?? [] };

        case "export_midi_take":
            // 第三个参数 = "只导出这些下标"（省略 / null = 整条）。
            return {
                clipId: args[0],
                outputPath: args[1],
                ...(args[2] != null ? { noteIndices: args[2] } : {}),
            };

        case "copy_midi_take":
            return { clipId: args[0], takeId: args[1] ?? null };

        case "copy_midi_notes":
            return {
                clipId: args[0],
                takeId: args[1] ?? null,
                indices: args[2] ?? [],
            };

        case "paste_midi_notes":
            return { fallbackBpm: args[0] ?? null };

        case "open_host_midi_editor":
            return { clipId: args[0] };

        case "replace_midi_host_take":
            return {
                clipId: args[0],
                midiPath: args[1],
                trackIndices: args[2],
                ...(args[3] != null ? { clipboardGuid: args[3] } : {}),
                ...(args[4] !== undefined ? { noteBpmMode: args[4] } : {}),
                ...(args[5] !== undefined ? { specifiedBpm: args[5] } : {}),
                ...(args[6] !== undefined ? { importBpmAsProject: args[6] } : {}),
                ...(args[7] !== undefined ? { closeLeadingGap: args[7] } : {}),
            };

        case "set_timeline_tempo_map":
            return { tempoMap: args[0] };

        case "replace_midi_clip_data":
            return {
                clipId: args[0],
                midiPath: args[1],
                ...(args[2] !== undefined ? { trackIndices: args[2] } : {}),
                ...(args[3] !== undefined ? { fillGaps: args[3] } : {}),
                ...(args[4] !== undefined ? { noteBpmMode: args[4] } : {}),
                ...(args[5] !== undefined ? { specifiedBpm: args[5] } : {}),
                ...(args[6] !== undefined ? { importMidiBpmAsProject: args[6] } : {}),
                ...(args[7] != null ? { clipboardGuid: args[7] } : {}),
                ...(args[8] !== undefined ? { closeLeadingGap: args[8] } : {}),
            };

        case "save_ui_settings":
            return args[0] as Record<string, unknown>;

        // 前端偏好（原 localStorage 的 `hifishifter.*` 键）：与 `save_ui_settings`
        // 同形，位置参数已经是一个对象。
        case "ui_kv_put":
        case "ui_kv_delete":
            return args[0] as Record<string, unknown>;

        case "save_auto_backup_settings":
            return { settings: args[0] };

        case "save_recording_settings":
            return { settings: args[0] };

        case "start_recording":
            return { startSec: args[0] };

        case "begin_undo_group":
            // 可选 label（语言无关的操作 key）：批量导入等场景给出更准确的名字。
            return args[0] === undefined ? undefined : { label: args[0] };

        case "history_seek":
            return { position: args[0] };

        case "history_step":
            // 【只接受 ±1 的意图】命令本身不带"目标位置"：目标由后端按当前位置算，
            // 于是"前端算错一步"这类错位不可能发生。
            return { delta: args[0] };

        case "record_param_selection_step":
            // 「边缘拉伸」手势的选区快照：登记到当前那一步历史记录上
            // （撤销/重做时由后端随载荷带回，见 state.rs 的说明）。
            return { before: args[0], after: args[1] };

        case "set_project_save_undo_history":
            return { enabled: args[0] };

        case "end_undo_group":
            return undefined;

        case "clear_render_cache":
            return {
                scope: args[0],
                ...(args[1] !== undefined ? { days: args[1] } : {}),
            };

        case "get_render_cache_stats":
        case "open_render_cache_dir":
            return {};

        case "reveal_export_paths":
            return { paths: args[0] };

        // ── 文件浏览器（系统集成）──
        case "reveal_paths_in_file_manager":
            return { paths: args[0] };

        case "open_path_with_default_app":
            return { path: args[0] };

        // ── 记事本（附件 / 剪贴板暂存 / 导出）──
        case "notebook_put_asset":
            return {
                assetId: args[0],
                kind: args[1],
                ext: args[2],
                mime: args[3] ?? null,
                dataBase64: args[4],
                meta: args[5] ?? null,
            };

        case "notebook_read_asset":
        case "notebook_remove_asset":
            return { assetId: args[0] };

        case "notebook_read_file_base64":
            return {
                path: args[0],
                ...(args[1] !== undefined ? { maxBytes: args[1] } : {}),
            };

        case "notebook_write_clipboard_payload":
            return {
                payloadBase64: args[0],
                textSummary: args[1] ?? null,
            };

        case "notebook_export_document":
            return {
                suggestedName: args[0],
                extension: args[1],
                content: args[2],
            };

        case "notebook_save_asset_as":
            return {
                assetId: args[0],
                suggestedName: args[1] ?? null,
            };

        case "export_diagnostics":
            return {
                outputPath: args[0],
                ...(args[1] !== undefined ? { frontendSettings: args[1] } : {}),
            };

        case "pick_diagnostics_output_path":
            // 保存对话框标题由前端按当前语言传入（与 open_audio_dialog_for_source
            // 的 dialog_title 同一约定）；后端空串时回退系统默认标题。
            return { dialogTitle: args[0] ?? null };

        case "export_layout_json":
            return { json: args[0] };

        case "export_theme_json":
            return { json: args[0], defaultFileName: args[1] };

        case "export_vibrato_presets_json":
            return { json: args[0], defaultFileName: args[1] };

        case "log_frontend_error":
            return { message: args[0], detail: args[1] ?? null };

        // ── Capture（仅插件形态）─────────────────────────────────────────
        // 【为什么带参的两条在这里显式登记】`capture_delete_take` 与
        // `capture_set_options` 是仅有的携带参数的 Capture 命令；其余四条无参，
        // 登记在下方 `NO_ARG_COMMANDS`。不登记就会返回 `__unwired`，前端乐观更新
        // 生效而后端从未收到 —— 这条静默分叉在本仓已发生过三次。
        case "capture_delete_take":
            return { takeId: args[0] };

        case "capture_set_options":
            // 补丁是逐字段的：只传用户改过的键，后端按字段覆盖。
            return { ...(args[0] as Record<string, unknown> | undefined) };

        // ── 宿主专属快捷键的让路（仅插件形态；见 `services/hostKeyRelay.ts`）─────
        // 【为什么两条都要显式登记】`host_key_relay` 带三个位置参数，
        // `host_key_owned_set` 带一个数组。漏登记会返回 `__unwired` 并直接 throw ——
        // 而这里的失败是**静默**的（用户只看到"按了没反应"），正是本仓反复吃过的那类。
        // 【为什么把修饰位摊平】原生侧按 `{ code, ctrl, shift, alt, meta }` 解析
        // （`host_key_relay/strokes.rs` 的 `Stroke::from_json`）。此前这里把修饰位
        // 包在 `mods` 里，而解析器只读平铺字段 —— 于是**每一个**修饰位都被读成 false。
        // 上一轮只外送裸键，这个错误因此一直不可见；放开组合键之后它会立刻变成
        // 「宿主收到的是没按 Ctrl 的 S」。
        case "host_key_relay":
            return {
                code: args[0],
                action: args[1],
                ...((args[2] ?? {}) as Record<string, unknown>),
            };

        case "host_key_owned_set":
            return { strokes: args[0] };

        // 帮助菜单的四档日志详细程度：唯一的新增带参命令。
        case "set_log_settings":
            return { verbosity: args[0] };

        // 增益试听：调用点传的是单个命名参数对象（gestureId / seq / targets）。
        case "set_gain_preview":
        case "clear_gain_preview":
            return { ...((args[0] ?? {}) as Record<string, unknown>) };

        default:
            // 无参命令白名单：不携带参数的命令在此统一登记（invoke 时以空
            // args 对象调用，与无 args 调用在 Tauri 侧等价）。新命令若携带
            // 参数，必须在上方 switch 显式登记位置参数 → 命名参数的映射，
            // 否则 buildTauriArgs 返回 __unwired、invoke 直接 throw ——
            // 这曾三次造成"前端乐观更新生效、后端调用从未到达"的静默分叉
            // （take 命令族、set_clip_take_reversed、set_clip_take_channel_mode）。
            // invoke.wiring.test.ts 会扫描全部调用点做穷举防回归。
            if (NO_ARG_COMMANDS.has(method)) return {};
            return { __unwired: true };
    }
}

/**
 * 无参命令白名单（不携带任何位置参数的 Tauri 命令）。
 * 新增无参命令时在此登记；新增带参命令必须在 switch 中登记映射。
 */
const NO_ARG_COMMANDS: ReadonlySet<string> = new Set([
    // Capture 的无参命令（仅插件形态；见 `capture/commands.rs`）。
    "capture_status",
    "capture_start",
    "capture_stop",
    "capture_cancel",
    "capture_clear",
    "reset_capture_arrangement",
    // 前端就绪握手（无参）。
    "mark_frontend_ready",
    "plugin_get_apply_state",
    "plugin_health",
    "plugin_mcp_status",
    "plugin_mcp_enable",
    "plugin_mcp_disable",
    "plugin_mcp_test_connection",
    "plugin_mcp_undo_last_agent_step",
    "plugin_mcp_guide_info",
    "plugin_mcp_open_docs",
    // 插件形态页面首句话（仅走 PluginHost 桥，见 App.tsx 的 plugin_ready effect；
    // 后端 protocol::PAGE_READY）。同样无参。
    "plugin_ready",
    // 插件形态的 UI 就绪信号（无参，见 mount.tsx；后端 client.rs 的
    // plugin_ui_ready 分支）。此前漏登记，靠 invoke 的"零参 __unwired 兜底"
    // 恰好不炸，但违反布线纪律，且带参调用会直接抛 method not wired yet。
    "plugin_ui_ready",
    "host_link_submit",
    "host_link_release",
    // 插件侧的宿主链接命令（仅插件形态；与 `host_link_list/open/refresh` 同名不同通道）。
    "host_link_export",
    "host_link_status",
    "cancel_background_render",
    "cancel_export_audio",
    // 注意：clipboard_kind / has_timeline_clipboard / has_reaper_clipboard /
    // read_system_clipboard_object 不在此登记 —— 它们在 switch 里以一组
    // case 返回 {}（剪贴板一族聚在一起可读）。双份登记是死条目：switch
    // 先命中，Set 里的条目永远轮不到，两处事实源迟早漂移。
    "check_source_files_changed",
    "clear_waveform_cache",
    "close_window",
    "consume_startup_project_path",
    "create_host_track",
    "get_about_info",
    "get_mcp_status",
    "get_mcp_view",
    "test_mcp_connection",
    "get_mcp_guide_info",
    "get_project_meta",
    "get_auto_backup_settings",
    "get_dml_adapters",
    "get_export_audio_defaults",
    "get_gpu_devices",
    "get_history_state",
    "get_log_settings",
    "get_onnx_diagnostic",
    "get_onnx_status",
    "get_pitch_analysis_progress",
    "get_syllable_analysis_progress",
    "get_pitch_midi_export_progress",
    "cancel_pitch_midi_export",
    "get_playback_state",
    "get_recording_apps",
    "get_recording_devices",
    "get_recording_settings",
    "get_recording_state",
    "get_runtime_info",
    // 形态剖面（能力表）。前端在挂载之前拉一次，见 `services/surfaceProfileStore.ts`。
    "get_surface_profile",
    "get_timeline_state",
    "get_ui_settings",
    "ui_kv_dump",
    "get_vslib_status",
    // 把键盘焦点交还宿主（仅插件形态；无参）。与 host_key_relay 一族同处
    // `editor/webview.rs` 的视图层分发。
    "host_key_focus",
    "import_project_dialog",
    "load_default_model",
    "new_project",
    "notebook_list_assets",
    "notebook_prune_assets",
    "notebook_read_clipboard_image",
    "notebook_read_clipboard_payload",
    "seal_project_notes_history",
    "open_audio_dialog",
    "open_audio_dialog_multi",
    "open_log_folder",
    "open_midi_dialog",
    "pick_output_path",
    "open_project_dialog",
    "open_reaper_dialog",
    "open_vocalshifter_dialog",
    "pick_directory",
    "pick_midi_output_path",
    "ping",
    // 播放从**引擎当前位置**起播：命令本身不再携带起播点（起播点是引擎事实，
    // 见 commands/playback.rs 的 resolve_play_start_sec），因此是无参命令。
    "play_original",
    "run_vocoder_benchmark",
    "start_background_render",
    "stop_audio",
    "stop_recording",
    "synthesize",
]);

export async function invoke<T>(method: string, ...args: unknown[]): Promise<T> {
    const plugin = getPluginHost();
    if (plugin) {
        // 会话终态 ⇒ **本地失败**，不跨 IPC。
        //
        // 【为什么必须在最前面】终态是会话级事实：再问一万次也一样。此前每个调用点
        // 各自重试，实测在 Cubase 上把同一个终态错误问了 750 次，每次都跨一次 IPC 并
        // 序列化整条错误对象（含最长 4000 字符的栈）。闸门把这条通路整条关掉。
        const ended = sessionTerminal();
        if (ended) {
            throw new BackendInvokeError({
                mode: "plugin",
                method,
                args,
                cause: new Error(ended.message),
                kind: "terminal",
                code: ended.code,
            });
        }
        const mapped = buildTauriArgs(method, args);
        if (mapped && "__unwired" in mapped && args.length > 0) {
            throw new Error(
                `Plugin backend: method not wired yet: ${method} (args: ${args.length})`,
            );
        }
        const named = mapped && "__unwired" in mapped ? undefined : mapped;
        try {
            return await plugin.invoke<T>(method, named);
        } catch (cause) {
            reportFrontendError(`Invoke failed: ${method}`, cause);
            // 后端的分类随回执传来；轮询方据此决定"停止重试"还是"稍后再来"。
            const kind = cause instanceof PluginInvokeError ? cause.kind : "transient";
            const code = cause instanceof PluginInvokeError ? cause.code : null;
            // 终态一次判定、全局生效：置位后所有后续插件调用本地失败，所有轮询停止。
            if (kind === "terminal") {
                markBackendTerminal(cause instanceof Error ? cause.message : String(cause), code);
            }
            throw new BackendInvokeError({
                mode: "plugin",
                method,
                args: named,
                cause,
                kind,
                code,
            });
        }
    }
    const tauriInvoke = getTauriInvoke();
    if (tauriInvoke) {
        const invokeArgs = buildTauriArgs(method, args);
        if (invokeArgs && "__unwired" in invokeArgs) {
            if (args.length > 0) {
                throw new Error(
                    `Tauri backend: method not wired yet: ${method} (args: ${args.length})`,
                );
            }
            try {
                return await tauriInvoke<T>(method);
            } catch (err) {
                frontendLog("error", "Tauri invoke failed", { method, err });
                reportFrontendError(`Invoke failed: ${method}`, err);
                const cause = err instanceof Error ? err : new Error(String(err));
                throw new BackendInvokeError({
                    mode: "tauri",
                    method,
                    cause,
                });
            }
        }

        try {
            return await tauriInvoke<T>(method, invokeArgs);
        } catch (err) {
            frontendLog("error", "Tauri invoke failed", { method, invokeArgs, err });
            reportFrontendError(`Invoke failed: ${method}`, err);
            const cause = err instanceof Error ? err : new Error(String(err));
            throw new BackendInvokeError({
                mode: "tauri",
                method,
                args: invokeArgs,
                cause,
            });
        }
    }

    const api = (await waitForPyWebviewApi(1500)) ?? null;
    if (!api || typeof api[method] !== "function") {
        throw new BackendInvokeError({
            mode: "pywebview",
            method,
            args,
            cause: new Error("Python API not available"),
        });
    }

    try {
        return (await api[method](...args)) as T;
    } catch (err) {
        frontendLog("error", "pywebview api call failed", { method, args, err });
        // 与 Tauri 分支同口径：失败也上报前端诊断日志（pywebview 模式下
        // BackendInvokeError 只剩 message，原始 cause 不落盘就丢了）。
        reportFrontendError(`Invoke failed: ${method}`, err);
        const cause = err instanceof Error ? err : new Error(String(err));
        throw new BackendInvokeError({
            mode: "pywebview",
            method,
            args,
            cause,
        });
    }
}
