import {
    Suspense,
    lazy,
    useCallback,
    useEffect,
    useMemo,
    useRef,
    useState,
    useSyncExternalStore,
    type ReactNode,
} from "react";
import { Flex, Button } from "@radix-ui/themes";
import { MenuBar } from "./components/layout/MenuBar";
import { ActionBar } from "./components/layout/ActionBar";
import { ToolbarStrip } from "./components/layout/toolbar/ToolbarStrip";
import { HostLinkPanel } from "./features/hostLink/HostLinkPanel";
import { HostAudioNotice } from "./features/ara/HostAudioNotice";
import { useSyllableAnalysisEvents } from "./features/session/useSyllableAnalysisEvents";
import { PluginApplyStatus } from "./features/ara/PluginApplyStatus";
import { CaptureHostLinkExportControl } from "./features/hostLink/HostLinkExportControl";
import { getPluginApplySnapshot, subscribePluginApply } from "./features/ara/pluginApplyStore";
import { listen as listenHostEvent } from "./services/hostEvents";
import {
    transportPushed,
    type TransportSample,
} from "./features/session/sessionSlice/extraReducers/transport";
import { getPluginHost } from "./services/pluginHost";
import {
    completePendingImport,
    importAudioAtPosition,
    importMultipleAudioAtPosition,
} from "./features/session/thunks/importThunks";
import { getSessionGateSnapshot, subscribeSessionGate } from "./services/sessionGate";
import {
    isPluginMode,
    capabilityDeniedText,
    pluginAllowsAction,
    pluginAllowsEditChannel,
} from "./services/hostCapabilities";
import { loadStandaloneWindowApi } from "./services/hostWindow";
const TimelinePanel = lazy(() =>
    import("./components/layout/TimelinePanel").then((module) => ({
        default: module.TimelinePanel,
    })),
);
const PianoRollPanel = lazy(() =>
    import("./components/layout/PianoRollPanel").then((module) => ({
        default: module.PianoRollPanel,
    })),
);
import { useAppDispatch, useAppSelector } from "./app/hooks";
import {
    runSaveAsFormatAction,
    saveProjectAsWithLastFormat,
} from "./features/session/saveProjectCommands";
import { useSaveProjectAsNotice } from "./features/session/useSaveProjectAsNotice";
import { useSaveVersionConflictActions } from "./features/session/useSaveVersionConflictActions";
import { webApi } from "./services/webviewApi";
import { settingsApi } from "./services/api/settings";
import { fileBrowserApi } from "./services/api/fileBrowser";
import { clipboardErrorKey } from "./utils/clipboardError";
import { resolveStatusText } from "./utils/statusText";
import {
    closeVocalShifterSkippedFilesDialog,
    closeReaperSkippedFilesDialog,
    closeSaveVersionConflictDialog,
    fetchTimeline,
    refreshRuntime,
    loadUiSettings,
    syncPlaybackState,
    stopAudioPlayback,
    playOriginal,
    updateMetronome,
    undoRemote,
    redoRemote,
    newProjectRemote,
    openProjectFromDialog,
    openProjectFromPath,
    openProjectFromPathForced,
    pickProjectToImport,
    importProjectFromPath,
    openVocalShifterFromPath,
    openVocalShifterFromDialog,
    openReaperFromPath,
    openReaperFromDialog,
    importAudioFromPath,
    saveProjectRemote,
    importStalled,
    setTrackMeters,
    setVslibAvailable,
    setPlaybackRenderingState,
    checkpointHistory,
    addTrackRemote,
    duplicateTrackRemote,
    removeTrackRemote,
    replaceClipSourceRemote,
    setTrackStateRemote,
    cycleDragDirection,
    persistUiSettings,
} from "./features/session/sessionSlice";
import { resolveTransportShortcutCommand } from "./features/session/transportShortcuts";
import { resolveDragDirectionTool } from "./features/session/dragDirection";
import * as toolModeThunks from "./features/session/thunks/toolModeThunks";
import { useI18n } from "./i18n/I18nProvider";
import { useClipPitchDataListener } from "./hooks/useClipPitchDataListener";
import { useHistoryStateListener } from "./hooks/useHistoryStateListener";
import { useBrowserDefaultGuards } from "./hooks/useBrowserDefaultGuards";
import { PitchAnalysisProvider } from "./contexts/PitchAnalysisContext";
import { PitchAnalysisStatusChip } from "./components/layout/PitchAnalysisStatusChip";
import { ParamDataLoadingChip } from "./components/layout/ParamDataLoadingChip";
import { AppStatusProgressChips } from "./components/layout/AppStatusProgressChips";
import { ParamBlockAnalysisStatus } from "./components/layout/pianoRoll/panel/ParamBlockAnalysisStatus";
import { ParamBlockFeedbackChip } from "./components/layout/pianoRoll/panel/ParamBlockFeedbackChip";
import { PlayheadTimeReadoutSlot } from "./components/layout/transport/PlayheadTimeReadoutSlot";
import { appStatusProgressBus } from "./utils/appStatusProgressBus";
const FileBrowserPanel = lazy(() =>
    import("./components/layout/FileBrowserPanel").then((module) => ({
        default: module.FileBrowserPanel,
    })),
);
const AppearanceSettingsPanel = lazy(() =>
    import("./components/layout/AppearanceSettingsPanel").then((module) => ({
        default: module.AppearanceSettingsPanel,
    })),
);
import { UndoHistoryPanel } from "./components/layout/UndoHistoryPanel";
import { DockRoot } from "./components/dock/DockRoot";
import { AppChrome } from "./shell/AppChrome";
import { DesktopChrome } from "./shell/DesktopChrome";
import { registerBuiltinPanels } from "./components/dock/registerBuiltinPanels";
import { attachBuiltinPanelComponents } from "./components/dock/attachBuiltinPanelComponents";
import {
    PANEL_HOST_LINK,
    PANEL_FILE_BROWSER,
    PANEL_NOTEBOOK,
    PANEL_PARAM_EDITOR,
    PANEL_TIMELINE,
    PANEL_UNDO_HISTORY,
    PANEL_APPEARANCE,
} from "./components/dock/registerBuiltinPanels";
import { setPanelRenderer } from "./features/dock/panelRenderer";
import {
    addEmptyPanel,
    cycleFocus,
    dissolvePanelCommand,
    maximizeActive,
    toggleFloatActive,
} from "./features/dock/dockApi";
import { hydrateDock } from "./features/dock/dockSlice";
import {
    finalizeDockHydration,
    loadDockSettings,
    persistDockSettings,
} from "./features/dock/dockThunks";

// 面板注册必须在首次渲染前完成：布局归一化要按注册表判定"这个面板还在不在"。
registerBuiltinPanels();
attachBuiltinPanelComponents();

// 记事本按需加载：TipTap/ProseMirror/Turndown 加起来几百 KB，只有真正打开
// 记事本时才需要 —— 静态导入会把这些全塞进首屏主包。
const NotebookPanel = lazy(() =>
    import("./components/layout/notebook/NotebookPanel").then((module) => ({
        default: module.NotebookPanel,
    })),
);
// 记事本自带的错误边界与按需加载放在一起：动态 chunk 加载失败或模块求值抛错
// 都由它兜住，不会把整个窗口打空（根级 ErrorBoundary 在 mount.tsx 的 AppRootErrorBoundary）。
const NotebookErrorBoundary = lazy(() =>
    import("./components/layout/notebook/NotebookErrorBoundary").then((module) => ({
        default: module.NotebookErrorBoundary,
    })),
);
import { ImportProjectDialog } from "./components/layout/ImportProjectDialog";
import { AppDialog } from "./ui/Dialog";
import { useFrameCommitter, useWheelStepAccumulator } from "./ui/useFrameCommit";
import { useNonPassiveWheel } from "./utils/useNonPassiveWheel";
import { AppStatusChip } from "./ui";
import type { AppStatusTone } from "./ui/StatusChip";
import { QuickSearchPopup } from "./components/layout/QuickSearchPopup";
import { FolderImportHost } from "./components/layout/FolderImportHost";
import { useKeybindings } from "./features/keybindings/useKeybindings";
import { selectMergedKeybindings } from "./features/keybindings/keybindingsSlice";
import { beginHoldRepeat } from "./features/keybindings/holdRepeat";
import { ProjectLibrarySheet } from "./components/layout/ProjectLibrarySheet";
import { useEditTelemetryFlush } from "./shell/useEditTelemetryFlush";
import { appForm } from "./services/hostDetect";
import {
    DEFAULT_DISPATCH,
    MOBILE_DISPATCH,
    type ActionDispatchContext,
} from "./features/keybindings/dispatchContext";
import {
    ACTION_TO_EDIT_OP,
    PARAM_BLOCK_ACTION_TO_OP,
    resolveCopyCutRoute,
    resolveEditOpRoute,
    resolveParamBlockEditChannel,
    resolvePasteRoute,
    type EditOpChannel,
} from "./features/keybindings/focusRouting";
import {
    installFocusSurfaceTracking,
    getActiveSurface,
    type EditSurfaceId,
} from "./features/uiFocus/focusSurface";
import {
    installWindowEventBridge,
    KEYBINDING_ACTION_EVENT,
} from "./features/dock/windowEventBridge";
import { installTimelineViewportBridge } from "./utils/timelineViewportBridge";
import { setActiveEditorWindow } from "./features/session/interactionSlice";
import {
    classifyHostKeyRelay,
    collectOwnedStrokes,
    handKeyboardToHost,
    hostKeyRelayEnv,
    publishOwnedStrokes,
    relayHostKey,
    type HostKeyStroke,
} from "./services/hostKeyRelay";
import { subscribeEditorRouteNotice } from "./services/editorRoute";
import type { ActionId } from "./features/keybindings/types";
import { store } from "./app/store";
import { resolveRootTrackId, computeInsertBelowPlacement } from "./features/session/trackUtils";
import { getParamShiftStep } from "./components/layout/pianoRoll/paramShiftStep";
import { resolveParamShiftIntent } from "./features/keybindings/paramShiftActions";
import { isSelectionParamEditInFlight } from "./features/session/selectionEditInFlight";
import { trackNameForMedia } from "./features/session/mediaTrackName";
import { runConfirmedExitClose } from "./confirmedExitClose";
import { createWindowCloseGuard } from "./windowCloseGuard";
import { paramsApi } from "./services/api";
import { coreApi } from "./services/api/core";
import type { SourceFileChange, SourceFileMatchCandidate } from "./services/api/timeline";
import { waveformMipmapStore } from "./utils/waveformMipmapStore";
import { projectApi, type AutoBackupSettings } from "./services/api/project";
import type { ParamFramesPayload, ProcessorParamDescriptor } from "./types/api";
import {
    IMPORT_MIDI_PATH_EVENT,
    IMPORT_PROJECT_PICK_EVENT,
    OPEN_PROJECT_PATH_EVENT,
    detectExternalActionKindFromPath,
    type ExternalFileActionDetail,
    type ExternalFileActionKind,
    type ImportMidiRequestDetail,
} from "./features/session/projectOpenEvents";
import { useExternalProjectOpen } from "./features/session/useExternalProjectOpen";
import type { MessageKey } from "./i18n/messages";
import { useAutoBackupScheduler } from "./hooks/useAutoBackupScheduler";
import { useClipFormantStatusListener } from "./hooks/useClipFormantStatusListener";
import { useRecordingListener } from "./hooks/useRecordingListener";
import {
    cancelRecordingCountdown,
    loadRecordingSettings,
    startRecordingFlow,
    stopRecordingFlow,
} from "./features/recording/recordingSlice";

const statusKey: Record<string, string> = {
    Ready: "status_ready",
    Failed: "status_failed",
    "Runtime updated": "status_runtime_updated",
    "Runtime update failed": "status_runtime_update_failed",
    "Clear waveform cache failed": "status_clear_waveform_cache_failed",
    "Render cache cleared": "status_render_cache_cleared",
    "Clear render cache failed": "status_clear_render_cache_failed",
    "Fake-stereo scan rejected": "status_fake_stereo_scan_rejected",
    "Import canceled": "status_import_canceled",
    "Pick output canceled": "status_pick_output_canceled",
    "Output path selected": "status_output_path_selected",
    "New project": "status_new_project",
    "Open canceled": "status_open_canceled",
    "Opening project...": "status_opening_project",
    "Open failed": "status_open_failed",
    "Project version confirmation required": "status_project_version_confirmation",
    "Project opened": "status_project_opened",
    "Save canceled": "status_save_canceled",
    "Save failed": "status_save_failed",
    "Save As canceled": "status_save_as_canceled",
    "Save As failed": "status_save_as_failed",
    "Save version confirmation required": "status_save_version_confirmation",
    "Project saved": "status_project_saved",
    "Clips created": "status_clips_created",
    "Glue done": "status_glue_done",
    "Export done": "status_export_done",
    "Export failed": "status_export_failed",
    "Export separated done": "status_export_separated_done",
    "Export separated failed": "status_export_separated_failed",
    "Clipboard copy failed": "status_clipboard_copy_failed",
    "Clipboard cut failed": "status_clipboard_cut_failed",
    "VocalShifter imported with skipped files": "vs_import_skipped_header",
    // 播放/停止传输状态
    "Playing original": "status_playing_original",
    "Playback requested": "status_playback_requested",
    "Play original failed": "status_play_original_failed",
    "Stopping audio...": "status_stopping_audio",
    "Audio stopped": "status_audio_stopped",
    "Stop audio failed": "status_stop_audio_failed",
    // 导入类状态
    "Audio imported": "status_audio_imported",
    "Dropped audio imported": "status_dropped_audio_imported",
    "Clips duplicated": "status_clips_duplicated",
    "Clip edit rejected": "status_clip_edit_rejected",
    "Track edit rejected": "status_track_edit_rejected",
    "Import done": "status_import_done",
    "Import waiting for the host": "status_import_waiting_host",
    "Import failed": "status_import_failed",
    "Import audio failed": "status_import_audio_failed",
    "Project imported": "status_project_imported",
    "VocalShifter project imported": "status_vocalshifter_project_imported",
    "Reaper project imported": "status_reaper_project_imported",
    "Pasted VocalShifter clipboard data": "status_pasted_vocalshifter_clipboard",
    "Pasted Reaper clipboard data": "status_pasted_reaper_clipboard",
    "Timeline clipboard pasted": "status_timeline_clipboard_pasted",
    "Paste timeline clipboard failed": "status_paste_timeline_failed",
    "Tempo map updated": "status_tempo_map_updated",
    "Waiting for import options": "status_waiting_import_options",
    "Waveform cache cleared": "status_waveform_cache_cleared",
    // 各 thunk 的完成 / 失败结果状态（sessionSlice fulfilled 分支写出）
    "Default model loaded": "status_default_model_loaded",
    "Load default model failed": "status_load_default_model_failed",
    "Model loaded": "status_model_loaded",
    "Load model failed": "status_load_model_failed",
    "Audio processed": "status_audio_processed",
    "Process audio failed": "status_process_audio_failed",
    "MIDI clip created": "status_midi_clip_created",
    "MIDI import failed": "status_midi_import_failed",
    "Pitch shift applied": "status_pitch_shift_applied",
    "Pitch shift failed": "status_pitch_shift_failed",
    "Synthesis done": "status_synthesis_done",
    "Synthesis failed": "status_synthesis_failed",
    // 进行中状态（setPending）
    "Importing folder...": "status_importing_folder",
    "Applying pitch shift...": "status_applying_pitch_shift",
    "Clearing waveform cache...": "status_clearing_waveform_cache",
    "Clearing render cache...": "status_clearing_render_cache",
    "Exporting WAV...": "status_exporting_wav",
    "Exporting audio...": "status_exporting_audio",
    "Exporting separated tracks...": "status_exporting_separated",
    "Importing MIDI clip...": "status_importing_midi",
    "Importing Reaper project...": "status_importing_reaper",
    "Importing VocalShifter project...": "status_importing_vocalshifter",
    "Importing audio...": "status_importing_audio",
    "Importing dropped audio...": "status_importing_dropped",
    "Importing multiple audio files...": "status_importing_multiple",
    "Importing project...": "status_importing_project",
    "Loading default model...": "status_loading_default_model",
    "Loading model...": "status_loading_model",
    "Pasting Reaper clipboard data...": "status_pasting_reaper",
    "Pasting VocalShifter clipboard data...": "status_pasting_vocalshifter",
    "Pasting timeline clipboard...": "status_pasting_timeline",
    "Picking project to import...": "status_picking_project",
    "Playing original...": "status_playing_original_busy",
    "Processing audio...": "status_processing_audio",
    "Refreshing runtime...": "status_refreshing_runtime",
    "Selecting output path...": "status_selecting_output",
    "Synthesizing...": "status_synthesizing",
};

// 后端返回的错误码 → i18n key 映射
const errorCodeKey: Record<string, string> = {
    clipboard_not_found: "vs_paste_clipboard_not_found",
    clipboard_invalid_format: "vs_paste_clipboard_invalid_format",
    clipboard_io_error: "vs_paste_clipboard_io_error",
    no_pitch_line_selected: "vs_paste_no_pitch_line",
    import_read_failed: "vs_import_read_failed",
    import_parse_failed: "vs_import_parse_failed",
    /* 前端合成码：音频导入 fulfilled 但 ok=false（原版只写灰色 status，失败不可辨） */
    import_audio_failed: "status_import_audio_failed",
    /* 前端合成码：待定导入 60 s 仍未被宿主认领（见 import_stalled 事件） */
    import_audio_stalled: "status_import_audio_stalled",
    // Take 操作被拒绝 / 失败（sessionSlice 以原文写入 error 通道）
    "Take switch rejected": "status_take_switch_rejected",
    "Take cycle rejected": "status_take_cycle_rejected",
    "Take reverse rejected": "status_take_reverse_rejected",
    "Add take from media failed": "status_add_take_failed",
    "Duplicate take failed": "status_duplicate_take_failed",
    "Explode takes failed": "status_explode_takes_failed",
    "Pack into takes failed": "status_pack_takes_failed",
    "Remove take failed": "status_remove_take_failed",
    "Rename take failed": "status_rename_take_failed",
    "Take channel mode rejected": "status_take_channel_mode_rejected",
    // 打开 / 导入工程与通用 thunk 的兜底失败文案（sessionSlice 写入 error 通道的
    // 原文；payload.error 存在时写的是后端原因，走上面的码映射或原样展示）
    "Open project failed": "status_open_failed",
    "Import project failed": "status_import_project_failed",
    "Import VocalShifter failed": "status_import_vocalshifter_failed",
    "Import Reaper failed": "status_import_reaper_failed",
    "Request failed": "status_request_failed",
};

// 这些状态表示工程内容刚被替换/导入，需立即执行一次缺失媒体检测，
// 不依赖窗口 focus（例如启动时通过命令行打开工程时窗口可能一直保持聚焦）。
const SOURCE_FILE_CHECK_TRIGGER_STATUSES = new Set([
    "Project opened",
    "Project imported",
    "VocalShifter project imported",
    "Reaper project imported",
    "Pasted VocalShifter clipboard data",
    "Pasted Reaper clipboard data",
]);

const DEFAULT_AUTO_BACKUP_SETTINGS: AutoBackupSettings = {
    saveOnSaveEnabled: true,
    timedBackupEnabled: false,
    timedBackupIntervalSec: 300,
    timedBackupPathTemplate:
        "<ProjectFolder>/HiFiShifter Backup/<ProjectName>_%Y-%m-%d-%H-%M-%S.hshp",
};

type SourceFileChangeAction =
    "pending" | "processing" | "ignored" | "reloaded" | "replaced" | "failed";

type SourceFileChangedItem = SourceFileChange & {
    action: SourceFileChangeAction;
    /** 重新加载成功后实际使用的新文件路径。 */
    reloadedPath?: string;
    /** 已修改文件是否已经尝试过“重新加载”。之后按钮转为“替换”。 */
    reloadAttempted?: boolean;
    /** 搜索得到的候选文件（哈希完全匹配项排在前面）。 */
    candidates?: SourceFileMatchCandidate[];
    /** 用户在候选列表中当前选中的路径。 */
    selectedCandidatePath?: string;
};

function normalizeSourceFileChanges(rawChanges: SourceFileChange[]): SourceFileChange[] {
    const seen = new Set<string>();
    return rawChanges.filter((change) => {
        if (!change || typeof change.source_path !== "string" || !change.source_path.trim()) {
            return false;
        }
        if (change.change !== "deleted" && change.change !== "modified") return false;
        const key = `${change.source_path}::${change.change}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

function markMissingSourceFilesUnavailable(changes: SourceFileChange[]): void {
    for (const change of changes) {
        if (change.change === "deleted") {
            waveformMipmapStore.markUnavailable(change.source_path);
        }
    }
}

function resetSourceFileItemToPending(item: SourceFileChangedItem): SourceFileChangedItem {
    return {
        ...item,
        action: "pending",
        reloadedPath: undefined,
        reloadAttempted: false,
    };
}

interface WheelSelectProps {
    value: string;
    onValueChange: (value: string) => void;
    disabled?: boolean;
    className?: string;
    children: ReactNode;
}

/**
 * 支持滚轮调整选项的下拉框（原生 `<select>` 外观，Qt 风格的表单行用它）。
 *
 * 【为什么不再手写滚轮监听】`ui/Select.tsx` 是滚轮换项能力的**唯一**实现所在地，
 * `ui/useFrameCommit.ts` 记录了真实事故："滚轮每格一次提交 → 同步 Tauri 命令打满
 * UI 线程 → Windows 判定未响应（5s 消息泵饥饿）"。这里的旧实现逐格立即提交、
 * 也没有手势累积，是能力层之外的第二份实现。现在复用同一套
 * `useNonPassiveWheel` + `useFrameCommitter` + `useWheelStepAccumulator`：
 * 每帧最多提交一次，连续 N 格一次走到位，同时保留原生 select 的排版。
 */
function WheelSelect({ value, onValueChange, disabled, className, children }: WheelSelectProps) {
    const committer = useFrameCommitter(onValueChange);
    const accumulator = useWheelStepAccumulator<string>();
    const setWheelTarget = useNonPassiveWheel<HTMLSelectElement>((event) => {
        if (disabled) return;
        const select = event.currentTarget as HTMLSelectElement | null;
        if (!select) return;
        const values = Array.from(select.options, (option) => option.value);
        if (values.length <= 1 || !Number.isFinite(event.deltaY) || event.deltaY === 0) return;
        // 先接管这次滚轮（阻止祖先滚动），再算值 —— 算不出下一格时也不该滚动容器。
        event.preventDefault();
        event.stopPropagation();
        const next = accumulator.advance(value, (base) => {
            const from = values.indexOf(base);
            if (from < 0) return base;
            const direction = event.deltaY > 0 ? 1 : -1;
            return values[from + direction] ?? base;
        });
        if (next !== value) committer.schedule(next);
    });

    return (
        <select
            ref={setWheelTarget}
            value={value}
            disabled={disabled}
            className={className}
            onChange={(event) => onValueChange(event.target.value)}
        >
            {children}
        </select>
    );
}

/** 若条目保留着候选列表但没有当前选择，则默认选回第一个候选。 */
function defaultSelectedCandidatePath(item: SourceFileChangedItem): SourceFileChangedItem {
    if (item.selectedCandidatePath) return item;
    const first = item.candidates?.[0]?.path;
    return first ? { ...item, selectedCandidatePath: first } : item;
}

function mergeLatestSourceFileChanges(
    items: SourceFileChangedItem[],
    rawChanges: SourceFileChange[],
): SourceFileChangedItem[] {
    const rawByClipId = new Map(rawChanges.map((change) => [change.clip_id, change]));
    const rawByPath = new Map(rawChanges.map((change) => [change.source_path, change]));
    const consumedClipIds = new Set<string>();

    const merged: SourceFileChangedItem[] = items.map((item) => {
        // 优先按 clip_id 匹配：即使替换后路径从 A 变为 B/C，也仍然属于同一项目。
        const latest =
            rawByClipId.get(item.clip_id) ??
            rawByPath.get(item.source_path) ??
            (item.reloadedPath ? rawByPath.get(item.reloadedPath) : undefined);
        if (!latest) return item;
        consumedClipIds.add(latest.clip_id);

        const handled = item.action === "reloaded" || item.action === "replaced";
        if (latest.change === "deleted") {
            if (item.action === "ignored") {
                return { ...item, change: "deleted", reloadedPath: undefined };
            }
            if (handled) {
                // 替换/重新加载后的文件又失效了：回到原始文件缺失状态。
                return resetSourceFileItemToPending({
                    ...item,
                    change: "deleted",
                });
            }
            return {
                ...item,
                change: "deleted",
                action: "pending",
            };
        }

        // latest.change === "modified"
        if (item.action === "ignored") {
            return { ...item, change: "modified", reloadedPath: undefined };
        }
        if (handled) {
            // 已处理文件再次被修改：重新变为未处理，重载指向**当前**路径。
            // 【为什么在 reset 之后再补路径】`resetSourceFileItemToPending` 会把
            // `reloadedPath` 清回 undefined：替换 A→B 后 B 再被修改时，若不补上
            // `latest.source_path`（= B），「重新加载」会回退到已不存在的 A 并必然
            // 失败。deleted 分支不补是有意的：文件已消失，重载本就该失败并引导替换。
            return {
                ...resetSourceFileItemToPending({ ...item, change: "modified" }),
                reloadedPath: latest.source_path,
            };
        }
        return {
            ...item,
            change: "modified",
        };
    });

    const knownPaths = new Set(
        merged.flatMap((item) => [item.source_path, item.reloadedPath].filter(Boolean) as string[]),
    );
    for (const change of rawChanges) {
        if (consumedClipIds.has(change.clip_id) || knownPaths.has(change.source_path)) {
            continue;
        }
        merged.push({ ...change, action: "pending" as const });
        knownPaths.add(change.source_path);
    }

    return merged;
}

/**
 * 两轮电平载荷的内容是否完全一致（键集合与每键三个字段）。
 *
 * 【为什么是逐字段比较而不是 JSON.stringify】captureStore 的载荷是定键序的 IPC
 * 对象，序列化即内容指纹；这里的键来自后端 HashMap 的迭代序（engine.rs 的
 * `meter_state` 每轮重建），序列化结果随顺序抖动，会把"内容相同"误判成"变了"。
 * 键数量 + 逐键字段比较与顺序无关。缺少的一侧按"内容变了"处理（undefined ≠ any）。
 */
function sameMeterContents(
    previous: Record<string, import("./features/session/sessionTypes").TrackMeterInfo>,
    next: Record<string, import("./features/session/sessionTypes").TrackMeterInfo>,
): boolean {
    const previousIds = Object.keys(previous);
    if (previousIds.length !== Object.keys(next).length) {
        return false;
    }
    return previousIds.every((trackId) => {
        const a = previous[trackId];
        const b = next[trackId];
        return (
            b !== undefined &&
            a.peakLinear === b.peakLinear &&
            a.maxPeakLinear === b.maxPeakLinear &&
            a.clipped === b.clipped
        );
    });
}

/**
 * 移动外壳派发动作时用的**合成按键**。
 *
 * 【为什么需要一个假的 stroke】动作的派发器（`handleKeybindingAction`）签名要求一个
 * 按键，因为它需要知道"用户按的是哪个键"来决定要不要把这次操作让给宿主
 * （见 `hostKeyRelay`）。移动端没有按键 —— 而这个入口**永远不需要让路**：插件形态
 * 不可能跑在移动端（插件由 DAW 加载，DAW 只在桌面）。
 *
 * 用一个显式的 `"__mobile__"` 而不是随便造一个 `"Space"`：万一将来有按 code 分支的
 * 逻辑，它读到的会是一个一眼能看出"这不是键盘"的值，而不是一个会被误当成空格键的
 * 字符串。
 */
const MOBILE_ACTION_STROKE: HostKeyStroke = {
    code: "__mobile__",
    ctrl: false,
    shift: false,
    alt: false,
    meta: false,
};

function AppInner() {
    useSyllableAnalysisEvents();
    const dispatch = useAppDispatch();
    const { t, tf, tVars, plural } = useI18n();

    const status = useAppSelector((state) => state.session.status);
    const error = useAppSelector((state) => state.session.error);

    const runtimeIsPlaying = useAppSelector((state) => state.session.runtime.isPlaying);
    const hostAuthoritative = useAppSelector((state) => state.session.runtime.hostAuthoritative);
    const runtimeHasSynthesized = useAppSelector((state) => state.session.runtime.hasSynthesized);
    const toolMode = useAppSelector((state) => state.session.toolMode);
    const drawToolMode = useAppSelector((state) => state.session.drawToolMode);
    const projectDirty = useAppSelector((state) => state.session.project.dirty);
    // 移动外壳的顶栏标题：工程名。空名按 "Untitled" 显示（与窗口标题同一口径）。
    const projectName = useAppSelector((state) => state.session.project.name || "Untitled");
    // 撤销/重做可用性。移动端没有菜单栏，按钮的置灰状态是**唯一**的可用性提示 ——
    // 桌面还能靠菜单项灰掉来表达，移动端只能靠这两枚按钮。
    const historyUndoDepth = useAppSelector((state) => state.session.historyUndoDepth);
    const historyRedoDepth = useAppSelector((state) => state.session.historyRedoDepth);
    // playheadSec / selectedTrackId 均只在 handleImportMidiFromMenu 打开对话框
    // 的瞬间需要快照，经 store.getState() 读取即可 —— 订阅它们会让 AppInner
    // 随播放头移动 / seek 高频重渲。
    const paramsEpoch = useAppSelector((state) => state.session.paramsEpoch);
    const recordingActive = useAppSelector((state) => state.recording.active);
    const recordingSettings = useAppSelector((state) => state.recording.settings);
    const recordingStartSec = useAppSelector((state) => state.recording.startSec);
    // 注意（订阅纪律）：
    // - playbackPositionSec 以 ~30Hz 持续变化，不能订阅 —— 需要它的地方（录音
    //   自动停止）在回调内经 store.getState() 同步读取最新值。
    // - selectedClipId / multiSelectedClipIds / session.clips 同理：clips 是拖拽
    //   热路径（pointermove 每帧写），它们的唯一消费方（录音自动停止看门狗）也在
    //   回调内现读。订阅它们会让 AppInner 连同 MenuBar/对话框/全部面板每帧重渲。
    // - 音高分析进度经独立的 <PitchAnalysisStatusChip /> 订阅（逐 clip 高频流）。
    /*
     * 宿主音频读数（仅插件模式产生）。它只在"插件挂在 REAPER 轨道组父轨上"时
     * 变成一条可见提示，因此这里订阅的代价只有一次浅比较。
     */
    const hostAudio = useAppSelector((state) => state.session.hostAudio);
    // 参数/曲线恢复读数：恢复失败时必须连同真因一起显示（见 `HostAudioNotice`）。
    const hostAudioRestore = useAppSelector((state) => state.session.hostAudio?.restore ?? null);
    // 注意：playbackPositionSec 以 ~30Hz 持续变化，这里不能订阅（否则每次
    // 播放 tick 都重渲 AppInner）；需要它的地方（录音自动停止）在回调内经
    // store.getState() 同步读取最新值。
    const projectPath = useAppSelector((state) => state.session.project.path);
    const hasExistingTempoMap = useAppSelector((state) => Boolean(state.session.tempoMap));
    // 当前会话中已忽略的缺失媒体路径集合（用户点击"忽略"后不再重复弹窗）
    const ignoredSourcePathsRef = useRef<Set<string>>(new Set());
    // 当工程路径变更时（新建/打开/关闭工程），重置已忽略的源文件路径集合
    useEffect(() => {
        ignoredSourcePathsRef.current = new Set();
    }, [projectPath]);
    // （声明已上移到首个使用点之前：此前 effect 引用了后置声明的 ref，靠
    // 「effect 在 render 之后才执行」侥幸成立 —— 任何把这些逻辑挪进 render
    // 路径的重构都会立刻 TDZ 报错。）

    const vocalShifterSkippedFilesDialog = useAppSelector(
        (state) => state.session.vocalShifterSkippedFilesDialog,
    );
    const reaperSkippedFilesDialog = useAppSelector(
        (state) => state.session.reaperSkippedFilesDialog,
    );
    const saveVersionConflictDialog = useAppSelector(
        (state) => state.session.saveVersionConflictDialog,
    );

    const [quickSearchOpen, setQuickSearchOpen] = useState(false);
    const dockLayout = useAppSelector((state) => state.dock.layout);
    const dockSettings = useAppSelector((state) => state.dock.settings);
    const dockHydrated = useAppSelector((state) => state.dock.hydrated);
    const dockMaximized = useAppSelector((state) => Boolean(state.dock.maximized));
    const [autoBackupSettings, setAutoBackupSettings] = useState<AutoBackupSettings>(
        DEFAULT_AUTO_BACKUP_SETTINGS,
    );
    const [unsavedDialog, setUnsavedDialog] = useState<{
        open: boolean;
        mode: "switch" | "exit";
    }>({ open: false, mode: "switch" });
    // 打开工程时发现文件版本高于当前程序：等待用户确认是否继续尝试加载。
    const [projectVersionDialog, setProjectVersionDialog] = useState<{
        open: boolean;
        path: string;
        fileVersion: number;
        currentVersion: number;
    }>({ open: false, path: "", fileVersion: 0, currentVersion: 0 });
    const [projectImportPick, setProjectImportPick] = useState<{
        open: boolean;
        path: string | null;
    }>({ open: false, path: null });
    // 检测/处理互斥：避免窗口 focus、工程打开、文件选择对话框等事件叠加触发重复检测。
    const sourceFileCheckBusyRef = useRef(false);
    const sourceFileChangeHandlingRef = useRef(false);
    const sourceFileDialogOpenRef = useRef(false);
    const sourceFileInitialChangesRef = useRef<SourceFileChangedItem[]>([]);
    // 重新捕获缺失媒体对话框（窗口重新获得焦点或工程内容变更后触发）
    const [sourceFileChangedDialog, setSourceFileChangedDialog] = useState<{
        open: boolean;
        changes: SourceFileChangedItem[];
    }>({ open: false, changes: [] });
    const [sourceFileSearchBusy, setSourceFileSearchBusy] = useState(false);
    const [sourceFileSearchMode, setSourceFileSearchMode] = useState<
        "file_name" | "extension_hash"
    >("file_name");
    useEffect(() => {
        sourceFileDialogOpenRef.current = sourceFileChangedDialog.open;
    }, [sourceFileChangedDialog.open]);
    const pendingUnsavedActionRef = useRef<null | (() => Promise<void>)>(null);
    const allowWindowCloseRef = useRef(false);
    const processorParamCacheRef = useRef(new Map<string, ProcessorParamDescriptor[]>());

    // MIDI clip import dialog state (lifted from TimelinePanel)
    const [midiClipDialogOpen, setMidiClipDialogOpen] = useState(false);
    const [midiClipPath, setMidiClipPath] = useState<string | null>(null);
    const [midiClipStartSec, setMidiClipStartSec] = useState(0);
    const [midiClipTrackId, setMidiClipTrackId] = useState<string | null>(null);
    const [midiClipClipboardGuid, setMidiClipClipboardGuid] = useState<string | null>(null);
    const [fillGaps, setFillGaps] = useState(false);
    const [multiTrackMerge, setMultiTrackMerge] = useState(true);
    const [importBpmAsProject, setImportBpmAsProject] = useState(false);
    const [noteBpmMode, setNoteBpmMode] = useState<string>("midi");
    const [specifiedBpm, setSpecifiedBpm] = useState<number>(120);
    const [importPosition, setImportPosition] = useState<string>("selection");
    const [closeLeadingGap, setCloseLeadingGap] = useState(true);
    const [importTempoMapEnabled, setImportTempoMapEnabled] = useState(false);
    const [importTempoMapTempo, setImportTempoMapTempo] = useState(true);
    const [importTempoMapTimeSignature, setImportTempoMapTimeSignature] = useState(true);
    const [importTempoMapKeySignature, setImportTempoMapKeySignature] = useState(false);
    const [midiImportTargetMenu, setMidiImportTargetMenu] = useState<string>("pitchRef");
    const [midiImportTargetDragDrop, setMidiImportTargetDragDrop] = useState<string>("pitchRef");
    const [midiDialogSource, setMidiDialogSource] = useState<"menu" | "dragDrop">("menu");
    const [autoReloadModifiedMedia, setAutoReloadModifiedMedia] = useState(true);
    // 为新的音频块启用循环（Loop / 循环源，默认开启）
    const [loopNewClips, setLoopNewClips] = useState(true);

    // 加载 UI 持久化设置，并把 MIDI 相关字段回填进本地对话框状态。
    //
    // 【为什么唯一一次 get_ui_settings 由这里发起】后端的 get_ui_settings 不是
    // 纯读；启动路径此前有两轮往返（boot effect 里的 thunk + 本处的直读）。
    // 现在这次加载由本 effect 持有：unwrap 得到的载荷喂给下面的 setState，
    // 同时经 loadUiSettings.fulfilled 进入 sessionSlice（autoCrossfade / 吸附
    // 等全局项的权威来源仍是那个 reducer）。
    useEffect(() => {
        let cancelled = false;
        dispatch(loadUiSettings())
            .unwrap()
            .then((s) => {
                if (cancelled) return;
                if (s?.midiFillGaps != null) {
                    setFillGaps(s.midiFillGaps);
                }
                if (s?.midiMultiTrackMerge != null) {
                    setMultiTrackMerge(s.midiMultiTrackMerge);
                }
                if (s?.midiImportBpmAsProject != null) {
                    setImportBpmAsProject(s.midiImportBpmAsProject);
                }
                if (s?.midiNoteBpmMode != null) {
                    setNoteBpmMode(s.midiNoteBpmMode);
                }
                if (s?.midiSpecifiedBpm != null) {
                    setSpecifiedBpm(s.midiSpecifiedBpm);
                }
                if (s?.midiImportPosition != null) {
                    setImportPosition(s.midiImportPosition);
                }
                if (s?.midiCloseLeadingGap != null) {
                    setCloseLeadingGap(s.midiCloseLeadingGap);
                }
                if (s?.midiImportAsTempoMap != null) {
                    setImportTempoMapEnabled(Boolean(s.midiImportAsTempoMap));
                }
                if (s?.midiImportTempoMapTempo != null) {
                    setImportTempoMapTempo(Boolean(s.midiImportTempoMapTempo));
                }
                if (s?.midiImportTempoMapTimeSignature != null) {
                    setImportTempoMapTimeSignature(Boolean(s.midiImportTempoMapTimeSignature));
                }
                if (s?.midiImportTempoMapKeySignature != null) {
                    setImportTempoMapKeySignature(Boolean(s.midiImportTempoMapKeySignature));
                }
                if (s?.midiImportTargetMenu != null) {
                    setMidiImportTargetMenu(s.midiImportTargetMenu);
                }
                if (s?.midiImportTargetDragDrop != null) {
                    setMidiImportTargetDragDrop(s.midiImportTargetDragDrop);
                }
                if (typeof s?.autoReloadModifiedMedia === "boolean") {
                    setAutoReloadModifiedMedia(s.autoReloadModifiedMedia);
                }
                if (typeof s?.loopNewClips === "boolean") {
                    setLoopNewClips(s.loopNewClips);
                }
            })
            .catch(() => {
                // 读不到设置时保持出厂默认；sessionSlice 的 reducer 同样不会执行。
            });
        return () => {
            cancelled = true;
        };
    }, [dispatch]);

    /*
     * vslib 能力探测：启动时问一次后端，供算法列表过滤掉不可用的 vslib。
     *
     * 【为什么是"一次"而不是轮询】可用性是编译期 + 链接期决定的静态事实，
     * 运行期不会变（DLL 缺失会让进程根本起不来）。探测失败时保持 `null`
     * （未知），算法列表按"不可用"处理 —— 详见 pitchAlgoOptions.ts。
     */
    useEffect(() => {
        let cancelled = false;
        void webApi
            .getVslibStatus()
            .then((status) => {
                if (cancelled) return;
                dispatch(setVslibAvailable(Boolean(status?.available)));
            })
            .catch(() => {
                // 取不到状态：保持 null（未知 → 隐藏 vslib）。
            });
        return () => {
            cancelled = true;
        };
    }, [dispatch]);

    /**
     * MIDI 导入对话框的**唯一**开启闸门。
     *
     * 【为什么在开启处收口】MIDI 导入有三个入口（文件菜单、拖入 MIDI、文件浏览器
     * 右键），它们各自先把路径/落点写进一组 state，再打开对话框。收口在这里，三个
     * 入口就不会各自漂移。
     *
     * 【为什么现在插件里也放行】"导入到音高曲线"在插件里可用（写的是插件自己的
     * 曲线）；只有"建成片段"不可用，而那是**对话框内部**的选项问题 —— 由
     * `MidiTrackSelectDialog` 按 `canImportMidiAsClip()` 把目标锁到音高曲线。在开启
     * 点整条挡掉，会让一个本来能用的功能消失。
     */
    // setState 本身就是稳定引用：包一层 useCallback 只是无谓的间接层，直接传 setMidiClipDialogOpen。
    const openMidiClipDialog = setMidiClipDialogOpen;

    const handleImportMidiFromMenu = useCallback(() => {
        const session = store.getState().session;
        setMidiDialogSource("menu");
        setMidiClipPath(null);
        setMidiClipClipboardGuid(null);
        setMidiClipStartSec(session.playheadSec ?? 0);
        setMidiClipTrackId(session.selectedTrackId ?? null);
        openMidiClipDialog(true);
    }, [openMidiClipDialog]);

    const handleFillGapsChange = useCallback((v: boolean) => {
        setFillGaps(v);
        void settingsApi.saveUiSettings({ midiFillGaps: v }).catch(() => {});
    }, []);

    const handleAutoReloadModifiedMediaChange = useCallback((v: boolean) => {
        setAutoReloadModifiedMedia(v);
        void settingsApi.saveUiSettings({ autoReloadModifiedMedia: v }).catch(() => {});
    }, []);

    const handleLoopNewClipsChange = useCallback((v: boolean) => {
        setLoopNewClips(v);
        void settingsApi.saveUiSettings({ loopNewClips: v }).catch(() => {});
    }, []);

    const handleMultiTrackMergeChange = useCallback((v: boolean) => {
        setMultiTrackMerge(v);
        void settingsApi.saveUiSettings({ midiMultiTrackMerge: v }).catch(() => {});
    }, []);

    const handleImportBpmAsProjectChange = useCallback((v: boolean) => {
        setImportBpmAsProject(v);
        void settingsApi.saveUiSettings({ midiImportBpmAsProject: v }).catch(() => {});
    }, []);

    const handleNoteBpmModeChange = useCallback((v: string) => {
        setNoteBpmMode(v);
        void settingsApi.saveUiSettings({ midiNoteBpmMode: v }).catch(() => {});
    }, []);

    const handleSpecifiedBpmChange = useCallback((v: number) => {
        setSpecifiedBpm(v);
        void settingsApi.saveUiSettings({ midiSpecifiedBpm: v }).catch(() => {});
    }, []);

    const handleImportPositionChange = useCallback((position: string) => {
        setImportPosition(position);
        void settingsApi.saveUiSettings({ midiImportPosition: position }).catch(() => {});
    }, []);

    const handleCloseLeadingGapChange = useCallback((v: boolean) => {
        setCloseLeadingGap(v);
        void settingsApi.saveUiSettings({ midiCloseLeadingGap: v }).catch(() => {});
    }, []);

    const handleImportTempoMapEnabledChange = useCallback((v: boolean) => {
        setImportTempoMapEnabled(v);
        void settingsApi.saveUiSettings({ midiImportAsTempoMap: v }).catch(() => {});
    }, []);
    const handleImportTempoMapTempoChange = useCallback((v: boolean) => {
        setImportTempoMapTempo(v);
        void settingsApi.saveUiSettings({ midiImportTempoMapTempo: v }).catch(() => {});
    }, []);
    const handleImportTempoMapTimeSignatureChange = useCallback((v: boolean) => {
        setImportTempoMapTimeSignature(v);
        void settingsApi.saveUiSettings({ midiImportTempoMapTimeSignature: v }).catch(() => {});
    }, []);
    const handleImportTempoMapKeySignatureChange = useCallback((v: boolean) => {
        setImportTempoMapKeySignature(v);
        void settingsApi.saveUiSettings({ midiImportTempoMapKeySignature: v }).catch(() => {});
    }, []);

    const handleImportTargetMenuChange = useCallback((v: string) => {
        setMidiImportTargetMenu(v);
        void settingsApi.saveUiSettings({ midiImportTargetMenu: v }).catch(() => {});
    }, []);

    const handleImportTargetDragDropChange = useCallback((v: string) => {
        setMidiImportTargetDragDrop(v);
        void settingsApi.saveUiSettings({ midiImportTargetDragDrop: v }).catch(() => {});
    }, []);

    /**
     * 当前状态行的补充说明（后端原文）。只在"音频块编辑被拒绝"时展示 ——
     * 那一条本身没有信息量，而原文能直接指出是宿主还没追上、还是某个字段被拒。
     */
    const statusDetail = useAppSelector((state) => state.session.statusDetail);
    const statusDetailText =
        status === "Clip edit rejected" && statusDetail ? statusDetail : undefined;
    const statusText = useMemo(
        () =>
            resolveStatusText(status, statusKey, (key, count) =>
                count === undefined
                    ? (t(key as MessageKey) as string)
                    : plural(key as MessageKey, count),
            ),
        [status, t, plural],
    );

    // 监听后端 clip_pitch_data 事件，将 per-clip MIDI 曲线存入 store
    useClipPitchDataListener();
    useClipFormantStatusListener();
    useRecordingListener();
    // 撤销/重做可用性（栈深度）镜像：菜单置灰与快捷键前置判断都读它
    useHistoryStateListener();

    // 浏览器默认行为守卫（Ctrl+F/P/G、页面缩放、右键菜单、文本选取、中键、
    // 触控板捏合）：抽到 useBrowserDefaultGuards，主窗口与独立窗口共用同一套
    //（独立窗口此前完全没有这层守卫 —— 见该 hook 的头注释）。
    useBrowserDefaultGuards();

    // 剪贴板错误码可能带回退链后缀/细节，先经 token 精确映射为 i18n key
    // （未收录的码回退显示原文，保留诊断信息）。
    const mappedErrorKey = error ? (errorCodeKey[error] ?? clipboardErrorKey(error)) : "";
    const errorText = error
        ? tVars("common_label_value", {
              label: t("status_error_prefix"),
              value: mappedErrorKey ? t(mappedErrorKey as MessageKey) : error,
          })
        : statusText;

    // 音高分析进度文本移入 <PitchAnalysisStatusChip />：逐 clip 的进度事件不再
    // 惊动 AppInner（见该组件头注释）。

    // 后端"播放/预渲染"状态：active/target 镜像进 Redux（state.session
    // .playbackRenderingActive/Target）供状态栏展示；blocking（阻塞式前台
    // 预渲染的独立镜像）供播放轮询 reducer 与本文件的轮询 tick 守卫拒采
    // 陈旧传输态。进度百分比只影响状态栏展示，留在本地状态避免高频
    // progress 事件惊动订阅全量 session 的组件。
    const renderingActive = useAppSelector((state) => state.session.playbackRenderingActive);
    const renderingTarget = useAppSelector((state) => state.session.playbackRenderingTarget);
    const renderingBlocking = useAppSelector((state) => state.session.playbackBlockingRenderActive);
    const rendering = {
        active: renderingActive,
        target: renderingTarget,
        blocking: renderingBlocking,
    };

    // ── 导入等待提示（延迟点亮）────────────────────────────────────────────
    // 导入走的是盘 IO + 容器探测 + 声道判定，正常只在毫秒级结束，因此**不能**
    // 一发起就点亮加载态 —— 那会让每次导入都闪一下，比不提示更烦人。超过门槛
    // 还没结束才说明这次真的慢（慢盘 / 网络盘 / 超大文件），此时才点。
    const IMPORT_BUSY_DELAY_MS = 300;
    const importInFlight = useAppSelector((state) => state.session.importInFlight);
    const importGenerationRef = useRef(0);
    const [slowImportGeneration, setSlowImportGeneration] = useState(0);
    useEffect(() => {
        const generation = ++importGenerationRef.current;
        if (importInFlight <= 0) return;
        const timer = setTimeout(() => setSlowImportGeneration(generation), IMPORT_BUSY_DELAY_MS);
        return () => clearTimeout(timer);
    }, [importInFlight]);
    const importBusy = importInFlight > 0 && slowImportGeneration === importGenerationRef.current;

    // Listen for backend stretch progress notifications (Tauri only).
    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "stretch_progress",
                    (event: { payload?: { active?: boolean; clipName?: string | null } }) => {
                        if (disposed) return;
                        const payload = (event?.payload ?? {}) as {
                            active?: boolean;
                            clipName?: string | null;
                        };
                        const active = Boolean(payload?.active);
                        const clipName =
                            typeof payload?.clipName === "string" ? payload.clipName : null;
                        appStatusProgressBus.setStretching({ active, clipName });
                    },
                );
                // cleanup 可能发生在 await resolve 之前：已卸载则立即反注册，
                // 否则该监听器会泄漏（StrictMode 双挂载时尤其明显）。
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // Safe no-op for non-Tauri builds.
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, []);

    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;
        // 上一轮电平内容（去重用）：同内容事件不进 Redux。
        let previousMeters: Record<
            string,
            import("./features/session/sessionTypes").TrackMeterInfo
        > = {};

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "track_meter",
                    (event: {
                        payload?: {
                            tracks?: Array<{
                                trackId?: string;
                                peakLinear?: number;
                                maxPeakLinear?: number;
                                clipped?: boolean;
                            }>;
                        };
                    }) => {
                        if (disposed) return;
                        const payload = (event?.payload ?? {}) as {
                            tracks?: Array<{
                                trackId?: string;
                                peakLinear?: number;
                                maxPeakLinear?: number;
                                clipped?: boolean;
                            }>;
                        };
                        const next: Record<
                            string,
                            {
                                peakLinear: number;
                                maxPeakLinear: number;
                                clipped: boolean;
                            }
                        > = {};

                        for (const entry of payload?.tracks ?? []) {
                            if (typeof entry?.trackId !== "string" || !entry.trackId) {
                                continue;
                            }
                            next[entry.trackId] = {
                                peakLinear:
                                    typeof entry.peakLinear === "number" &&
                                    Number.isFinite(entry.peakLinear)
                                        ? Math.max(0, entry.peakLinear)
                                        : 0,
                                maxPeakLinear:
                                    typeof entry.maxPeakLinear === "number" &&
                                    Number.isFinite(entry.maxPeakLinear)
                                        ? Math.max(0, entry.maxPeakLinear)
                                        : 0,
                                clipped: Boolean(entry.clipped),
                            };
                        }

                        // 【内容不变就不派发】电平事件播放中每 33ms 一发，而暂停回落
                        // 完成后、或全部轨道静音时，连续多次事件的**内容**完全相同；
                        // 照发会让 Redux 引用必换、两个面板跟着空重渲染（与
                        // `captureStore.withStatus` 同一条纪律）。
                        //
                        // 【为什么逐字段比较而不是 JSON.stringify】captureStore 的载荷
                        // 是定键序的 IPC 对象；这里的键来自后端 HashMap 的迭代序
                        // （engine.rs 的 meter_state 每轮重建），序列化结果随顺序抖动，
                        // 会把"内容相同"误判成"变了"。键数量 + 逐键字段比较与顺序无关。
                        if (sameMeterContents(previousMeters, next)) {
                            return;
                        }
                        previousMeters = next;
                        dispatch(setTrackMeters(next));
                    },
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // Safe no-op for non-Tauri builds.
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, [dispatch]);

    // 宿主终于认领了一条待定导入（`import_ready`），或者等太久（`import_stalled`）。
    //
    // 【为什么必须有这条监听】回执的成功判据是「item 存在」，而宿主建 region 在它之后
    // 几百毫秒。这期间「导入后规格化」不能做（那时还拿不到 source_path），做早了就是
    // 静默跳过。这条事件是两件事之间唯一的汇合点。
    useEffect(() => {
        let disposed = false;
        const unlisteners: Array<() => void> = [];

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisteners.push(
                    await mod.listen(
                        "import_ready",
                        (event: { payload?: { item?: string; clipId?: string } }) => {
                            if (disposed) return;
                            const item = event?.payload?.item;
                            if (typeof item !== "string" || !item) return;
                            void dispatch(
                                completePendingImport({ item, clipId: event.payload?.clipId }),
                            );
                        },
                    ),
                );
                unlisteners.push(
                    await mod.listen("import_stalled", (event: { payload?: { item?: string } }) => {
                        if (disposed) return;
                        dispatch(importStalled({ item: event?.payload?.item }));
                    }),
                );
                if (disposed) {
                    for (const off of unlisteners.splice(0)) off();
                }
            } catch {
                // Safe no-op for non-Tauri builds.
            }
        }

        void setup();
        return () => {
            disposed = true;
            for (const off of unlisteners.splice(0)) off();
        };
    }, [dispatch]);

    // 监听后端波形分析进度事件 (waveform_analysis_progress)
    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;
        let fadeOutTimer: ReturnType<typeof setTimeout> | null = null;
        // 跟踪当前显示的进度值，用于防止进度回退导致的跳动
        let currentProgress = -1;
        // 跟踪当前正在 computing 的 sourcePath，用于判断是否为同一文件
        let currentComputingPath: string | null = null;

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "waveform_analysis_progress",
                    (event: {
                        payload?: { sourcePath?: string; progress?: number; status?: string };
                    }) => {
                        if (disposed) return;
                        const payload = (event?.payload ?? {}) as {
                            sourcePath?: string;
                            progress?: number;
                            status?: string;
                        };
                        const status = payload?.status ?? "";
                        const sourcePath =
                            typeof payload?.sourcePath === "string" ? payload.sourcePath : null;
                        const p =
                            typeof payload?.progress === "number" &&
                            Number.isFinite(payload.progress)
                                ? Math.max(0, Math.min(1, payload.progress))
                                : null;

                        // 已被用户忽略的源文件不显示任何波形分析进度；若此前正显示该
                        // 文件的进度，立即清除，避免后端仍在收尾时导致状态条停留。
                        if (sourcePath && ignoredSourcePathsRef.current.has(sourcePath)) {
                            if (currentComputingPath === sourcePath) {
                                if (fadeOutTimer) {
                                    clearTimeout(fadeOutTimer);
                                    fadeOutTimer = null;
                                }
                                currentProgress = -1;
                                currentComputingPath = null;
                                appStatusProgressBus.setWaveformAnalysis({
                                    active: false,
                                    sourcePath: null,
                                    progress: null,
                                });
                            }
                            return;
                        }

                        if (status === "computing") {
                            // 如果已在显示进度且新进度比当前低，忽略（防止并发去重后
                            // 残留的事件或不同触发点导致进度回退）
                            if (
                                currentProgress > 0 &&
                                p !== null &&
                                p < currentProgress &&
                                // 同一文件的进度回退才忽略；不同文件的 0 是正常的
                                currentComputingPath === sourcePath
                            ) {
                                return;
                            }

                            // 清除之前的淡出定时器
                            if (fadeOutTimer) {
                                clearTimeout(fadeOutTimer);
                                fadeOutTimer = null;
                            }
                            currentProgress = p ?? 0;
                            currentComputingPath = sourcePath;
                            // 与导入建轨共用同一条"取文件名主名"规则
                            // （`trackNameForMedia`）—— 此前这里内联重写了一遍，
                            // 改一处就会让两处显示分叉。
                            const fileName = sourcePath ? trackNameForMedia(sourcePath) : null;
                            appStatusProgressBus.setWaveformAnalysis({
                                active: true,
                                sourcePath: fileName,
                                progress: p,
                            });
                        } else if (status === "done" || status === "cached") {
                            // 波形数据就绪信号：清除该文件的 mipmap 失败负缓存
                            // 并按需重载——打开工程瞬间的抢先请求常早于后端分析
                            // 完成，若无此重试，波形要等用户滚动/缩放才出现。
                            if (sourcePath) {
                                waveformMipmapStore.refresh(sourcePath);
                            }
                            // 完成后延迟 1.5 秒隐藏，让用户有时间看到 100%
                            if (status === "done") {
                                currentProgress = 1.0;
                                currentComputingPath = null;
                                appStatusProgressBus.setWaveformAnalysis({
                                    active: true,
                                    sourcePath: null,
                                    progress: 1.0,
                                });
                                fadeOutTimer = setTimeout(() => {
                                    if (!disposed) {
                                        currentProgress = -1;
                                        appStatusProgressBus.setWaveformAnalysis({
                                            active: false,
                                            sourcePath: null,
                                            progress: null,
                                        });
                                    }
                                }, 1500);
                            } else if (currentComputingPath === sourcePath) {
                                // 缓存命中是终态：如果之前曾进入 computing，立刻结束进度显示。
                                if (fadeOutTimer) {
                                    clearTimeout(fadeOutTimer);
                                    fadeOutTimer = null;
                                }
                                currentProgress = -1;
                                currentComputingPath = null;
                                appStatusProgressBus.setWaveformAnalysis({
                                    active: false,
                                    sourcePath: null,
                                    progress: null,
                                });
                            }
                            // cached 状态不显示进度条
                        } else if (status === "failed") {
                            // 计算失败（例如文件缺失）也是终态：立即清除“正在分析波形”，
                            // 避免缺失/被忽略的文件让左下角状态永久停留。
                            if (sourcePath === null || currentComputingPath === sourcePath) {
                                if (fadeOutTimer) {
                                    clearTimeout(fadeOutTimer);
                                    fadeOutTimer = null;
                                }
                                currentProgress = -1;
                                currentComputingPath = null;
                                appStatusProgressBus.setWaveformAnalysis({
                                    active: false,
                                    sourcePath: null,
                                    progress: null,
                                });
                            }
                        }
                    },
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // Safe no-op for non-Tauri builds.
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (unlisten) unlisten();
            if (fadeOutTimer) clearTimeout(fadeOutTimer);
        };
    }, []);

    // Listen for backend playback priming notifications (Tauri only).
    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;
        // 渲染完成后的 200ms 延迟同步：卸载时要清掉（否则向已拆除的树派发）。
        let deferredSyncTimer: ReturnType<typeof setTimeout> | null = null;

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "playback_rendering_state",
                    (event: {
                        payload?: {
                            active?: boolean;
                            progress?: number | null;
                            target?: string | null;
                            pass?: number | null;
                        };
                    }) => {
                        if (disposed) return;
                        const payload = (event?.payload ?? {}) as {
                            active?: boolean;
                            progress?: number | null;
                            target?: string | null;
                            pass?: number | null;
                        };
                        // 【为什么不再看 `render_audible_stale`】它回答的是「我听到的
                        // 是不是旧的」，只决定 UI 的**色调**与右侧状态片的文案；「后台
                        // 有没有任务」由 `active` 单独回答。把两者绑在一起，会让
                        // "后台在刷新、旧快照仍可服务"这个最常见的插件场景永远不亮灯。
                        // 独立 App 没有这份快照（`state` 为 null）⇒ 行为不变。
                        const active = Boolean(payload?.active);
                        const pRaw = payload?.progress;
                        // 【结束事件不携带进度】后端在 `active:false` 时如实报 `null`；
                        // 这里再兜一层：即便某个旧后端仍然带 `1.0`，也一律当成"没有进度"。
                        // 否则完成事件会把高水位写回 100%，状态片在作业结束后还亮着
                        // "渲染中 100%"，直到下一次 250 ms 快照才熄。
                        const p =
                            active && typeof pRaw === "number" && Number.isFinite(pRaw)
                                ? Math.max(0, Math.min(1, pRaw))
                                : null;
                        const target = typeof payload?.target === "string" ? payload.target : null;
                        const passRaw = payload?.pass;
                        const pass =
                            typeof passRaw === "number" && Number.isFinite(passRaw)
                                ? passRaw
                                : null;

                        // 按 target 分 ref 跟踪两类渲染的活跃状态：前台（阻塞式）
                        // 与后台渲染线程会并发发射事件，单一布尔镜像会被互相覆盖
                        // —— 后台渲染的完成事件（active=false）会把前台预渲染的
                        // 拒采窗口提前关闭，让渲染期间派发的陈旧轮询响应溜进
                        // reducer（光标跳变）。写入前先捕获该 target 的活跃值，
                        // 供下方完成跃迁判定使用。
                        //
                        // ★ 无 target 的事件按"后台"归属处理：这类载荷来自启动
                        // 收集阶段（进度回调尚未挂上）等旧前端无法归属 target 的
                        // 路径。若按"未知"跳过 ref 更新，活跃镜像（ Redux）与
                        // ref 会分叉 —— 后台完成事件来时 wasActiveForTarget 仍
                        // 判定 false，徽标会卡在与 ref 不一致的状态上。
                        const targetKey = target ?? "background";
                        // if / else 两条分支都会赋值，初始值用不到。
                        let wasActiveForTarget: boolean;
                        if (targetKey === "original") {
                            wasActiveForTarget = originalRenderActiveRef.current;
                            originalRenderActiveRef.current = active;
                        } else {
                            wasActiveForTarget = backgroundRenderActiveRef.current;
                            backgroundRenderActiveRef.current = active;
                        }
                        const anyActive =
                            originalRenderActiveRef.current || backgroundRenderActiveRef.current;

                        // 镜像进 Redux：playbackRenderingActive/Target 驱动状态栏
                        // （任意渲染），playbackBlockingRenderActive 专供播放轮询
                        // reducer 在阻塞式预渲染期间拒采陈旧传输态（App.tsx 的
                        // 轮询 tick 守卫同样读取该状态）。进度只驱动状态栏，留在
                        // 本地状态。
                        dispatch(
                            setPlaybackRenderingState({
                                active: anyActive,
                                target: targetKey,
                                blocking: originalRenderActiveRef.current,
                            }),
                        );
                        // 进度写入状态栏。两条放行条件（见 renderProgressRef 的说明）：
                        // - 没有任何渲染在活跃（`!anyActive`）：上一次渲染已结束，
                        //   高水位作废，下一次从头开始；
                        // - pass 序号变化：后端开了新一轮 pass（打开大工程时音高
                        //   分析逐批解锁，每批一轮），这一轮必须能从 0% 重新起始。
                        // 其余情况一律要求单调不减 —— 回退对用户是纯粹的故障信号。
                        const passChanged = pass != null && renderPassRef.current !== pass;
                        if (pass != null) renderPassRef.current = pass;
                        if (!anyActive || passChanged) renderProgressRef.current = 0;
                        if (p == null) {
                            appStatusProgressBus.setRenderingProgress(null);
                        } else if (p >= renderProgressRef.current) {
                            renderProgressRef.current = p;
                            appStatusProgressBus.setRenderingProgress(p);
                        }

                        // 渲染从 active→inactive（完成）时，延迟同步一次播放状态，
                        // 使前端能感知后端已真正开始播放。跃迁按 target 判定：
                        // 两类渲染并发时共享单一 was-active 标志会被互相覆盖
                        //（后发的完成事件吞掉先发 target 的完成同步）。同样携带
                        // 当前传输纪元与派发时刻，与 30Hz 轮询响应共享乱序丢弃
                        // 与时延外推。
                        if (!active && wasActiveForTarget) {
                            // 200ms 内出现多次 active→inactive 跃迁时只保留最后一次
                            // 调度：旧句柄不清会照常 fire，多派发一次同步（且卸载时
                            // 只能清掉最后那个句柄）。
                            if (deferredSyncTimer) clearTimeout(deferredSyncTimer);
                            deferredSyncTimer = setTimeout(() => {
                                deferredSyncTimer = null;
                                dispatch(
                                    syncPlaybackState({
                                        epoch: store.getState().session._transportEpoch,
                                        dispatchedAtMs: Date.now(),
                                    }),
                                );
                            }, 200);
                        }
                    },
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // Safe no-op for non-Tauri builds.
            }
        }

        void setup();

        // 【插件模式的自愈】"渲染中"由**轮询快照**兜底：`playback_rendering_state`
        // 事件用 `try_send`（队列满即丢），丢一个 `active:false` 就会让状态栏片
        // **永久亮着**。快照说"不在渲染"时强制熄灭；事件只负责进度与快速点亮。
        // 独立 App 不订阅：那边没有插件 actor，也没有这条丢包路径。
        // 【Capture 面板为什么不再自动浮出】录制的主入口现在是**传输栏上的控件**
        // （`ActionBar` 里的 `CaptureControl`），而面板退成了"设置与诊断"。自动弹一个
        // 诊断面板是噪音：用户要的是那个键，不是一屏读数。入口留在「视图」菜单里。
        //
        // （此前自动浮出的理由是"用户不知道要先播放再录制"，而那件事现在由控件自己的
        // tooltip 与状态说明承担 —— 它就在用户要点的地方。）

        const syncPluginRenderState = () => {
            const state = getPluginApplySnapshot().state;
            if (!state) return;
            const active = state.rendering_active === true;
            // 【进度也以快照为准】事件只是快速更新；轮询每 250 ms 会把当前进度
            // 带回来。`rendering_active` 从 false → true 时清掉上一轮的高水位，
            // 否则新一轮的 0% 会被旧的 100% 挡住。
            // 【新的一轮作业 ⇒ 高水位清零】`render_pass` 就是后端那张作业票据。
            // 没有它，一次被取消的作业留下的 60% 会挡住下一个作业的 0~59% ——
            // 用户看到的就是"卡在某个百分比不动"或"一直 100%"。
            const pass = typeof state.render_pass === "number" ? state.render_pass : null;
            const passChanged = pass != null && renderPassRef.current !== pass;
            if (pass != null) renderPassRef.current = pass;
            if (!active) {
                renderProgressRef.current = 0;
                appStatusProgressBus.setRenderingProgress(null);
            } else {
                if (!backgroundRenderActiveRef.current || passChanged) {
                    renderProgressRef.current = 0;
                }
                const raw = state.render_progress;
                const progress =
                    typeof raw === "number" && Number.isFinite(raw)
                        ? Math.max(0, Math.min(1, raw))
                        : null;
                if (progress != null && progress >= renderProgressRef.current) {
                    renderProgressRef.current = progress;
                    appStatusProgressBus.setRenderingProgress(progress);
                }
            }
            // 【双向同步：快照既负责点亮，也负责熄灭】
            // 事件用 `try_send`（队列满即丢）：丢一个 active:true 就再也不会亮，
            // 丢一个 active:false 就会永久亮着。快照每 250 ms 重读一次，两个
            // 方向都必须由它兜底。
            if (active) {
                if (backgroundRenderActiveRef.current) return;
                backgroundRenderActiveRef.current = true;
                originalRenderActiveRef.current = false;
                dispatch(
                    setPlaybackRenderingState({
                        active: true,
                        target: "background",
                        blocking: false,
                    }),
                );
                return;
            }
            // 【stale 不再让位】旧约定是"stale 时右侧 PluginApplyStatus 显示正在合成，
            // 左侧让位"—— 而 7ce4c0216 之后状态片只读快照的 `rendering_active`
            // （见 useRenderStatus / AppStatusProgressChips 的说明），stale 只作为
            // 独立读数保留。这里若仍按 stale 拒绝熄灭，被取消的渲染会让
            // originalRenderActiveRef 永远为 true —— blocking 镜像不落，下方播放轮询
            // 的 blocking 守卫就再也不采样传输态，直到下一次渲染成功为止。快照说
            // "不在渲染"就必须熄灭。
            if (!originalRenderActiveRef.current && !backgroundRenderActiveRef.current) {
                return;
            }
            originalRenderActiveRef.current = false;
            backgroundRenderActiveRef.current = false;
            dispatch(
                setPlaybackRenderingState({
                    active: false,
                    target: "background",
                    blocking: false,
                }),
            );
        };
        const unsubscribeApply = isPluginMode()
            ? (() => {
                  const off = subscribePluginApply(syncPluginRenderState);
                  // 【订阅时先同步一次】快照可能在本组件挂载前就已经是 active:true，
                  // 而 `publish` 只在内容变化时通知；不主动读一次，事件丢包后
                  // 状态栏会一直等到下一次内容变化才亮。
                  syncPluginRenderState();
                  return off;
              })()
            : null;

        return () => {
            disposed = true;
            if (unlisten) unlisten();
            if (unsubscribeApply) unsubscribeApply();
            if (deferredSyncTimer) clearTimeout(deferredSyncTimer);
        };
    }, [dispatch]);

    // ── 后端一次性提示位 ────────────────────────────────────────────────────
    // 状态栏只有一个短暂提示位：渲染缓存命中统计与自动声道折叠的结论都写这里
    //（两者都是"后台做完了一件事，顺带告诉用户一声"，同时出现时后到的覆盖前者
    // 即可，不值得为它们各占一行）。
    const renderCacheShowHitStats = useAppSelector(
        (state) => state.session.renderCache.showHitStats,
    );
    const [noticeText, setNoticeText] = useState("");
    /**
     * 提示位的语义色。
     *
     * 【为什么需要】这个位此前只有"后台做完了某件事"一种来源（成功）。加了"这条命令
     * 为什么被拒"之后，用绿色报告一件**没做成**的事会让用户以为它成了。
     */
    const [noticeTone, setNoticeTone] = useState<AppStatusTone>("success");
    /**
     * 提示片的悬停补充（可空）。
     *
     * 【为什么需要】状态栏只能放**状态**：一句话带指令的长句在那里会被父级的
     * `truncate` 从中间裁掉（状态片是 `shrink-0`，不参与收缩）。于是"是什么"留在
     * 片子里，"下一步怎么做"放进 `data-tooltip` —— 那是本项目唯一会如实换行、且
     * 跟随明暗主题的提示通道。
     */
    const [noticeTooltip, setNoticeTooltip] = useState("");
    const noticeHideTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const showNotice = useCallback(
        (text: string, holdMs = 15_000, tone: AppStatusTone = "success", tooltip = "") => {
            if (!text) return;
            setNoticeTone(tone);
            setNoticeText(text);
            setNoticeTooltip(tooltip);
            if (noticeHideTimerRef.current) clearTimeout(noticeHideTimerRef.current);
            noticeHideTimerRef.current = setTimeout(() => {
                setNoticeText("");
                setNoticeTooltip("");
            }, holdMs);
        },
        [],
    );
    // 卸载时清掉挂着的隐藏定时器（否则会在卸载后 setNoticeText）。
    useEffect(
        () => () => {
            if (noticeHideTimerRef.current) clearTimeout(noticeHideTimerRef.current);
        },
        [],
    );
    // 另存为失败统一走状态栏提示（见 hook 内的说明）。
    useSaveProjectAsNotice(showNotice);
    useEffect(() => {
        if (!renderCacheShowHitStats) return;
        let disposed = false;
        let unlisten: null | (() => void) = null;

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "render_cache_summary",
                    (event: {
                        payload?: {
                            diskHits?: number;
                            total?: number;
                        };
                    }) => {
                        if (disposed) return;
                        const payload = event?.payload ?? {};
                        // 后端保证：这些是**工程级**累计值（分子按 clip 去重、分母是
                        // 工程需要渲染的 clip 总数），且一次工程加载只在收敛后上报
                        // 一次。不要在这里对多次事件做累加 —— 那正是"逐轮数字"的
                        // 老毛病（6/6 → 5/35 → 156/465）。
                        const hits = Number(payload.diskHits ?? 0);
                        const total = Number(payload.total ?? 0);
                        // 没有磁盘命中就不打扰用户（首次打开工程本就无缓存）。
                        if (!(Number.isFinite(hits) && hits > 0 && total > 0)) return;
                        // 各段都是完整分句、自身不带前导分隔符，由这里统一用
                        // " · " 连接。
                        const hitText = tf("status_render_cache_summary")
                            .replace("{hits}", String(hits))
                            .replace("{total}", String(total));
                        showNotice(hitText);
                    },
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // 非 Tauri 环境（浏览器调试）无事件系统：静默跳过。
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, [renderCacheShowHitStats, showNotice, tf]);

    // ── 后台声道折叠反馈 ────────────────────────────────────────────────────
    // 打开工程 / 导入 / 换源后，没有权威判定档案的 Take 会被后台扫描按策略折叠为
    // 单声道（渲染耗时减半）。折叠改的是 Take 的 `channel_mode`，也就是时间线的
    // 真实状态，而前端不会轮询时间线 —— 必须让它看到，否则界面一直显示旧的
    // 声道带数，用户会以为软件抽风。
    //
    // 【为什么要合并 + 延迟，而不是每批都处理】扫描按 64 个 Take 一批推进，一批
    // 一次事件；逐批重拉时间线是拿一整份时间线换几十毫秒的收敛。但也不能只在
    // 整轮结束才处理 —— 大工程上那会让界面长时间停在陈旧状态。
    //
    // 折中：**延迟一个很短的门槛再动手**。绝大多数扫描在门槛内就跑完了，于是
    // 行为和以前完全一致（界面变化与解释同时出现，不会先变后解释）；只有真正
    // 慢的扫描才会先渐进收敛。提示语仍只在整轮结束时给出一次，用累计计数，
    // 保证数字是准的而不是流水账。
    const CHANNEL_SCAN_FEEDBACK_DELAY_MS = 400;
    const channelScanFeedbackRef = useRef<{
        timer: ReturnType<typeof setTimeout> | null;
        folded: number;
        pending: number;
        finished: boolean;
    }>({ timer: null, folded: 0, pending: 0, finished: false });

    const flushChannelScanFeedback = useCallback(() => {
        const state = channelScanFeedbackRef.current;
        if (state.timer != null) {
            clearTimeout(state.timer);
            state.timer = null;
        }
        const folded = state.folded;
        const pending = state.pending;
        // 折叠改的是时间线的真实状态，必须主动重拉一次才能收敛到界面。
        if (folded > 0) void dispatch(fetchTimeline());
        if (!state.finished) return;
        if (folded <= 0 && pending <= 0) return;
        // 各段完整成句、无前导标点，这里统一连接。
        const parts: string[] = [];
        if (folded > 0) {
            parts.push(plural("status_channel_scan_folded", folded));
        }
        if (pending > 0) {
            parts.push(plural("status_channel_scan_pending", pending));
        }
        showNotice(parts.join(" · "), 20_000);
    }, [dispatch, showNotice, plural]);

    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;
        const feedback = channelScanFeedbackRef.current;

        async function setup() {
            try {
                const mod = await import("./services/hostEvents");
                unlisten = await mod.listen(
                    "channel_scan_progress",
                    (event: {
                        payload?: {
                            done?: number;
                            total?: number;
                            folded?: number;
                            pending?: number;
                            finished?: boolean;
                        };
                    }) => {
                        if (disposed) return;
                        const payload = event?.payload ?? {};
                        const folded = Number(payload.folded ?? 0);
                        const pending = Number(payload.pending ?? 0);
                        // 计数是**整轮累计值**，取 max 只作防御（乱序事件不应让数字倒退）。
                        feedback.folded = Math.max(feedback.folded, folded);
                        feedback.pending = Math.max(feedback.pending, pending);
                        if (payload.finished) {
                            feedback.finished = true;
                            flushChannelScanFeedback();
                            // 整轮已结束，为下一轮复位（后台扫描会连跑多轮）。
                            feedback.finished = false;
                            feedback.folded = 0;
                            feedback.pending = 0;
                            return;
                        }
                        // 还没有折叠：没有任何需要让界面收敛的状态，不值得排一次重拉。
                        if (feedback.folded <= 0 || feedback.timer != null) return;
                        feedback.timer = setTimeout(() => {
                            feedback.timer = null;
                            flushChannelScanFeedback();
                        }, CHANNEL_SCAN_FEEDBACK_DELAY_MS);
                    },
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // 非 Tauri 环境（浏览器调试）无事件系统：静默跳过。
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (feedback.timer != null) {
                clearTimeout(feedback.timer);
                feedback.timer = null;
            }
            if (unlisten) unlisten();
        };
    }, [flushChannelScanFeedback]);

    const runtimeRef = useRef({
        isPlaying: false,
        hasSynthesized: false,
        toolMode: "draw" as import("./features/session/sessionTypes").ToolMode,
        drawToolMode: "draw" as import("./features/session/sessionTypes").DrawToolMode,
    });

    const playbackSyncInFlightRef = useRef(false);
    /** 在途采样的派发时刻（performance.now()）。见 `PLAYBACK_SYNC_DEADLINE_MS`。 */
    const playbackSyncSinceRef = useRef(0);
    /** 在途采样的票据：只有最后一张能复位在途标志（后到的采样**取代**先前那次）。 */
    const playbackSyncTicketRef = useRef(0);
    /**
     * 一次采样最多挡住后续采样多久。
     *
     * 【为什么必须有】单飞标志的本意是"别把 IPC 堆起来"，但一次慢往返（UI 线程被加载/
     * 发布占用）会让它一直为真，于是**之后所有 tick 都早退** —— 采样通道停摆，而视觉
     * 光标只能领先最后一份采样 100 ms，于是"卡在那里一会儿"。超时放行 = 通道自愈。
     */
    const PLAYBACK_SYNC_DEADLINE_MS = 1000;
    // 按 target 隔离的渲染活跃状态（见 playback_rendering_state 监听器）：
    // 前台（阻塞式）与后台渲染线程并发发射事件，必须分 ref 跟踪才能把
    // "阻塞式前台预渲染"窗口的开关与后台渲染的生命周期解耦。
    const originalRenderActiveRef = useRef(false);
    const backgroundRenderActiveRef = useRef(false);
    // 渲染进度的高水位与 pass 序号（见 playback_rendering_state 监听器）：
    // 后端已保证同轮单调（renderer/progress 的单调闸门），这里再守一道是因为
    // Tauri 事件是异步投递的 —— 旧代渲染线程的迟到事件有可能在 active=false
    // 之后才到达。pass 序号用来区分"新一轮重新起始"与"同一轮回退"：
    // 前者必须放行（打开大工程时每批各跑一轮，每轮都该从 0% 涨到 100%），
    // 后者必须拦下。
    const renderPassRef = useRef<number | null>(null);
    const renderProgressRef = useRef(0);

    const closeWindowNow = useCallback(async () => {
        try {
            await runConfirmedExitClose({
                markAllowClose: () => {
                    allowWindowCloseRef.current = true;
                },
                destroyWindow: async () => {
                    const mod = await loadStandaloneWindowApi();
                    const currentWindow = mod.getCurrentWindow();
                    await currentWindow.destroy();
                },
                closeWindow: async () => {
                    await coreApi.closeWindow();
                },
            });
        } catch (error) {
            allowWindowCloseRef.current = false;
            throw error;
        }
    }, []);

    const promptUnsavedAction = useCallback(
        (mode: "switch" | "exit", action: () => Promise<void>) => {
            pendingUnsavedActionRef.current = action;
            setUnsavedDialog({ open: true, mode });
        },
        [],
    );

    const runOrPromptUnsavedAction = useCallback(
        (mode: "switch" | "exit", action: () => Promise<void>) => {
            if (!projectDirty) {
                // action 可能 reject（如 openProjectFromDialog().unwrap() 后端失败、
                // closeWindowNow 双双失败）：干净工程这一支没有弹窗，若不接住，
                // 拒绝会变成 unhandledrejection 被全局上报当成崩溃。错误状态已由
                // Redux 呈现给用户，这里只需静默吞掉。
                void action().catch(() => {});
                return;
            }
            promptUnsavedAction(mode, action);
        },
        [projectDirty, promptUnsavedAction],
    );

    const executePendingUnsavedAction = useCallback(async () => {
        const action = pendingUnsavedActionRef.current;
        const mode = unsavedDialog.mode;
        pendingUnsavedActionRef.current = null;
        setUnsavedDialog((current) => ({ ...current, open: false }));
        if (action) {
            try {
                await action();
            } catch (error) {
                pendingUnsavedActionRef.current = action;
                setUnsavedDialog({ open: true, mode });
                throw error;
            }
        }
    }, [unsavedDialog.mode]);

    const cancelUnsavedAction = useCallback(() => {
        pendingUnsavedActionRef.current = null;
        setUnsavedDialog((current) => ({ ...current, open: false }));
    }, []);

    const discardUnsavedAndContinue = useCallback(() => {
        void executePendingUnsavedAction().catch(() => {});
    }, [executePendingUnsavedAction]);
    const saveUnsavedAndContinue = useCallback(() => {
        void (async () => {
            try {
                const result = (await (
                    projectPath
                        ? dispatch(saveProjectRemote())
                        : saveProjectAsWithLastFormat(dispatch, store.getState)
                ).unwrap()) as {
                    canceled?: boolean;
                    versionConflict?: boolean;
                };
                if (result?.canceled || result?.versionConflict) {
                    return;
                }
                await executePendingUnsavedAction();
            } catch {
                // Keep the dialog open so the user can retry or cancel.
            }
        })();
    }, [dispatch, executePendingUnsavedAction, projectPath]);

    const showProjectVersionConfirmationIfNeeded = useCallback((result: unknown) => {
        const payload = result as
            | {
                  projectVersionTooNew?: boolean;
                  path?: string;
                  projectFileVersion?: number;
                  currentProjectFileVersion?: number;
              }
            | undefined;
        if (payload?.projectVersionTooNew && payload.path) {
            setProjectVersionDialog({
                open: true,
                path: payload.path,
                fileVersion: Number(payload.projectFileVersion ?? 0),
                currentVersion: Number(payload.currentProjectFileVersion ?? 0),
            });
        }
    }, []);

    const confirmContinueLoadingNewerProject = useCallback(() => {
        const path = projectVersionDialog.path;
        setProjectVersionDialog((current) => ({ ...current, open: false }));
        if (!path) return;
        void dispatch(openProjectFromPathForced(path));
    }, [dispatch, projectVersionDialog.path]);

    const cancelContinueLoadingNewerProject = useCallback(() => {
        setProjectVersionDialog((current) => ({ ...current, open: false }));
    }, []);

    // ── 保存/另存为目标存在版本不一致工程文件时的确认操作 ──
    const {
        cancel: cancelSaveVersionConflict,
        saveAs: saveAsFromVersionConflict,
        overwrite: continueForceSave,
    } = useSaveVersionConflictActions(dispatch, saveVersionConflictDialog);

    const handleNewProject = useCallback(() => {
        runOrPromptUnsavedAction("switch", async () => {
            await dispatch(newProjectRemote()).unwrap();
        });
    }, [dispatch, runOrPromptUnsavedAction]);

    /**
     * 工程库（移动端「打开工程」的入口）。
     *
     * 【为什么移动端不再走 SAF】保存是写进固定目录、打开却要用户自己找一个
     * `.hshp` —— 用户看不到那个目录，于是「我保存的工程去哪了」与「我该打开
     * 哪个文件」两个问题都回答不了。库把打开变成「从列表里点一条」；SAF 保留
     * 给「从设备导入…」。
     */
    const [projectLibraryOpen, setProjectLibraryOpen] = useState(false);

    // 编辑链路埋点的唯一出口（快照被丢弃 / 被推迟都会在这里留下证据）。
    useEditTelemetryFlush();

    const handleOpenProject = useCallback(() => {
        if (appForm() === "mobile") {
            // 未保存改动的确认发生在**真正打开**那一步（`handleOpenRecentProject`），
            // 因此这里只负责把库打开。
            setProjectLibraryOpen(true);
            return;
        }
        runOrPromptUnsavedAction("switch", async () => {
            const result = await dispatch(openProjectFromDialog()).unwrap();
            showProjectVersionConfirmationIfNeeded(result);
        });
    }, [dispatch, runOrPromptUnsavedAction, showProjectVersionConfirmationIfNeeded]);

    const handleOpenRecentProject = useCallback(
        (path: string) => {
            runOrPromptUnsavedAction("switch", async () => {
                const result = await dispatch(openProjectFromPath(path)).unwrap();
                showProjectVersionConfirmationIfNeeded(result);
            });
        },
        [dispatch, runOrPromptUnsavedAction, showProjectVersionConfirmationIfNeeded],
    );

    const handleImportProject = useCallback(async () => {
        try {
            const picked = await dispatch(pickProjectToImport()).unwrap();
            if (!picked?.ok || picked.canceled || !picked.path) {
                return;
            }
            setProjectImportPick({ open: true, path: picked.path });
        } catch {
            // Reducer already surfaces the error.
        }
    }, [dispatch]);

    const handleImportProjectConfirmed = useCallback(
        (options: { placeAtPlayhead: boolean; importTempoMap: boolean }) => {
            const { path } = projectImportPick;
            setProjectImportPick({ open: false, path: null });
            if (!path) return;
            void dispatch(
                importProjectFromPath({
                    projectPath: path,
                    placeAtPlayhead: options.placeAtPlayhead,
                    importTempoMap: options.importTempoMap,
                }),
            );
        },
        [dispatch, projectImportPick],
    );

    const handleExternalFileAction = useCallback(
        (kind: ExternalFileActionKind, path: string) => {
            const normalized = String(path ?? "").trim();
            if (!normalized) return;
            if (kind === "openProject") {
                runOrPromptUnsavedAction("switch", async () => {
                    const result = await dispatch(openProjectFromPath(normalized)).unwrap();
                    showProjectVersionConfirmationIfNeeded(result);
                });
                return;
            }
            if (kind === "importVocalShifter") {
                void dispatch(openVocalShifterFromPath(normalized));
                return;
            }
            if (kind === "importReaper") {
                void dispatch(openReaperFromPath(normalized));
                return;
            }
            if (kind === "importAudio") {
                void dispatch(importAudioFromPath(normalized));
            }
        },
        [dispatch, runOrPromptUnsavedAction, showProjectVersionConfirmationIfNeeded],
    );

    const handleExitApp = useCallback(() => {
        runOrPromptUnsavedAction("exit", closeWindowNow);
    }, [closeWindowNow, runOrPromptUnsavedAction]);

    // macOS LaunchServices / 启动参数的统一入口：先注册 Tauri 监听，再报告
    // 前端就绪，最后消费 pending 路径（详见 useExternalProjectOpen 的时序说明）。
    useExternalProjectOpen(handleExternalFileAction);

    const handleAutoBackupSettingsSaved = useCallback((settings: AutoBackupSettings) => {
        const interval = Number(settings.timedBackupIntervalSec);
        setAutoBackupSettings({
            ...DEFAULT_AUTO_BACKUP_SETTINGS,
            ...settings,
            timedBackupIntervalSec: Number.isFinite(interval)
                ? Math.max(1, Math.floor(interval))
                : DEFAULT_AUTO_BACKUP_SETTINGS.timedBackupIntervalSec,
            timedBackupPathTemplate:
                String(settings.timedBackupPathTemplate ?? "").trim() ||
                DEFAULT_AUTO_BACKUP_SETTINGS.timedBackupPathTemplate,
        });
    }, []);

    useAutoBackupScheduler({
        settings: autoBackupSettings,
        paramsEpoch,
        projectDirty,
        status,
    });

    useEffect(() => {
        void dispatch(fetchTimeline());
        void dispatch(refreshRuntime());

        // loadUiSettings 不在这里发起：UI 设置的唯一一次加载由上方"加载 UI
        // 持久化设置"的 effect 持有（unwrap 后回填 MIDI 字段），否则启动会有
        // 两轮 get_ui_settings 往返（后端的 get_ui_settings 不是纯读）。
        if (!isPluginMode()) void dispatch(loadRecordingSettings());
        // 【必须显式 hydrate】thunk 只负责取回磁盘内容，把结果写进切片是这里的
        // 责任。漏掉这一步的后果不是"界面不好看"，而是**布局永远不落盘**：
        // `hydrated` 闸门始终为 false，持久化副作用永不触发（曾实际发生）。
        void dispatch(loadDockSettings())
            .unwrap()
            .then((payload) => {
                if (
                    import.meta.env.DEV &&
                    new URLSearchParams(window.location.search).has("mock")
                ) {
                    // mock 的设置对象没有 Disk 上的 dock 布局；但必须走真实的
                    // hydrate 路径，让 Dock 的默认工作区立刻可交互。
                    dispatch(hydrateDock({ settings: null, layout: null, mode: "standalone" }));
                    finalizeDockHydration(dispatch, store.getState);
                    return;
                }
                dispatch(hydrateDock(payload));
                // 归一化与面板注册都已完成，此时才能安全处理"套用启动预设"与
                // "把浮窗收回停靠位"这两件事（见 `finalizeDockHydration`）。
                finalizeDockHydration(dispatch, store.getState);
            })
            .catch(() => {
                // 读不到设置时保持出厂布局；`hydrated` 仍为 false，因此不会把
                // 默认布局写回去覆盖磁盘内容。纯浏览器 mock 没有可恢复的磁盘布局，
                // 必须显式 hydrate 一次出厂布局，否则 Dock 的工作区与参数编辑器
                // 根本不会挂载 —— 表现为“界面看得见、下方全空、点击无反应”。
                if (
                    import.meta.env.DEV &&
                    new URLSearchParams(window.location.search).has("mock")
                ) {
                    dispatch(hydrateDock({ settings: null, layout: null, mode: "standalone" }));
                    finalizeDockHydration(dispatch, store.getState);
                }
            });
    }, [dispatch]);

    useEffect(() => {
        let cancelled = false;

        async function loadAutoBackupSettings() {
            if (isPluginMode()) return;
            try {
                const settings = await projectApi.getAutoBackupSettings();
                if (cancelled || !settings) return;
                handleAutoBackupSettingsSaved(settings);
            } catch {
                // 保持默认配置。
            }
        }

        void loadAutoBackupSettings();
        return () => {
            cancelled = true;
        };
    }, [handleAutoBackupSettingsSaved]);

    // ── 后台预渲染：paramsEpoch 变更时自动触发 ──────────────────────────────────
    const autoBackgroundRender = useAppSelector((state) => state.session.autoBackgroundRender);
    const prevParamsEpochRef = useRef(paramsEpoch);
    useEffect(() => {
        if (isPluginMode() || !autoBackgroundRender) return;
        // 跳过初始加载（prevParamsEpochRef 与当前 epoch 相同时跳过）
        if (prevParamsEpochRef.current === paramsEpoch) return;
        prevParamsEpochRef.current = paramsEpoch;

        // 防抖：延迟 200ms 后再触发，避免连续编辑时频繁启动渲染线程
        const timer = setTimeout(() => {
            void (async () => {
                try {
                    const result = await webApi.startBackgroundRender();
                    if (result?.skipped) {
                        // 已在渲染中，无需重复启动
                        return;
                    }
                } catch {
                    // 静默失败；后台渲染为可选增强功能
                }
            })();
        }, 200);

        return () => clearTimeout(timer);
    }, [paramsEpoch, autoBackgroundRender]);

    useEffect(() => {
        function onOpenProjectPath(event: Event) {
            const detail = (event as CustomEvent<ExternalFileActionDetail>).detail;
            const path = String(detail?.path ?? "").trim();
            const kind = detail?.kind ?? detectExternalActionKindFromPath(path);
            if (!path || !kind) return;
            handleExternalFileAction(kind, path);
        }

        window.addEventListener(OPEN_PROJECT_PATH_EVENT, onOpenProjectPath as EventListener);
        return () => {
            window.removeEventListener(OPEN_PROJECT_PATH_EVENT, onOpenProjectPath as EventListener);
        };
    }, [handleExternalFileAction]);

    // 文件浏览器拖拽工程文件 → "导入工程"：携带路径打开导入选项对话框。
    useEffect(() => {
        function onImportProjectPick(event: Event) {
            const path = String(
                (event as CustomEvent<{ path?: string }>).detail?.path ?? "",
            ).trim();
            if (!path) return;
            setProjectImportPick({ open: true, path });
        }

        window.addEventListener(IMPORT_PROJECT_PICK_EVENT, onImportProjectPick as EventListener);
        return () => {
            window.removeEventListener(
                IMPORT_PROJECT_PICK_EVENT,
                onImportProjectPick as EventListener,
            );
        };
    }, []);

    /*
     * 文件浏览器右键「导入 MIDI…」：MIDI 导入对话框的十余项选项状态都由本组件持有
     * （见 `midiClip*` 一组 state），只有它能在任何面板布局下渲染那个对话框。
     * 文件浏览器因此只发一条请求，这里接住并用自己的默认值打开。
     */
    useEffect(() => {
        function onImportMidi(event: Event) {
            const detail = (event as CustomEvent<ImportMidiRequestDetail>).detail;
            const path = String(detail?.path ?? "").trim();
            if (!path) return;
            setMidiClipPath(path);
            setMidiClipStartSec(detail?.startSec ?? 0);
            setMidiClipTrackId(detail?.trackId ?? null);
            setMidiClipClipboardGuid(null);
            // 插件模式不再需要在这里拦截：对话框自己会把导入目标锁到音高曲线
            // （见 `MidiTrackSelectDialog` 的 `canImportMidiAsClip`）。
            openMidiClipDialog(true);
        }

        window.addEventListener(IMPORT_MIDI_PATH_EVENT, onImportMidi as EventListener);
        return () => {
            window.removeEventListener(IMPORT_MIDI_PATH_EVENT, onImportMidi as EventListener);
        };
    }, [openMidiClipDialog]);

    useEffect(() => {
        runtimeRef.current = {
            isPlaying: Boolean(runtimeIsPlaying),
            hasSynthesized: Boolean(runtimeHasSynthesized),
            toolMode,
            drawToolMode,
        };
    }, [runtimeIsPlaying, runtimeHasSynthesized, toolMode, drawToolMode]);

    useEffect(() => {
        let disposed = false;
        let unlisten: null | (() => void) = null;

        async function setup() {
            try {
                const mod = await loadStandaloneWindowApi();
                if (disposed) return;
                const currentWindow = mod.getCurrentWindow();
                unlisten = await currentWindow.onCloseRequested(
                    createWindowCloseGuard({
                        isDisposed: () => disposed,
                        consumeAllowClose: () => {
                            const allowed = allowWindowCloseRef.current;
                            allowWindowCloseRef.current = false;
                            return allowed;
                        },
                        isProjectDirty: () => store.getState().session.project.dirty,
                        getProjectMeta: projectApi.getProjectMeta,
                        promptSave: () => promptUnsavedAction("exit", closeWindowNow),
                        closeWindow: closeWindowNow,
                    }),
                );
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // 非 Tauri 环境：忽略窗口关闭事件监听失败
            }
        }

        void setup();
        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, [closeWindowNow, promptUnsavedAction]);

    // 检测已导入的媒体源文件是否被外部修改或删除。
    // 触发时机：窗口重新获得焦点，以及工程/导入内容刚替换完成时。
    const checkSourceFileChanges = useCallback(async () => {
        if (isPluginMode()) return;
        if (
            sourceFileCheckBusyRef.current ||
            sourceFileChangeHandlingRef.current ||
            sourceFileDialogOpenRef.current
        ) {
            return;
        }
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const ignored = ignoredSourcePathsRef.current;
            const changes = normalizeSourceFileChanges(result?.changed ?? []).filter(
                (change) => !ignored.has(change.source_path),
            );

            const modified = changes.filter((change) => change.change === "modified");

            // 设置开启时，后台自动重新加载“已修改”的文件，不弹出确认窗口。
            if (autoReloadModifiedMedia && modified.length > 0) {
                sourceFileChangeHandlingRef.current = true;
                try {
                    const uniqueByPath = new Map<string, SourceFileChange>();
                    for (const change of modified) {
                        if (!uniqueByPath.has(change.source_path)) {
                            uniqueByPath.set(change.source_path, change);
                        }
                    }
                    for (const item of uniqueByPath.values()) {
                        try {
                            await dispatch(
                                replaceClipSourceRemote({
                                    clipIds: item.clip_id ? [item.clip_id] : [],
                                    newSourcePath: item.source_path,
                                    replaceSameSource: true,
                                }),
                            ).unwrap();
                        } catch {
                            // 单个文件失败时继续处理其他文件；稍后统一复核。
                        }
                    }
                } finally {
                    sourceFileChangeHandlingRef.current = false;
                }

                const refreshed = (await webApi.checkSourceFilesChanged()) as
                    { changed?: SourceFileChange[] } | undefined;
                const remaining = normalizeSourceFileChanges(refreshed?.changed ?? []).filter(
                    (change) => !ignored.has(change.source_path),
                );

                if (remaining.length > 0) {
                    markMissingSourceFilesUnavailable(remaining);
                    const items = remaining.map((change) => ({
                        ...change,
                        action: "pending" as const,
                    }));
                    sourceFileInitialChangesRef.current = items;
                    sourceFileDialogOpenRef.current = true;
                    setSourceFileChangedDialog({ open: true, changes: items });
                }
                return;
            }

            if (changes.length > 0) {
                markMissingSourceFilesUnavailable(changes);
                const items = changes.map((change) => ({ ...change, action: "pending" as const }));
                sourceFileInitialChangesRef.current = items;
                sourceFileDialogOpenRef.current = true;
                setSourceFileChangedDialog({
                    open: true,
                    changes: items,
                });
            }
        } catch {
            // 静默失败；此检测为可选增强功能
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, [autoReloadModifiedMedia, dispatch]);

    // 窗口已打开时执行“刷新”：按 clip_id / 路径匹配后端最新状态。
    // 现有条目永不删除；已替换文件失效时回退为原始文件的“已删除”状态。
    const refreshSourceFileChanges = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) {
            return;
        }
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const rawChanges = normalizeSourceFileChanges(result?.changed ?? []);

            // 【为什么副作用不在 setState updater 里】React（StrictMode 下尤甚）
            // 可能对同一 update 双调 updater。初始变更集的登记是一次性副作用，
            // 查重以 ref 自身为事实源，放到 updater 外一次完成。
            const initialChanges = sourceFileInitialChangesRef.current;
            const additions = rawChanges.filter(
                (change) => !initialChanges.some((item) => item.clip_id === change.clip_id),
            );
            if (additions.length > 0) {
                sourceFileInitialChangesRef.current = [
                    ...initialChanges,
                    ...additions.map((change) => ({ ...change, action: "pending" as const })),
                ];
            }
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                open: true,
                changes: mergeLatestSourceFileChanges(prev.changes, rawChanges),
            }));

            markMissingSourceFilesUnavailable(rawChanges);
        } catch {
            // 刷新失败时保持当前列表，避免误导用户。
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, []);

    useEffect(() => {
        function onFocus() {
            // 窗口仍然打开时执行刷新而不是重新弹窗；窗口未打开时才执行常规检测。
            if (sourceFileDialogOpenRef.current) {
                void refreshSourceFileChanges();
            } else {
                void checkSourceFileChanges();
            }
        }
        window.addEventListener("focus", onFocus);
        return () => {
            window.removeEventListener("focus", onFocus);
        };
    }, [checkSourceFileChanges, refreshSourceFileChanges]);

    useEffect(() => {
        if (SOURCE_FILE_CHECK_TRIGGER_STATUSES.has(status)) {
            void checkSourceFileChanges();
        }
    }, [status, checkSourceFileChanges]);

    // 文件菜单：重新捕获缺失媒体。
    // 清除本会话的忽略记录，重新拉取所有缺失/修改的媒体并始终打开窗口（列表可为空）。
    const handleRecaptureMissingMedia = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) return;
        ignoredSourcePathsRef.current.clear();
        sourceFileDialogOpenRef.current = false;
        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const changes = normalizeSourceFileChanges(result?.changed ?? []);
            markMissingSourceFilesUnavailable(changes);
            const items = changes.map((change) => ({ ...change, action: "pending" as const }));
            sourceFileInitialChangesRef.current = items;
            sourceFileDialogOpenRef.current = true;
            setSourceFileChangedDialog({ open: true, changes: items });
        } catch {
            // 读取失败时也打开空窗口，让用户可再次手动操作。
            sourceFileInitialChangesRef.current = [];
            sourceFileDialogOpenRef.current = true;
            setSourceFileChangedDialog({ open: true, changes: [] });
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, []);

    const updateSourceFileChangeItem = useCallback(
        (
            clipId: string,
            patch: Partial<
                Pick<
                    SourceFileChangedItem,
                    | "action"
                    | "reloadedPath"
                    | "reloadAttempted"
                    | "change"
                    | "candidates"
                    | "selectedCandidatePath"
                >
            >,
        ) => {
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                changes: prev.changes.map((item) =>
                    item.clip_id === clipId ? { ...item, ...patch } : item,
                ),
            }));
        },
        [],
    );

    const ignoreSourceFileChangeItem = useCallback(
        (item: SourceFileChangedItem) => {
            if (item.action === "processing") return;
            // 本次会话内不再重复提示该源文件路径。
            ignoredSourcePathsRef.current.add(item.source_path);
            // 被忽略的文件不再继续请求/展示波形分析；若已缓存的数据仍可正常显示。
            waveformMipmapStore.markUnavailable(item.source_path);
            updateSourceFileChangeItem(item.clip_id, { action: "ignored" });
        },
        [updateSourceFileChangeItem],
    );

    const ignoreAllSourceFileChanges = useCallback(() => {
        if (sourceFileChangeHandlingRef.current) return;
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        if (targets.length === 0) return;

        for (const item of targets) {
            ignoredSourcePathsRef.current.add(item.source_path);
            waveformMipmapStore.markUnavailable(item.source_path);
        }
        const ignoredClipIds = new Set(targets.map((item) => item.clip_id));
        setSourceFileChangedDialog((prev) => ({
            ...prev,
            changes: prev.changes.map((item) =>
                ignoredClipIds.has(item.clip_id) ? { ...item, action: "ignored" } : item,
            ),
        }));
    }, [sourceFileChangedDialog.changes]);

    const applySourceFileReplacement = useCallback(
        async (
            item: SourceFileChangedItem,
            replacementPath: string,
            mode: "reload" | "replace",
        ) => {
            if (item.action === "processing" || sourceFileChangeHandlingRef.current) {
                return false;
            }

            updateSourceFileChangeItem(item.clip_id, { action: "processing" });
            sourceFileChangeHandlingRef.current = true;
            try {
                await dispatch(
                    replaceClipSourceRemote({
                        clipIds: item.clip_id ? [item.clip_id] : [],
                        newSourcePath: replacementPath,
                        replaceSameSource: true,
                    }),
                ).unwrap();
                updateSourceFileChangeItem(item.clip_id, {
                    action: mode === "reload" ? "reloaded" : "replaced",
                    reloadedPath: replacementPath,
                    selectedCandidatePath: undefined,
                });
                return true;
            } catch {
                // 已处理过的条目再次重选失败时保留原状态；未处理条目才显示失败。
                if (item.action === "reloaded" || item.action === "replaced") {
                    updateSourceFileChangeItem(item.clip_id, { action: item.action });
                } else if (item.action === "ignored") {
                    updateSourceFileChangeItem(item.clip_id, { action: "ignored" });
                } else {
                    updateSourceFileChangeItem(item.clip_id, { action: "failed" });
                }
                return false;
            } finally {
                sourceFileChangeHandlingRef.current = false;
            }
        },
        [dispatch, updateSourceFileChangeItem],
    );

    const replaceSourceFileChangeItem = useCallback(
        async (item: SourceFileChangedItem) => {
            if (item.action === "processing" || sourceFileChangeHandlingRef.current) {
                return;
            }

            const dialogTitle = t("recapture_missing_media_replace_dialog_title").replace(
                "{name}",
                item.clip_name || item.source_path,
            );
            // 对话框 IPC 失败时保持原状态：调用方是 `void`（点击 / 批量按钮），
            // 未捕获的 rejection 会进全局 unhandledrejection，被当作疑似崩溃
            // 刷进诊断日志。与 searchSourceFileReplacements 的对话框口径一致。
            let picked: { ok: boolean; canceled?: boolean; path?: string } | undefined;
            try {
                picked = await coreApi.openAudioDialogForSource(item.source_path, dialogTitle);
            } catch {
                return;
            }
            if (!picked?.ok || picked.canceled || !picked.path) {
                // 取消时保留原状态（含“已忽略 / 已重新加载 / 已替换”）。
                return;
            }
            await applySourceFileReplacement(item, picked.path, "replace");
        },
        [applySourceFileReplacement, t],
    );

    const reloadSourceFileChangeItem = useCallback(
        async (item: SourceFileChangedItem) => {
            if (
                item.action === "processing" ||
                item.change !== "modified" ||
                sourceFileChangeHandlingRef.current
            ) {
                return;
            }

            // 按下“重新加载”后，该按钮语义立即转为“替换”。
            updateSourceFileChangeItem(item.clip_id, {
                action: "processing",
                reloadAttempted: true,
            });
            sourceFileChangeHandlingRef.current = true;
            let becameMissing = false;
            try {
                const result = (await webApi.checkSourceFilesChanged()) as
                    { changed?: SourceFileChange[] } | undefined;
                const latest = normalizeSourceFileChanges(result?.changed ?? []).find(
                    (change) =>
                        change.clip_id === item.clip_id ||
                        change.source_path === item.source_path ||
                        (item.reloadedPath && change.source_path === item.reloadedPath),
                );
                if (latest?.change === "deleted") {
                    // 用户在点击后中途删除了文件：状态从“已修改”变为“已删除”，
                    // 按钮转成“替换”，无需额外弹窗。
                    updateSourceFileChangeItem(item.clip_id, {
                        action: "failed",
                        change: "deleted",
                    });
                    becameMissing = true;
                }
            } catch {
                // 检测失败时不中断，继续尝试按原路径重新加载。
            } finally {
                sourceFileChangeHandlingRef.current = false;
            }

            if (!becameMissing) {
                await applySourceFileReplacement(
                    item,
                    item.reloadedPath ?? item.source_path,
                    "reload",
                );
            }
        },
        [applySourceFileReplacement, updateSourceFileChangeItem],
    );

    const reloadAllModifiedSourceFiles = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.change === "modified" &&
                !item.reloadAttempted &&
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        for (const target of targets) {
            await reloadSourceFileChangeItem(target);
        }
    }, [reloadSourceFileChangeItem, sourceFileChangedDialog.changes]);

    const searchSourceFileReplacements = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.filter(
            (item) =>
                item.action !== "ignored" &&
                item.action !== "reloaded" &&
                item.action !== "replaced" &&
                item.action !== "processing",
        );
        if (targets.length === 0 || sourceFileSearchBusy || sourceFileChangeHandlingRef.current) {
            return;
        }

        let picked: { ok: boolean; canceled?: boolean; path?: string } | undefined;
        try {
            picked = await fileBrowserApi.pickDirectory();
        } catch {
            return;
        }
        if (!picked?.ok || picked.canceled || !picked.path) return;

        setSourceFileSearchBusy(true);
        try {
            const result = await webApi.searchSourceFileReplacements(
                picked.path,
                targets.map((item) => item.clip_id),
                sourceFileSearchMode,
            );
            const targetIds = new Set(targets.map((item) => item.clip_id));
            setSourceFileChangedDialog((prev) => ({
                ...prev,
                changes: prev.changes.map((item) => {
                    if (!targetIds.has(item.clip_id)) return item;
                    const candidates = result.matches?.[item.clip_id] ?? [];
                    return {
                        ...item,
                        candidates,
                        selectedCandidatePath: candidates[0]?.path,
                    };
                }),
            }));
        } catch {
            // 搜索失败保持现有状态；用户可以重新选择文件夹再试。
        } finally {
            setSourceFileSearchBusy(false);
        }
    }, [sourceFileChangedDialog.changes, sourceFileSearchBusy, sourceFileSearchMode]);

    const selectSourceFileMatchCandidate = useCallback(
        (clipId: string, candidatePath: string) => {
            updateSourceFileChangeItem(clipId, { selectedCandidatePath: candidatePath });
        },
        [updateSourceFileChangeItem],
    );

    const applySelectedSourceFileMatch = useCallback(
        async (item: SourceFileChangedItem) => {
            const candidatePath = item.selectedCandidatePath;
            if (!candidatePath) return;
            await applySourceFileReplacement(item, candidatePath, "replace");
        },
        [applySourceFileReplacement],
    );

    const applyAllExactSourceFileMatches = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.flatMap((item) => {
            if (
                item.action === "ignored" ||
                item.action === "reloaded" ||
                item.action === "replaced" ||
                item.action === "processing"
            ) {
                return [];
            }
            const candidates = item.candidates ?? [];
            const exactCandidates = candidates.filter((candidate) => candidate.exact_hash);
            if (exactCandidates.length === 0) return [];
            // 若用户当前选中的恰是哈希完全匹配项，优先尊重用户的选择；
            // 否则按候选顺序取第一个哈希完全匹配项。
            const selected = item.selectedCandidatePath
                ? candidates.find((candidate) => candidate.path === item.selectedCandidatePath)
                : undefined;
            const chosen = selected?.exact_hash ? selected : exactCandidates[0];
            return [{ item, path: chosen.path }];
        });
        for (const target of targets) {
            await applySourceFileReplacement(target.item, target.path, "replace");
        }
    }, [applySourceFileReplacement, sourceFileChangedDialog.changes]);

    const applyAllSelectedSourceFileMatches = useCallback(async () => {
        const targets = sourceFileChangedDialog.changes.flatMap((item) => {
            if (
                item.action === "ignored" ||
                item.action === "reloaded" ||
                item.action === "replaced" ||
                item.action === "processing"
            ) {
                return [];
            }
            const path = item.selectedCandidatePath;
            return path ? [{ item, path }] : [];
        });
        for (const target of targets) {
            await applySourceFileReplacement(target.item, target.path, "replace");
        }
    }, [applySourceFileReplacement, sourceFileChangedDialog.changes]);

    // 全部重置：先刷新最新状态，再恢复为窗口初始的“未处理”快照。
    // 重置时保留“搜索文件夹”已搜索到的候选列表与当前选择，方便用户继续操作。
    const resetAllSourceFileChanges = useCallback(async () => {
        if (sourceFileCheckBusyRef.current || sourceFileChangeHandlingRef.current) return;
        const searchResultsByClipId = new Map(
            sourceFileChangedDialog.changes.map((item) => [
                item.clip_id,
                {
                    candidates: item.candidates,
                    selectedCandidatePath: item.selectedCandidatePath,
                },
            ]),
        );
        const attachSearchResults = (item: SourceFileChangedItem): SourceFileChangedItem => {
            const saved = searchResultsByClipId.get(item.clip_id);
            if (!saved) return item;
            return { ...item, ...saved };
        };

        sourceFileCheckBusyRef.current = true;
        try {
            const result = (await webApi.checkSourceFilesChanged()) as
                { changed?: SourceFileChange[] } | undefined;
            const rawChanges = normalizeSourceFileChanges(result?.changed ?? []);
            const baseItems = sourceFileInitialChangesRef.current.map((item) => ({ ...item }));
            const changes = mergeLatestSourceFileChanges(baseItems, rawChanges)
                .map((item) => resetSourceFileItemToPending(item))
                .map(attachSearchResults)
                .map(defaultSelectedCandidatePath);
            for (const item of changes) {
                ignoredSourcePathsRef.current.delete(item.source_path);
            }
            sourceFileInitialChangesRef.current = changes.map((item) => ({ ...item }));
            setSourceFileChangedDialog((prev) => ({ ...prev, open: true, changes }));
        } catch {
            // 读取失败时仍恢复到初始快照，避免列表停留在错误状态。
            const changes = sourceFileInitialChangesRef.current
                .map((item) => ({
                    ...resetSourceFileItemToPending(item),
                }))
                .map(attachSearchResults)
                .map(defaultSelectedCandidatePath);
            for (const item of changes) {
                ignoredSourcePathsRef.current.delete(item.source_path);
            }
            setSourceFileChangedDialog((prev) => ({ ...prev, open: true, changes }));
        } finally {
            sourceFileCheckBusyRef.current = false;
        }
    }, [sourceFileChangedDialog.changes]);

    // 单条重置：仅将该条目恢复为窗口打开时的初始状态。
    // 重置时保留该条目“搜索文件夹”搜索到的候选列表与当前选择。
    const resetSourceFileChangeItem = useCallback((clipId: string) => {
        setSourceFileChangedDialog((prev) => ({
            ...prev,
            changes: prev.changes.map((item) => {
                if (item.clip_id !== clipId) return item;
                const initial = sourceFileInitialChangesRef.current.find(
                    (candidate) => candidate.clip_id === clipId,
                );
                const restored = initial
                    ? resetSourceFileItemToPending({ ...initial })
                    : resetSourceFileItemToPending(item);
                const merged = defaultSelectedCandidatePath({
                    ...restored,
                    candidates: item.candidates,
                    selectedCandidatePath: item.selectedCandidatePath,
                } as SourceFileChangedItem);
                if (restored.source_path) {
                    ignoredSourcePathsRef.current.delete(restored.source_path);
                }
                return merged;
            }),
        }));
    }, []);

    const closeSourceFileChangedDialog = useCallback(() => {
        setSourceFileChangedDialog((prev) => ({ ...prev, open: false }));
    }, []);

    // 参数线上移/下移的长按重复：上一拍尚未完成（后端请求仍在途中）时
    // 跳过本拍，避免 50ms 节奏下 IPC 与历史检查点堆积。
    const paramShiftBusyRef = useRef(false);

    // 统一快捷键处理（通过 keybindings 模块管理，用户可自定义）
    const handleKeybindingAction = useCallback(
        (
            actionId: ActionId,
            stroke: HostKeyStroke,
            surfaceOverride?: EditSurfaceId | null,
            dispatchContext: ActionDispatchContext = DEFAULT_DISPATCH,
        ) => {
            // 【长按重复只属于真键盘】合成派发（菜单 / 抽屉 / 快捷面板 / 独立窗口）
            // 没有 `keyup` 可等，一旦布防就永不停止 —— 用户「点一下撤销」会变成
            // 「每 50ms 撤一次」。判据集中在 dispatchContext，不散在 8 个调用点。
            const allowHoldRepeat = dispatchContext.repeat;
            // 独立窗口交回的快捷键带 sourceSurface：不能再用主窗口自己的 getActiveSurface，
            // 否则会把卫星参数编辑器的操作误路由到主窗口时间轴。
            const activeSurface = surfaceOverride ?? getActiveSurface();
            if (!pluginAllowsAction(actionId, activeSurface)) {
                // 【为什么不再静默】快捷键被拒此前是彻底的 no-op：菜单项上有 tooltip 说明，
                // 键盘却没有任何可以挂说明的表面 —— 用户按了没反应，只能当成 bug。
                // 状态栏是现成的短时效提示位（渲染缓存统计 / 自动声道折叠都在用它），
                // 因此这里只补一句"为什么"，不引入新的 UI 表面。
                //
                // 【但"为什么"要分两类】插件用不上的键里有一类，用户的本意压根不是让插件
                // 去做 —— 典型是不支持 ARA 的宿主里按 Space：他想让**宿主**播放。对这类键
                // 说"当前宿主没有提供这个接口"是把他往死路上指。所以先问让路判定：
                // 能还的就还给宿主，还成了就什么都不说。
                const relay = classifyHostKeyRelay(
                    actionId,
                    activeSurface,
                    stroke,
                    hostKeyRelayEnv(),
                );
                if (relay) {
                    void relayHostKey(relay).then((outcome) => {
                        // 只有"连让都没让成"（键不在让路键表里）才回落旧文案；
                        // 其余情况按设计保持沉默 —— 让路成没成的证据在 `[relay]`
                        // 诊断日志与诊断包读数里（提示事件已随 17d6f2cf 删除）。
                        if (outcome !== "unsupported") return;
                        const text = capabilityDeniedText(actionId, activeSurface);
                        if (text) showNotice(text, 4000, "warning");
                    });
                    return false;
                }
                const deniedText = capabilityDeniedText(actionId, activeSurface);
                if (deniedText) showNotice(deniedText, 4000, "warning");
                return false;
            }
            // ── 参数块动作通道 ──
            // 块动作拥有独立的 ActionId 与 paramEditorBlock 作用域；这里只负责
            // 在正确的活动表面/工具下派发，具体编辑由面板消费。
            const blockOp = PARAM_BLOCK_ACTION_TO_OP[actionId];
            if (blockOp) {
                const channel = resolveParamBlockEditChannel(
                    activeSurface,
                    store.getState().session,
                );
                if (channel) {
                    window.dispatchEvent(
                        new CustomEvent(channel, { detail: { op: blockOp, stroke } }),
                    );
                }
                return;
            }
            // ── 编辑操作统一路由 ──
            // clip.* 与 pianoRoll.* 的同义绑定（Ctrl+C/X/V）归一为同一编辑 op
            // 后定向派发到唯一执行者 —— 事件名即契约：hifi:editOp 只属于
            // 参数编辑器，hifi:timelineEditOp 只属于时间轴，消费者不再自行
            // 判断焦点。裁决规则见 focusRouting：复制/剪切按活动编辑表面
            // （focusSurface，由最后一次 pointerdown 落点驱动）；粘贴按剪贴板
            // 载荷类型（last-copy-wins，内容路由见 resolvePasteRoute），槽位
            // 为空/外来数据时才按活动表面兜底。
            const editOp = ACTION_TO_EDIT_OP[actionId];
            if (editOp) {
                if (editOp === "paste") {
                    // 内容路由（last-copy-wins）：探测剪贴板载荷类型后定向派发。
                    // 键盘事件已在 useKeybindings 同步消费，此处异步探测不影响
                    // 焦点语义；探测失败按外来源/空处理，回退表面裁决。
                    //
                    // 长按重复在这里布防，且**必须与 keydown 同步**（所以在探测
                    // 之前）：holdRepeat 只靠 keyup / blur 终止，若等异步探测返回
                    // 再布防，用户"快速点按"（keyup 早于探测返回）就会留下一个
                    // 永远等不到松键的计时器 —— 一次点按变成无限粘贴。合成派发方
                    // （菜单项、记事本暂存块）不经过这里，因此不会被误装长按。
                    // 重复的每一拍只在通道确认为时间轴时派发，保持"参数编辑器
                    // 粘贴不重复"的既有语义。
                    let channel: EditOpChannel | null = null;
                    const pasteKb = selectMergedKeybindings(store.getState())["clip.paste"];
                    if (pasteKb) {
                        if (allowHoldRepeat)
                            beginHoldRepeat(pasteKb, () => {
                                if (
                                    channel === "hifi:timelineEditOp" &&
                                    pluginAllowsEditChannel(channel, "paste")
                                ) {
                                    window.dispatchEvent(
                                        new CustomEvent(channel, { detail: { op: "paste" } }),
                                    );
                                }
                            });
                    }
                    void (async () => {
                        let kind: string | null = null;
                        try {
                            kind = (await webApi.clipboardKind()).kind ?? null;
                        } catch {
                            // 探测失败不阻塞粘贴。
                        }
                        channel = resolvePasteRoute(kind, activeSurface);
                        if (pluginAllowsEditChannel(channel, "paste")) {
                            window.dispatchEvent(
                                new CustomEvent(channel, { detail: { op: "paste" } }),
                            );
                        }
                    })();
                    return;
                }
                if (editOp === "copy" || editOp === "cut") {
                    // 选择路由（复制时内容尚不存在，看"当前选中了什么"）：仅
                    // 参数线选区 → 参数复制；仅 Clip 选区 → Clip 复制；两者并存
                    // 按 selectionContext（最近被触碰的选区上下文，换轨计入参数
                    // 侧）仲裁；皆空 → 无操作。
                    const session = store.getState().session;
                    const channel = resolveCopyCutRoute({
                        surface: activeSurface,
                        clipSelectionActive:
                            session.multiSelectedClipIds.length > 0 || !!session.selectedClipId,
                        paramSelectionActive: session.paramSelectionActive,
                        selectionContext: session.selectionContext,
                    });
                    if (pluginAllowsEditChannel(channel, editOp)) {
                        window.dispatchEvent(new CustomEvent(channel, { detail: { op: editOp } }));
                    }
                    return;
                }
                if (
                    editOp === "addClipsToParamSelection" ||
                    editOp === "removeClipsFromParamSelection"
                ) {
                    // 音频块范围 → 参数编辑器选区：消费端**只有**参数编辑器，
                    // 因此不按活动表面裁决 —— 焦点在时间轴上时按快捷键同样生效。
                    // 选中了哪些音频块由消费端从 session 读取（选区是权威来源），
                    // 与右键菜单传 clipIds 的路径共用同一实现。
                    window.dispatchEvent(
                        new CustomEvent("hifi:editOp", { detail: { op: editOp } }),
                    );
                    return;
                }
                const channel = resolveEditOpRoute(
                    activeSurface,
                    editOp,
                    store.getState().session.toolMode,
                );
                if (pluginAllowsEditChannel(channel, editOp)) {
                    window.dispatchEvent(new CustomEvent(channel, { detail: { op: editOp } }));
                }
                return;
            }
            // 三种「另存为指定格式」由同一张表驱动（与文件菜单子项共用映射）。
            if (runSaveAsFormatAction(dispatch, actionId)) return;
            switch (actionId) {
                case "playback.toggle":
                case "playback.stop": {
                    // 以 store 实时状态判定播放态：runtimeRef 在 effect 提交后才
                    // 刷新，快速连续按键（播放/停止连打）时会基于过期值对同一
                    // 状态双重派发（连按两次 Space 派发两次 play/两次 stop），
                    // 第二次会把刚建立的播放重新拉回起点（光标小跳）。
                    //
                    // 语义（与 DAW 惯例严格对齐，裁决表见 transportShortcuts）：
                    // - toggle（Space）= 播放 / **暂停**：播放中暂停，光标留在当前
                    //   播放位置；空闲时从光标起播。
                    // - stop（Enter）= 播放 / **停止**：播放中停止，光标回到本次
                    //   起播位置（restoreAnchor）；空闲时同样从光标起播。
                    //
                    // 空闲时的起播分支必须保留：`playOriginal` 已幂等（播放中调用
                    // 为完全 no-op，见 transportThunks），所以这里不会再产生 77553e61
                    // 要修的那种"重复触发把传输层拽回起点"——但缺了它，默认 Enter
                    // 在空闲时什么都不做，与标签「播放 / 停止」和手册相矛盾。
                    const isPlayingNow = Boolean(store.getState().session.runtime.isPlaying);
                    const command = resolveTransportShortcutCommand(actionId, isPlayingNow);
                    if (command === "play") {
                        void dispatch(playOriginal());
                    } else if (command === "stop") {
                        void dispatch(stopAudioPlayback({ restoreAnchor: true }));
                    } else {
                        void dispatch(stopAudioPlayback());
                    }
                    break;
                }
                case "playback.metronome":
                    void dispatch(
                        updateMetronome({
                            metronomeEnabled: !store.getState().session.metronomeEnabled,
                        }),
                    );
                    break;
                case "playback.focusCursor":
                    window.dispatchEvent(new CustomEvent("hifi:focusCursor"));
                    break;
                case "playback.seekLeft":
                    window.dispatchEvent(
                        new CustomEvent("hifi:nudgePlayhead", {
                            detail: { direction: -1 },
                        }),
                    );
                    break;
                case "playback.seekRight":
                    window.dispatchEvent(
                        new CustomEvent("hifi:nudgePlayhead", {
                            detail: { direction: 1 },
                        }),
                    );
                    break;
                case "host.handKeyboardToHost":
                    /*
                     * 把键盘交还宿主：一次性、低频、破坏性（焦点走了要再点回来）。
                     *
                     * 【为什么成功不说话】焦点已经肉眼可见地移到了宿主窗口；再加一条
                     * 绿色状态片只是噪声。失败才说一句 —— 三种失败原因（找不到窗口 /
                     * 系统拒绝 / 本平台没有接口）对用户意味着同一个下一步：点一下宿主。
                     */
                    void handKeyboardToHost().then((outcome) => {
                        if (!outcome.ok) showNotice(t("host_key_focus_failed"), 4000, "warning");
                    });
                    break;
                case "timeline.zoomIn":
                    window.dispatchEvent(
                        new CustomEvent("hifi:zoomTimelineFocus", {
                            detail: { factor: 1.1 },
                        }),
                    );
                    break;
                case "timeline.zoomOut":
                    window.dispatchEvent(
                        new CustomEvent("hifi:zoomTimelineFocus", {
                            detail: { factor: 0.9 },
                        }),
                    );
                    break;
                case "edit.undo": {
                    // 空栈时静默失败：后端回 ok=false，前端不套用任何快照 ——
                    // 界面零刷新零变更、无任何提示（见 sessionSlice 的
                    // undoRemote.fulfilled 空栈分支）。这里仍照常派发，绝不
                    // 用前端镜像把撤销「挡」在门外：镜像万一滞后，被吞掉的
                    // 是用户真实的撤销意图，而多一次空往返没有代价。
                    // 长按 Ctrl+Z = 连续撤销（每拍撤销一步；后端按消息队列
                    // 串行处理，无需忙守卫）；深度镜像（history_state 事件）
                    // 仅用于撤到空栈后停止长按重复。
                    const fire = () => {
                        const hasUndoableStep = store.getState().session.historyUndoDepth > 0;
                        void dispatch(
                            undoRemote({
                                parametersOnly: isPluginMode() && activeSurface === "pianoRoll",
                            }),
                        );
                        return hasUndoableStep;
                    };
                    if (fire() && allowHoldRepeat) {
                        beginHoldRepeat(
                            selectMergedKeybindings(store.getState())["edit.undo"],
                            fire,
                        );
                    }
                    break;
                }
                case "edit.redo": {
                    // 空栈时同样静默失败；长按 Ctrl+Y = 连续重做（同上）。
                    const fire = () => {
                        const hasRedoableStep = store.getState().session.historyRedoDepth > 0;
                        void dispatch(
                            redoRemote({
                                parametersOnly: isPluginMode() && activeSurface === "pianoRoll",
                            }),
                        );
                        return hasRedoableStep;
                    };
                    if (fire() && allowHoldRepeat) {
                        beginHoldRepeat(
                            selectMergedKeybindings(store.getState())["edit.redo"],
                            fire,
                        );
                    }
                    break;
                }
                // edit.selectAll / edit.deselect 由顶部「编辑操作统一路由」按
                // 活动编辑表面定向派发（select 工具下的参数编辑器全选走
                // hifi:editOp，其余走 hifi:timelineEditOp），此处不再重复派发。
                // 布局：全部走 dockApi，与「布局」菜单共用同一份行为实现。
                case "layout.toggleFloat":
                    toggleFloatActive(dispatch, store.getState);
                    break;
                case "layout.focusNext":
                    cycleFocus(dispatch, store.getState, 1);
                    break;
                case "layout.focusPrev":
                    cycleFocus(dispatch, store.getState, -1);
                    break;
                case "layout.maximize":
                    maximizeActive(dispatch);
                    break;
                case "layout.newPanel":
                    addEmptyPanel(dispatch);
                    break;
                case "layout.dissolvePanel":
                    dissolvePanelCommand(dispatch, store.getState);
                    break;
                case "project.new":
                    handleNewProject();
                    break;
                case "project.open":
                    handleOpenProject();
                    break;
                case "project.save":
                    void dispatch(saveProjectRemote());
                    break;
                case "project.saveAs":
                    void saveProjectAsWithLastFormat(dispatch, store.getState);
                    break;
                case "project.export":
                    window.dispatchEvent(
                        new CustomEvent("hifi:openEditDialog", {
                            detail: { dialog: "exportAudio" },
                        }),
                    );
                    break;
                case "project.importMedia":
                    // 多文件/多音轨选择等交互由 MenuBar 的流程处理（与菜单项一致）。
                    window.dispatchEvent(new CustomEvent("hifi:importMediaFromMenu"));
                    break;
                case "project.importMidi":
                    handleImportMidiFromMenu();
                    break;
                case "project.importHifishifter":
                    void handleImportProject();
                    break;
                case "project.importReaper":
                    void dispatch(openReaperFromDialog());
                    break;
                case "project.importVocalShifter":
                    void dispatch(openVocalShifterFromDialog());
                    break;
                case "mode.toggle": {
                    // 工具族切换：选择族 ↔ 上次的绘制族成员。选择族子模式
                    // （range / block）留在 `selectToolMode` 里，由 Tab 回来时恢复。
                    const cur = runtimeRef.current.toolMode;
                    const next = cur === "select" ? runtimeRef.current.drawToolMode : "select";
                    void dispatch(toolModeThunks.setToolModePersistent(next));
                    break;
                }
                case "mode.selectTool":
                    // F7 是参数线选择的直达键：不只是进入选择族，还要强制 range。
                    void dispatch(toolModeThunks.setSelectToolModePersistent("range"));
                    break;
                case "mode.toggleBlockSelection": {
                    // `~` 只管理选择族子模式；从绘制族进入时直达 block。
                    void dispatch(toolModeThunks.toggleSelectToolModePersistent());
                    break;
                }
                case "mode.drawTool":
                    void dispatch(toolModeThunks.setToolModePersistent("draw"));
                    break;
                case "mode.lineTool":
                    void dispatch(toolModeThunks.setToolModePersistent("line"));
                    break;
                case "mode.vibratoTool":
                    void dispatch(toolModeThunks.setToolModePersistent("vibrato"));
                    break;
                case "quickSearch.open":
                    setQuickSearchOpen(true);
                    break;
                case "track.add": {
                    // 新建轨道继承当前选中轨道的轨道层级（同 parentId），
                    // 并紧跟在选中轨道下方插入（同级列表紧后一位）。
                    // 长按 Ctrl+T = 连续添加（每拍读取最新选区，轨道依次向下排）。
                    const fire = () => {
                        const ss = store.getState().session;
                        const placement = computeInsertBelowPlacement(
                            ss.tracks,
                            ss.selectedTrackId,
                        );
                        void dispatch(
                            addTrackRemote({
                                parentTrackId: placement.parentTrackId,
                                index: placement.index,
                            }),
                        );
                        return true;
                    };
                    fire();
                    if (allowHoldRepeat) {
                        beginHoldRepeat(
                            selectMergedKeybindings(store.getState())["track.add"],
                            fire,
                        );
                    }
                    break;
                }
                case "track.clone": {
                    // 长按 Ctrl+D = 连续克隆（每拍克隆当前选中轨道；克隆后后端
                    // 会选中新克隆，因此连续克隆依次向下堆叠）。
                    const fire = () => {
                        const ss = store.getState().session;
                        const selectedId = ss.selectedTrackId;
                        if (!selectedId) return false;
                        void dispatch(duplicateTrackRemote(selectedId));
                        return true;
                    };
                    if (fire() && allowHoldRepeat) {
                        beginHoldRepeat(
                            selectMergedKeybindings(store.getState())["track.clone"],
                            fire,
                        );
                    }
                    break;
                }
                case "track.delete": {
                    const ss = store.getState().session;
                    const selectedId = ss.selectedTrackId;
                    if (!selectedId) break;
                    const selected = ss.tracks.find((t) => t.id === selectedId);
                    // 与菜单一致：只剩下最后一个根轨道时禁止删除根轨道。
                    if (!selected) break;
                    if (!selected.parentId && ss.tracks.filter((t) => !t.parentId).length <= 1) {
                        break;
                    }
                    void dispatch(removeTrackRemote(selectedId));
                    break;
                }
                case "track.selectUp":
                    window.dispatchEvent(
                        new CustomEvent("hifi:selectAdjacentTrack", {
                            detail: { direction: -1 },
                        }),
                    );
                    break;
                case "track.selectDown":
                    window.dispatchEvent(
                        new CustomEvent("hifi:selectAdjacentTrack", {
                            detail: { direction: 1 },
                        }),
                    );
                    break;
                case "track.toggleMute": {
                    // 默认无键位：由用户在快捷键设置中自行绑定。作用于当前
                    // 选中轨道（与轨道头 M 按钮同一后端命令）。
                    const ss = store.getState().session;
                    const trackId = ss.selectedTrackId;
                    const track = trackId ? ss.tracks.find((t) => t.id === trackId) : null;
                    if (!track) break;
                    void dispatch(setTrackStateRemote({ trackId: track.id, muted: !track.muted }));
                    break;
                }
                case "track.toggleSolo": {
                    const ss = store.getState().session;
                    const trackId = ss.selectedTrackId;
                    const track = trackId ? ss.tracks.find((t) => t.id === trackId) : null;
                    if (!track) break;
                    void dispatch(setTrackStateRemote({ trackId: track.id, solo: !track.solo }));
                    break;
                }
                case "pianoRoll.cycleDragDirection": {
                    // 与工具栏方向按钮同源（`resolveDragDirectionTool`：直线 / 颤音共用
                    // vibrato 档，它们是同一条"起点 → 终点"手势）。
                    const ss = store.getState().session;
                    dispatch(cycleDragDirection(resolveDragDirectionTool(ss)));
                    void dispatch(persistUiSettings());
                    break;
                }
                case "pianoRoll.shiftParamUp":
                case "pianoRoll.shiftParamDown":
                case "pianoRoll.shiftParamUpLarge":
                case "pianoRoll.shiftParamDownLarge":
                case "pianoRoll.shiftParamUpSmall":
                case "pianoRoll.shiftParamDownSmall": {
                    // 三档幅度：默认 / 大幅（Shift，音高 = 一个八度等）/
                    // 微调（Ctrl，音高 = 1 音分等），步长见 getParamShiftStep。
                    // 方向/幅度由 resolveParamShiftIntent 统一解析（变体 id
                    // 以 Large/Small 结尾，方向判定不能用 endsWith）。
                    const intent = resolveParamShiftIntent(actionId);
                    if (!intent || intent.selectionOp) break;
                    const isUp = intent.isUp;
                    const magnitude = intent.magnitude;
                    const busyRef = paramShiftBusyRef;
                    // 长按 "=" / "-" / Shift+=" / Ctrl+=" = 连续上移/下移
                    // 参数线。异步链路进行中时跳过本拍，避免 50ms 节奏下
                    // IPC 与历史检查点堆积。
                    const fire = (): boolean => {
                        if (busyRef.current) return false;
                        const ss = store.getState().session;
                        const rootTrkId = resolveRootTrackId(ss.tracks, ss.selectedTrackId);
                        if (!rootTrkId) return false;
                        const editP = ss.editParam;
                        const rootTrk = ss.tracks.find((tr) => tr.id === rootTrkId);
                        // pitch 参数需要 pitch 分析可用才能操作
                        if (editP === "pitch") {
                            if (!rootTrk?.composeEnabled || rootTrk.pitchAnalysisAlgo === "none") {
                                return false;
                            }
                        }
                        const selClipId = ss.selectedClipId;
                        // 优先使用多选 clip 列表，否则 fallback 到单选
                        const multiIds = ss.multiSelectedClipIds;
                        const clipIds =
                            multiIds.length >= 1 ? multiIds : selClipId ? [selClipId] : [];
                        if (clipIds.length === 0) return false;
                        const selClips = ss.clips.filter((c) => clipIds.includes(c.id));
                        if (selClips.length === 0) return false;
                        const minSec = Math.min(...selClips.map((c) => c.startSec));
                        const maxSec = Math.max(...selClips.map((c) => c.startSec + c.lengthSec));
                        // 默认 framePeriodMs = 5
                        const fp = 5;
                        const startFrame = Math.max(0, Math.floor((minSec * 1000) / fp));
                        const frameCount = Math.max(
                            1,
                            Math.min(200_000, Math.ceil(((maxSec - minSec) * 1000) / fp)),
                        );
                        busyRef.current = true;
                        void (async () => {
                            try {
                                let descriptor: ProcessorParamDescriptor | undefined;
                                if (editP !== "pitch" && rootTrk?.pitchAnalysisAlgo) {
                                    const algo = rootTrk.pitchAnalysisAlgo;
                                    let descriptors = processorParamCacheRef.current.get(algo);
                                    if (!descriptors) {
                                        try {
                                            descriptors = await paramsApi.getProcessorParams(algo);
                                            processorParamCacheRef.current.set(algo, descriptors);
                                        } catch {
                                            descriptors = undefined;
                                        }
                                    }
                                    descriptor = descriptors?.find((param) => param.id === editP);
                                }
                                const step = getParamShiftStep(editP, descriptor, magnitude);
                                const delta = isUp ? step : -step;
                                const clampNum = (v: number, minV: number, maxV: number) =>
                                    Math.min(maxV, Math.max(minV, v));
                                const smoothness = clampNum(
                                    Number(ss.edgeSmoothnessPercent) || 0,
                                    0,
                                    100,
                                );
                                const maxTransitionFrames = Math.floor(frameCount / 2);
                                const transitionFrames =
                                    smoothness > 0 && maxTransitionFrames > 0
                                        ? Math.round((smoothness / 100) * maxTransitionFrames)
                                        : 0;
                                const halfSpan = transitionFrames > 0 ? transitionFrames / 2 : 0;
                                const extend = Math.max(0, Math.ceil(halfSpan));
                                const extStart = Math.max(0, startFrame - extend);
                                const extCount =
                                    frameCount + Math.max(0, startFrame - extStart) + extend;
                                const selOffset = startFrame - extStart;

                                const extRes = await paramsApi.getParamFrames(
                                    rootTrkId,
                                    editP,
                                    extStart,
                                    extCount,
                                    1,
                                );
                                if (!extRes?.ok) return;
                                const extPayload = extRes as ParamFramesPayload;
                                const beforeDense = (extPayload.edit ?? []).map(
                                    (v) => Number(v) || 0,
                                );
                                if (beforeDense.length === 0) return;

                                const selEnd = Math.min(
                                    beforeDense.length - 1,
                                    selOffset + frameCount - 1,
                                );
                                if (
                                    selOffset < 0 ||
                                    selOffset >= beforeDense.length ||
                                    selEnd < selOffset
                                ) {
                                    return;
                                }
                                const actualSelLen = selEnd - selOffset + 1;
                                const editedDense = beforeDense.slice();
                                for (let i = 0; i < actualSelLen; i += 1) {
                                    const orig = beforeDense[selOffset + i] ?? 0;
                                    editedDense[selOffset + i] = orig + delta;
                                }

                                if (smoothness > 0 && transitionFrames > 0) {
                                    const calcMean = (arr: number[]) => {
                                        let sum = 0;
                                        let count = 0;
                                        for (let i = 0; i < actualSelLen; i += 1) {
                                            const v = Number(arr[selOffset + i] ?? 0);
                                            if (editP === "pitch" && v === 0) continue;
                                            sum += v;
                                            count += 1;
                                        }
                                        return { sum, count };
                                    };

                                    const beforeMean = calcMean(beforeDense);
                                    const afterMean = calcMean(editedDense);
                                    const meanDelta =
                                        beforeMean.count > 0 && afterMean.count > 0
                                            ? Math.abs(
                                                  afterMean.sum / afterMean.count -
                                                      beforeMean.sum / beforeMean.count,
                                              )
                                            : 0;

                                    let boundaryDelta = 0;
                                    let boundaryCount = 0;
                                    if (selOffset > 0) {
                                        boundaryDelta += Math.abs(
                                            Number(beforeDense[selOffset] ?? 0) -
                                                Number(beforeDense[selOffset - 1] ?? 0),
                                        );
                                        boundaryCount += 1;
                                    }
                                    if (selEnd < beforeDense.length - 1) {
                                        boundaryDelta += Math.abs(
                                            Number(beforeDense[selEnd] ?? 0) -
                                                Number(beforeDense[selEnd + 1] ?? 0),
                                        );
                                        boundaryCount += 1;
                                    }
                                    const boundaryMean =
                                        boundaryCount > 0 ? boundaryDelta / boundaryCount : 0;
                                    const changeFactor = clampNum(
                                        meanDelta / (meanDelta + boundaryMean + 1e-6),
                                        0,
                                        1,
                                    );

                                    if (changeFactor > 0) {
                                        const snapshot = editedDense.slice();
                                        const span = Math.max(1e-9, 2 * halfSpan);
                                        if (selOffset > 0) {
                                            const left = Math.max(
                                                0,
                                                Math.floor(selOffset - halfSpan),
                                            );
                                            const right = Math.min(
                                                editedDense.length - 1,
                                                Math.ceil(selOffset + halfSpan),
                                            );
                                            for (let idx = left; idx <= right; idx += 1) {
                                                const t = clampNum(
                                                    (idx - (selOffset - halfSpan)) / span,
                                                    0,
                                                    1,
                                                );
                                                const outsideIdx = Math.min(selOffset - 1, idx);
                                                const insideIdx = Math.max(selOffset, idx);
                                                const outsideVal =
                                                    snapshot[outsideIdx] ?? editedDense[idx];
                                                const insideVal =
                                                    snapshot[insideIdx] ?? editedDense[idx];
                                                const smoothed =
                                                    outsideVal + (insideVal - outsideVal) * t;
                                                editedDense[idx] =
                                                    snapshot[idx] +
                                                    (smoothed - snapshot[idx]) * changeFactor;
                                            }
                                        }
                                        if (selEnd < editedDense.length - 1) {
                                            const left = Math.max(0, Math.floor(selEnd - halfSpan));
                                            const right = Math.min(
                                                editedDense.length - 1,
                                                Math.ceil(selEnd + halfSpan),
                                            );
                                            for (let idx = left; idx <= right; idx += 1) {
                                                const t = clampNum(
                                                    (idx - (selEnd - halfSpan)) / span,
                                                    0,
                                                    1,
                                                );
                                                const insideIdx = Math.min(selEnd, idx);
                                                const outsideIdx = Math.max(selEnd + 1, idx);
                                                const insideVal =
                                                    snapshot[insideIdx] ?? editedDense[idx];
                                                const outsideVal =
                                                    snapshot[outsideIdx] ?? editedDense[idx];
                                                const smoothed =
                                                    insideVal + (outsideVal - insideVal) * t;
                                                editedDense[idx] =
                                                    snapshot[idx] +
                                                    (smoothed - snapshot[idx]) * changeFactor;
                                            }
                                        }
                                    }
                                }

                                await paramsApi.setParamFrames(
                                    rootTrkId,
                                    editP,
                                    extStart,
                                    editedDense,
                                    true,
                                    // 这一笔整段都改过（选区平滑），每一帧都是显式编辑。
                                    new Array<boolean>(editedDense.length).fill(true),
                                );
                                // 通知 PianoRoll 刷新曲线
                                dispatch(checkpointHistory());
                            } finally {
                                busyRef.current = false;
                            }
                        })();
                        return true;
                    };
                    if (fire() && allowHoldRepeat) {
                        beginHoldRepeat(selectMergedKeybindings(store.getState())[actionId], fire);
                    }
                    break;
                }
                case "pianoRoll.shiftParamUpSelection":
                case "pianoRoll.shiftParamDownSelection":
                case "pianoRoll.shiftParamUpSelectionLarge":
                case "pianoRoll.shiftParamDownSelectionLarge":
                case "pianoRoll.shiftParamUpSelectionSmall":
                case "pianoRoll.shiftParamDownSelectionSmall": {
                    // 选择范围平移同样分三档幅度；op 名沿用消费端（PianoRollPanel）
                    // 的既有契约，幅度经事件 detail 透传（解析同上）。
                    const intent = resolveParamShiftIntent(actionId);
                    if (!intent || !intent.selectionOp) break;
                    const op = intent.selectionOp;
                    const magnitude = intent.magnitude;
                    // 长按 "]" / "["（及 Shift/Ctrl 变体）= 连续上移/下移选区
                    // 范围参数线。执行体在 PianoRollPanel，在途标记经
                    // selectionEditInFlight 共享 —— 上一拍未完成时跳过本拍。
                    // 首拍与音频块范围平移同构的守卫：无选区 / 无根轨道 /
                    // pitch 不可用时不布防长按（否则空转重复直至松键）。
                    const fire = (): boolean => {
                        if (isSelectionParamEditInFlight()) return false;
                        const ss = store.getState().session;
                        if (!ss.paramSelectionActive) return false;
                        const rootTrkId = resolveRootTrackId(ss.tracks, ss.selectedTrackId);
                        if (!rootTrkId) return false;
                        if (ss.editParam === "pitch") {
                            const rootTrk = ss.tracks.find((tr) => tr.id === rootTrkId);
                            if (!rootTrk?.composeEnabled || rootTrk.pitchAnalysisAlgo === "none") {
                                return false;
                            }
                        }
                        window.dispatchEvent(
                            new CustomEvent("hifi:editOp", {
                                detail: { op, magnitude },
                            }),
                        );
                        return true;
                    };
                    if (fire() && allowHoldRepeat) {
                        beginHoldRepeat(selectMergedKeybindings(store.getState())[actionId], fire);
                    }
                    break;
                }
                case "edit.pasteVocalShifter":
                    window.dispatchEvent(
                        new CustomEvent("hifi:editOp", {
                            detail: { op: "pasteVocalShifter" },
                        }),
                    );
                    break;
                case "recording.toggle": {
                    const rec = store.getState().recording;
                    if (rec.active) {
                        void dispatch(stopRecordingFlow());
                    } else if (rec.countdownRemaining > 0) {
                        void dispatch(cancelRecordingCountdown());
                    } else {
                        void dispatch(startRecordingFlow());
                    }
                    break;
                }
                case "edit.pasteTracks": {
                    // 长按 = 连续作为新轨道组粘贴。接收端 pasteClipsAtPlayhead
                    // 自带粘贴链守卫（busy/queued），重复事件排队处理、不会并发。
                    // pasteTracks 是时间轴专有操作，固定路由到时间轴通道。
                    const op = "pasteTracks" as const;
                    const fire = () => {
                        window.dispatchEvent(
                            new CustomEvent("hifi:timelineEditOp", { detail: { op } }),
                        );
                        return true;
                    };
                    fire();
                    if (allowHoldRepeat) {
                        beginHoldRepeat(
                            selectMergedKeybindings(store.getState())["edit.pasteTracks"],
                            fire,
                        );
                    }
                    break;
                }
                // 注：edit.pasteVocalShifter（文件型剪贴板）未启用长按重复 ——
                // 其接收端（钢琴卷帘）无粘贴链守卫，50ms 节奏下重复导入同一
                // 剪贴板文件可能并发；且该操作边际收益低。
                // 注：clip.* / pianoRoll.copy|cut|paste / edit.selectAll 等
                // 编辑操作已在函数顶部按活动编辑表面统一路由（focusRouting）。
                default:
                    break;
            }
        },
        [
            dispatch,
            handleNewProject,
            handleOpenProject,
            handleImportMidiFromMenu,
            handleImportProject,
            // 被拒快捷键的说明要写进状态栏提示位（见函数顶部）。`showNotice` 本身是
            // 空依赖的 useCallback，引用恒定，放进依赖不会引起额外重渲染。
            showNotice,
            // 「把键盘交给宿主」失败时要说一句；`t` 只在切换语言时换引用。
            t,
        ],
    );

    useKeybindings(handleKeybindingAction);

    // 独立窗口的全局快捷键没有在主窗口按下的焦点，卫星只负责识别，执行交回这里。
    // 事件 detail 带 sourceWindow/surface，保证编辑目标仍按卫星窗口的实际焦点裁决。
    useEffect(() => {
        const onDetachedShortcut = (event: Event) => {
            const detail = (
                event as CustomEvent<{
                    actionId?: ActionId;
                    stroke?: HostKeyStroke;
                    surface?: EditSurfaceId | null;
                }>
            ).detail;
            if (!detail?.actionId || !detail.stroke) return;
            // 独立窗口转发：**不布防长按重复**。`holdRepeat` 的终止靠主窗口的
            // `keyup`，而用户是在**那个**窗口按的键 —— 松手事件永远到不了这里，
            // 布防就等于一次点击变无限重复（与移动端抽屉同一类缺陷）。
            handleKeybindingAction(detail.actionId, detail.stroke, detail.surface ?? null, {
                source: "shortcut",
                repeat: false,
            });
        };
        window.addEventListener(KEYBINDING_ACTION_EVENT, onDetachedShortcut as EventListener);
        return () =>
            window.removeEventListener(
                KEYBINDING_ACTION_EVENT,
                onDetachedShortcut as EventListener,
            );
    }, [handleKeybindingAction]);

    /*
     * 宿主专属快捷键：把"插件自己占用"的按键集合推给原生。
     *
     * 【为什么原生需要它】让路的方向是"未绑定的键归宿主"，而"未绑定"是一个没法枚举的
     * 补集。反过来，"插件占用了哪些键"恰好是有限的、且前端本来就算得出来（合并后的
     * 键位表）。原生据此拒绝"页面借宿主的手按一个它自己也在用的键" —— 最坏的情形是
     * `Delete`：插件删片段，宿主删它自己的对象。
     *
     * 【为什么也监听 bootstrap 变化】`isPluginMode` 在视图形态确定后才稳定，而绑定
     * 发生在窗口打开之后 —— 只在挂载时算一次会把它永久冻结成"还没就绪"的那个答案。
     */
    const mergedKeybindings = useAppSelector(selectMergedKeybindings);
    useEffect(() => {
        if (!isPluginMode()) return;
        const publish = () => {
            publishOwnedStrokes(collectOwnedStrokes(mergedKeybindings, hostKeyRelayEnv()));
        };
        publish();
        window.addEventListener("hfs-plugin-bootstrap-changed", publish);
        return () => window.removeEventListener("hfs-plugin-bootstrap-changed", publish);
    }, [mergedKeybindings]);

    /*
     * 编辑器路由确定失败（宿主没有把视图连到处理器）。
     *
     * 【为什么必须说一句话】这一条失败的表现是**时间轴完全空白**——不是报错对话框，
     * 是一块什么都没有的界面。用户能做的只有猜。后端已经把原因算出来了
     * （无活实例 / 多个活实例 / 宿主拒绝消息），这里把它摊到状态栏上。
     *
     * 【为什么只说一次】后端只在结论落定时发一次事件；重复提示只会变成噪声。
     */
    useEffect(() => {
        if (!isPluginMode()) return;
        return subscribeEditorRouteNotice(() => {
            showNotice(
                t("editor_route_unavailable"),
                8000,
                "warning",
                t("editor_route_unavailable_hint"),
            );
        });
    }, [showNotice, t]);

    /*
     * 页面就绪上报：让原生侧知道"这套 UI 真的跑起来了"。
     *
     * 【为什么需要它】macOS / Linux 的 WebKit 平台由原生注入一段垫片才有
     * `chrome.webview`（见 `editor/gui/bridge.js`）。页面到底有没有跑起来，只有页面
     * 自己说一句话才算数 —— 否则"白屏"在宿主侧只表现为"面板是空的"，日志里一行都没有。
     * 原生侧收到后打一行 `[gui] page ready after {n}ms`。
     *
     * 【为什么吞掉错误】旧版原生侧没有这条命令（比如 Windows 的构建落后一个版本）。
     * 一条诊断消息的失败绝不该冒到用户面前。
     */
    useEffect(() => {
        if (!isPluginMode()) return;
        void getPluginHost()
            ?.invoke("plugin_ready")
            .catch(() => undefined);
    }, []);

    /*
     * 页面内存自报：让原生侧看得见"渲染进程的堆在往哪走"。
     *
     * 【为什么必须由页面报】Chromium 的 JS 堆只有页面自己看得见；`performance.memory`
     * 是唯一不需要 DevTools 协议的来源。此前原生侧对这块内存**完全盲** —— 用户报的
     * Out of Memory 在插件日志里连一行都没有。
     *
     * 【为什么是 15 s】它是趋势读数而不是实时读数：更密只会把诊断文件刷满，更疏则会在
     * 一次持续数分钟的爬升里只剩两三个点。
     *
     * 【为什么用 setInterval 而不是 requestAnimationFrame】窗口被遮挡或最小化时 rAF 会
     * 停，而内存爬升不会 —— 恰恰是"开着但没人看"的那段时间最容易涨。
     *
     * 【为什么读不到就什么都不发】没有 `performance.memory` 时发全零会让曲线看起来像
     * "内存掉到 0"，比没有读数更误导。
     */
    useEffect(() => {
        if (!isPluginMode()) return;
        const host = getPluginHost();
        if (!host) return;
        const report = () => {
            const memory = (
                performance as Performance & {
                    memory?: { usedJSHeapSize: number; totalJSHeapSize: number };
                }
            ).memory;
            if (!memory || !Number.isFinite(memory.usedJSHeapSize)) return;
            void host
                .invoke("plugin_heap", {
                    usedBytes: memory.usedJSHeapSize,
                    totalBytes: memory.totalJSHeapSize,
                    // DOM 节点数是"界面自己长胖"的独立证据：堆在涨而节点数不变，
                    // 说明是数据对象在累积；两者一起涨才是渲染层的形状。
                    nodes: document.getElementsByTagName("*").length,
                    // 资源条目数（脚本 / 字体 / 图片）。缓冲区上限 250，所以它只回答
                    // "加载过多少"这一件事。
                    resources: performance.getEntriesByType("resource").length,
                })
                .catch(() => undefined);
        };
        report();
        const timer = setInterval(report, 15_000);
        return () => clearInterval(timer);
    }, []);

    /*
     * 原生拖放：把"拖进窗口的文件"变成一次普通导入。
     *
     * 【为什么路径只能由原生给】WebKit 的 `File` 没有磁盘路径（沙箱），所以拖进来的
     * 文件在页面侧只是一坨字节。macOS / Linux 的原语接 `NSDraggingDestination` /
     * `drag-data-received`，把真实路径作为 `native_drop` 事件推上来（见
     * `editor/gui/macos.rs` 与 `linux.rs`）。Windows 走的是 WebView2 的
     * `AdditionalObjects`，那条路在原生侧就改写成 `import_audio_item`，不会到这里。
     *
     * 【为什么落点是播放头】原生交得出"拖进来的是什么文件"，交不出"落在时间线第几秒"
     * —— 拖动根本没进 DOM，没有坐标可算。播放头 + 当前选中轨道是唯一能预期的答案，
     * 也与"文件菜单导入"完全一致。
     */
    /*
     * 宿主传输推送：宿主侧的视图定时器每 20 ms 读一次原子时钟，**变了就发一条事件**。
     *
     * 【为什么不再靠轮询】轮询是"请求-响应"：一次慢回执、一次在途去重、一次乱序丢弃，
     * 任何一环都会变成用户看得见的一次停顿。推送把那一段往返整个删掉，于是"跳到位
     * 之后卡一会儿"这类症状从链路上消失，而不是被调参掩盖。
     *
     * 【为什么是 plugin-only】独立 App 的传输在本进程里，没有宿主定时器可挂 ——
     * 那边继续用轮询（见下面的常驻采样）。
     */
    useEffect(() => {
        if (!isPluginMode()) return;
        let disposed = false;
        let unsubscribe: (() => void) | null = null;
        void listenHostEvent<TransportSample>("transport", (event) => {
            if (event.payload) dispatch(transportPushed(event.payload));
        })
            .then((off) => {
                if (disposed) off();
                else unsubscribe = off;
            })
            .catch(() => undefined);
        return () => {
            disposed = true;
            unsubscribe?.();
        };
    }, [dispatch]);

    useEffect(() => {
        if (!isPluginMode()) return;
        let disposed = false;
        let unsubscribe: (() => void) | null = null;
        // 【为什么补 catch】与同文件所有兄弟调用点同一纪律：插件形态下
        // `pluginHost` 在 dispose 之后（pagehide、会话终态、热重载窗口）会拒绝
        // listen —— 不接住就会进全局 unhandledrejection 上报，被当错误刷屏。
        void listenHostEvent<{ paths?: unknown }>("native_drop", (event) => {
            const paths = Array.isArray(event.payload?.paths)
                ? event.payload.paths.filter(
                      (path): path is string => typeof path === "string" && path.length > 0,
                  )
                : [];
            if (paths.length === 0) return;
            const session = store.getState().session;
            const startSec = session.playheadSec ?? 0;
            // 【"没选中轨" = 未指定，不是"新建轨"】`null` 在这条链上专指"显式新建"
            // （见 `importAudioAtPosition` 的三态说明）；拖放落点没有指定轨道时必须留空，
            // 否则插件里每拖一个文件就多一条宿主轨。
            const trackId = session.selectedTrackId ?? undefined;
            if (paths.length === 1) {
                void dispatch(importAudioAtPosition({ audioPath: paths[0], trackId, startSec }));
            } else {
                void dispatch(
                    importMultipleAudioAtPosition({
                        audioPaths: paths,
                        mode: "across-tracks",
                        trackId,
                        startSec,
                    }),
                );
            }
        })
            .then((off) => {
                if (disposed) off();
                else unsubscribe = off;
            })
            .catch(() => undefined);
        return () => {
            disposed = true;
            unsubscribe?.();
        };
    }, [dispatch]);

    // 活动编辑表面跟踪：document 捕获阶段解析 pointerdown / focusin 落点，
    // 为编辑快捷键（复制/剪切/粘贴等）的归属裁决提供单一事实源 —— 捕获
    // 阶段位于传播链最前端，子元素的 preventDefault / stopPropagation 均
    // 无法逃过解析（时间轴正是靠 preventDefault 自管焦点的）。
    useEffect(() => installWindowEventBridge(), []);
    useEffect(() => installTimelineViewportBridge(), []);
    useEffect(
        () =>
            installFocusSurfaceTracking(() => {
                dispatch(setActiveEditorWindow("main"));
            }),
        [dispatch],
    );

    /*
     * 会话闸门快照：后端编辑会话是否已进入**终态**（文档已关闭 / 宿主从未绑定 ARA）。
     *
     * 【为什么放在这里而不是让每个轮询点各自判断】终态是会话级事实。此前只有
     * `pluginApplyStore` 一个轮询点采纳了后端的 `terminal` 分类，本组件的常驻播放
     * 轮询完全不看 —— 实测在 Cubase 上同一个终态错误被问了 750 次（每 400ms 一次，
     * 持续 5 分钟以上）。订阅闸门之后，终态一落所有轮询**同时**停止，不依赖谁记得
     * 检查。`invoke()` 也会在闸门置位后本地失败，因此即便某个 interval 漏网也不会
     * 产生 IPC（见 `services/invoke.ts`）。
     */
    const sessionEnded =
        useSyncExternalStore(
            subscribeSessionGate,
            getSessionGateSnapshot,
            getSessionGateSnapshot,
        ) !== null;

    useEffect(() => {
        // ★ 常驻轮询（自愈）：播放中 ~30Hz；未播放时低频（400ms）作看门狗。
        //
        // 旧实现在未播放时直接 return（不建 interval），而前端 `isPlaying` 只是
        // 引擎状态的**镜像**：任何一次误翻转（竞态采样的迟到响应、刷新、外部
        // 命令）都会让轮询彻底停摆 —— 前端**再也无法自愈**，于是出现"引擎确实
        // 在播放、音频在响，但播放光标永久冻结"，并且按空格被误判为"未播放"
        // 而重新播放（把传输层 seek 回播放头，音频从头开始）。低频看门狗使镜像
        // 在 ≤~400ms 内自我纠正：首个纠正采样即翻转 isPlaying、恢复 30Hz 与
        // 光标推进。
        //
        // 【为什么终态时直接不建 interval】会话已结束 ⇒ 这个采样永远失败。留着它只会
        // 每 400ms 造一次本地失败（闸门挡掉了 IPC，但定时器本身仍在空转），并让状态栏
        // 持续闪一条没有意义的错误。
        if (sessionEnded) return;
        // 【为什么"宿主受控"就够了】`runtimeIsPlaying` 是**前端镜像**，起播那一瞬它
        // 还是 false（第一次采样甚至还没回来）—— 于是轮询停在 400 ms，光标只能一格
        // 一格地挪，这就是"跳到位之后卡一会儿"里那个"一会儿"的直接来源。
        // `host_authoritative` 说的是"位置来自宿主"，它一旦为真，采样节奏就必须跟上
        // 宿主（33 ms）；播放与否交给后端去答。
        // 【为什么插件形态不再需要 33 ms 档】宿主侧的视图定时器已经在**推**传输读数
        // （见下方的 `transport` 事件），轮询只剩看门狗职责。独立 App 没有推送通道，
        // 保留原节奏。
        const intervalMs = !isPluginMode() && (runtimeIsPlaying || hostAuthoritative) ? 33 : 400;
        const id = window.setInterval(() => {
            // 阻塞式前台预渲染（target="original"）阶段后端还未真正进入 playing，
            // 若此时同步会把前端"准备播放"状态误判为停止，导致 stop 锚点丢失。
            // 后台预渲染（target="background"）是独立线程，播放应正常同步。
            // 读取按 target 隔离的 blocking 镜像：两类渲染并发发射事件，
            // 后台渲染的完成事件不得提前关闭本守卫。
            if (rendering.blocking) return;
            const nowMs = performance.now();
            if (
                playbackSyncInFlightRef.current &&
                nowMs - playbackSyncSinceRef.current < PLAYBACK_SYNC_DEADLINE_MS
            ) {
                return;
            }
            playbackSyncInFlightRef.current = true;
            playbackSyncSinceRef.current = nowMs;
            const ticket = (playbackSyncTicketRef.current += 1);
            // 派发时刻的传输纪元与时钟读数：响应迟到且期间发生过
            // 播放/停止/seek/isPlaying 翻转时，reducer 把该响应按乱序丢弃；
            // 时钟读数用于把采样位置外推到到达时刻（消除 IPC 时延滞后/抖动
            // 造成的视觉跳变）。墙钟（而非 performance.now()）：读数随动作
            // 广播给卫星窗口重放，两窗口的 performance.now() 原点不同、
            // 不可比较（见 transport.ts 的 receivedAtMs 注释）。
            const dispatchedAtMs = Date.now();
            const p = dispatch(
                syncPlaybackState({
                    epoch: store.getState().session._transportEpoch,
                    dispatchedAtMs,
                }),
            ) as unknown as Promise<unknown>;
            // 【为什么先 `catch` 再 `finally`】`finally` 会**原样抛出** rejection，
            // 而这里没有人接 —— IPC 失败会变成未处理拒绝，被全局处理器当成崩溃
            // 上报（"进程已崩溃"的假警报）。先吞掉拒绝，再由 `finally` 复位在途
            // 标志，与其它在途守卫的语义一致（见 `hooks/*Listener` 的 inFlightRef）。
            void p
                .catch(() => {
                    // 失败由 syncPlaybackState 自身记录；这里只负责复位在途标志。
                    // 【为什么不再写"让下一次轮询能重新发起"】终态由会话闸门统一停止
                    // （见上方 `sessionEnded` 与 `services/sessionGate.ts`）；这里只处理
                    // 正常运行时的临时失败。
                })
                .finally(() => {
                    // 【为什么要比票据】超时放行之后可能有两次在途；先到的那次不能
                    // 把后到的那次也"复位"掉 —— 那会让单飞形同虚设（每次都放行）。
                    if (playbackSyncTicketRef.current === ticket) {
                        playbackSyncInFlightRef.current = false;
                    }
                });
        }, intervalMs);
        return () => window.clearInterval(id);
    }, [dispatch, runtimeIsPlaying, hostAuthoritative, rendering.blocking, sessionEnded]);

    useEffect(() => {
        if (!recordingActive || !recordingSettings.autoStopAtSelectionEnd) return;
        // 会话终态：录音流本身已经不可用，这个自动停止看门狗只会空转。
        if (sessionEnded) return;
        if (recordingStartSec == null) return;

        const id = window.setInterval(() => {
            // 【为什么全部经 store.getState() 现读】playbackPositionSec 随播放轮询
            // ~33ms 变化，clips 随拖拽每帧变化 —— 放进闭包/依赖会让本 effect 不停
            // 销毁重建这个 100ms interval（回调永远等不到触发），订阅它们又会拖
            // 整个 AppInner 每帧重渲。选择集在录制期间几乎不变，100ms 一次的
            // 过滤代价可忽略；顺带让录制中途改选区立即生效。
            const session = store.getState().session;
            const positionSec = Number(session.runtime.playbackPositionSec ?? 0);
            const selectedIds = new Set<string>();
            if (session.selectedClipId) selectedIds.add(session.selectedClipId);
            for (const clipId of session.multiSelectedClipIds) selectedIds.add(clipId);
            let endSec = -Infinity;
            for (const clip of session.clips) {
                if (!selectedIds.has(clip.id)) continue;
                const end = Number(clip.startSec) + Number(clip.lengthSec);
                if (Number.isFinite(end) && end > endSec) endSec = end;
            }
            if (!Number.isFinite(endSec)) return;
            if (Number(recordingStartSec) > endSec + 0.05) return;
            if (positionSec >= endSec - 0.05) {
                void dispatch(stopRecordingFlow());
            }
        }, 100);
        return () => window.clearInterval(id);
    }, [
        dispatch,
        recordingActive,
        recordingSettings.autoStopAtSelectionEnd,
        recordingStartSec,
        sessionEnded,
    ]);

    const sourceFileSearchMatchTotal = sourceFileChangedDialog.changes.reduce(
        (total, item) =>
            item.action === "pending" || item.action === "failed"
                ? total + (item.candidates?.length ?? 0)
                : total,
        0,
    );
    const sourceFileSearchExactTotal = sourceFileChangedDialog.changes.reduce(
        (total, item) =>
            item.action === "pending" || item.action === "failed"
                ? total + (item.candidates?.filter((candidate) => candidate.exact_hash).length ?? 0)
                : total,
        0,
    );
    const sourceFileExactApplyTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (item.action !== "pending" && item.action !== "failed") {
            return total;
        }
        return total + (item.candidates?.some((candidate) => candidate.exact_hash) ? 1 : 0);
    }, 0);
    const sourceFileSelectedApplyTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (
            (item.action !== "pending" && item.action !== "failed") ||
            !item.selectedCandidatePath
        ) {
            return total;
        }
        return total + 1;
    }, 0);
    const sourceFileReloadAllTotal = sourceFileChangedDialog.changes.reduce((total, item) => {
        if (
            item.change === "modified" &&
            !item.reloadAttempted &&
            (item.action === "pending" || item.action === "failed")
        ) {
            return total + 1;
        }
        return total;
    }, 0);
    const sourceFileAnyProcessing = sourceFileChangedDialog.changes.some(
        (item) => item.action === "processing",
    );

    // ── 布局持久化 ──────────────────────────────────────────────────
    //
    // 去抖后写回：拖分隔条/移浮窗会在松手瞬间各触发一次布局变化，而后端
    // `save_ui_settings` 是"读-改-写整个配置文件 + 原子替换 + 备份"（约 8 次
    // 文件操作），不宜按次调用。
    //
    // 【闸门】必须等 `hydrated` 为真：切片初始状态是出厂布局，若在读到磁盘
    // 内容之前就写回，用户的布局会被默认值覆盖 —— 也就是"打开应用发现界面
    // 被重置"这类最恼人的故障。
    //
    // 【最大化时也必须跳过】最大化把 `state.layout` 的某个根临时换成单组树，
    // 而 `maximized` 本身刻意不持久化（重启后回到用户排好的布局）。若此刻仍
    // 落盘，写下的就是那棵临时树；用户没还原就退出，原排布被永久覆盖且无从
    // 恢复。`dockMaximized` 进入依赖：还原时它变回 false，effect 重新运行，
    // 恢复后的真实布局随即被保存，去抖不会永久失效。
    useEffect(() => {
        if (!dockHydrated || dockMaximized) return;
        const timer = window.setTimeout(() => {
            void dispatch(persistDockSettings());
        }, dockSettings.saveDebounceMs);
        return () => window.clearTimeout(timer);
    }, [dockLayout, dockSettings, dockHydrated, dockMaximized, dispatch]);

    // ── 面板渲染函数登记 ─────────────────────────────────────────────
    //
    // 停靠系统只负责"把面板摆在哪儿"，面板需要什么 props 仍由 App 提供 ——
    // 这些状态（MIDI 导入对话框、文件浏览器的关闭回调等）的所有者自始至终
    // 是 App，搬进注册表只会变成第二份拷贝。写在渲染期是安全的：写入幂等，
    // 且读取发生在同一趟渲染里更靠后的子组件（见 `panelRenderer` 注释）。
    setPanelRenderer(PANEL_TIMELINE, () => (
        <Suspense fallback={null}>
            <TimelinePanel
                midiClipDialogOpen={midiClipDialogOpen}
                midiClipPath={midiClipPath}
                midiClipStartSec={midiClipStartSec}
                midiClipTrackId={midiClipTrackId}
                midiClipClipboardGuid={midiClipClipboardGuid}
                fillGaps={fillGaps}
                multiTrackMerge={multiTrackMerge}
                importBpmAsProject={importBpmAsProject}
                noteBpmMode={noteBpmMode}
                specifiedBpm={specifiedBpm}
                importPosition={importPosition}
                closeLeadingGap={closeLeadingGap}
                onMidiClipDialogOpenChange={openMidiClipDialog}
                onMidiClipPathChange={setMidiClipPath}
                onMidiClipStartSecChange={setMidiClipStartSec}
                onMidiClipTrackIdChange={setMidiClipTrackId}
                onFillGapsChange={handleFillGapsChange}
                onMultiTrackMergeChange={handleMultiTrackMergeChange}
                onImportBpmAsProjectChange={handleImportBpmAsProjectChange}
                onNoteBpmModeChange={handleNoteBpmModeChange}
                onSpecifiedBpmChange={handleSpecifiedBpmChange}
                onImportPositionChange={handleImportPositionChange}
                onCloseLeadingGapChange={handleCloseLeadingGapChange}
                importTempoMapEnabled={importTempoMapEnabled}
                onImportTempoMapEnabledChange={handleImportTempoMapEnabledChange}
                importTempoMapTempo={importTempoMapTempo}
                onImportTempoMapTempoChange={handleImportTempoMapTempoChange}
                importTempoMapTimeSignature={importTempoMapTimeSignature}
                onImportTempoMapTimeSignatureChange={handleImportTempoMapTimeSignatureChange}
                importTempoMapKeySignature={importTempoMapKeySignature}
                onImportTempoMapKeySignatureChange={handleImportTempoMapKeySignatureChange}
                midiDialogSource={midiDialogSource}
                onMidiDialogSourceChange={setMidiDialogSource}
                importTargetMenu={midiImportTargetMenu}
                onImportTargetMenuChange={handleImportTargetMenuChange}
                importTargetDragDrop={midiImportTargetDragDrop}
                onImportTargetDragDropChange={handleImportTargetDragDropChange}
            />
        </Suspense>
    ));
    // 把窗体身份传进去：参数编辑器要判断"我是否与时间轴上下堆叠"，以决定同步
    // 偏移怎么算（多实例时每个窗体各判各的）。
    setPanelRenderer(PANEL_PARAM_EDITOR, (form) => (
        <Suspense fallback={null}>
            <PianoRollPanel dockFormId={form.id} />
        </Suspense>
    ));
    setPanelRenderer(PANEL_FILE_BROWSER, () => (
        <Suspense fallback={null}>
            <FileBrowserPanel />
        </Suspense>
    ));
    setPanelRenderer(PANEL_UNDO_HISTORY, () => <UndoHistoryPanel />);
    // 外观设置：曾经是独立 OS 窗口（`appearance.html` + 独立 React 根），现在复用
    // 停靠机制 —— 居中浮出、不可停靠、不进「窗口」菜单（见注册表声明）。
    setPanelRenderer(PANEL_APPEARANCE, (form) => (
        <Suspense fallback={null}>
            <AppearanceSettingsPanel formId={form.id} />
        </Suspense>
    ));
    // 宿主链接（仅独立 App）：默认关闭的浮出面板，入口在「视图」菜单。
    // 它取代了旧的 "ARA 宿主连接" —— 宿主导出的是一份磁盘上的工作区，没有实例可连。
    setPanelRenderer(PANEL_HOST_LINK, () => (
        <HostLinkPanel
            dirty={projectDirty}
            onTimelineChanged={async () => {
                await dispatch(fetchTimeline()).unwrap();
            }}
        />
    ));
    // Capture 面板（仅在不支持 ARA 的宿主里出现）：录制宿主播放中的音频。
    // 与 ARA 面板互斥 —— 由后端 `hostKind` 决定，前端不需要自己判断。
    // 记事本走 Suspense：TipTap 那几百 KB 只在真正打开时才拉取。
    setPanelRenderer(PANEL_NOTEBOOK, () => (
        <Suspense fallback={null}>
            <NotebookErrorBoundary>
                <NotebookPanel />
            </NotebookErrorBoundary>
        </Suspense>
    ));

    // ── 外壳装配（见 `shell/AppChrome.tsx`）─────────────────────────────────
    /**
     * 移动外壳派发一条动作。
     *
     * 【为什么复用 `handleKeybindingAction`】它是全仓**唯一**的动作派发器：
     * 快捷键、独立窗口的转发、以及现在的移动抽屉，走的都是同一条路径。
     * 另写一个"执行动作"的 switch 会让移动端与桌面端在某些动作上分叉 ——
     * 而那类分叉只会表现为"这个功能在手机上行为不一样"，很难被注意到。
     */
    const handleMobileAction = useCallback(
        // 移动端抽屉 / 顶栏按钮：合成派发，**永不**布防长按重复。
        // 这正是用户报的「点一下撤销，它自己一直撤」的直接成因：抽屉走的是
        // 同一条派发器，而 `beginHoldRepeat` 只由 `keyup`/`blur` 终止 ——
        // 触摸屏上没有 `keyup`。
        (actionId: ActionId) =>
            handleKeybindingAction(actionId, MOBILE_ACTION_STROKE, null, MOBILE_DISPATCH),
        [handleKeybindingAction],
    );

    /*
     * 状态栏内容。
     *
     * 【为什么抽成变量而不是复制两份 JSX】桌面把它放在底部状态条、移动端放在底栏
     * 最后一行 —— 容器不同、内容相同。复制一份是最容易漂移的写法（改一处忘一处），
     * 而漂移的症状是"手机上看到的状态和桌面上说的不是一回事"。
     */
    const desktopStatusBarContent = (
        <>
            <Flex align="center" gap="1" className="truncate min-w-0">
                {/* 排列规则：**长时效的提示在前，短时效的进度片在后**。
                    绿色提示位（后台缓存统计 / 自动声道折叠）会挂十几秒，而
                    紫色进度片（拉伸、波形分析、渲染…）只是几百毫秒的过客。
                    若把进度片放在前面，它每出现/消失一次，后面所有片就整体
                    横移一次 —— 用户视线里"提示在乱动"。把长时效的钉在最左，
                    短的插在它右侧，左侧位置就永远稳定。 */}
                {noticeText ? (
                    <AppStatusChip tone={noticeTone} tooltip={noticeTooltip || undefined}>
                        {noticeText}
                    </AppStatusChip>
                ) : null}
                {importBusy ? (
                    <AppStatusChip tone="accent">{t("status_importing")}</AppStatusChip>
                ) : null}
                <PitchAnalysisStatusChip />
                <ParamBlockAnalysisStatus enabled />
                <ParamBlockFeedbackChip />
                <ParamDataLoadingChip />
                <AppStatusProgressChips />
                <span
                    className="hs-type-label truncate"
                    style={{
                        ...(error ? { color: "var(--qt-danger-text)" } : {}),
                        ...(statusDetailText ? { cursor: "help" } : {}),
                    }}
                    title={statusDetailText}
                    data-status-detail={statusDetailText ? "1" : undefined}
                >
                    {errorText}
                </span>
            </Flex>
            <PlayheadTimeReadoutSlot slot="statusBar" />
            {isPluginMode() ? (
                <>
                    <PluginApplyStatus
                        onTimelineChanged={async () => {
                            await dispatch(fetchTimeline()).unwrap();
                        }}
                    />
                    <CaptureHostLinkExportControl />
                </>
            ) : null}
        </>
    );

    /*
     * 移动端的状态栏：只留**两件事** —— 一条长时效提示、一条错误。
     *
     * 【为什么不是同一份内容】桌面状态条有 24px 高、整行宽，能摆 6 个进度片；
     * 移动端底栏那一行还要容纳修饰键行与传输按钮，390px 宽装不下 6 个片。而进度
     * 本身在画布上已有反馈（渲染中/分析中会改变光标与波形），这里只留"用户需要
     * 读一句话才能决定下一步"的两类。
     */
    const mobileStatusBar = (
        <div
            className="flex items-center gap-1 truncate px-1 text-qt-micro"
            style={{ minHeight: "var(--qt-bar-status)" }}
        >
            {noticeText ? <AppStatusChip tone={noticeTone}>{noticeText}</AppStatusChip> : null}
            <span className="truncate text-qt-text-muted">{errorText}</span>
        </div>
    );

    /*
     * 菜单栏节点**只构造一次**，桌面与移动共用同一个实例。
     *
     * 【为什么必须是同一个实例】`MenuBar` 内部持有十几套对话框的开关状态，并在
     * `useEffect` 里监听 `hifi:openEditDialog` / `hifi:importMediaFromMenu`。
     * 渲染两份会让同一个事件触发两次、同一个对话框被打开两次；而移动端此前
     * `display:none` 挂载它的理由（对话框宿主）也要求它只有一份。
     *
     * 桌面把它放进 `DesktopChrome` 的菜单槽位；移动端把它放进菜单 sheet
     * （见 `AppChrome` 的 `mobileMenu`）—— 同一时刻只会出现在其中一处。
     */
    const menuBarNode = (
        <MenuBar
            onNewProject={handleNewProject}
            onOpenProject={handleOpenProject}
            onOpenRecentProject={handleOpenRecentProject}
            onRecaptureMissingMedia={handleRecaptureMissingMedia}
            onImportProject={handleImportProject}
            onExit={handleExitApp}
            onImportMidiFromMenu={handleImportMidiFromMenu}
            autoBackupSettings={autoBackupSettings}
            onAutoBackupSettingsSaved={handleAutoBackupSettingsSaved}
            autoReloadModifiedMedia={autoReloadModifiedMedia}
            onAutoReloadModifiedMediaChange={handleAutoReloadModifiedMediaChange}
            loopNewClips={loopNewClips}
            onLoopNewClipsChange={handleLoopNewClipsChange}
        />
    );

    return (
        <AppChrome
            /*
             * 【为什么外壳只有一个装配点】见 `shell/AppChrome.tsx` 的说明：
             * 形态分支、根容器度量（dvh / 安全区 / overflow）、抽屉生命周期必须同时
             * 成立。分散在三处时，漏掉任何一条的症状都是"底部工具栏被手势条盖住 8px"
             * 这种肉眼要盯很久才发现的问题。
             */
            mobileMenu={menuBarNode}
            /*
             * 工具栏的两个宿主：桌面在 `DesktopChrome` 的第二层（菜单与宿主提示条之间），
             * 移动端在工具栏 sheet 里。**同一个组件**，只是 `variant` 不同 —— 控件定义
             * 只有一份，所以"桌面有、手机没有"这类分叉不可能再长出来。
             */
            mobileToolbar={<ToolbarStrip variant="sheet" />}
            desktopHeader={
                <DesktopChrome
                    menuBar={menuBarNode}
                    actionBar={<ActionBar />}
                    notice={
                        isPluginMode() ? (
                            <HostAudioNotice status={hostAudio} restore={hostAudioRestore} />
                        ) : null
                    }
                />
            }
            desktopFooter={
                <Flex
                    align="center"
                    justify="between"
                    className="h-qt-bar-status bg-qt-window border-t border-qt-border px-1 select-none gap-2"
                >
                    {desktopStatusBarContent}
                </Flex>
            }
            mobileTitle={projectName}
            mobileDirty={projectDirty}
            canUndo={historyUndoDepth > 0}
            canRedo={historyRedoDepth > 0}
            isPlaying={Boolean(runtimeIsPlaying)}
            onTogglePlay={() => handleMobileAction("playback.toggle")}
            onStop={() => handleMobileAction("playback.stop")}
            onMobileAction={handleMobileAction}
            mobileStatusBar={mobileStatusBar}
        >
            <AppDialog
                open={Boolean(vocalShifterSkippedFilesDialog?.length)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeVocalShifterSkippedFilesDialog());
                    }
                }}
                title={t("status_error_prefix")}
                description={t("vs_import_skipped_header")}
                size="lg"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        onClick: () => {
                            dispatch(closeVocalShifterSkippedFilesDialog());
                        },
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚。
                 *
                 * 对话框的 body 本身就是 `overflow-y-auto`（见 AppDialog）。这里再放
                 * 一个带 `max-h-[240px]` 的滚动盒，当"描述 + 列表"超过 body 高度时就会
                 * 出现**两条竖直滚动条**，而里面那条滚下去什么也看不到 —— 用户只会以为
                 * 下面还有内容。
                 *
                 * 改法：列表参与 body 的 flex 布局（`flex-1 min-h-0`），body 因此永不
                 * 溢出，只剩一条滚动条。间距用 `pt-2` 而不是 `mt-2`：外边距会把总高撑过
                 * 容器的 100%，又造出溢出。
                 */}
                <div className="flex h-full min-h-0 flex-col pt-2">
                    <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-2 text-qt-xs">
                        {(vocalShifterSkippedFilesDialog ?? []).map((file) => (
                            <div key={file} className="truncate" data-tooltip={file}>
                                • {file}
                            </div>
                        ))}
                    </div>
                </div>
            </AppDialog>

            <AppDialog
                open={Boolean(reaperSkippedFilesDialog?.length)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeReaperSkippedFilesDialog());
                    }
                }}
                title={t("status_error_prefix")}
                description={t("reaper_import_skipped_header")}
                size="lg"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        onClick: () => {
                            dispatch(closeReaperSkippedFilesDialog());
                        },
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚。
                 *
                 * 对话框的 body 本身就是 `overflow-y-auto`（见 AppDialog）。这里再放
                 * 一个带 `max-h-[240px]` 的滚动盒，当"描述 + 列表"超过 body 高度时就会
                 * 出现**两条竖直滚动条**，而里面那条滚下去什么也看不到 —— 用户只会以为
                 * 下面还有内容。
                 *
                 * 改法：列表参与 body 的 flex 布局（`flex-1 min-h-0`），body 因此永不
                 * 溢出，只剩一条滚动条。间距用 `pt-2` 而不是 `mt-2`：外边距会把总高撑过
                 * 容器的 100%，又造出溢出。
                 */}
                <div className="flex h-full min-h-0 flex-col pt-2">
                    <div className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-2 text-qt-xs">
                        {(reaperSkippedFilesDialog ?? []).map((file) => (
                            <div key={file} className="truncate" data-tooltip={file}>
                                • {file}
                            </div>
                        ))}
                    </div>
                </div>
            </AppDialog>

            <AppDialog
                open={unsavedDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        cancelUnsavedAction();
                    }
                }}
                title={t("unsaved_changes_title")}
                /*
                 * 主消息走 `message`（13px 正文色），不再借用副标题槽位
                 * （11px 弱化色）—— 这是全应用最需要被读到的一句话之一。
                 */
                message={t(
                    unsavedDialog.mode === "exit"
                        ? "unsaved_changes_exit_desc"
                        : "unsaved_changes_switch_desc",
                )}
                tone="danger"
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelUnsavedAction,
                    },
                    {
                        id: "discard",
                        label: t("unsaved_changes_discard"),
                        // 丢弃是本对话框里唯一不可逆的选择：严重度落在后果上。
                        intent: "danger",
                        onClick: discardUnsavedAndContinue,
                    },
                    {
                        id: "save",
                        label: t("menu_save_project"),
                        intent: "primary",
                        // 保存取消/失败/命中版本冲突时对话框须保持打开以便重试，
                        // 关闭由 saveUnsavedAndContinue 内部决定，故不自动关闭。
                        autoClose: false,
                        onClick: saveUnsavedAndContinue,
                    },
                ]}
            />

            {/* Project file version newer than this build — ask before attempting load */}
            <AppDialog
                open={projectVersionDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        setProjectVersionDialog((current) => ({ ...current, open: false }));
                    }
                }}
                title={t("project_version_too_new_title")}
                message={t("project_version_too_new_desc")
                    .replace("{fileVersion}", String(projectVersionDialog.fileVersion || "?"))
                    .replace(
                        "{currentVersion}",
                        String(projectVersionDialog.currentVersion || "?"),
                    )}
                tone="warning"
                size="sm"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelContinueLoadingNewerProject,
                    },
                    {
                        id: "continue",
                        label: t("project_version_too_new_continue"),
                        intent: "primary",
                        onClick: confirmContinueLoadingNewerProject,
                    },
                ]}
            />

            {/* 保存/另存为目标已存在版本不一致的工程文件 — 覆盖前询问用户 */}
            <AppDialog
                open={Boolean(saveVersionConflictDialog)}
                onOpenChange={(open) => {
                    if (!open) {
                        dispatch(closeSaveVersionConflictDialog());
                    }
                }}
                title={t("save_version_conflict_title")}
                /*
                 * 这是全应用最长的单条提示（343 字符），而它讲的是"覆盖会降级、
                 * 可能丢参数"。此前它以 11px 弱化色渲染在 400px 列里 —— 约 7 行
                 * 全应用最小最淡的字。改走 `message` 并标为 danger。
                 */
                message={
                    saveVersionConflictDialog?.existingIsNewer
                        ? t("save_version_conflict_desc_higher")
                              .replace(
                                  "{existingVersion}",
                                  String(saveVersionConflictDialog.existingVersion),
                              )
                              .replace(
                                  "{currentVersion}",
                                  String(saveVersionConflictDialog.currentVersion),
                              )
                        : t("save_version_conflict_desc_lower")
                              .replace(
                                  "{existingVersion}",
                                  String(saveVersionConflictDialog?.existingVersion ?? "?"),
                              )
                              .replace(
                                  "{currentVersion}",
                                  String(saveVersionConflictDialog?.currentVersion ?? "?"),
                              )
                }
                tone="danger"
                size="md"
                actions={[
                    {
                        id: "cancel",
                        label: t("progress_cancel"),
                        onClick: cancelSaveVersionConflict,
                    },
                    {
                        id: "save-as",
                        label: t("save_version_conflict_save_as"),
                        onClick: saveAsFromVersionConflict,
                    },
                    {
                        id: "continue",
                        label: t("save_version_conflict_continue"),
                        intent: "danger",
                        onClick: continueForceSave,
                    },
                ]}
            />

            {/* Recapture missing media dialog — grid: file status / file / processing status / ignore / action */}
            <AppDialog
                open={sourceFileChangedDialog.open}
                onOpenChange={(open) => {
                    if (!open) {
                        closeSourceFileChangedDialog();
                    }
                }}
                title={t("recapture_missing_media_title")}
                description={t("recapture_missing_media_desc")}
                size="xl"
                actions={[
                    {
                        id: "ok",
                        label: t("ok"),
                        intent: "primary",
                        disabled:
                            sourceFileAnyProcessing ||
                            sourceFileChangedDialog.changes.some(
                                (item) => item.action === "pending",
                            ),
                        onClick: closeSourceFileChangedDialog,
                    },
                ]}
            >
                {/*
                 * 外层不滚、内层滚（见下面列表上的注释）：这一层只是把 body 变成
                 * flex 列，好让列表用 `flex-1 min-h-0` 吃掉剩余高度。
                 */}
                <div className="flex h-full min-h-0 flex-col">
                    <Flex justify="between" align="center" gap="2" mt="2">
                        <Flex gap="1" align="center" className="shrink-0">
                            <span className="shrink-0 text-qt-micro text-qt-text-muted">
                                {t("recapture_missing_media_search_mode_label")}
                            </span>
                            <WheelSelect
                                className="h-6 shrink-0 rounded border border-qt-border bg-qt-base px-1 py-0.5 text-qt-micro text-qt-text focus:outline-hidden focus:ring-1 focus:ring-qt-highlight/30"
                                value={sourceFileSearchMode}
                                disabled={
                                    sourceFileSearchBusy ||
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action === "pending" || item.action === "failed",
                                    )
                                }
                                onValueChange={(value) =>
                                    setSourceFileSearchMode(value as "file_name" | "extension_hash")
                                }
                            >
                                <option value="file_name">
                                    {t("recapture_missing_media_search_mode_file_name")}
                                </option>
                                <option value="extension_hash">
                                    {t("recapture_missing_media_search_mode_extension_hash")}
                                </option>
                            </WheelSelect>
                            <Button
                                size="1"
                                variant="soft"
                                disabled={
                                    sourceFileSearchBusy ||
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action === "pending" || item.action === "failed",
                                    )
                                }
                                onClick={() => void searchSourceFileReplacements()}
                            >
                                {sourceFileSearchBusy
                                    ? t("recapture_missing_media_searching")
                                    : t("recapture_missing_media_search_folder")}
                            </Button>
                        </Flex>
                        <Flex gap="1" align="center" className="shrink-0">
                            <Button
                                size="1"
                                variant="soft"
                                disabled={sourceFileAnyProcessing || sourceFileReloadAllTotal === 0}
                                onClick={() => void reloadAllModifiedSourceFiles()}
                            >
                                {t("recapture_missing_media_reload_all")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                disabled={sourceFileAnyProcessing || sourceFileSearchBusy}
                                onClick={() => void refreshSourceFileChanges()}
                            >
                                {t("recapture_missing_media_refresh")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                color="gray"
                                disabled={sourceFileAnyProcessing}
                                onClick={() => void resetAllSourceFileChanges()}
                            >
                                {t("recapture_missing_media_reset_all")}
                            </Button>
                            <Button
                                size="1"
                                variant="soft"
                                color="gray"
                                disabled={
                                    sourceFileAnyProcessing ||
                                    !sourceFileChangedDialog.changes.some(
                                        (item) =>
                                            item.action !== "ignored" &&
                                            item.action !== "reloaded" &&
                                            item.action !== "replaced" &&
                                            item.action !== "processing",
                                    )
                                }
                                onClick={ignoreAllSourceFileChanges}
                            >
                                {t("recapture_missing_media_ignore_all")}
                            </Button>
                        </Flex>
                    </Flex>

                    {sourceFileSearchMatchTotal > 0 && (
                        <Flex
                            justify="between"
                            align="center"
                            gap="2"
                            mt="1"
                            className="rounded border border-qt-border bg-qt-base px-2 py-1.5"
                        >
                            <span className="hs-type-label min-w-0 truncate">
                                {t("recapture_missing_media_search_result_summary")
                                    .replace("{total}", String(sourceFileSearchMatchTotal))
                                    .replace("{exact}", String(sourceFileSearchExactTotal))
                                    .replace("{selected}", String(sourceFileSelectedApplyTotal))}
                            </span>
                            <Flex gap="1" align="center" className="shrink-0">
                                {(sourceFileExactApplyTotal > 0 ||
                                    sourceFileSelectedApplyTotal > 0) && (
                                    <>
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="green"
                                            disabled={
                                                sourceFileAnyProcessing ||
                                                sourceFileExactApplyTotal === 0
                                            }
                                            onClick={() => void applyAllExactSourceFileMatches()}
                                        >
                                            {t("recapture_missing_media_apply_all_exact")}
                                        </Button>
                                        <Button
                                            size="1"
                                            variant="soft"
                                            disabled={
                                                sourceFileAnyProcessing ||
                                                sourceFileSelectedApplyTotal === 0
                                            }
                                            onClick={() => void applyAllSelectedSourceFileMatches()}
                                        >
                                            {t("recapture_missing_media_apply_all_selected")}
                                        </Button>
                                    </>
                                )}
                            </Flex>
                        </Flex>
                    )}

                    {/*
                     * 对话框 body 已经是 `overflow-y-auto`，这里若再给一个固定的
                     * `max-h-[320px]` 就会出现两条竖直滚动条，而里面那条滚下去什么
                     * 也看不到。改为参与上面的 flex 列：`flex-1 min-h-0` 让列表吃
                     * 掉剩余高度，body 因此永不溢出，只剩一条滚动条。
                     */}
                    <div className="hs-scroll-gutter-flush mt-2 min-h-0 flex-1 overflow-auto rounded border border-qt-border bg-qt-base p-1">
                        <div className="grid grid-cols-[64px_minmax(0,1fr)_76px_64px_84px_48px] items-center gap-2 border-b border-qt-border px-1 py-1 text-qt-micro font-semibold text-qt-text-muted">
                            <div>{t("recapture_missing_media_col_file_status")}</div>
                            <div>{t("recapture_missing_media_col_file")}</div>
                            <div>{t("recapture_missing_media_col_process_status")}</div>
                            <div />
                            <div className="text-right">
                                {t("recapture_missing_media_col_action")}
                            </div>
                            <div className="text-right">
                                {t("recapture_missing_media_reset_item")}
                            </div>
                        </div>
                        {sourceFileChangedDialog.changes.map((item) => {
                            // 【为什么带 source_path】同一 clip 以两个路径、同种变更
                            // 出现时（替换后旧/新路径并存），`clip_id::change` 会撞出
                            // 重复 key，React 列表协调异常。路径参与后 key 唯一。
                            const itemKey = `${item.clip_id}::${item.source_path}::${item.change}`;
                            const isBusy = item.action === "processing";
                            const isProcessed =
                                item.action === "ignored" ||
                                item.action === "reloaded" ||
                                item.action === "replaced";
                            const statusBadgeClass =
                                item.action === "ignored"
                                    ? "border border-qt-border bg-qt-base text-qt-text-muted"
                                    : item.action === "reloaded" || item.action === "replaced"
                                      ? "border border-qt-success-border bg-qt-success-bg text-qt-success-text"
                                      : item.action === "failed"
                                        ? "border border-qt-danger-border bg-qt-danger-bg text-qt-danger-text"
                                        : item.action === "processing"
                                          ? "border border-qt-info-border bg-qt-info-bg text-qt-info-text"
                                          : "border border-qt-border bg-qt-base text-qt-text-muted";
                            const statusLabel =
                                item.action === "ignored"
                                    ? t("recapture_missing_media_item_ignored")
                                    : item.action === "reloaded"
                                      ? t("recapture_missing_media_item_reloaded")
                                      : item.action === "replaced"
                                        ? t("recapture_missing_media_item_replaced")
                                        : item.action === "failed"
                                          ? t("recapture_missing_media_item_failed")
                                          : item.action === "processing"
                                            ? t("recapture_missing_media_item_processing")
                                            : t("recapture_missing_media_item_pending");
                            const useReplaceAction =
                                item.change === "deleted" ||
                                Boolean(item.reloadAttempted) ||
                                item.action === "ignored" ||
                                item.action === "reloaded" ||
                                item.action === "replaced";
                            return (
                                <div
                                    key={itemKey}
                                    className="grid grid-cols-[64px_minmax(0,1fr)_76px_64px_84px_48px] items-center gap-2 border-b border-qt-border px-1 py-1.5 text-qt-xs last:border-b-0"
                                >
                                    <div
                                        className={`shrink-0 whitespace-nowrap rounded px-1 py-0.5 text-center text-qt-micro font-semibold leading-none ${
                                            item.change === "deleted"
                                                ? "border border-qt-danger-border bg-qt-danger-bg text-qt-danger-text"
                                                : "border border-qt-warning-border bg-qt-warning-bg text-qt-warning-text"
                                        }`}
                                    >
                                        {item.change === "deleted"
                                            ? t("recapture_missing_media_status_deleted")
                                            : t("recapture_missing_media_status_modified")}
                                    </div>
                                    <div className="min-w-0">
                                        <div className="truncate" data-tooltip={item.source_path}>
                                            <span className="font-medium">{item.clip_name}</span>
                                            <span className="text-qt-text-muted">
                                                {" "}
                                                — {item.source_path}
                                            </span>
                                        </div>
                                        {item.reloadedPath && (
                                            <div
                                                className="mt-0.5 flex items-center gap-1 truncate text-qt-micro text-qt-success-text"
                                                data-tooltip={item.reloadedPath}
                                            >
                                                <span className="shrink-0 font-semibold">
                                                    {item.action === "reloaded"
                                                        ? t("recapture_missing_media_reloaded_path")
                                                        : t(
                                                              "recapture_missing_media_replaced_path",
                                                          )}
                                                </span>
                                                <span className="truncate">
                                                    {item.reloadedPath}
                                                </span>
                                            </div>
                                        )}
                                        {!isProcessed &&
                                            item.candidates &&
                                            item.candidates.length > 0 && (
                                                <div className="mt-1 flex items-center gap-1">
                                                    <WheelSelect
                                                        className="min-w-0 flex-1 rounded border border-qt-border bg-qt-base px-1 py-0.5 text-qt-micro text-qt-text focus:outline-hidden focus:ring-1 focus:ring-qt-highlight/30"
                                                        value={item.selectedCandidatePath ?? ""}
                                                        disabled={isBusy}
                                                        onValueChange={(value) =>
                                                            selectSourceFileMatchCandidate(
                                                                item.clip_id,
                                                                value,
                                                            )
                                                        }
                                                    >
                                                        {item.candidates.map((candidate) => (
                                                            <option
                                                                key={candidate.path}
                                                                value={candidate.path}
                                                            >
                                                                {candidate.exact_hash
                                                                    ? tVars(
                                                                          "recapture_missing_media_exact_option",
                                                                          { path: candidate.path },
                                                                      )
                                                                    : candidate.path}
                                                            </option>
                                                        ))}
                                                    </WheelSelect>
                                                    <Button
                                                        size="1"
                                                        variant="soft"
                                                        disabled={
                                                            isBusy || !item.selectedCandidatePath
                                                        }
                                                        onClick={() =>
                                                            void applySelectedSourceFileMatch(item)
                                                        }
                                                    >
                                                        {t("recapture_missing_media_use_selected")}
                                                    </Button>
                                                </div>
                                            )}
                                        {!isProcessed &&
                                            item.candidates &&
                                            item.candidates.length === 0 && (
                                                <div className="mt-1 truncate text-qt-micro text-qt-text-muted">
                                                    {t("recapture_missing_media_search_no_matches")}
                                                </div>
                                            )}
                                    </div>
                                    <div
                                        className={`shrink-0 whitespace-nowrap rounded px-1.5 py-0.5 text-center text-qt-micro font-semibold leading-none ${statusBadgeClass}`}
                                    >
                                        {statusLabel}
                                    </div>
                                    <div className="flex justify-start">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="gray"
                                            disabled={isBusy || isProcessed}
                                            onClick={() => void ignoreSourceFileChangeItem(item)}
                                        >
                                            {t("recapture_missing_media_ignore")}
                                        </Button>
                                    </div>
                                    <div className="flex justify-end">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            disabled={isBusy}
                                            onClick={() =>
                                                useReplaceAction
                                                    ? void replaceSourceFileChangeItem(item)
                                                    : void reloadSourceFileChangeItem(item)
                                            }
                                        >
                                            {useReplaceAction
                                                ? t("recapture_missing_media_replace")
                                                : t("recapture_missing_media_reload")}
                                        </Button>
                                    </div>
                                    <div className="flex justify-end">
                                        <Button
                                            size="1"
                                            variant="soft"
                                            color="gray"
                                            disabled={isBusy}
                                            onClick={() => resetSourceFileChangeItem(item.clip_id)}
                                        >
                                            {t("recapture_missing_media_reset_item")}
                                        </Button>
                                    </div>
                                </div>
                            );
                        })}
                    </div>
                    <Flex justify="between" align="center" gap="2" mt="3">
                        <span className="hs-type-label">
                            {t("recapture_missing_media_summary")
                                .replace(
                                    "{ignored}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "ignored",
                                        ).length,
                                    ),
                                )
                                .replace(
                                    "{reloaded}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "reloaded",
                                        ).length,
                                    ),
                                )
                                .replace(
                                    "{replaced}",
                                    String(
                                        sourceFileChangedDialog.changes.filter(
                                            (item) => item.action === "replaced",
                                        ).length,
                                    ),
                                )
                                .replace("{total}", String(sourceFileChangedDialog.changes.length))}
                        </span>
                    </Flex>
                </div>
            </AppDialog>

            <ImportProjectDialog
                key={projectImportPick.open ? (projectImportPick.path ?? "open") : "closed"}
                open={projectImportPick.open}
                projectPath={projectImportPick.path}
                hasExistingTempoMap={hasExistingTempoMap}
                onOpenChange={(open) => setProjectImportPick((prev) => ({ ...prev, open }))}
                onConfirm={handleImportProjectConfirmed}
            />

            {/*
             * 菜单栏 / 动作栏 / 宿主提示条已经搬到 `desktopHeader`（见 return 处）。
             * 移动形态根本不渲染它们 —— 移动端的外壳是顶栏 + 抽屉 + 底栏。
             */}

            {/*
             * 工作区：全部可停靠窗体由布局树驱动。
             *
             * 这里取代了原先写死的"时间轴 / 分隔条 / 参数编辑器 + 右侧固定宽度栏"
             * 结构。每个面板的组件实例只挂载一次，靠搬 DOM 宿主换位置（见
             * `components/dock/panelHostRegistry`），因此停靠重排不会重建
             * WebGL 上下文、不会丢滚动位置。面板自己的 props 由
             * `usePanelRenderers` 注入，App 仍是这些状态的唯一所有者。
             */}
            <DockRoot />
            {/* Quick Search Popup */}
            <QuickSearchPopup open={quickSearchOpen} onClose={() => setQuickSearchOpen(false)} />
            {/*
              目录导入的宿主：监听"导入文件夹"请求、扫描、必要时弹选项对话框。
              挂在最外层是因为三个入口（系统拖放 / 文件浏览器拖拽 / 右键菜单）分散在
              不同位置 —— 只有一份对话框状态，才不会出现"两个面板各弹一个"。
            */}
            <FolderImportHost />
            {/* 工程库：移动端「打开工程」的列表表面（见 `handleOpenProject`）。 */}
            <ProjectLibrarySheet
                open={projectLibraryOpen}
                onClose={() => setProjectLibraryOpen(false)}
                onOpenProject={(path) => handleOpenRecentProject(path)}
                onImportFromDevice={() => {
                    setProjectLibraryOpen(false);
                    void handleImportProject();
                }}
            />

            {/* 状态栏内容已上移到 `desktopFooter` / `mobileStatusBar`（见 return 处）。 */}
        </AppChrome>
    );
}

function App() {
    return (
        <PitchAnalysisProvider>
            <AppInner />
        </PitchAnalysisProvider>
    );
}

export default App;
