/**
 * 运行时相关异步 thunk。
 *
 * 负责刷新运行时状态、清理波形缓存，以及读写 UI 持久化设置。
 */
import { createAsyncThunk } from "@reduxjs/toolkit";
import { webApi } from "../../../services/webviewApi";
import { settingsApi } from "../../../services/api";
import { waveformMipmapStore } from "../../../utils/waveformMipmapStore";
import type { SessionState } from "../sessionSlice";
import { resolvePlayheadTimePlacement } from "../playheadTimePlacement";

export const refreshRuntime = createAsyncThunk("session/refreshRuntime", async () => {
    return webApi.getRuntimeInfo();
});

export const clearWaveformCacheRemote = createAsyncThunk(
    "session/clearWaveformCacheRemote",
    async () => {
        const result = await webApi.clearWaveformCache();
        // 同步清除前端内存中的 mipmap 缓存，确保后端磁盘缓存和前端内存缓存一致
        waveformMipmapStore.clear();
        return result;
    },
);

/**
 * 清除全部渲染缓存（磁盘）。
 *
 * 与「清除波形缓存」不同，渲染缓存没有前端镜像需要在本地同步清理；清理只
 * 删除磁盘文件，正在播放/等待渲染的片段仍持有内存 PCM，因此不会中断播放。
 */
export const clearRenderCacheRemote = createAsyncThunk(
    "session/clearRenderCacheRemote",
    async () => {
        return webApi.clearRenderCache("all");
    },
);

export const loadUiSettings = createAsyncThunk("session/loadUiSettings", async () => {
    return settingsApi.getUiSettings();
});

/** Read current UI toggle state from Redux and persist to backend config. */
export const persistUiSettings = createAsyncThunk(
    "session/persistUiSettings",
    async (_, { getState }) => {
        const s = (getState() as { session: SessionState }).session;
        return settingsApi.saveUiSettings({
            autoCrossfade: s.autoCrossfadeEnabled,
            showAllTakes: s.showAllTakes,
            syncEditsAcrossTakes: s.syncEditsAcrossTakes,
            loopNewClips: s.loopNewClipsEnabled,
            splitTransitionEnabled: s.splitTransitionEnabled,
            splitTransitionMode: s.splitTransitionMode,
            splitTransitionDurationUnit: s.splitTransitionDurationUnit,
            splitTransitionDurationSec: s.splitTransitionDurationSec,
            splitTransitionDurationPercent: s.splitTransitionDurationPercent,
            splitTransitionCurve: s.splitTransitionCurve,
            splitTransitionOverlapCrossfade: s.splitTransitionOverlapCrossfade,
            snapEnabled: s.snapEnabled,
            timelineSnap: s.timelineSnap,
            midiEditor: s.midiEditor,
            tempoMapVisible: s.tempoMapVisible,
            primaryTimeUnit: s.primaryTimeUnit,
            secondaryTimeUnit: s.secondaryTimeUnit,
            rulerLabelSpacingPx: s.rulerLabelSpacingPx,
            playheadTimePlacement: s.playheadTimePlacement,
            // 【旧字段继续写】旧后端 / 旧前端只认它；取值按放置策略派生，
            // 两边读到的语义才不会互相矛盾。
            showPlayheadTimeInTrackHeader:
                resolvePlayheadTimePlacement(s.playheadTimePlacement) === "trackHeader",
            paramEditorSyncTimeline: s.paramEditorSyncTimeline,
            paramEditorTimelineClickSelectTrack: s.paramEditorTimelineClickSelectTrackEnabled,
            pitchSnap: s.pitchSnapEnabled,
            pitchSnapUnit: s.pitchSnapUnit,
            pitchSnapScale: s.pitchSnapScale,
            pitchSnapToleranceCents: s.pitchSnapToleranceCents,
            paramBlockFollowPitch: s.paramBlockFollowPitch,
            alwaysShowParamBlocks: s.alwaysShowParamBlocks,
            scaleHighlightMode: s.scaleHighlightMode,
            ignoreGrouping: s.ignoreGrouping,
            rippleEnabled: s.rippleEnabled,
            // 磁盘上仍然写"方向"而不是"生效模式"：关闭时也要记住用户上次选的方向，
            // 否则重启后打开开关会莫名其妙回到"按轨道"。
            rippleMode: s.rippleScope,
            playheadZoom: s.playheadZoomEnabled,
            autoScroll: s.autoScrollEnabled,
            autoScrollMode: s.autoScrollMode,
            paramEditorSeekPlayhead: s.paramEditorSeekPlayheadEnabled,
            showClipboardPreview: s.showClipboardPreview,
            showParamValuePopup: s.showParamValuePopup,
            showClipPitchOverlay: s.showClipPitchOverlay,
            reaperAutoTakePitchWrite: s.reaperAutoTakePitchWrite,
            paramAxisUnits: s.paramAxisUnits,
            paramAxisDirections: s.paramAxisDirections,
            lastProjectSaveFormat: s.project.lastSaveFormat,
            lockParamLines: s.lockParamLinesEnabled,
            metronomeEnabled: s.metronomeEnabled,
            metronomeGain: s.metronomeGain,
            metronomeMode: s.metronomeMode,
            metronomeAccent: s.metronomeAccent,
            metronomeSound: s.metronomeSound,
            silenceDetectOptions: s.silenceDetectOptions,
            search: s.searchSettings,
            fileBrowser: s.fileBrowserView,
            fileBrowserFavorites: s.fileBrowserFavorites,
            folderImport: s.folderImportOptions,
            quickSearchAutoNormalize: s.quickSearchAutoNormalizeEnabled,
            saveUndoHistoryByDefault: s.saveUndoHistoryByDefault,
            visibleReferenceRootTrackIds: s.visibleReferenceRootTrackIds,
            defaultStretchAlgorithm: s.defaultStretchAlgorithm,
            defaultHifiganMelStretch: s.defaultHifiganMelStretch,
            ortEp: s.ortEp,
            ortDeviceKey: s.ortDeviceKey,
            autoBackgroundRender: s.autoBackgroundRender,
            renderCache: s.renderCache,
            channelImportPolicy: s.channelImportPolicy,
            penInput: s.penInput,
            selectDragDirection: s.selectDragDirection,
            drawDragDirection: s.drawDragDirection,

            lineVibratoDragDirection: s.lineVibratoDragDirection,
            // 参数编辑器上次使用的工具族（`select` / `draw` / `line` / `vibrato`；
            // 不含 block，块是选择族子模式）。与拖动方向同属"本地记忆"。
            paramEditorTool: s.toolMode,
            // 选择族当前 / 上次子模式；与工具族分开存，Tab 才能恢复上次的 range/block。
            paramEditorSelectionMode: s.selectToolMode,
            smoothnessPercent: s.edgeSmoothnessPercent,
            customScalePresets: s.customScalePresets,
            // `null` 在线上格式里表示"没设过"，因此转成 `undefined` 让字段整个
            // 缺席，而不是写一个 `null` 回去（后端那两个字段是 Option<f64>，
            // 但缺席更贴合"用户从没调过"的语义）。
            vibratoPresets: s.vibratoPresets,
            activeVibratoPresetId: s.activeVibratoPresetId,
            vibratoBaseline: s.vibratoBaseline,
            disabledVibratoPresetIds: s.disabledVibratoPresetIds,
            builtinVibratoPresetOrder: s.builtinVibratoPresetOrder,
        });
    },
);
