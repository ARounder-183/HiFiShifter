// Session 同步 reducers。拆自 sessionSlice，按原顺序汇总。
import { createSlice, type PayloadAction } from "@reduxjs/toolkit";
import { isPluginMode } from "../../services/hostCapabilities";
import {
    abortGestureReducer,
    beginGestureReducer,
    endGestureReducer,
    flushDeferredSnapshot,
} from "./sessionSlice/gestureReducers";
import { beginGestureSession, endGestureSession } from "./gestureSession";
import type { HistoryRecordSummary, TimelineState } from "../../types/api";
import type { PendingImportRecord } from "./sessionSlice/types";
import type {
    ClipFormantAnalysisState,
    EditParam,
    GridSize,
    PitchSnapUnit,
    SelectToolMode,
    SplitTransitionCurveType,
    TimelineSnapSettings,
    TimeUnit,
    TimeUnitChoice,
    SilenceDetectSettings,
    TrackMeterInfo,
    ToolMode,
    MidiNoteEvent,
} from "./sessionTypes";
import { normalizeSearchSettings, type SearchSettings } from "../search/searchSettings";
import { pushCommandPaletteRecent } from "../commandPalette/commandRecent";
import {
    DEFAULT_SORT_DESCENDING,
    normalizeFileBrowserViewOptions,
    type FileBrowserViewOptions,
} from "../fileBrowser/fileBrowserViewOptions";
import {
    normalizeFolderImportOptions,
    type FolderImportOptions,
} from "../fileBrowser/folderImportOptions";
import { clampGain } from "../../utils/gainDb";
import {
    isPlayheadTimePlacement,
    resolvePlayheadTimePlacement,
    type PlayheadTimePlacement,
} from "./playheadTimePlacement";
import {
    type ChannelImportPolicy,
    type PenInputSettings,
    type RenderCacheSettings,
} from "../../services/api/settings";
import type { ScaleLike } from "../../utils/musicalScales";
import {
    nextParamAxisUnit,
    resolveParamAxisUnit,
    supportsParamAxisUnit,
} from "../../components/layout/pianoRoll/paramAxisUnits";
import {
    isPanParam,
    nextPanAxisDirection,
    resolvePanAxisDirection,
} from "../../components/layout/pianoRoll/paramPan";
import type { CustomScalePreset } from "../../utils/customScales";
import { sanitizeCustomScalePreset } from "../../utils/customScales";
import {
    MAX_VIBRATO_PRESETS,
    isBuiltinVibratoPresetId,
    sanitizeVibratoPreset,
} from "../../features/vibrato/vibratoPresets";
import {
    activeIdAfterRemoval,
    cycleVibratoPresetId,
    effectiveBuiltinPresetOrder,
    enabledVibratoPresets,
    reorderBuiltinPresetIds,
    reorderUserVibratoPresets,
    resolveVibratoPresets,
} from "../../features/vibrato/vibratoPresetList";
import { SYSTEM_VIBRATO_PRESETS } from "../../features/vibrato/systemPresets";
import type { BaselineMode, VibratoPreset } from "../../features/vibrato/vibratoTypes";
import type { TempoMap } from "../../utils/tempoMap";
import { clampDenominator, normalizeTempoMap } from "../../utils/tempoMap";
import { markProjectDirty } from "./sessionDirtyState";
import { markStage } from "../../services/mainThreadBeacon";
import { isUsableSourceWindow } from "./clipSourceWindow";
import { emitEditTelemetry } from "./editTelemetry";
import type { ClipColor, StretchAlgorithmOption } from "./sessionSlice/types";
import { resolveTrackIdForClipSelection } from "./selectionFocus";
import { applyHistoryDepths } from "./sessionSlice/history";
import { applyTimelineState } from "./sessionSlice/helpersTimeline";
import { intentPlayheadSec } from "./sessionSlice/playheadIntent";
import {
    applyAlwaysShowParamBlocks,
    applySelectToolMode,
    applyToolMode,
    normalizeTimelineSnapSettings,
    VALID_TIME_UNITS,
    MAX_TRACK_VOLUME,
} from "./sessionSlice/settings";
import { normalizeMidiEditorSettings, type MidiEditorSettings } from "../midiEditor/settings";
import { clamp, normalizeClipColor } from "./sessionSlice/helpersCore";
import { applyHostFadeAxesPreviewToClip } from "./fadeAxesPreview";
import {
    captureClipTakeSyncBefore,
    getClipRateMultiplier,
    syncTakesForClipEdit,
} from "./sessionSlice/helpersTakes";
import { initialState } from "./sessionSlice/initialState";
import { applyClipSyllableAnalysisReducer } from "./sessionSlice/syllableMetadata";
import { setAutoScrollModeReducer, toggleAutoScrollReducer } from "./sessionSlice/autoScroll";
import { setRippleScopeReducer, toggleRippleEnabledReducer } from "./sessionSlice/ripple";
import { cycleDragDirectionReducer, setDragDirectionReducer } from "./sessionSlice/dragDirection";
import { registerRuntime } from "./sessionSlice/extraReducers/runtime";
import { registerAudio } from "./sessionSlice/extraReducers/audio";
import { registerTransport } from "./sessionSlice/extraReducers/transport";
import { registerHistory } from "./sessionSlice/extraReducers/history";
import { registerProject } from "./sessionSlice/extraReducers/project";
import { registerTimelineEdits } from "./sessionSlice/extraReducers/timelineEdits";
import { registerClipState } from "./sessionSlice/extraReducers/clipState";
import { registerTrack } from "./sessionSlice/extraReducers/track";
import { registerMatchers } from "./sessionSlice/extraReducers/matchers";
import type { SessionState } from "./sessionSlice/types";
import {
    clearClipSelection,
    normalizeClipSelection,
    replaceClipSelection,
    selectOnlyClip,
    type ClipSelectionSnapshot,
} from "../selection/clipSelectionModel";
export { rejectedMessage } from "./sessionSlice/helpersCore";
export type { FadeCurveType } from "./sessionTypes";
export type {
    ClipInfo,
    ClipTemplate,
    DrawToolMode,
    DragDirection,
    DrawDragDirection,
    EditParam,
    GridSize,
    SelectToolMode,
    ToolMode,
    TrackInfo,
} from "./sessionTypes";
export type {
    ParamSelectionSnapshot,
    PendingImportRecord,
    SessionState,
} from "./sessionSlice/types";
export {
    undoRemote,
    redoRemote,
    setHistoryPositionRemote,
    setProjectSaveUndoHistoryRemote,
    newProjectRemote,
    openProjectFromDialog,
    openProjectFromPath,
    openProjectFromPathForced,
    pickProjectToImport,
    importProjectFromPath,
    openVocalShifterFromDialog,
    openVocalShifterFromPath,
    openReaperFromDialog,
    openReaperFromPath,
    saveProjectRemote,
    saveProjectAsFormat,
    saveProjectToPathRemote,
    setProjectBaseScaleRemote,
    setProjectCustomScaleRemote,
    setProjectStretchSettingsRemote,
    setProjectTimelineSettingsRemote,
} from "./thunks/projectThunks";
export {
    fetchTimeline,
    seekPlayhead,
    updateTransportBpm,
    syncPlaybackState,
    playOriginal,
    stopAudioPlayback,
} from "./thunks/transportThunks";
export {
    addTrackRemote,
    createHostTrackRemote,
    removeTrackRemote,
    moveTrackRemote,
    selectTrackRemote,
    setProjectLengthRemote,
    fetchSelectedTrackSummary,
    addClipOnTrack,
    createClipsRemote,
    pasteTimelineClipboardRemote,
    removeClipRemote,
    removeClipsRemote,
    moveClipRemote,
    moveClipsRemote,
    closeTrackGapsRemote,
    analyzeSilenceRemote,
    removeSilenceRemote,
    duplicateClipsBulkRemote,
    duplicateTrackRemote,
    setClipStateRemote,
    setClipsStateBulkRemote,
    setClipActiveTakeRemote,
    cycleClipTakesRemote,
    packClipsIntoTakesRemote,
    explodeClipTakesRemote,
    duplicateClipTakeRemote,
    removeClipTakeRemote,
    renameClipTakeRemote,
    setClipTakeReversedRemote,
    setClipTakeChannelModeRemote,
    scanAndConvertFakeStereoRemote,
    addClipTakeFromMediaRemote,
    replaceClipSourceRemote,
    replaceMidiClipDataRemote,
    splitClipRemote,
    splitClipsAtRemote,
    convertClipsToPitchReferenceRemote,
    updatePitchReferenceRemote,
    glueClipsRemote,
    selectClipRemote,
} from "./thunks/timelineThunks";
export { setTrackStateRemote, removeSelectedClipRemote } from "./thunks/trackThunks";
export {
    refreshRuntime,
    clearWaveformCacheRemote,
    clearRenderCacheRemote,
    loadUiSettings,
    persistUiSettings,
} from "./thunks/runtimeThunks";
export { updateMetronome } from "./thunks/transportThunks";
export { loadModel, loadDefaultModel } from "./thunks/modelThunks";

export {
    processAudio,
    pickOutputPath,
    applyPitchShift,
    synthesizeAudio,
    exportAudio,
    exportAudioAdvanced,
    exportSeparated,
    pasteVocalShifterClipboard,
    pasteReaperClipboard,
} from "./thunks/audioThunks";

export {
    importAudioFromDialog,
    importAudioFromPath,
    importAudioAtPosition,
    importAudioFileAtPosition,
    importMidiAsClip,
    importMidiDirectRemote,
    importMultipleAudioAtPosition,
    importMultipleAudioFilesAtPosition,
} from "./thunks/importThunks";

export {
    createDefaultTimelineSnapSettings,
    isParamBlockLayerVisible,
} from "./sessionSlice/settings";

/**
 * 把一份 Clip 选择快照写进状态，并同步三个**投影**字段。
 *
 * 【为什么只能有一个写入口】选择有两个真值的时候，渲染层必然要靠"或"兜底，
 * 而"或"会让"multi 已清空、selected 还在"变成一条永远擦不掉的描边。这里把
 * 快照与投影写在同一次 reducer 里：任何一次选择写入之后，三者必然自洽。
 */
function writeClipSelection(state: SessionState, next: ClipSelectionSnapshot): void {
    const snapshot = normalizeClipSelection(next);
    state.clipSelection = snapshot;
    state.multiSelectedClipIds = [...snapshot.ids];
    state.selectedClipId = snapshot.primaryId;
    state.multiSelectionIntentional = snapshot.intentional;
    state.selectionContext = "clips";
}

/** 一条参考曲线在状态里的形状（`clipPitchCurves` 的值）。 */
type ClipPitchCurve = SessionState["clipPitchCurves"][string];

/**
 * 两份参考曲线是不是**同一份**。
 *
 * 【为什么需要这个判据】`setClipPitchData` 每落一份曲线就推进 `paramsEpoch`，而
 * `paramsEpoch` 会触发一次参数帧取数 ⇒ 会话状态再变 ⇒ 补取 effect 再跑 ⇒ 又落一份
 * 曲线。这条自激环在现场是 `ui.fetch.repeat count=6 windowMs=1000`。断环只能从
 * "这份回包到底有没有改变画出来的东西"这一侧下手。
 *
 * 【为什么不逐帧比较】一条曲线有上千帧，而这段代码每份回包都要跑一次；逐帧比较
 * 的代价与重画一遍同量级。这里取长度 + 首/中/尾三个采样：曲线是音频分析的产物，
 * 内容真的变了却在这四处逐位相同，等同于"没变"。
 */
function sameClipPitchCurve(current: ClipPitchCurve | undefined, next: ClipPitchCurve): boolean {
    if (current === undefined) return false;
    if (current.emitSeq !== next.emitSeq) return false;
    if (current.geometryKey !== next.geometryKey) return false;
    if (current.curveStartSec !== next.curveStartSec) return false;
    if (current.framePeriodMs !== next.framePeriodMs) return false;
    const a = current.sourceWindowSec;
    const b = next.sourceWindowSec;
    if (a === undefined || b === undefined) {
        if (a !== b) return false;
    } else if (Math.abs(a[0] - b[0]) > 1e-6 || Math.abs(a[1] - b[1]) > 1e-6) {
        return false;
    }
    const left = current.midiCurve;
    const right = next.midiCurve;
    if (left.length !== right.length) return false;
    if (left.length === 0) return true;
    const middle = left.length >> 1;
    for (const index of [0, middle, left.length - 1]) {
        if (left[index] !== right[index]) return false;
    }
    return true;
}
const sessionSlice = createSlice({
    name: "session",
    initialState: () =>
        isPluginMode() ? { ...initialState, tracks: [], selectedTrackId: null } : initialState,
    reducers: {
        applyClipSyllableAnalysis: applyClipSyllableAnalysisReducer,
        /**
         * 标记连续交互开始（拖动/滑动等）。
         * 在交互期间，连续操作类 thunk 的 fulfilled handler 会跳过 applyTimelineState()。
         */
        beginInteraction(state) {
            state._interactionLockCount = Math.max(0, state._interactionLockCount) + 1;
            if (isPluginMode()) state._pluginTimelineEpoch += 1;
            // 交互锁与手势会话是**同一段生命周期**的两个视角：前者给「哪些回包要
            // 跳过」用（轨道列表、插件纪元等旁路），后者给「快照推迟到何时」用。
            // 一起入账，才不会出现「锁在但会话不在」的半开状态。
            beginGestureSession(state, { kind: "interaction" }, state.timelineRevision);
        },
        /**
         * 标记连续交互结束。计数器归零后恢复正常的后端状态同步。
         */
        endInteraction(state) {
            state._interactionLockCount = Math.max(0, state._interactionLockCount - 1);
            if (isPluginMode()) state._pluginTimelineEpoch += 1;
            const deferred = endGestureSession(state);
            if (deferred) {
                // 交互锁已归零，此时落地不再被手势会话挡住。
                flushDeferredSnapshot(state, deferred);
            }
        },
        /**
         * 开始一次手势会话（任意画布）。参数编辑器用它声明「正在画参数线」，
         * 从而让 `applyTimelineState` 在笔画期间不落地任何后端快照。
         */
        beginGesture: beginGestureReducer,
        /** 结束一次手势会话；深度归零时落地被推迟的最新快照。 */
        endGesture: endGestureReducer,
        /**
         * 显式中止一次手势会话（窗口失焦 / 页面隐藏 / `pointercancel`）。
         *
         * 【为什么需要它】会话深度只能靠一次成功执行完的 reducer 递减。指针事件
         * 丢了（切窗口、被系统打断、触摸被浏览器接管）时，收尾的 reducer 永远不会
         * 被派发，深度就永久停在 1 —— 之后所有后端快照被无限推迟，时间轴冻死。
         * 中止是一条不依赖指针事件的收尾通道。
         */
        abortGesture: abortGestureReducer,
        /** 乐观更新轨道名称（立即反映到 UI，不等后端响应） */
        setTrackName(state, action: PayloadAction<{ trackId: string; name: string }>) {
            const track = state.tracks.find((entry) => entry.id === action.payload.trackId);
            if (track) {
                track.name = action.payload.name;
                // 同上：轨道名是工程数据。
                markProjectDirty(state.project);
            }
        },
        setTrackMeters(state, action: PayloadAction<Record<string, TrackMeterInfo>>) {
            state.trackMeters = action.payload;
        },
        clearTrackMeters(state) {
            state.trackMeters = {};
        },
        /**
         * 同步「操作记录」与撤销/重做可用性（`history_state` 后端事件 /
         * 挂载时的 get_history_state）。深度为 0 时对应的菜单项置灰、
         * 快捷键静默失败。
         */
        setHistoryState(
            state,
            action: PayloadAction<{
                undoDepth: number;
                redoDepth: number;
                backend?: "local" | "host";
                records?: HistoryRecordSummary[];
            }>,
        ) {
            applyHistoryDepths(state, action.payload.undoDepth, action.payload.redoDepth);
            const records = action.payload.records;
            if (Array.isArray(records)) {
                // 把顶层 `backend` 盖到每条记录上：`labelOf` 要按**记录来源**决定是否
                // 加 `history_op_` 前缀（宿主字符串原样显示，本地 op key 才查表）。
                const backend = action.payload.backend ?? "local";
                state.historyRecords = records.map((record) => ({
                    ...record,
                    backend: record.backend ?? backend,
                }));
            }
        },
        /**
         * 记下一条「item 已建成、等宿主交付音频」的导入。
         *
         * 【为什么按 item 去重】回执可能被重投（视图重连、媒体文档重开）；同一个 item
         * 记两次会让「导入后规格化」执行两遍，用户看到的是增益被叠了两次。
         */
        importPendingAdded(state, action: PayloadAction<PendingImportRecord>) {
            const index = state.pendingImports.findIndex(
                (entry) => entry.item === action.payload.item,
            );
            if (index >= 0) state.pendingImports[index] = action.payload;
            else state.pendingImports.push(action.payload);
            state.status = "Import waiting for the host";
        },
        /** 宿主终于认领了它：清掉待定记录（此刻 clip 已经能解析出真 clip id）。 */
        importReady(state, action: PayloadAction<{ item?: string; clipId?: string }>) {
            if (!action.payload.item) {
                state.pendingImports = [];
                return;
            }
            state.pendingImports = state.pendingImports.filter(
                (entry) => entry.item !== action.payload.item,
            );
            state.status = "Import done";
        },
        /**
         * 等太久（60 s）：升级成错误条。
         *
         * 【为什么不删记录、不删占位】宿主的 Item 是既成事实，插件没有资格替它撤回；
         * 能做的只有把「音频没来」这件事说出来，让用户去宿主里重做一次编辑或撤销。
         */
        importStalled(state, _action: PayloadAction<{ item?: string }>) {
            state.error = "import_audio_stalled";
        },

        markProjectEdited(state) {
            markProjectDirty(state.project);
        },
        checkpointHistory(state) {
            // 阶段归因：撤销检查点是一次纯主线程的同步工作，且总在"用户刚松手"时发生。
            markStage("history.checkpoint");
            // 撤销/重做由后端权威管理（history_step 返回完整
            // 时间线快照）。前端不再维护平行的快照栈——旧实现的本检查点与
            // 后端检查点在深度与内容上都可能错位，撤销时会先乐观渲染出任意
            // 旧状态、再被后端快照纠正，造成轨道视图闪屏。此 action 现在
            // 仅负责：1) 标记工程已修改；2) 递增 paramsEpoch 让参数编辑器
            // 重新取数（如 shiftParam 系列直接写曲线后的刷新）。
            markProjectDirty(state.project);
            state.paramsEpoch = (Number(state.paramsEpoch) || 0) + 1;
        },
        /** 供录音等后端直接导入时间轴的命令同步完整快照。 */
        applyTimelinePayload(state, action: PayloadAction<TimelineState>) {
            if (isPluginMode()) state._pluginTimelineEpoch += 1;
            // 后端直接导入的权威快照（如录音导入）：采纳其后端播放头。
            applyTimelineState(state, action.payload, { force: true, adoptPlayhead: true });
        },
        /**
         * MIDI 写回 / 物化带回的**作用域**时间线载荷。
         *
         * 【为什么单独一个 action】它有两个与 `applyTimelinePayload` 相反的取舍：
         *
         * 1. `preserveSelection`：MIDI 编辑是**编辑器内部**的动作，用户此刻的注意力
         *    在卷帘里，时间线选中的片段不该跟着换。显式"新建 MIDI 片段"对话框不走
         *    这里（那是用户的直接意图，采纳后端选区）。
         * 2. `adoptPlayhead: false`：一次音符编辑不该把光标挪回命令发生时的位置。
         *
         * 回包只描述被写的那一条片段（`scope_clip_ids`），其余片段由
         * `applyTimelineState` 按 id 合并保持引用。
         */
        applyMidiEditPayload(state, action: PayloadAction<unknown>) {
            applyTimelineState(state, action.payload, {
                force: true,
                adoptPlayhead: false,
                preserveSelection: true,
            });
        },
        /**
         * **显式**新建 MIDI 片段带回的作用域载荷。
         *
         * 与 `applyMidiEditPayload` 的唯一差别：它采纳后端选区。用户在对话框里按了
         * 「新建」，新片段就该被选中 —— 那是他的直接意图，不是编辑器的内部动作。
         * 播放头仍然不采纳（新建不移动光标）。
         */
        applyMidiCreatePayload(state, action: PayloadAction<unknown>) {
            applyTimelineState(state, action.payload, { force: true, adoptPlayhead: false });
        },
        bumpParamsEpoch(state) {
            state.paramsEpoch = (Number(state.paramsEpoch) || 0) + 1;
        },
        setToolMode(state, action: PayloadAction<ToolMode>) {
            // 工具切换是纯视图状态：不修改工程内容。
            // 不入 undo 历史（否则 Ctrl+Z 会先回退一次"不存在的内容变更"），
            // 也不标记 project.dirty（否则仅切工具就会触发"未保存"退出确认）。
            applyToolMode(state, action.payload);
        },
        /** 选择族子模式：参数线 range ↔ 参数块 block（进入 block 自动显示图层）。 */
        setSelectToolMode(state, action: PayloadAction<SelectToolMode>) {
            applySelectToolMode(state, action.payload);
        },
        setEditParam(state, action: PayloadAction<EditParam>) {
            state.editParam = action.payload;
        },
        setBpm(state, action: PayloadAction<number>) {
            // 与 Tempo Map 变化点一致的 BPM 范围（10-960）。
            state.bpm = clamp(action.payload, 10, 960);
        },
        setBeats(state, action: PayloadAction<number>) {
            state.beats = clamp(action.payload, 1, 32);
        },
        setGrid(state, action: PayloadAction<GridSize>) {
            state.grid = action.payload;
        },
        setPrimaryTimeUnit(state, action: PayloadAction<TimeUnit>) {
            if (VALID_TIME_UNITS.has(action.payload)) {
                state.primaryTimeUnit = action.payload;
            }
        },
        setSecondaryTimeUnit(state, action: PayloadAction<TimeUnitChoice>) {
            if (action.payload === "none" || VALID_TIME_UNITS.has(action.payload)) {
                state.secondaryTimeUnit = action.payload;
            }
        },
        setRulerLabelSpacingPx(state, action: PayloadAction<number>) {
            state.rulerLabelSpacingPx = Math.max(
                40,
                Math.min(320, Math.round(Number(action.payload) || 110)),
            );
        },
        setPlayheadTimePlacement(state, action: PayloadAction<PlayheadTimePlacement>) {
            if (isPlayheadTimePlacement(action.payload)) {
                state.playheadTimePlacement = action.payload;
                // 旧字段跟着走：旧后端 / 旧前端读它时才不会与新的放置策略打架。
                state.showPlayheadTimeInTrackHeader =
                    resolvePlayheadTimePlacement(action.payload) === "trackHeader";
            }
        },
        setShowPlayheadTimeInTrackHeader(state, action: PayloadAction<boolean>) {
            state.showPlayheadTimeInTrackHeader = Boolean(action.payload);
            // 【迁移入口】旧调用点（设置页的历史复选框、外部脚本）仍然只给一个布尔：
            // 打开 = 放到轨道头，关闭 = 回到自动（状态栏），而不是"什么都不显示"。
            state.playheadTimePlacement = action.payload ? "trackHeader" : "auto";
        },
        setParamEditorSyncTimeline(state, action: PayloadAction<boolean>) {
            state.paramEditorSyncTimeline = Boolean(action.payload);
        },
        toggleAutoCrossfade(state) {
            state.autoCrossfadeEnabled = !state.autoCrossfadeEnabled;
        },
        toggleShowAllTakes(state) {
            state.showAllTakes = !state.showAllTakes;
        },
        toggleSyncEditsAcrossTakes(state) {
            state.syncEditsAcrossTakes = !state.syncEditsAcrossTakes;
        },
        toggleSplitTransition(state) {
            state.splitTransitionEnabled = !state.splitTransitionEnabled;
        },
        setSplitTransitionMode(state, action: PayloadAction<"fade" | "overlap">) {
            state.splitTransitionMode = action.payload;
        },
        setSplitTransitionDurationUnit(state, action: PayloadAction<"seconds" | "percent">) {
            state.splitTransitionDurationUnit = action.payload;
        },
        setSplitTransitionDurationSec(state, action: PayloadAction<number>) {
            state.splitTransitionDurationSec = clamp(Number(action.payload) || 0.01, 0.001, 10);
        },
        setSplitTransitionDurationPercent(state, action: PayloadAction<number>) {
            state.splitTransitionDurationPercent = clamp(Number(action.payload) || 1, 0.01, 100);
        },
        setSplitTransitionCurve(state, action: PayloadAction<SplitTransitionCurveType>) {
            state.splitTransitionCurve = action.payload;
        },
        setSplitTransitionOverlapCrossfade(state, action: PayloadAction<"auto" | "always">) {
            state.splitTransitionOverlapCrossfade = action.payload;
        },
        toggleSnap(state) {
            const next = !state.timelineSnap.enabled;
            state.timelineSnap.enabled = next;
            state.snapEnabled = next;
        },
        setTimelineSnapSettings(state, action: PayloadAction<Partial<TimelineSnapSettings>>) {
            state.timelineSnap = normalizeTimelineSnapSettings(state.timelineSnap, action.payload);
            state.snapEnabled = state.timelineSnap.enabled;
        },
        /**
         * MIDI 编辑器自己的设置片。
         *
         * 【为什么不复用 setTimelineSnapSettings】那份会写回 `state.snapEnabled`
         * —— 改 MIDI 网格顺手关掉时间轴吸附，正是这一轮要删掉的行为。
         */
        setMidiEditorSettings(state, action: PayloadAction<Partial<MidiEditorSettings>>) {
            state.midiEditor = normalizeMidiEditorSettings(state.midiEditor, action.payload);
        },
        /**
         * MIDI 编辑器的**唯一**绑定写入口。
         *
         * 【为什么只有一个】绑定是"这个窗口现在是谁"的唯一真值；任何第二处写入
         * （面板 props、独立窗口标题、会话缓存）都会与它分叉，而分叉的表现就是
         * "窗口里显示 A、工具条说 B"。
         */
        setMidiEditorBinding(
            state,
            action: PayloadAction<{ clipId: string; takeId: string | null } | null>,
        ) {
            const next = action.payload;
            if (!next || !next.clipId) {
                state.midiEditorBinding = null;
                return;
            }
            state.midiEditorBinding = {
                clipId: next.clipId,
                takeId: next.takeId ?? null,
            };
        },
        /**
         * 把可见 MIDI Take 的按需音符缓存写回会话（lite 载荷不带 note data）。
         *
         * `takeId` 缺省 = 旧的扁平写法（active Take 的投影）；给了 `takeId` 就写**那一条
         * Take** —— 混合 Clip 里非活跃 MIDI Take 的 lane 预览只能靠这份缓存存在。
         */
        hydrateMidiTakeNotes(
            state,
            action: PayloadAction<{
                clipId: string;
                takeId?: string | null;
                contentHash: string;
                notes: MidiNoteEvent[];
            }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            const { contentHash, notes, takeId } = action.payload;
            if (takeId) {
                const take = clip.takes?.find((entry) => entry.id === takeId);
                if (take) {
                    if (take.midiTakeContentHash !== contentHash) return;
                    if (take.midiTakeNoteData != null && take.midiTakeNoteData.length > 0) return;
                    take.midiTakeNoteData = notes;
                }
                if (clip.activeTakeId === takeId) {
                    if (clip.midiTakeContentHash !== contentHash) return;
                    if (clip.midiTakeNoteData != null && clip.midiTakeNoteData.length > 0) return;
                    clip.midiTakeNoteData = notes;
                }
                return;
            }
            if (clip.midiTakeContentHash !== contentHash) return;
            if (clip.midiTakeNoteData != null && clip.midiTakeNoteData.length > 0) return;
            // 只补音符；count 是服务端权威值，不在这里改写。
            clip.midiTakeNoteData = notes;
        },
        /**
         * **编辑器权威快照 → 时间轴缓存**（覆盖写，不只在空的时候补）。
         *
         * 编辑一条非活跃 MIDI Take 之后，时间轴上的那条 lane 必须立刻跟着变；而
         * `hydrateMidiTakeNotes` 是"只补空"的语义，正好写不进去。两者分工：
         *
         * | 动作 | 语义 |
         * |---|---|
         * | `hydrateMidiTakeNotes` | lite 载荷缺数组时**补一次** |
         * | `syncTakeMidiNotes` | 编辑器拿到了**权威内容**，覆盖缓存 |
         */
        syncTakeMidiNotes(
            state,
            action: PayloadAction<{
                clipId: string;
                takeId?: string | null;
                contentHash: string;
                notes: MidiNoteEvent[];
            }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            const { contentHash, notes, takeId } = action.payload;
            const take = takeId ? clip.takes?.find((entry) => entry.id === takeId) : undefined;
            const unchanged = (
                hash: string | undefined,
                data: readonly unknown[] | undefined,
            ): boolean => hash === contentHash && data != null && data.length === notes.length;
            if (take) {
                if (unchanged(take.midiTakeContentHash, take.midiTakeNoteData)) return;
                take.midiTakeNoteData = notes;
                take.midiTakeNoteCount = notes.length;
                take.midiTakeContentHash = contentHash;
            }
            if (takeId == null || clip.activeTakeId === takeId) {
                if (unchanged(clip.midiTakeContentHash, clip.midiTakeNoteData)) return;
                clip.midiTakeNoteData = notes;
                clip.midiTakeNoteCount = notes.length;
                clip.midiTakeContentHash = contentHash;
            }
        },
        togglePitchSnap(state) {
            state.pitchSnapEnabled = !state.pitchSnapEnabled;
        },
        setPitchSnapUnit(state, action: PayloadAction<PitchSnapUnit>) {
            state.pitchSnapUnit = action.payload;
        },
        setPitchSnapScale(
            state,
            action: PayloadAction<import("../../utils/musicalScales").ScaleKey>,
        ) {
            state.pitchSnapScale = action.payload;
        },
        setPitchSnapToleranceCents(state, action: PayloadAction<number>) {
            state.pitchSnapToleranceCents = clamp(action.payload, 0, 1000);
        },
        setParamBlockFollowPitch(state, action: PayloadAction<boolean>) {
            state.paramBlockFollowPitch = action.payload;
        },
        setScaleHighlightMode(state, action: PayloadAction<"always" | "off">) {
            state.scaleHighlightMode = action.payload;
        },
        setTempoMap(state, action: PayloadAction<TempoMap | null>) {
            const projectScale: ScaleLike | null =
                state.project.useCustomScale && state.project.customScale
                    ? state.project.customScale.notes
                    : state.project.baseScale;
            state.tempoMap = normalizeTempoMap(action.payload, state.bpm, state.beats || 4, {
                projectScale: projectScale ?? undefined,
                projectScaleName: state.project.useCustomScale
                    ? (state.project.customScale?.name ?? undefined)
                    : undefined,
                projectDenominator: state.project.timeSignatureDenominator,
            });
            // 保持工程基准值（bpm / 拍号）与 0 位置点一致，删除 Tempo Map 后回退一致。
            if (state.tempoMap) {
                const first = state.tempoMap.points[0];
                state.bpm = clamp(first.bpm, 10, 960);
                const firstSig = first.timeSignature ?? { numerator: 4, denominator: 4 };
                state.beats = Math.min(32, Math.max(1, Math.round(firstSig.numerator)));
                state.project.timeSignatureDenominator = clampDenominator(firstSig.denominator);
            }
        },
        setTempoMapVisible(state, action: PayloadAction<boolean>) {
            state.tempoMapVisible = action.payload;
        },
        toggleTempoMapVisible(state) {
            state.tempoMapVisible = !state.tempoMapVisible;
        },
        upsertCustomScalePreset(state, action: PayloadAction<CustomScalePreset>) {
            const incoming = sanitizeCustomScalePreset(action.payload);
            const idx = state.customScalePresets.findIndex((preset) => preset.id === incoming.id);
            if (idx >= 0) {
                state.customScalePresets[idx] = incoming;
            } else {
                state.customScalePresets.push(incoming);
            }
        },
        removeCustomScalePreset(state, action: PayloadAction<string>) {
            const presetId = action.payload;
            state.customScalePresets = state.customScalePresets.filter(
                (preset) => preset.id !== presetId,
            );
        },
        /** 新增或覆盖一个用户颤音预设（按 id 匹配）。 */
        upsertVibratoPreset(state, action: PayloadAction<VibratoPreset>) {
            const incoming = sanitizeVibratoPreset(action.payload);
            // 系统预设只能来自代码；混进用户列表会让"只读"失效。
            if (isBuiltinVibratoPresetId(incoming.id)) return;
            const idx = state.vibratoPresets.findIndex((preset) => preset.id === incoming.id);
            if (idx >= 0) {
                state.vibratoPresets[idx] = incoming;
                return;
            }
            if (state.vibratoPresets.length >= MAX_VIBRATO_PRESETS) return;
            state.vibratoPresets.push(incoming);
        },
        /**
         * 删除一个用户颤音预设，并把活动 id 迁移到一个仍然存在的预设上。
         *
         * 【为什么在这里迁移】活动 id 指向被删的预设会让"当前预设"悬空。迁移
         * 规则收在 `activeIdAfterRemoval` 里（纯函数、可单测），与预设编辑器
         * 各自维护一份相比不会漂移。
         */
        removeVibratoPreset(state, action: PayloadAction<string>) {
            const presetId = action.payload;
            const all = [...SYSTEM_VIBRATO_PRESETS, ...state.vibratoPresets];
            state.vibratoPresets = state.vibratoPresets.filter((preset) => preset.id !== presetId);
            state.activeVibratoPresetId = activeIdAfterRemoval(
                all,
                state.activeVibratoPresetId,
                presetId,
            );
            // 顺手把停用名单里的这条清掉：id 是随机生成的，留着不会误伤别的预设，
            // 但会让持久化的名单随着"建了又删"一直变长。
            state.disabledVibratoPresetIds = state.disabledVibratoPresetIds.filter(
                (id) => id !== presetId,
            );
        },
        /** 移动用户颤音预设的位置（仅用户段内部）。 */
        reorderVibratoPreset(state, action: PayloadAction<{ id: string; toIndex: number }>) {
            state.vibratoPresets = reorderUserVibratoPresets(
                state.vibratoPresets,
                action.payload.id,
                action.payload.toIndex,
            );
        },
        /**
         * 移动**系统预设**的位置。
         *
         * 顺序以 id 列表持久化：先取当前有效顺序（含出厂顺序兜底），再移动一项后整体
         * 写回 —— 这样"从未排过序"与"排过序"最终都落在同一份完整列表上。
         */
        reorderBuiltinVibratoPreset(state, action: PayloadAction<{ id: string; toIndex: number }>) {
            state.builtinVibratoPresetOrder = reorderBuiltinPresetIds(
                effectiveBuiltinPresetOrder(state.builtinVibratoPresetOrder),
                action.payload.id,
                action.payload.toIndex,
            );
        },
        /** 设定当前活动颤音预设。 */
        setActiveVibratoPreset(state, action: PayloadAction<string>) {
            state.activeVibratoPresetId = action.payload;
        },
        /**
         * 启用 / 停用一条颤音预设。
         *
         * 停用只影响本地的工具栏列表与循环切换，预设本身、以及"当前使用"的选择都
         * 不受影响 —— 停用正在用的那一条是允许的，它仍然是当前预设。
         */
        /**
         * 设置「摆放方式」（添加颤音时的参数）。
         *
         * 与预设无关，因此不碰任何预设数据；调用方随后 `persistUiSettings()` 落盘。
         */
        setVibratoBaseline(state, action: PayloadAction<BaselineMode>) {
            state.vibratoBaseline = action.payload;
        },
        toggleVibratoPresetEnabled(state, action: PayloadAction<string>) {
            const id = action.payload;
            const index = state.disabledVibratoPresetIds.indexOf(id);
            if (index >= 0) state.disabledVibratoPresetIds.splice(index, 1);
            else state.disabledVibratoPresetIds.push(id);
        },
        /**
         * 环绕切换活动颤音预设。
         *
         * `delta` 的语义与 `clip.cycleTake`、`layout.focusNext` 一致：一个实现
         * 同时服务"上一个"与"下一个"。被停用的预设**跳过**。
         */
        cycleActiveVibratoPreset(state, action: PayloadAction<1 | -1>) {
            const all = resolveVibratoPresets(
                state.vibratoPresets,
                state.builtinVibratoPresetOrder,
            ).all;
            const next = cycleVibratoPresetId(
                enabledVibratoPresets(all, state.disabledVibratoPresetIds),
                state.activeVibratoPresetId,
                action.payload,
            );
            if (next) state.activeVibratoPresetId = next;
        },
        togglePlayheadZoom(state) {
            state.playheadZoomEnabled = !state.playheadZoomEnabled;
        },
        toggleLockParamLines(state) {
            state.lockParamLinesEnabled = !state.lockParamLinesEnabled;
        },
        /** 更新节拍器配置（引擎应用 + 持久化由 thunk `updateMetronome` 负责）。 */
        setMetronomeConfig(
            state,
            action: PayloadAction<
                Partial<{
                    metronomeEnabled: boolean;
                    metronomeGain: number;
                    metronomeMode: "grid" | "beat" | "bar";
                    metronomeSound: "click" | "woodblock" | "beep";
                    metronomeAccent: boolean;
                }>
            >,
        ) {
            const p = action.payload;
            if (p.metronomeEnabled != null) state.metronomeEnabled = p.metronomeEnabled;
            if (p.metronomeGain != null)
                state.metronomeGain = Math.min(1, Math.max(0, Number(p.metronomeGain) || 0));
            if (
                p.metronomeMode === "grid" ||
                p.metronomeMode === "beat" ||
                p.metronomeMode === "bar"
            )
                state.metronomeMode = p.metronomeMode;
            if (
                p.metronomeSound === "click" ||
                p.metronomeSound === "woodblock" ||
                p.metronomeSound === "beep"
            )
                state.metronomeSound = p.metronomeSound;
            if (p.metronomeAccent != null) state.metronomeAccent = p.metronomeAccent;
        },
        /** 设置/清除静音检测预览覆盖层（对话框打开期间存在，任何时间线提交即失效）。 */
        setSilencePreview(
            state,
            action: PayloadAction<Record<string, Array<[number, number]>> | null>,
        ) {
            state.silencePreviewSegments = action.payload;
            // 清除预览（关闭 / 应用）时一并作废在途分析请求：否则对话框
            // 关闭后迟到的 fulfilled 仍通过 requestId 守卫，把过期的静音
            // 区域重新画回时间线（甚至画到切除后的新剪辑上）。
            if (action.payload === null) {
                state._silencePreviewRequestId = null;
            }
        },
        /** 更新静音检测对话框参数（持久化由调用方走 persistUiSettings）。 */
        setSilenceDetectOptions(state, action: PayloadAction<Partial<SilenceDetectSettings>>) {
            state.silenceDetectOptions = {
                ...state.silenceDetectOptions,
                ...action.payload,
            };
        },
        /**
         * 更新搜索匹配设置（部分字段；持久化由调用方走 persistUiSettings）。
         *
         * 合并后统一过一遍 `normalizeSearchSettings`：调用点只传改动的那一项，
         * 未传的项保持不变，非法值（旧配置 / 手改文件）在这里被收敛。
         */
        setSearchSettings(state, action: PayloadAction<Partial<SearchSettings>>) {
            state.searchSettings = normalizeSearchSettings({
                ...state.searchSettings,
                ...action.payload,
            });
        },
        setSearchSettingsDialogOpen(state, action: PayloadAction<boolean>) {
            state.searchSettingsDialogOpen = action.payload;
        },
        /** 记录应用级命令带的最近使用（写入口只有 CommandPaletteHost 的调用成功路径）。 */
        recordCommandPaletteRecent(state, action: PayloadAction<string>) {
            state.commandPaletteRecent = pushCommandPaletteRecent(
                state.commandPaletteRecent,
                action.payload,
            );
        },
        /**
         * 更新文件浏览器视图选项（部分字段；持久化由调用方走 `persistUiSettings`）。
         *
         * 合并后统一过一遍 `normalizeFileBrowserViewOptions`：调用点只传改动的那一项，
         * 非法值（旧配置 / 手改文件）在这里被收敛。
         *
         * 【切换排序依据时为什么要连带改方向】"按日期"几乎总是想看最新的，
         * 沿用上一次的方向会让它默认排成最旧在前。见 `DEFAULT_SORT_DESCENDING`。
         */
        setFileBrowserView(state, action: PayloadAction<Partial<FileBrowserViewOptions>>) {
            const patch = action.payload;
            const next = normalizeFileBrowserViewOptions({
                ...state.fileBrowserView,
                ...patch,
            });
            if (patch.sortMode !== undefined && patch.sortDescending === undefined) {
                next.sortDescending = DEFAULT_SORT_DESCENDING[patch.sortMode];
            }
            state.fileBrowserView = next;
        },
        /**
         * 目录导入选项（部分覆盖）。
         *
         * 【为什么与视图选项一样"改动即生效"】它们是**下次导入的默认值**，没有
         * "应用"这一步可言 —— 用户改完就关掉对话框，不该还需要再点一次确定。
         */
        setFolderImportOptions(state, action: PayloadAction<Partial<FolderImportOptions>>) {
            state.folderImportOptions = normalizeFolderImportOptions({
                ...state.folderImportOptions,
                ...action.payload,
            });
        },
        /** 覆盖常用位置列表（顺序即显示顺序；去重与去空白在此收口）。 */
        setFileBrowserFavorites(state, action: PayloadAction<string[]>) {
            const seen = new Set<string>();
            state.fileBrowserFavorites = action.payload
                .map((path) => path.trim())
                .filter((path) => {
                    if (!path || seen.has(path)) return false;
                    seen.add(path);
                    return true;
                });
        },
        toggleQuickSearchAutoNormalize(state) {
            state.quickSearchAutoNormalizeEnabled = !state.quickSearchAutoNormalizeEnabled;
        },
        setSaveUndoHistoryByDefault(state, action: PayloadAction<boolean>) {
            state.saveUndoHistoryByDefault = Boolean(action.payload);
        },
        setDefaultStretchAlgorithm(state, action: PayloadAction<StretchAlgorithmOption>) {
            state.defaultStretchAlgorithm = action.payload;
        },
        setDefaultHifiganMelStretch(state, action: PayloadAction<boolean>) {
            state.defaultHifiganMelStretch = action.payload;
        },
        setOrtEp(state, action: PayloadAction<string>) {
            state.ortEp = action.payload;
        },
        /** 记录 vslib 可用性（启动探测一次）。null = 未知，按不可用处理。 */
        setVslibAvailable(state, action: PayloadAction<boolean | null>) {
            state.vslibAvailable = action.payload;
        },
        setOrtDeviceKey(state, action: PayloadAction<string | null>) {
            state.ortDeviceKey = action.payload;
        },
        toggleAutoBackgroundRender(state) {
            state.autoBackgroundRender = !state.autoBackgroundRender;
        },
        /** 覆盖整块渲染缓存设置（对话框保存时调用）。 */
        setRenderCacheSettings(state, action: PayloadAction<Partial<RenderCacheSettings>>) {
            state.renderCache = { ...state.renderCache, ...action.payload };
        },
        /** 覆盖整块导入声道策略（对话框保存时调用）。 */
        setChannelImportPolicy(state, action: PayloadAction<Partial<ChannelImportPolicy>>) {
            state.channelImportPolicy = { ...state.channelImportPolicy, ...action.payload };
        },
        /** 覆盖整块指针设备偏好（设置面板保存时调用）。 */
        setPenInputSettings(state, action: PayloadAction<Partial<PenInputSettings>>) {
            state.penInput = { ...state.penInput, ...action.payload };
        },
        /** 镜像后端 `playback_rendering_state` 事件的 active/target（进度走 App 本地状态）。
         *  `blocking` 为阻塞式前台预渲染（target="original"）的独立镜像；缺省时按
         *  active+target 推导（测试夹具与旧调用方的兼容路径）。 */
        setPlaybackRenderingState(
            state,
            action: PayloadAction<{
                active: boolean;
                target: string | null;
                blocking?: boolean;
            }>,
        ) {
            state.playbackRenderingActive = action.payload.active;
            state.playbackRenderingTarget = action.payload.target;
            state.playbackBlockingRenderActive =
                action.payload.blocking ??
                (action.payload.active && action.payload.target === "original");
        },
        setVisibleReferenceRootTrackIds(state, action: PayloadAction<string[]>) {
            state.visibleReferenceRootTrackIds = Array.from(
                new Set(
                    action.payload.filter(
                        (id): id is string => typeof id === "string" && id.trim().length > 0,
                    ),
                ),
            );
        },
        toggleVisibleReferenceRootTrackId(state, action: PayloadAction<string>) {
            const trackId = action.payload;
            if (state.visibleReferenceRootTrackIds.includes(trackId)) {
                state.visibleReferenceRootTrackIds = state.visibleReferenceRootTrackIds.filter(
                    (id) => id !== trackId,
                );
                return;
            }
            const track = state.tracks.find((t) => t.id === trackId);
            if (!track || track.parentId) return;
            let currentRootId: string | null = state.selectedTrackId;
            if (currentRootId) {
                let cursor: { id: string; parentId?: string | null } | undefined =
                    state.tracks.find((t) => t.id === currentRootId);
                while (cursor?.parentId) {
                    cursor = state.tracks.find((t) => t.id === cursor!.parentId);
                }
                currentRootId = cursor?.id ?? null;
            }
            if (trackId === currentRootId) return;
            state.visibleReferenceRootTrackIds = [...state.visibleReferenceRootTrackIds, trackId];
        },
        toggleAutoScroll: toggleAutoScrollReducer,
        setAutoScrollMode: setAutoScrollModeReducer,
        toggleIgnoreGrouping(state) {
            state.ignoreGrouping = !state.ignoreGrouping;
        },
        toggleRippleEnabled: toggleRippleEnabledReducer,
        setRippleScope: setRippleScopeReducer,
        toggleGroupDisabledLocal(state, action: PayloadAction<string>) {
            const idx = state.disabledGroupIds.indexOf(action.payload);
            if (idx >= 0) {
                state.disabledGroupIds.splice(idx, 1);
            } else {
                state.disabledGroupIds.push(action.payload);
            }
        },
        toggleAlwaysShowParamBlocks(state) {
            applyAlwaysShowParamBlocks(state, !state.alwaysShowParamBlocks);
        },
        setAlwaysShowParamBlocks(state, action: PayloadAction<boolean>) {
            applyAlwaysShowParamBlocks(state, action.payload);
        },
        toggleParamEditorSeekPlayhead(state) {
            state.paramEditorSeekPlayheadEnabled = !state.paramEditorSeekPlayheadEnabled;
        },
        toggleParamEditorTimelineClickSelectTrack(state) {
            state.paramEditorTimelineClickSelectTrackEnabled =
                !state.paramEditorTimelineClickSelectTrackEnabled;
        },
        toggleClipboardPreview(state) {
            state.showClipboardPreview = !state.showClipboardPreview;
        },
        toggleParamValuePopup(state) {
            state.showParamValuePopup = !state.showParamValuePopup;
        },
        /** 切换 Clip 源音高参考线图层（视图菜单的显示开关，默认开）。 */
        toggleClipPitchOverlay(state) {
            state.showClipPitchOverlay = !state.showClipPitchOverlay;
        },
        /**
         * 切换「自动写入 Take 音高」（参数编辑器工具栏的 Take 音高互转菜单）。
         *
         * 【为什么只是一个布尔翻转】真正生效的判据在插件侧：会话 actor 每 100 ms 读一次
         * 进程级设置副本，而这个字段落盘后由 `ui_settings_apply` 同步过去。前端这份只负责
         * 画勾选态与把用户的意图写进设置文件。
         */
        toggleReaperAutoTakePitchWrite(state) {
            state.reaperAutoTakePitchWrite = !state.reaperAutoTakePitchWrite;
        },
        /**
         * 切换某参数纵轴标尺的展示单位（倍率 ↔ dB）。
         *
         * 只对支持切换的参数生效（音量 / 动态）；其余参数点击纵轴不应有任何反应，
         * 因此这里静默忽略而不是写入无效键 —— 无效键会让持久化里堆出无意义配置。
         */
        toggleParamAxisUnit(state, action: PayloadAction<string>) {
            const param = action.payload;
            if (!supportsParamAxisUnit(param)) return;
            const next = nextParamAxisUnit(resolveParamAxisUnit(state.paramAxisUnits, param));
            state.paramAxisUnits = { ...state.paramAxisUnits, [param]: next };
        },
        toggleParamAxisDirection(state, action: PayloadAction<string>) {
            const param = action.payload;
            if (!isPanParam(param)) return;
            const next = nextPanAxisDirection(
                resolvePanAxisDirection(state.paramAxisDirections, param),
            );
            state.paramAxisDirections = { ...state.paramAxisDirections, [param]: next };
        },
        /* 拖动方向的循环 / 直设住在 `./sessionSlice/dragDirection`：每个工具的可用
           方向集不同，规则与"为什么没有开关"一并写在那里。 */
        cycleDragDirection: cycleDragDirectionReducer,
        setDragDirection: setDragDirectionReducer,
        setEdgeSmoothnessPercent(state, action: PayloadAction<number>) {
            state.edgeSmoothnessPercent = clamp(Number(action.payload) || 0, 0, 100);
        },
        setPlayheadSec: {
            reducer(state, action: PayloadAction<{ sec: number; atMs: number }>) {
                // 【为什么这里是全仓的单一闸门】乐观写播放光标只有这一个入口，而"跳转"
                // 在非 ARA 宿主里必然失败（`set_transport` 需要 ARA 播放请求）。闸在
                // 入口上，十几处"先写乐观值再打后端"的调用点就一起被覆盖 —— 否则每一处
                // 都要自己判一次，而漏掉任何一处都会重现"先跳过去再跳回来"。
                if (!intentPlayheadSec(state, action.payload.sec)) return;
                state.playheadLocalAtMs = action.payload.atMs;
            },
            // 【为什么时间戳走 `prepare`】reducer 必须纯：卫星窗口会重放广播动作
            // （detachBridge），"同一 action 对象必须得到同一新状态"。此前在 reducer
            // 里读时钟，两个窗口为同一条跳转算出不同的避让窗口。墙钟（而非
            // performance.now()）是因为它跨窗口可比 —— 比较对象是轮询采样携带的
            // 到达时刻（见 transport.ts 的 localWriteRecent），两者必须同一时间基
            // （与 saveDockPreset 的 createdAtMs 同一模式）。
            prepare(sec: number) {
                return { payload: { sec, atMs: Date.now() } };
            },
        },
        /** 设置/清除待执行的“聚焦播放光标”请求（见 pendingPlayheadRevealSec 注释）。 */
        setPendingPlayheadReveal(state, action: PayloadAction<number | null>) {
            state.pendingPlayheadRevealSec = action.payload;
        },
        setAudioPath(state, action: PayloadAction<string>) {
            state.audioPath = action.payload;
        },
        setProjectNotesMarkdown(state, action: PayloadAction<string>) {
            const next = action.payload;
            if (state.project.notesMarkdown === next) {
                return;
            }
            state.project.notesMarkdown = next;
            state.project.dirty = true;
        },
        closeVocalShifterSkippedFilesDialog(state) {
            state.vocalShifterSkippedFilesDialog = null;
        },
        closeReaperSkippedFilesDialog(state) {
            state.reaperSkippedFilesDialog = null;
        },
        closeSaveVersionConflictDialog(state) {
            state.saveVersionConflictDialog = null;
        },
        setSelectedClip(state, action: PayloadAction<string | null>) {
            /*
             * 【语义：设主目标】对象已经在集合里 ⇒ 只挪焦点；不在（或传 null）⇒
             * 整份替换。这一条让"先 setMulti 再 setSelected"的老写法仍然成立，
             * 但它写的是**一个**快照，不是第二个真值。
             */
            const id = action.payload;
            if (id == null) {
                writeClipSelection(state, clearClipSelection());
                return;
            }
            writeClipSelection(
                state,
                state.clipSelection.ids.includes(id)
                    ? { ...state.clipSelection, primaryId: id }
                    : selectOnlyClip(id),
            );
            {
                const nextTrackId = resolveTrackIdForClipSelection({
                    currentTrackId: state.selectedTrackId,
                    clips: state.clips,
                    clipId: id,
                });
                if (nextTrackId !== state.selectedTrackId) {
                    state.selectedTrackId = nextTrackId;
                }
            }
        },
        setSelectedClipPreservingTrack(state, action: PayloadAction<string | null>) {
            // 与 setSelectedClip 同语义，只是不联动"选中轨道"。
            const id = action.payload;
            if (id == null) {
                writeClipSelection(state, clearClipSelection());
                return;
            }
            writeClipSelection(
                state,
                state.clipSelection.ids.includes(id)
                    ? { ...state.clipSelection, primaryId: id }
                    : selectOnlyClip(id),
            );
        },
        setMultiSelectedClipIds(state, action: PayloadAction<string[]>) {
            // 本 action 是**用户显式选择**的入口（框选 / 修饰键点击 / 范围选择 /
            // 全选 / 取消选择），因此标记为有意图。
            writeClipSelection(state, replaceClipSelection(action.payload, { intentional: true }));
        },
        /**
         * 一次写入完整快照（框选 / Ctrl 翻转 / Shift 范围）。
         *
         * 【为什么必须有它】`setMultiSelectedClipIds` 只能表达"集合是什么"，
         * 表达不了"这次是翻转还是替换"，也带不上锚点。框选提交需要三样一起写。
         */
        setClipSelection(state, action: PayloadAction<ClipSelectionSnapshot>) {
            writeClipSelection(state, action.payload);
        },
        /**
         * 动作驱动的批量选中（粘贴 / 复制拖拽 / 分割 / 导入等）。
         *
         * 与 `setMultiSelectedClipIds` 的唯一差别是把
         * `multiSelectionIntentional` 置为 `false`：这些动作只是"把新产生的东西
         * 设为当前选中"，用户并未表达"我要整组拖动"，因此内核拖拽起手会收敛选区。
         */
        setMultiSelectedClipIdsFromAction(state, action: PayloadAction<string[]>) {
            writeClipSelection(state, replaceClipSelection(action.payload, { intentional: false }));
        },
        /** 参数线选区存在性同步（PianoRollPanel 在 selectionUi 变化时派发），
         *  同时把剪贴板上下文标记为参数侧。拖拽期间的重复派发值不变，
         *  immer 判定无修改直接跳过，不触发重渲染。 */
        setParamSelectionActive(state, action: PayloadAction<boolean>) {
            state.paramSelectionActive = action.payload;
            state.selectionContext = "param";
        },
        /** 复制/剪切失败（系统剪贴板被占用等）时在状态栏给出可见反馈。 */
        setClipboardOperationFailed(state, action: PayloadAction<{ op: "copy" | "cut" }>) {
            state.status =
                action.payload.op === "cut" ? "Clipboard cut failed" : "Clipboard copy failed";
        },
        moveClipStart(state, action: PayloadAction<{ clipId: string; startSec: number }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (clip) {
                clip.startSec = Math.max(0, action.payload.startSec);
                // 拖动超出边界时自动扩展工程时长
                const clipEnd = clip.startSec + clip.lengthSec;
                if (clipEnd > state.projectSec) {
                    state.projectSec = Math.ceil(clipEnd);
                }
            }
        },
        /**
         * 批量起点平移（波纹实时预览用）。
         *
         * 与 `moveClipStart` 语义逐条一致（钳零 + 越界自动扩展工程时长），但
         * 波纹 "all" 模式每帧要对 K 个跟随 clip 派发；逐条 `moveClipStart` 各自
         * 跑一次 immer producer 并做 O(N) 的 `clips.find`，合计 O(K·N)/帧，大工程
         * 拖拽明显卡顿。这里先建一次 id 索引，复杂度压回 O(N+K)（与
         * `applyOptimisticBulkClipState` 同法）。
         */
        moveClipsStartBulk(
            state,
            action: PayloadAction<Array<{ clipId: string; startSec: number }>>,
        ) {
            const clipsById = new Map(state.clips.map((clip) => [clip.id, clip]));
            for (const { clipId, startSec } of action.payload) {
                const clip = clipsById.get(clipId);
                if (!clip) continue;
                clip.startSec = Math.max(0, startSec);
                // 拖动超出边界时自动扩展工程时长
                const clipEnd = clip.startSec + clip.lengthSec;
                if (clipEnd > state.projectSec) {
                    state.projectSec = Math.ceil(clipEnd);
                }
            }
        },
        moveClipTrack(state, action: PayloadAction<{ clipId: string; trackId: string }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (clip) {
                clip.trackId = action.payload.trackId;
            }
        },
        setClipLength(state, action: PayloadAction<{ clipId: string; lengthSec: number }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (clip) {
                clip.lengthSec = Math.max(0.0, action.payload.lengthSec);
                // 与后端及 applyOptimisticClipState 一致：偏移必须落在
                // [0, length] 内，否则留下越界的"幻影吸附目标"。
                if (clip.snapOffsetSec > clip.lengthSec) {
                    clip.snapOffsetSec = clip.lengthSec;
                }
            }
        },
        /** SnapOffset（吸附偏移）乐观更新：拖拽三角手柄实时预览。 */
        setClipSnapOffset(state, action: PayloadAction<{ clipId: string; snapOffsetSec: number }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            // 与后端一致：偏移必须落在 [0, length] 内。
            const offset = Math.max(0, Number(action.payload.snapOffsetSec) || 0);
            clip.snapOffsetSec = Math.min(offset, clip.lengthSec);
        },
        setClipPlaybackRate(
            state,
            action: PayloadAction<{ clipId: string; clipPlaybackRate: number }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            const takes = clip.takes ?? [];
            const activeTake = takes.find((entry) => entry.id === clip.activeTakeId) ?? takes[0];
            const takeRate = activeTake
                ? activeTake.playbackRate
                : clamp(clip.playbackRate / getClipRateMultiplier(clip), 0.1, 10);
            clip.clipPlaybackRate = clamp(action.payload.clipPlaybackRate, 0.1, 10);
            clip.playbackRate = clamp(clip.clipPlaybackRate * takeRate, 0.1, 10);
            /*
             * Clip 级倍率是**乘数**：它天然作用于每条 Take（有效速率 = 倍率 ×
             * Take 速率）。这里不能把各 Take 的自身速率改成同一个值 —— 那会
             * 抹掉多 Take 之间本来就不同的速率，且后端快照又会还原，拖拽期间
             * 表现为 inactive 波形反复抽搐。
             */
            state.playbackRateVersion = (Number(state.playbackRateVersion) || 0) + 1;
        },
        setClipSourceRange(
            state,
            action: PayloadAction<{
                clipId: string;
                sourceStartSec?: number;
                sourceEndSec?: number;
            }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            const takeSyncBefore = captureClipTakeSyncBefore(clip);
            /*
             * 【两端同时给出时校验跨度】Slip 是唯一同时写两端的调用点，而它曾经
             * 把一条 115 秒 MIDI Take 的窗口写成 `(99.211, 99.211)` —— 零跨度是
             * 所有 Loop / 平铺数学的周期来源，归零之后代价放大 23 042 倍。
             *
             * 只校验**两端都给**的写入：trim 是单边写入，单边时跨度由另一端与
             * 长度共同决定，不该在这里被拒绝。
             *
             * 拒绝的方式是"这一帧不写"（保留旧窗口），而不是把跨度夹到某个最小值
             * —— 后者会把一个明显的错误变成一个看起来正常的状态。
             */
            if (
                action.payload.sourceStartSec !== undefined &&
                action.payload.sourceEndSec !== undefined &&
                !isUsableSourceWindow(action.payload.sourceStartSec, action.payload.sourceEndSec)
            ) {
                emitEditTelemetry("warn", "clip.window.rejected", {
                    clipId: clip.id,
                    where: "reducer",
                });
                return;
            }
            if (action.payload.sourceStartSec !== undefined) {
                // 与 sourceEndSec 同一口径：**不得钳制到 ≥0**（Slip 向左滑出媒体
                // 起点 ⇒ 负起点 = 前导静音，是既定合法状态；见下方注释）。这里用
                // `Number.isFinite` 而不是 `Number(x) || 0`：后者虽然也保留负数
                // （-3 是真值），但会把 NaN 静默变成 0，与对侧行为不一致。
                const value = Number(action.payload.sourceStartSec);
                clip.sourceStartSec = Number.isFinite(value) ? value : clip.sourceStartSec;
            }
            if (action.payload.sourceEndSec !== undefined) {
                // 注意：**不得钳制到 ≥0**。倒放 Clip 的消费窗口锚定 se，
                // 合法状态包含 se<0（整窗在媒体下方的纯静音段）与 se>D
                // （前导静音）；此处一旦拍扁，渲染/音频/后续编辑全部基于
                // 被摧毁的窗口工作。
                const value = Number(action.payload.sourceEndSec);
                clip.sourceEndSec = Number.isFinite(value) ? value : clip.sourceEndSec;
            }

            // active take 的乐观投影 + 其余 Take 的**相对**源窗口位移。
            // 绝对复制会让 Slip / trim 把 inactive lane 拽到 active 的窗口上
            // （用户报告的"波形先闪回再闪回"）。
            syncTakesForClipEdit(
                state,
                clip,
                {
                    sourceStartSec: action.payload.sourceStartSec,
                    sourceEndSec: action.payload.sourceEndSec,
                },
                takeSyncBefore,
            );
        },
        setClipFades(
            state,
            action: PayloadAction<{
                clipId: string;
                fadeInSec?: number;
                fadeOutSec?: number;
                fadeInShape?: number;
                fadeOutShape?: number;
                fadeInDir?: number;
                fadeOutDir?: number;
                fadeInS?: number;
                fadeOutS?: number;
            }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            if (action.payload.fadeInSec !== undefined) {
                clip.fadeInSec = Math.max(0, action.payload.fadeInSec);
            }
            if (action.payload.fadeOutSec !== undefined) {
                clip.fadeOutSec = Math.max(0, action.payload.fadeOutSec);
            }
            // 形状原样透传（REAPER 允许小数变体）；曲率夹紧到 [-1, 1]。
            if (action.payload.fadeInShape !== undefined) {
                clip.fadeInShape = action.payload.fadeInShape;
            }
            if (action.payload.fadeOutShape !== undefined) {
                clip.fadeOutShape = action.payload.fadeOutShape;
            }
            if (action.payload.fadeInDir !== undefined) {
                clip.fadeInDir = Math.min(1, Math.max(-1, action.payload.fadeInDir));
            }
            if (action.payload.fadeOutDir !== undefined) {
                clip.fadeOutDir = Math.min(1, Math.max(-1, action.payload.fadeOutDir));
            }
            // S 轴：REAPER ≥7.81 的第二根连续轴，同样夹紧到 [-1, 1]。
            if (action.payload.fadeInS !== undefined) {
                clip.fadeInS = Math.min(1, Math.max(-1, Number(action.payload.fadeInS) || 0));
            }
            if (action.payload.fadeOutS !== undefined) {
                clip.fadeOutS = Math.min(1, Math.max(-1, Number(action.payload.fadeOutS) || 0));
            }
            // hostFades 是显示投影，不是持久化字段：本地镜像只服务当前编辑，
            // 下一次权威 TimelineState 快照会整份替换它。形状补丁还会把本地
            // dir/S 纠正成后端实际写入的预设轴，保证下一次拖拽从画面上的轴起步。
            applyHostFadeAxesPreviewToClip(clip, action.payload);
        },
        /** 自动交叉淡化长度（与手动 fade 分离，见 autoCrossfade.ts 的模型说明）。 */
        setClipAutoFades(
            state,
            action: PayloadAction<{
                clipId: string;
                autoFadeInSec?: number;
                autoFadeOutSec?: number;
            }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            if (action.payload.autoFadeInSec !== undefined) {
                clip.autoFadeInSec = Math.max(0, action.payload.autoFadeInSec);
            }
            if (action.payload.autoFadeOutSec !== undefined) {
                clip.autoFadeOutSec = Math.max(0, action.payload.autoFadeOutSec);
            }
        },
        /**
         * 乐观预览"旋钮的增益"。
         *
         * 【为什么写 clip_gain 而不是 gain】旋钮编辑的是 **item** 层（REAPER 的 D_VOL），
         * take 层归 take 属性面板。写错层会让 header 读数与实际听感分叉。
         */
        setClipGain(state, action: PayloadAction<{ clipId: string; gain: number }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            clip.clip_gain = clampGain(Number(action.payload.gain));
        },
        setClipMuted(state, action: PayloadAction<{ clipId: string; muted: boolean }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            clip.muted = Boolean(action.payload.muted);
        },
        setClipsGroupId(
            state,
            action: PayloadAction<{ clipIds: string[]; groupId: string | null }>,
        ) {
            const ids = new Set(action.payload.clipIds);
            for (const clip of state.clips) {
                if (ids.has(clip.id)) {
                    clip.groupId = action.payload.groupId ?? undefined;
                }
            }
        },
        /** 乐观更新 clip 颜色（立即反映到 UI，后端确认前先行生效）。*/
        optimisticUpdateClipColor(
            state,
            action: PayloadAction<{ clipId: string; color: ClipColor }>,
        ) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            clip.color = normalizeClipColor(action.payload.color);
        },
        /** 回滚 clip 颜色（后端失败时恢复到旧值） */
        rollbackClipColor(state, action: PayloadAction<{ clipId: string; color: ClipColor }>) {
            const clip = state.clips.find((entry) => entry.id === action.payload.clipId);
            if (!clip) return;
            clip.color = normalizeClipColor(action.payload.color);
        },
        setTrackVolume(state, action: PayloadAction<{ trackId: string; volume: number }>) {
            const track = state.tracks.find((entry) => entry.id === action.payload.trackId);
            if (track) {
                track.volume = clamp(action.payload.volume, 0, MAX_TRACK_VOLUME);
                // 轨道音量写进工程文件：改了不标脏，切工程时会被静默丢弃。
                markProjectDirty(state.project);
            }
        },
        /** 更新某个 clip 的音高曲线（来自后端 clip_pitch_data 事件）*/
        setClipPitchData(
            state,
            action: PayloadAction<{
                clipId: string;
                curveStartSec: number;
                sourceWindowSec?: [number, number];
                midiCurve: number[];
                framePeriodMs: number;
                geometryKey?: number;
                emitSeq?: number;
            }>,
        ) {
            const {
                clipId,
                curveStartSec,
                sourceWindowSec,
                midiCurve,
                framePeriodMs,
                geometryKey,
                emitSeq,
            } = action.payload;
            /*
             * 【晚到的旧载荷必须被丢掉】推送与补取是两条独立通道：一次拉伸会让两条
             * 通道各回一份曲线，而它们的到达顺序没有任何保证。旧实现无条件写入，
             * 于是"先到的新曲线被后到的旧曲线覆盖" —— 用户看到的是参考线永久停在
             * 旧窗口上（overlay 判它 stale，补取又认为"已有曲线"）。
             *
             * 判据只用载荷自带的序号与几何指纹，不猜时间：
             *   * 两份都带 `emitSeq` ⇒ 小的那份是旧的；
             *   * 序号相同或缺失 ⇒ 比 `geometryKey`（不同 = 不同几何，不可比，接受）；
             *   * 都没有 ⇒ 保持旧行为（旧后端）。
             */
            const current = state.clipPitchCurves[clipId];
            if (current && emitSeq !== undefined) {
                const previousSeq = current.emitSeq;
                if (previousSeq !== undefined && emitSeq < previousSeq) return;
                if (
                    previousSeq !== undefined &&
                    emitSeq === previousSeq &&
                    geometryKey !== undefined &&
                    current.geometryKey !== undefined &&
                    geometryKey !== current.geometryKey
                ) {
                    return;
                }
            }
            /*
             * 【补取不得覆盖推送】`emitSeq` 是**推送与补取共用的序号空间**：带序号的
             * 那份一定是其中较新的一条通道产物，不带序号的只可能来自旧后端或别的
             * 旁路。后者只能填补空缺，不能把一条带序号的曲线（连同它的序号）换成
             * 一份无法比较的东西 —— 那会让**下一次**比较也失效。
             */
            if (current && emitSeq === undefined && current.emitSeq !== undefined) return;
            const next = {
                curveStartSec,
                sourceWindowSec,
                midiCurve,
                framePeriodMs,
                geometryKey,
                emitSeq,
            };
            const changed = !sameClipPitchCurve(current, next);
            state.clipPitchCurves[clipId] = next;
            /*
             * 【只有"画出来的东西真的变了"才推进 `paramsEpoch`】它是**参数帧取数**的
             * 触发器：无脑推进会让"落一份曲线 → 取一次参数帧 → 会话状态再变 → 再补取"
             * 形成自激环（现场 `ui.fetch.repeat count=6 windowMs=1000`）。同一份曲线被
             * 重复投递（推送与补取各来一次、宿主重同步）是常态，不该有代价。
             */
            if (changed) state.paramsEpoch = (Number(state.paramsEpoch) || 0) + 1;
        },
        setClipFormantStatus(
            state,
            action: PayloadAction<{
                clipId: string;
                status: "ready" | "rebuilding" | "failed";
            }>,
        ) {
            state.clipFormantStatus[action.payload.clipId] = action.payload.status;
        },
        /** 写入某个 clip 的源共振峰分析结果（loading/ready/failed 三态）。 */
        setClipFormantAnalysis(
            state,
            action: PayloadAction<{ clipId: string; analysis: ClipFormantAnalysisState }>,
        ) {
            state.clipFormantAnalysis[action.payload.clipId] = action.payload.analysis;
        },
        openClipFormantToolWindow(
            state,
            action: PayloadAction<{
                clipId: string;
                anchor: { x: number; y: number };
            }>,
        ) {
            const { clipId, anchor } = action.payload;
            state.clipFormantToolWindow.open = true;
            state.clipFormantToolWindow.clipId = clipId;
            if (!state.clipFormantToolWindow.hasMoved) {
                state.clipFormantToolWindow.x = Math.max(12, Math.round(anchor.x));
                state.clipFormantToolWindow.y = Math.max(12, Math.round(anchor.y));
            }
        },
        setClipFormantToolWindowPosition(
            state,
            action: PayloadAction<{
                x: number;
                y: number;
            }>,
        ) {
            state.clipFormantToolWindow.x = Math.max(0, Math.round(action.payload.x));
            state.clipFormantToolWindow.y = Math.max(0, Math.round(action.payload.y));
            state.clipFormantToolWindow.hasMoved = true;
        },
        closeClipFormantToolWindow(state) {
            state.clipFormantToolWindow.open = false;
            state.clipFormantToolWindow.clipId = null;
        },
    },
    extraReducers: (builder) => {
        registerRuntime(builder);
        registerAudio(builder);
        registerTransport(builder);
        registerHistory(builder);
        registerProject(builder);
        registerTimelineEdits(builder);
        registerClipState(builder);
        registerTrack(builder);
        registerMatchers(builder);
    },
});

export const {
    setParamBlockFollowPitch,
    beginInteraction,
    endInteraction,
    beginGesture,
    endGesture,
    abortGesture,
    setTrackName,
    setTrackMeters,
    clearTrackMeters,
    setHistoryState,
    checkpointHistory,
    markProjectEdited,
    applyTimelinePayload,
    applyMidiEditPayload,
    applyMidiCreatePayload,
    setToolMode,
    setSelectToolMode,
    setEditParam,
    setBpm,
    setBeats,
    setGrid,
    setPrimaryTimeUnit,
    setSecondaryTimeUnit,
    setRulerLabelSpacingPx,
    setPlayheadTimePlacement,
    setShowPlayheadTimeInTrackHeader,
    setParamEditorSyncTimeline,
    toggleAutoCrossfade,
    toggleShowAllTakes,
    toggleSyncEditsAcrossTakes,
    toggleSplitTransition,
    setSplitTransitionMode,
    setSplitTransitionDurationUnit,
    setSplitTransitionDurationSec,
    setSplitTransitionDurationPercent,
    setSplitTransitionCurve,
    setSplitTransitionOverlapCrossfade,
    toggleSnap,
    setTimelineSnapSettings,
    setMidiEditorSettings,
    setMidiEditorBinding,
    hydrateMidiTakeNotes,
    syncTakeMidiNotes,
    setTempoMap,
    setTempoMapVisible,
    toggleTempoMapVisible,
    togglePitchSnap,
    setPitchSnapUnit,
    setPitchSnapScale,
    togglePlayheadZoom,
    toggleAutoScroll,
    setAutoScrollMode,
    toggleIgnoreGrouping,
    toggleRippleEnabled,
    setRippleScope,
    toggleAlwaysShowParamBlocks,
    setAlwaysShowParamBlocks,
    toggleParamEditorSeekPlayhead,
    toggleParamEditorTimelineClickSelectTrack,
    toggleClipboardPreview,
    toggleParamValuePopup,
    toggleClipPitchOverlay,
    toggleReaperAutoTakePitchWrite,
    toggleParamAxisUnit,
    toggleParamAxisDirection,
    cycleDragDirection,
    setDragDirection,
    setEdgeSmoothnessPercent,
    setPlayheadSec,
    setPlaybackRenderingState,
    setPendingPlayheadReveal,
    setAudioPath,
    setProjectNotesMarkdown,
    closeVocalShifterSkippedFilesDialog,
    closeReaperSkippedFilesDialog,
    closeSaveVersionConflictDialog,
    setPitchSnapToleranceCents,
    setScaleHighlightMode,
    upsertCustomScalePreset,
    removeCustomScalePreset,
    upsertVibratoPreset,
    removeVibratoPreset,
    reorderVibratoPreset,
    reorderBuiltinVibratoPreset,
    setActiveVibratoPreset,
    cycleActiveVibratoPreset,
    setVibratoBaseline,
    toggleVibratoPresetEnabled,
    toggleLockParamLines,
    setMetronomeConfig,
    setSilencePreview,
    setSilenceDetectOptions,
    setSearchSettings,
    recordCommandPaletteRecent,
    setFileBrowserView,
    setFolderImportOptions,
    setFileBrowserFavorites,
    setSearchSettingsDialogOpen,
    toggleQuickSearchAutoNormalize,
    setSaveUndoHistoryByDefault,
    setDefaultStretchAlgorithm,
    setDefaultHifiganMelStretch,
    setOrtEp,
    setVslibAvailable,
    setOrtDeviceKey,
    toggleAutoBackgroundRender,
    setRenderCacheSettings,
    setChannelImportPolicy,
    setPenInputSettings,
    setVisibleReferenceRootTrackIds,
    toggleVisibleReferenceRootTrackId,
    setSelectedClip,
    setSelectedClipPreservingTrack,
    setClipSelection,
    setMultiSelectedClipIds,
    setMultiSelectedClipIdsFromAction,
    setParamSelectionActive,
    setClipboardOperationFailed,
    moveClipStart,
    moveClipsStartBulk,
    moveClipTrack,
    setClipLength,
    setClipSnapOffset,
    setClipPlaybackRate,
    setClipSourceRange,
    setClipFades,
    setClipAutoFades,
    setClipGain,
    setClipMuted,
    setClipsGroupId,
    optimisticUpdateClipColor,
    rollbackClipColor,
    setTrackVolume,
    setClipPitchData,
    applyClipSyllableAnalysis,
    setClipFormantStatus,
    setClipFormantAnalysis,
    openClipFormantToolWindow,
    setClipFormantToolWindowPosition,
    closeClipFormantToolWindow,
    bumpParamsEpoch,
    importPendingAdded,
    importReady,
    importStalled,
} = sessionSlice.actions;

export default sessionSlice.reducer;
