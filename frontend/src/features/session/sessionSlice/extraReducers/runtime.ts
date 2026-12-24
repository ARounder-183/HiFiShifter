import type { TimelineState } from "../../../../types/api";
import type {
    PitchSnapUnit,
    TimelineSnapSettings,
    TimeUnit,
    TimeUnitChoice,
    SilenceDetectSettings,
    ToolMode,
} from "../../sessionTypes";
import { TOOL_MODES, normalizeSplitTransitionCurve } from "../../sessionTypes";
import { normalizeSearchSettings } from "../../../search/searchSettings";
import { normalizeCommandPaletteRecent } from "../../../commandPalette/commandRecent";
import { isPlayheadTimePlacement, resolvePlayheadTimePlacement } from "../../playheadTimePlacement";
import {
    migrateLegacyMediaOnly,
    normalizeFileBrowserViewOptions,
} from "../../../fileBrowser/fileBrowserViewOptions";
import { normalizeFolderImportOptions } from "../../../fileBrowser/folderImportOptions";
import {
    clearRenderCacheRemote,
    clearWaveformCacheRemote,
    loadUiSettings,
    refreshRuntime,
} from "../../thunks/runtimeThunks";
import {
    DEFAULT_CHANNEL_IMPORT_POLICY,
    DEFAULT_PEN_INPUT_SETTINGS,
    DEFAULT_RENDER_CACHE_SETTINGS,
} from "../../../../services/api/settings";
import { normalizeAutoScrollMode } from "../../../../utils/autoFollowScroll";
import { readMidiEditorSettings } from "../../../midiEditor/settings";
import { hydrateRippleState } from "../../rippleMode";
import { isDragDirectionForTool } from "../../dragDirection";
import { SCALE_KEYS } from "../../../../utils/musicalScales";
import { normalizeParamAxisUnits } from "../../../../components/layout/pianoRoll/paramAxisUnits";
import { normalizePanAxisDirections } from "../../../../components/layout/pianoRoll/paramPan";
import type { CustomScalePreset } from "../../../../utils/customScales";
import { sanitizeCustomScalePreset } from "../../../../utils/customScales";
import {
    MAX_VIBRATO_PRESETS,
    isBuiltinVibratoPresetId,
    sanitizeVibratoPreset,
    BASELINE_MODES,
} from "../../../vibrato/vibratoPresets";
import type { BaselineMode, VibratoPreset } from "../../../vibrato/vibratoTypes";
import { applyTimelineState } from "../helpersTimeline";
import { clamp } from "../helpersCore";
import {
    VALID_TIME_UNITS,
    readLegacyMediaOnly,
    normalizeTimelineSnapSettings,
    createDefaultTimelineSnapSettings,
    applyToolMode,
    normalizeSelectToolMode,
} from "../settings";
import { setPending, setRejected } from "./shared";
import type { ActionReducerMapBuilder } from "@reduxjs/toolkit";
import type { SessionState, StretchAlgorithmOption } from "../types";

export function registerRuntime(builder: ActionReducerMapBuilder<SessionState>) {
    builder
        .addCase(refreshRuntime.pending, (state) => setPending(state, "Refreshing runtime..."))
        .addCase(refreshRuntime.fulfilled, (state, action) => {
            state.busy = false;
            if ((action.payload as { ok?: boolean }).ok) {
                const payload = action.payload as {
                    device: string;
                    model_loaded: boolean;
                    audio_loaded: boolean;
                    has_synthesized: boolean;
                    is_playing?: boolean;
                    playback_target?: string | null;
                    timeline?: TimelineState;
                    gpu_backend?: string;
                };
                const nextIsPlaying = payload.is_playing ?? false;
                if (nextIsPlaying !== state.runtime.isPlaying) {
                    // 播放状态被权威刷新翻转时推进传输纪元，使在途播放轮询
                    // 的迟到响应（采样于翻转前的另一侧）被丢弃。
                    state._transportEpoch = (Number(state._transportEpoch) || 0) + 1;
                }
                state.runtime = {
                    device: payload.device,
                    modelLoaded: payload.model_loaded,
                    audioLoaded: payload.audio_loaded,
                    hasSynthesized: payload.has_synthesized,
                    isPlaying: nextIsPlaying,
                    playbackWaitingForRender: false,
                    playbackTarget: payload.playback_target ?? null,
                    playbackPositionSec: state.runtime.playbackPositionSec,
                    positionAdvancing: state.runtime.positionAdvancing,
                    // 【这两项必须跟着走】整份替换 `runtime` 时漏掉它们会让"读数有多旧"
                    // 与乱序判据一起归零：前者会让停播后的光标重新按 1x 外推，后者会
                    // 让已经丢过的旧读数重新被采纳。
                    positionAgeMs: state.runtime.positionAgeMs,
                    transportSource: state.runtime.transportSource,
                    lastTransportSeq: state.runtime.lastTransportSeq,
                    playbackDurationSec: state.runtime.playbackDurationSec,
                    // 整份替换这个子对象时必须显式带上它，否则"宿主受控"这条读数
                    // 会被一次设备刷新静默清成 false（轮询节奏随之退回 400 ms）。
                    hostAuthoritative: state.runtime.hostAuthoritative,
                    gpuBackend: payload.gpu_backend ?? "",
                };
                if (payload.timeline) {
                    applyTimelineState(state, payload.timeline, { force: true });
                }
                state.status = "Runtime updated";
            } else {
                state.status = "Runtime update failed";
            }
            state.lastResult = action.payload;
        })
        .addCase(refreshRuntime.rejected, setRejected)

        .addCase(clearWaveformCacheRemote.pending, (state) =>
            setPending(state, "Clearing waveform cache..."),
        )
        .addCase(clearWaveformCacheRemote.fulfilled, (state, action) => {
            state.busy = false;
            const payload = action.payload as {
                ok?: boolean;
                removed_files?: number;
                removed_bytes?: number;
                dir?: string;
            };
            if (payload.ok) {
                const n = Number(payload.removed_files ?? 0) || 0;
                state.status = `Waveform cache cleared (${n} files)`;
            } else {
                state.status = "Clear waveform cache failed";
            }
        })
        .addCase(clearWaveformCacheRemote.rejected, setRejected)

        .addCase(clearRenderCacheRemote.pending, (state) =>
            setPending(state, "Clearing render cache..."),
        )
        .addCase(clearRenderCacheRemote.fulfilled, (state, action) => {
            state.busy = false;
            const payload = action.payload as {
                ok?: boolean;
                removedFiles?: number;
                error?: string;
            };
            if (payload.ok) {
                const n = Number(payload.removedFiles ?? 0) || 0;
                state.status = `Render cache cleared (${n} entries)`;
            } else {
                state.status = "Clear render cache failed";
            }
        })
        .addCase(clearRenderCacheRemote.rejected, setRejected)

        .addCase(loadUiSettings.fulfilled, (state, action) => {
            const s = action.payload;
            // 配置文件是**运行时不可信输入**（旧版本后端可能不带这一项）：
            // 与相邻字段的守卫同口径 —— 缺省时保留状态里的默认值，不写 undefined。
            if (s.autoCrossfade != null) state.autoCrossfadeEnabled = Boolean(s.autoCrossfade);
            state.showAllTakes = Boolean(s.showAllTakes ?? true);
            state.syncEditsAcrossTakes = Boolean(s.syncEditsAcrossTakes ?? true);
            state.loopNewClipsEnabled = s.loopNewClips ?? true;
            state.splitTransitionEnabled = Boolean(s.splitTransitionEnabled ?? true);
            state.splitTransitionMode = s.splitTransitionMode === "fade" ? "fade" : "overlap";
            state.splitTransitionDurationUnit =
                s.splitTransitionDurationUnit === "percent" ? "percent" : "seconds";
            const splitDuration = Number(s.splitTransitionDurationSec);
            if (Number.isFinite(splitDuration)) {
                state.splitTransitionDurationSec = clamp(splitDuration, 0.001, 10);
            }
            const splitPercent = Number(s.splitTransitionDurationPercent);
            if (Number.isFinite(splitPercent)) {
                state.splitTransitionDurationPercent = clamp(splitPercent, 0.01, 100);
            }
            const splitCurve = s.splitTransitionCurve as string;
            // 旧命名曲线在加载期迁移为新版预设 id；未知值回退 "keep"
            //（保留原 Clip 曲线，不再改写）。
            state.splitTransitionCurve = normalizeSplitTransitionCurve(splitCurve);
            state.splitTransitionOverlapCrossfade =
                s.splitTransitionOverlapCrossfade === "always" ? "always" : "auto";
            const loadedSnapEnabled = s.snapEnabled ?? s.gridSnap ?? true;
            state.snapEnabled = loadedSnapEnabled;
            if (s.timelineSnap && typeof s.timelineSnap === "object") {
                state.timelineSnap = normalizeTimelineSnapSettings(
                    createDefaultTimelineSnapSettings(),
                    s.timelineSnap as Partial<TimelineSnapSettings>,
                );
                state.timelineSnap.enabled = Boolean(loadedSnapEnabled);
                state.snapEnabled = state.timelineSnap.enabled;
            }
            /*
             * MIDI 编辑器设置片：缺失 / 损坏都退回**当前**值（= 默认值），
             * 而不是写 undefined —— 与相邻字段同一条守卫。
             */
            state.midiEditor = readMidiEditorSettings((s as { midiEditor?: unknown }).midiEditor);
            if (s.tempoMapVisible != null) {
                state.tempoMapVisible = Boolean(s.tempoMapVisible);
            }
            const loadedPrimaryUnit = s.primaryTimeUnit as unknown;
            if (VALID_TIME_UNITS.has(loadedPrimaryUnit as TimeUnit)) {
                state.primaryTimeUnit = loadedPrimaryUnit as TimeUnit;
            }
            const loadedSecondaryUnit = s.secondaryTimeUnit as unknown;
            if (
                loadedSecondaryUnit === "none" ||
                VALID_TIME_UNITS.has(loadedSecondaryUnit as TimeUnit)
            ) {
                state.secondaryTimeUnit = loadedSecondaryUnit as TimeUnitChoice;
            }
            const loadedSpacing = Number(s.rulerLabelSpacingPx);
            if (Number.isFinite(loadedSpacing)) {
                state.rulerLabelSpacingPx = Math.max(40, Math.min(320, Math.round(loadedSpacing)));
            }
            // 【放置策略优先，旧布尔只作迁移来源】
            // 旧配置里只有 showPlayheadTimeInTrackHeader：true ⇒ 轨道头，false ⇒ auto。
            // 新字段合法时以它为准；非法值（手改坏的配置 / 旧后端）同样回退到迁移，
            // 而不是把读数藏起来 —— "看不见"永远不该是脏数据的默认结果。
            if (isPlayheadTimePlacement(s.playheadTimePlacement)) {
                state.playheadTimePlacement = s.playheadTimePlacement;
                state.showPlayheadTimeInTrackHeader =
                    resolvePlayheadTimePlacement(s.playheadTimePlacement) === "trackHeader";
            } else if (s.showPlayheadTimeInTrackHeader != null) {
                state.playheadTimePlacement = s.showPlayheadTimeInTrackHeader
                    ? "trackHeader"
                    : "auto";
                state.showPlayheadTimeInTrackHeader = Boolean(s.showPlayheadTimeInTrackHeader);
            }
            if (s.paramEditorSyncTimeline != null) {
                state.paramEditorSyncTimeline = Boolean(s.paramEditorSyncTimeline);
            }
            if (s.pitchSnap != null) state.pitchSnapEnabled = Boolean(s.pitchSnap);
            // Validate pitchSnapUnit
            const validUnits: PitchSnapUnit[] = ["semitone", "scale", "midi_note"];
            state.pitchSnapUnit = validUnits.includes(s.pitchSnapUnit as PitchSnapUnit)
                ? (s.pitchSnapUnit as PitchSnapUnit)
                : "semitone";
            // Validate pitchSnapScale
            state.pitchSnapScale = (SCALE_KEYS as readonly string[]).includes(
                s.pitchSnapScale ?? "C",
            )
                ? ((s.pitchSnapScale ?? "C") as typeof state.pitchSnapScale)
                : "C";
            // Load pitch snap tolerance (cents) if present in saved settings
            if (s.pitchSnapToleranceCents != null) {
                state.pitchSnapToleranceCents = clamp(
                    Number(s.pitchSnapToleranceCents) || 0,
                    0,
                    1000,
                );
            }
            if (s.paramBlockFollowPitch != null) {
                state.paramBlockFollowPitch = Boolean(s.paramBlockFollowPitch);
            }
            if (s.alwaysShowParamBlocks != null) {
                state.alwaysShowParamBlocks = Boolean(s.alwaysShowParamBlocks);
            }
            if (s.playheadZoom != null) state.playheadZoomEnabled = Boolean(s.playheadZoom);
            if (s.autoScroll != null) state.autoScrollEnabled = s.autoScroll;
            // 自动滚屏模式：旧配置没有这一项、插件形态返回脏值、mock 返回 undefined，
            // 全部回落"滚动式"（与升级前的行为逐值一致）。
            state.autoScrollMode = normalizeAutoScrollMode(s.autoScrollMode);
            if (s.paramEditorSeekPlayhead != null)
                state.paramEditorSeekPlayheadEnabled = Boolean(s.paramEditorSeekPlayhead);
            if (s.paramEditorTimelineClickSelectTrack != null) {
                state.paramEditorTimelineClickSelectTrackEnabled = Boolean(
                    s.paramEditorTimelineClickSelectTrack,
                );
            }
            if (s.showClipboardPreview != null) state.showClipboardPreview = s.showClipboardPreview;
            if (s.showParamValuePopup != null)
                state.showParamValuePopup = Boolean(s.showParamValuePopup);
            if (s.showClipPitchOverlay != null)
                state.showClipPitchOverlay = Boolean(s.showClipPitchOverlay);
            // 自动写入 Take 音高：缺省（旧配置 / mock）一律按"关"，与磁盘上的出厂默认一致。
            state.reaperAutoTakePitchWrite = Boolean(s.reaperAutoTakePitchWrite);
            // 纵轴单位映射：手改坏配置（未知参数 / 非法取值）在这里被过滤掉。
            state.paramAxisUnits = normalizeParamAxisUnits(s.paramAxisUnits);
            state.paramAxisDirections = normalizePanAxisDirections(s.paramAxisDirections);
            if (s.scaleHighlightMode != null)
                state.scaleHighlightMode = s.scaleHighlightMode === "always" ? "always" : "off";
            if (s.ignoreGrouping != null) state.ignoreGrouping = Boolean(s.ignoreGrouping);
            // 波纹编辑：开关与方向是两根轴，而旧配置里只有一个三值字符串
            // （off / track / all）—— 由 hydrateRippleState 统一折算。它同时守住
            // 插件形态与 mock 返回的脏值：认不出旧编码就会把老用户的"开着"读成"关着"。
            const ripple = hydrateRippleState(s);
            state.rippleEnabled = ripple.enabled;
            state.rippleScope = ripple.scope;
            if (s.lockParamLines != null) state.lockParamLinesEnabled = Boolean(s.lockParamLines);
            if (s.metronomeEnabled != null) state.metronomeEnabled = Boolean(s.metronomeEnabled);
            if (s.metronomeGain != null) {
                const gain = Number(s.metronomeGain);
                if (Number.isFinite(gain)) state.metronomeGain = Math.min(1, Math.max(0, gain));
            }
            if (s.metronomeMode != null) {
                state.metronomeMode =
                    s.metronomeMode === "beat" || s.metronomeMode === "bar"
                        ? s.metronomeMode
                        : "grid";
            }
            if (s.metronomeAccent != null) state.metronomeAccent = Boolean(s.metronomeAccent);
            if (s.metronomeSound != null) {
                state.metronomeSound =
                    s.metronomeSound === "woodblock" || s.metronomeSound === "beep"
                        ? s.metronomeSound
                        : "click";
            }
            if (s.silenceDetectOptions != null) {
                const o = s.silenceDetectOptions as Partial<SilenceDetectSettings>;
                const method = o.method === "peak" || o.method === "note_blocks" ? o.method : "rms";
                state.silenceDetectOptions = { ...state.silenceDetectOptions, ...o, method };
            }
            if (s.search != null) state.searchSettings = normalizeSearchSettings(s.search);
            if (s.commandPaletteRecent != null) {
                state.commandPaletteRecent = normalizeCommandPaletteRecent(s.commandPaletteRecent);
            } else {
                // 旧版把命令带最近使用放在 midiEditor.paletteRecent；升级时一次性搬到
                // 应用级字段，不为旧名字另留一条运行期读写路径。
                const legacy = (s.midiEditor as unknown as { paletteRecent?: unknown } | undefined)
                    ?.paletteRecent;
                if (Array.isArray(legacy)) {
                    state.commandPaletteRecent = normalizeCommandPaletteRecent(
                        legacy
                            .filter((id): id is string => typeof id === "string" && id.length > 0)
                            .map((id) => "midi." + id),
                    );
                }
            }
            /*
             * 视图选项：先补一次旧 localStorage 的迁移，再归一化。
             *
             * 迁移只在配置里**没有** `mediaOnly` 时生效（见
             * `migrateLegacyMediaOnly`）—— 否则用户改过新设置后，旧键还在，
             * 下次启动又被打回旧值。
             */
            state.fileBrowserView = normalizeFileBrowserViewOptions(
                migrateLegacyMediaOnly(s.fileBrowser, readLegacyMediaOnly()),
            );
            state.folderImportOptions = normalizeFolderImportOptions(s.folderImport);
            if (Array.isArray(s.fileBrowserFavorites)) {
                state.fileBrowserFavorites = s.fileBrowserFavorites
                    .filter((path: unknown): path is string => typeof path === "string")
                    .map((path: string) => path.trim())
                    .filter((path: string) => path.length > 0);
            }
            if (s.quickSearchAutoNormalize != null)
                state.quickSearchAutoNormalizeEnabled = Boolean(s.quickSearchAutoNormalize);
            if (s.saveUndoHistoryByDefault != null)
                state.saveUndoHistoryByDefault = Boolean(s.saveUndoHistoryByDefault);
            if (Array.isArray(s.visibleReferenceRootTrackIds)) {
                state.visibleReferenceRootTrackIds = s.visibleReferenceRootTrackIds
                    .filter((id: unknown): id is string => typeof id === "string")
                    .map((id: string) => id.trim())
                    .filter((id: string) => id.length > 0);
            }
            const defaultStretchAlgorithm = s.defaultStretchAlgorithm;
            if (
                defaultStretchAlgorithm != null &&
                ["linear", "signalsmith", "soundtouch"].includes(defaultStretchAlgorithm)
            ) {
                state.defaultStretchAlgorithm = defaultStretchAlgorithm as StretchAlgorithmOption;
            }
            if (s.defaultHifiganMelStretch != null) {
                state.defaultHifiganMelStretch = Boolean(s.defaultHifiganMelStretch);
            }
            if (s.ortEp != null) {
                const normalized = String(s.ortEp).toLowerCase();
                state.ortEp = ["auto", "cpu", "gpu"].includes(normalized) ? normalized : "auto";
            }
            if (s.ortDeviceKey !== undefined) {
                const val = s.ortDeviceKey;
                state.ortDeviceKey = val == null ? null : String(val);
            }
            if (s.autoBackgroundRender != null) {
                state.autoBackgroundRender = Boolean(s.autoBackgroundRender);
            }
            if (s.renderCache) {
                state.renderCache = {
                    ...DEFAULT_RENDER_CACHE_SETTINGS,
                    ...s.renderCache,
                };
            }
            if (s.channelImportPolicy) {
                state.channelImportPolicy = {
                    ...DEFAULT_CHANNEL_IMPORT_POLICY,
                    ...s.channelImportPolicy,
                };
            }
            if (s.penInput) {
                state.penInput = {
                    ...DEFAULT_PEN_INPUT_SETTINGS,
                    ...s.penInput,
                };
            }
            // 拖动方向：三份字段共用同一份模式表（`isDragDirectionForTool`），
            // 不再各写一遍白名单字面量。
            const selectDir = s.selectDragDirection;
            if (isDragDirectionForTool("select", selectDir)) {
                state.selectDragDirection = selectDir;
            }
            const drawDir = s.drawDragDirection;
            if (isDragDirectionForTool("draw", drawDir)) {
                state.drawDragDirection = drawDir;
            }
            const lineVibratoDir = s.lineVibratoDragDirection;
            if (isDragDirectionForTool("vibrato", lineVibratoDir)) {
                state.lineVibratoDragDirection = lineVibratoDir;
            }
            const smoothness = s.smoothnessPercent ?? s.edgeSmoothnessPercent;
            if (smoothness != null) {
                state.edgeSmoothnessPercent = clamp(Number(smoothness) || 0, 0, 100);
            }
            if (Array.isArray(s.customScalePresets)) {
                state.customScalePresets = s.customScalePresets.map((preset: unknown) =>
                    sanitizeCustomScalePreset(preset as Partial<CustomScalePreset>),
                );
            }
            // 逐项规整：手改过的配置不能让内核拿到越界或缺失的字段。
            if (Array.isArray(s.vibratoPresets)) {
                state.vibratoPresets = s.vibratoPresets
                    .map((preset: unknown) => sanitizeVibratoPreset(preset as VibratoPreset))
                    .filter((preset) => !isBuiltinVibratoPresetId(preset.id))
                    .slice(0, MAX_VIBRATO_PRESETS);
            }
            if (typeof s.activeVibratoPresetId === "string" && s.activeVibratoPresetId) {
                state.activeVibratoPresetId = s.activeVibratoPresetId;
            }
            // 摆放方式：只认已知取值（手改配置里的野值一律忽略，回落默认）。
            if (
                typeof s.vibratoBaseline === "string" &&
                (BASELINE_MODES as readonly string[]).includes(s.vibratoBaseline)
            ) {
                state.vibratoBaseline = s.vibratoBaseline as BaselineMode;
            }
            // 停用名单：只收字符串，去重；未知 id 留着无害（过滤时按 id 比对）。
            if (Array.isArray(s.disabledVibratoPresetIds)) {
                state.disabledVibratoPresetIds = [
                    ...new Set(
                        s.disabledVibratoPresetIds.filter(
                            (id: unknown): id is string => typeof id === "string" && id.length > 0,
                        ),
                    ),
                ];
            }
            // 系统预设的自定义顺序：同样只收字符串；缺项 / 无效项由
            // `effectiveBuiltinPresetOrder` 兜底，这里不必校验成员合法性。
            if (Array.isArray(s.builtinVibratoPresetOrder)) {
                state.builtinVibratoPresetOrder = s.builtinVibratoPresetOrder.filter(
                    (id: unknown): id is string => typeof id === "string" && id.length > 0,
                );
            }
            // 上次使用的选择族子模式：非法 / 缺项一律 range。
            // 只恢复**工具身份**：块图层是否可见由 isParamBlockLayerVisible 派生，
            // 水合不再代写任何设置 —— 旧实现在这里把图层强制打开，于是「上次是
            // 块模式」会永久留下一个用户没开过的图层开关。
            state.selectToolMode = normalizeSelectToolMode(s.paramEditorSelectionMode);
            // 上次使用的工具族：只认四个合法成员（旧配置里的 `"block"` 是未知值，
            // 回落出厂默认的绘制工具）。放在最后：`applyToolMode` 还会同步
            // `drawToolMode`。
            if (
                typeof s.paramEditorTool === "string" &&
                (TOOL_MODES as readonly string[]).includes(s.paramEditorTool)
            ) {
                applyToolMode(state, s.paramEditorTool as ToolMode);
            }
        });
}
