import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useAppDispatch, useAppSelector, useAppStore } from "../../../../app/hooks";
import { emitWindowEvent } from "../../../../features/dock/windowEventBridge";
import type { RootState } from "../../../../app/store";
import { useI18n } from "../../../../i18n/I18nProvider";
import {
    setEditParam,
    setEdgeSmoothnessPercent,
    setTrackStateRemote,
    cycleDragDirection,
    persistUiSettings,
    applyClipSyllableAnalysis,
    markProjectEdited,
    toggleAlwaysShowParamBlocks as toggleAlwaysShowParamBlocksAction,
    isParamBlockLayerVisible,
    setParamSelectionActive,
} from "../../../../features/session/sessionSlice";
import {
    resolveDragDirection,
    resolveDragDirectionTool,
} from "../../../../features/session/dragDirection";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import { resolvePitchBridgeScopes } from "../../../../features/hostPitchBridge/scope";
import {
    buildPitchAlgoOptions,
    resolveEffectivePitchAlgo,
} from "../../../../features/tracks/pitchAlgoOptions";
import { useAppTheme } from "../../../../theme/AppThemeProvider";
import { timelineApi } from "../../../../services/api";
import { clipWaveformGain } from "../../timeline/clipGain";
import { getWaveformColors } from "../../../../theme/waveformColors";
import { isScaleKey } from "../../../../utils/musicalScales";
import {
    firstBinding,
    isModifierActive,
    isNoneBinding,
} from "../../../../features/keybindings/keybindingsSlice";
import {
    SEPARATION_PARAM_ID,
    firstGatedParamId,
    isSeparationEnabled,
} from "../../../../features/pitch/separationGate";
import { useNonPassiveWheel } from "../../../../utils/useNonPassiveWheel";
import { wheelPolicyAllows } from "../../../../utils/wheelPolicy";
import type { ScaleLike } from "../../../../utils/musicalScales";
import { clamp } from "../../timeline";
import { effectiveScaleAtSec } from "../../../../utils/tempoMap";
import { resolveTimelineScrollRange } from "../../timeline/runtime/timelineScrollRange";
import { TOOLBAR_MAX_TIER } from "../../shared/toolbarOverflow";
import { useToolbarOverflowTier } from "../../shared/useToolbarOverflowTier";
import { selectionBoundingSpan, type ParamSelection } from "../paramSelection";
import {
    expandParamBlockSelection,
    paramBlockIdsInSelection,
    paramBlockLogicalFrameRanges,
    paramBlockRestoreRanges,
    selectAllParamBlockRanges,
} from "../paramBlockSelection";
import type { ParamBlockSelectionAnchor } from "../paramBlockSelectionGesture";
import type { ParamBlockCommandContext } from "../paramBlockCommandMenu";
import { isBlockSelectionActive, isRangeToolActive } from "../../../../features/session/toolMode";
import type { PitchMidiExportDraft } from "../../pitchMidiExport/pitchMidiExportDraft";
import { usePianoRollData } from "../usePianoRollData";
import { useParamBlockDragHandoff } from "../useParamBlockDragHandoff";
import { HISTORY_JUMP_EVENT } from "../../../../features/session/historyJump";
import { createSyllableAnalysisQueue } from "../syllableAnalysisQueue";
import { useParamBlockPersistence } from "../useParamBlockPersistence";
import { useParamBlockState } from "../useParamBlockState";
import { useLatestRef, useLatestRefValue } from "../useLatestRef";
import { useParamBlockEditOps } from "./useParamBlockEditOps";
import { useParamBlockPointerDown } from "./useParamBlockPointerDown";
import { composeParamBlockView } from "../paramBlockComposition";
import {
    analysisWindowStatus,
    projectionForClip,
    audibleSourceWindow,
} from "../paramBlockProjection";
import { frontendLog } from "../../../../services/frontendLog";
import {
    paramBlockStaleAnalysisCandidates,
    shouldRetrySyllableAnalysis,
} from "../paramBlockAnalysisCandidate";
import { reportParamBlockDiagnostic } from "../paramBlockDiagnostics";
import { publishParamBlockWriteFailure } from "../paramBlockFeedback";
import { paramBlockStructureToken } from "../paramBlockStructureToken";
import { reportParamBlockWriteFailure } from "./paramBlockFailureReporting";
import type { ParamBlockWritePreparation } from "../paramBlockWritePlan";
import { toParamBlockSourceClip } from "../paramBlockProjection";
import { logicalBlockId, type ParamBlockView } from "../paramBlockTypes";
import { resolveParamBlockGeometryClips } from "../paramBlockGeometryFreeze";
import { fetchFullResCurve } from "../selectionEditData";
import { useParamBlockTransitionPersistence } from "./useParamBlockTransitionPersistence";
import { normalizeCssColor } from "../colors";
import { parseRgbaColor } from "../../timeline/runtime/timelineClipGlRenderer";
import {
    EMPTY_PARAM_BLOCK_STATE,
    canGroupParamBlocks,
    clearParamBlockValues,
    hitTestParamBlocks,
    materializeParamBlocks,
    logicalBlockKey,
    shouldUseParamBlockDragSnapshotForRender,
    splitParamBlock,
    setParamBlockTransition,
    sortParamBlocksByTime,
    type ParamBlock,
    type ParamBlockState,
} from "../paramBlocks";
import { resolveParamBlockFrameView, resolveParamBlockPanelValues } from "../paramBlockFrame";
import { hitTestParamBlockSeam } from "../paramBlockSeam";
import type { ParamBlockSeamA11yItem } from "../a11y/ParamBlockSeamA11y";
import {
    buildParamBlockRenderSpec,
    type ParamBlockRenderBlock,
    type ParamBlockSpecColors,
} from "../paramBlockRenderSpec";
import {
    adoptParamBlockVisualStructureAfterEdits,
    isParamBlockVisualEpochCurrent,
    sameParamBlockEpochLayout,
    type ParamBlockEpoch,
    type ParamBlockVisualTransaction,
    type ParamBlockVisualTransactionKind,
} from "../paramBlockVisualTransaction";
import {
    isParamBlockPreviewGeometrySettled,
    PARAM_BLOCK_PREVIEW_RELEASE_TIMEOUT_MS,
    resolveParamBlockRelease,
    shouldReleaseParamBlockPreview,
} from "../paramBlockPreviewRelease";
import {
    beginParamBlockDrag,
    type ParamBlockDragStart,
    type ParamBlockDragSnapshot,
    type ParamBlockDragCommit,
    type ParamBlockDragActivity,
} from "../paramBlockDrag";
import { publishBlockAnalysisProgress } from "../blockAnalysisProgress";
import { normalizePitchToNearestSemitone } from "../paramBlockPitch";
import { isDynParam } from "../paramRanges";
import { clearParamBlockSnapHighlight, resolveParamBlockPitchSnapDelta } from "../paramBlockSnap";
import { publishParamBlockFeedback } from "../paramBlockFeedback";
import { makeLoudnessAmplitudeMap } from "../PianoRollWaveformSurface";
import { resolveParamAxisUnit, supportsParamAxisUnit } from "../paramAxisUnits";
import { isPanParam, resolvePanAxisDirection, type PanAxisDirections } from "../paramPan";
import { supportsParamFlip } from "../paramFlip";
import { useLoudnessCurves, type LoudnessSnapshot } from "../useLoudnessCurves";
import { createLiveOverrideReader, type LiveOverrideReader } from "../liveLoudnessOverride";
import { paramWindowScope } from "../paramWindowKey";
import { projectLiveEdit } from "../strokeBuffer";
import { pianoRollViewportBus } from "../pianoRollViewportBus";
import { pianoRollGestureViewportBus } from "../pianoRollGestureViewportBus";
import { createLoudnessGeometryWarp, type LoudnessGeometryWarp } from "../loudnessGeometryWarp";
import { isWarpSettled, isWarpWindowOpen, shouldRebaseWarpBasis } from "../loudnessWarpSettle";
import {
    createTimelineAxis,
    playheadLineLeftPx,
    viewportPxToSec,
} from "../../renderKernel/timelineAxis.js";
import { usePianoRollInteractions } from "../usePianoRollInteractions";
import { resolveMenuMaxHeight } from "../../menuPlacement";
import {
    enabledVibratoPresets,
    resolveActiveVibratoPreset,
    resolveVibratoPresets,
    findVibratoPreset,
    systemVibratoPreset,
} from "../../../../features/vibrato/vibratoPresetList";
import { STRAIGHT_VIBRATO_PRESET_ID } from "../../../../features/vibrato/systemPresets";
import { vibratoPresetLabel } from "../../vibrato/vibratoDialogLogic";
import {
    buildChildPitchOffsetCentsParam,
    buildChildPitchOffsetDegreesParam,
    buildChildFormantOffsetCentsParam,
    isChildPitchOffsetCentsParam,
    isChildPitchOffsetDegreesParam,
    isChildFormantOffsetCentsParam,
    isChildPitchOffsetParam,
} from "../childPitchOffsetParams";
import { readDevicePixelRatio } from "../../../../utils/devicePixelLine";
import {
    subscribeDevicePixelRatio,
    useDevicePixelRatio,
} from "../../../../hooks/useDevicePixelRatio";
import { toggleSecondaryParamVisibility } from "../secondaryOverlaySelection";
import type { ParamName, ParamViewSegment, ValueViewport } from "../types";
import {
    selectKeybinding,
    selectKeybindings,
    selectMergedKeybindings,
} from "../../../../features/keybindings/keybindingsSlice";
import {
    clearPianoRollLoading,
    selectClipGeometryPreview,
    selectClipGeometryPreviewClips,
    setPianoRollLoading,
    setPianoRollSelection,
} from "../../../../features/session/interactionSlice";
import type { ClipGeometrySnapshot } from "../../../../features/session/clipGeometryTypes";
import { parseCustomScaleToken } from "../../../../utils/scaleSelection";
import { type PianoRollKernelHost } from "../kernel/host/pianoRollKernelHost";
import type { EdgeScrollDriver } from "../kernel/edgeScrollDriver";
import type {
    MutablePianoRollKernelData,
    PianoRollGridSpec,
    PianoRollParamBlockSpec,
} from "../kernel/host/pianoRollKernelData";
import { resolvePanelRenderViewport } from "../kernel/viewportSource";
import { usePianoRollParamGates } from "./usePianoRollParamGates";
import { usePianoRollScrollerWiring } from "./usePianoRollScrollerWiring";
import { usePianoRollSelectionActions } from "./usePianoRollSelectionActions";
import { useTimelineDisplayControls } from "./useTimelineDisplayControls";
import { buildToolIcons } from "./toolIcons";
import { handleParamBlockHover } from "./paramBlockHover";
import { useParamBlockEditOpChannel } from "./useParamBlockEditOpChannel";
import { useParamBlockRenderSpec, type ParamBlockResizePreview } from "./useParamBlockRenderSpec";
import { useParamValuePreviewPublisher } from "./useParamValuePreviewPublisher";
import {
    isParamBlockMenuOp,
    runParamBlockMenuOp,
    type ParamBlockMenuOp,
    type ParamBlockOpHandlers,
} from "./paramBlockEditOps";
import { usePianoRollEditCommands } from "./usePianoRollEditCommands";
import { usePianoRollEditSession } from "./usePianoRollEditSession";
import { usePianoRollFrameAssembly } from "./usePianoRollFrameAssembly";
import { useClipPitchHydration } from "./useClipPitchHydration";
import { usePianoRollScrollKernel } from "./usePianoRollScrollKernel";
import { useMidiImport } from "./useMidiImport";
import {
    pitchDeltaToDegreeSteps,
    buildGridSpec as buildGridSpecImpl,
    yToViewportT as yToViewportTImpl,
    clampViewport as clampViewportImpl,
    getParamValueBoundsForScrollbar as getParamValueBoundsForScrollbarImpl,
    getCurrentViewportForScrollbar as getCurrentViewportForScrollbarImpl,
    syncVerticalScrollbarForViewport as syncVerticalScrollbarForViewportImpl,
} from "./sceneBuilders";
import { usePianoRollViewport } from "./usePianoRollViewport";
import { usePianoRollProjection } from "./usePianoRollProjection";
import { useParamValueFormatter } from "./useParamValueFormatter";
import { useProcessorParams } from "./useProcessorParams";
import { EMPTY_BLOCK_ID_SET, pianoRollSessionEqual } from "./panelSessionSubscription";

/**
 * "没有块"的**同一份**空数组。
 *
 * 【为什么不能每次 `[]`】面板块会进若干 `useMemo` / `useLayoutEffect` 的依赖。
 * 每次给一个新数组，等于每次都说"块变了" —— 块层关闭时那条链会永久自激。
 */
const NO_PARAM_BLOCKS: ParamBlock[] = [];

/**
 * 装配参数编辑器面板的模型。
 *
 * @param dockFormId 本窗体在停靠布局里的 id（判断是否与时间轴上下堆叠）。
 * @returns 面板视图层需要的全部状态、派生值与回调。
 */
export function usePianoRollPanelModel(dockFormId: string | undefined) {
    const dispatch = useAppDispatch();
    // 事件监听器内同步读取 session（如 selectClipParamRange 的 Clip 查找），
    // 避免闭包快照滞后。
    const store = useAppStore();
    const rafRef = useRef<number | null>(null);
    const visualPlayheadSecRef = useRef(store.getState().session.playheadSec);
    // 视觉插值播放头读取器（与绘制同源）：缩放锚点必须使用它，不能用 33Hz
    // 轮询的 store 滞后值——播放中缩放以滞后值锚定会让播放头跳变 δ·Δpx。
    const getVisualPlayheadSec = useCallback(() => visualPlayheadSecRef.current, []);
    const rulerPlayheadLineRef = useRef<HTMLDivElement | null>(null);
    /** 标尺上的捕获区间带**容器**（几何由内核按段写，见宿主里的 captureBands）。 */
    const captureBandsRef = useRef<HTMLDivElement | null>(null);
    const rulerPlayheadHeadRef = useRef<HTMLDivElement | null>(null);
    /**
     * 内核宿主的稳定引用。
     *
     * 【为什么声明在这里】`invalidate`（紧随其后）要把标脏转交宿主，
     * 因此必须在它之前声明。放在下方原来的位置会让 `invalidate` 的闭包引用一个
     * 尚未初始化的 `const`（TDZ）——首次调用即抛 ReferenceError。
     */
    const hostRef = useRef<PianoRollKernelHost | null>(null);
    const drawRef = useRef<() => void>(() => {});
    /**
     * 宿主帧消费「波形重绘标脏」的入口（见 `requestWaveformRepaintNow`）。
     *
     * 【为什么声明在这里】`invalidate` 的兜底 rAF 也要消费（无宿主时它与标脏
     * 请求共用一个 `rafRef` 槽，谁先排到都一样）；且 `usePianoRollScrollKernel`
     * 的调用点在 `requestWaveformRepaintNow` 之前，只能经稳定 ref 转交。
     */
    const consumeWaveformRepaintRef = useRef<() => boolean>(() => false);
    /**
     * 请求重绘（所有会改变画面的数据/状态变更都经此入口）。
     *
     * 【为什么要转交宿主】曲线层在 GL 上，画面由**两个**渲染循环驱动：
     * 面板自己的 rAF（Canvas2D 细节层）与内核宿主的 rAF（GL 层）。只调度前者会让
     * GL 层永远停留在旧内容上——典型症状是"曲线数据到了但屏幕上不出现，直到滚动
     * 一下才显示"。因此标脏一律交给宿主：宿主的帧提交里会回调 `onFrame`
     * → `applyScrollLayers` → `drawRef.current()`，Canvas2D 与 GL 同帧一起刷新。
     *
     * 特殊说明：`drawRef.current()` 自身不调用 `invalidate()`，所以这条链不会自激。
     * 宿主尚未创建（挂载前 / 卸载后）时退回面板自己的 rAF，避免丢失首次绘制。
     * 波形重绘（`requestWaveformRepaint`）标脏后也经本入口并入宿主同一帧，
     * 旧版独立 rAF 循环会让波形净晚曲线层一轮。
     */
    const invalidate = useCallback(() => {
        const host = hostRef.current;
        if (host != null) {
            host.invalidate();
            return;
        }
        if (rafRef.current != null) return;
        rafRef.current = requestAnimationFrame(() => {
            rafRef.current = null;
            // 无宿主时该 rAF 可能同时承担「波形标脏」的消费（两条路径共用一个槽）。
            consumeWaveformRepaintRef.current();
            drawRef.current();
            pianoRollViewportBus.invalidate();
        });
    }, []);

    /**
     * DPR 变化必须重绘主画布。
     *
     * `rasterize` 会按新 dpr 重设 backing store 与 CSS 尺寸，但**没有任何东西**
     * 会在纯 dpr 变化时触发重绘：`ResizeObserver` 观察的是 CSS 布局盒（dpr 变了
     * 尺寸也没变），而本组件的 `viewSize` 也保持不变。缺这条订阅时，换显示器或改
     * 系统缩放后主画布会一直用旧 dpr 的光栅化结果（发虚），直到某次滚动才恢复。
     * 标脏转交宿主，与 GL 层同帧刷新（见 `invalidate` 的说明）。
     */
    React.useEffect(() => subscribeDevicePixelRatio(() => invalidate()), [invalidate]);

    /**
     * 标尺播放头元素（竖线 / 倒三角）的挂载回调。
     *
     * 【为什么挂载时要请求一帧】位置只由内核在帧提交里写，而元素可能在**播放头
     * 静止**时被重建（面板重挂载 / 视图切换）：新节点没有任何 `left`，等价于
     * `left: auto` ⇒ 落在静态位置（左缘 = 工程起始处）。此时若没有任何东西弄脏帧
     * （暂停且不滚动），内核不会提交，元素就**停在工程起始处不动**。元素一出现就
     * 请求一帧，写入器随即按当前视口定位它（去重键含元素身份，见
     * `createPlayheadElementWriter`）。
     */
    const attachRulerPlayheadLine = useCallback((element: HTMLDivElement | null) => {
        rulerPlayheadLineRef.current = element;
        if (element !== null) hostRef.current?.invalidate();
    }, []);
    const attachRulerPlayheadHead = useCallback((element: HTMLDivElement | null) => {
        rulerPlayheadHeadRef.current = element;
        if (element !== null) hostRef.current?.invalidate();
    }, []);
    const { t, tf, tVars } = useI18n();
    const s = useAppSelector((state: RootState) => state.session, pianoRollSessionEqual);
    /** Block selection is a select-family submode, not a third ToolMode. */
    const paramBlockToolActive = isBlockSelectionActive(s.toolMode, s.selectToolMode);
    /** 选择族 range 子模式；四点编辑 / 选区光标 / 边缘拉伸只属于它（见 isRangeToolActive）。 */
    const rangeToolActive = isRangeToolActive(s.toolMode, s.selectToolMode);

    // 工程会话切换：强制视口总线按当前工程内容重绘一次（跨工程投影保留契约
    // 的强制点，见 utils/timelineViewportBus.invalidate 的说明）。
    const projectSessionPath = s.project.path;
    React.useEffect(() => {
        pianoRollViewportBus.invalidate();
    }, [projectSessionPath]);
    const effectiveProjectScale = useMemo<ScaleLike>(
        () =>
            s.project.useCustomScale && s.project.customScale
                ? s.project.customScale.notes
                : s.project.baseScale,
        [s.project.baseScale, s.project.customScale, s.project.useCustomScale],
    );
    /**
     * 某秒位置生效的“工程音阶”（受 Tempo Map 音阶变化点影响）。
     * 无 Tempo Map 音阶覆盖时即为工程音阶。
     */
    const projectScaleAtSec = useCallback(
        (sec: number): ScaleLike | undefined =>
            effectiveScaleAtSec(s.tempoMap, sec, effectiveProjectScale),
        [s.tempoMap, effectiveProjectScale],
    );
    /**
     * 将音阶 token 解析为 ScaleLike。
     * `__project__` 在提供 `atSec` 时按该时刻的 Tempo Map 生效音阶解析，
     * 否则使用工程音阶（用于全局场景）。
     */
    const resolveScaleFromToken = useCallback(
        (scaleToken: string, atSec?: number): ScaleLike => {
            if (scaleToken === "__project__") {
                return atSec != null ? (projectScaleAtSec(atSec) ?? "C") : effectiveProjectScale;
            }

            const customScaleId = parseCustomScaleToken(scaleToken);
            if (customScaleId) {
                const preset = s.customScalePresets.find((item) => item.id === customScaleId);
                if (preset) {
                    return preset.notes;
                }
            }

            return isScaleKey(scaleToken) ? scaleToken : "C";
        },
        [effectiveProjectScale, projectScaleAtSec, s.customScalePresets],
    );
    const editParam = s.editParam as ParamName;
    /**
     * `editParam` 的 ref 镜像。
     *
     * 【为什么需要】宿主在**挂载时创建一次**（长生命周期），其回调（`onFrame` /
     * `onScrollTopFrame`）里无法直接读到最新的 `editParam`——闭包捕获的是挂载时的
     * 值，切换参数后回调仍按旧参数换算视口，会出现"切了参数但竖向位置按上一个参数
     * 映射"的错位。ref 每次渲染刷新，回调现读即最新。
     */
    const editParamRef = useLatestRef(editParam);
    // pitchSnapOpen 已在顶部工具栏 JSX 内声明和使用，无需重复声明
    // pianoRoll.copy/cut/paste 的复制/剪切/粘贴已由全局路由统一派发到
    // handleEditOp，本地不再需要键位匹配（见 useKeybindings/focusRouting）。
    const prVerticalZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.pianoRollVerticalZoom"),
    );
    const horizontalZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.horizontalZoom"),
    );
    const scrollHorizontalKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollHorizontal"),
    );
    const scrollVerticalKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollVertical"),
    );
    const scrollbarZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollbarZoom"),
    );
    const pianoKeysVerticalScrollKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.pianoKeysVerticalScroll"),
    );
    const pianoKeysVerticalZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.pianoKeysVerticalZoom"),
    );
    const paramMorphKb = useAppSelector((state) => selectKeybinding(state, "modifier.paramMorph"));
    // 多选区修饰键（默认 ⌘/Ctrl）：按住拖动追加一段选区，按住点击取消该段
    const paramMultiSelectKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.paramMultiSelect"),
    );
    const paramRangeSelectKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.paramRangeSelect"),
    );
    const paramFineAdjustKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.paramFineAdjust"),
    );
    // 边缘平滑度滑块的滚轮步进：React 17+ 的根容器 wheel 监听是 passive，
    // JSX onWheel 里的 preventDefault 无效（伴随干预警告），必须走原生
    // 非 passive 监听（与主画布滚轮路径同模式）。
    //
    // 【修饰键必须读 `e` 本身】这里拿到的是**原生** WheelEvent（见
    // `useNonPassiveWheel` 的说明），`ctrlKey/shiftKey/altKey` 就在它自己身上。
    // 曾经写的是 `e.nativeEvent`（那是 React 合成事件的取法），原生事件没有这个
    // 属性，取到 undefined 之后 `isModifierActive` 读 `ctrlKey` 直接抛异常 ——
    // 处理器在第一行就炸，后面的 dispatch 从未执行，表现为**滚轮完全无效**。
    const attachEdgeSmoothnessWheel = useNonPassiveWheel<HTMLInputElement>((e) => {
        if (!wheelPolicyAllows(e.currentTarget as Element, "auto")) return;
        e.preventDefault();
        const fine = isModifierActive(paramFineAdjustKb, e);
        const step = fine ? 1 : 5;
        const dir = e.deltaY < 0 ? 1 : -1;
        const next = clamp(Math.round(s.edgeSmoothnessPercent) + dir * step, 0, 100);
        dispatch(setEdgeSmoothnessPercent(next));
        void dispatch(persistUiSettings());
    });
    // 参数选区边缘拉伸的修饰键。与时间轴 clip 边缘的 `modifier.clipStretch`
    // **分离**（两个表面各自独立改绑），只用于选择工具下的选区边缘拉伸。
    const stretchKb = useAppSelector((state) => selectKeybinding(state, "modifier.paramStretch"));
    const vibratoAmplitudeAdjustKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.vibratoAmplitudeAdjust"),
    );
    const vibratoFrequencyAdjustKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.vibratoFrequencyAdjust"),
    );
    const vibratoDragAmplitudeIncreaseKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoDragAmplitudeIncrease"),
    );
    const vibratoDragAmplitudeDecreaseKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoDragAmplitudeDecrease"),
    );
    const vibratoDragFrequencyIncreaseKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoDragFrequencyIncrease"),
    );
    const vibratoDragFrequencyDecreaseKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoDragFrequencyDecrease"),
    );
    // 拖拽颤音时切换预设（默认 `,` / `.`）。只在拖拽期间生效 —— 这两个动作的
    // `scopedContext` 是 `pianoRollVibratoDrag`，全局派发器不会执行它们。
    const vibratoPresetPrevKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoPresetPrev"),
    );
    const vibratoPresetNextKb = useAppSelector((state) =>
        selectKeybinding(state, "pianoRoll.vibratoPresetNext"),
    );
    const vibratoPresetUserList = useAppSelector((state) => state.session.vibratoPresets);
    const activeVibratoPresetId = useAppSelector((state) => state.session.activeVibratoPresetId);
    /** 「摆放方式」：添加颤音的参数（存在设置里，与预设无关）。 */
    const vibratoBaseline = useAppSelector((state) => state.session.vibratoBaseline);
    const disabledVibratoPresetIds = useAppSelector(
        (state) => state.session.disabledVibratoPresetIds,
    );
    const builtinVibratoPresetOrder = useAppSelector(
        (state) => state.session.builtinVibratoPresetOrder,
    );
    const resolvedVibratoPresets = useMemo(
        () => resolveVibratoPresets(vibratoPresetUserList, builtinVibratoPresetOrder).all,
        [vibratoPresetUserList, builtinVibratoPresetOrder],
    );
    /**
     * 可选（未被停用）的预设：工具栏下拉只列这些，拖拽中的循环切换也只在这些里绕。
     *
     * 停用名单之外的用途仍走全量 `resolvedVibratoPresets` —— HUD 要按 id 找到
     * 正在用的预设（它可能已被停用），「重置到直线」也要能找到直线预设。
     */
    const enabledVibratoPresetList = useMemo(
        () => enabledVibratoPresets(resolvedVibratoPresets, disabledVibratoPresetIds),
        [resolvedVibratoPresets, disabledVibratoPresetIds],
    );
    const activeVibratoPreset = useMemo(
        () => resolveActiveVibratoPreset(resolvedVibratoPresets, activeVibratoPresetId),
        [resolvedVibratoPresets, activeVibratoPresetId],
    );
    /**
     * 直线工具的固定起手预设。
     *
     * 从全量列表里找，**找不到就用出厂那份兜底**（`systemVibratoPreset` 自带构造）：
     * 直线工具不依赖用户是否停用了直线预设 —— 停用只影响"怎么挑预设"，不该让
     * 一个工具失去它唯一的工作方式。
     */
    const straightVibratoPreset = useMemo(
        () =>
            findVibratoPreset(resolvedVibratoPresets, STRAIGHT_VIBRATO_PRESET_ID) ??
            systemVibratoPreset("straight"),
        [resolvedVibratoPresets],
    );
    /**
     * 拖拽 HUD 的内容。`null` = 没在拖。
     *
     * 用一个本地 state 而不是 ref：HUD 要跟着切换预设 / 滚轮调参实时刷新。
     */
    const [vibratoDragHud, setVibratoDragHudState] = useState<{
        presetId: string;
        depthCents: number;
        rateHz: number;
        adjusted: boolean;
        clientX: number;
        clientY: number;
        /** 画布容器 rect 快照（随 HUD 同帧采集，与 paramValuePreview 同一口径）。 */
        rectLeft: number;
        rectTop: number;
    } | null>(null);
    /** 落地时顺手快照画布 rect：渲染期（EditorArea）不再量 getBoundingClientRect。 */
    const setVibratoDragHud = useCallback(
        (
            hud: {
                presetId: string;
                depthCents: number;
                rateHz: number;
                adjusted: boolean;
                clientX: number;
                clientY: number;
            } | null,
        ) => {
            if (!hud) {
                setVibratoDragHudState(null);
                return;
            }
            const rect = canvasRef.current?.getBoundingClientRect();
            setVibratoDragHudState({
                ...hud,
                rectLeft: rect?.left ?? 0,
                rectTop: rect?.top ?? 0,
            });
        },
        [],
    );
    /**
     * 颤音窗口是否打开。
     *
     * 参数编辑器自己持有这个状态（不走 `hifi:openEditDialog`）：那个通道是给
     * 「一次性参数对话框」用的，而颤音窗口是常驻的预设库，菜单栏的「管理预设…」
     * 与这里的右键 / 工具栏入口共用同一个对话框组件。
     */
    const [vibratoDialogOpen, setVibratoDialogOpen] = useState(false);
    /** 打开时要编辑哪一条；`null` = 按当前活动预设播种。 */
    const [vibratoInitialPresetId, setVibratoInitialPresetId] = useState<string | null>(null);
    /**
     * 这次打开是哪一面：`"apply"` = 「添加颤音」（带套用预览 / 提取 / 应用），
     * `"manage"` = 「管理预设…」（纯预设库）。
     *
     * 【为什么必须有它】窗口有两副面孔，而"从哪个入口进来的"只有宿主知道。窗口自己
     * 不该去猜"我是被打开发动机是什么"—— 于是宿主把结论（有没有选区宿主）直接告诉它：
     * `apply` 才传 `applyTarget`，`manage` 不传，窗口据此收起全部套用专属能力。
     */
    const [vibratoDialogMode, setVibratoDialogMode] = useState<"apply" | "manage">("manage");
    /**
     * 窗口的"会话号"：每次打开自增并作为组件的 `key`。
     *
     * 窗口借此**重新挂载** —— 草稿回到播种值、预览页签与两把纵轴复位、选区帧值重取。
     * 用 key 而不是 effect 内重置，是为了不在 effect 里同步 setState（那会级联渲染，
     * 也被 lint 禁止）。这一条替代了合并前"应用弹窗的会话号 + 管理器的播种闸"两套机制。
     */
    const [vibratoDialogSession, setVibratoDialogSession] = useState(0);

    /**
     * 打开颤音窗口。
     *
     * @param mode 哪一面（决定要不要给选区宿主，见 `vibratoDialogMode`）。
     * @param initialPresetId 打开时编辑哪一条；省略 = 当前活动预设。
     */
    const openVibratoDialog = useCallback(
        (mode: "apply" | "manage" = "manage", initialPresetId?: string) => {
            setVibratoDialogMode(mode);
            setVibratoInitialPresetId(initialPresetId ?? null);
            setVibratoDialogSession((session) => session + 1);
            setVibratoDialogOpen(true);
        },
        [],
    );

    /**
     * 工具菜单里「颤音预设」二级面板中**预设列表**的最大高度。
     *
     * 预设列表从独立的下拉搬进子菜单后，高度仍需按锚点在**本面板内**的位置算
     * （见 `resolveMenuMaxHeight`）：面板可停靠在窗口任意高度，按视口取上限会让
     * 列表伸出面板之外。锚点用绘制类型工具按钮（预设入口就在它的菜单里）。
     */
    const [presetFlyoutMaxHeight, setPresetFlyoutMaxHeight] = useState(320);
    // 拖动方向循环切换键：拖拽进行中按下可即时切换本次拖拽方向（触控板替代右键）。
    const cycleDragDirectionKb = useAppSelector((state) =>
        selectKeybindings(state, "pianoRoll.cycleDragDirection"),
    );
    // 工具菜单里三项各自的快捷键：把绑定显示在菜单上，用户不必去设置里查。
    const drawToolKb = useAppSelector((state) => selectKeybindings(state, "mode.drawTool"));
    const selectToolKb = useAppSelector((state) => selectKeybindings(state, "mode.selectTool"));
    const blockSelectionKb = useAppSelector((state) =>
        selectKeybindings(state, "mode.toggleBlockSelection"),
    );
    const lineToolKb = useAppSelector((state) => selectKeybindings(state, "mode.lineTool"));
    const vibratoToolKb = useAppSelector((state) => selectKeybindings(state, "mode.vibratoTool"));
    const mergedKeybindings = useAppSelector(selectMergedKeybindings);
    // 是否按住切换吸附的修饰键（临时切换吸附时用于高亮显示）
    const [snapToggleHeld, setSnapToggleHeld] = useState(false);
    // 仅在参数编辑实际操作期间（选择拖拽/绘制）参与临时吸附视觉切换
    const [snapGestureActive, setSnapGestureActive] = useState(false);
    const [hoveredReferenceRootTrackId, setHoveredReferenceRootTrackId] = useState<string | null>(
        null,
    );

    useEffect(() => {
        // 修饰键手势只有一个绑定，取主绑定（见 types.ts 的 KeybindingMap）。
        const kb = firstBinding(mergedKeybindings["modifier.clipNoSnap"]);
        if (!kb || isNoneBinding(kb)) return;
        const onKey = (e: KeyboardEvent) => {
            const active = isModifierActive(kb, e);
            setSnapToggleHeld(active);
        };
        window.addEventListener("keydown", onKey as EventListener);
        window.addEventListener("keyup", onKey as EventListener);
        // also track blur to clear state
        const onBlur = () => setSnapToggleHeld(false);
        window.addEventListener("blur", onBlur);
        return () => {
            window.removeEventListener("keydown", onKey as EventListener);
            window.removeEventListener("keyup", onKey as EventListener);
            window.removeEventListener("blur", onBlur);
        };
    }, [mergedKeybindings]);
    const { mode: themeMode, fontFamily } = useAppTheme();
    const waveformColors = useMemo(() => getWaveformColors(themeMode, "piano-roll"), [themeMode]);

    const effectivePitchSnapVisual =
        snapGestureActive && snapToggleHeld ? !s.pitchSnapEnabled : s.pitchSnapEnabled;

    // 右键编辑菜单状态
    const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number } | null>(null);
    const [drawToolMenuOpen, setDrawToolMenuOpen] = useState(false);
    const [selectToolMenuOpen, setSelectToolMenuOpen] = useState(false);
    /**
     * 工具栏下拉的**锚点**与**面板** ref 必须分开。
     *
     * 【为什么】面板经 `AppAnchoredMenu` 挂到 `document.body` 下，不再是锚点的
     * DOM 后代 —— 用锚点的 ref 做 `contains` 判定会永远为假，于是"点菜单里的项"
     * 会被当成"点了外面"，菜单在选中前就被关掉。
     */
    const drawToolMenuAnchorRef = useRef<HTMLDivElement | null>(null);
    const drawToolMenuRef = useRef<HTMLDivElement | null>(null);
    const selectToolMenuAnchorRef = useRef<HTMLDivElement | null>(null);
    const selectToolMenuRef = useRef<HTMLDivElement | null>(null);
    const [pitchSnapMenuOpen, setPitchSnapMenuOpen] = useState(false);
    const pitchSnapMenuAnchorRef = useRef<HTMLDivElement | null>(null);
    const pitchSnapMenuRef = useRef<HTMLDivElement | null>(null);
    const [paramValuePreview, setParamValuePreview] = useState<{
        clientX: number;
        clientY: number;
        value: number;
        displayText?: string;
        /** 画布容器 rect 快照（随读数同帧采集，见下方合帧注释）。 */
        rectLeft: number;
        rectTop: number;
    } | null>(null);

    /**
     * 纵轴标尺的悬浮读数（`弹出展示参数` 在左轴上的形态）。
     *
     * 【为什么与 `paramValuePreview` 分开】那个浮窗挂**曲线画布**的坐标系
     * （`canvasRef` 的 rect），本浮窗挂轴列（`axisWrapRef` 的 rect）。两者坐标系
     * 不同，混用会让浮窗横向偏出 56px 宽的轴列。
     */
    const [axisValuePreview, setAxisValuePreview] = useState<{
        clientX: number;
        clientY: number;
        text: string;
        /** 轴列容器 rect 快照（随读数同帧采集，见 usePianoRollAxisInteractions）。 */
        rectLeft: number;
        rectTop: number;
    } | null>(null);

    /**
     * 当前参数的纵轴展示单位（音量 / 动态支持倍率 ↔ dB 切换）。
     *
     * 一个值同时喂给三处：GL 刻度标签（经 `buildGridSpec`）、参数线悬浮浮窗
     * （`formatParamValuePreview`）、纵轴标尺悬浮浮窗。三者必须同源，否则同一位
     * 置会出现"刻度写 −6、浮窗写 0.501"的自相矛盾读数。
     */
    const editParamAxisUnit = resolveParamAxisUnit(s.paramAxisUnits, editParam);
    /** 当前参数的左轴是否可切换展示单位（决定光标与点击切换提示）。 */
    const axisUnitToggleAvailable = supportsParamAxisUnit(editParam);
    const editParamAxisDirection = resolvePanAxisDirection(s.paramAxisDirections, editParam);
    // 声像参数没有单位角标，但整列轴仍可点击切换 L/R 方向；方向变化本身由
    // 刻度字母上下互换表达，不再额外渲染文字指示。
    const axisToggleAvailable = axisUnitToggleAvailable || isPanParam(editParam);

    const formatParamValuePreview = useParamValueFormatter({
        editParam,
        axisUnit: editParamAxisUnit,
        tf,
    });

    const currentDrawTool = s.drawToolMode;
    const selectToolButtonTitle =
        s.selectToolMode === "block" ? tf("select_tool_block") : tf("select_tool_range");
    const drawToolButtonTitle =
        currentDrawTool === "vibrato"
            ? // 颤音工具下把当前预设一并报出来：预设按钮已经并进右键菜单，
              // 工具按钮的 tooltip 是"接下来会画出什么"的最后一块可扫读信息。
              `${tf("vibrato_draw_tool")}: ${vibratoPresetLabel(activeVibratoPreset, tf)}`
            : currentDrawTool === "line"
              ? tf("line_draw_tool")
              : tf("draw_tool");
    // 当前工具用哪份方向字段、生效的是哪个方向：由 `features/session/dragDirection`
    // 统一解析（工具栏按钮与手势层读同一份，测试也不必再抄一遍三目）。
    const activeDragDirection = resolveDragDirection(s);
    const activeDragDirectionTool = resolveDragDirectionTool(s);

    /* 绘制 / 选择两个手写菜单的关闭逻辑。音高吸附的菜单是声明式的（items + onClose），
       关闭由 AppAnchoredMenu 接管 —— 同一个开关状态有两个写者只会让"谁关的"说不清。 */
    useEffect(() => {
        if (!drawToolMenuOpen && !selectToolMenuOpen) return;
        const onPointerDown = (e: PointerEvent) => {
            const target = e.target as Node | null;
            if (drawToolMenuRef.current?.contains(target)) return;
            if (selectToolMenuRef.current?.contains(target)) return;
            setDrawToolMenuOpen(false);
            setSelectToolMenuOpen(false);
        };
        const onKeyDown = (e: KeyboardEvent) => {
            if (e.key === "Escape") {
                setDrawToolMenuOpen(false);
                setSelectToolMenuOpen(false);
            }
        };
        window.addEventListener("pointerdown", onPointerDown, true);
        window.addEventListener("keydown", onKeyDown, true);
        return () => {
            window.removeEventListener("pointerdown", onPointerDown, true);
            window.removeEventListener("keydown", onKeyDown, true);
        };
    }, [drawToolMenuOpen, selectToolMenuOpen]);

    /** 量一次预设列表的最大高度（锚点 / 面板缺失时返回 null）。 */
    const measurePresetFlyoutMaxHeight = useCallback((): number | null => {
        const anchor = drawToolMenuAnchorRef.current;
        const container = paramEditorRef.current;
        if (!anchor || !container) return null;
        const anchorRect = anchor.getBoundingClientRect();
        const containerRect = container.getBoundingClientRect();
        return resolveMenuMaxHeight({
            anchorBottom: anchorRect.bottom,
            containerTop: containerRect.top,
            containerBottom: containerRect.bottom,
        });
    }, []);

    // 工具菜单开着时窗口缩放、或面板被拖动分隔条改变大小，都要重算预设列表的
    // 可用高度。setState 放在回调里（而不是 effect 体内同步调用），避免级联渲染。
    useEffect(() => {
        if (!drawToolMenuOpen) return;
        const update = () => {
            const maxHeight = measurePresetFlyoutMaxHeight();
            if (maxHeight != null) setPresetFlyoutMaxHeight(maxHeight);
        };
        update();
        window.addEventListener("resize", update);
        const observer = new ResizeObserver(update);
        if (paramEditorRef.current) observer.observe(paramEditorRef.current);
        return () => {
            window.removeEventListener("resize", update);
            observer.disconnect();
        };
    }, [drawToolMenuOpen, measurePresetFlyoutMaxHeight]);

    // ── MIDI 拖放到参数编辑器（文件浏览器拖拽 + Tauri 系统文件拖放）────────
    // 与“导入 MIDI”按钮同属参数编辑器场景：导入目标默认 Pitch Param，并持久化
    // 到 midiImportTargetParamEditor（与按钮共用同一设置项）。
    const paramEditorRef = useRef<HTMLDivElement | null>(null);

    const effectiveSelectedTrackId = useMemo(() => {
        if (s.selectedTrackId) return s.selectedTrackId;
        const clipId = s.selectedClipId;
        if (!clipId) return null;
        const clip = s.clips.find((c) => c.id === clipId);
        return clip?.trackId ?? null;
    }, [s.selectedTrackId, s.selectedClipId, s.clips]);

    const selectedTrack = useMemo(() => {
        if (!effectiveSelectedTrackId) return null;
        return s.tracks.find((track) => track.id === effectiveSelectedTrackId) ?? null;
    }, [effectiveSelectedTrackId, s.tracks]);

    const selectedIsChildTrack = Boolean(selectedTrack?.parentId);

    const childPitchOffsetCentsParam = useMemo(() => {
        if (!effectiveSelectedTrackId || !selectedIsChildTrack) return null;
        return buildChildPitchOffsetCentsParam(effectiveSelectedTrackId);
    }, [effectiveSelectedTrackId, selectedIsChildTrack]);

    const childPitchOffsetDegreesParam = useMemo(() => {
        if (!effectiveSelectedTrackId || !selectedIsChildTrack) return null;
        return buildChildPitchOffsetDegreesParam(effectiveSelectedTrackId);
    }, [effectiveSelectedTrackId, selectedIsChildTrack]);
    // 视口（滚动 / 缩放 / 与时间轴同步）整块在 ``usePianoRollViewport`` 里。调用点必须留
    // 在原位：hook 顺序、以及 `useLayoutEffect` 的提交时机（"缩放先提交 state，再由
    // layout effect 落地"）都是行为的一部分。
    //
    // `commitViewportNow` 在下方以**函数声明**定义（hoisted），所以这里能提前把它交出去；
    // 它只在事件期被调用，不存在渲染期读到未初始化绑定的问题。
    const {
        scrollLeft,
        setScrollLeft,
        pxPerSec,
        pxPerBeat,
        dynamicProjectSec,
        scrollLeftRef,
        pxPerSecRef,
        zoomRafRef,
        paramEditorSyncTimelineRef,
        timelineOffsetRef,
        timelineOffsetPx,
        timelineSyncApplyingRef,
        horizontalZoomChainRef,
        lastScrollLeftRef,
        scrollerRef,
        viewSizeRef,
        getScrollLeftLive,
        contentWidthAt,
        handleHorizontalZoom,
    } = usePianoRollViewport({
        s,
        hostRef,
        dockFormId,
        getVisualPlayheadSec,
        commitViewportNow,
    });
    // 副参数独立显示开关，默认全部关闭
    const [secondaryParamVisible, setSecondaryParamVisible] = useState<
        Partial<Record<ParamName, boolean>>
    >({});

    const toggleSecondaryParam = useCallback((param: ParamName) => {
        setSecondaryParamVisible((prev) => toggleSecondaryParamVisibility(prev, param));
    }, []);

    const pitchViewRef = useRef<ValueViewport>({
        center: 72,
        span: 24,
    });
    type ValueViewportCommitMode = "immediate" | "coalesced";
    /**
     * The single value-viewport commit entry.
     *
     * "immediate" is for wheel / middle-pan: DOM and GL must land in the same
     * task. "coalesced" is for edge auto-scroll: the gesture's own rAF already
     * draws this frame, so another synchronous full-frame paint would double
     * the work (the reported vertical jank).
     */
    function commitValueViewport(
        param: ParamName,
        next: ValueViewport,
        mode: ValueViewportCommitMode,
    ): void {
        const clamped = clampViewport(param, next);
        if (param === "pitch") pitchViewRef.current = clamped;
        else paramViewsRef.current = { ...paramViewsRef.current, [param]: clamped };
        syncVerticalScrollbarForViewport(param, clamped);
        publishInteractionViewport(param, clamped);
        if (mode === "immediate") {
            paintNow();
            return;
        }
        const host = hostRef.current;
        if (host) host.invalidate();
        else invalidate();
    }

    const setPitchView = useCallback(
        (next: ValueViewport) => {
            // 值域视口是**竖轴的手势提交点**：滚动条 thumb 已同步写下 DOM，曲线 /
            // 音高键 / 数值轴（GL）必须在**同一任务**里提交，否则竖轴平移/缩放时
            // 这些线比滚动条慢一帧到几帧（见 `paintNow`）。
            commitValueViewport("pitch", next, "immediate");
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [invalidate],
    );

    const paramViewsRef = useRef<Record<string, ValueViewport>>({});
    const paramAxisDirectionsRef = useRef<PanAxisDirections>(s.paramAxisDirections);
    paramAxisDirectionsRef.current = s.paramAxisDirections;
    const setParamViewport = useCallback(
        (param: string, next: ValueViewport) => {
            // 同 `setPitchView`：竖轴的手势提交点，DOM 与 GL 必须同任务。
            commitValueViewport(param as ParamName, next, "immediate");
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [invalidate],
    );

    function publishInteractionViewport(param: string, view: ValueViewport): void {
        const size = viewSizeRef.current;
        pianoRollGestureViewportBus.publish({
            scrollLeftPx: scrollLeftRef.current,
            pxPerSec: pxPerSecRef.current,
            viewportWidthPx: size.w,
            viewportHeightPx: size.h,
            param,
            valueCenter: view.center,
            valueSpan: view.span,
            dpr: readDevicePixelRatio(),
        });
    }

    /**
     * Edge auto-scroll lands here for the value axis.
     *
     * Only refs / kernel writes; the current gesture's rAF (or the host frame
     * loop) owns the paint. The old path called setPitchView() -> paintNow()
     * on every driver tick, which is exactly the vertical jank.
     *
     * 【为什么只收「中心」而不是 scrollTop】值轴的积分器直接产出 Δ值（见
     * kernel/valueAxisEdgeScroller）。把中心再翻译成 1600px 的 scrollTop 代理域
     * 会让单帧步长在值域上失去上限 —— 那正是"上下滚动手感极差"的根因。
     */
    const applyValueScrollCenter = useCallback(
        (center: number) => {
            const param = editParamRef.current;
            const current = getCurrentViewportForScrollbar(param);
            commitValueViewport(param, { center, span: current.span }, "coalesced");
        },
        // All reads are refs / hoisted functions; a stable identity keeps the
        // edge driver and the interaction callback from rebuilding every frame.
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [],
    );

    const rootTrackId = useMemo(() => {
        return resolveRootTrackId(s.tracks, effectiveSelectedTrackId);
    }, [effectiveSelectedTrackId, s.tracks]);

    const rootTrack = useMemo(() => {
        if (!rootTrackId) return null;
        return s.tracks.find((tr) => tr.id === rootTrackId) ?? null;
    }, [s.tracks, rootTrackId]);

    // 算法下拉的选项与取值：唯一来源（见 pitchAlgoOptions.ts）。不可用时
    // vslib 从列表消失；当前值已是 vslib 时保留并标注"不可用"，避免下拉框
    // 回退显示成 nsf-hifigan 而谎报轨道真实算法。
    const pitchAlgoOptions = useMemo(
        () =>
            buildPitchAlgoOptions({
                noneLabel: t("common_none"),
                vslibAvailable: s.vslibAvailable,
                formatUnavailable: (label) => tVars("algo_unavailable_label", { name: label }),
                currentValue: rootTrack?.pitchAnalysisAlgo,
            }),
        [t, tVars, s.vslibAvailable, rootTrack?.pitchAnalysisAlgo],
    );

    const childFormantOffsetParam = useMemo(() => {
        if (!effectiveSelectedTrackId || !selectedIsChildTrack) return null;
        // 归一后再判：未识别的算法在后端按默认算法（nsf-hifigan）渲染，而
        // nsf-hifigan 链路是支持子轨道共振峰偏移的（见
        // `does_clip_need_processor_render` 的 `has_child_formant_offset`）——
        // 用原始字符串判断会把这个控件藏掉，功能在后端生效、界面却给不了入口。
        const algo = resolveEffectivePitchAlgo(rootTrack?.pitchAnalysisAlgo);
        if (algo !== "nsf_hifigan_onnx" && algo !== "vslib") return null;
        return buildChildFormantOffsetCentsParam(effectiveSelectedTrackId);
    }, [effectiveSelectedTrackId, selectedIsChildTrack, rootTrack?.pitchAnalysisAlgo]);

    const pitchGroupActive =
        editParam === "pitch" ||
        editParam === childPitchOffsetCentsParam ||
        editParam === childPitchOffsetDegreesParam;
    // 工具栏上的音高组按钮使用简写（非中文语系为 PIT），完整名称放入 ToolTip。
    const pitchGroupLabel =
        editParam === childPitchOffsetCentsParam
            ? t("child_pitch_mode_cents")
            : editParam === childPitchOffsetDegreesParam
              ? t("child_pitch_mode_degrees")
              : t("param_btn_pitch");
    const pitchGroupTooltip =
        editParam === childPitchOffsetCentsParam
            ? t("child_pitch_offset_cents_label")
            : editParam === childPitchOffsetDegreesParam
              ? t("child_pitch_offset_degrees_label")
              : t("common_pitch");

    // 声码器参数描述符 + 当前参数元数据 + 三个标签映射。
    const {
        processorParams,
        processorParamsRef,
        processorStaticParams,
        processorStaticValues,
        orderedProcessorParams,
        currentParamRange,
        currentParamDefaultValue,
        currentParamQuantizeUnit,
        handleStaticParamChange,
        getProcessorParamLabel,
        getProcessorParamShortLabel,
        getStaticOptionLabel,
    } = useProcessorParams({
        rootTrack,
        rootTrackId,
        editParam,
        paramViewsRef,
        invalidate,
        t,
    });

    // 当 processorParams 变化时，若 editParam 不在可用集合内，自动回退到 pitch
    useEffect(() => {
        const available = new Set([
            "pitch",
            ...processorParams.map((p) => p.id),
            ...(childPitchOffsetCentsParam ? [childPitchOffsetCentsParam] : []),
            ...(childPitchOffsetDegreesParam ? [childPitchOffsetDegreesParam] : []),
            ...(childFormantOffsetParam ? [childFormantOffsetParam] : []),
        ]);
        if (isChildPitchOffsetParam(editParam)) {
            if (!selectedIsChildTrack || !effectiveSelectedTrackId) {
                dispatch(setEditParam("pitch"));
                return;
            }
            if (isChildPitchOffsetCentsParam(editParam)) {
                const expected = buildChildPitchOffsetCentsParam(effectiveSelectedTrackId);
                if (editParam !== expected) {
                    dispatch(setEditParam(expected));
                    return;
                }
            }
            if (isChildPitchOffsetDegreesParam(editParam)) {
                const expected = buildChildPitchOffsetDegreesParam(effectiveSelectedTrackId);
                if (editParam !== expected) {
                    dispatch(setEditParam(expected));
                    return;
                }
            }
            if (isChildFormantOffsetCentsParam(editParam)) {
                const expected = buildChildFormantOffsetCentsParam(effectiveSelectedTrackId);
                if (editParam !== expected) {
                    dispatch(setEditParam(expected));
                    return;
                }
            }
        }

        if (!available.has(editParam)) {
            dispatch(setEditParam("pitch"));
        }
    }, [
        processorParams,
        editParam,
        dispatch,
        childPitchOffsetCentsParam,
        childPitchOffsetDegreesParam,
        childFormantOffsetParam,
        effectiveSelectedTrackId,
        selectedIsChildTrack,
    ]);

    // ── 气声分离开关状态 ────────────────────────────────────────────────────
    //
    // 开关值为 1 表示"做谐波/噪声分离"。它是气声音量与张力共同的前提：
    // 关闭时两者置灰、不可编辑，且不参与合成（后端在 `ClipProcessContext`
    // 构造点剥离这两条曲线，因此也不会走 HNSEP）。
    // 阈值语义见 `separationGate.ts`（与后端 `extra_param_enabled` 同口径）。
    //
    // `separationDesc` 同时决定开关**是否存在**：该描述符只挂在 nsf-hifigan 的
    // 描述符表里（见 `renderer/chain.rs` 的 `HIFIGAN_PARAM_DESCRIPTORS`），
    // 因此 world / vslib 下开关不渲染 —— 那两种算法本就没有气声 / 张力参数。
    const separationDesc = useMemo(
        () => processorStaticParams.find((sp) => sp.id === SEPARATION_PARAM_ID) ?? null,
        [processorStaticParams],
    );
    const separationEnabled = useMemo(() => {
        const defaultValue =
            separationDesc && separationDesc.kind.type === "static_enum"
                ? separationDesc.kind.default_value
                : 0;
        return isSeparationEnabled(processorStaticValues[SEPARATION_PARAM_ID], defaultValue);
    }, [separationDesc, processorStaticValues]);

    // 分离开关在工具栏上的落点：被门禁组（气声 + 张力）的**组首**。
    //
    // 【为什么是组首而不是"算法下拉之前"】开关只随 nsf-hifigan 出现；若把它放在
    // 工具栏最右端（算法下拉左侧），切换算法时它整块消失 / 出现，会把音量、声像、
    // 算法选项一起推来推去。放在参数组内部后，它右侧紧邻的就是固定的
    // 「音量 → 动态 → 声像」，消失时右侧纹丝不动。
    //
    // 位置由 `firstGatedParamId` 从门禁列表推导（见该函数说明），不写死具体 id。
    const separationSwitchAnchorParamId = useMemo(
        () => (separationDesc ? firstGatedParamId(orderedProcessorParams.map((p) => p.id)) : null),
        [separationDesc, orderedProcessorParams],
    );

    // ── 工具栏横向不足时的分级隐藏 ──────────────────────────────────────────
    //
    // 参数编辑器工具栏是**一整行**（标题 / 工具 / 平滑度在左，参数药丸 / 算法在右，
    // 同属 `h-qt-bar-main` 这一个容器），因此只观察这一个容器：任一处放不下即升级。
    // 完整层级见 `toolbarOverflow.ts` 的 `TOOLBAR_MAX_TIER`：
    //   1 标题 · 2 算法文本 · 3 张力药丸 · 4 气声药丸（开关保留）· 5 平滑度文本 ·
    //   6 平滑度数值 · 7 平滑度滑块 · 8 导入 MIDI · 9 参考轨道组文本 ·
    //   10 静态参数 + 算法下拉 → 「⋯」· 11 参数药丸整排 → 「⋯」
    // 原则是**只砍冗余、不砍入口**：被隐藏项要么是纯装饰文字（旁边控件已表达同一信息），
    // 要么功能另有入口；唯一入口（如参考轨道组、分离开关）只瘦身、不隐藏。
    // 平滑度滑块是**控件**、数值只是读数，故数值（6）先于滑块（7）让位。
    //
    // 【层级只能改 `display`】任何"到了某一级就不渲染"的写法都会让判据自反馈并振荡 ——
    // 铁律见 `toolbarOverflow` 模块头。视图侧只允许用 `<ToolbarSlot hideAt/showAt>`。
    const toolbarRowRef = useRef<HTMLDivElement | null>(null);
    const toolbarTier = useToolbarOverflowTier(toolbarRowRef, TOOLBAR_MAX_TIER);

    // 门禁与可见性（Compose / 分离两道门禁、药丸让位、参考轨道与副参数的眼睛）
    // 整块在 `usePianoRollParamGates` 里（见该文件头）。调用点留在原位：它内部注册的
    // 两个 effect 的相对顺序是行为的一部分。
    const {
        gatedPillHideOrder,
        composeEnabled,
        groupTrackIds,
        referenceRootTrackOptions,
        visibleReferenceRootTrackIds,
        pitchHardDisableReason,
        childPitchHardDisableReason,
        pitchEnabled,
        visibleSecondaryParamIds,
        updateVisibleReferenceRootTrackIds,
    } = usePianoRollParamGates({
        dispatch,
        editParam,
        s,
        rootTrackId,
        rootTrack,
        orderedProcessorParams,
        processorParams,
        separationEnabled,
        secondaryParamVisible,
        setSecondaryParamVisible,
        hoveredReferenceRootTrackId,
        setHoveredReferenceRootTrackId,
        t,
    });

    // 【已删除 `secPerBeat = 60 / bpm`】参数编辑器的选区、剪贴板映射、交互换算、
    // 取数窗口全部改为**帧制**（工程级常量栅格，见 `paramSelection.ts`），BPM 只
    // 剩下一个消费者：网格与标尺（`buildTimelineTicks` 直接读 `s.bpm` + Tempo Map）。
    // 因此这里不再需要"每拍秒数"，改 BPM 也不会再牵动选区或触发曲线重取。
    const contentWidth = contentWidthAt(pxPerSec);

    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const axisCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const axisWrapRef = useRef<HTMLDivElement | null>(null);
    const scrollStateRafRef = useRef<number | null>(null);
    /**
     * **上一次镜像写入 scroller 的原生偏移**（两轴各自记录）。
     *
     * 用途只有一个：判定原生 `scroll` 事件是不是镜像回写造成的**回声**
     * （见 `timeline/scrollEcho` 的 `isMirrorEcho`）。判据必须拿"我上次写下的值"做
     * 基准，而不是拿内核的当前值——连续滚动 / 缩放时事件报的是**上一帧**镜像的值，
     * 与内核此刻已差一整帧位移，用它判会稳定地把回声误收成用户输入，进而把量化误差
     * 推回共享视口，让时间轴跟着抽动。
     *
     * 初值 `NaN` = 从未写过 → 一律判"不是回声"（宁可多采纳一次也不吞掉首帧前的输入）。
     */
    const lastMirroredScrollLeftRef = useRef(Number.NaN);
    const lastMirroredScrollTopRef = useRef(Number.NaN);

    const rulerContentRef = useRef<HTMLDivElement | null>(null);
    const gridLayerRef = useRef<HTMLDivElement | null>(null);

    // ── 渲染内核（滚动 / 视口所有权）────────────────────────────────────
    //
    // 【所有权在谁手里】内核是唯一渲染路径，宿主持有滚动真值，**原生 scroller 只是
    // 被动镜像**——宿主每帧把真值写回它，使尚未迁移的输入代码（中键拖拽、框选自动
    // 滚动等直接读写 `scroller.scrollLeft` 的地方）读到的仍是同一份位置，行为不变。
    // 各图层由宿主的帧回调 `applyScrollLayers` 驱动（取代此前的 `scroll` 事件）。
    //
    /**
     * 内核数据镜像（每次 render 更新字段，宿主每帧现读）。
     *
     * 特殊说明：显式标注为 `PianoRollKernelData` 而不是让它靠初始值推断——推断出的
     * 窄类型会让后续写入 `grid`（可选字段）报错，也会漏掉字段名拼写错误。
     */
    const kernelDataRef = useRef<MutablePianoRollKernelData>({
        projectSec: 1,
        valueDomain: { min: 0, max: 1, span: 1 },
        grid: null,
        overlay: null,
        selectionBand: null,
        paramBlocks: null,
        paramBlocksVisible: false,
        paramBlockSamples: null,
    });
    /**
     * 块手势事务的曲线帧。存在时，曲线层和块样本都只读这一份冻结窗口；
     * React 的 paramView / live 层即使异步刷新也不能参与当前帧。
     */
    const paramBlockInteractionCurveRef = useRef<ParamViewSegment | null>(null);
    /** 自绘滚动条的 thumb（恒挂载）。 */
    const hScrollbarThumbRef = useRef<HTMLDivElement | null>(null);
    const vScrollbarThumbRef = useRef<HTMLDivElement | null>(null);
    /** 自绘滚动条的**轨道**（承接「点空白翻页」，恒挂载）。 */
    const hScrollbarTrackRef = useRef<HTMLDivElement | null>(null);
    const vScrollbarTrackRef = useRef<HTMLDivElement | null>(null);
    /** GL 静态层画布：网格 / 键盘几何，恒挂载（它是这些图层的唯一绘制者）。 */
    const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
    /** 键盘轴 GL 画布（阶段 2/3）：键盘几何 + 音名标签。独立画布：轴列不随横向滚动移动。 */
    const glAxisCanvasRef = useRef<HTMLCanvasElement | null>(null);
    /** 动态叠加层 GL 画布（阶段 2/3）：播放头，位于曲线层之上，恒挂载。 */
    const glOverlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

    const [viewSize, setViewSize] = useState({ w: 1, h: 1 });
    /**
     * 当前 dpr（React 形态）：仅供**渲染期内联样式**里的物理像素线宽使用。
     * 命令式绘制路径每帧现读 `readDevicePixelRatio()`，不经此值。
     */
    const devicePixelRatio = useDevicePixelRatio();
    const [timeDisplaySettingsOpen, setTimeDisplaySettingsOpen] = useState(false);
    // 参数编辑器的内容绘制在 sticky 视口层中，滚动范围由后面的 spacer 提供。
    // 两个子元素按垂直方向堆叠，因此 scrollWidth 取二者宽度最大值；
    // 想让原生最大滚动位置为「工程宽」，spacer 需再加一个视口宽。
    //
    // 【不变量：与轨道视图同一份可滚范围】这里复用轨道视图的同一个函数
    // （`resolveTimelineScrollRange`），两者都传自己的视口宽——于是两个面板的
    // 最大滚动位置**逐值相等**（都 = 内容宽）。
    //
    // 【为什么同步偏移不进这里（用户报告的「工程结尾右侧空白长度不同」）】spacer 的
    // 宽度决定原生最大滚动位置。此前同步开启时会再加一个 `timelineOffsetPx`，参数
    // 编辑器因此比轨道视图多出一段「只有自己能滚」的空白：滚到最右时轨道视图停在
    // 内容宽处（工程结尾落在轨道区左缘），参数编辑器却能再滚一个偏移量（工程结尾落到
    // 轨道区左缘以左），两个面板不再对齐。偏移是**纯投影量**，只改内容画在屏幕上的
    // 位置（见内核宿主的 `horizontalOffsetPx`），不参与可滚范围。
    const timelineScrollRange = useMemo(
        () => resolveTimelineScrollRange({ contentWidth, viewportWidth: viewSize.w }),
        [contentWidth, viewSize.w],
    );
    const paddedContentWidth = timelineScrollRange.paddedContentWidth;

    useLayoutEffect(() => {
        const el = scrollerRef.current;
        if (!el) return;
        const ro = new ResizeObserver(() => {
            // 【为什么用 clientWidth（整数）而不是 getBoundingClientRect（分数）】
            // 这个值同时是下方 sticky 包裹层的 CSS `width`（`style={{ width: viewSize.w }}`）
            // 与各画布 `rasterize` 的 CSS 尺寸入参。包裹层是 `overflow: hidden`，
            // 画布被 `rasterize` 吸附到设备像素后最多比它宽 `0.5 / dpr` CSS px ——
            // 这点亚像素差被裁掉、不产生滚动条；反过来若取分数宽度，包裹层与画布
            // 会各自落在不同的亚像素相位上，投影锚点（left: 0）之外的边缘更容易露缝。
            // 用整数是"最不易出错"的一侧；`Math.floor` 在此是恒等操作
            //（clientWidth 已是整数），保留只为显式表达"这里要的是整数 CSS 宽"。
            const w = Math.max(1, Math.floor(el.clientWidth));
            const h = Math.max(1, Math.floor(el.clientHeight));
            viewSizeRef.current = { w, h };
            setViewSize({ w, h });
            // 视口尺寸（含首次测量）必须立即同步到参数编辑器总线：总线
            // 初始窗口是 1px 占位，PianoRollWaveformSurface 按总线 axis
            // 裁剪（窗口外 clip 直接跳过、不发起取数）——fresh 应用在
            // 首次滚动/缩放之前总线永远不会被 emit，波形因此无法显示。
            pianoRollViewportBus.emit(scrollLeftRef.current, pxPerSecRef.current, w);
            // ResizeObserver 只在挂载时注册，回调必须读**当前**参数轴（切换参数后
            // 再触发 resize 时，用 mount 时的 editParam 会把旧参数的 valueCenter /
            // valueSpan 广播到交互视口总线）。同文件 applyValueScrollCenter 的惯例。
            const param = editParamRef.current;
            publishInteractionViewport(param, getCurrentViewportForScrollbar(param));
        });
        ro.observe(el);
        return () => ro.disconnect();
        // 刻意只挂载一次：ResizeObserver 的回调只读 ref / 稳定总线，
        // publishInteractionViewport 与 getCurrentViewportForScrollbar 是每次
        // render 重建的普通函数，进 deps 会让缩放/参数切换时反复重注册 observer。
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [pxPerSecRef, scrollLeftRef, scrollerRef, viewSizeRef]);

    /**
     * 标尺播放头线的**首帧与缩放后**定位。
     *
     * 【为什么位置不再交给 React 渲染】见 `TimeRulerPlayhead.positionFromProps`：
     * React 只持有 30Hz 的已提交播放头，而画布/GL 上的播放头用的是 60Hz 插值
     * 位置，两者同时写 `style.left` 会让标尺上的线落在旧位置 —— 用户看到的就是
     * "标尺的播放头与参数编辑器里的播放头分离"。
     *
     * 这里用 layout effect（绘制前执行）补上首帧与缩放后的位置，播放/滚动期间的
     * 逐帧位置由 `PianoRollPlayheadBridge` 的共享视觉时钟与 `applyScrollLayers` 负责。
     */
    useLayoutEffect(() => {
        // 内核宿主每帧都在写这两个元素（单写者原则，见 4b0bbb40）：此 effect 只在
        // 无宿主的回退路径补首帧/缩放后定位，否则一次一帧过期的 React 提交会把
        // 播放头拉回旧位置（"标尺播放头与主体分离"回归）。
        if (hostRef.current !== null) {
            return;
        }
        // 缩放取**内核真值**（与 GL 播放头、标尺平移同一口径）：面板的 React
        // `pxPerSec` 是请求值，内核可能因视口宽度变化而钳制它，用请求值定位会与
        // 主体播放头差一个 `播放头秒数 × 缩放差`。此分支只在无宿主时执行，
        // 因此没有内核视口可取，直接退回面板值。
        const view = resolvePanelRenderViewport({
            kernelView: null,
            refPxPerSec: pxPerSecRef.current,
            refScrollLeftPx: scrollLeftRef.current,
        });
        const leftPx = playheadLineLeftPx(
            createTimelineAxis({
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeftPx,
                viewportWidthPx: viewSizeRef.current.w,
                dpr: readDevicePixelRatio(),
            }),
            visualPlayheadSecRef.current,
        );
        if (rulerPlayheadLineRef.current) {
            rulerPlayheadLineRef.current.style.left = `${leftPx}px`;
        }
        if (rulerPlayheadHeadRef.current) {
            rulerPlayheadHeadRef.current.style.left = `${leftPx}px`;
        }
    }, [pxPerSec, pxPerSecRef, scrollLeftRef, viewSizeRef]);

    useEffect(() => {
        return () => {
            if (scrollStateRafRef.current != null) {
                cancelAnimationFrame(scrollStateRafRef.current);
                scrollStateRafRef.current = null;
            }
            if (zoomRafRef.current != null) {
                cancelAnimationFrame(zoomRafRef.current);
                zoomRafRef.current = null;
            }
            if (rafRef.current != null) {
                cancelAnimationFrame(rafRef.current);
                rafRef.current = null;
            }
        };
    }, [zoomRafRef]);

    // 内核宿主 + 各图层的同帧落地整块在 `usePianoRollScrollKernel` 里（见该文件头）。
    // 调用点留在原位：这几个函数的声明位置就是它们的**使用顺序**——`syncScrollLeft` 在
    // 各交互与滚动路径里被延迟读取（与 `commitViewportNow` 提前交给
    // `usePianoRollViewport` 是同一模式），其余调用者都在本行之后。
    const {
        applyScrollLayers,
        applyHorizontalScrollPosition,
        applyEdgeScrollLeft,
        syncScrollLeft,
    } = usePianoRollScrollKernel({
        s,
        hostRef,
        scrollerRef,
        scrollLeftRef,
        lastScrollLeftRef,
        lastMirroredScrollLeftRef,
        lastMirroredScrollTopRef,
        pxPerSecRef,
        viewSizeRef,
        paramEditorSyncTimelineRef,
        timelineOffsetRef,
        timelineSyncApplyingRef,
        scrollStateRafRef,
        setScrollLeft,
        visualPlayheadSecRef,
        rulerPlayheadLineRef,
        rulerPlayheadHeadRef,
        captureBandsRef,
        rulerContentRef,
        gridLayerRef,
        drawRef,
        consumeWaveformRepaintRef,
        kernelDataRef,
        editParamRef,
        pitchViewRef,
        paramViewsRef,
        hScrollbarThumbRef,
        vScrollbarThumbRef,
        hScrollbarTrackRef,
        vScrollbarTrackRef,
        glCanvasRef,
        glAxisCanvasRef,
        glOverlayCanvasRef,
        getCurrentViewportForScrollbar,
        getParamValueBoundsForScrollbar,
        /*
         * 块由宿主按实时轴 + 实时值域直接绘制与命中，视口变化不需要 React
         * 重新投影；宿主自己的滚动订阅已经会请求完整帧提交。
         */
    });

    /**
     * **立即**提交一帧（有宿主时同任务提交，否则退回标脏 rAF）。
     *
     * 【为什么需要它：DOM / Canvas2D 与 GL 必须落在同一个任务里】
     * 面板的权威写入点（缩放落地、共享视口应用、值域平移/缩放）会同步写 DOM /
     * Canvas2D。若 GL 侧（参数线 / 原始音高线 / 播放头）等下一帧才跟上，同一份视口
     * 就被两套图层分帧呈现——用户看到的就是"这些线迟缓几帧渲染"。
     *
     * 实测（Chrome，参数编辑器内滚轮缩小，按帧记录两个绘制路径的 scrollLeft）：
     * 面板在 t=6384 写下 DOM/Canvas2D，GL 到 t=6446 才用同一个值重绘（React 提交 +
     * rAF 重新排队，慢一帧到数帧）。改用本方法后两者同任务提交，手感与旧实现
     * （原生滚动 + 在事件里同步重绘）一致。
     *
     * 与 `invalidate()` 的分工：数据变更（编辑结果、主题、音阶）仍走 rAF 合并；
     * **用户手势的视口提交**走本方法。
     */
    function paintNow(): void {
        const host = hostRef.current;
        if (host) {
            host.paintNow();
            return;
        }
        invalidate();
    }

    /**
     * 视口提交的统一入口：内核写入 + 各图层**同任务**提交。
     *
     * 流程：内核写入（含钳制与标脏）→ `paintNow()`（同一任务的 GL + DOM + Canvas2D 提交）。
     *
     * 【缩放必须与位置**一起**写入内核（否则画布层会抽搐一帧）】
     * 只写位置时，内核仍是**旧缩放**：本函数紧接着的同帧绘制（波形 / 参数线 / 播放头 /
     * 选区都在 GL 或 Canvas2D 上）就会用旧缩放画出新位置，而 DOM 侧的标尺 / 网格（由
     * React 的 `pxPerSec` 驱动）已经是新缩放——一屏之内两套缩放，下一帧才被纠正。
     * 实测（Chrome，参数编辑器内滚轮缩放，日志打在绘制前）：`kernelPps=150 targetPps=165`
     * ——画布按 150 画、DOM 按 165 画。传 `pxPerSecAtCommit` 后内核先原子换到新缩放，
     * 同帧绘制即与 DOM 一致（`kernelPps=165 targetPps=165`）。
     *
     * 特殊说明：宿主尚未创建（挂载期）时退回 `applyScrollLayers` 直接写 DOM，与各调用点
     * 原本的兜底语义一致。
     *
     * @param drawingScrollLeft 目标水平位置（绘制坐标）。
     * @param pxPerSecAtCommit 本次提交应生效的缩放；缺省表示缩放不变（纯滚动）。
     */
    function commitViewportNow(drawingScrollLeft: number, pxPerSecAtCommit?: number): void {
        const host = hostRef.current;
        if (host) {
            if (pxPerSecAtCommit !== undefined && Number.isFinite(pxPerSecAtCommit)) {
                // 缩放 + 位置**一次原子写入**：内核用新缩放算上限并钳制，随后同帧绘制
                // 用的就是新缩放（见上方说明）。
                host.setViewport({ pxPerSec: pxPerSecAtCommit, scrollLeft: drawingScrollLeft });
            } else {
                applyHorizontalScrollPosition(drawingScrollLeft);
            }
            host.paintNow();
            return;
        }
        applyHorizontalScrollPosition(drawingScrollLeft);
        applyScrollLayers(drawingScrollLeft);
    }

    // 内核数据镜像：每次 render 更新字段（宿主每帧现读，不触发重建）。
    //
    // 特殊说明 1：`projectSec` 必须是**秒**而不是 `contentWidth`（像素）——宿主内部
    // 会自行乘以 pxPerSec 得到内容宽，传像素会让内容宽度被放大 pxPerSec 倍，
    // 横向滚动条 thumb 缩成一条线。
    //
    // 特殊说明 2：值域（`min/max/span`）必须与面板当前视口同源。宿主用它把像素位置
    // 换算成值域中心；若停留在占位值，竖向换算的比例就错了——表现为钢琴键盘整体
    // 偏移一个八度、竖向滚动条 thumb 位置也不对（曾实际发生）。
    //
    // 特殊说明 3：`span` 用**当前视口**的跨度（而非值域全长）。竖向像素位置 ↔ 值域
    // 中心的映射依赖 span，用错会让滚到同一位置对应的中心值不同。

    /**
     * 构建 GL 场景层的网格输入（阶段 2）。
     *
     * 流程：由 `editParam` 判定网格种类 → 取值域边界与当前视口 → 解析该主题的两条
     * 网格线颜色（以及钢琴背景 / 音阶高亮颜色）为数值 RGBA → 绑定 `valueToY` →
     * pitch 下再补键盘颜色与音阶音级。
     *
     * 特殊说明 1：`valueToY` 传的是**面板自己的**那个函数（只绑定 `editParam`），
     * 与 Canvas2D 路径共用同一份投影——这正是两种渲染模式网格不会错位的原因。
     *
     * 特殊说明 2：颜色经 `parseRgbaColor` 解析为 0..1 浮点，因为 GL 上传统一用浮点；
     * 在渲染热路径上反复解析 CSS 字符串是纯浪费，故在镜像更新（低频）时做。
     * 解析失败（拿到 NaN）时退回**不透明黑**——宁可颜色不对也不要上传 NaN，
     * NaN 会让整个实例属性失效、整层消失。
     *
     * 特殊说明 3（音阶高亮）：条件与旧 Canvas2D 分支**逐字对齐**——`always` 模式且
     * 存在工程音阶时才给音级集合（`off` / 无音阶时给空数组，等价于不高亮）。
     * 有 Tempo Map 音阶变化时走**分段**路径（每段按自己的音阶、全工程范围），宿主
     * 逐帧投影 + 实例层裁剪负责"哪些段可见"；无分段时退回单一工程音阶的均匀路径。
     *
     * 特殊说明 4（钢琴背景）：黑键行背景带**恒开**、无开关、无持久化设置；它只是
     * 纹理，与音阶高亮（语义）互不影响，后者在 GL 实例顺序上压在它之上。
     *
     * @returns 网格输入；GL 关闭或无法解析时返回 null（宿主按"没有网格"处理）。
     */
    function buildGridSpec(): PianoRollGridSpec | null {
        return buildGridSpecImpl({
            clampViewport,
            dynamicProjectSec,
            editParam,
            editParamAxisUnit,
            paramAxisDirectionsRef,
            effectiveProjectScale,
            fontFamily,
            getCurrentViewportForScrollbar,
            getParamValueBoundsForScrollbar,
            processorParamsRef,
            s,
            themeMode,
            valueToY,
        });
    }

    /**
     * 内核数据镜像：项目时长 / 值域 / 网格输入。
     *
     * 特殊说明 1：网格输入必须每次构建——它是 GL 静态层的唯一来源（Canvas2D 侧的
     * 音高网格分支已整体删除，网格只有 GL 一个绘制者）。颜色解析会创建 DOM 探针
     * （`normalizeCssColor`），但这是唯一路径，没有可省的余地。
     *
     * 特殊说明 2（**依赖项必须覆盖 buildGridSpec 读取的全部输入**）：本 effect 是
     * 镜像里 `grid` 的**唯一**写入点，因此 `buildGridSpec` 读到的每一个输入都必须
     * 在依赖里出现，否则该输入变化时镜像不刷新、签名不变、GL 几何不重建——症状
     * 正是"点了按钮但画面纹丝不动"。因此除视口 / 参数外，还必须含：
     * - `themeMode`：决定两套配色（切主题后背景带与网格线都要换色）；
     * - `s.scaleHighlightMode`：决定音阶高亮是否产生音级集合（缺陷 #6）；
     * - `effectiveProjectScale`：换调 / 换音阶后高亮的音级集合变化。
     *
     * 实测（补依赖之前）：点击「音阶高亮」按钮后 Redux 状态确实翻转（按钮 variant
     * `ghost → solid`），但 GL 画布的像素**完全不变**——本 effect 没重跑，镜像里的
     * `grid` 还是旧对象（连带旧签名），几何自然不重建。补上依赖后同样操作能画出
     * 琥珀色强调线（像素级实测：变化行数 = 音阶音级数 × 每线设备像素行数，且再点
     * 一次回到逐像素相同）。
     */
    useLayoutEffect(() => {
        const bounds = getParamValueBoundsForScrollbar(editParam);
        const view = clampViewport(editParam, getCurrentViewportForScrollbar(editParam));
        kernelDataRef.current.projectSec = dynamicProjectSec;
        kernelDataRef.current.valueDomain = {
            min: bounds.min,
            max: bounds.max,
            span: view.span,
        };
        kernelDataRef.current.grid = buildGridSpec();
        // pxPerSec 由面板解析后写入内核（阶段 1 不迁移缩放，见宿主文件头）。
        hostRef.current?.setPxPerSec(pxPerSec);
        // 同步偏移会改变**水平上限**（原生域 = 内容宽 + 偏移），必须按新边界重钳。
        hostRef.current?.reclamp();
        hostRef.current?.invalidate();
        // `pitchViewRef` / `paramViewsRef` 是 ref（变更不触发渲染），故依赖项里无法列出；
        // 值域跨度变化由下面的显式同步点负责（`syncVerticalScrollbarForViewport`）。
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [
        dynamicProjectSec,
        pxPerSec,
        editParam,
        processorParams,
        s.paramEditorSyncTimeline,
        timelineOffsetPx,
        // 见特殊说明 2：buildGridSpec 读到的主题 / 高亮 / 音阶都必须在此列出。
        themeMode,
        // 字形字体：buildGridSpec 把它嵌进 spec（宿主据此重建键盘 / 轴文字的字形
        // 图集）；换字体后漏了它，GL 文字会停留在旧字体上，直到别的输入变化。
        fontFamily,
        s.scaleHighlightMode,
        effectiveProjectScale,
        // 纵轴展示单位（倍率 / dB）：同样是 buildGridSpec 的输入，漏了就是
        // "点了切换但刻度纹丝不动"（签名不变 → GL 几何与文字都不重建）。
        editParamAxisUnit,
        // pan 方向：只改刻度文字/投影，不改内部值；必须触发网格镜像重建。
        editParamAxisDirection,
        // Tempo Map 分段音阶（缺陷 #6）：换 Tempo Map 会换分段。
        s.tempoMap,
    ]);

    // 渲染期刷新 syncScrollLeft 引用（useCallback 化后引用仅在同步开关变化时更新）：
    // 供只注册一次的原生 `wheel` 监听器调用，避免闭包捕获陈旧实现。
    const syncScrollLeftRef = useRef(syncScrollLeft);
    syncScrollLeftRef.current = syncScrollLeft;

    // 【已删除：每帧对账自愈循环】
    // 该循环的存在前提是「原生 scroller 是滚动/缩放的唯一事实源」。内核是唯一渲染
    // 路径后真值源反转（内核持有、原生是被动镜像），用原生值反向对账会变成两个方向
    // 的自愈互相打架：内核刚写镜像，循环又把镜像读回来当作"权威"重发一次。内核自己
    // 每帧提交、且镜像由内核回写，故该职责整体消失。

    const { valueToY, yToValue } = usePianoRollProjection({
        paramAxisDirectionsRef,
        paramViewsRef,
        pitchViewRef,
        processorParamsRef,
    });
    const yToViewportT = yToViewportTImpl;

    function clampViewport(param: ParamName, v: ValueViewport): ValueViewport {
        return clampViewportImpl({ processorParamsRef }, param, v);
    }

    function getParamValueBoundsForScrollbar(param: ParamName): { min: number; max: number } {
        return getParamValueBoundsForScrollbarImpl({ processorParamsRef }, param);
    }

    function getCurrentViewportForScrollbar(param: ParamName): ValueViewport {
        return getCurrentViewportForScrollbarImpl(
            { getParamValueBoundsForScrollbar, paramViewsRef, pitchViewRef },
            param,
        );
    }

    /** 值域视口 → 竖向滚动位置；提交前先刷新镜像 span（竖向缩放只改 ref，不触发镜像 effect）。 */
    function syncVerticalScrollbarForViewport(param: ParamName, view: ValueViewport): void {
        return syncVerticalScrollbarForViewportImpl(
            {
                clampViewport,
                getParamValueBoundsForScrollbar,
                hostRef,
                kernelDataRef,
                lastMirroredScrollTopRef,
                scrollerRef,
            },
            param,
            view,
        );
    }

    /**
     * 【已删除：`applyViewportFromVerticalScrollbar`（像素 → 值域）】
     *
     * 它的唯一调用者是原生 `scroll` 事件里的竖向对账分支，而那段的成立前提是
     * 「原生 scroller 是竖向事实源」。内核是唯一渲染路径后竖向由内核拥有，值域视口
     * 由宿主的 `onScrollTopFrame` **正向**回写（见上方内核宿主创建处的说明），
     * 反向采纳路径失去存在理由，故随分支一并删除。值域 → 像素方向仍由
     * `syncVerticalScrollbarForViewport` 提供。
     */

    // 编辑会话状态（选区 / 变形叠加 / 光标 / 笔画与平移手势 / 剪贴板槽位 /
    // "笔画进行中"标志）整块在 `usePianoRollEditSession` 里（见该文件头）。
    const {
        selectionRef,
        selectionUi,
        setSelectionUi,
        paramMorphOverlays,
        setParamMorphOverlays,
        canvasCursor,
        setCanvasCursor,
        strokeRef,
        panRef,
        clipboardRef,
        liveEditEndHandlerRef,
        liveEditActiveRef,
    } = usePianoRollEditSession({ dispatch, invalidate, s });

    const {
        paramView,
        authoritySnapshot: paramAuthoritySnapshot,
        getAuthorityWatermark,
        setParamView,
        secondaryParamViews,
        referencePitchViews,
        bumpRefreshToken,
        refreshToken,
        refreshNow,
        refreshSecondaryNow,
        notifyLiveEditEnded,
        isLoading,
    } = usePianoRollData({
        editParam,
        secondaryParamIds: visibleSecondaryParamIds,
        referenceRootTrackIds: visibleReferenceRootTrackIds,
        pitchEnabled,
        // SessionState 已正式声明 paramsEpoch；此前经 `as unknown as` 鸭子类型
        // 读取，字段一旦改名就静默退化成 0、曲线不再跟随时间线重取。
        paramsEpoch: s.paramsEpoch,
        rootTrackId,
        selectedTrackId: effectiveSelectedTrackId,
        scrollLeft,
        // 视口窗口只需要「秒 ↔ 像素」这一个系数。此前传的是 `pxPerBeat` +
        // `secPerBeat`（两者相乘才等于它），于是**改 BPM 会让取数 effect 重跑**、
        // 整条曲线白取一次；换成 pxPerSec 后 BPM 与取数彻底解耦。
        pxPerSec,
        viewWidth: viewSize.w,
        viewSizeRef,
        scrollLeftRef,
        pxPerSecRef,
        invalidate,
    });

    /**
     * 波形「可听结果」映射所需的响度自动化快照（整条工程的 volume 曲线 +
     * 动态目标/原声基线）。
     *
     * 【为什么独立于 paramView】波形的形变与"当前编辑哪个参数"无关 —— 用户在
     * **任何**参数面板都要实时看到音频波形（画一笔音量/动态曲线波形立刻跟着
     * 动）。paramView 只覆盖当前参数且随视口窗口化，撑不起这个语义；快照按
     * 整工程自适应 stride 拉取，滚动/缩放零重取（见 useLoudnessCurves）。
     */
    const loudnessFpMs = paramView?.framePeriodMs ?? 5;
    const loudnessProjectFrames = Math.max(1, Math.ceil((dynamicProjectSec * 1000) / loudnessFpMs));
    const {
        snapshot: loudnessSnapshot,
        analysisPending: loudnessAnalysisPending,
        snapshotFetchSeq: loudnessSnapshotFetchSeq,
        getLatestFetchSeq: getLatestLoudnessFetchSeq,
        flushPending: flushLoudnessPending,
    } = useLoudnessCurves({
        rootTrackId,
        projectFrames: loudnessProjectFrames,
        framePeriodMs: loudnessFpMs,
        liveEditActiveRef,
        paramsEpoch: s.paramsEpoch,
        refreshToken,
    });

    /**
     * live 覆盖读取器（解析按覆盖对象身份缓存，见 `createLiveOverrideReader`）。
     *
     * 【为什么必须缓存】`readLiveOverrideFor` 在波形几何重建的热路径上被反复
     * 调用 —— 几何层按列内增益切片调用幅度映射，一次重建可达数万次（实测
     * 2112 列 × 16 切片 × 2 = 6.8 万次）。若每次询问都 `split` key 再新建视图
     * 对象，仅字符串切分就要吃掉 ~26ms/帧 —— 用户报告的「编辑音量/动态时
     * 卡顿」。读取器把稳态压缩成一次身份比较，零分配。
     */
    const liveOverrideReaderRef = useRef<LiveOverrideReader | null>(null);
    /** live 覆盖缓冲版本镜像（渲染期同步，供幅度映射 LUT 复用键惰性读取）。 */
    const liveOverrideBufferVersionRef = useRef(0);
    if (liveOverrideReaderRef.current === null) {
        liveOverrideReaderRef.current = createLiveOverrideReader();
    }

    /**
     * 把 live 覆盖读成 LoudnessLiveCurve（按作用域判定参数归属，按**当前窗口**投影）。
     *
     * 【为什么需要窗口】live 覆盖是绝对帧缓冲，投影到哪个窗口由调用方决定；这里用
     * 当前参数窗口，与曲线层看到的完全是同一份数据（同一个投影缓存条目）。
     * 视图对象由 `createLiveOverrideReader` 按 (覆盖, 窗口, 缓冲版本) 缓存。
     */
    const readLiveOverrideFor = useCallback((param: "volume" | "dyn") => {
        return (
            liveOverrideReaderRef.current?.read(
                param,
                liveEditOverrideRefFromAssembly.current,
                paramViewRef.current,
            ) ?? null
        );
        // eslint-disable-next-line react-hooks/exhaustive-deps -- 两个 ref 都是稳定引用（reader 在下方惰性创建、live 覆盖由 useLiveParamEditing 持有并就地更新）；加入依赖不会让回调更正确，反而会在每次渲染换掉引用、使幅度映射的几何缓存键失效
    }, []);

    /**
     * 波形响度映射的修订号（ref，**不触发 React 渲染**）。
     *
     * 绘制中的 live 覆盖写在 ref 上，幅度映射内部用延迟取值读它，因此函数引用
     * 不变也能产出不同结果 —— 几何缓存若只按引用比较会误判"没变"，
     * 绘制中的曲线就画不上去。这里用 ref 累加计数、映射通过 `revision()`
     * 惰性读取：若改成 state，拖动时每次 pointermove 都会重渲染整块面板。
     */
    const loudnessWaveformRevisionRef = useRef(0);

    /**
     * 时间轴几何手势的「按下时几何」快照。
     *
     * 状态住在 Redux interaction 切片：内置窗口与独立窗口读同一个 source of
     * truth，卫星窗口不再依赖自己的模块级总线实例。选择器只订阅 origin，
     * 不订阅整片 interaction，避免加载状态等变化带动整块面板重渲染。
     */
    const clipGeometryPreview = useAppSelector(selectClipGeometryPreview);
    /**
     * 本地保留的手势起点快照。
     *
     * interaction 里的 preview 在 end 时立刻变 null，但映射必须保留到权威快照
     * 追上（warpSettled）才能撤下 —— 否则松手瞬间会闪回旧基线。因此这里只把
     * begin 的值搬进本地 state，end 后保留；warpSettled 那一次渲染再清空。
     */
    const [clipGeometryPreviewOrigin, setClipGeometryPreviewOrigin] = useState<
        readonly ClipGeometrySnapshot[] | null
    >(null);

    /**
     * 收尾期的「基线溯源基准」：**按下前几何**那份快照的溯源键。
     *
     * 【为什么不能用取数序号】提交会先 `checkpointHistory()` 递增 `paramsEpoch`
     * （早于后端写入），而取数序号在**发出**时（`useLoudnessCurves` 的
     * `fetchReqIdRef`）就推进 —— 水位与"这份数据反映哪份几何"必然错拍，
     * 于是映射时而提前撤下（闪一下）、时而过晚撤下（新基线被再搬一次）。
     *
     * 溯源键是**事实**：拖拽期间后端几何被冻结 ⇒ 键恒定；提交写回后端后键必变。
     * 于是"键变了"当且仅当"这份基线反映新几何"。判定在**渲染期**完成（见
     * `warpSettled`），撤下与快照落地因此落在同一个 React 提交里，
     * 结构上不存在"新快照 × 旧映射"或"旧快照 × 无映射"的中间帧。
     *
     * 【基准为什么在手势在飞期间不许被「键已变」的快照重定】提交回包会先于
     * 手势结束落地新几何的快照（见 `shouldRebaseWarpBasis` 的说明）；把它
     * 重定为基准会让 `warpSettled` 永远为假、映射一直套在新基线上。
     */
    const warpBasisKeyRef = useRef<string | null>(null);
    /** 键不可用时的退化基准（快照对象身份），见 `warpSettled`。 */
    const warpBasisSnapshotRef = useRef<LoudnessSnapshot | null>(null);
    /**
     * 手势结束边沿：`origin` 从非 null 变 null 时清掉本地起点镜像。
     *
     * 注意**不在这里直接撤映射**：提交回包往往先于结束 dispatch 落地，权威基线
     * 可能已经先到了；撤下由渲染期的 `warpSettled` 与快照同批完成（见下方说明）。
     * 初次挂载 null → null 不触发，避免独立窗口误判刚结束一场手势。
     */
    const hadClipGeometryPreviewRef = useRef(false);
    useEffect(() => {
        const active = clipGeometryPreview !== null;
        if (active) {
            setClipGeometryPreviewOrigin(clipGeometryPreview.origin);
        }
        hadClipGeometryPreviewRef.current = active;
    }, [clipGeometryPreview]);

    /**
     * 当前生效的几何映射（渲染期同步的 ref 镜像，见文件内既有的同款模式）。
     *
     * 幅度映射以 provider 惰性读取它，因此映射对象的**引用**保持不变（几何缓存与
     * 组件 memo 不会因它而重建），而变化由查表键里的映射身份比较捕捉
     * （见 `makeLoudnessAmplitudeMap` 的 `warp` 说明）。
     */
    const loudnessWarpRef = useRef<LoudnessGeometryWarp | null>(null);
    const readLoudnessWarp = useCallback(() => loudnessWarpRef.current, []);

    /**
     * 波形重绘的**帧内合并**调度（与曲线层同帧）。
     *
     * 【为什么必须合并】一次全量重建要重算可见窗口的列包络并上传顶点缓冲；
     * pointermove 在高刷鼠标 / 笔下可达 125–1000Hz，而手势路径本身已把同一帧
     * 内的采样合成一次 live 预览提交。若每次请求都同步重建，单帧会做多次
     * 重复几何工作（用户报告的「编辑音量/动态时卡顿」）。
     *
     * 【为什么不能再挂一条独立 rAF 循环】此前 `waveformRepaintLoopRef` 自己
     * 排一条 rAF，与曲线层（宿主 `invalidate()` → `onFrame`）分属两条队列：
     * 波形净晚曲线层一轮，手势期间表现为「波形不跟手、松手才更新」。现在
     * 统一由宿主帧回调 `onFrame` 消费标脏：同一帧内多次请求只重建一次，且
     * 与曲线层、标尺、网格落在同一帧。
     */
    const waveformRepaintDirtyRef = useRef(false);
    /**
     * 消费一次「波形重绘标脏」：推进幅度映射修订号 / 缓冲版本镜像，返回是否消费了。
     *
     * 【只能由帧内统一绘制路径调用】宿主帧的 `onFrame` → `applyScrollLayers`
     * （见 `usePianoRollScrollKernel`），或宿主未挂载时的兜底 rAF。**不能**在
     * `requestWaveformRepaint` 里直接调用：那会在 pointermove 的同一任务里同步
     * 重建，高刷输入下单帧多次全量几何重建。
     *
     * 【为什么不在这里 invalidate】由调用方决定：`applyScrollLayers` 还要继续
     * `pianoRollViewportBus.emit`（投影变了时 emit 自己会重绘）；只有 emit 被
     * 去重（投影没变）时才补一次强制提交，避免同一帧画两次。
     */
    const requestWaveformRepaintNow = useCallback((): boolean => {
        if (!waveformRepaintDirtyRef.current) return false;
        waveformRepaintDirtyRef.current = false;
        // 同步镜像 live 覆盖缓冲版本供幅度映射 LUT 复用键惰性读取；笔画期间
        // 完全不经过 React 渲染，不能等到下一次 render 才同步。
        const version = liveEditOverrideRefFromAssembly.current?.buffer.version ?? 0;
        liveOverrideBufferVersionRef.current = version;
        // 修订号在**绘制时**推进（不是请求时）：同一帧内可能多次写 live 覆盖，
        // 但只需一次重建。必须严格递增，不能派生自缓冲版本：新笔画换新缓冲后
        // 版本归零，派生值会倒退，几何缓存便误判为可复用。
        loudnessWaveformRevisionRef.current += 1;
        return true;
        // eslint-disable-next-line react-hooks/exhaustive-deps -- live 覆盖经 ref 读取，本回调必须保持引用稳定
    }, []);
    // 宿主帧 / 兜底 rAF 都经这个稳定 ref 消费标脏（调用点在声明之前）。
    consumeWaveformRepaintRef.current = requestWaveformRepaintNow;

    /**
     * 请求重绘参数面板波形（**仅当绘制中的 live 覆盖会影响波形时**）。
     *
     * 波形画的是「可听结果」`源峰值 × clip增益×淡化 × volume(t) × dyn增益(t)`，
     * 与音高 / 共振峰 / 齿度等参数无关；按当前 live 覆盖的参数 id 做闸门，
     * 避免绘制音高时逐帧重建两千余列的包络。
     *
     * 标脏后由宿主帧回调消费（见 `requestWaveformRepaintNow` 的说明）；宿主
     * 尚未挂载时退回面板自己的 rAF，避免丢失首次绘制。
     */
    const requestWaveformRepaint = useCallback(() => {
        if (
            !liveOverrideReaderRef.current?.affectsWaveform(liveEditOverrideRefFromAssembly.current)
        ) {
            return;
        }
        if (waveformRepaintDirtyRef.current) return;
        waveformRepaintDirtyRef.current = true;
        const host = hostRef.current;
        if (host != null) {
            host.invalidate();
            return;
        }
        if (rafRef.current != null) return;
        rafRef.current = requestAnimationFrame(() => {
            rafRef.current = null;
            if (requestWaveformRepaintNow()) pianoRollViewportBus.invalidate();
        });
        // eslint-disable-next-line react-hooks/exhaustive-deps -- 全部经稳定 ref 读取，本回调必须保持引用稳定（进入 usePianoRollInteractions 的依赖链）
    }, [requestWaveformRepaintNow]);

    /**
     * 参数面板波形的幅度映射（**所有参数统一**）。
     *
     * 把源波形画成**应用响度自动化之后的可听结果**
     * （`源峰值 × clip增益×淡化 × volume(t) × dyn增益(t)`）：
     * - 编辑任何参数时画一笔音量/动态曲线，波形立刻跟着起伏；
     * - 切换参数时波形保持稳定（映射不依赖 editParam），只有曲线叠加层变化；
     * - 音量↔动态互转前后波形逐像素不变 —— 等效性最直观的佐证。
     *
     * 【引用稳定性】该值参与 `WaveformSurface` 的几何缓存键，因此必须 memo：
     * 只在快照对象真正变化时换引用。绘制中的 live 覆盖不改变本对象
     * （延迟取值 + 修订号），由 `requestWaveformRepaint` 驱动重建。
     *
     * 【恒等快化】仅当 volume 恒 1 且动态无基线时 `identity = true`。此时稳态
     * 波形与线性直投逐像素一致，但**仍挂映射**：音量 / 动态曲线可随时落笔，
     * 笔画期间快照被推迟落地，若等到快照变成非恒等才挂映射，第一笔就会停在
     * 旧波形、松手后才更新（见 `useLoudnessCurves` 的同类说明）。
     */
    const pianoRollAmplitudeMap = useMemo(() => {
        if (!loudnessSnapshot) return undefined;
        if (loudnessSnapshot.volume.length === 0) return undefined;
        return makeLoudnessAmplitudeMap(
            loudnessSnapshot,
            {
                volume: () => readLiveOverrideFor("volume"),
                dyn: () => readLiveOverrideFor("dyn"),
                // 响度快照在笔画期间是被推迟落地的（useLoudnessCurves 的 liveEditActiveRef
                // 保护），而 live 覆盖写在 ref 上 —— 若 LUT 只看快照与面板修订号，笔画
                // 期间的每一帧都会命中旧表，波形不动、松手才更新。这里用覆盖缓冲版本
                // 进 LUT 复用键，让波形与曲线层逐帧同步。
                revision: () => liveOverrideBufferVersionRef.current,
            },
            () => loudnessWaveformRevisionRef.current,
            // 拖拽期间的几何映射：把基线/曲线搬到 clip 的当前位置，消除
            // 「旧位置的基线 × 新位置的峰值」造成的整段错位（见该模块的文件头）。
            readLoudnessWarp,
        );
    }, [loudnessSnapshot, readLiveOverrideFor, readLoudnessWarp]);

    const refreshSecondaryNowRef = useRef(refreshSecondaryNow);
    useEffect(() => {
        refreshSecondaryNowRef.current = refreshSecondaryNow;
    }, [refreshSecondaryNow]);

    useEffect(() => {
        if (!rootTrackId) {
            invalidate();
            return;
        }
        if (visibleSecondaryParamIds.length > 0 || visibleReferenceRootTrackIds.length > 0) {
            void refreshSecondaryNowRef.current();
            return;
        }
        invalidate();
    }, [invalidate, rootTrackId, visibleReferenceRootTrackIds, visibleSecondaryParamIds]);

    const handleRequestEnableCompose = useCallback(() => {
        const rtId = rootTrackId;
        if (!rtId) return;
        dispatch(
            setTrackStateRemote({
                trackId: rtId,
                composeEnabled: true,
            }),
        );
    }, [dispatch, rootTrackId]);

    /*
     * MIDI 导入：对话框状态、导入参数、拖放接入与「导入为 Clip」都归这一个 hook
     * （见 `useMidiImport.ts`）。它自带 15 个 useState 与一条独立通路，与画布、滚动、
     * 绘制没有交集 —— 是面板里少数几个边界清楚、可以整块搬走的功能。
     */
    const {
        clipboardGuid,
        closeLeadingGap,
        fillGaps,
        handleCloseLeadingGapChange,
        handleFillGapsChange,
        handleImportAsClip,
        handleImportBpmAsProjectChange,
        handleImportPositionChange,
        handleImportTargetChange,
        handleImportTempoMapEnabledChange,
        handleImportTempoMapKeySignatureChange,
        handleImportTempoMapTempoChange,
        handleImportTempoMapTimeSignatureChange,
        handleMidiImported,
        handleMultiTrackMergeChange,
        handleNoteBpmModeChange,
        handleOpenMidiDialog,
        handleSpecifiedBpmChange,
        importBpmAsProject,
        importPosition,
        importTargetParamEditor,
        importTargetReaperClipboard,
        importTempoMapEnabled,
        importTempoMapKeySignature,
        importTempoMapTempo,
        importTempoMapTimeSignature,
        midiDialogOpen,
        midiDialogOpenParamsRef,
        midiDialogSourceRef,
        midiPath,
        midiSelRanges,
        midiSelectionAvailable,
        multiTrackMerge,
        noteBpmMode,
        paramEditorMidiDragOver,
        setClipboardGuid,
        setMidiDialogOpen,
        setMidiDialogSelection,
        setMidiPath,
        specifiedBpm,
    } = useMidiImport({ dispatch, paramEditorRef, refreshNow, s, selectionRef, store });

    // 将当前选区发布到 interaction 切片，供主窗口 MenuBar 判断“工程音阶”是否
    // 受 Tempo Map 影响。独立窗口里的参数编辑器发布后经 detachBridge 复制到主窗口。
    // 多选区发布**包围区间**（首段起点 → 末段终点）：该提示只关心"选区覆盖的
    // 时间跨度里有没有音阶变化点"，包围区间是它的保守上界。
    useEffect(() => {
        const sel = selectionUi;
        const bounding = selectionBoundingSpan(sel);
        if (!bounding) {
            dispatch(setPianoRollSelection(null));
            return;
        }
        // 选区已经是帧制：直接发布，不再有任何换算（此前要经 `secPerBeat` 转一道）。
        dispatch(
            setPianoRollSelection({
                startFrame: Math.max(0, bounding.startFrame),
                frameCount: Math.max(1, bounding.frameCount),
                framePeriodMs: paramView?.framePeriodMs ?? 5,
            }),
        );
        return () => {
            dispatch(setPianoRollSelection(null));
        };
    }, [dispatch, selectionUi, paramView?.framePeriodMs]);

    // 获取当前 track 下的所 ?clips，用 ?per-clip 波形叠加绘制
    // 获取轨道组内所有 clips（包含 root 轨道及所有子轨道的 clip）
    const trackClips = useMemo(() => {
        const inGroup = s.clips.filter((c) => groupTrackIds.has(c.trackId));
        if (inGroup.length > 0) return inGroup;
        // 旧工程 / 浏览器 mock 可能没有显式 childTrackIds；此时根轨道本身就是
        // 唯一成员，不能把整组当成空组，否则参数波形与块都会消失。
        const rootId = rootTrackId;
        if (rootId === null) return [];
        return s.clips.filter((c) => c.trackId === rootId);
    }, [s.clips, groupTrackIds, rootTrackId]);
    /**
     * 「REAPER 音高互转」的三个作用域（工具栏菜单直接读这三份 id 列表）。
     *
     * 【为什么在模型里算】作用域的两个输入都在模型内部：当前根轨道**组**的轨道 id
     * （`groupTrackIds`）与参数选区的**帧区间**（`selectionUi`）。把帧换算成秒、
     * 把"与选区重叠"算出来，视图层就只拿到 id 列表 —— 菜单组件因此不必认识轨道树，
     * 也不必知道帧周期。解析本身是纯函数（见 `features/hostPitchBridge/scope`）。
     *
     * 【为什么跟着 `s.clips` 重算】计数要实时：用户在菜单开着的时候切轨道、改选区，
     * 括号里的数字必须跟着变，否则那是一次"看起来对、实际改了另一批片段"的操作。
     */
    const pitchBridgeScopes = useMemo(() => {
        const framePeriodMs = paramView?.framePeriodMs ?? 5;
        const rangesSec =
            selectionUi === null
                ? []
                : selectionUi.map(
                      (range) =>
                          [
                              (range.startFrame * framePeriodMs) / 1000,
                              ((range.startFrame + range.frameCount) * framePeriodMs) / 1000,
                          ] as const,
                  );
        return resolvePitchBridgeScopes({
            clips: s.clips,
            trackIds: groupTrackIds,
            rangesSec,
        });
    }, [groupTrackIds, paramView?.framePeriodMs, s.clips, selectionUi]);

    /**
     * 参数块的 Clip 来源。
     *
     * 参数编辑器画的是“根轨道组”的一条参数线，而参考音频 Clip 在
     * `trackClips` 里；`s.clips` 是**整个工程**的全部 Clip。把二者兜底混用会
     * 在根轨道没有子组时把别的轨道也派生进来；若当前选中轨道暂时没有可解析
     * 的 Clip，又会出现“曲线有数据但块规格为空”。这里只按根轨道组取。
     */
    const paramBlockClips = useMemo(() => {
        if (trackClips.length > 0) return trackClips;
        if (rootTrackId === null) return [];
        return s.clips.filter((clip) => clip.trackId === rootTrackId);
    }, [rootTrackId, s.clips, trackClips]);
    useClipPitchHydration({ dispatch, editParam, session: s, clips: paramBlockClips });

    /** Block spans whose analyzed window still contains the audible window. */
    const paramBlockSyllableSpans = useMemo(() => {
        const byClip = new Map<
            string,
            Array<{ startSec: number; endSec: number; note?: number | null }>
        >();
        for (const clip of paramBlockClips) {
            const activeTake =
                clip.takes?.find((take) => take.id === clip.activeTakeId) ?? clip.takes?.[0];
            const spans = activeTake?.syllableSpansSec ?? clip.syllableSpansSec;
            // Stale windows keep visible spans and only trigger reanalysis.
            // Stale/missing analysis still draws intersecting full-source events.
            if (spans?.length) byClip.set(clip.id, spans);
        }
        return byClip;
    }, [paramBlockClips]);
    useEffect(() => {
        // 【"还没分析"不是缺陷】自动音节分析只在块层可见 + 合成开启时才会被请求
        // （见下方分析批处理）。图层关着时每一条 clip 都处于 `missing` ——
        // 那是**设置**，不是诊断信号；逐条上报只会在日志里刷出上百条
        // `analysis_window_stale`，把真正需要看的 `stale`（有旧结果但窗口
        // 覆盖不到）淹掉。两层判据与下方批处理取同一来源，声明在更后面，
        // 这里按值读取（依赖数组同样按值）。
        if (
            !isParamBlockLayerVisible({
                alwaysShowParamBlocks: s.alwaysShowParamBlocks,
                toolMode: s.toolMode,
                selectToolMode: s.selectToolMode,
                paramLineVisible: pitchEnabled,
            }) ||
            !pitchEnabled
        )
            return;
        for (const clip of paramBlockClips) {
            const take =
                clip.takes?.find((item) => item.id === clip.activeTakeId) ?? clip.takes?.[0];
            const analyzed = take?.syllableAnalysisWindowSec ?? clip.syllableAnalysisWindowSec;
            const spans = take?.syllableSpansSec ?? clip.syllableSpansSec;
            const audible = audibleSourceWindow(projectionForClip(toParamBlockSourceClip(clip)));
            if (analysisWindowStatus(audible, analyzed, spans) !== "current") {
                reportParamBlockDiagnostic({
                    code: "analysis_window_stale",
                    gesture: "layout",
                    rootTrackId,
                    blockId: null,
                    frame: null,
                    detail: JSON.stringify({
                        clipId: clip.id,
                        window: [audible.startSec, audible.endSec],
                        analyzed,
                    }),
                });
            }
        }
    }, [
        s.alwaysShowParamBlocks,
        s.toolMode,
        s.selectToolMode,
        paramBlockClips,
        pitchEnabled,
        rootTrackId,
    ]);

    /** Drag-time loudness warp from the frozen geometry to the current one. */
    const loudnessSnapshotKey = loudnessSnapshot?.baselineKey ?? null;
    /**
     * 「拖拽映射窗口」是否仍开着。
     *
     * 【为什么不能只看 `clipGeometryPreview`】手势结束的 dispatch 一执行 preview 就变
     * null，而体现新几何的权威快照是异步取数、通常更晚才落地。这中间仍是「映射还
     * 挂着」的窗口：基准必须继续冻结，等快照的键（或身份）变了才能由 `warpSettled`
     * 同批撤下。只看 preview 会在窗口里把基准重定到新快照上 ⇒ `warpSettled` 永远
     * 为假 ⇒ 映射一直套在新基线上 —— 松手瞬间波形严重跳变（且要等别的操作刷新）。
     * 本地保存的 `clipGeometryPreviewOrigin` 正是「映射还活着」的渲染期事实。
     */
    const warpWindowOpen = isWarpWindowOpen({
        previewActive: clipGeometryPreview !== null,
        previewWasActive: hadClipGeometryPreviewRef.current,
        originHeld: clipGeometryPreviewOrigin !== null,
    });
    if (
        shouldRebaseWarpBasis({
            basisKey: warpBasisKeyRef.current,
            snapshotKey: loudnessSnapshotKey,
            basisSnapshot: warpBasisSnapshotRef.current,
            snapshot: loudnessSnapshot,
            settling: false,
            gestureInFlight: warpWindowOpen,
        })
    ) {
        warpBasisKeyRef.current = loudnessSnapshotKey;
        warpBasisSnapshotRef.current = loudnessSnapshot;
    }
    /**
     * 映射撤下与**新键快照落在同一个渲染**：键变即代表手上基线已经反映已提交几何，
     * 必须同批撤下映射，否则会多出一帧「新基线 × 旧映射」= `gainScale²` 的错误
     * 波形（松手瞬间先闪到错误大小，再闪回正确大小）。
     *
     * 拖拽映射窗口内键若变了，`shouldRebaseWarpBasis` 会冻结基准（不重定），因此
     * 这里的判据不会因拖拽期试听重算而提前撤下。
     */
    const warpSettled = isWarpSettled({
        settling: false,
        basisKey: warpBasisKeyRef.current,
        snapshotKey: loudnessSnapshotKey,
        basisSnapshot: warpBasisSnapshotRef.current,
        snapshot: loudnessSnapshot,
    });

    const loudnessGeometryWarp = useMemo(() => {
        if (clipGeometryPreviewOrigin === null || warpSettled) return null;
        return createLoudnessGeometryWarp({
            origin: clipGeometryPreviewOrigin,
            clips: trackClips,
            framePeriodMs: loudnessFpMs,
            lockParamLines: s.lockParamLinesEnabled,
            amplitudeGainOf: (clip) =>
                clipWaveformGain(clip as { gain?: number; clip_gain?: number }),
        });
    }, [
        clipGeometryPreviewOrigin,
        trackClips,
        s.lockParamLinesEnabled,
        loudnessFpMs,
        // 快照对象本身**不是**依赖：映射只由"按下时几何 + 当前几何"决定，快照换了
        // 对象而键没变（拖拽期间后端几何被冻结时的重取）不该让映射重算。
        // 需要跟着快照变化的那一件事 —— 收尾判据 `warpSettled` —— 已在依赖里。
        warpSettled,
    ]);

    // 收尾完成 ⇒ 清掉本地手势起点镜像。清 origin 后映射随之变 null
    // （与 warpSettled 落在同一渲染），并推进修订号触发一次重绘。
    useEffect(() => {
        if (!warpSettled) return;
        setClipGeometryPreviewOrigin(null);
    }, [warpSettled]);

    /**
     * 渲染期同步镜像 + 修订号推进。
     *
     * 【为什么在渲染期】`loudnessWarpRef` 在渲染期写入，而 `WaveformSurface` 的
     * layout effect 会在同一次 commit 里同步重建 —— 修订号若留在被动 effect 里
     * 推进，那次绘制会读到「新映射 / 旧修订号」，几何缓存误判可复用、画出上一帧
     * 顶点。
     */
    // 渲染期同步镜像（本文件既有的取值新鲜度模式：读取方在绘制期惰性读取）。
    loudnessWarpRef.current = loudnessGeometryWarp;
    // 几何映射对象换了（拖拽期间逐帧换新，收尾时换回 null）⇒ 修订号 +1。
    const warpRevisionRef = useRef<LoudnessGeometryWarp | null>(null);
    if (warpRevisionRef.current !== loudnessGeometryWarp) {
        warpRevisionRef.current = loudnessGeometryWarp;
        loudnessWaveformRevisionRef.current += 1;
    }

    /**
     * 映射变化 ⇒ 请求一次重绘。
     *
     * 【为什么不能只靠 rows 变化】拖拽期间 `rows` 确实每帧都换（几何跟着走），
     * 但映射的变化源不止几何：手势结束、锁定参数线开关、以及"等权威快照追上"的
     * 收尾，都可能在 `rows` 不变的情况下换掉映射。少了这一步，那些帧会停在旧映射
     * 上（画面与数据不一致）。
     */
    const lastLoudnessWarpRef = useRef<LoudnessGeometryWarp | null>(null);
    useEffect(() => {
        if (lastLoudnessWarpRef.current === loudnessGeometryWarp) return;
        lastLoudnessWarpRef.current = loudnessGeometryWarp;
        // 映射变化本身也标脏并请求一帧：rows 不变的收尾帧（手势结束 / 权威快照
        // 追上）只有映射变了。只标脏不请求帧会让标脏永远没人消费，还会把后续
        // `requestWaveformRepaint` 的 `dirty` 早退闸门卡死（波形从此不再更新）。
        waveformRepaintDirtyRef.current = true;
        invalidate();
    }, [invalidate, loudnessGeometryWarp]);

    // 帧装配（轴投影 → 峰值 → live 覆盖 → 曲线/选区图层 → `drawRef.current`）整块在
    // `usePianoRollFrameAssembly` 里（见该文件头）。调用点必须留在原位：`useClipsPeaksForPianoRoll`
    // 与 `useLiveParamEditing` 由它调用，状态槽与 effect 顺序取决于这个位置。
    const {
        prAxis,
        prTickAxis,
        clipPeaks,
        paramViewRef,
        liveEditOverrideRef: liveEditOverrideRefFromAssembly,
        ensureLiveEditBase,
        applyDenseToLiveEdit,
        resetLiveEditPreview,
        clearLiveEditOverride,
        commitStroke,
        onParamCommitSucceeded,
        clipPitchOverlays,
        referencePitchOverlays,
        buildCurveLayers,
        buildSelectionBandSpec,
        secSpanClipRect,
        selectionClipRect,
    } = usePianoRollFrameAssembly({
        s,
        t,
        themeMode,
        fontFamily,
        pxPerSec,
        pxPerBeat,
        scrollLeft,
        viewSize,
        editParam,
        // 视图菜单的显示开关（持久化在 UI 设置里，不进工程）。
        clipPitchOverlayVisible: s.showClipPitchOverlay,
        currentParamDefaultValue,
        pitchEnabled,
        pitchHardDisableReason,
        childPitchHardDisableReason,
        effectiveProjectScale,
        trackClips,
        groupTrackIds,
        rootTrackId,
        rootTrack,
        visibleReferenceRootTrackIds,
        visibleSecondaryParamIds,
        hoveredReferenceRootTrackId,
        snapToggleHeld,
        paramView,
        authoritySnapshot: paramAuthoritySnapshot,
        getAuthorityWatermark,
        paramBlockInteractionCurveRef,
        setParamView,
        secondaryParamViews,
        referencePitchViews,
        bumpRefreshToken,
        notifyLiveEditEnded,
        loudnessAnalysisPending,
        loudnessSnapshotFetchSeq,
        getLatestLoudnessFetchSeq,
        flushLoudnessPending,
        selectionRef,
        clipboardRef,
        paramViewsRef,
        pitchViewRef,
        paramMorphOverlays,
        pxPerSecRef,
        scrollLeftRef,
        viewSizeRef,
        visualPlayheadSecRef,
        canvasRef,
        axisCanvasRef,
        hostRef,
        kernelDataRef,
        drawRef,
        liveEditActiveRef,
        liveEditEndHandlerRef,
        valueToY,
        invalidate,
    });

    // 渲染期同步 live 覆盖缓冲版本（与曲线层读同一份 ref）：保证任何帧上的
    // `(amplitudeMap, liveRevision, geometryRevision)` 都一致；笔画期间由
    // `requestWaveformRepaintNow` 在绘制期即时同步，不等 React 渲染。
    liveOverrideBufferVersionRef.current =
        liveEditOverrideRefFromAssembly.current?.buffer.version ?? 0;

    const handleEditActionRef = useRef<(op: string) => void>(() => {});
    const paramBlockSpecForDragSnapshotRef = useRef<
        ((snapshot: ParamBlockDragSnapshot) => PianoRollParamBlockSpec | null) | null
    >(null);
    /**
     * 块间圆滑手柄写入：**只改写右块**相接点之后的 `width` 帧。
     *
     * 过渡不是覆盖原曲线，而是从右块原曲线出发、按 smoothstep 权重拉向
     * 右块目标值；左块及其左侧帧始终不写。
     */
    /** 本次手势是否是拖拽块边缘（纵向拖动不启动）。 */
    const paramBlockResizeRef = useRef<ParamBlockResizePreview | null>(null);
    /**
     * 新建块松手后的交接。预览保持到 React 块记录与本轮权威曲线刷新都落地，
     * 然后跨越一帧再撤下，避免“预览 -> 空一帧 -> 正式块”闪烁。
     */
    type ParamBlockCreateHandoff = {
        readonly blockId: string;
        /** 松手提交的时刻；`resolveParamBlockRelease` 用它算超时。 */
        readonly startedAt: number;
        readonly curveRevisionAtStart: number;
        authorityRequestSeqAtCommit: number;
        requiresCurveAuthority: boolean;
        /** 提交成功回包里的新后端曲线代次（预览释放的唯一证据）。 */
        curveRevisionCommitted?: number;
        committedSegments?: readonly { startFrame: number; values: readonly number[] }[];
        committed: boolean;
    };
    const paramBlockCreateCommitRef = useRef<ParamBlockCreateHandoff | null>(null);
    const paramBlockCreateReleaseRafRef = useRef<number | null>(null);
    /**
     * 边缘伸缩刚提交后的短前向快照。
     *
     * `applyParamBlockEdit` 通过 React state 提交，宿主却可能在同一次 pointerup
     * 后先绘一帧旧派生几何；用户会看到“松手闪回旧位置，再跳到新位置”。
     * 这里冻结刚提交的两个块区间，直到下一次派生真正包含它们。
     */
    const paramBlockVisualTransactionRef = useRef<ParamBlockVisualTransaction | null>(null);
    /**
     * 纵向块拖动提交后的交接。
     *
     * 松手提交期间，曲线的 live 值已经到位，但 `paramView` 快照可能晚一帧。
     * 若此刻清拖动快照，宿主会按旧主簇画一次，块就闪回原位。这里保留快照与
     * 松手时的显示中心，直到提交后的权威曲线窗口同步。
     */
    const paramBlockDragCommitRef = useRef<ParamBlockDragCommit | null>(null);
    const paramBlockDragCommitReleaseRafRef = useRef<number | null>(null);
    /** 块手势是否进行中；只用于保护曲线悬停读数的所有权。 */
    const isParamBlockGestureActive = useCallback(
        () =>
            paramBlockDragActivityRef.current.pointerGestureToken !== null ||
            paramBlockDragActivityRef.current.pendingCommits > 0 ||
            paramBlockResizeRef.current !== null,
        [],
    );
    /** Pointer activity and queued writes independently hold the refresh guard. */
    const paramBlockDragActivityRef = useRef<ParamBlockDragActivity>({
        pointerGestureToken: null,
        pendingCommits: 0,
    });
    const paramBlockGestureSerialRef = useRef(0);
    const paramBlockActiveGestureTokenRef = useRef<number | null>(null);
    /**
     * 刚刚按下的块（供双击的第二次 pointerdown 复用稳定 id）。
     *
     * 【为什么只需要 blockId + at】旧实现还存了一个自增 token 字符串，但没有任何
     * 读者 —— 双击判定只比较 id 与时间窗。
     */
    const paramBlockClickCandidateRef = useRef<{
        readonly blockId: string;
        readonly at: number;
    } | null>(null);
    /** Shift 范围选择的锚点；不进入 Redux / undo / 持久化。 */
    const paramBlockAnchorRef = useRef<ParamBlockSelectionAnchor | null>(null);
    const hoveredParamBlockIdRef = useRef<string | null>(null);
    const hoveredSeamKeyRef = useRef<string | null>(null);
    // Stable callback that delegates to the latest handleEditOp via ref
    const stableEditAction = useCallback((op: string) => {
        handleEditActionRef.current(op);
    }, []);
    /** 块编辑动作在指针回调之后才定义；用 ref 打断声明顺序依赖。 */
    const applyParamBlockEditRef = useRef<
        ((result: ReturnType<typeof splitParamBlock>) => void) | null
    >(null);
    /**
     * 每个 run 最后一次有效的显示值。
     *
     * 参数窗口刷新是异步的：新窗口还没到时，canonical 块不能因为采样失败就掉回
     * 值域中点（pitch 下那正好是 F#4，所有块会叠成一条线）。缓存只用于显示，
     * 不写回后端；作用域切换时清空，结构变化时按现存 run 裁剪。
     */
    type ParamBlockCachedValue = {
        readonly value: number;
        readonly startSec: number;
        readonly endSec: number;
    };
    const paramBlockValueCacheRef = useRef<Map<string, ParamBlockCachedValue>>(new Map());
    const paramBlockValueCacheKeyRef = useRef<string | null>(null);
    /** 让宿主下一次绘制读到刚更新的拖动快照，而不是等某个 React 状态变化。 */
    const latestParamBlockSpecRef = useRef<PianoRollParamBlockSpec | null>(null);
    const invalidateParamBlockSpec = useCallback(() => {
        const transaction = paramBlockVisualTransactionRef.current;
        if (transaction !== null) {
            kernelDataRef.current.paramBlocks = transaction.spec;
            invalidate();
            return;
        }
        const snapshot = paramBlockDragSnapshotRef.current;
        const pv = paramViewRef.current;
        if (
            snapshot !== null &&
            shouldUseParamBlockDragSnapshotForRender({
                snapshotKey: snapshot.key,
                paramViewKey: pv?.key ?? null,
                gestureActive: paramBlockActiveGestureTokenRef.current !== null,
                commitHeld: paramBlockDragCommitRef.current !== null,
            })
        ) {
            kernelDataRef.current.paramBlocks =
                paramBlockSpecForDragSnapshotRef.current?.(snapshot) ?? null;
            const live = liveEditOverrideRefFromAssembly.current;
            const interactionCurve = paramBlockInteractionCurveRef.current;
            kernelDataRef.current.paramBlockSamples = {
                /*
                 * 代表值必须来自**手势起点**的曲线窗口。提交期间后端可能先把
                 * `paramView` 换成新快照；若这里改读新窗口，冻结块的区间与
                 * 数组下标会短暂错配，块本体就会在两帧位置之间跳。
                 */
                values:
                    interactionCurve?.edit ??
                    (live !== null && live.scope === paramWindowScope(snapshot.key)
                        ? projectLiveEdit(live, {
                              key: snapshot.key,
                              edit: snapshot.baseValues,
                              startFrame: snapshot.startFrame,
                              stride: snapshot.stride,
                          })
                        : snapshot.baseValues),
                startFrame: interactionCurve?.startFrame ?? snapshot.startFrame,
                stride: interactionCurve?.stride ?? snapshot.stride,
                framePeriodMs: interactionCurve?.framePeriodMs ?? snapshot.framePeriodMs,
                isPitch: editParam === "pitch",
                param: editParam,
            };
        } else {
            kernelDataRef.current.paramBlocks = latestParamBlockSpecRef.current;
        }
        invalidate();
    }, [
        editParam,
        invalidate,
        kernelDataRef,
        liveEditOverrideRefFromAssembly,
        paramBlockInteractionCurveRef,
        paramViewRef,
    ]);
    const paramBlockPointerRef = useRef<
        (args: {
            sec: number;
            localY: number;
            clientY: number;
            clientX: number;
            contextMenu: boolean;
            add: boolean;
            toggle: boolean;
            multiSelect: boolean;
            rangeSelect: boolean;
            pointerFrame?: (clientX: number) => number;
            clampSelectionFrame?: (frame: number) => number;
            edgeScroll?: EdgeScrollDriver;
            pointerType: string;
            nativeEvent: globalThis.PointerEvent;
            pointerId: number;
            captureTarget: HTMLCanvasElement;
            setActivePointerGestureEnd: (endGesture: () => void) => void;
            clearActivePointerGestureEnd: (endGesture?: () => void) => void;
            pointerValue: (clientY: number) => number;
            secAtClientX: (clientX: number) => number;
            altKey?: boolean;
            shiftKey?: boolean;
            ctrlKey?: boolean;
            metaKey?: boolean;
        }) => import("../gestures/pointerDeps").ParamBlockPointerDownResult
    >(() => ({ handled: false }));
    const splitParamBlockAtPlayheadRef = useRef<((snapToggleHeld?: boolean) => void) | null>(null);
    const splitParamBlockAtSecRef = useRef<
        | ((args: {
              readonly rawSec: number;
              readonly targetBlockId?: string;
              readonly snapToggleHeld?: boolean;
              readonly movePlayhead?: boolean;
              readonly selectResult?: boolean;
              readonly snapMode?: "none" | "grid";
          }) => boolean)
        | null
    >(null);
    const suppressBlockDoubleClickUntilRef = useRef(0);
    const deleteSelectedParamBlocksRef = useRef<(() => void) | null>(null);
    const groupSelectedParamBlocksRef = useRef<(() => void) | null>(null);
    const ungroupSelectedParamBlocksRef = useRef<(() => void) | null>(null);
    const restoreParamBlocksRef = useRef<(() => void) | null>(null);
    const restoreGameParamBlocksRef = useRef<(() => void) | null>(null);
    const normalizeSelectedParamBlockPitchRef = useRef<(() => void) | null>(null);
    const createParamBlocksFromSelectionRef = useRef<(() => void) | null>(null);
    /**
     * 正在拖动的块几何快照。
     *
     * 手势开始时冻结成员区间与起点曲线；拖动过程中宿主只读这份快照，不再
     * 每帧从“当前派生块集合”重算。否则合并记录、自动重叠归并与提交后的
     * paramView 刷新会在同一帧给出两套几何，正是块在两个位置快速闪烁的来源。
     */
    const paramBlockDragSnapshotRef = useRef<ParamBlockDragSnapshot | null>(null);

    /** 块命中容差（CSS px）：触摸 / 笔比鼠标更容易漂，分别给不同容差。 */
    const paramBlockHitSlopPx = 4;

    /**
     * 参数值浮窗的唯一入口（合帧后 setState）。
     *
     * 【为什么提成具名常量】它同时喂给 usePianoRollInteractions（参数线 / 颤动 / 四点
     * 编辑）与块手势（拖块 / 新建）。内联在 interactions 的入参对象里，块手势就只能
     * 另写一份 setState —— 那会绕过合帧，并且出现两个写入者。
     */
    const publishParamValuePreview = useParamValuePreviewPublisher({
        canvasRef,
        setPreview: setParamValuePreview,
    });
    /** MIDI 音高吸附：按当前范围找覆盖该时刻的最近音符。 */
    const midiSnapPitchAtSec = useCallback(
        (sec: number, value: number, toleranceSemitone: number): number | null => {
            const scope = s.timelineSnap.midiPitchSnapScope;
            let best: { distance: number; note: number } | null = null;
            for (const clip of s.clips) {
                if (clip.muted) continue;
                const root = resolveRootTrackId(s.tracks, clip.trackId);
                if (scope === "clip" && clip.id !== s.selectedClipId) continue;
                if (scope === "root" && root !== rootTrackId) continue;
                if (scope === "reference" && root === rootTrackId) continue;
                const notes = clip.midiTakeNoteData;
                if (!notes || notes.length === 0) continue;
                const rate =
                    Number.isFinite(clip.playbackRate) && clip.playbackRate > 1e-6
                        ? clip.playbackRate
                        : 1;
                const local = sec - clip.startSec;
                if (!Number.isFinite(local) || local < -1e-9 || local > clip.lengthSec + 1e-9)
                    continue;
                const end =
                    Number.isFinite(clip.sourceEndSec) && clip.sourceEndSec > 0
                        ? clip.sourceEndSec
                        : clip.lengthSec * rate;
                const source = clip.reversed
                    ? end - local * rate
                    : Math.max(0, clip.sourceStartSec) + local * rate;
                for (const note of notes) {
                    if (source < note.startSec - 1e-6 || source > note.endSec + 1e-6) continue;
                    const distance = Math.abs(note.note - value);
                    if (distance > toleranceSemitone + 1e-9) continue;
                    if (
                        best == null ||
                        distance < best.distance ||
                        (distance === best.distance && note.note > best.note)
                    ) {
                        best = { distance, note: note.note };
                    }
                }
            }
            return best?.note ?? null;
        },
        [rootTrackId, s.clips, s.selectedClipId, s.timelineSnap.midiPitchSnapScope, s.tracks],
    );

    const interactions = usePianoRollInteractions({
        dispatch,
        rootTrackId,
        editParam,
        pitchEnabled,
        toolMode: s.toolMode,
        paramBlockToolActive,
        isParamBlockGestureActive,
        rangeToolActive,
        framePeriodMs: paramView?.framePeriodMs ?? 5,
        dynamicProjectSec,
        scrollLeftRef,
        pxPerSecRef,
        // 交互侧坐标换算的视口真值：与渲染侧（`resolvePanelRenderViewport`）同源，
        // 避免框选 / 命中测试读到量化提交滞后的 `scrollLeftRef`。见该字段的说明。
        getViewportTruth: useCallback(() => hostRef.current?.getViewport() ?? null, []),
        horizontalZoomChainRef,
        onHorizontalZoom: handleHorizontalZoom,
        syncTimelineEnabled: s.paramEditorSyncTimeline,
        timelineOffsetRef,
        setPitchView,
        setParamViewport,
        pitchViewRef,
        paramViewsRef,
        paramAxisDirectionsRef,
        scrollerRef,
        canvasRef,
        viewSizeRef,
        selectionRef,
        selectionUi,
        setSelectionUi,
        setCanvasCursor,
        strokeRef,
        panRef,
        paramView,
        paramViewRef,
        bumpRefreshToken,
        syncScrollLeft,
        applyEdgeScrollLeft,
        applyValueScrollCenter,
        invalidate,
        yToViewportT,
        yToValue,
        valueToY,
        clampViewport,
        getCurrentViewportForScrollbar,
        getParamValueBoundsForScrollbar,
        ensureLiveEditBase,
        applyDenseToLiveEdit,
        resetLiveEditPreview,
        onParamCommitSucceeded,
        onParamBlockPointerDown: (args) => paramBlockPointerRef.current(args),
        requestWaveformRepaint,
        commitStroke,
        setParamView,
        liveEditOverrideRef: liveEditOverrideRefFromAssembly,
        liveEditActiveRef,
        prVerticalZoomKb,
        horizontalZoomKb,
        scrollHorizontalKb,
        scrollVerticalKb,
        scrollbarZoomKb,
        paramMorphKb,
        paramMultiSelectKb,
        paramRangeSelectKb,
        paramStretchKb: stretchKb,
        vibratoAmplitudeAdjustKb,
        vibratoFrequencyAdjustKb,
        vibratoDragAmplitudeIncreaseKb,
        vibratoDragAmplitudeDecreaseKb,
        vibratoDragFrequencyIncreaseKb,
        vibratoDragFrequencyDecreaseKb,
        vibratoPresetPrevKb,
        vibratoPresetNextKb,
        vibratoPreset: activeVibratoPreset,
        straightVibratoPreset,
        vibratoPresetCycleList: enabledVibratoPresetList,
        onVibratoDragStateChange: setVibratoDragHud,
        onVibratoDragEnd: useCallback(() => {
            setVibratoDragHud(null);
        }, [setVibratoDragHud]),
        cycleDragDirectionKb,
        paramFineAdjustKb,
        onContextMenu: useCallback((x: number, y: number) => {
            setCtxMenu({ x, y });
        }, []),
        getPlayheadSec: getVisualPlayheadSec,
        playheadZoomEnabled: s.playheadZoomEnabled,
        paramEditorSeekPlayheadEnabled: s.paramEditorSeekPlayheadEnabled,
        pitchSnapEnabled: s.pitchSnapEnabled,
        pitchSnapUnit: s.pitchSnapUnit === "midi_note" ? "semitone" : s.pitchSnapUnit,
        projectScale: effectiveProjectScale,
        /** Tempo Map 感知：按帧时刻解析生效音阶。 */
        scaleAtSec: projectScaleAtSec,
        pitchSnapToleranceCents: s.pitchSnapToleranceCents,
        midiSnapPitchAtSec,
        keybindingMap: mergedKeybindings,
        onEditAction: stableEditAction,
        dragDirection: activeDragDirection,
        onCycleDragDirection: useCallback(
            (tool: "select" | "draw" | "vibrato") => {
                dispatch(cycleDragDirection(tool));
                void dispatch(persistUiSettings());
            },
            [dispatch],
        ),
        edgeSmoothnessPercent: s.edgeSmoothnessPercent,
        onMorphOverlayChange: setParamMorphOverlays,
        currentParamRange,
        onPitchSnapGestureActiveChange: useCallback((active: boolean) => {
            setSnapGestureActive(active);
        }, []),
        paramValuePopupEnabled: s.showParamValuePopup,
        onParamValuePreviewChange: publishParamValuePreview,
    });
    const beginParamBlockMorphRef = useRef(interactions.beginParamBlockMorph);
    beginParamBlockMorphRef.current = interactions.beginParamBlockMorph;

    // 参数数据更新后重算当前悬停浮窗：键盘平移参数线（"=" / "-" / "]" / "["
    // 及其 Shift/Ctrl 变体）、撤销/重做、远端写入都只更新 paramView 数据，
    // 不会触发 pointermove —— 悬停值是 pointermove 时的快照，若不在此重算，
    // 浮窗会一直显示旧值直到用户再次移动鼠标。声明顺序在 paramViewRef 同步
    // effect（上方）之后，重算读到的是本次渲染的最新数据。
    // refreshParamValuePreview 先解构出稳定引用：直接依赖 interactions 对象
    // 会让 effect 每次渲染都触发（setState 新对象 → 无限重渲染）。
    const { refreshParamValuePreview } = interactions;
    useEffect(() => {
        refreshParamValuePreview();
    }, [paramView, refreshParamValuePreview]);

    // 滚动容器与轴列的输入接线（原生 scroll 采纳、滚动条滚轮/翻页、标尺滚轮、
    // 轴列两个交互 hook、工具模式的光标与右键菜单复位）整块在
    // `usePianoRollScrollerWiring` 里（见该文件头）。调用点留在原位：轴列两个 hook
    // 的状态槽与 effect 顺序取决于这个位置。
    const {
        onScrollerScroll,
        attachVerticalScrollbarTrack,
        attachHorizontalScrollbarTrack,
        handleRulerWheel,
    } = usePianoRollScrollerWiring({
        s,
        dispatch,
        editParam,
        scrollerRef,
        axisWrapRef,
        hScrollbarTrackRef,
        vScrollbarTrackRef,
        viewSizeRef,
        hostRef,
        lastMirroredScrollLeftRef,
        lastMirroredScrollTopRef,
        timelineSyncApplyingRef,
        syncScrollLeftRef,
        pitchViewRef,
        paramViewsRef,
        paramAxisDirectionsRef,
        editParamAxisDirection,
        processorParamsRef,
        processorParams,
        invalidate,
        clampViewport,
        getCurrentViewportForScrollbar,
        yToValue,
        setPitchView,
        setParamViewport,
        syncVerticalScrollbarForViewport,
        syncScrollLeft,
        formatParamValuePreview,
        interactions,
        horizontalZoomKb,
        scrollHorizontalKb,
        pianoKeysVerticalScrollKb,
        pianoKeysVerticalZoomKb,
        setCanvasCursor,
        setCtxMenu,
        setAxisValuePreview,
    });

    // 同步数据加载状态到 interaction 切片。状态栏只订阅该字段的派生子集，
    // 不会因整片 interaction 变化而重渲染；独立窗口的发布经桥复制到主窗口。
    //
    // 按**窗体 id** 记账：参数编辑器可以多开，共用一个 boolean 会让一个实例卸载时
    // 抹掉另一个实例的状态。
    const loadingPublisherId = dockFormId ?? "param-editor";
    useEffect(() => {
        dispatch(setPianoRollLoading({ publisherId: loadingPublisherId, loading: isLoading }));
    }, [dispatch, isLoading, loadingPublisherId]);

    // 卸载时注销（否则本实例的最后状态会永远粘住，状态栏再也不会收起）。
    useEffect(
        () => () => {
            dispatch(clearPianoRollLoading(loadingPublisherId));
        },
        [dispatch, loadingPublisherId],
    );

    // 编辑命令（全选、命令分发、剪贴板键盘与外部同步接线）整块在
    // `usePianoRollEditCommands` 里（见该文件头）。
    /**
     * 曲线被参数命令改写之后，pitch 块的持久化中心已经过期。
     *
     * 只清 `value` 并按**布局变更**提交（checkpoint=false）：用户撤销一次就回到
     * 曲线命令之前，不会被"清中心"多插一个撤销步。
     *
     * 【名字说的是「清中心」，不是「刷新显示值」】旧名 `refreshParamBlockValuesAfterParamEdit`
     * 让人以为它只重算显示，于是很容易被当成纯刷新调用 —— 它其实会写一次编辑集。
     */
    const clearStaleBlockCentersAfterParamEdit = useCallback(
        (_op: string) => {
            if (editParam !== "pitch") return;
            const state = paramBlockStateRef.current;
            if (state.editSet.blocks.length === 0) return;
            const next = clearParamBlockValues(state);
            if (next === state) return;
            setParamBlockState(next);
            void blockPersistence.commit(next, false).catch(() => undefined);
            bumpRefreshToken();
            invalidate();
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps -- blockPersistence 是稳定 facade；只读其 commit。
        [bumpRefreshToken, editParam, invalidate],
    );
    const { selectAllParamRange, handleEditOp } = usePianoRollEditCommands({
        activeVibratoPresetId,
        bumpRefreshToken,
        clipboardRef,
        currentParamDefaultValue,
        currentParamQuantizeUnit,
        currentParamRange,
        dispatch,
        dynamicProjectSec,
        paramBlockToolActive,
        paramBlockSelectAllRanges: () => {
            const view = paramBlockViewRef.current;
            return view === null ? null : selectAllParamBlockRanges(view.blocks);
        },
        editParam,
        effectiveProjectScale,
        handleEditActionRef,
        invalidate,
        midiDialogOpenParamsRef,
        midiDialogSourceRef,
        openVibratoDialog,
        paramView,
        paramViewRef,
        pitchEnabled,
        processorParamsRef,
        projectScaleAtSec,
        resolvedVibratoPresets,
        resolveScaleFromToken,
        rootTrackId,
        s,
        scrollerRef,
        selectionRef,
        setClipboardGuid,
        setMidiDialogOpen,
        setMidiDialogSelection,
        setMidiPath,
        setParamView,
        setSelectionUi,
        store,
        vibratoBaseline,
        onParamEditApplied: clearStaleBlockCentersAfterParamEdit,
    });

    // Dispatch helper: context menu dialog ops → open MenuBar dialogs.
    // 独立窗口没有 MenuBar；对话框宿主在主窗口，因此以 main 为目标经桥发送。
    const openEditDialog = useCallback((dialog: string) => {
        emitWindowEvent("main", "hifi:openEditDialog", { dialog });
    }, []);

    const [pitchMidiExportDraft, setPitchMidiExportDraft] = useState<PitchMidiExportDraft | null>(
        null,
    );

    // 以选区为作用域的动作（提取/套用颤音、另存为音高参考、导出 MIDI）整块在
    // `usePianoRollSelectionActions` 里（见该文件头）。调用点留在原位：这几个回调的
    // 引用身份决定 `vibratoApplyTarget` 是否稳定。
    const { vibratoApplyTarget, handleSaveAsPitchRef, handleExportMidiFromEditor } =
        usePianoRollSelectionActions({
            currentParamRange,
            dispatch,
            editParam,
            handleEditOp,
            paramView,
            rootTrackId,
            s,
            selectAllParamRange,
            selectionRef,
            setPitchMidiExportDraft,
            t,
        });

    // Pitch Snap 设置弹窗状态
    const [pitchSnapOpen, setPitchSnapOpen] = useState(false);

    /**
     * 块层是否绘制：唯一派生点是 isParamBlockLayerVisible；面板要的是「现在画不画」。
     *
     * 【必须与参数线同生共死】块是参数线的附属产物。`pitchEnabled` 现在表示
     * 「当前参数线是否允许展示」（覆盖 Compose 门禁的共振峰/气声/张力等，
     * 不再只针对音高），作为第三根轴传进同一个派生函数 —— 当前参数线不画
     * （例如 Compose 关闭时的音高/共振峰），即使处于块选择模式或开了常显，
     * 块层也必须为空。
     */
    const alwaysShowParamBlocks = s.alwaysShowParamBlocks;
    const paramBlocksLayerVisible = isParamBlockLayerVisible({
        alwaysShowParamBlocks,
        toolMode: s.toolMode,
        selectToolMode: s.selectToolMode,
        paramLineVisible: pitchEnabled,
    });
    useLayoutEffect(() => {
        kernelDataRef.current.paramBlocksVisible = paramBlocksLayerVisible;
        hostRef.current?.invalidate();
    }, [paramBlocksLayerVisible]);
    /**
     * 显式打破 `paramBlockSpec` 的 memo 缓存。
     *
     * 拖拽快照是 ref：开始拖动写入、松手清空，二者都不会让 memo 重算。
     * 若某次渲染恰好缓存了“快照存在”的无手柄几何，清空 ref 后必须换一个
     * 依赖值才能回到正常派生。
     */
    const [paramBlockStructureTick, setParamBlockStructureTick] = useState(0);
    const bumpParamBlockStructure = useCallback(() => {
        setParamBlockStructureTick((value) => value + 1);
    }, []);
    const {
        state: paramBlockState,
        stateRef: paramBlockStateRef,
        setState: setParamBlockState,
    } = useParamBlockState(EMPTY_PARAM_BLOCK_STATE);
    /** Explicit history jumps only; self commits advance history depth too. */
    const [paramBlockExternalHistoryToken, setParamBlockExternalHistoryToken] = useState(0);
    /** Incremented after every successful parameter-block commit. */
    useEffect(() => {
        const onHistoryJump = () => setParamBlockExternalHistoryToken((value) => value + 1);
        window.addEventListener(HISTORY_JUMP_EVENT, onHistoryJump);
        return () => window.removeEventListener(HISTORY_JUMP_EVENT, onHistoryJump);
    }, []);
    /*
     * 【几何只有一个权威】块视图是 `(clips, editSet, framePeriodMs)` 的纯函数。
     *
     * 它**不落状态**：落下来就有两个写入者（本地合成与后端回读），而回读在手势
     * 期间拿到的是旧几何 —— 屏幕上的块于是逐帧来回跳，切分 / 伸缩也读到过期边界
     * （"切分点离边缘太近"）。派生值只该被现算。
     */
    const paramBlockSourceClipsLive = useMemo(
        () => paramBlockClips.map(toParamBlockSourceClip),
        [paramBlockClips],
    );
    /*
     * 【手势期间冻结块几何】块是参数线的分段，两者必须同源。而手势期间 clip 只做
     * Redux 乐观更新、参数线要等落库才重取 —— 不冻结就会出现"块跟着 Clip 走、
     * 线原地不动"（块从曲线上滑走）。
     *
     * 快照来自 interaction.clipGeometryPreview：它在**任何乐观写入之前**建立，
     * 并经 detachBridge 复制到独立窗口；松手后由 end action 统一清空，块层在
     * 下一帧跟上权威几何 —— 与 Clip 图层换新同步，只有一次跳变。
     */
    const frozenGestureClips = useAppSelector(selectClipGeometryPreviewClips);
    useEffect(() => {
        // 块层换了一份几何 ⇒ 必须重绘（宿主不会因为状态变化自己提交帧）。
        invalidate();
    }, [frozenGestureClips, invalidate]);
    const paramBlockSourceClips = useMemo(
        () => resolveParamBlockGeometryClips(paramBlockSourceClipsLive, frozenGestureClips),
        [paramBlockSourceClipsLive, frozenGestureClips],
    );
    const paramBlockView = useMemo<ParamBlockView | null>(
        () =>
            rootTrackId === null
                ? null
                : composeParamBlockView(
                      rootTrackId,
                      paramBlockSourceClips,
                      paramBlockState.editSet,
                      paramBlockState.framePeriodMs,
                  ),
        [
            rootTrackId,
            paramBlockSourceClips,
            paramBlockState.editSet,
            paramBlockState.framePeriodMs,
        ],
    );
    const paramBlockViewRef = useRef<ParamBlockView | null>(paramBlockView);
    useLayoutEffect(() => {
        paramBlockViewRef.current = paramBlockView;
    }, [paramBlockView]);
    const paramBlockEpoch = useMemo<ParamBlockEpoch>(
        () => ({
            rootTrackId,
            param: editParam,
            layoutKey: paramBlockView?.layoutKey ?? null,
            /*
             * 结构令牌取代 revision：revision 前端是内容代次、后端是 CAS 代次，
             * 不可比；而预览只关心「块的形状有没有被第三方改过」。
             */
            structureToken: paramBlockStructureToken(paramBlockState.editSet),
            externalHistoryToken: `${rootTrackId ?? ""}:${paramBlockExternalHistoryToken}`,
            framePeriodMs: paramBlockState.framePeriodMs,
        }),
        [
            rootTrackId,
            editParam,
            paramBlockView?.layoutKey,
            paramBlockState.editSet,
            paramBlockState.framePeriodMs,
            paramBlockExternalHistoryToken,
        ],
    );
    const paramBlockEpochRef = useLatestRef(paramBlockEpoch);
    /** Clip snapshot used by editing functions to split/merge source spans. */
    const paramBlockSourceClipsRef = useRef(paramBlockSourceClips);
    useLayoutEffect(() => {
        paramBlockSourceClipsRef.current = paramBlockSourceClips;
    }, [paramBlockSourceClips]);
    /** Recompose from the live edit set, never a stale view ref. */
    const composeParamBlockViewNow = useCallback((): ParamBlockView | null => {
        if (rootTrackId === null) return null;
        const state = paramBlockStateRef.current;
        return composeParamBlockView(
            rootTrackId,
            paramBlockSourceClipsRef.current,
            state.editSet,
            state.framePeriodMs,
        );
    }, [paramBlockSourceClipsRef, paramBlockStateRef, rootTrackId]);

    /** Logical ids fully covered by the current selection, from live geometry. */
    const selectedParamBlockIdsNow = useCallback((): string[] => {
        const view = composeParamBlockViewNow();
        if (view === null) return [];
        return paramBlockIdsInSelection(
            view.blocks.map((block) => ({
                id: block.id,
                ...(block.userBlockId === undefined ? {} : { userBlockId: block.userBlockId }),
                startFrame: block.startFrame,
                endFrameExclusive: block.endFrameExclusive,
            })),
            selectionRef.current,
        );
    }, [composeParamBlockViewNow, selectionRef]);

    /*
     * 块选择不是第二份状态：selectedParamBlockIds 由 selectionUi 在块层投影派生。
     */
    /*
     * 块的纵向几何与拖动位移都在宿主里按实时值域计算；这里不再保留
     * “视口版本号 / 拖动位移”两份 React 状态，避免出现视觉与命中各自刷新。
     */
    /*
     * 【没有 warning 通道】块动作的前置条件（选了几个、是不是编组块、有没有
     * 可还原的区间）都是**瞬时状态**：菜单已经置灰，用户再点一下就变。为它们
     * 弹一条要读三秒的提示，等于把"当前选择还不满足条件"说成了一次错误。
     * 只有真正的失败 —— 后端拒绝、IPC 异常 —— 才进状态栏，且必须是
     * `tone: "danger"` + 后端原文 tooltip（见下方的 `publishParamBlockFeedback`）。
     */
    const [paramBlockContextMenu, setParamBlockContextMenu] = useState<{
        x: number;
        y: number;
    } | null>(null);
    /*
     * 【一个根只有一个权威】根切换后，旧根的 editSet / 选择 / 删除快照绝不能
     * 进入新根。持久化钩子的 ready 判据是 rootTrackId + state.rootTrackId，
     * 因此这里必须同步清空 state；否则第一次按 S 会把 A 根的编辑集提交到 B 根。
     *
     * projectEpoch 目前没有独立字段：打开工程时根轨道几乎总会变化；若未来加入
     * 工程代次，把它拼进 authorityKey 即可，不影响其余逻辑。
     */
    const rootTrackIdRef = useLatestRef(rootTrackId);
    const paramBlockAuthorityKey = rootTrackId ?? "";
    const lastParamBlockAuthorityRef = useRef(paramBlockAuthorityKey);
    useEffect(() => {
        // 外部布局 / 历史变化后，右键菜单里的旧块快照已不再可信。
        setParamBlockContextMenu(null);
    }, [
        paramBlockEpoch.layoutKey,
        paramBlockEpoch.externalHistoryToken,
        paramBlockEpoch.rootTrackId,
    ]);
    useEffect(() => {
        // Any external epoch change must not leave a guide from the old view.
        clearParamBlockSnapHighlight();
    }, [
        paramBlockEpoch.layoutKey,
        paramBlockEpoch.externalHistoryToken,
        paramBlockEpoch.rootTrackId,
    ]);
    useEffect(() => {
        // Undo/redo can invalidate a live preview even when no drag snapshot
        // exists anymore. Clear the override as well as the interaction curve.
        clearLiveEditOverride();
        paramBlockInteractionCurveRef.current = null;
        if (
            liveEditActiveRef.current &&
            paramBlockDragActivityRef.current.pointerGestureToken === null &&
            paramBlockDragActivityRef.current.pendingCommits === 0 &&
            paramBlockDragCommitRef.current === null
        ) {
            liveEditActiveRef.current = false;
        }
    }, [
        paramBlockExternalHistoryToken,
        clearLiveEditOverride,
        liveEditActiveRef,
        paramBlockDragCommitRef,
        paramBlockInteractionCurveRef,
    ]);
    useEffect(() => {
        const clear = () => clearParamBlockSnapHighlight();
        const onVisibility = () => {
            if (document.visibilityState === "hidden") clear();
        };
        window.addEventListener("blur", clear);
        document.addEventListener("visibilitychange", onVisibility);
        return () => {
            window.removeEventListener("blur", clear);
            document.removeEventListener("visibilitychange", onVisibility);
        };
    }, []);
    /**
     * The only writer for parameter-block selection.
     *
     * Keeping selectionRef and selectionUi in one function removes the window
     * where a command reads the ref while the UI still shows the old range (or
     * vice versa). It also keeps session.paramSelectionActive in sync for
     * immediate Ctrl+C / Ctrl+X after a block click.
     */
    const setParamBlockSelection = useCallback(
        (next: ParamSelection | null) => {
            selectionRef.current = next;
            setSelectionUi(next);
            dispatch(setParamSelectionActive(next !== null));
            invalidate();
        },
        [dispatch, invalidate, selectionRef, setSelectionUi],
    );
    useEffect(() => {
        if (lastParamBlockAuthorityRef.current === paramBlockAuthorityKey) return;
        lastParamBlockAuthorityRef.current = paramBlockAuthorityKey;
        setParamBlockState(EMPTY_PARAM_BLOCK_STATE);
        paramBlockVisualTransactionRef.current = null;
        paramBlockResizeRef.current = null;
        paramBlockAnchorRef.current = null;
        setParamBlockSelection(null);
        setParamBlockContextMenu(null);
    }, [paramBlockAuthorityKey, setParamBlockSelection, setParamBlockState]);
    const clearParamBlockSelection = useCallback(() => {
        paramBlockAnchorRef.current = null;
        setParamBlockSelection(null);
        setParamBlockContextMenu(null);
    }, [setParamBlockSelection]);
    const previousBlockToolActiveRef = useRef(paramBlockToolActive);
    useEffect(() => {
        if (previousBlockToolActiveRef.current === paramBlockToolActive) return;
        previousBlockToolActiveRef.current = paramBlockToolActive;
        setParamBlockContextMenu(null);
        /*
         * 选区属于参数编辑器，不随工具切换消失。进入参数块选择模式时把自由选区
         * 规整到被碰到的逻辑块；离开只关闭块菜单，块高亮由工具门控隐藏。
         */
        if (paramBlockToolActive) {
            const next = expandParamBlockSelection(
                paramBlockViewRef.current?.blocks ?? [],
                selectionRef.current,
            );
            if (next.length > 0) {
                setParamBlockSelection(next);
            }
        }
        invalidate();
    }, [invalidate, paramBlockToolActive, selectionRef, setParamBlockSelection]);
    const toggleAlwaysShowParamBlocks = useCallback(() => {
        dispatch(toggleAlwaysShowParamBlocksAction());
        void dispatch(persistUiSettings());
    }, [dispatch]);
    /** Per-session auto-analysis attempts; manual refresh is never blocked. */
    const autoAnalysisAttemptsRef = useRef<Set<string>>(new Set());
    /** 上一轮"有音节区间"的 Clip 集合；用于发现分析结果被意外清空。 */
    const analyzedClipIdsRef = useRef<Set<string>>(new Set());
    const autoAnalysisQueueRef = useRef(createSyllableAnalysisQueue());
    const autoAnalysisRootRef = useRef<string | null>(null);
    useEffect(() => {
        autoAnalysisRootRef.current = paramBlocksLayerVisible && pitchEnabled ? rootTrackId : null;
        return () => {
            if (autoAnalysisRootRef.current !== null) publishBlockAnalysisProgress(null);
            autoAnalysisRootRef.current = null;
        };
    }, [paramBlocksLayerVisible, pitchEnabled, rootTrackId]);
    /*
     * 层关闭 / 切根 = 取消在飞分析。
     *
     * 【为什么不能只靠"下一次不再发"】GAME 是注意力图推理，一次可能跑十几秒；
     * 用户关掉块层之后，后台还在为一条看不见的 Clip 烧 GPU，而这期间任何新
     * 编辑都要排在它后面。取消让"关掉"真的是关掉。
     */
    useEffect(() => {
        return () => {
            void timelineApi.cancelClipSyllableAnalysis();
        };
    }, [paramBlocksLayerVisible, rootTrackId]);
    /** Geometry/window changes create a fresh request key; stale results stay visible. */
    useEffect(() => {
        const current = new Set(paramBlockSyllableSpans.keys());
        for (const clipId of analyzedClipIdsRef.current) {
            if (!current.has(clipId)) autoAnalysisAttemptsRef.current.delete(clipId);
        }
        analyzedClipIdsRef.current = current;
    }, [paramBlockSyllableSpans]);
    /**
     * 历史位置镜像。块编辑的 persist 写入会打后端撤销点，但 React 的
     * `paramBlockState` 不会自动回读；只在历史深度变化时 reload，避免普通
     * 重渲染或拖动中的每次进度提交都发一轮 IPC。
     */
    const blockPersistence = useParamBlockPersistence({
        rootTrackId,
        // 块层在画 = 块选择模式或常显设置开着；两者都由 isParamBlockLayerVisible 派生。
        enabled: paramBlocksLayerVisible,
        onCommitted: () => {
            dispatch(markProjectEdited());
        },
        /*
         * 只跟历史位置走。clip 几何不进这个键：块视图是派生的，clip 一变就
         * 自动跟上；把它拼进来会让一次 Clip 拖动每帧发一轮回读，而那时的回包
         * 带的是旧几何 —— 闪烁就是这么来的。
         */
        historyKey: `${s.historyUndoDepth}:${s.historyRedoDepth}`,
        state: paramBlockState,
        setState: setParamBlockState,
        /* 写入失败按**类别**反馈：rejected / conflict / transport / silent。 */
        onWriteError: (failure, error) => {
            publishParamBlockWriteFailure({ failure, error, tf });
        },
        /*
         * 【只挡参数块手势】deferral 的唯一职责是保护**正在进行中的本地编辑集**
         * ——块拖动 / 过渡手柄逐帧改它，回包此刻落地会把预览打断。
         *
         * 时间轴内核手势（移动 / 裁剪 / Slip / 淡化 / 增益）**不算**：它不改编辑集，
         * 而几何早已是派生值（回包不携带几何，也就无从"带回旧几何"）。反过来把
         * 它挡掉是有害的 —— 撤销之后、手势仍在进行时权威编辑集回不来，镜像留在
         * 旧代次，下一次块编辑必定被 CAS 拒绝（"点了没反应"）。
         */
        deferReadback: () =>
            paramBlockDragActivityRef.current.pointerGestureToken !== null ||
            paramBlockDragActivityRef.current.pendingCommits > 0,
    });
    /*
     * 过渡提交拆在专用 hook 里：布局、曲线补丁、权威 watermark 与视觉预览
     * 归属必须一起处理，集中在一处避免再次漏传 authority。
     */
    const { persistBlockTransition, persistPitchTransitionCurve } =
        useParamBlockTransitionPersistence({
            rootTrackId,
            editParam,
            blockPersistence,
            paramBlockStateRef,
            paramBlockViewRef,
            paramBlockSourceClipsRef,
            paramViewRef,
            setParamBlockState,
            setParamView,
            onParamCommitSucceeded,
            bumpRefreshToken,
            invalidate,
            stampCurveCommit: ({ segments, authority }) => {
                const tx = paramBlockVisualTransactionRef.current;
                if (tx === null) return;
                tx.curveRevisionAtStart = authority?.expectedCurveRevision;
                // 回包里的新代次由 stampCurveCommitted 在提交成功后补上。
                tx.curveRevisionCommitted = undefined;
                tx.authorityRequestSeqAtCommit = getAuthorityWatermark().issuedRequestSeq;
                tx.committedSegments = segments;
            },
            stampCurveCommitted: (curveRevision) => {
                const tx = paramBlockVisualTransactionRef.current;
                if (tx === null) return;
                tx.curveRevisionCommitted = curveRevision;
            },
            onLocalStructureCommitted: (edits) => {
                paramBlockVisualTransactionRef.current = adoptParamBlockVisualStructureAfterEdits(
                    paramBlockVisualTransactionRef.current,
                    edits,
                );
            },
        });

    /**
     * The one exit door for every visual preview.
     *
     * Structural commands, history jumps, layout changes and handoff timeouts
     * all come through here. Clearing all refs together is deliberate: a
     * surviving interaction curve outranks `paramView` forever after this point.
     */
    const invalidateParamBlockVisualPreviews = useCallback(
        (reason: "structure" | "history" | "layout" | "timeout" | "error") => {
            const activity = paramBlockDragActivityRef.current;
            const hadVisual =
                paramBlockVisualTransactionRef.current !== null ||
                paramBlockResizeRef.current !== null ||
                paramBlockCreateCommitRef.current !== null ||
                paramBlockDragSnapshotRef.current !== null ||
                paramBlockDragCommitRef.current !== null ||
                paramBlockInteractionCurveRef.current !== null ||
                paramBlockActiveGestureTokenRef.current !== null;
            paramBlockVisualTransactionRef.current = null;
            paramBlockResizeRef.current = null;
            paramBlockCreateCommitRef.current = null;
            paramBlockDragSnapshotRef.current = null;
            paramBlockDragCommitRef.current = null;
            paramBlockInteractionCurveRef.current = null;
            paramBlockActiveGestureTokenRef.current = null;
            activity.pointerGestureToken = null;
            if (paramBlockCreateReleaseRafRef.current !== null) {
                cancelAnimationFrame(paramBlockCreateReleaseRafRef.current);
                paramBlockCreateReleaseRafRef.current = null;
            }
            if (paramBlockDragCommitReleaseRafRef.current !== null) {
                cancelAnimationFrame(paramBlockDragCommitReleaseRafRef.current);
                paramBlockDragCommitReleaseRafRef.current = null;
            }
            if (liveEditActiveRef) {
                liveEditActiveRef.current = activity.pendingCommits > 0;
            }
            clearLiveEditOverride();
            const pvNow = paramViewRef.current;
            if (pvNow !== null) resetLiveEditPreview(pvNow);
            clearParamBlockSnapHighlight();
            if (hadVisual) bumpParamBlockStructure();
            invalidate();
            void reason;
        },
        [
            bumpParamBlockStructure,
            clearLiveEditOverride,
            invalidate,
            liveEditActiveRef,
            paramViewRef,
            resetLiveEditPreview,
        ],
    );

    /*
     * 外部 epoch 变化（Clip 编辑 / 撤销 / 根切换 / 参数窗口变化）必须在绘制前
     * 撤下所有视觉事务。清理放在 layout effect（早于 paint），所以不会先闪一帧。
     */
    useLayoutEffect(() => {
        const tx = paramBlockVisualTransactionRef.current;
        const txMismatch =
            tx !== null &&
            !isParamBlockVisualEpochCurrent({
                epoch: tx.epoch,
                current: paramBlockEpoch,
            });
        const dragSnapshot = paramBlockDragSnapshotRef.current;
        const dragMismatch =
            dragSnapshot !== null &&
            !isParamBlockVisualEpochCurrent({
                epoch: dragSnapshot.epoch,
                current: paramBlockEpoch,
            });
        const resizing = paramBlockResizeRef.current;
        const resizeMismatch =
            resizing?.epoch !== undefined &&
            !isParamBlockVisualEpochCurrent({
                epoch: resizing.epoch,
                current: paramBlockEpoch,
            });
        if (!txMismatch && !dragMismatch && !resizeMismatch) return;
        invalidateParamBlockVisualPreviews("layout");
    }, [invalidateParamBlockVisualPreviews, paramBlockEpoch]);
    /*
     * 持久化合并不在组件状态里：从工程参数读取，写入时走带撤销点的命令。
     * 只在根轨道切换 / 历史推进时刷新；拖动块本身不触发网络请求。
     */
    useEffect(() => {
        if (!rootTrackId) return;
        /*
         * 自动音节分析只在「块层真的在画」时跑：块是参数线上按音节切出来的段，
         * 没有分析结果就没有块。图层可见 = 常显设置开着，或当前就是块选择模式。
         * 分析会跑模型推理，所以这是「常开图层」唯一的代价 —— 也是它默认关闭的理由。
         */
        const blocksEnabled = paramBlocksLayerVisible && blockPersistence.ready;
        /*
         * 这里不再维护 `cancelled`：分析请求一旦发出，后端会落盘结果。
         * 若在依赖变化 / 卸载时直接丢弃 Promise，下一次挂载读到的旧快照会
         * 永远把这条 Clip 判为“未分析”。结果始终参与刷新；只以本地编辑代次
         * 防止覆盖用户刚提交的块编辑。
         */
        /*
         * 只分析**当前根轨道组**内的音频 Clip。`s.clips` 是整个工程；
         * 用它兜底会让未开启 Compose 的其它轨道提前跑 GAME。根轨道也不
         * 携带 Compose 时直接不分析：块是音高编辑的一部分，不能为一个
         * 不参与合成的轨道凭空消耗模型推理。
         */
        const { clips: audioClips, keysByClipId: staleKeys } = paramBlockStaleAnalysisCandidates({
            clips: blocksEnabled && pitchEnabled ? paramBlockClips : [],
            rootTrackId,
            framePeriodMs: paramBlockView?.framePeriodMs ?? 5,
            attemptedKeys: autoAnalysisAttemptsRef.current,
        });
        for (const key of staleKeys.values()) autoAnalysisAttemptsRef.current.add(key);
        if (audioClips.length === 0) return;
        void autoAnalysisQueueRef.current
            .runBatch({
                clips: audioClips,
                shouldStart: () => autoAnalysisRootRef.current === rootTrackId,
                onSkipped: (clip) => {
                    const key = staleKeys.get(clip.id);
                    if (key !== undefined) autoAnalysisAttemptsRef.current.delete(key);
                },
                onStart: (clips) =>
                    publishBlockAnalysisProgress({
                        active: true,
                        clipId: "",
                        clipName: "",
                        progress: 0,
                        stage: "queued",
                        algorithm: "game",
                        message: null,
                        completedClips: 0,
                        totalClips: clips.length,
                    }),
                analyze: async (clips) => {
                    const results = await timelineApi.analyzeClipSyllablesBatch(
                        clips.map((clip) => clip.id),
                    );
                    const clipsById = new Map(clips.map((clip) => [clip.id, clip]));
                    for (const result of results) {
                        const clip = clipsById.get(result.clipId);
                        if (clip === undefined) continue;
                        dispatch(
                            applyClipSyllableAnalysis({
                                ...result,
                                sourcePath: clip.sourcePath,
                            }),
                        );
                        // 几何是派生的：分析回填只要重读一次编辑集，块就会自己长出来。
                        if (result.rootTrackId) blockPersistence.receive(result.rootTrackId);
                    }
                    return results;
                },
            })
            .then((results) => {
                if (autoAnalysisRootRef.current === rootTrackId) publishBlockAnalysisProgress(null);
                for (const result of results) {
                    // 【只有真失败才清“已尝试”标记】`analyzed:false` 且无 `error` 是
                    // 一次**成功**的空分析（这个窗口里没有浊音音符）——它的请求键
                    // 没变，立刻重试只会拿到同一个空结果，于是无限重放（现场：52
                    // 条里 39 条空转 9 分钟，状态栏一直停在「音符块分析」）。
                    // 带 error 的才是失败（取消 / 身份过期 / 模型不可用），值得重试。
                    if (shouldRetrySyllableAnalysis(result)) {
                        const key = staleKeys.get(result.clipId);
                        if (key !== undefined) autoAnalysisAttemptsRef.current.delete(key);
                    }
                }
            });
        // eslint-disable-next-line react-hooks/exhaustive-deps -- blockPersistence 是稳定 facade；依赖其具体方法。
    }, [
        bumpRefreshToken,
        dispatch,
        paramBlockClips,
        paramBlockSyllableSpans,
        paramBlocksLayerVisible,
        pitchEnabled,
        rootTrackId,
        s.paramsEpoch,
        blockPersistence.ready,
        blockPersistence.receive,
    ]);
    const requireBlockPersistenceReady = useCallback((): boolean => {
        if (blockPersistence.ready) return true;
        publishParamBlockFeedback({
            text: tf("status_param_block_not_ready"),
            tone: "warning",
            holdMs: 5000,
        });
        return false;
    }, [blockPersistence.ready, tf]);
    const persistParamBlockEdits = useCallback(
        (state: ParamBlockState) => {
            void blockPersistence.persist(state);
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps -- blockPersistence 是稳定 facade；只读其 persist 方法。
        [blockPersistence.persist],
    );
    /*
     * 【块层没在画时，块的面板管线**不跑**】
     *
     * 这是本文件里唯一一处"按可见性裁剪工作量"的地方，而它必须存在：块层的
     * 物化与取值是 O(块数) 的，一条 115 s / 4000 枚音符的 MIDI Take 就是 4000 个
     * 块 —— 而默认设置下块层**根本不可见**（`alwaysShowParamBlocks` 缺省 false，
     * 块选择子模式也没进）。也就是说用户在时间轴上按住 Alt 做 Slip 时，参数编辑器
     * 每帧都在为一张不存在的图算 4000 个块的值。
     *
     * 判据与绘制判据**同一个**（`isParamBlockLayerVisible`）：能看见块 ⇔ 需要块的
     * 值。合成（`composeParamBlockView`）不在这里裁剪 —— 它是块层的几何真值，
     * `curveOwned`、布局键与编辑命令都要读它；被裁剪的只是"把几何翻成画布值"
     * 这一步。
     */
    /** Panel blocks = derived view + current parameter curve. */
    const paramBlocksForPanel = useMemo(
        () =>
            paramBlocksLayerVisible
                ? materializeParamBlocks({ rootTrackId: rootTrackId ?? "", view: paramBlockView })
                : NO_PARAM_BLOCKS,
        [paramBlocksLayerVisible, rootTrackId, paramBlockView],
    );
    const paramBlocksForPanelRef =
        useRef<ReturnType<typeof materializeParamBlocks>>(paramBlocksForPanel);
    useLayoutEffect(() => {
        paramBlocksForPanelRef.current = paramBlocksForPanel;
    }, [paramBlocksForPanel]);
    const paramBlocksWithValues = useMemo(() => {
        if (!paramBlocksLayerVisible) return NO_PARAM_BLOCKS;
        const cacheKey = `${rootTrackId ?? ""}|${editParam}`;
        const previousValues =
            paramBlockValueCacheKeyRef.current === cacheKey
                ? paramBlockValueCacheRef.current
                : undefined;
        // Fallbacks are display-only; never borrow the viewport midpoint.
        return resolveParamBlockPanelValues({
            blocks: paramBlocksForPanel,
            param: editParam,
            paramView,
            fallbackValue: 0,
            previousValues,
            allowFallback: false,
            currentParamDefaultValue,
        });
    }, [
        currentParamDefaultValue,
        editParam,
        paramBlocksForPanel,
        paramBlocksLayerVisible,
        paramView,
        rootTrackId,
    ]);
    useLayoutEffect(() => {
        /*
         * 块层没在画时**不动**这份缓存：它在 Slip 期间是块高的唯一连续性来源，
         * 而"看不见"不等于"值作废"。清空会让下次打开块层时整片块闪一帧。
         */
        if (!paramBlocksLayerVisible) return;
        const cacheKey = `${rootTrackId ?? ""}|${editParam}`;
        const currentIds = new Set(paramBlocksForPanel.map((block) => logicalBlockKey(block)));
        const next = new Map<string, ParamBlockCachedValue>();
        if (paramBlockValueCacheKeyRef.current === cacheKey) {
            for (const [id, cached] of paramBlockValueCacheRef.current) {
                if (currentIds.has(id) && Number.isFinite(cached.value)) {
                    next.set(id, cached);
                }
            }
        }
        for (const block of paramBlocksWithValues) {
            if (
                currentIds.has(block.id) &&
                block.averageValue !== null &&
                Number.isFinite(block.averageValue)
            ) {
                next.set(logicalBlockKey(block), {
                    value: block.averageValue,
                    startSec: block.startSec,
                    endSec: block.endSec,
                });
            }
        }
        paramBlockValueCacheKeyRef.current = cacheKey;
        paramBlockValueCacheRef.current = next;
    }, [
        editParam,
        paramBlocksForPanel,
        paramBlocksLayerVisible,
        paramBlocksWithValues,
        rootTrackId,
    ]);
    const paramBlocksWithValuesRef = useRef(paramBlocksWithValues);
    useLayoutEffect(() => {
        paramBlocksWithValuesRef.current = paramBlocksWithValues;
    }, [paramBlocksWithValues]);
    /** 块选区 = 参数选区在块层的投影；多 run 逻辑块的全部片段都参与。 */
    const selectionFrameBlocks = useMemo(() => {
        /*
         * 视图的帧周期才是当前渲染 / 命中使用的周期；用 state 的周期会在
         * 视图切换后的一个提交间隙里把选区投影偏一帧。回退到 state 只覆盖
         * 首次尚未合成视图的启动帧。
         */
        const framePeriodMs = paramBlockView?.framePeriodMs ?? paramBlockState.framePeriodMs;
        return paramBlocksWithValues.map((block) => ({
            id: block.id,
            ...(block.userBlockId === undefined ? {} : { userBlockId: block.userBlockId }),
            startFrame: Math.round((block.startSec * 1000) / Math.max(0.1, framePeriodMs)),
            endFrameExclusive: Math.round((block.endSec * 1000) / Math.max(0.1, framePeriodMs)),
        }));
    }, [paramBlocksWithValues, paramBlockState.framePeriodMs, paramBlockView?.framePeriodMs]);
    const selectedParamBlockIds = useMemo(
        () =>
            paramBlockToolActive ? paramBlockIdsInSelection(selectionFrameBlocks, selectionUi) : [],
        [paramBlockToolActive, selectionFrameBlocks, selectionUi],
    );
    useEffect(() => {
        if (!paramBlockToolActive || selectionUi === null) return;
        if (paramBlockAnchorRef.current !== null) return;
        const ids = paramBlockIdsInSelection(selectionFrameBlocks, selectionUi);
        const first = selectionFrameBlocks.find((block) => ids.includes(logicalBlockId(block)));
        if (first !== undefined) {
            paramBlockAnchorRef.current = {
                blockId: logicalBlockId(first),
                frame: first.startFrame,
            };
        }
    }, [paramBlockToolActive, selectionFrameBlocks, selectionUi]);
    const activeSelectedParamBlockIds = selectedParamBlockIds;
    const bounds = getParamValueBoundsForScrollbar(editParam);
    const paramBlockSpecColors = useMemo<ParamBlockSpecColors>(
        () => ({
            borderRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(124,198,236,0.95)" : "rgba(31,103,160,0.95)",
                ),
            ),
            transitionRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(219,246,255,0.92)" : "rgba(0,94,156,0.90)",
                ),
            ),
            selectedRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(210,242,255,1)" : "rgba(0,72,128,1)",
                ),
            ),
            groupedRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(124,198,236,0.95)" : "rgba(31,103,160,0.95)",
                ),
            ),
            labelRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(244,251,255,0.92)" : "rgba(235,247,255,0.92)",
                ),
            ),
            selectedLabelRgba: parseRgbaColor(normalizeCssColor("rgba(255,255,255,1)")),
            fillRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(57,111,145,0.90)" : "rgba(107,158,192,0.84)",
                ),
            ),
            selectedFillRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(49,132,180,0.98)" : "rgba(54,132,184,0.96)",
                ),
            ),
            groupedFillRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(57,111,145,0.90)" : "rgba(107,158,192,0.84)",
                ),
            ),
            topHighlightRgba: parseRgbaColor(
                normalizeCssColor(
                    themeMode === "dark" ? "rgba(255,255,255,0.11)" : "rgba(255,255,255,0.20)",
                ),
            ),
            cornerRadiusPx: 2,
            topHighlightPx: 1,
        }),
        [themeMode],
    );
    const selectedParamBlockIdSet = useMemo(
        () => new Set(activeSelectedParamBlockIds),
        [activeSelectedParamBlockIds],
    );
    /**
     * 渲染用的块选中集合。
     *
     * 选区本身跨工具保留（换工具不清空选择，这是既有设计）；但「选中」在画面上是一组
     * **交互 affordance**（高亮填充、过渡手柄、可拖光标）。非块模式下块层只负责显示，
     * 因此这些 affordance 必须关掉 —— 否则用户看到的是「能拖的样子、拖不动的结果」。
     */
    const paramBlockRenderSelectedIds = useMemo(
        () => (paramBlockToolActive ? selectedParamBlockIdSet : EMPTY_BLOCK_ID_SET),
        [paramBlockToolActive, selectedParamBlockIdSet],
    );
    const paramBlockSpecForDragSnapshot = useCallback(
        (snapshot: ParamBlockDragSnapshot): PianoRollParamBlockSpec | null => {
            if (!paramBlocksLayerVisible) return null;
            if (snapshot.blocks.length === 0) return null;
            const draggedById = new Map<string, (typeof snapshot.blocks)[number]>();
            for (const draggedBlock of snapshot.blocks) {
                draggedById.set(draggedBlock.id, draggedBlock);
                if (draggedBlock.userBlockId !== undefined) {
                    draggedById.set(draggedBlock.userBlockId, draggedBlock);
                }
            }
            const blocks: ParamBlockRenderBlock[] = paramBlocksWithValues.map((block) => {
                const dragged = snapshot.ids.has(logicalBlockId(block))
                    ? (draggedById.get(block.id) ??
                      (block.userBlockId === undefined
                          ? undefined
                          : draggedById.get(block.userBlockId)))
                    : undefined;
                return {
                    id: block.id,
                    userBlockId: block.userBlockId,
                    startSec: dragged?.startSec ?? block.startSec,
                    endSec: dragged?.endSec ?? block.endSec,
                    averageValue: dragged?.anchorValue ?? block.averageValue,
                    logicalCenterValue: block.manualValue,
                    frameCenterValue:
                        dragged === undefined
                            ? undefined
                            : (snapshot.frameCenters.get(block.id) ?? null),
                    displayCenterSnapToSemitone:
                        dragged === undefined ? block.manualValue == null : false,
                    selected: dragged !== undefined,
                    grouped: block.kind === "grouped",
                    transitionSec: block.transitionSec,
                    sourceKey: block.sourceKey,
                    centerPolicy: dragged === undefined ? "live" : "locked",
                };
            });
            return buildParamBlockRenderSpec({
                blocks,
                param: editParam,
                valueMin: bounds.min,
                valueMax: bounds.max,
                valueToY: (value, heightPx) => valueToY(editParam, value, heightPx),
                colors: paramBlockSpecColors,
                curveOwned: paramBlockViewRef.current !== null,
            });
        },
        [
            bounds.max,
            bounds.min,
            editParam,
            paramBlockSpecColors,
            paramBlocksLayerVisible,
            paramBlocksWithValues,
            valueToY,
        ],
    );
    useLayoutEffect(() => {
        paramBlockSpecForDragSnapshotRef.current = paramBlockSpecForDragSnapshot;
    }, [paramBlockSpecForDragSnapshot]);
    const publishParamBlockVisualTransaction = useCallback(
        (kind: ParamBlockVisualTransactionKind, spec: PianoRollParamBlockSpec) => {
            const previous = paramBlockVisualTransactionRef.current;
            const sameGesture =
                previous !== null &&
                previous.kind === kind &&
                sameParamBlockEpochLayout(previous.epoch, paramBlockEpochRef.current);
            paramBlockVisualTransactionRef.current = {
                id: sameGesture ? previous.id : ++paramBlockGestureSerialRef.current,
                epoch: paramBlockEpochRef.current,
                kind,
                spec,
                startedAt: sameGesture ? previous.startedAt : performance.now(),
            };
        },
        [paramBlockEpochRef],
    );
    const beginBlockDrag = useCallback(
        (args: ParamBlockDragStart) => {
            const anchorBlock = paramBlocksWithValues.find(
                (block) =>
                    block.id === args.anchorBlockId || logicalBlockId(block) === args.anchorBlockId,
            );
            if (paramBlockResizeRef.current?.blockId === "__create__") {
                paramBlockResizeRef.current = null;
                paramBlockCreateCommitRef.current = null;
                if (paramBlockCreateReleaseRafRef.current !== null)
                    cancelAnimationFrame(paramBlockCreateReleaseRafRef.current);
                paramBlockCreateReleaseRafRef.current = null;
            }
            return beginParamBlockDrag(args, {
                paramView,
                rootTrackId,
                editParam,
                paramBlocksWithValues,
                paramBlockDragActivityRef,
                paramBlockGestureSerialRef,
                paramBlockActiveGestureTokenRef,
                paramBlockDragCommitRef,
                paramBlockDragCommitReleaseRafRef,
                paramBlockInteractionCurveRef,
                paramBlockDragSnapshotRef,
                paramBlockStateRef,
                paramBlockEpoch,
                getCurrentParamBlockEpoch: () => paramBlockEpochRef.current,
                curveOwned: paramBlockViewRef.current !== null,
                paramViewRef,
                liveEditActiveRef,
                applyDenseToLiveEdit,
                resetLiveEditPreview,
                invalidateParamBlockSpec,
                requestWaveformRepaint,
                bumpParamBlockStructure,
                setParamBlockState,
                /*
                 * 曲线补丁与块布局走**同一个事务**：后端每次 `set` 都打一个撤销点，
                 * 分成两次写就会让一次拖拽需要按两次撤销。plan 的 prepare 里既算
                 * 最终编辑集（含 Pitch 块的逻辑中心）也算曲线补丁。
                 *
                 * 【为什么交给 commitPlan 而不是 commit】prepare 会**读基准**
                 * （全分辨率曲线 + 权威代次），它必须和写入在同一个队列槽里；
                 * 冲突时写队列会再调一次 prepare 完成重基。
                 */
                commitBlockWrite: (plan) => blockPersistence.commitPlan(plan),
                getAuthorityWatermark,
                authorityCurveRevision: paramAuthoritySnapshot.curveRevision,
                onParamCommitSucceeded,
                bumpRefreshToken,
                paramValuePopupEnabled: s.showParamValuePopup,
                onParamValuePreviewChange: publishParamValuePreview,
                paintNow: () => hostRef.current?.paintNow(),
                /*
                 * 写入失败已经由持久化层按类别上报过（rejected / conflict /
                 * transport / silent）。这里再发一条只会把分类结果覆盖成一句通用
                 * 红条 —— 只留结构化诊断。
                 */
                onError: (error) => {
                    reportParamBlockWriteFailure({ error, gesture: "drag", rootTrackId });
                },
                snapToggleHeldAt: (event) => {
                    const binding = firstBinding(mergedKeybindings["modifier.clipNoSnap"]);
                    return (
                        binding !== undefined &&
                        !isNoneBinding(binding) &&
                        isModifierActive(binding, event)
                    );
                },
                resolveValueDelta: (startValue, rawDelta, snapToggleActive) => {
                    if (editParam === "pitch") {
                        return resolveParamBlockPitchSnapDelta({
                            startValue,
                            rawDelta,
                            pitchSnapEnabled: s.pitchSnapEnabled,
                            pitchSnapUnit:
                                s.pitchSnapUnit === "midi_note" ? "semitone" : s.pitchSnapUnit,
                            pitchSnapToleranceCents: s.pitchSnapToleranceCents,
                            projectScale: effectiveProjectScale,
                            scaleAtSec: (sec) => projectScaleAtSec(sec) ?? effectiveProjectScale,
                            anchorSec: anchorBlock?.startSec ?? 0,
                            toggleModifierActive: snapToggleActive,
                        });
                    }
                    return rawDelta;
                },
            });
        },
        [
            applyDenseToLiveEdit,
            bumpRefreshToken,
            bumpParamBlockStructure,
            editParam,
            blockPersistence,
            paramBlockEpochRef,
            paramBlockStateRef,
            effectiveProjectScale,
            getAuthorityWatermark,
            invalidateParamBlockSpec,
            liveEditActiveRef,
            mergedKeybindings,
            onParamCommitSucceeded,
            paramBlockEpoch,
            paramBlocksWithValues,
            paramView,
            paramAuthoritySnapshot,
            publishParamValuePreview,
            projectScaleAtSec,
            s.showParamValuePopup,
            requestWaveformRepaint,
            resetLiveEditPreview,
            rootTrackId,
            s.pitchSnapEnabled,
            s.pitchSnapToleranceCents,
            s.pitchSnapUnit,
            setParamBlockState,
            paramViewRef,
        ],
    );

    const onParamBlockPointerDown = useParamBlockPointerDown({
        applyDenseToLiveEdit,
        applyParamBlockEditRef,
        beginBlockDrag,
        beginParamBlockMorphRef,
        blockPersistence,
        bounds,
        bumpParamBlockStructure,
        bumpRefreshToken,
        clearStaleBlockCentersAfterParamEdit,
        dispatch,
        editParam,
        effectiveProjectScale,
        ensureLiveEditBase,
        getAuthorityWatermark,
        hostRef,
        invalidate,
        invalidateParamBlockSpec,
        kernelDataRef,
        liveEditActiveRef,
        mergedKeybindings,
        onParamCommitSucceeded,
        paramAuthoritySnapshot,
        paramBlockActiveGestureTokenRef,
        paramBlockAnchorRef,
        paramBlockClickCandidateRef,
        paramBlockClips,
        paramBlockCreateCommitRef,
        paramBlockCreateReleaseRafRef,
        paramBlockDragActivityRef,
        paramBlockDragCommitRef,
        paramBlockDragSnapshotRef,
        paramBlockEpochRef,
        paramBlockGestureSerialRef,
        paramBlockHitSlopPx,
        paramBlockInteractionCurveRef,
        paramBlockResizeRef,
        paramBlockSourceClipsRef,
        paramBlockSpec: () => paramBlockSpec,
        paramBlockSpecColors,
        paramBlockStateRef,
        paramBlockToolActive,
        paramBlockValueCacheRef,
        paramBlockViewRef,
        paramBlockVisualTransactionRef,
        paramBlocksWithValues,
        paramViewRef,
        persistBlockTransition,
        persistParamBlockEdits,
        persistPitchTransitionCurve,
        projectScaleAtSec,
        publishParamBlockVisualTransaction,
        publishParamValuePreview,
        pxPerSecRef,
        requestWaveformRepaint,
        resetLiveEditPreview,
        rootTrackId,
        s,
        selectedParamBlockIdSet,
        selectedParamBlockIds,
        selectionFrameBlocks,
        selectionRef,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
        splitParamBlockAtSecRef,
        store,
        suppressBlockDoubleClickUntilRef,
        tf,
        tVars,
        valueToY,
        yToValue,
    });
    const gameRestoreRanges = paramBlockRestoreRanges(
        paramBlockView?.blocks ?? [],
        selectedParamBlockIds,
        selectionUi,
    );
    const canRestoreGameParamBlocks = gameRestoreRanges.length > 0;
    /*
     * 参数块编辑命令族（编组/拆组/创建/删除/恢复/分割/GAME 还原）：
     * 状态与动作见 useParamBlockEditOps；ref 接线留在模型供手势层稳定取用。
     */
    const {
        groupSelectedParamBlocks,
        ungroupSelectedParamBlocks,
        createParamBlocksFromSelection,
        deleteSelectedParamBlocks,
        restoreParamBlocks,
        applyParamBlockEdit,
        splitParamBlockAtSec,
        splitParamBlockAtPlayhead,
        canSplitParamBlockAtPlayhead,
        restoreGameParamBlocks,
    } = useParamBlockEditOps({
        rootTrackId,
        rootTrackIdRef,
        editParam,
        session: s,
        paramBlockClips,
        paramBlockStateRef,
        setParamBlockState,
        paramBlockSourceClipsRef,
        paramBlocksWithValuesRef,
        paramBlockAnchorRef,
        selectionRef,
        hostRef,
        pxPerSecRef,
        selectedParamBlockIdsNow,
        setParamBlockSelection,
        clearParamBlockSelection,
        composeParamBlockViewNow,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        invalidateParamBlockVisualPreviews,
        bumpParamBlockStructure,
        setParamBlockContextMenu,
        blockPersistence,
        dispatch,
    });
    useLatestRefValue(groupSelectedParamBlocksRef, groupSelectedParamBlocks);
    useLatestRefValue(ungroupSelectedParamBlocksRef, ungroupSelectedParamBlocks);
    useLatestRefValue(createParamBlocksFromSelectionRef, createParamBlocksFromSelection);
    useLatestRefValue(deleteSelectedParamBlocksRef, deleteSelectedParamBlocks);
    useLatestRefValue(restoreParamBlocksRef, restoreParamBlocks);
    useLatestRefValue(applyParamBlockEditRef, applyParamBlockEdit);
    useLatestRefValue(splitParamBlockAtSecRef, splitParamBlockAtSec);
    useLatestRefValue(splitParamBlockAtPlayheadRef, splitParamBlockAtPlayhead);
    useLatestRefValue(restoreGameParamBlocksRef, restoreGameParamBlocks);

    /**
     * 把一段音高整体平移到最近钢琴键（半音），保留颤音 / 滑音轮廓。
     * 写回全分辨率帧，撤销点由 `uploadFullResCurveSegments` 的首块提交建立。
     */
    const normalizeParamBlockPitch = useCallback(
        async (block: ParamBlock): Promise<void> => {
            if (!rootTrackId || editParam !== "pitch" || !requireBlockPersistenceReady()) return;
            try {
                /**
                 * 队列槽内的准备：逐窗口读全分辨率曲线 → 归一到最近半音。
                 *
                 * 【为什么必须进队列】这条写入走 `set_param_frames`（无 CAS），但它
                 * 同样推进 `param_curve_revision`。绕过队列就会暗算任何同时在飞的
                 * CAS 提交 —— 旧实现正是这样把「归一化音高」变成概率性失败的。
                 */
                const prepareNormalize = async (): Promise<ParamBlockWritePreparation> => {
                    const ranges = paramBlockLogicalFrameRanges(selectionFrameBlocks, block.id);
                    const segments: Array<{ startFrame: number; values: number[] }> = [];
                    let modeCenter = block.averageValue;
                    for (const range of ranges) {
                        const startFrame = Math.max(0, range.startFrame);
                        const endFrame = Math.max(
                            startFrame,
                            range.startFrame + range.frameCount - 1,
                        );
                        const curve = await fetchFullResCurve({
                            trackId: rootTrackId,
                            param: "pitch",
                            startFrame,
                            endFrame,
                            paramView,
                        });
                        if (modeCenter === null && curve.values.length > 0) {
                            modeCenter = curve.values.find((value) => value > 0) ?? null;
                        }
                        const normalized = normalizePitchToNearestSemitone({
                            values: curve.values,
                            modeCenter,
                        });
                        if (normalized.every((value, index) => value === curve.values[index]))
                            continue;
                        segments.push({ startFrame: curve.startFrame, values: normalized });
                    }
                    return {
                        state: paramBlockStateRef.current,
                        checkpoint: true,
                        curveOnly: { param: "pitch", segments },
                    };
                };
                await blockPersistence.commitPlan({
                    kind: "normalize",
                    rootTrackId,
                    prepare: prepareNormalize,
                });
                bumpRefreshToken();
                clearStaleBlockCentersAfterParamEdit("normalizePitch");
            } catch (error) {
                frontendLog("error", "[pianoRoll] normalize block pitch failed", error);
                reportParamBlockWriteFailure({ error, gesture: "normalize", rootTrackId });
            }
        },
        [
            blockPersistence,
            bumpRefreshToken,
            editParam,
            paramBlockStateRef,
            paramView,
            clearStaleBlockCentersAfterParamEdit,
            requireBlockPersistenceReady,
            rootTrackId,
            selectionFrameBlocks,
        ],
    );
    useLatestRefValue(normalizeSelectedParamBlockPitchRef, () => {
        if (selectedParamBlockIds.length !== 1) return;
        const block = paramBlocksWithValues.find(
            (item) => logicalBlockId(item) === selectedParamBlockIds[0],
        );
        if (block !== undefined) void normalizeParamBlockPitch(block);
    });
    /**
     * 双击块 = 把整块音高归一到最近半音。切分保留右键菜单 / S 键。
     *
     * 参数块选择模式下 pointerdown 会接管指针，但左键不能调用 preventDefault，
     * 否则兼容 mouse 事件被抑制、dblclick 永远不派发。
     */
    const onCanvasDoubleClick = useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            if (!paramBlockToolActive) return;
            if (performance.now() < suppressBlockDoubleClickUntilRef.current) {
                event.preventDefault();
                return;
            }
            const rect = event.currentTarget.getBoundingClientRect();
            const axis = hostRef.current?.getAxis();
            if (axis === undefined) return;
            const localX = event.clientX - rect.left;
            const localY = event.clientY - rect.top;
            /*
             * 双击手柄 = 恢复原始状态：
             * 1. 删除这条相接关系的 transitionSec 覆盖，块回到默认硬切换；
             * 2. 从当前相接点向两侧写回**提交态原曲线**，撤掉手柄扭曲。
             *
             * 必须先判手柄、再判块，否则手柄位于块顶上方，会被块体双击
             * 分支漏掉（或误当成“音高归一化”）。
             */
            const seamLayouts = hostRef.current?.getParamBlockSeamLayouts() ?? [];
            const seamHit = hitTestParamBlockSeam(
                { clientX: localX, localY },
                seamLayouts.map((layout) => layout.seam),
                seamLayouts,
                axis,
            );
            if (seamHit !== null) {
                event.preventDefault();
                paramBlockClickCandidateRef.current = null;
                if (seamHit.seam.halfWidthSec <= 0) return;
                const leftBlock = paramBlocksWithValues.find(
                    (item) => item.id === seamHit.seam.leftId,
                );
                const rightBlock = paramBlocksWithValues.find(
                    (item) => item.id === seamHit.seam.rightId,
                );
                if (leftBlock !== undefined && rightBlock !== undefined) {
                    // 块层没有根轨道时没有可持久化的编辑集：只改本地状态。
                    if (paramBlockViewRef.current === null)
                        applyParamBlockEditRef.current?.(
                            setParamBlockTransition({
                                state: paramBlockStateRef.current,
                                left: leftBlock,
                                right: rightBlock,
                                transitionSec: 0,
                                clips: paramBlockSourceClipsRef.current,
                            }),
                        );
                    /*
                     * 过渡曲线不是音频数据，撤销它需要写回提交态原值；
                     * 宽度 0 的提交函数会同时清空 live 覆盖并按帧恢复
                     * 相接点两侧的曲线。
                     */
                    if (editParam === "pitch") {
                        void persistPitchTransitionCurve(leftBlock, rightBlock, 0, {
                            restoreOriginal: true,
                        });
                    } else {
                        void persistBlockTransition(leftBlock, rightBlock, 0);
                    }
                    invalidateParamBlockSpec();
                    return;
                }
            }
            const sec = viewportPxToSec(axis, localX);
            /*
             * 双击事件在参数块选择模式里可能被 pointerdown 的“选中 + 捕获”抢先处理；
             * 这里同时接受“本次指针下的实时矩形命中”和“刚刚按下的块候选”，
             * 后者只按稳定 block id 找到当前派生块，绝不使用过期的几何。
             */
            const framedHits = sortParamBlocksByTime(
                hostRef.current?.getParamBlockHitRects() ?? [],
            );
            const hit = hitTestParamBlocks({
                blocks: framedHits,
                sec,
                localY,
                slopPx: paramBlockHitSlopPx,
            });
            const candidate = paramBlockClickCandidateRef.current;
            const candidateBlock =
                candidate === null || performance.now() - candidate.at > 700
                    ? null
                    : (paramBlocksWithValues.find((item) => item.id === candidate.blockId) ?? null);
            const candidateHit =
                candidateBlock !== null &&
                sec >= candidateBlock.startSec &&
                sec <= candidateBlock.endSec
                    ? candidateBlock
                    : null;
            if (hit === null && candidateHit === null) return;
            /*
             * 双击块 = **无操作**。旧实现双击就做音高归一化 —— 一条不可逆的曲线
             * 重写：块内每个音高事件被拉到块均值，没有确认、没有预览，只能撤销
             * 找回。归一化仍保留在右键菜单与快捷键里（显式意图）。
             */
            paramBlockClickCandidateRef.current = null;
        },
        [
            editParam,
            hostRef,
            invalidateParamBlockSpec,
            paramBlockHitSlopPx,
            paramBlockStateRef,
            paramBlockToolActive,
            paramBlocksWithValues,
            persistBlockTransition,
            persistPitchTransitionCurve,
        ],
    );
    const onCanvasPointerMoveForBlocks = useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) =>
            handleParamBlockHover(
                {
                    paramBlockToolActive,
                    paramBlockHitSlopPx,
                    paramBlocksWithValues,
                    hostRef,
                    hoveredParamBlockIdRef,
                    hoveredSeamKeyRef,
                    isCreateGesture: () => paramBlockResizeRef.current?.blockId === "__create__",
                    getDefaultCanvasCursor: interactions.getDefaultCanvasCursor,
                    setCanvasCursor,
                    invalidate,
                },
                event,
            ),
        [
            interactions.getDefaultCanvasCursor,
            invalidate,
            paramBlockHitSlopPx,
            paramBlockToolActive,
            paramBlocksWithValues,
            setCanvasCursor,
        ],
    );
    useLatestRefValue(paramBlockPointerRef, onParamBlockPointerDown);
    /**
     * 块命令的唯一执行入口。键盘通道与右键菜单共用（见 paramBlockEditOps）。
     *
     * 【为什么 handlers 用 ref 包一层】这些回调里有一半是在
     * `onParamBlockPointerDown` 之后才定义的（`groupSelectedParamBlocks` /
     * `splitParamBlockAtPlayhead` …）。用 ref 转发可以避免「为了声明顺序把 1900 行
     * 回调往上搬」。
     */
    const paramBlockOpHandlersRef = useRef<ParamBlockOpHandlers | null>(null);
    paramBlockOpHandlersRef.current = {
        split: ({ snapToggleHeld }) => splitParamBlockAtPlayheadRef.current?.(snapToggleHeld),
        createFromSelection: () => createParamBlocksFromSelectionRef.current?.(),
        group: () => groupSelectedParamBlocksRef.current?.(),
        ungroup: () => ungroupSelectedParamBlocksRef.current?.(),
        delete: () => deleteSelectedParamBlocksRef.current?.(),
        selectAll: () => selectAllParamRange(),
        deselect: () => clearParamBlockSelection(),
        restoreGame: () => restoreGameParamBlocksRef.current?.(),
        restoreDeleted: () => restoreParamBlocksRef.current?.(),
        normalizePitch: () => normalizeSelectedParamBlockPitchRef.current?.(),
    };
    const runParamBlockOp = useCallback(
        (op: ParamBlockMenuOp, context: { readonly snapToggleHeld: boolean }) => {
            const handlers = paramBlockOpHandlersRef.current;
            if (handlers !== null) runParamBlockMenuOp(op, handlers, context);
        },
        [],
    );
    useParamBlockEditOpChannel({ keybindings: mergedKeybindings, runOp: runParamBlockOp });
    /**
     * 块层数据是命令式写入宿主的；用受控 effect 在选中集合变化时立即冲刷，
     * 避免 React 选择态已经更新、宿主仍持有上一个 spec 的情况。
     */
    useEffect(() => {
        hostRef.current?.invalidate();
    }, [hostRef, selectedParamBlockIds]);
    const paramBlockSpec = useParamBlockRenderSpec({
        layerVisible: paramBlocksLayerVisible,
        structureTick: paramBlockStructureTick,
        epoch: paramBlockEpoch,
        visualTransactionRef: paramBlockVisualTransactionRef,
        resizeRef: paramBlockResizeRef,
        dragSnapshotRef: paramBlockDragSnapshotRef,
        activeGestureTokenRef: paramBlockActiveGestureTokenRef,
        dragCommitRef: paramBlockDragCommitRef,
        valueCacheRef: paramBlockValueCacheRef,
        latestSpecRef: latestParamBlockSpecRef,
        canonicalBlocks: paramBlocksWithValues,
        paramView,
        selectedIds: paramBlockRenderSelectedIds,
        editParam,
        colors: paramBlockSpecColors,
        bounds,
        valueToY,
        framePeriodMs: paramBlockStateRef.current.framePeriodMs,
        curveOwned: paramBlockViewRef.current !== null,
        buildDragSnapshotSpec: paramBlockSpecForDragSnapshot,
    });
    const paramBlockSeamA11yItems = useMemo<ParamBlockSeamA11yItem[]>(() => {
        if (paramBlockSpec === null) return [];
        const fp = Math.max(
            1,
            paramView?.framePeriodMs ?? paramBlockStateRef.current.framePeriodMs,
        );
        const blockById = new Map(paramBlockSpec.blocks.map((block) => [block.id, block]));
        const framesOf = (block: (typeof paramBlockSpec.blocks)[number] | undefined): number =>
            block === undefined
                ? 1
                : Math.max(1, Math.round(((block.endSec - block.startSec) * 1000) / fp));
        return paramBlockSpec.seams.map((seam) => {
            const left = blockById.get(seam.leftId);
            const right = blockById.get(seam.rightId);
            return {
                key: seam.key,
                leftId: seam.leftId,
                rightId: seam.rightId,
                leftLabel: left?.label ?? seam.leftId,
                rightLabel: right?.label ?? seam.rightId,
                halfWidthSec: seam.halfWidthSec,
                leftFrames: framesOf(left),
                rightFrames: framesOf(right),
                framePeriodMs: fp,
            };
        });
    }, [paramBlockSpec, paramBlockStateRef, paramView?.framePeriodMs]);

    const setParamBlockSeamHalfWidth = useCallback(
        (item: ParamBlockSeamA11yItem, frames: number) => {
            const left = paramBlocksWithValues.find((block) => block.id === item.leftId);
            const right = paramBlocksWithValues.find((block) => block.id === item.rightId);
            if (left === undefined || right === undefined) return;
            const fp = Math.max(1, item.framePeriodMs);
            const maxFrames = Math.max(
                1,
                Math.floor(Math.min(item.leftFrames, item.rightFrames) / 2),
            );
            const nextFrames = Math.max(0, Math.min(maxFrames, Math.round(frames)));
            const currentFrames = Math.max(0, Math.round((item.halfWidthSec * 1000) / fp));
            if (nextFrames === currentFrames) return;
            const widthSec = (nextFrames * fp) / 1000;
            if (editParam === "pitch") {
                void persistPitchTransitionCurve(
                    left,
                    right,
                    widthSec,
                    nextFrames === 0 ? { restoreOriginal: true } : undefined,
                );
            } else {
                void persistBlockTransition(left, right, widthSec);
            }
        },
        [editParam, paramBlocksWithValues, persistBlockTransition, persistPitchTransitionCurve],
    );

    /*
     * 视觉事务收尾：**唯一**判据是「这次提交产生的权威已经可见」。
     *
     * 【为什么不能用「本地派生几何已经等于预览几何」】`setParamBlockState` 是同步
     * 提交，那个条件在 pointerup 之后**一次渲染**就成立。于是预览被撤下、曲线回到
     * 旧值、块按旧曲线重新采样 —— 用户看到「先回弹旧参数、再生效新参数」。过渡
     * 手柄更糟：它的几何根本不变化，同一次渲染就满足旧判据。
     *
     * 判据搬到 `shouldReleaseParamBlockPreview` 之后，带曲线补丁的提交必须等
     * 「曲线 revision 前进 ∧ 权威水位确认 ∧ 当前窗口包含提交片段」三者同时成立。
     *
     * 【超时】超时前必须先把权威读回来（`flushReadback` + `clearLiveEditOverride`），
     * 否则撤下预览的第一帧仍然是旧曲线 —— 那正是要消灭的现象。超时同时记一条
     * 诊断，便于定位「为什么这条路径没等到权威」。
     */
    useEffect(() => {
        const tx = paramBlockVisualTransactionRef.current;
        if (tx === null) return;
        const decision = shouldReleaseParamBlockPreview({
            transaction: tx,
            now: performance.now(),
            geometrySettled: isParamBlockPreviewGeometrySettled({
                transaction: tx,
                blocks: paramBlocksWithValues,
            }),
            gestureActive: paramBlockDragActivityRef.current.pointerGestureToken !== null,
            pendingCommits: paramBlockDragActivityRef.current.pendingCommits,
            authority: paramAuthoritySnapshot,
            watermark: getAuthorityWatermark(),
            paramView,
        });
        if (decision === "wait") {
            const remaining = Math.max(
                0,
                PARAM_BLOCK_PREVIEW_RELEASE_TIMEOUT_MS - (performance.now() - tx.startedAt),
            );
            const timer = window.setTimeout(() => {
                if (paramBlockVisualTransactionRef.current !== tx) return;
                invalidateParamBlockVisualPreviews("timeout");
            }, remaining);
            return () => window.clearTimeout(timer);
        }
        if (decision === "timeout") {
            reportParamBlockDiagnostic({
                code: "preview_release_timeout",
                gesture: tx.kind === "create" ? "create" : tx.kind === "drag" ? "drag" : "resize",
                rootTrackId,
                blockId: null,
                frame: null,
                detail: `kind=${tx.kind}`,
            });
            // 对账：把权威编辑集写回状态（进而触发曲线窗口重取），再撤预览。
            blockPersistence.flushReadback();
            clearLiveEditOverride();
        }
        paramBlockVisualTransactionRef.current = null;
        paramBlockInteractionCurveRef.current = null;
        const pvNow = paramViewRef.current;
        if (pvNow !== null) resetLiveEditPreview(pvNow);
        bumpParamBlockStructure();
        invalidate();
    }, [
        blockPersistence,
        bumpParamBlockStructure,
        clearLiveEditOverride,
        getAuthorityWatermark,
        invalidate,
        invalidateParamBlockVisualPreviews,
        paramAuthoritySnapshot,
        paramBlockStructureTick,
        paramBlocksWithValues,
        paramView,
        paramViewRef,
        resetLiveEditPreview,
        rootTrackId,
    ]);
    /*
     * 新建块预览 -> 正式块的交接。
     *
     * 【判据与超时都归 resolveParamBlockRelease】上一版这里内联了同一组三元组，
     * 但**忘了超时**：权威永远不包含提交片段时（例如提交后立刻被另一笔编辑覆盖），
     * 预览会永久停留 —— 屏幕上留一个只能切参数才消失的幽灵块。
     */
    useEffect(() => {
        const handoff = paramBlockCreateCommitRef.current;
        if (handoff === null || !handoff.committed) return;
        if (paramBlockResizeRef.current?.blockId !== "__create__") return;
        const decision = resolveParamBlockRelease({
            wait: {
                curveRevisionAtStart: handoff.curveRevisionAtStart,
                curveRevisionCommitted: handoff.curveRevisionCommitted,
                authorityRequestSeqAtCommit: handoff.authorityRequestSeqAtCommit,
                committedSegments: handoff.requiresCurveAuthority
                    ? (handoff.committedSegments ?? null)
                    : undefined,
            },
            authority: paramAuthoritySnapshot,
            watermark: getAuthorityWatermark(),
            paramView,
            geometrySettled: paramBlocksWithValues.some((block) => block.id === handoff.blockId),
            gestureActive: paramBlockDragActivityRef.current.pointerGestureToken !== null,
            pendingCommits: paramBlockDragActivityRef.current.pendingCommits,
            startedAt: handoff.startedAt,
            now: performance.now(),
        });
        if (decision === "wait") {
            /* 超时前必须让 effect 再跑一次，否则没人来判这一次超时。 */
            const remaining = Math.max(
                0,
                PARAM_BLOCK_PREVIEW_RELEASE_TIMEOUT_MS - (performance.now() - handoff.startedAt),
            );
            const timer = window.setTimeout(() => bumpParamBlockStructure(), remaining);
            return () => window.clearTimeout(timer);
        }
        if (decision === "timeout") {
            reportParamBlockDiagnostic({
                code: "preview_release_timeout",
                gesture: "create",
                rootTrackId,
                blockId: handoff.blockId,
                frame: null,
                detail: "kind=create-handoff",
            });
            /* 对账：把权威编辑集写回状态（进而触发曲线窗口重取），再撤预览。 */
            blockPersistence.flushReadback();
            clearLiveEditOverride();
        }
        if (paramBlockCreateReleaseRafRef.current !== null) return;
        paramBlockCreateReleaseRafRef.current = requestAnimationFrame(() => {
            paramBlockCreateReleaseRafRef.current = null;
            if (
                paramBlockCreateCommitRef.current !== handoff ||
                paramBlockDragActivityRef.current.pointerGestureToken !== null ||
                paramBlockDragActivityRef.current.pendingCommits > 0
            )
                return;
            paramBlockCreateCommitRef.current = null;
            paramBlockVisualTransactionRef.current = null;
            if (paramBlockResizeRef.current?.blockId === "__create__") {
                paramBlockResizeRef.current = null;
            }
            paramBlockInteractionCurveRef.current = null;
            if (paramView) resetLiveEditPreview(paramView);
            bumpParamBlockStructure();
            invalidateParamBlockSpec();
        });
        return () => {
            if (paramBlockCreateReleaseRafRef.current !== null) {
                cancelAnimationFrame(paramBlockCreateReleaseRafRef.current);
                paramBlockCreateReleaseRafRef.current = null;
            }
        };
    }, [
        blockPersistence,
        bumpParamBlockStructure,
        clearLiveEditOverride,
        getAuthorityWatermark,
        invalidateParamBlockSpec,
        paramAuthoritySnapshot,
        paramView,
        resetLiveEditPreview,
        rootTrackId,
        paramBlockSpec,
        paramBlocksWithValues,
    ]);
    useParamBlockDragHandoff({
        commitRef: paramBlockDragCommitRef,
        snapshotRef: paramBlockDragSnapshotRef,
        interactionCurveRef: paramBlockInteractionCurveRef,
        activeGestureTokenRef: paramBlockActiveGestureTokenRef,
        releaseRafRef: paramBlockDragCommitReleaseRafRef,
        paramView,
        authority: paramAuthoritySnapshot,
        getAuthorityWatermark,
        structureVersion: paramBlockStructureTick,
        clearLiveEditOverride,
        onReleased: bumpParamBlockStructure,
    });
    const drawParamBlocks = useCallback(
        (spec: PianoRollParamBlockSpec | null) => {
            const hoveredBlockId = hoveredParamBlockIdRef.current;
            const hoveredSeamKey = hoveredSeamKeyRef.current;
            kernelDataRef.current.paramBlocks =
                spec === null
                    ? spec
                    : {
                          ...spec,
                          curveOwned: paramBlockViewRef.current !== null,
                          hoveredSeamKey,
                          blocks:
                              hoveredBlockId === null
                                  ? spec.blocks
                                  : spec.blocks.map((block) => ({
                                        ...block,
                                        hovered: block.id === hoveredBlockId,
                                    })),
                      };
            /*
             * The blue block is a handle for this exact curve view. The shared
             * resolver also feeds buildCurveLayers, so no persisted center or
             * gesture snapshot can move the block independently from the line.
             */
            const frameView = resolveParamBlockFrameView({
                interaction: paramBlockInteractionCurveRef.current,
                live: liveEditOverrideRefFromAssembly.current,
                paramView: paramViewRef.current,
                param: editParam,
            });
            kernelDataRef.current.paramBlockSamples =
                frameView === null
                    ? null
                    : {
                          values: frameView.edit,
                          startFrame: frameView.startFrame,
                          stride: frameView.stride,
                          framePeriodMs: frameView.framePeriodMs,
                          isPitch: editParam === "pitch",
                          param: editParam,
                      };
            invalidate();
        },
        [
            editParam,
            invalidate,
            liveEditOverrideRefFromAssembly,
            paramBlockInteractionCurveRef,
            paramViewRef,
        ],
    );
    useLayoutEffect(() => {
        /*
         * 曲线 / 块拖动写在 live override 的原地数组里，不换 React state。
         * 每次数据窗口、参数或可见性变化重建一次采样引用；拖动时宿主读到的
         * 仍是同一数组的最新内容。
         *
         * 【为什么只有一个 effect】spec 与 paramView 的重绘共用这一个入口：
         * 此前还有一个仅依赖 spec 的同体 effect，依赖是这里的子集 —— spec
         * 变化的提交里两个都跑，块规格写入、帧窗解析与 invalidate 各做两遍。
         * ref（liveEditOverrideRef / paramBlockDragSnapshotRef）按构造稳定，
         * 列在这里只为满足依赖完备性，不会额外触发。
         */
        drawParamBlocks(paramBlockSpec);
    }, [
        drawParamBlocks,
        paramBlockSpec,
        paramView,
        liveEditOverrideRefFromAssembly,
        paramBlockDragSnapshotRef,
    ]);
    useLayoutEffect(() => {
        // 块层与曲线同属“内容坐标 → 视口投影”的图层；初次挂载时 host 可能
        // 晚于本 effect 创建，补一帧请求避免块停在首帧之前。
        invalidate();
    }, [invalidate, paramBlockSpec]);
    useLayoutEffect(() => {
        hostRef.current?.invalidate();
    }, [paramBlockToolActive, paramBlocksLayerVisible]);
    useEffect(() => {
        if (paramBlockToolActive && paramBlocksLayerVisible) return;
        hoveredParamBlockIdRef.current = null;
        hoveredSeamKeyRef.current = null;
        hostRef.current?.setHoveredSeamKey?.(null);
    }, [hostRef, paramBlockToolActive, paramBlocksLayerVisible]);
    useLayoutEffect(() => {
        // 类型/参数切换时，参数窗口要等下一次取数才回来。块高依赖这窗口；
        // 先清掉，避免上一参数的块轮廓停在新标尺上。
        if (paramView !== null) return;
        drawParamBlocks(null);
    }, [drawParamBlocks, paramView]);

    // 工具图标来自 `toolIcons.tsx` 的注册表（只依赖当前工具）。
    // 菜单里的三枚 / 两枚固定图标由各自的菜单组件直接取注册表 —— 它们不随
    // 当前工具变化，绕一层模型只会多一次"模型里有没有这一项"的维护成本。
    const { currentDrawToolIcon, currentSelectToolIcon } = buildToolIcons(
        currentDrawTool,
        s.selectToolMode,
    );

    // 标尺刻度 / 时间格式 / 复制播放头时间整块在 `useTimelineDisplayControls` 里
    // （见该文件头）。它们只依赖会话切片与刻度轴。
    const {
        timelineTicks,
        timeContext,
        handleTempoMapChange,
        handleTempoMapCommit,
        handleCopyPlayheadTime,
    } = useTimelineDisplayControls({ dispatch, s, prTickAxis });

    const paramBlockMenuContext = useMemo<
        ParamBlockCommandContext & { readonly isVolume: boolean; readonly isDyn: boolean }
    >(
        () => ({
            canSplit: canSplitParamBlockAtPlayhead,
            canGroup: canGroupParamBlocks(paramBlocksWithValues, selectedParamBlockIds),
            canUngroup: paramBlocksWithValues.some(
                (block) =>
                    block.kind === "grouped" && selectedParamBlockIdSet.has(logicalBlockId(block)),
            ),
            canDelete: selectedParamBlockIds.length > 0,
            canRestoreGame: canRestoreGameParamBlocks,
            canRestoreDeleted: (paramBlockState.lastDeletedBlocks ?? []).length > 0,
            canNormalizePitch: editParam === "pitch" && selectedParamBlockIds.length === 1,
            hasSelection: selectionUi !== null && selectionUi.length > 0,
            isPitch: editParam === "pitch",
            isVolume: editParam === "volume",
            isDyn: isDynParam(editParam),
        }),
        [
            canRestoreGameParamBlocks,
            canSplitParamBlockAtPlayhead,
            editParam,
            paramBlockState.lastDeletedBlocks,
            paramBlocksWithValues,
            selectedParamBlockIdSet,
            selectedParamBlockIds,
            selectionUi,
        ],
    );
    const handleParamBlockMenuAction = useCallback(
        (channel: "paramBlock" | "edit", op: string) => {
            if (channel === "edit") {
                switch (op) {
                    case "transposeCents":
                        openEditDialog("transposeCents");
                        return;
                    case "transposeDegrees":
                        openEditDialog("transposeDegrees");
                        return;
                    case "setPitch":
                        openEditDialog("setPitch");
                        return;
                    case "average":
                        openEditDialog("average");
                        return;
                    case "smooth":
                        openEditDialog("smooth");
                        return;
                    case "quantize":
                        openEditDialog("quantize");
                        return;
                    case "meanQuantize":
                        openEditDialog("meanQuantize");
                        return;
                    case "addVibrato":
                        openVibratoDialog("apply");
                        return;
                    case "saveAsPitchRef":
                        void handleSaveAsPitchRef();
                        return;
                    case "exportMidi":
                        void handleExportMidiFromEditor();
                        return;
                    default:
                        void handleEditOp(op);
                        return;
                }
            }
            /*
             * 与键盘通道共用同一张 op 表（paramBlockEditOps）。这里**不再**写第二份
             * switch —— 上一版两边各写一份，selectAll / deselect 只在键盘侧存在，
             * 而键盘侧因为通道判据写错整条失效，于是「菜单能用、快捷键不行」。
             */
            if (isParamBlockMenuOp(op)) runParamBlockOp(op, { snapToggleHeld: false });
            setParamBlockContextMenu(null);
        },
        [
            handleEditOp,
            handleExportMidiFromEditor,
            handleSaveAsPitchRef,
            openEditDialog,
            openVibratoDialog,
            runParamBlockOp,
        ],
    );

    /*
     * 【这个返回对象就是视图层的全部输入】字段清单是三个视图文件 AST 扫描结果的并集
     * （另加外框自己用的 `paramEditorRef`）。新增字段 = 视图里用一个新名字，然后在这里补上。
     */
    return {
        activeDragDirection,
        activeDragDirectionTool,
        activeVibratoPreset,
        activeVibratoPresetId,
        attachEdgeSmoothnessWheel,
        childFormantOffsetParam,
        childPitchOffsetCentsParam,
        childPitchOffsetDegreesParam,
        composeEnabled,
        currentDrawTool,
        currentDrawToolIcon,
        currentSelectToolIcon,
        cycleDragDirectionKb,
        devicePixelRatio,
        dispatch,
        drawToolButtonTitle,
        drawToolKb,
        drawToolMenuAnchorRef,
        drawToolMenuOpen,
        drawToolMenuRef,
        editParam,
        selectToolMenuAnchorRef,
        selectToolMenuOpen,
        selectToolMenuRef,
        setSelectToolMenuOpen,
        selectToolKb,
        blockSelectionKb,
        selectToolButtonTitle,
        paramBlockToolActive,
        effectivePitchSnapVisual,
        enabledVibratoPresetList,
        gatedPillHideOrder,
        getProcessorParamLabel,
        getProcessorParamShortLabel,
        getStaticOptionLabel,
        handleOpenMidiDialog,
        handleStaticParamChange,
        lineToolKb,
        openVibratoDialog,
        orderedProcessorParams,
        pitchAlgoOptions,
        pitchEnabled,
        pitchGroupActive,
        pitchGroupLabel,
        pitchGroupTooltip,
        pitchHardDisableReason,
        pitchSnapMenuAnchorRef,
        pitchSnapMenuOpen,
        pitchSnapMenuRef,
        pitchSnapOpen,
        pitchBridgeScopes,
        paramBlocksLayerVisible,
        paramBlockContextMenu,
        paramBlockSeamA11yItems,
        setParamBlockSeamHalfWidth,
        paramBlockMenuContext,
        handleParamBlockMenuAction,
        canRestoreGameParamBlocks,
        restoreGameParamBlocks,
        setParamBlockContextMenu,
        selectedParamBlockCount: selectedParamBlockIds.length,
        selectedParamBlockIds,
        canGroupSelectedParamBlocks: canGroupParamBlocks(
            paramBlocksWithValues,
            selectedParamBlockIds,
        ),
        canUngroupSelectedParamBlocks: paramBlocksWithValues.some(
            (block) =>
                block.kind === "grouped" && selectedParamBlockIdSet.has(logicalBlockId(block)),
        ),
        groupSelectedParamBlocks,
        ungroupSelectedParamBlocks,
        deleteSelectedParamBlocks,
        restoreParamBlocks,
        canDeleteSelectedParamBlocks: selectedParamBlockIds.length > 0,
        canRestoreDeletedParamBlocks: (paramBlockState.lastDeletedBlocks ?? []).length > 0,
        canNormalizeSelectedParamBlock: editParam === "pitch" && selectedParamBlockIds.length === 1,
        normalizeSelectedParamBlockPitch: () => {
            if (selectedParamBlockIds.length !== 1) return;
            const block = paramBlocksWithValues.find(
                (item) => logicalBlockId(item) === selectedParamBlockIds[0],
            );
            if (block !== undefined) void normalizeParamBlockPitch(block);
        },
        paramBlockResizeRef,
        onCanvasDoubleClick,
        onCanvasPointerMoveForBlocks,
        canSplitParamBlockAtPlayhead,
        splitParamBlockAtPlayhead,
        presetFlyoutMaxHeight,
        processorParamsRef,
        processorStaticParams,
        processorStaticValues,
        referenceRootTrackOptions,
        rootTrack,
        rootTrackId,
        s,
        secondaryParamVisible,
        selectedIsChildTrack,
        separationEnabled,
        separationSwitchAnchorParamId,
        setDrawToolMenuOpen,
        setHoveredReferenceRootTrackId,
        setPitchSnapMenuOpen,
        setPitchSnapOpen,
        setTimeDisplaySettingsOpen,
        t,
        tf,
        timeDisplaySettingsOpen,
        toggleSecondaryParam,
        toggleAlwaysShowParamBlocks,
        alwaysShowParamBlocks,
        toolbarRowRef,
        toolbarTier,
        updateVisibleReferenceRootTrackIds,
        vibratoToolKb,
        visibleReferenceRootTrackIds,
        attachHorizontalScrollbarTrack,
        attachRulerPlayheadHead,
        attachRulerPlayheadLine,
        attachVerticalScrollbarTrack,
        axisCanvasRef,
        axisToggleAvailable,
        axisUnitToggleAvailable,
        axisValuePreview,
        axisWrapRef,
        canvasCursor,
        canvasRef,
        captureBandsRef,
        clipPeaks,
        contentWidth,
        canFlipParam: supportsParamFlip(currentParamRange, currentParamDefaultValue),
        currentParamRange,
        dynamicProjectSec,
        editParamAxisDirection,
        editParamAxisUnit,
        effectiveProjectScale,
        formatParamValuePreview,
        getScrollLeftLive,
        glAxisCanvasRef,
        glCanvasRef,
        glOverlayCanvasRef,
        gridLayerRef,
        hScrollbarThumbRef,
        handleCopyPlayheadTime,
        handleRulerWheel,
        handleTempoMapChange,
        handleTempoMapCommit,
        interactions,
        onParamBlockPointerDown,
        onScrollerScroll,
        paddedContentWidth,
        paramBlocksWithValues,
        paramValuePreview,
        pianoRollAmplitudeMap,
        prTickAxis,
        pxPerBeat,
        pxPerSec,
        resolvedVibratoPresets,
        rulerContentRef,
        scrollLeft,
        scrollerRef,
        selectedParamBlockIdSet,
        timeContext,
        timelineTicks,
        vScrollbarThumbRef,
        vibratoDragHud,
        viewSize,
        waveformColors,
        clipboardGuid,
        closeLeadingGap,
        ctxMenu,
        fillGaps,
        handleCloseLeadingGapChange,
        handleEditOp,
        handleExportMidiFromEditor,
        handleFillGapsChange,
        handleImportAsClip,
        handleImportBpmAsProjectChange,
        handleImportPositionChange,
        handleImportTargetChange,
        handleImportTempoMapEnabledChange,
        handleImportTempoMapKeySignatureChange,
        handleImportTempoMapTempoChange,
        handleImportTempoMapTimeSignatureChange,
        handleMidiImported,
        handleMultiTrackMergeChange,
        handleNoteBpmModeChange,
        handleRequestEnableCompose,
        handleSaveAsPitchRef,
        handleSpecifiedBpmChange,
        importBpmAsProject,
        importPosition,
        importTargetParamEditor,
        importTargetReaperClipboard,
        importTempoMapEnabled,
        importTempoMapKeySignature,
        importTempoMapTempo,
        importTempoMapTimeSignature,
        midiDialogOpen,
        midiDialogSourceRef,
        midiPath,
        midiSelRanges,
        midiSelectionAvailable,
        multiTrackMerge,
        noteBpmMode,
        openEditDialog,
        pitchMidiExportDraft,
        paramEditorMidiDragOver,
        setCtxMenu,
        setMidiDialogOpen,
        setPitchMidiExportDraft,
        setVibratoDialogOpen,
        specifiedBpm,
        // —— 内部依赖（不经视图，供 `editOperations.ts` 的命令分发取用）——
        bumpRefreshToken,
        clipboardRef,
        currentParamDefaultValue,
        currentParamQuantizeUnit,
        invalidate,
        midiDialogOpenParamsRef,
        paramView,
        paramViewRef,
        pitchDeltaToDegreeSteps,
        projectScaleAtSec,
        resolveScaleFromToken,
        selectAllParamRange,
        selectionRef,
        setClipboardGuid,
        setMidiDialogSelection,
        setMidiPath,
        setParamView,
        setPitchView,
        setParamViewport,
        setSelectionUi,
        store,
        vibratoBaseline,
        // —— 内部依赖（不经视图，供 `sceneBuilders.ts` / `drawFrame.ts` 取用）——
        buildCurveLayers,
        buildSelectionBandSpec,
        childPitchHardDisableReason,
        clampViewport,
        clipPitchOverlays,
        fontFamily,
        getCurrentViewportForScrollbar,
        getParamValueBoundsForScrollbar,
        hostRef,
        kernelDataRef,
        lastMirroredScrollTopRef,
        liveEditOverrideRef: liveEditOverrideRefFromAssembly,
        loudnessAnalysisPending,
        paramMorphOverlays,
        paramViewsRef,
        pitchViewRef,
        prAxis,
        pxPerSecRef,
        referencePitchOverlays,
        scrollLeftRef,
        secSpanClipRect,
        secondaryParamViews,
        selectionClipRect,
        themeMode,
        valueToY,
        viewSizeRef,
        visibleSecondaryParamIds,
        visualPlayheadSecRef,
        vibratoApplyTarget,
        vibratoDialogMode,
        vibratoDialogOpen,
        vibratoDialogSession,
        vibratoInitialPresetId,
        paramEditorRef,
    };
}
/** 模型对象的类型：由实现推出，视图层据此声明 `Pick<>`。 */
export type PianoRollPanelModel = ReturnType<typeof usePianoRollPanelModel>;
