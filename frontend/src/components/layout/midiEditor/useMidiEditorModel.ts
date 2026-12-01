/**
 * MIDI 音符编辑器的**面板模型**：装配 + 派生视图字段。
 *
 * # 它现在只做两件事
 *
 * 1. **装配**：按依赖顺序建立各层，并把它们的读写口子接起来；
 * 2. **派生**：从各层算出视图直接读的那几个值（长度、网格、时间上下文、
 *    工程音窗、播放头是否在片段内…）。
 *
 * 它不实现任何一层。每一层都有自己的文件与头注，读那一层只需读那一个文件：
 *
 * | 层 | 文件 | 一句话 |
 * |---|---|---|
 * | 内容三层 + 瞬态层 | `useMidiEditorContent` | confirmed / pending / draft，唯一写入口 |
 * | 选区 | `useMidiEditorSelection` | handle 集合 + 锚点 + 框选预览 |
 * | 会话 | `useMidiTakeSession` | 读 / 写 / 乐观事务 / 错误与提示 |
 * | 视口 | `useMidiViewportState` | `MidiViewportKernel` 的唯一活真值 |
 * | 传输 | `useMidiTransport` | 播放头镜像、定位、标尺拖动 |
 * | 读数 | `useMidiReadout` | 五类读数、一个开关、一套定位 |
 * | 悬停 | `useMidiEditorHover` | 一个下标、一个读数、一条重算路径 |
 * | 试听 | `useMidiAudition` | WebAudio 试听（永不进导出） |
 * | 菜单 | `useMidiEditorMenu` | 两套落点、一条打开路径 |
 * | 命令 | `useMidiCommands` | 菜单 / 快捷键 / 菜单栏的唯一入口 |
 * | 手势状态机 | `useMidiEditorGestures` | 按下 → 移动 → 收尾 |
 * | 画布入口 | `useMidiEditorCanvasHandlers` | 命中什么 → 开哪种手势 |
 * | 控制器行 | `useMidiEditorLaneGestures` | 力度柱 + 控制器点 |
 *
 * # 装配顺序为什么是这个顺序
 *
 * 内容 → 选区 → 会话 → 视口 → 传输 → 读数 → 菜单 → 命令 → 手势 → 控制器行。
 *
 * 两个环必须显式断开，否则会变成"谁先声明谁赢"：
 * - 视口要等内容长度（内容 + 快照），而会话首次打开时又要中置音高 ——
 *   于是 `earlyViewportRef` 提供两个稳定命令，视口就绪后填进去；
 * - 命令层要读菜单的 ref，手势层要读命令的动作 —— 于是菜单与命令先建、
 *   手势后建，而"当前手势"这个 ref 由模型持有，悬停层因此也能读它。
 *
 * # 五条硬约束（全仓有效，不属于某一层）
 *
 * 1. **一个外壳**：绑定为空不是"换一个页面"，只是"没有内容"。模型接受
 *    `clipId: string | null`，并在空绑定下仍然提供全部只读能力。
 * 2. **一次手势 = 一次 IPC**。手势期间只改 `draftRef`（内存），松手才提交。
 * 3. **手势期间不触发 React 重渲染**。draft、框选、吸附线、读数全部走 ref。
 * 4. **三层状态**：`confirmed / pending / draft`，画布永远画
 *    `draft ?? pending.after ?? confirmed`。手势结束到 ack 之间**不清草稿**
 *    （旧实现在发 IPC 前就清，用户看到音符先闪回原位再跳到新位置）。
 * 5. **命令只有一个入口**：菜单、快捷键（`hifi:midiEditOp`）全部落到 `runCommand`。
 *
 * 指针表（REAPER 出厂默认）在 `useMidiEditorCanvasHandlers` 的头注里。
 */

import React from "react";

import { useAppDispatch, useAppSelector, useAppStore } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { setScaleHighlightMode } from "../../../features/session/sessionSlice";
import type { ClipInfo, GridSize } from "../../../features/session/sessionTypes";
import {
    formatKeybinding,
    isModifierActive,
    selectKeybinding,
    selectMergedKeybindings,
} from "../../../features/keybindings/keybindingsSlice";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import { paramsApi } from "../../../services/api/params";
import {
    canImportMidiAsClip,
    canReadHostMidi,
    canWriteHostMidi,
    isPluginMode,
} from "../../../services/hostCapabilities";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { frontendLog } from "../../../services/frontendLog";
import {
    gridSecFor,
    legatoNotesLocal,
    projectToSource,
    quantizeNotesLocal,
    transposeNotesLocal,
    clipSourceWindow,
} from "../../../features/midiEditor/midiEditorModel";
import {
    normalizeMidiTakeSnapshot,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
} from "../../../features/midiEditor/types";
import {
    formatCursorTime,
    formatDurationUnit,
    type TimeFormatContext,
} from "../timeline/timeFormat";
import type { GestureState } from "./midiGestureState";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { useMidiViewportState } from "./useMidiViewportState";
import { useMidiReadout } from "./useMidiReadout";
import { useMidiTransport } from "./useMidiTransport";
import { isActiveMidiEditorRoot, subscribeActiveMidiEditorRoot } from "./midiEditorActiveRoot";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { minNoteLengthSec } from "./midiEditorState";
import { indicesOfHandles } from "./midiNoteIdentity";
import {
    isMidiEditCommand,
    MIDI_COMMAND_ACTION_IDS,
    type MidiEditCommand,
    type MidiMenuCaps,
    type MidiMenuShortcuts,
} from "./midiMenuModel";
import type { MidiExpressionSource } from "./midiExpressionEdit";
import { useMidiCommands } from "./useMidiCommands";
import { MIDI_LANE_HEIGHT } from "../../../features/midiEditor/settings";
import { buildTempoMapFromTake, takeBeatsPerBar } from "./midiTimeMapping";
import { effectiveScaleAtSec } from "../../../utils/tempoMap";
import { resolveScaleNotes, snapToScale, type ScaleLike } from "../../../utils/musicalScales";
import type { MidiWheelBindings } from "./midiWheelMatrix";
import { midiSessionBindingKey, readMidiSession, writeMidiSession } from "./midiEditorSessionCache";
import { useMidiTakeSession } from "./useMidiTakeSession";
import { EMPTY_DIALOGS, type MidiEditorDialogs } from "./midiEditorDialogs";
import { useMidiEditorContent } from "./useMidiEditorContent";
import { useMidiEditorSelection } from "./useMidiEditorSelection";
import { useMidiAudition } from "./useMidiAudition";
import { useMidiEditorHover } from "./useMidiEditorHover";
import { useMidiEditorMenu } from "./useMidiEditorMenu";
import { useMidiEditorGestures } from "./useMidiEditorGestures";
import { useMidiEditorCanvasHandlers } from "./useMidiEditorCanvasHandlers";
import { useMidiEditorLaneGestures } from "./useMidiEditorLaneGestures";

export { isActiveMidiEditorRoot, setActiveMidiEditorRoot } from "./midiEditorActiveRoot";

export type {
    ExpressionGestureState,
    GestureKind,
    GestureState,
    MidiContentPoint,
} from "./midiGestureState";

export interface MidiEditorModelArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
}

export type { MidiEditorDialogs } from "./midiEditorDialogs";
export type { MidiPendingEdit } from "./midiEditorTransaction";

/** 会话阶段（只影响工具条状态片，不遮挡画布）。 */
export type MidiSessionPhase = "idle" | "opening" | "ready" | "refreshing";

export function useMidiEditorModel(args: MidiEditorModelArgs) {
    const { clipId, takeId, rootRef } = args;
    const dispatch = useAppDispatch();
    const store = useAppStore();
    const { t, tVars } = useI18n();
    const { mode: themeMode, fontFamily } = useAppTheme();
    const isDark = themeMode === "dark";

    const clips = useAppSelector((state) => state.session.clips);
    const bpm = useAppSelector((state) => state.session.bpm);
    const beatsPerBar = useAppSelector((state) => state.session.project.beatsPerBar);
    const midiSettings = useAppSelector((state) => state.session.midiEditor);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryTimeUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryTimeUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const rulerLabelSpacingPx = useAppSelector((state) => state.session.rulerLabelSpacingPx);
    const tempoMap = useAppSelector((state) => state.session.tempoMap);
    const scaleHighlightMode = useAppSelector((state) => state.session.scaleHighlightMode);
    const project = useAppSelector((state) => state.session.project);
    const isPlaying = useAppSelector((state) => state.session.runtime.isPlaying);
    /** 「弹出展示参数」：四类读数（琴键 / 手势 / 力度 / 控制器）的唯一开关。 */
    const showParamValuePopup = useAppSelector((state) => state.session.showParamValuePopup);
    const historyRevision = useAppSelector((state) => state.session.historyRevision);
    const keybindings = useAppSelector(selectMergedKeybindings);

    /*
     * 滚轮语义的八个修饰键绑定（与时间轴/参数编辑器同一套 ActionId）。
     * 只有这一处读取，六个表面共用同一份 —— 写死 Ctrl/Alt/Shift 会让
     * “用户改了键位但只有时间轴生效”这种缺陷无法被察觉。
     */
    const kbWheelHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.horizontalZoom"),
    );
    const kbWheelVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoRollVerticalZoom"),
    );
    const kbWheelScrollHorizontal = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollHorizontal"),
    );
    const kbWheelScrollVertical = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollVertical"),
    );
    const kbKeysVerticalScroll = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalScroll"),
    );
    const kbKeysVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalZoom"),
    );
    const kbKeysHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysHorizontalZoom"),
    );
    const kbScrollbarZoom = useAppSelector((s) => selectKeybinding(s, "modifier.scrollbarZoom"));
    const wheelBindings = React.useMemo<MidiWheelBindings>(
        () => ({
            horizontalZoom: kbWheelHorizontalZoom,
            verticalZoom: kbWheelVerticalZoom,
            scrollHorizontal: kbWheelScrollHorizontal,
            scrollVertical: kbWheelScrollVertical,
            keysVerticalScroll: kbKeysVerticalScroll,
            keysVerticalZoom: kbKeysVerticalZoom,
            keysHorizontalZoom: kbKeysHorizontalZoom,
            scrollbarZoom: kbScrollbarZoom,
        }),
        [
            kbKeysHorizontalZoom,
            kbKeysVerticalScroll,
            kbKeysVerticalZoom,
            kbScrollbarZoom,
            kbWheelHorizontalZoom,
            kbWheelScrollHorizontal,
            kbWheelScrollVertical,
            kbWheelVerticalZoom,
        ],
    );

    const kbMultiSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteMultiSelect"));
    const kbRangeSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteRangeSelect"));
    const kbCopyDrag = useAppSelector((s) => selectKeybinding(s, "modifier.noteCopyDrag"));
    const kbNoSnap = useAppSelector((s) => selectKeybinding(s, "modifier.noteNoSnap"));
    const kbFineAdjust = useAppSelector((s) => selectKeybinding(s, "modifier.noteFineAdjust"));

    /**
     * 事件是否按住「免吸附」修饰键。
     *
     * 【为什么由模型回答】绑定（`modifier.noteNoSnap`）只在这里读得到。任何
     * 组件自己写 `event.shiftKey` 都会在用户改绑之后失效 —— 那是可发现性最差
     * 的一类缺陷（"设置里明明改了，只有这个手柄不听话"）。
     */
    const isNoSnapEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbNoSnap, event),
        [kbNoSnap],
    );

    const clip = React.useMemo<ClipInfo | null>(
        () => (clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null),
        [clipId, clips],
    );
    const isMidiClip = clip != null && resolveClipContentKind(clip) !== "audio";
    const bindingKey = midiSessionBindingKey(clipId, takeId || null);

    /*
     * 内容三层（confirmed / pending / draft）与画布的瞬态层。
     *
     * 【为什么放在最前】选区、会话、视口、手势全部以它为输入；它自己只依赖 React。
     */
    const content = useMidiEditorContent();
    const {
        notes,
        pending,
        displayNotes,
        notesRef,
        pendingRef,
        displayNotesRef,
        draftRef,
        marqueeRef,
        snapGuideRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        baseNotes,
        liveNotes,
        readDisplayNotes,
        readHoverIndex,
        applyHoverIndex,
        repaint,
        subscribePaint,
    } = content;

    /*
     * 视口的**间接层**（"请求一帧"与"中置音高"）。
     *
     * 【为什么不能直接传 `viewportRef`】视口要等内容长度（内容 + 快照），而快照由
     * 会话提供、会话又要等选区（`applySnapshot` 要保留选区）。把这两个命令做成稳定
     * 回调、在视口就绪后填进 ref，这条环就断开了 —— 而且选区每帧请求的帧仍然落到
     * 同一个内核。
     */
    const earlyViewportRef = React.useRef<{
        requestFrame: () => void;
        centerOnPitch: (pitch: number) => void;
    } | null>(null);
    const requestFrame = React.useCallback(() => earlyViewportRef.current?.requestFrame(), []);
    const centerOnPitch = React.useCallback(
        (pitch: number) => earlyViewportRef.current?.centerOnPitch(pitch),
        [],
    );

    /** 选区（handle 集合 + 锚点 + 框选预览）。 */
    const editorSelection = useMidiEditorSelection({
        notes,
        displayNotes,
        baseNotes,
        requestFrame,
        marqueeRef,
    });
    const {
        selection,
        selectionIntentional,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        selectedNotes,
        applySelection,
        selectedIndices,
        applySelectionIndices,
        selectAgainst,
        readSelected,
        readSelectionPreview,
        updateMarqueePreview,
        commitMarqueeSelection,
        clearMarqueePreview,
    } = editorSelection;

    /*
     * 会话层（读 / 写 / 乐观事务 / 错误与提示）。见 `useMidiTakeSession` 头注。
     *
     * 【为什么在视口之前】`refreshTake` 首次打开时要把音高中置，而中置是视口命令；
     * 视口又要等内容长度（内容 + 快照）。会话只拿到一个"中置"的稳定回调，
     * 真正的视口在下面就绪后填进 `earlyViewportRef`。
     */
    const session = useMidiTakeSession({
        clipId,
        takeId,
        isMidiClip,
        bindingKey,
        dispatch,
        t,
        notesRef,
        pendingRef,
        commitConfirmed,
        setPendingEdit,
        clearTransient,
        selectionRef,
        selectionIntentionalRef,
        applySelection,
        centerOnPitch,
    });
    const {
        snapshot,
        snapshotRef,
        phase,
        previewDraft,
        setPreviewDraft,
        busy,
        error,
        errorDetail,
        notice,
        setError,
        showError,
        reportFailure,
        showNotice,
        refreshTake,
        beginCommit,
        flushCommit,
        commitOps,
        invalidateWrites,
    } = session;

    /*
     * 试听设置**草稿优先**：用户刚在对话框里关掉试听，下一次点击就该是静音，
     * 而不是等一次 IPC 回读。工具条的试听按钮读的也是这一份。
     */
    const preview: MidiPreviewSettings | null = previewDraft ?? snapshot?.data.preview ?? null;
    /** 试听（界面反馈，见 `useMidiAudition` 头注）。 */
    const { audition, startAudition, stopAudition, auditionDrawNote } = useMidiAudition({
        preview,
        auditionWhileDrawing: midiSettings.auditionWhileDrawing,
    });

    // ── 状态 ────────────────────────────────────────────────────────
    const [expressionKind, setExpressionKind] = React.useState<"pitch_bend" | "cc">("pitch_bend");
    const [expressionController, setExpressionController] = React.useState(1);
    const [expressionChannel, setExpressionChannel] = React.useState<number | null>(null);
    const [ghostNotes, setGhostNotes] = React.useState<MidiNote[]>([]);
    const [noteClipboard, setNoteClipboard] = React.useState<MidiNote[]>([]);
    const [dialogs, setDialogs] = React.useState<MidiEditorDialogs>(EMPTY_DIALOGS);
    const [quantizeTarget, setQuantizeTarget] = React.useState<"start" | "end" | "both">("both");
    const [quantizeStrength, setQuantizeStrength] = React.useState(100);
    const [transposeSemitones, setTransposeSemitones] = React.useState(1);
    const [legatoMode, setLegatoMode] = React.useState<"next" | "overlap" | "fixed">("next");
    const [legatoOverlapMs, setLegatoOverlapMs] = React.useState(10);
    const [legatoFixedSec, setLegatoFixedSec] = React.useState(0.5);
    const [velocityFixedValue, setVelocityFixedValue] = React.useState(100);
    /** 人性化的两个半径（力度 / 毫秒）。对话框只改草稿，确定时一次提交。 */
    const [humanizeVelocityRange, setHumanizeVelocityRange] = React.useState(12);
    const [humanizeTimingMs, setHumanizeTimingMs] = React.useState(8);
    // ── refs（手势期间的可变状态）────────────────────────────────────
    /** 音阶吸附的**最新**实现（每渲染更新；手势里按 ref 读，避免闭包过期）。 */
    const snapPitchRef = React.useRef<(pitch: number) => number>((pitch) => pitch);
    /**
     * 同一时刻只允许一个手势。
     *
     * 【为什么由模型持有】悬停层要回答"现在有没有手势"，手势状态机要写它，
     * 画布入口要读它 —— 三处读的必须是**同一个** ref，否则"第二根手指按下"、
     * "收尾后重算悬停"这些路径就会各看各的。
     */
    const gestureRef = React.useRef<GestureState | null>(null);
    /** 取消当前手势（Escape / 历史跳转 / 宿主改了内容）。 */
    const gestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);
    const longPressTimerRef = React.useRef<number | null>(null);

    const lengthSec = Math.max(0.1, snapshot?.data.lengthSec ?? 4);

    /*
     * 编辑器的**音乐时间**来自 take 自己，而不是工程。
     *
     * 140 BPM 的 MIDI 导入到 120 BPM 的工程里，音符的源域秒是按 140 BPM 记的。
     * 网格若按工程 BPM 画，每一拍都会偏移 —— 音符落在小节线之间，量化也“对不齐”。
     */
    const takeTempo = React.useMemo(
        () => ({
            sourceBpm: snapshot?.data.sourceBpm ?? 0,
            tempoMap: snapshot?.data.tempoMap ?? [],
            timeSignatures: snapshot?.data.timeSignatures ?? [],
        }),
        [snapshot],
    );
    const editorBpm = takeTempo.sourceBpm > 0 ? takeTempo.sourceBpm : bpm;
    const editorBeatsPerBar = React.useMemo(
        () => takeBeatsPerBar(takeTempo) ?? Math.max(1, Math.round(beatsPerBar || 4)),
        [beatsPerBar, takeTempo],
    );
    const editorTempoMap = React.useMemo(
        () => buildTempoMapFromTake(takeTempo) ?? tempoMap,
        [takeTempo, tempoMap],
    );

    /**
     * **画布长度**（不是 take 的内容长度）。
     *
     * 【为什么必须分开】`length_sec` 决定"播到哪里"，不决定"能画到哪里"。音符
     * 可以落在片段之外 —— 这与 REAPER 的 MIDI item 一致。画布按内容长度 + 一小节
     * 余量展开，用户才不会"画到边上就看不见"。见方案 §5.5。
     */
    const contentLengthSec = React.useMemo(() => {
        const barSec = (60 / Math.max(1, editorBpm)) * Math.max(1, editorBeatsPerBar);
        const visible = pending?.after ?? notes;
        const maxEnd = visible.reduce((max, note) => Math.max(max, note.endSec), 0);
        return Math.max(lengthSec, maxEnd) + barSec;
    }, [editorBpm, editorBeatsPerBar, lengthSec, notes, pending]);

    /**
     * MIDI 自己的网格 / 吸附划分。
     *
     * 【为什么读 midiSettings 而不是 session.grid】时间轴的网格服务于 clip 边界，
     * MIDI 的网格服务于音符起止：常用划分不同，共用一个开关会让“为了把音符对到
     * 1/16 而改整个工程”成为唯一路径（见 features/midiEditor/settings.ts）。
     * `followArrangeGrid` 是唯一的例外，且必须由用户显式打开。
     */
    const grid: GridSize = midiSettings.followArrangeGrid
        ? timelineSnap.snapSpacing
        : midiSettings.grid;
    const snapEnabled = midiSettings.snapEnabled;
    const showGhosts = midiSettings.showGhosts;
    const gridSec = React.useMemo(() => gridSecFor(editorBpm, grid), [editorBpm, grid]);
    const minLengthSec = React.useMemo(() => minNoteLengthSec(gridSec), [gridSec]);
    /**
     * 新音符的默认长度（秒）。
     *
     * 【为什么用同一个 `gridSecFor`】默认长度与网格是**同一种量**（音乐时值的划分），
     * 换算必须走同一个函数 —— 各写一份 BPM 换算，在 6/8 或变速工程里就会分叉。
     */
    const noteLengthSec = React.useMemo(
        () => gridSecFor(editorBpm, midiSettings.noteLength),
        [editorBpm, midiSettings.noteLength],
    );

    /** 工程音阶（与参数编辑器**同一份**状态：自定义音阶优先，否则基础音阶）。 */
    const projectScale = React.useMemo<ScaleLike | undefined>(
        () =>
            project.useCustomScale && project.customScale
                ? project.customScale.notes
                : project.baseScale,
        [project],
    );
    /** 当前要画的音级集合（空 = 不高亮）。 */
    const scaleNotes = React.useMemo<readonly number[]>(() => {
        if (scaleHighlightMode !== "always") return [];
        const scale = effectiveScaleAtSec(editorTempoMap, 0, projectScale);
        return scale ? resolveScaleNotes(scale) : [];
    }, [editorTempoMap, projectScale, scaleHighlightMode]);
    /** 音阶吸附：±1 半音内才修正（大跳不吸，避免"画到别的八度"）。 */
    const snapPitchToScale = React.useCallback(
        (pitch: number): number => {
            if (!midiSettings.scaleSnap) return pitch;
            const scale = effectiveScaleAtSec(editorTempoMap, 0, projectScale);
            if (!scale) return pitch;
            const candidate = snapToScale(pitch, scale);
            return Math.abs(candidate - pitch) <= 1 ? candidate : pitch;
        },
        [editorTempoMap, midiSettings.scaleSnap, projectScale],
    );
    snapPitchRef.current = snapPitchToScale;

    const cachedSession = React.useMemo(() => readMidiSession(bindingKey), [bindingKey]);

    const viewportApi = useMidiViewportState({
        lengthSec: contentLengthSec,
        primaryUnit: primaryTimeUnit,
        secondaryUnit: secondaryTimeUnit,
        bpm: editorBpm,
        beatsPerBar: editorBeatsPerBar,
        grid,
        minLabelSpacingPx: rulerLabelSpacingPx,
        minGridSpacingPx: timelineSnap.gridMinSpacingPx,
        swingPercent: midiSettings.swingEnabled ? midiSettings.swingPercent : 0,
        tempoMap: editorTempoMap,
        wheelBindings,
        initialViewport: cachedSession?.viewport ?? null,
        restoreKey: bindingKey,
    });
    const { readViewport, subscribe } = viewportApi;

    /**
     * 视口 API 的**最新值**（命令式访问用）。
     *
     * 【为什么不能把 `viewportApi` 放进 effect 的依赖】它每次渲染都返回一个新的
     * 对象字面量（成员都是稳定的 useCallback，但袋子本身每次都是新的）。写进依赖
     * 等于“每次渲染都变”，effect 会因此每渲染后重跑、各自 setState、再渲染 ——
     * 浏览器里报 Maximum update depth exceeded。
     */
    const viewportRef = React.useRef(viewportApi);
    viewportRef.current = viewportApi;
    /*
     * 填上"视口就绪之前就要能调用"的两个命令（见 `earlyViewportRef`）。
     *
     * 【为什么在渲染期赋值】与 `viewportRef.current = viewportApi` 同一条：这里写的是
     * 一个 ref，不触发渲染；而任何事件（选区请求帧 / 首次打开中置音高）都发生在
     * 本次提交之后，读到的必然是最新视口。
     */
    earlyViewportRef.current = {
        requestFrame: () => viewportApi.kernel.requestFrame(),
        centerOnPitch: viewportApi.centerOnPitch,
    };

    /*
     * 传输层（播放头镜像 / 定位 / 标尺拖动）单独成 hook，见 `useMidiTransport`。
     *
     * 【为什么在视口之后】定位会顺带滚动视口（`locateClipStart`），需要
     * `viewportRef`；而视口 API 在模型顶部就绪。
     */
    const transport = useMidiTransport({
        clip,
        dispatch,
        store,
        gridSec,
        snapEnabled,
        isNoSnapEvent,
        readViewport,
        subscribeViewport: viewportApi.subscribe,
        viewportRef,
    });
    const { playheadSecRef, seekToSource, locateClipStart, seekClipEdge, onRulerPointerDown } =
        transport;

    const colors = React.useMemo(() => resolveMidiEditorColors(isDark), [isDark]);
    const timeContext = React.useMemo<TimeFormatContext>(
        () => ({
            bpm: editorBpm,
            beatsPerBar: editorBeatsPerBar,
            grid,
            tempoMap: editorTempoMap,
        }),
        [editorBpm, editorBeatsPerBar, editorTempoMap, grid],
    );

    /*
     * 读数层（四类读数、一个开关）。见 `useMidiReadout` 的头注。
     *
     * 容器 rect 取**面板根节点**：指针气泡与轴列气泡都在面板坐标系里定位，因此同一个
     * 节点既能服务卷帘、琴键，也能服务 lane（lane 在滚动容器之外）。
     */
    const readout = useMidiReadout({
        enabled: showParamValuePopup,
        getContainerRect: () => rootRef.current?.getBoundingClientRect() ?? null,
    });
    /** 绝对位置：项目当前主时间单位（与标尺、光标读数、片段提示**同一个**函数）。 */
    const readoutPosition = React.useCallback(
        (sec: number) =>
            formatCursorTime(primaryTimeUnit, secondaryTimeUnit, sec, timeContext).primaryLabel,
        [primaryTimeUnit, secondaryTimeUnit, timeContext],
    );
    /**
     * 控制器行画的就是这一份（弯音 / 某一个 CC 号的事件表）。
     *
     * 【为什么必须 memo】它进了 `onExpressionPointerMove` 的依赖数组。裸表达式
     * （`snapshot?.data.expression ?? []`）每次渲染都产生一个新数组，那个 useCallback
     * 会跟着每次渲染重建 —— 悬停监听的 identity 也就跟着变。
     */
    const expressionEvents = React.useMemo<readonly MidiExpressionEvent[]>(
        () => snapshot?.data.expression ?? [],
        [snapshot],
    );
    /*
     * 控制器事件的**同步镜像**。
     *
     * 【为什么由模型持有】命令层（先建立）与控制器手势层（后建立）都要读它；
     * 让模型持有这份镜像，两层就都只依赖一个 ref，不必互相等待。
     */
    const expressionEventsRef = React.useRef<readonly MidiExpressionEvent[]>(expressionEvents);
    expressionEventsRef.current = expressionEvents;
    /** 当前要画的源（弯音 / 某个 CC）。 */
    const expressionSource = React.useMemo<MidiExpressionSource>(
        () =>
            expressionKind === "pitch_bend"
                ? { kind: "pitch_bend" }
                : { kind: "control_change", controller: expressionController },
        [expressionController, expressionKind],
    );

    /**
     * 新点写进哪个通道。
     *
     * 【为什么不是 `expressionChannel`】它可以是 null（"全部通道"只用于**显示**）。
     * 写事件必须有具体通道：优先用选中的唯一通道，其次通道 1 —— 与 DAW 里
     * "没选通道就写第一条"的默认一致。
     */
    const expressionEditChannel = React.useMemo(() => {
        if (expressionChannel != null) return expressionChannel;
        const channels = new Set(
            indicesOfHandles(notes, selection).map(
                (index) => Math.round(notes[index]!.channel) & 15,
            ),
        );
        if (channels.size === 1) return [...channels][0]!;
        return 0;
    }, [expressionChannel, notes, selection]);

    /*
     * 控制器行**是否只读**（以及原因）。
     *
     * 【为什么提前到命令层之前】lane 右键菜单的命令要读它（只读时写入项禁用）。
     * 放在 `useMidiCommands` 之后会形成"命令层引用尚未声明的变量"。
     */
    const expressionRoundTrip = snapshot?.expressionRoundTrip ?? "full";
    const laneReadonly = midiSettings.lane === "expression" && expressionRoundTrip !== "full";
    const laneReadonlyReason = laneReadonly ? t("midi_lane_roundtrip_partial") : null;
    /** 相对时长 / 增量：零基点的时长格式化（淡化长度浮标用的是同一个）。 */
    const readoutDuration = React.useCallback(
        (sec: number) => formatDurationUnit(primaryTimeUnit, sec, timeContext),
        [primaryTimeUnit, timeContext],
    );

    /*
     * 视口变化（滚动 / 缩放 / 手势请求的帧）都要重绘画布。
     *
     * 【为什么注册成内核图层】滚动与框选都只改 ref 并 `requestFrame()`：内核把同一帧里
     * 的所有请求合并成一次 `paintNow`，这里再转成一次画布重绘。若仍然用
     * `subscribe(repaint)` + 每个 move 直接 `repaint()`，120Hz 指针就会画出 120 帧
     * 谁也看不到的中间态。
     */
    React.useEffect(
        () => viewportApi.kernel.subscribeFrame({ name: "midi-panel", paint: () => repaint() }),
        [repaint, viewportApi.kernel],
    );

    /*
     * 视口回写会话缓存（100ms 节流）。
     *
     * 【为什么不 setState】视口是“用户离开时停在哪”的意图，不是渲染输入；写缓存
     * 不触发任何渲染。节流让连续滚动只写最后一次。
     */
    React.useEffect(() => {
        if (!bindingKey) return;
        let handle: number | null = null;
        const flush = () => {
            handle = null;
            writeMidiSession(bindingKey, { viewport: viewportRef.current.captureViewport() });
        };
        const unsubscribe = subscribe(() => {
            if (handle != null) return;
            handle = window.setTimeout(flush, 100);
        });
        return () => {
            unsubscribe();
            if (handle != null) window.clearTimeout(handle);
            flush();
        };
    }, [bindingKey, subscribe]);

    // ── 能力位 ──────────────────────────────────────────────────────
    /*
     * 插件里**只有活动 take 可写**：宿主的 `MIDI_SetAllEvts` 只对活动 take 开放，对其它
     * take 的写请求会被回成一句英文错误（"MIDI editing is limited to the active take
     * of a host item"）。与其让用户点一下再看到那句英文，不如在这里就把"不可写"算出来：
     * 工具条显示「只读：宿主只允许编辑活动 Take」，写入口全部消失。
     *
     * 独立 App 不受此限（后端本来就允许写任意 take）。
     */
    const takeReadonly =
        isPluginMode() && clip?.activeTakeId != null && takeId !== clip.activeTakeId;
    const canWrite = (!isPluginMode() || canWriteHostMidi()) && !takeReadonly;
    /**
     * 释放力度能否**读回**。
     *
     * 【为什么插件里恒为假】REAPER 的 `MIDI_GetNote` 不返回 note-off velocity（见
     * `host/reaper/midi.rs`），写进去的值读回来永远是 0。因此该字段在插件里"只写不读"：
     * 编辑框仍可用（写是有效的），但界面要标注"宿主读回时不可用"，否则用户会以为
     * 自己刚填的 64 被吃掉了。
     */
    const releaseVelocityRoundTrip = !isPluginMode();
    const caps: MidiMenuCaps = React.useMemo(
        () => ({
            canWrite,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: isPluginMode() && canReadHostMidi(),
            canChangeRole: true,
        }),
        [canWrite],
    );

    // ── 悬停 ────────────────────────────────────────────────────────
    /*
     * 一个下标、一个读数、一条重算路径（见 `useMidiEditorHover` 头注）。
     *
     * 【为什么"手势进行中"是一个回调】手势状态住在下面（`gestureRef`），而悬停层
     * 只需要回答"现在有没有手势"。传回调而不是 ref，悬停层就不必知道手势的形状。
     */
    const isGestureActive = React.useCallback(() => gestureRef.current != null, [gestureRef]);
    const hover = useMidiEditorHover({
        liveNotes,
        applyHoverIndex,
        readHoverIndex,
        readout,
        scrollerRef: viewportApi.scrollerRef,
        readViewport,
        lengthSec,
        readoutPosition,
        readoutDuration,
        subscribePaint,
        isGestureActive,
        t,
        tVars,
    });
    const { clearHover, showNoteHoverAt, clearHoverKeepPointer } = hover;

    // ── 鬼影 ────────────────────────────────────────────────────────
    /**
     * 鬼影的**内容键**：`takeId:contentHash` 拼成的字符串。
     *
     * 【为什么必须是字符串】此前依赖的是 `clip.takes` 这个**数组身份**。时间线每 250ms
     * 刷新一次，数组每次都是新的 ⇒ 只要有别的 take，这个 effect 每帧都重发 N 次
     * `getMidiTake`。内容没变就不该重读；而"内容有没有变"只有一个稳定判据：哈希。
     */
    const ghostKey = React.useMemo(
        () =>
            (clip?.takes ?? [])
                .filter((entry) => entry.id !== takeId)
                .map((entry) => entry.id + ":" + (entry.midiTakeContentHash ?? ""))
                .join(","),
        [clip?.takes, takeId],
    );

    React.useEffect(() => {
        if (!showGhosts || !clipId || ghostKey === "") {
            setGhostNotes([]);
            return;
        }
        let cancelled = false;
        void (async () => {
            const collected: MidiNote[] = [];
            // 逐个 take **串行**读：一次打出八条 IPC 会让主线程上的编辑回包排在它们后面。
            for (const id of ghostKey.split(",").map((part) => part.split(":")[0]!)) {
                try {
                    const result = await paramsApi.getMidiTake(clipId, id);
                    if (cancelled) return;
                    if (result?.ok && result.snapshot) {
                        collected.push(...normalizeMidiTakeSnapshot(result.snapshot).data.notes);
                    }
                } catch {
                    // 某个 take 读不到就少画一层：鬼影是参考，不是数据源。
                }
            }
            if (!cancelled) setGhostNotes(collected);
        })();
        return () => {
            cancelled = true;
        };
    }, [clipId, ghostKey, showGhosts]);

    // ── 快捷键列 ────────────────────────────────────────────────────
    /**
     * 吸附修饰键的**可发现性**提示（不写死 "Shift"：键位由用户配置）。
     * 空串 = 没有绑定，不显示。
     */
    const snapModifierHint = React.useMemo(() => {
        const bindings = keybindings["modifier.noteNoSnap"];
        const text = bindings && bindings.length > 0 ? formatKeybinding(bindings[0]!, "") : "";
        return text ? tVars("midi_snap_modifier_hint", { key: text }) : "";
    }, [keybindings, tVars]);
    const shortcutLabels = React.useMemo<MidiMenuShortcuts>(() => {
        const labels: MidiMenuShortcuts = {};
        for (const [command, actionId] of Object.entries(MIDI_COMMAND_ACTION_IDS)) {
            const bindings = keybindings[actionId as keyof typeof keybindings];
            if (!bindings || bindings.length === 0) continue;
            const text = formatKeybinding(bindings[0]!, "");
            if (text) labels[command as MidiEditCommand] = text;
        }
        return labels;
    }, [keybindings]);

    // ── 菜单 ────────────────────────────────────────────────────────
    /*
     * 上下文菜单（音符 / 控制器行两套落点，一条打开路径）。
     *
     * 【为什么在命令层之前】命令层要读 `menuPointerRef` / `laneMenuRef`：
     * 菜单项的 `runCommand` 必须看到"打开菜单那一刻"的事实，而那时 React state
     * 可能还没提交到闭包里。
     */
    const menuApi = useMidiEditorMenu({
        baseNotes,
        readViewport,
        scrollerRef: viewportApi.scrollerRef,
        selectionRef,
        selectAgainst,
        selectedNotes,
        clip,
        playheadSecRef,
        canWrite,
        caps,
        showGhosts,
        showMidiLayer: timelineSnap.showMidiNotesInParamEditor,
        role: (snapshot?.role ?? "midi_take") as "midi_take" | "pitch_reference",
        clipboardCount: noteClipboard.length,
        noteCount: displayNotes.length,
        shortcuts: shortcutLabels,
        midiSnapEnabled: snapEnabled,
        midiGrid: grid,
        laneReadonly,
        t,
    });
    const {
        menu,
        setMenu,
        menuEntries,
        menuPointerRef,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        laneMenuRef,
        closeLaneMenu,
        openMenuAt,
    } = menuApi;

    // ── 编辑命令 ────────────────────────────────────────────────────
    /*
     * 命令层：菜单 / 快捷键 / 菜单栏共用的一条入口（见 useMidiCommands 头注）。
     *
     * 【为什么是"上下文对象"而不是几十个位置参数】这里的依赖都是面板的**稳定**
     * 句柄（ref、state setter、已 memo 的回调）。对象字面量每次渲染重建一次，
     * 但字段本身的 identity 不变 —— 与直接闭包捕获的语义完全一致。
     */
    const commands = useMidiCommands({
        clip,
        takeId,
        snapshotRef,
        pendingRef,
        notesRef,
        previewDraft,
        setPreviewDraft,
        playheadSecRef,
        viewportRef,
        readViewport,
        menuPointerRef,
        laneMenuRef,
        expressionEventsRef,
        expressionSource,
        expressionEditChannel,
        laneReadonly,
        noteClipboard,
        setNoteClipboard,
        selectionRef,
        midiSettings,
        timelineSnap,
        gridSec,
        noteLengthSec,
        lengthSec,
        editorBpm,
        snapEnabled,
        showGhosts,
        snapPitch: snapPitchToScale,
        commitOps,
        baseNotes,
        selectedIndices,
        applySelectionIndices,
        refreshTake,
        reportFailure,
        showError,
        showNotice,
        setDialogs,
        dispatch,
        t,
    });
    const {
        pasteAnchorSec,
        insertNotesAt,
        commitNextNotes,
        setVelocityFixed,
        changeRole,
        setPitchReferenceOptions,
        applyPreview,
        patchPreview,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        patchMidiSettings,
        setLane,
        setLaneVisible,
        toggleChannelFilter,
        createNoteAt,
        stretchSelection,
        fitLengthToContent,
        copySelectionAsSmf,
        pasteFromSmf,
        runCommand,
    } = commands;

    /*
     * 以下六个值是**视图层直接读**的派生值，不是命令：
     * - `preview`：工具条试听按钮的当前态（草稿优先）；
     * - `lane` / `laneVisible`：控制器行按钮的标签与激活态；
     * - `expressionRoundTrip` / `laneReadonly` / `laneReadonlyReason`：锁图标与原因。
     *
     * 【为什么留在本体】它们没有"动作"，只有"当前是什么"；放进命令 hook 会让那个
     * hook 同时承担读取与写入，正是拆分要消除的耦合。
     */
    const lane = midiSettings.lane;
    const laneVisible = midiSettings.laneVisible;
    const laneHeightPx = midiSettings.laneHeightPx;
    /** 折叠前的高度（只在内存里；不落盘 —— 它是"刚才多高"，不是偏好）。 */
    const lastExpandedLaneHeightRef = React.useRef<number>(MIDI_LANE_HEIGHT.default);
    /**
     * 提交一次控制器行高度（拖拽松手 / 键盘 / 双击复位共用）。
     *
     * 三条语义：
     * 1. 展开时拖到 `collapseBelow` 以下 ⇒ 折叠，并记住刚才的高度；
     * 2. 折叠时向上拖 ≥ 8px ⇒ 恢复，高度回到上次记住的值；
     * 3. 其余情况按钳制后的值写入设置。
     */
    const commitLaneHeight = React.useCallback(
        (px: number) => {
            const next = Number.isFinite(px) ? Math.round(px) : MIDI_LANE_HEIGHT.default;
            if (!midiSettings.laneVisible) {
                if (next < 8) return;
                patchMidiSettings({
                    laneVisible: true,
                    laneHeightPx: Math.max(
                        MIDI_LANE_HEIGHT.min,
                        Math.min(MIDI_LANE_HEIGHT.max, lastExpandedLaneHeightRef.current),
                    ),
                });
                return;
            }
            if (next < MIDI_LANE_HEIGHT.collapseBelow) {
                lastExpandedLaneHeightRef.current = Math.max(
                    MIDI_LANE_HEIGHT.min,
                    midiSettings.laneHeightPx,
                );
                patchMidiSettings({ laneVisible: false });
                return;
            }
            patchMidiSettings({
                laneVisible: true,
                laneHeightPx: Math.max(MIDI_LANE_HEIGHT.min, Math.min(MIDI_LANE_HEIGHT.max, next)),
            });
        },
        [midiSettings.laneHeightPx, midiSettings.laneVisible, patchMidiSettings],
    );
    const toggleScaleHighlight = React.useCallback(() => {
        dispatch(setScaleHighlightMode(scaleHighlightMode === "always" ? "off" : "always"));
    }, [dispatch, scaleHighlightMode]);
    const resetLaneHeight = React.useCallback(() => {
        patchMidiSettings({
            laneVisible: true,
            laneHeightPx: MIDI_LANE_HEIGHT.default,
        });
    }, [patchMidiSettings]);

    /** 画布坐标（视口坐标：0 = 卷帘左缘）。 */
    const canvasPoint = React.useCallback(
        (event: { clientX: number; clientY: number }) => {
            const rect = viewportApi.scrollerRef.current?.getBoundingClientRect();
            if (!rect) return { x: 0, y: 0 };
            return { x: event.clientX - rect.left, y: event.clientY - rect.top };
        },
        [viewportApi.scrollerRef],
    );

    // ── 手势状态机 ──────────────────────────────────────────────────
    /*
     * 一个 `gestureRef`、window 级的 move / up / cancel、边缘滚屏、光标
     * （见 `useMidiEditorGestures` 头注）。
     */
    const gestures = useMidiEditorGestures({
        canWrite,
        marqueeRef,
        snapGuideRef,
        draftRef,
        snapshotRef,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        repaint,
        canvasPoint,
        readViewport,
        viewportRef,
        readout,
        readoutPosition,
        readoutDuration,
        t,
        clearHover,
        showNoteHoverAt,
        clearMarqueePreview,
        commitMarqueeSelection,
        updateMarqueePreview,
        selectAgainst,
        applySelection,
        openMenuAt,
        beginCommit,
        flushCommit,
        insertNotesAt,
        createNoteAt,
        seekToSource,
        stopAudition,
        auditionDrawNote,
        snapPitchRef,
        kbNoSnap,
        kbFineAdjust,
        gridSec,
        snapEnabled,
        lengthSec,
        noteLengthSec,
        minLengthSec,
        midiSettings,
        showNotice,
        longPressTimerRef,
        gestureRef,
        gestureEndRef,
    });
    const { beginGesture, applyCursor, toolDefaultCursor } = gestures;

    // ── 画布指针 ────────────────────────────────────────────────────
    /*
     * 命中什么、按了什么修饰键、于是开哪一种手势（见
     * `useMidiEditorCanvasHandlers` 头注）。
     */
    const canvasHandlers = useMidiEditorCanvasHandlers({
        snapshotRef,
        canWrite,
        gestureRef,
        gestureEndRef,
        beginGesture,
        canvasPoint,
        readViewport,
        applyCursor,
        toolDefaultCursor,
        clearHover,
        showNoteHoverAt,
        clearHoverKeepPointer,
        openMenuAt,
        repaint,
        baseNotes,
        liveNotes,
        draftRef,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        applySelection,
        selectAgainst,
        commitOps,
        startAudition,
        longPressTimerRef,
        kbMultiSelect,
        kbRangeSelect,
        kbCopyDrag,
        kbNoSnap,
        gridSec,
        snapEnabled,
    });
    const {
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
    } = canvasHandlers;

    // ── 控制器行手势 ─────────────────────────────────────────────────
    /*
     * 力度柱与控制器点的指针语义（见 `useMidiEditorLaneGestures` 头注）。
     *
     * 【为什么在 `beginGesture` 之后】力度手势与卷帘手势共用同一条收尾路径：
     * 松手时 `finishGesture` 按 `gesture.kind` 分派提交。两者共享"一次只允许一个
     * 手势"这条不变量，因此必须由同一份 `gestureRef` 把关。
     */
    const laneGestures = useMidiEditorLaneGestures({
        snapshotRef,
        canWrite,
        laneReadonly,
        gridSec,
        snapEnabled,
        lengthSec,
        kbNoSnap,
        kbMultiSelect,
        kbRangeSelect,
        baseNotes,
        selectionRef,
        selectAgainst,
        beginGesture,
        gestureRef,
        draftRef,
        laneMenuRef,
        setLaneMenu,
        commitOps,
        readout,
        readoutPosition,
        t,
        tVars,
        applyCursor,
        requestFrame,
        readViewport,
        expressionEvents,
        expressionEventsRef,
        expressionKind,
        expressionController,
        expressionChannel,
        expressionEditChannel,
        expressionSource,
    });
    const {
        onVelocityPointerDown,
        onVelocityPointerMove,
        onVelocityPointerLeave,
        onVelocityContextMenu,
        onExpressionPointerDown,
        onExpressionPointerMove,
        onExpressionPointerLeave,
        onExpressionDoubleClick,
        onExpressionContextMenu,
        readExpressionEvents,
    } = laneGestures;

    // ── 快捷键通道 ──────────────────────────────────────────────────
    React.useEffect(() => {
        const onMidiEditOp = (event: Event) => {
            const op = (event as CustomEvent<{ op?: string }>).detail?.op;
            if (typeof op !== "string") return;
            if (!isMidiEditCommand(op)) return;
            if (!isActiveMidiEditorRoot(rootRef.current)) return;
            runCommand(op);
        };
        window.addEventListener("hifi:midiEditOp", onMidiEditOp);
        return () => window.removeEventListener("hifi:midiEditOp", onMidiEditOp);
    }, [rootRef, runCommand]);

    /*
     * Escape：**手势优先**。
     *
     * 拖到一半按 Esc 应当取消这一次拖动（回到 confirmed），而不是清空选区 ——
     * 后者会让用户以为“拖坏了”。没有手势时才清空选择。
     */
    React.useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key !== "Escape") return;
            if (!isActiveMidiEditorRoot(rootRef.current)) return;
            if (gestureRef.current) {
                event.preventDefault();
                event.stopPropagation();
                gestureEndRef.current?.("cancel");
                return;
            }
            if (selectionRef.current.size > 0) {
                event.preventDefault();
                applySelection(new Set(), false);
            }
        };
        window.addEventListener("keydown", onKeyDown, true);
        return () => window.removeEventListener("keydown", onKeyDown, true);
    }, [applySelection, gestureEndRef, gestureRef, rootRef, selectionRef]);

    /*
     * 历史跳转（undo / redo / 操作记录）后**无条件**重读。
     *
     * 【为什么不是看 hash】宿主 undo 的载荷是时间线快照，它不保证推进 MIDI take 的
     * content hash（宿主 MIDI take 要等下一次清单枚举才更新）。旧实现只依赖 hash，
     * 于是“撤销之后画布继续画旧音符，直到用户再点一下”。historyRevision 是
     * 一个不看内容的重读信号：发生过一次历史跳转，就读一次。
     *
     * 【为什么要先取消手势】还挂着的手势草稿会盖住撤销结果 —— 用户会看到
     * “撤销了但音符还是在拖到的位置”。
     */
    const lastHistoryRevisionRef = React.useRef(historyRevision);
    React.useEffect(() => {
        /*
         * 【为什么不再判 `historyRevision === 0`】版本号从 0 开始，第一次历史跳转
         * 之后它就是 1 —— 旧实现拿它当"还没有历史"的哨兵，于是**第一次**撤销被
         * 静默忽略（用户按 Ctrl+Z，音符不动；再按一次才生效）。
         * 用"上一次看到的值"比较就够了：ref 的初值就是当前值。
         */
        if (lastHistoryRevisionRef.current === historyRevision) return;
        lastHistoryRevisionRef.current = historyRevision;
        // 在途写请求作废：迟到的写回包不得覆盖撤销结果。
        invalidateWrites();
        gestureEndRef.current?.("cancel");
        void refreshTake({ silent: true });
    }, [gestureEndRef, historyRevision, invalidateWrites, refreshTake]);

    /*
     * **宿主自己改了 MIDI** 的可见性来源。
     *
     * REAPER 内置编辑器改音符不经过 Redux：清单的 `content_matches` 含 `midi_hash`，
     * 下一轮清单会带回新的 `midiTakeContentHash`。这里观察它（外加音符数 / 角色，
     * 作为 hash 读不到时的兜底），变了就重读一次。
     */
    const boundTake = React.useMemo(() => {
        const takes = clip?.takes ?? [];
        return takes.find((entry) => entry.id === takeId) ?? takes[0] ?? null;
    }, [clip?.takes, takeId]);
    const takeContentKey = boundTake
        ? [
              boundTake.midiTakeContentHash ?? "",
              String(boundTake.midiTakeNoteCount ?? -1),
              boundTake.midiRole ?? "",
          ].join("|")
        : "";
    /*
     * 【为什么要有这条日志】`midiTakeContentHash` 缺失时，变更信号退化成"音符数 + 角色"，
     * 于是"删 4 个再加 4 个"这类改动就看不见了。插件侧曾经**永远**缺失（`workspace`
     * 的 take 投影过了一次 JSON 往返，而 `content_hash` 是 `skip_serializing`，没人重算），
     * 而且完全静默 —— 现场只能靠猜。一次绑定只记一条，不刷屏。
     */
    const hashMissingLoggedRef = React.useRef(false);
    React.useEffect(() => {
        if (boundTake == null) return;
        if (boundTake.midiTakeContentHash) return;
        if (hashMissingLoggedRef.current) return;
        hashMissingLoggedRef.current = true;
        frontendLog(
            "warn",
            "[midi] take content hash missing; change detection falls back to note count",
        );
    }, [boundTake]);

    const lastTakeContentKeyRef = React.useRef(takeContentKey);
    React.useEffect(() => {
        if (lastTakeContentKeyRef.current === takeContentKey) return;
        const previous = lastTakeContentKeyRef.current;
        lastTakeContentKeyRef.current = takeContentKey;
        // 绑定切换的那一帧不算"宿主改了内容"（openBinding 会自己读一次）。
        if (!previous || !takeContentKey) return;
        invalidateWrites();
        gestureEndRef.current?.("cancel");
        void refreshTake({ silent: true });
    }, [gestureEndRef, invalidateWrites, refreshTake, takeContentKey]);

    // ── 派生 ────────────────────────────────────────────────────────
    const visibleNotes = displayNotes;
    const consumeWindow = React.useMemo(() => (clip ? clipSourceWindow(clip) : null), [clip]);
    /*
     * 本实例是否"活跃"（决定菜单栏里有没有 MIDI 段、以及 window 级命令由谁执行）。
     *
     * 【为什么读 store 而不是 state】活跃实例是模块级单值：它由 pointerdown 写入，
     * 由另一个面板的 pointerdown 抢走。`useSyncExternalStore` 是唯一能把它变成
     * 可渲染事实的方式，而且不会漏掉"另一个实例抢走"这个方向。
     */
    const isActive = React.useSyncExternalStore(
        subscribeActiveMidiEditorRoot,
        () => isActiveMidiEditorRoot(rootRef.current),
        () => false,
    );
    /** 播放头是否落在当前片段内（决定「在播放头处分割」是否可用）。 */
    const playheadInClip = React.useMemo(
        () => clip != null && projectToSource(clip, playheadSecRef.current) != null,
        [clip, playheadSecRef],
    );
    const readPlayheadSourceSec = React.useCallback(
        () => (clip ? projectToSource(clip, playheadSecRef.current) : null),
        [clip, playheadSecRef],
    );

    return {
        // 数据
        clip,
        isMidiClip,
        takeId,
        snapshot,
        notes: visibleNotes,
        selection,
        selectedNotes,
        readSelected,
        noteCount: visibleNotes.length,
        selectedCount: selectedNotes.length,
        expressionEvents,
        ghostNotes,
        lengthSec,
        gridSec,
        minLengthSec,
        grid,
        followArrangeGrid: midiSettings.followArrangeGrid,
        snapEnabled,
        snapModifierHint,
        isNoSnapEvent,
        midiSettings,
        patchMidiSettings,
        colors,
        isDark,
        fontFamily,
        scaleNotes,
        timeContext,
        primaryTimeUnit,
        editorBpm,
        editorBeatsPerBar,
        editorTempoMap,
        consumeWindow,
        isActive,
        playheadInClip,
        readPlayheadSourceSec,
        // 能力
        canWrite,
        takeReadonly,
        releaseVelocityRoundTrip,
        caps,
        // 状态
        phase,
        loading: phase === "opening" && snapshot == null,
        pending,
        busy,
        error,
        errorDetail,
        notice,
        setError,
        // 试听（草稿优先，见 previewDraft）
        preview,
        audition,
        patchPreview,
        toggleChannelFilter,
        // 传输
        isPlaying,
        locateClipStart,
        // lane / 视图
        lane,
        laneVisible,
        laneHeightPx,
        commitLaneHeight,
        resetLaneHeight,
        scaleHighlightMode,
        toggleScaleHighlight,
        laneReadonly,
        laneReadonlyReason,
        expressionRoundTrip,
        setLane,
        setLaneVisible,
        expressionKind,
        setExpressionKind,
        expressionController,
        setExpressionController,
        expressionChannel,
        setExpressionChannel,
        // 视口
        viewportApi,
        reportCanvasSize: viewportApi.reportCanvasSize,
        subscribePaint,
        readViewport,
        /**
         * 画布 / 力度 lane / 检查器**唯一**允许读的音符表
         * （`draft ?? pending.after ?? confirmed`）。见 `readDisplayNotes` 的说明。
         */
        readDisplayNotes,
        readExpressionEvents,
        expressionEditChannel,
        readSelectionPreview,
        readHoverIndex,
        // refs
        draftRef,
        marqueeRef,
        snapGuideRef,
        readout,
        readoutPosition,
        readoutDuration,
        rootRef,
        displayNotesRef,
        selectionIntentional,
        // 交互
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onVelocityPointerDown,
        onVelocityPointerMove,
        onVelocityPointerLeave,
        onExpressionPointerDown,
        onExpressionPointerMove,
        onExpressionPointerLeave,
        onExpressionDoubleClick,
        onVelocityContextMenu,
        onExpressionContextMenu,
        onRulerPointerDown,
        seekClipEdge,
        // 菜单
        menu,
        setMenu,
        menuEntries,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        closeLaneMenu,
        runCommand,
        // 对话框
        dialogs,
        setDialogs,
        quantizeTarget,
        setQuantizeTarget,
        quantizeStrength,
        setQuantizeStrength,
        transposeSemitones,
        setTransposeSemitones,
        legatoMode,
        setLegatoMode,
        legatoOverlapMs,
        setLegatoOverlapMs,
        legatoFixedSec,
        setLegatoFixedSec,
        velocityFixedValue,
        setVelocityFixedValue,
        humanizeVelocityRange,
        setHumanizeVelocityRange,
        humanizeTimingMs,
        setHumanizeTimingMs,
        // 命令（对话框提交用）
        commitNextNotes,
        commitOps,
        applyPreview,
        changeRole,
        setPitchReferenceOptions,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        setVelocityFixed,
        stretchSelection,
        fitLengthToContent,
        copySelectionAsSmf,
        pasteFromSmf,
        quantizeNotesLocal,
        transposeNotesLocal,
        legatoNotesLocal,
        canImportMidiAsClip,
        noteClipboard,
        insertNotesAt,
        pasteAnchorSec,
        // i18n
        t,
        tVars,
    };
}

export type MidiEditorModel = ReturnType<typeof useMidiEditorModel>;
