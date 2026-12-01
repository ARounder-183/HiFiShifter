/**
 * MIDI 音符编辑器的面板模型。
 *
 * # 它负责什么
 *
 * 会话（打开一次 / 静默刷新 / 视口与选区恢复）、乐观事务（confirmed / pending /
 * draft）、手势（REAPER 指针表）、命令派发、菜单与对话框状态。**不负责**任何像素：
 * 绘制由 `MidiEditorNotesCanvas` 从 ref 读，投影由 `midiViewport` 算。
 *
 * # 五条硬约束
 *
 * 1. **一个外壳**：绑定为空不是“换一个页面”，只是“没有内容”。模型因此接受
 *    `clipId: string | null`，并在空绑定下仍然提供全部只读能力。
 * 2. **一次手势 = 一次 IPC**。手势期间只改 `draftRef`（内存），松手才提交。
 * 3. **手势期间不触发 React 重渲染**。draft、框选、吸附线、读数全部走 ref。
 * 4. **三层状态**：`confirmed / pending / draft`，画布永远画
 *    `draft ?? pending.after ?? confirmed`。手势结束到 ack 之间**不清草稿**
 *    （旧实现在发 IPC 前就清，用户看到音符先闪回原位再跳到新位置）。
 * 5. **命令只有一个入口**：菜单、快捷键（`hifi:midiEditOp`）全部落到 `runCommand`。
 *
 * # 指针表（REAPER 出厂默认）
 *
 * | 区域 | 输入 | 动作 |
 * |---|---|---|
 * | 卷帘空白 | 左键 | 画音符（拖动改长度 / 音高） |
 * | 音符主体 | 左键 | 选中并移动（Ctrl=复制、Shift=免吸附、Alt=擦除） |
 * | 音符边缘 | 左键 | 改起点 / 终点 |
 * | 任意位置 | 右键点 | 上下文菜单 |
 * | 任意位置 | 右键拖 | 框选（Shift 追加、Ctrl 切换） |
 * | 任意位置 | 中键拖 | 平移视图 |
 * | 音符 | 双击 | 删除 |
 *
 * 没有“工具模式”。用户不需要先想“我现在在哪个模式”。
 */

import React from "react";

import { useAppDispatch, useAppSelector, useAppStore } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import {
    fetchTimeline,
    persistUiSettings,
    seekPlayhead,
    setAutoScrollMode,
    setMidiEditorSettings,
    setPlayheadSec,
    setTimelineSnapSettings,
    toggleAutoScroll as toggleAutoScrollAction,
} from "../../../features/session/sessionSlice";
import type { ClipInfo, GridSize } from "../../../features/session/sessionTypes";
import {
    formatKeybinding,
    isModifierActive,
    selectKeybinding,
    selectMergedKeybindings,
} from "../../../features/keybindings/keybindingsSlice";
import { consumeOnceModifiers } from "../../../features/keybindings/modifierState";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import { paramsApi } from "../../../services/api/params";
import { coreApi } from "../../../services/api/core";
import {
    canImportMidiAsClip,
    canReadHostMidi,
    canWriteHostMidi,
    isPluginMode,
} from "../../../services/hostCapabilities";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { frontendLog } from "../../../services/frontendLog";
import {
    copyNotesRelative,
    duplicateNotes,
    gridSecFor,
    joinNotes,
    legatoNotesLocal,
    nudgeNotes,
    pasteNotesRelative,
    projectToSource,
    quantizeNotesLocal,
    splitNotesAt,
    transposeNotesLocal,
    clipSourceWindow,
} from "../../../features/midiEditor/midiEditorModel";
import {
    normalizeMidiTakeSnapshot,
    toBackendExpression,
    toBackendNote,
    type MidiEditOp,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { AutoScrollMode } from "../../../utils/autoFollowScroll";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { pianoKeySound } from "../../../utils/PianoKeySound";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import {
    createEdgeScrollDriver,
    type EdgeScrollDriver,
} from "../pianoRoll/kernel/edgeScrollDriver";
import {
    DEFAULT_EDGE_SCROLL_AXIS_POLICY,
    EDGE_SCROLL_MAX_AXIS_FRAME_MS,
    EDGE_SCROLL_MIN_STEP,
    createHorizontalEdgeScrollAxis,
    type EdgeScrollAxis,
} from "../pianoRoll/kernel/edgeScrollAxis";
import {
    formatCursorTime,
    formatDurationUnit,
    type TimeFormatContext,
} from "../timeline/timeFormat";
import { midiToLabel } from "../pianoRoll/utils";
import { useMidiViewportState } from "./useMidiViewportState";
import { useMidiReadout } from "./useMidiReadout";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { classifyMidiFailure, describeMidiFailure } from "../../../features/midiEditor/failure";
import {
    addErasedIndex,
    applyMidiOpsLocally,
    buildOpsForNextNotes,
    indicesByChannel,
    indicesByPitch,
    invertIndices,
    minNoteLengthSec,
    normalizeContentRect,
    planDrawNote,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
    primaryIndexOf,
    removeOverlaps,
    reverseNotes,
} from "./midiEditorState";
import {
    handleAt,
    handlesOfIndices,
    indicesOfHandles,
    remapHandles,
    type MidiNoteHandle,
} from "./midiNoteIdentity";
import type { MidiLaneKind } from "../../../features/midiEditor/settings";
import {
    buildMidiMenu,
    isMidiEditCommand,
    MIDI_COMMAND_ACTION_IDS,
    type MidiEditCommand,
    type MidiMenuCaps,
    type MidiMenuEntry,
    type MidiMenuShortcuts,
} from "./midiMenuModel";
import { edgeBandForInput, hitNote, hitNotesInContentRect } from "./midiHitTest";
import { hitVelocityBar } from "./midiVelocityLayout";
import {
    applyStroke,
    movePoint,
    removePoints,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import { expressionLaneValueAtY, hitExpressionPoint } from "./midiExpressionLayout";
import { midiCursorFor, type MidiCursor } from "./midiCursor";
import { buildTempoMapFromTake, sourceToProject, takeBeatsPerBar } from "./midiTimeMapping";
import type { MidiWheelBindings } from "./midiWheelMatrix";
import { maxScrollTopPx, pitchAtY, xToSec, type MidiViewport } from "./midiViewport";
import {
    anchorFromNote,
    anchorFromPoint,
    applyClickSelection,
    applyRangeSelection,
    mergeMarqueeSelection,
    resolveMidiSelectionModifiers,
    shouldCollapseSelectionOnDrag,
    type MidiSelectionAnchor,
    type MidiSelectionModifierState,
} from "./midiSelection";
import { midiSessionBindingKey, readMidiSession, writeMidiSession } from "./midiEditorSessionCache";
import { createWriteSequence, displayNotesOf } from "./midiEditorTransaction";

/** 时间轴刷新节流：一次手势的提交只需要刷一次时间轴。 */
const TIMELINE_REFRESH_INTERVAL_MS = 250;

/** 方向键在**没有选区**时的视图滚动步长（CSS px）。 */
const MIDI_ARROW_SCROLL_PX = 40;

/** 边缘自动滚屏的满带速度（CSS px / 秒）。与参数编辑器的 420 / 720 同一量级。 */
const MIDI_EDGE_SCROLL_X_PX_PER_SEC = 1080;
const MIDI_EDGE_SCROLL_Y_PX_PER_SEC = 720;

/** 点击 vs 拖拽的分界（CSS px）。与 Clip 的 4px 同一口径。 */
const MIDI_DRAG_THRESHOLD_PX = 4;

/** 触摸长按打开上下文菜单的时延。 */
const MIDI_LONG_PRESS_MENU_MS = 500;

/**
 * 竖直边缘滚屏轴（像素域）。
 *
 * 【为什么不用 createHorizontalEdgeScrollAxis】那一支的语义是“时间轴横向”，
 * 名字与下界（可为负）都是为参数编辑器的值域代理设计的。音高轴的 scrollTop
 * 恒在 [0, max] 内，直接用像素域更清楚。
 */
function createVerticalEdgeScrollAxis(options: {
    getScrollTop: () => number;
    setScrollTop: (next: number) => void;
    getMaxScrollTop: () => number;
    maxSpeedPxPerSec: number;
}): EdgeScrollAxis {
    return {
        id: "y",
        policy: DEFAULT_EDGE_SCROLL_AXIS_POLICY,
        maxFrameMs: EDGE_SCROLL_MAX_AXIS_FRAME_MS,
        canScroll: () => options.getMaxScrollTop() > 0,
        apply: (ratio, frameMs) => {
            const max = options.getMaxScrollTop();
            if (!(max > 0)) return false;
            const before = options.getScrollTop();
            const delta = (ratio * options.maxSpeedPxPerSec * Math.max(0, frameMs)) / 1000;
            if (!Number.isFinite(delta) || Math.abs(delta) < EDGE_SCROLL_MIN_STEP) return false;
            const next = Math.min(max, Math.max(0, before + delta));
            if (Math.abs(next - before) < EDGE_SCROLL_MIN_STEP) return false;
            options.setScrollTop(next);
            return true;
        },
    };
}

/**
 * 当前“活跃”的 MIDI 编辑器根节点。
 *
 * 【为什么需要】面板可以开多个实例（同时看两个片段的音符是真实需求），而
 * `hifi:midiEditOp` 是 window 级事件 —— 不认领的话所有实例会同时执行同一个命令。
 */
let activeMidiEditorRoot: HTMLElement | null = null;

/**
 * 活跃实例的订阅者。
 *
 * 【为什么需要】菜单栏的「MIDI 音符」段只在**焦点在 MIDI 面板**时出现，而"谁活跃"是
 * 一个模块级的单值 —— React 看不见它的变化。这里把写入变成可订阅事件，面板用
 * `useSyncExternalStore` 读，于是"点了另一个 MIDI 面板"会让两个实例各重渲染一次。
 */
const activeRootListeners = new Set<() => void>();

/** 声明某个实例为活跃实例（面板在 pointerdown / focus 捕获阶段调用）。 */
export function setActiveMidiEditorRoot(root: HTMLElement | null): void {
    if (activeMidiEditorRoot === root) return;
    activeMidiEditorRoot = root;
    for (const listener of activeRootListeners) listener();
}

/** 订阅活跃实例变化（`useSyncExternalStore` 用）。 */
function subscribeActiveMidiEditorRoot(listener: () => void): () => void {
    activeRootListeners.add(listener);
    return () => {
        activeRootListeners.delete(listener);
    };
}

/** 该实例是否应当处理 window 级的 MIDI 命令。 */
export function isActiveMidiEditorRoot(root: HTMLElement | null): boolean {
    if (root === null) return false;
    if (activeMidiEditorRoot === null) return true;
    if (!activeMidiEditorRoot.isConnected) return true;
    return activeMidiEditorRoot === root;
}

/** 内容坐标点（秒, 音高）。手势的唯一真相。 */
export interface MidiContentPoint {
    readonly sec: number;
    readonly pitch: number;
}

/** 手势类型。 */
type GestureKind =
    | "move"
    | "resize-left"
    | "resize-right"
    | "copy-move"
    | "draw"
    | "erase"
    | "marquee"
    | "velocity"
    | "pan"
    | "menu";

/**
 * 控制器行的手势状态（与音符手势**分开**一份）。
 *
 * 【为什么不塞进 GestureState】音符手势的字段（选区、下标、草稿音符表）在这里
 * 一个都用不上；硬塞进去会让每个 `switch (gesture.kind)` 多一条永远不会命中的分支，
 * 也会让"音符手势"与"控制器手势"共享一个 `gestureRef` —— 两边同时只允许一个手势
 * 这条不变量反而更难保证。
 */
interface ExpressionGestureState {
    readonly pointerId: number;
    readonly mode: "stroke" | "move" | "erase";
    readonly canvas: HTMLCanvasElement;
    readonly base: readonly MidiExpressionEvent[];
    /** 新点写进哪个通道（`expressionChannel` 为空时的默认通道）。 */
    readonly channel: number;
    /** stroke 的采样（同一个 x 会被覆盖，见 applyStroke）。 */
    readonly stroke: { timeSec: number; value: number }[];
    readonly pointIndex: number;
    readonly erased: Set<number>;
    lastX: number;
}

interface GestureState {
    readonly kind: GestureKind;
    readonly pointerId: number;
    /** 按下时的视口坐标（只用于 4px 阈值判定）。 */
    readonly startX: number;
    readonly startY: number;
    /** 按下时的修饰键状态。拖拽语义只看它，不看中途变化。 */
    readonly downMods: MidiSelectionModifierState;
    /** 按下处的内容点（框选/绘制的锚点）。 */
    readonly anchorPoint: MidiContentPoint;
    /** 按下前的选区（框选模式用）。 */
    readonly originSelection: ReadonlySet<MidiNoteHandle>;
    /** 手势开始时的音符表（confirmed / pending 视图）。 */
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    /** draw 用：新建的音符在 draft 末尾的下标。 */
    readonly drawIndex: number;
    /** erase 用：已删除的下标集合。 */
    readonly erased: Set<number>;
    /** 力度 lane 用：lane 顶边在客户端坐标中的位置（其余手势为 0）。 */
    readonly laneTop: number;
    readonly laneHeight: number;
    /** 平移用：按下时的滚动位置与客户端坐标。 */
    readonly panLeft: number;
    readonly panTop: number;
    /** 是否已越过 4px 阈值（可变：手势期间由 move 升级）。 */
    dragging: boolean;
    /** 最近一次指针的内容点。 */
    lastPoint: MidiContentPoint;
    /** 最近一次指针的视口坐标（读数气泡用）。 */
    lastX: number;
    lastY: number;
}

export interface MidiEditorModelArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
}

export interface MidiEditorDialogs {
    readonly newClip: boolean;
    readonly settings: boolean;
    readonly quantize: boolean;
    readonly transpose: boolean;
    readonly legato: boolean;
    readonly preview: boolean;
    readonly info: boolean;
    readonly inspector: boolean;
    readonly velocityFixed: boolean;
    readonly humanize: boolean;
}

const EMPTY_DIALOGS: MidiEditorDialogs = {
    newClip: false,
    settings: false,
    quantize: false,
    transpose: false,
    legato: false,
    preview: false,
    info: false,
    inspector: false,
    velocityFixed: false,
    humanize: false,
};

/** 会话阶段（只影响工具条状态片，不遮挡画布）。 */
export type MidiSessionPhase = "idle" | "opening" | "ready" | "refreshing";

/** 已提交未确认的一次编辑。 */
export interface MidiPendingEdit {
    readonly before: readonly MidiNote[];
    readonly after: MidiNote[];
    readonly ops: readonly MidiEditOp[];
    readonly keepKeys: ReadonlySet<MidiNoteHandle>;
    /** 这笔编辑基于哪一份内容哈希（重读时据此判断 pending 是否还成立）。 */
    readonly baseHash: string;
}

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
    const isPlaying = useAppSelector((state) => state.session.runtime.isPlaying);
    /*
     * 自动滚屏读的是**全局**视图行为（session.autoScrollEnabled / autoScrollMode）。
     *
     * 【为什么不在 MIDI 设置片里再存一份】跟随播放头不是 MIDI 编辑器的偏好，
     * 而是"所有时间轴视图怎么跟着传输走"的一条策略。第二份状态必然与时间轴
     * 不同步 —— 用户在时间轴上关掉自动滚屏，MIDI 面板却还在滚。
     */
    const autoScrollEnabled = useAppSelector((state) => state.session.autoScrollEnabled);
    const autoScrollMode = useAppSelector((state) => state.session.autoScrollMode);
    /** 「弹出展示参数」：四类读数（琴键 / 手势 / 力度 / 控制器）的唯一开关。 */
    const showParamValuePopup = useAppSelector((state) => state.session.showParamValuePopup);
    const historyRevision = useAppSelector((state) => state.session.historyRevision);
    const keybindings = useAppSelector(selectMergedKeybindings);

    /*
     * 播放头**不进 React 渲染路径**。
     *
     * 【为什么】33Hz 的传输轮询会让整块面板（数十个 hook + 画布 + 菜单）每帧重渲染。
     * 需要当前值的命令（分割 / 粘贴锚点 / 菜单可用性）从 ref 里现读 —— 事件触发时
     * 读到的就是最新值，比闭包还准。
     */
    const playheadSecRef = React.useRef(0);
    React.useEffect(() => {
        playheadSecRef.current = store.getState().session.playheadSec;
        return store.subscribe(() => {
            playheadSecRef.current = store.getState().session.playheadSec;
        });
    }, [store]);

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

    const clip = React.useMemo<ClipInfo | null>(
        () => (clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null),
        [clipId, clips],
    );
    const isMidiClip = clip != null && resolveClipContentKind(clip) !== "audio";
    const bindingKey = midiSessionBindingKey(clipId, takeId || null);

    // ── 状态 ────────────────────────────────────────────────────────
    /** 服务端最后一次确认的快照。 */
    const [snapshot, setSnapshot] = React.useState<MidiTakeSnapshot | null>(null);
    /** 服务端最后一次确认的音符表（confirmed）。 */
    const [notes, setNotes] = React.useState<MidiNote[]>([]);
    /** 已提交未确认的编辑（pending）。 */
    const [pending, setPending] = React.useState<MidiPendingEdit | null>(null);
    /** 会话阶段：只体现在工具条状态片，绝不遮挡画布。 */
    const [phase, setPhase] = React.useState<MidiSessionPhase>("idle");
    const [selection, setSelection] = React.useState<ReadonlySet<MidiNoteHandle>>(() => new Set());
    const [selectionIntentional, setSelectionIntentional] = React.useState(false);
    const [expressionKind, setExpressionKind] = React.useState<"pitch_bend" | "cc">("pitch_bend");
    const [expressionController, setExpressionController] = React.useState(1);
    const [expressionChannel, setExpressionChannel] = React.useState<number | null>(null);
    /**
     * 试听设置的**乐观草稿**。
     *
     * 【为什么需要】试听开关与通道掩码的写入是异步的（一次 IPC + 一次快照回读）。
     * 连续点击两个通道时，第二次点击读到的还是**上一份快照**里的掩码 ——
     * 于是第二次的补集覆盖掉第一次的结果，用户看到“点了没反应”。
     */
    const [previewDraft, setPreviewDraft] = React.useState<MidiPreviewSettings | null>(null);
    const [ghostNotes, setGhostNotes] = React.useState<MidiNote[]>([]);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
    /** 失败的原文（只在 tooltip 与日志里出现，绝不直接上屏）。 */
    const [errorDetail, setErrorDetail] = React.useState("");
    const [notice, setNotice] = React.useState("");
    const [menu, setMenu] = React.useState<{
        x: number;
        y: number;
        surface: "note" | "empty";
        sec: number;
        pitch: number;
    } | null>(null);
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
    const snapshotRef = React.useRef<MidiTakeSnapshot | null>(null);
    const notesRef = React.useRef<MidiNote[]>([]);
    const pendingRef = React.useRef<MidiPendingEdit | null>(null);
    const displayNotesRef = React.useRef<MidiNote[]>([]);
    const selectionRef = React.useRef<ReadonlySet<MidiNoteHandle>>(new Set());
    const selectionIntentionalRef = React.useRef(false);
    const selectionAnchorRef = React.useRef<MidiSelectionAnchor | null>(null);
    const draftRef = React.useRef<MidiNote[] | null>(null);
    const marqueeRef = React.useRef<{ anchor: MidiContentPoint; current: MidiContentPoint } | null>(
        null,
    );
    /**
     * 框选**预览**命中的下标（手势期间只改这个 ref，不改 React state）。
     *
     * 【为什么必须留在 ref 里】每个 pointermove 一次 `setSelection` + `setSelectionIntentional`
     * 会让整块面板（工具条、菜单、lane、画布 props）重渲染一次；120Hz 触控板上就是
     * 每秒 120 次全树协调。REAPER 也是松手才更新"已选 N"。
     */
    const previewSelectionRef = React.useRef<ReadonlySet<number> | null>(null);
    const snapGuideRef = React.useRef<number | null>(null);
    const gestureRef = React.useRef<GestureState | null>(null);
    const gestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);
    const lastTimelineRefreshRef = React.useRef(0);
    const noticeTimerRef = React.useRef<number | null>(null);
    const paintListenersRef = React.useRef(new Set<() => void>());
    const menuPointerRef = React.useRef<{ sec: number; pitch: number }>({ sec: 0, pitch: 60 });
    const requestSeqRef = React.useRef(0);
    /**
     * 写请求序号：**只有最新一次写**可以改 confirmed。
     *
     * 【为什么读的序号不够】旧实现给读加了序号，写却没有：用户在 IPC 在途时按
     * Ctrl+Z，撤销把 confirmed 换成旧内容，随后写回包用 `applySnapshot(current + result)`
     * 把新内容盖回去 —— 用户看到"撤销了，音符又回来了"。
     */
    const writeSeqRef = React.useRef(createWriteSequence());
    const longPressTimerRef = React.useRef<number | null>(null);

    const repaint = React.useCallback(() => {
        for (const listener of paintListenersRef.current) listener();
    }, []);
    const subscribePaint = React.useCallback((listener: () => void) => {
        paintListenersRef.current.add(listener);
        return () => {
            paintListenersRef.current.delete(listener);
        };
    }, []);

    /** confirmed / pending 变化的**唯一**写入口：同时维护三份镜像与重绘。 */
    const commitConfirmed = React.useCallback(
        (next: MidiNote[], replacePending: MidiPendingEdit | null) => {
            notesRef.current = next;
            pendingRef.current = replacePending;
            displayNotesRef.current = replacePending?.after ?? next;
            setNotes(next);
            setPending(replacePending);
            repaint();
        },
        [repaint],
    );

    /** 记下一条 pending（乐观层）。 */
    const setPendingEdit = React.useCallback(
        (edit: MidiPendingEdit | null) => {
            pendingRef.current = edit;
            displayNotesRef.current = edit?.after ?? notesRef.current;
            setPending(edit);
            repaint();
        },
        [repaint],
    );

    const applySelection = React.useCallback(
        (nextSelection: ReadonlySet<MidiNoteHandle>, intentional: boolean) => {
            selectionRef.current = nextSelection;
            selectionIntentionalRef.current = intentional;
            setSelection(nextSelection);
            setSelectionIntentional(intentional);
        },
        [],
    );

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

    const cachedSession = React.useMemo(() => readMidiSession(bindingKey), [bindingKey]);

    const viewportApi = useMidiViewportState({
        lengthSec,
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
     * 控制器行的三层读取（draft → confirmed）。
     *
     * 【为什么必须有 ref】拖动期间草稿在 `expressionDraftRef` 里，面板不重渲染；
     * lane 的 paint 由内核帧驱动，读的是这个函数。只读 `expressionEvents`（state）
     * 会让曲线停在抬手前的位置，直到回包。
     */
    const expressionDraftRef = React.useRef<readonly MidiExpressionEvent[] | null>(null);
    const expressionEventsRef = React.useRef<readonly MidiExpressionEvent[]>(expressionEvents);
    expressionEventsRef.current = expressionEvents;
    const readExpressionEvents = React.useCallback(
        (): readonly MidiExpressionEvent[] =>
            expressionDraftRef.current ?? expressionEventsRef.current,
        [],
    );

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

    // ── 快照读写 ────────────────────────────────────────────────────
    /**
     * 应用一份快照。
     *
     * `keepKeys` 优先（提交后“保持选区”），否则按 `keepSelection` 决定是否沿用当前
     * 选区。两者都按 **handle（值键 + 同值序号）** 映射：被撤销删掉的音符自然掉出选区，
     * 而不会把选区指到别的音符上。
     */
    const applySnapshot = React.useCallback(
        (
            next: MidiTakeSnapshot,
            options: {
                keepSelection?: boolean;
                keepKeys?: ReadonlySet<MidiNoteHandle> | null;
                /**
                 * 保留在途 pending（重读期间的正常情形）。
                 *
                 * 【为什么不能一律清掉】重读可能由宿主 hash 变化触发，而此刻用户刚
                 * 松手的一笔写还在途中。清掉 pending 会让画布回退到 confirmed ——
                 * 那正是"松手后闪回"的另一条路径。只有"重读到的内容与 pending 的
                 * 基准哈希不同"才该丢弃它（见 refreshTake）。
                 */
                keepPending?: boolean;
            } = {},
        ) => {
            snapshotRef.current = next;
            setSnapshot(next);
            const nextNotes = next.data.notes;
            const keepSource =
                options.keepKeys != null
                    ? options.keepKeys
                    : options.keepSelection
                      ? selectionRef.current
                      : null;
            const kept = keepSource
                ? remapHandles(nextNotes, keepSource)
                : new Set<MidiNoteHandle>();
            draftRef.current = null;
            marqueeRef.current = null;
            snapGuideRef.current = null;
            commitConfirmed(nextNotes, options.keepPending ? pendingRef.current : null);
            applySelection(kept, selectionIntentionalRef.current);
            // 快照到达 = 服务端已确认，试听草稿使命结束。
            setPreviewDraft(null);
            writeMidiSession(bindingKey, {
                snapshot: next,
                lastContentHash: next.contentHash,
            });
        },
        [applySelection, bindingKey, commitConfirmed],
    );

    /*
     * 【为什么这三个在这里、而不是在使用它们的回调之后】`refreshTake` / 提交 / 变换
     * 都以它们为依赖项。声明在使用者之后时，依赖数组里**不能**写它们（那会在渲染期
     * 触发 TDZ），于是每个回调都成了"闭包住上一帧 showError"的定时炸弹 —— 拿到的是
     * 旧的 `t`，切语言后错误文案停在旧语言。放在最前，依赖才是诚实的。
     */
    /**
     * 写一条错误（**已本地化**的文案 + 可选原文）。
     *
     * 【为什么原文单独存】它要出现在 tooltip 与日志里（排查时唯一的线索），但绝不能
     * 直接当文案上屏 —— 那是 `BackendInvokeError: Backend invoke failed: ...` 的来源。
     */
    const showError = React.useCallback((text: string, detail = "") => {
        setError(text);
        setErrorDetail(detail);
    }, []);

    /**
     * 分类一次后端失败并上屏。
     *
     * 【为什么必须走这里】直接把 cause 转成字符串会把它原样渲染给用户。
     * 未知失败一律显示通用文案，原文进日志（`frontendLog` 是全仓唯一日志出口）。
     */
    const reportFailure = React.useCallback(
        (cause: unknown) => {
            const failure = classifyMidiFailure(cause);
            const raw = describeMidiFailure(cause);
            if (raw) frontendLog("warn", "[midi] " + raw);
            showError(t(failure.messageKey), raw);
        },
        [showError, t],
    );

    const showNotice = React.useCallback((text: string) => {
        setNotice(text);
        if (noticeTimerRef.current != null) window.clearTimeout(noticeTimerRef.current);
        noticeTimerRef.current = window.setTimeout(() => setNotice(""), 2400);
    }, []);

    /**
     * 重读快照（open / silent refresh 共用）。
     *
     * 【为什么不比较 hash】宿主 undo 之后 MIDI take 的 content hash 可能还是旧值 /
     * 尚未刷新；此时“hash 没变 ⇒ 不用读”会让画布永远停在撤销前的音符上。
     * 调用方按**原因**决定要不要读（historyRevision / 宿主事件 / 显式重载），
     * 这里只负责读一次、并丢弃过期响应。
     */
    const refreshTake = React.useCallback(
        async (options: { silent?: boolean; centerOnFirstOpen?: boolean } = {}) => {
            if (!clipId || !isMidiClip) {
                snapshotRef.current = null;
                commitConfirmed([], null);
                applySelection(new Set(), false);
                setSnapshot(null);
                setPhase("idle");
                return;
            }
            const requestId = requestSeqRef.current + 1;
            requestSeqRef.current = requestId;
            const hadSnapshot = snapshotRef.current != null;
            setPhase(hadSnapshot || options.silent ? "refreshing" : "opening");
            if (!options.silent) showError("");
            try {
                const result = await paramsApi.getMidiTake(clipId, takeId || null);
                if (requestSeqRef.current !== requestId) return;
                if (!result.ok || !result.snapshot) {
                    reportFailure(result.error ?? "midi_take_unavailable");
                    if (!hadSnapshot) {
                        snapshotRef.current = null;
                        setSnapshot(null);
                        commitConfirmed([], null);
                    }
                    return;
                }
                const normalized = normalizeMidiTakeSnapshot(result.snapshot);
                const inFlight = pendingRef.current;
                const keepPending =
                    inFlight != null && inFlight.baseHash === normalized.contentHash;
                if (inFlight && !keepPending) {
                    // 内容已在别处改变：这笔 pending 基于旧内容，丢弃并提示。
                    writeSeqRef.current.invalidate();
                    setPendingEdit(null);
                    showError(t("midi_conflict_reloaded"));
                }
                applySnapshot(normalized, { keepSelection: hadSnapshot, keepPending });
                if (!hadSnapshot && options.centerOnFirstOpen) {
                    // 初始视图：只有**没有任何缓存视口**且首次打开时才中置音高。
                    // 之后任何刷新 / 撤销都不得重置滚动位置（旧实现每次重载都中置）。
                    if (!readMidiSession(bindingKey)?.viewport) {
                        const pitches = normalized.data.notes.map((note) => Math.round(note.note));
                        const center =
                            pitches.length === 0
                                ? 60
                                : [...pitches].sort((a, b) => a - b)[
                                      Math.floor(pitches.length / 2)
                                  ]!;
                        viewportRef.current.centerOnPitch(center);
                    }
                }
            } catch (cause) {
                if (requestSeqRef.current !== requestId) return;
                reportFailure(cause);
            } finally {
                if (requestSeqRef.current === requestId) setPhase("ready");
            }
        },
        [
            applySelection,
            applySnapshot,
            bindingKey,
            clipId,
            commitConfirmed,
            isMidiClip,
            reportFailure,
            setPendingEdit,
            showError,
            t,
            takeId,
        ],
    );

    /*
     * 绑定：**打开一次**。
     *
     * 缓存命中时先恢复快照 / 选区 / 视口（零等待），再在后台校验一次；
     * 未命中才走真正的“打开”。绑定切走时把当前视口回写缓存（见上面的节流 effect）。
     */
    const openBindingRef = React.useRef<string | null>(null);
    React.useEffect(() => {
        if (openBindingRef.current === bindingKey) return;
        openBindingRef.current = bindingKey;
        if (!bindingKey || !isMidiClip) {
            snapshotRef.current = null;
            commitConfirmed([], null);
            applySelection(new Set(), false);
            setSnapshot(null);
            setPhase("idle");
            return;
        }
        const cached = readMidiSession(bindingKey);
        if (cached?.snapshot) {
            applySnapshot(cached.snapshot, {});
            applySelection(new Set(), true);
            setPhase("ready");
            void refreshTake({ silent: true });
            return;
        }
        void refreshTake({ centerOnFirstOpen: true });
    }, [applySelection, applySnapshot, bindingKey, commitConfirmed, isMidiClip, refreshTake]);

    React.useEffect(
        () => () => {
            if (noticeTimerRef.current != null) window.clearTimeout(noticeTimerRef.current);
        },
        [],
    );

    const refreshTimeline = React.useCallback(() => {
        const now = Date.now();
        if (now - lastTimelineRefreshRef.current < TIMELINE_REFRESH_INTERVAL_MS) return;
        lastTimelineRefreshRef.current = now;
        void dispatch(fetchTimeline());
    }, [dispatch]);

    /**
     * 提交一次编辑（乐观 + CAS）。一次手势只调用一次。
     *
     * 顺序是这一条的全部意义：**先立 pending，再发 IPC**。旧实现在发 IPC 之前就把
     * draft 清掉，于是松手那一帧画布按旧快照重画 —— 用户看到音符先回到原位，
     * 等 ack 回来再跳到新位置。
     */
    interface CommitToken {
        readonly snapshot: MidiTakeSnapshot;
        readonly edit: MidiPendingEdit;
        readonly writeSeq: number;
    }

    /**
     * 建立一笔 pending（**同步**，不 await）。
     *
     * 【顺序就是这条的全部意义】调用方必须在**同一个 tick** 里：
     * `beginCommit` → 清 draft → 重绘 → 发 IPC。旧实现是"清 draft → 重绘 → 发 IPC"，
     * 中间那次重绘画的是 confirmed（旧位置）——用户看到音符先闪回原位。
     */
    const beginCommit = React.useCallback(
        (ops: MidiEditOp[], keepKeys?: ReadonlySet<MidiNoteHandle> | null): CommitToken | null => {
            const current = snapshotRef.current;
            if (!current || ops.length === 0) return null;
            const before = pendingRef.current?.after ?? notesRef.current;
            const after = applyMidiOpsLocally(before, ops);
            if (!after) return null;
            const edit: MidiPendingEdit = {
                before,
                after,
                ops,
                keepKeys: keepKeys ?? new Set<MidiNoteHandle>(),
                baseHash: current.contentHash,
            };
            setPendingEdit(edit);
            setBusy(true);
            showError("");
            return { snapshot: current, edit, writeSeq: writeSeqRef.current.begin() };
        },
        [setPendingEdit, showError],
    );

    /** 发出 IPC 并按序号采纳回包。 */
    const flushCommit = React.useCallback(
        async (token: CommitToken) => {
            const { snapshot: current, edit } = token;
            try {
                const result = await paramsApi.editMidiTake(current.clipId, takeId || null, {
                    expectedHash: current.contentHash,
                    ops: edit.ops,
                });
                // 【过期回包整体丢弃】撤销 / 重做 / 换绑定都会推进 writeSeq。
                if (!writeSeqRef.current.isCurrent(token.writeSeq)) return false;
                if (result && result.ok === false) {
                    /*
                     * 【冲突是**可恢复**状态，不是命令失败】
                     *
                     * 后端（插件与独立 App）把"内容已在别处改过"回成
                     * `{ok:false, error, snapshot}`，其中 snapshot 与 `get_midi_take`
                     * 同形。这里直接 applySnapshot，省掉一次往返，也保证"重新载入"之后
                     * 用户看到的就是 CAS 判定的那一份内容。
                     *
                     * 旧实现只能看到一句 `BackendInvokeError: Backend invoke failed:
                     * plugin:edit_midi_take` —— 既说不出发生了什么，也没有下一步。
                     */
                    setPendingEdit(null);
                    showError(t("midi_conflict_reloaded"));
                    const fresh = result.snapshot;
                    if (fresh) {
                        applySnapshot(normalizeMidiTakeSnapshot(fresh), {
                            keepKeys: new Set<MidiNoteHandle>(),
                        });
                        refreshTimeline();
                    } else {
                        await refreshTake({ silent: true });
                    }
                    return false;
                }
                if (result?.data) {
                    applySnapshot(
                        normalizeMidiTakeSnapshot({
                            ...current,
                            data: result.data,
                            contentHash: result.contentHash ?? current.contentHash,
                        }),
                        { keepKeys: edit.keepKeys },
                    );
                } else {
                    await refreshTake({ silent: true });
                }
                refreshTimeline();
                return true;
            } catch (cause) {
                if (!writeSeqRef.current.isCurrent(token.writeSeq)) return false;
                setPendingEdit(null);
                reportFailure(cause);
                await refreshTake({ silent: true });
                return false;
            } finally {
                if (writeSeqRef.current.isCurrent(token.writeSeq)) setBusy(false);
            }
        },
        [
            applySnapshot,
            refreshTake,
            refreshTimeline,
            reportFailure,
            setPendingEdit,
            showError,
            t,
            takeId,
        ],
    );

    const commitOps = React.useCallback(
        async (ops: MidiEditOp[], keepKeys?: ReadonlySet<MidiNoteHandle> | null) => {
            const token = beginCommit(ops, keepKeys);
            if (!token) return false;
            return flushCommit(token);
        },
        [beginCommit, flushCommit],
    );

    // ── 选区 ────────────────────────────────────────────────────────
    /** 当前可编辑的音符表：pending 的“改完之后”优先（手势要接在它后面）。 */
    const baseNotes = React.useCallback(() => pendingRef.current?.after ?? notesRef.current, []);
    const liveNotes = React.useCallback(() => draftRef.current ?? baseNotes(), [baseNotes]);

    /**
     * **画布 / 力度 lane / 检查器唯一允许读的音符表**。
     *
     * `draft ?? pending.after ?? confirmed` —— 三层缺一不可：
     * - 手势进行中看到 draft（跟手）；
     * - 已发出未确认看到 pending.after（松手立刻停在新位置，不等回包）；
     * - 其余看到 confirmed。
     *
     * 【为什么不是一个 React state】draft 与 pending 都在 ref 里，画布通过
     * `subscribePaint` 同步重绘；把它做成 state 等于每个 pointermove 一次全树重渲染。
     */
    /** 框选预览的命中下标（手势期间由内核帧驱动绘制；null = 没有预览）。 */
    const readSelectionPreview = React.useCallback(
        (): ReadonlySet<number> | null => previewSelectionRef.current,
        [],
    );

    const readDisplayNotes = React.useCallback(
        (): readonly MidiNote[] =>
            displayNotesOf({
                draft: draftRef.current,
                pending: pendingRef.current,
                confirmed: notesRef.current,
            }),
        [],
    );

    const selectedIndices = React.useCallback(
        () => indicesOfHandles(baseNotes(), selectionRef.current),
        [baseNotes],
    );

    const applySelectionIndices = React.useCallback(
        (indices: readonly number[], intentional: boolean) => {
            applySelection(handlesOfIndices(baseNotes(), indices), intentional);
        },
        [applySelection, baseNotes],
    );

    const selectedNotes = React.useMemo(
        () =>
            indicesOfHandles(notes, selection)
                .map((index) => notes[index]!)
                .filter(Boolean),
        [notes, selection],
    );

    /*
     * 选中下标：**模型里唯一一次**把 handle 换成下标。
     *
     * 【为什么要有 ref】画布在 `useLayoutEffect` 里画，而它在**同一次提交**里读到的
     * props 已经是最新的 —— 但 `paint` 还是 `subscribePaint` 的订阅者，会在视口变化时
     * 被内核直接调用（那时没有任何 props 更新）。ref 保证两条路径读到同一份集合。
     *
     * 【为什么依赖 displayNotes 而不是 notes】画布画的是 `pending.after`（提交后、回包前
     * 的乐观层）。若这里用 `notes`（confirmed），下标就会与画布上的音符表错位一格。
     */
    const displayNotes = React.useMemo(() => pending?.after ?? notes, [notes, pending]);
    const selectedIndexSet = React.useMemo(
        () => new Set(indicesOfHandles(displayNotes, selection)),
        [displayNotes, selection],
    );
    const selectedIndexSetRef = React.useRef<ReadonlySet<number>>(selectedIndexSet);
    selectedIndexSetRef.current = selectedIndexSet;
    const readSelected = React.useCallback(() => selectedIndexSetRef.current, []);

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

    // ── 编辑命令 ────────────────────────────────────────────────────
    const pasteAnchorSec = React.useCallback(() => {
        if (clip) {
            const source = projectToSource(clip, playheadSecRef.current);
            if (source != null) return Math.max(0, source);
        }
        const view = readViewport();
        return Math.max(0, view.scrollLeftPx / view.pxPerSec);
    }, [clip, readViewport]);

    const insertNotesAt = React.useCallback(
        async (inserted: readonly MidiNote[]) => {
            const current = snapshotRef.current;
            if (inserted.length === 0 || !current) return;
            const ops: MidiEditOp[] = [
                { type: "insert_notes", notes: inserted.map(toBackendNote) },
            ];
            const end = Math.max(...inserted.map((note) => note.endSec));
            if (end > current.data.lengthSec + 1e-9) {
                ops.push({ type: "set_length", lengthSec: end });
            }
            const after = applyMidiOpsLocally(pendingRef.current?.after ?? notesRef.current, ops);
            const keep = new Set<MidiNoteHandle>();
            if (after) {
                const from = after.length - inserted.length;
                for (let index = from; index < after.length; index += 1) {
                    const handle = handleAt(after, index);
                    if (handle) keep.add(handle);
                }
            }
            await commitOps(ops, keep);
        },
        [commitOps],
    );

    const deleteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, selectedIndices]);

    const copySelected = React.useCallback(() => {
        const clipboard = copyNotesRelative(baseNotes(), selectedIndices());
        if (clipboard.length === 0) return;
        setNoteClipboard(clipboard);
        showNotice(t("midi_copied"));
    }, [baseNotes, selectedIndices, showNotice, t]);

    const cutSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        copySelected();
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, copySelected, selectedIndices]);

    const duplicateSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const base = baseNotes();
        const picked = indices
            .map((index) => base[index])
            .filter((note): note is MidiNote => note != null);
        if (picked.length === 0) return;
        const span =
            Math.max(...picked.map((note) => note.endSec)) -
            Math.min(...picked.map((note) => note.startSec));
        await insertNotesAt(duplicateNotes(base, indices, span > 1e-6 ? span : gridSec));
    }, [baseNotes, gridSec, insertNotesAt, selectedIndices]);

    /** 用“改完之后的整份表”提交，并把选区保持在改后的那些音符上。 */
    const commitNextNotes = React.useCallback(
        async (next: readonly MidiNote[], indices: readonly number[]) => {
            const ops = buildOpsForNextNotes(baseNotes(), next);
            if (ops.length === 0) return;
            const keep = new Set<MidiNoteHandle>();
            for (const index of indices) {
                const handle = handleAt(next, index);
                if (handle) keep.add(handle);
            }
            await commitOps(ops, keep);
        },
        [baseNotes, commitOps],
    );

    const nudgeSelected = React.useCallback(
        async (deltaSec: number, deltaPitch: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = nudgeNotes(baseNotes(), indices, deltaSec, deltaPitch);
            if (!next) {
                showError(t("midi_transpose_out_of_range"));
                return;
            }
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices, showError, t],
    );

    const changeVelocity = React.useCallback(
        async (delta: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const base = baseNotes();
            const next = base.map((note, index) =>
                indices.includes(index)
                    ? {
                          ...note,
                          velocity: Math.max(0, Math.min(127, Math.round(note.velocity + delta))),
                      }
                    : note,
            );
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices],
    );

    const setVelocityFixed = React.useCallback(
        async (value: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = planVelocity({
                base: baseNotes(),
                indices,
                primaryIndex: indices[0]!,
                value,
                relative: false,
            });
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices],
    );

    const toggleMuteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const base = baseNotes();
        const allMuted = indices.every((index) => base[index]?.muted === true);
        const next = base.map((note, index) =>
            indices.includes(index) ? { ...note, muted: !allMuted } : note,
        );
        await commitNextNotes(next, indices);
    }, [baseNotes, commitNextNotes, selectedIndices]);

    const splitAtPlayhead = React.useCallback(async () => {
        const indices = selectedIndices();
        const current = snapshotRef.current;
        if (indices.length === 0 || !clip || !current) return;
        const at = projectToSource(clip, playheadSecRef.current);
        // 播放头不在本片段内 = 这个命令此刻无意义。菜单里它已经是灰的，
        // 快捷键走到这里则**静默不动** —— 不弹一句解释，也不遮挡画布。
        if (at == null) return;
        const base = baseNotes();
        const { updates, inserts } = splitNotesAt(base, indices, at);
        if (updates.length === 0) return;
        const ops: MidiEditOp[] = [
            {
                type: "update_notes",
                updates: updates.map((entry) => ({
                    index: entry.index,
                    note: toBackendNote(entry.note),
                })),
            },
        ];
        if (inserts.length > 0) {
            ops.push({ type: "insert_notes", notes: inserts.map(toBackendNote) });
        }
        const keep = new Set<MidiNoteHandle>();
        for (const entry of updates) {
            const after = applyMidiOpsLocally(base, [
                {
                    type: "update_notes",
                    updates: [{ index: entry.index, note: toBackendNote(entry.note) }],
                },
            ]);
            if (after) {
                const handle = handleAt(after, entry.index);
                if (handle) keep.add(handle);
            }
        }
        await commitOps(ops, keep);
    }, [baseNotes, clip, commitOps, selectedIndices]);

    const joinSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length < 2) return;
        const merged = joinNotes(baseNotes(), indices);
        // 同上：选区里音高不一致时“连接音符”无意义，菜单里灰着，快捷键静默不动。
        if (!merged) return;
        const first = merged.selection[0]!;
        await commitOps(
            [{ type: "replace_notes", notes: merged.notes.map(toBackendNote) }],
            new Set(
                [handleAt(merged.notes, first)].filter(
                    (entry): entry is MidiNoteHandle => entry != null,
                ),
            ),
        );
    }, [baseNotes, commitOps, selectedIndices]);

    const changeRole = React.useCallback(
        async (role: "midi_take" | "pitch_reference") => {
            if (!clip) return;
            await paramsApi.setMidiTakeRole(clip.id, takeId || null, role);
            await dispatch(fetchTimeline());
            await refreshTake({ silent: true });
        },
        [clip, dispatch, refreshTake, takeId],
    );

    const applyPreview = React.useCallback(
        async (patch: MidiPreviewSettings) => {
            if (!clip) return;
            setPreviewDraft(patch);
            await paramsApi.setMidiPreview(
                clip.id,
                takeId || null,
                patch.enabled,
                patch.gainDb,
                patch.timbre,
                patch.polyphony,
                patch.channels,
            );
            await dispatch(fetchTimeline());
            await refreshTake({ silent: true });
        },
        [clip, dispatch, refreshTake, takeId],
    );

    /** 当前生效的试听设置：草稿（刚点下的意图）优先，否则取快照。 */
    const preview: MidiPreviewSettings | null = previewDraft ?? snapshot?.data.preview ?? null;

    const patchPreview = React.useCallback(
        (
            patch:
                | Partial<MidiPreviewSettings>
                | ((current: MidiPreviewSettings) => Partial<MidiPreviewSettings>),
        ) => {
            const base = previewDraft ?? snapshotRef.current?.data.preview;
            if (!base) return;
            const delta = typeof patch === "function" ? patch(base) : patch;
            void applyPreview({ ...base, ...delta });
        },
        [applyPreview, previewDraft],
    );

    const copyMidiToClipboard = React.useCallback(async () => {
        if (!clip) return;
        const result = await paramsApi.copyMidiTake(clip.id, takeId || null);
        if (result && result.ok === false) {
            reportFailure(result.error ?? "midi_copy_failed");
            return;
        }
        showNotice(t("midi_copied"));
    }, [clip, reportFailure, showNotice, t, takeId]);

    const exportMidi = React.useCallback(async () => {
        if (!clip) return;
        const picked = await coreApi.pickMidiOutputPath();
        if (!picked.ok || picked.canceled || !picked.path) return;
        const result = await paramsApi.exportMidiTake(clip.id, picked.path);
        if (result && result.ok === false) showError(t("midi_export_failed"));
    }, [clip, showError, t]);

    const openHostEditor = React.useCallback(async () => {
        if (!clip) return;
        const result = await paramsApi.openHostMidiEditor(clip.id);
        if (result && result.ok === false) reportFailure(result.error ?? "");
    }, [clip, reportFailure]);

    const zoomToFit = React.useCallback(() => {
        viewportRef.current.zoomToRange(0, lengthSec);
        const pitches = baseNotes().map((note) => note.note);
        if (pitches.length > 0) {
            viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
        }
    }, [baseNotes, lengthSec]);

    const zoomToSelection = React.useCallback(() => {
        const indices = selectedIndices();
        const base = baseNotes();
        const picked = indices.map((index) => base[index]).filter(Boolean) as MidiNote[];
        if (picked.length === 0) return;
        viewportRef.current.zoomToRange(
            Math.min(...picked.map((note) => note.startSec)),
            Math.max(...picked.map((note) => note.endSec)),
        );
        viewportRef.current.zoomToPitchRange(
            Math.min(...picked.map((note) => note.note)),
            Math.max(...picked.map((note) => note.note)),
        );
    }, [baseNotes, selectedIndices]);

    /**
     * MIDI 设置片的**唯一**写入口。
     *
     * 【为什么顺手 persistUiSettings】设置要跨重启保留；散在各处 dispatch 的写法
     * 迟早会漏一处（漏掉的那一项表现为“改完重开就回到默认”）。
     */
    const patchMidiSettings = React.useCallback(
        (patch: Partial<MidiEditorSettings>) => {
            dispatch(setMidiEditorSettings(patch));
            void dispatch(persistUiSettings());
        },
        [dispatch],
    );

    /**
     * 控制器行的类型与显隐 —— **两个正交字段**，都落在设置片上。
     *
     * 【为什么不再是一个三态 state】"隐藏"不是一种 lane。合成一个字段时，菜单里就
     * 必须有一项「隐藏」，工具条按钮的左键也只能是"打开菜单"（用户报告的两条）。
     * 拆开之后：左键 = 显隐，右键 = 选哪条，各管一件事。
     *
     * 【为什么要持久化】用户上次看的是哪条 lane 是**工作上下文**，重开面板就该回到
     * 那一条（与 `SearchTranslitToggle` 关掉再打开回到上次的宽严同一条理由）。
     */
    const lane = midiSettings.lane;
    const laneVisible = midiSettings.laneVisible;
    const setLane = React.useCallback(
        (next: MidiLaneKind) => {
            patchMidiSettings({ lane: next, laneVisible: true });
        },
        [patchMidiSettings],
    );
    const setLaneVisible = React.useCallback(
        (next: boolean) => {
            patchMidiSettings({ laneVisible: next });
        },
        [patchMidiSettings],
    );

    /*
     * 控制器行**是否只读**（以及原因）。
     *
     * 【为什么由模型回答】同一句话要在三个地方出现：lane 左侧标签的锁图标、工具条按钮的
     * tooltip、菜单里那一项的标注。三处各判一次必然分叉 —— 尤其当"只读"不再是"lane 是
     * 控制器行"的同义词之后（可写之后它只由往返能力位决定）。
     */
    const expressionRoundTrip = snapshot?.expressionRoundTrip ?? "full";
    const laneReadonly = lane === "expression" && expressionRoundTrip !== "full";
    const laneReadonlyReason = laneReadonly ? t("midi_lane_roundtrip_partial") : null;

    /**
     * 试听通道过滤按钮的**左键**：全部 ↔ 上次的掩码。
     *
     * 【为什么左键不是"打开矩阵"】通道过滤在 DAW 里是"临时独听某条通道"，最高频的动作
     * 是"全开 ↔ 回到我上次那组"。把它藏在两层菜单后面，等于让用户为了切回来点四次。
     * 右键仍然是完整矩阵（16 位逐位开关）。
     *
     * 【从来没有设过掩码时】左键 = "只留当前选中音符用到的通道" —— 那是用户此刻唯一
     * 能表达"我想听这几个音"的方式；没有选区时**不动**，只给一条提示（静默什么都不做
     * 会让按钮看起来坏了）。
     */
    const toggleChannelFilter = React.useCallback(() => {
        const current = (previewDraft ?? snapshotRef.current?.data.preview)?.channels ?? 0xffff;
        if (current !== 0xffff) {
            // 关掉过滤：记住这一组，下次左键直接回到它。
            patchMidiSettings({ channelMask: current & 0xffff });
            patchPreview({ channels: 0xffff });
            return;
        }
        const remembered = midiSettings.channelMask & 0xffff;
        if (remembered !== 0xffff && remembered !== 0) {
            patchPreview({ channels: remembered });
            return;
        }
        const base = baseNotes();
        let mask = 0;
        for (const index of selectedIndices()) {
            const note = base[index];
            if (note) mask |= 1 << (Math.round(note.channel) & 15);
        }
        if (mask === 0) {
            showNotice(t("midi_channel_filter_no_selection"));
            return;
        }
        patchPreview({ channels: mask });
    }, [
        baseNotes,
        midiSettings.channelMask,
        patchMidiSettings,
        patchPreview,
        previewDraft,
        selectedIndices,
        showNotice,
        t,
    ]);

    /** 按当前 MIDI 设置新建一枚音符（绘制 / 菜单“在此新建”共用）。 */
    const createNoteAt = React.useCallback(
        (sec: number, pitch: number, endSec?: number): MidiNote =>
            planDrawNote({
                startSec: sec,
                endSec,
                pitch,
                gridSec,
                lengthSec: noteLengthSec,
                velocity: midiSettings.defaultVelocity,
                channel: midiSettings.defaultChannel,
                snapEnabled,
            }),
        [
            gridSec,
            midiSettings.defaultChannel,
            midiSettings.defaultVelocity,
            noteLengthSec,
            snapEnabled,
        ],
    );

    /*
     * 自动滚屏的两个写入口。
     *
     * 【为什么必须 useCallback】它们进工具条的 props；每次渲染换一个函数会让
     * AutoScrollButton 的菜单在父级重渲染时重建（与其它按钮的写法一致）。
     */
    const toggleAutoScroll = React.useCallback(() => {
        dispatch(toggleAutoScrollAction());
    }, [dispatch]);
    const applyAutoScrollMode = React.useCallback(
        (mode: AutoScrollMode) => {
            dispatch(setAutoScrollMode(mode));
        },
        [dispatch],
    );

    /** 命令入口（菜单 / 快捷键共用）。 */
    const runCommand = React.useCallback(
        (command: MidiEditCommand, payload?: string | number) => {
            switch (command) {
                case "copy":
                    copySelected();
                    return;
                case "cut":
                    void cutSelected();
                    return;
                case "paste":
                case "pasteAtPointer": {
                    const anchor =
                        command === "pasteAtPointer"
                            ? Math.max(0, menuPointerRef.current.sec)
                            : pasteAnchorSec();
                    void insertNotesAt(pasteNotesRelative(noteClipboard, anchor));
                    return;
                }
                case "duplicate":
                    void duplicateSelected();
                    return;
                case "delete":
                    void deleteSelected();
                    return;
                case "selectAll":
                    applySelectionIndices(
                        baseNotes().map((_note, index) => index),
                        // 【为什么不算“用户显式选择”】全选是动作填充：抓住其中一个拖动
                        // 应当只移动它（与 Clip 的 shouldCollapseStaleSelectionOnDrag 同判据）。
                        false,
                    );
                    return;
                case "deselect":
                    applySelectionIndices([], false);
                    return;
                /*
                 * 三条选择命令都算**用户显式选择**（intentional = true）：
                 * 抓住其中一枚拖动时整组一起动 —— 这正是"选同音高"之后用户要做的事。
                 */
                case "selectSamePitch": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const pitches = new Set(indices.map((index) => base[index]!.note));
                    applySelectionIndices(indicesByPitch(base, pitches), true);
                    return;
                }
                case "selectChannel": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const channels = new Set(indices.map((index) => base[index]!.channel));
                    applySelectionIndices(indicesByChannel(base, channels), true);
                    return;
                }
                case "invertSelection": {
                    const base = baseNotes();
                    applySelectionIndices(invertIndices(base.length, selectedIndices()), true);
                    return;
                }
                case "quantize":
                    setDialogs((previous) => ({ ...previous, quantize: true }));
                    return;
                case "transpose":
                    setDialogs((previous) => ({ ...previous, transpose: true }));
                    return;
                case "legato":
                    setDialogs((previous) => ({ ...previous, legato: true }));
                    return;
                case "humanize":
                    setDialogs((previous) => ({ ...previous, humanize: true }));
                    return;
                case "reverse": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const picked = indices
                        .map((index) => base[index])
                        .filter((note): note is MidiNote => note != null);
                    if (picked.length === 0) return;
                    const next = reverseNotes(base, indices, {
                        startSec: Math.min(...picked.map((note) => note.startSec)),
                        endSec: Math.max(...picked.map((note) => note.endSec)),
                    });
                    void commitNextNotes(next, indices);
                    return;
                }
                case "removeOverlaps": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    void commitNextNotes(removeOverlaps(base, indices), indices);
                    return;
                }
                case "split":
                    void splitAtPlayhead();
                    return;
                case "join":
                    void joinSelected();
                    return;
                /*
                 * 方向键：**有选区 = 微移音符，无选区 = 滚动视图**。
                 *
                 * 全局 window keydown 捕获先命中 midiEditor.nudge* 并
                 * stopPropagation，滚动容器的 onKeyDown 永远收不到方向键。
                 * “无选区时滚动”因此必须由命令自己完成。
                 */
                case "nudgeLeft":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(-MIDI_ARROW_SCROLL_PX, 0);
                        return;
                    }
                    void nudgeSelected(-gridSec, 0);
                    return;
                case "nudgeRight":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(MIDI_ARROW_SCROLL_PX, 0);
                        return;
                    }
                    void nudgeSelected(gridSec, 0);
                    return;
                case "nudgeUp":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(0, -MIDI_ARROW_SCROLL_PX);
                        return;
                    }
                    void nudgeSelected(0, 1);
                    return;
                case "nudgeDown":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(0, MIDI_ARROW_SCROLL_PX);
                        return;
                    }
                    void nudgeSelected(0, -1);
                    return;
                case "nudgeOctaveUp":
                    if (selectionRef.current.size === 0) return;
                    void nudgeSelected(0, 12);
                    return;
                case "nudgeOctaveDown":
                    if (selectionRef.current.size === 0) return;
                    void nudgeSelected(0, -12);
                    return;
                case "velocityUp":
                    void changeVelocity(10);
                    return;
                case "velocityDown":
                    void changeVelocity(-10);
                    return;
                case "velocityFixed":
                    setDialogs((previous) => ({ ...previous, velocityFixed: true }));
                    return;
                case "mute":
                    void toggleMuteSelected();
                    return;
                case "noteProperties":
                    setDialogs((previous) => ({ ...previous, inspector: true }));
                    return;
                case "zoomIn":
                    viewportRef.current.zoomBy(1.25);
                    return;
                case "zoomOut":
                    viewportRef.current.zoomBy(1 / 1.25);
                    return;
                case "zoomToFit":
                    zoomToFit();
                    return;
                case "zoomToSelection":
                    zoomToSelection();
                    return;
                case "toggleGhosts":
                    patchMidiSettings({ showGhosts: !showGhosts });
                    return;
                case "toggleMidiLayer":
                    dispatch(
                        setTimelineSnapSettings({
                            showMidiNotesInParamEditor: !timelineSnap.showMidiNotesInParamEditor,
                        }),
                    );
                    return;
                case "setGrid":
                    // 【写本地设置，不写全局 session.grid】改 MIDI 网格不该改时间轴网格。
                    if (typeof payload === "string")
                        patchMidiSettings({ grid: payload as GridSize });
                    return;
                case "toggleMidiSnap":
                    patchMidiSettings({ snapEnabled: !snapEnabled });
                    return;
                case "setMidiSnapGrid":
                    if (typeof payload === "string") {
                        patchMidiSettings({ grid: payload as GridSize, snapEnabled: true });
                    }
                    return;
                case "setLane":
                    if (payload === "velocity" || payload === "expression") {
                        setLane(payload);
                    }
                    return;
                case "setChannel": {
                    const channel = typeof payload === "number" ? payload : Number(payload);
                    if (!Number.isInteger(channel)) return;
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const base = baseNotes();
                    const next = base.map((note, index) =>
                        indices.includes(index) ? { ...note, channel } : note,
                    );
                    void commitNextNotes(next, indices);
                    return;
                }
                case "togglePreview": {
                    const current = snapshotRef.current;
                    if (!clip || !current) return;
                    void paramsApi
                        .setMidiPreview(clip.id, takeId || null, !current.data.preview.enabled)
                        .then(() => refreshTake({ silent: true }));
                    return;
                }
                case "previewSettings":
                    setDialogs((previous) => ({ ...previous, preview: true }));
                    return;
                case "roleMidiTake":
                    void changeRole("midi_take");
                    return;
                case "rolePitchReference":
                    void changeRole("pitch_reference");
                    return;
                case "copyMidiToClipboard":
                    void copyMidiToClipboard();
                    return;
                case "exportMidi":
                    void exportMidi();
                    return;
                case "openHostEditor":
                    void openHostEditor();
                    return;
                case "midiInfo":
                    setDialogs((previous) => ({ ...previous, info: true }));
                    return;
                case "newNoteHere": {
                    const created = createNoteAt(
                        menuPointerRef.current.sec,
                        menuPointerRef.current.pitch,
                    );
                    void insertNotesAt([created]);
                    return;
                }
                default:
                    return;
            }
        },
        [
            applySelectionIndices,
            baseNotes,
            changeRole,
            changeVelocity,
            clip,
            commitNextNotes,
            copyMidiToClipboard,
            copySelected,
            createNoteAt,
            cutSelected,
            deleteSelected,
            dispatch,
            duplicateSelected,
            exportMidi,
            gridSec,
            insertNotesAt,
            joinSelected,
            noteClipboard,
            nudgeSelected,
            openHostEditor,
            pasteAnchorSec,
            patchMidiSettings,
            refreshTake,
            selectedIndices,
            setLane,
            showGhosts,
            snapEnabled,
            splitAtPlayhead,
            takeId,
            timelineSnap.showMidiNotesInParamEditor,
            toggleMuteSelected,
            zoomToFit,
            zoomToSelection,
        ],
    );

    /** 画布坐标（视口坐标：0 = 卷帘左缘）。 */
    const canvasPoint = React.useCallback(
        (event: { clientX: number; clientY: number }) => {
            const rect = viewportApi.scrollerRef.current?.getBoundingClientRect();
            if (!rect) return { x: 0, y: 0 };
            return { x: event.clientX - rect.left, y: event.clientY - rect.top };
        },
        [viewportApi.scrollerRef],
    );

    // ── 试听 ────────────────────────────────────────────────────────
    /*
     * 试听（audition）是**界面反馈**，不是工程监听：它走前端的 WebAudio
     * （utils/PianoKeySound，与参数编辑器琴键同一实现），因此天然不会进入
     * mixdown / 导出 / 渲染缓存 / 插件 Offline。
     */
    const auditionRef = React.useRef<number | null>(null);
    const stopAudition = React.useCallback(() => {
        const current = auditionRef.current;
        if (current == null) return;
        auditionRef.current = null;
        pianoKeySound.stop(current);
    }, []);
    const startAudition = React.useCallback(
        (midi: number, velocity: number) => {
            stopAudition();
            const pitch = Math.max(0, Math.min(127, Math.round(midi)));
            auditionRef.current = pitch;
            pianoKeySound.play(pitch, Math.max(0.05, Math.min(1, velocity / 127)));
        },
        [stopAudition],
    );
    React.useEffect(() => stopAudition, [stopAudition]);

    // ── 光标 ────────────────────────────────────────────────────────
    const cursorRef = React.useRef<MidiCursor | null>(null);
    const applyCursor = React.useCallback((next: MidiCursor, canvas: HTMLCanvasElement | null) => {
        if (!canvas) return;
        if (cursorRef.current === next) return;
        cursorRef.current = next;
        canvas.style.cursor = next;
    }, []);
    /** 没有工具模式之后，默认光标只由“能否写入”决定。 */
    const toolDefaultCursor: MidiCursor = canWrite ? "crosshair" : "default";

    // ── 中键平移 ────────────────────────────────────────────────────
    const panEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);

    // ── 边缘自动滚屏 ────────────────────────────────────────────────
    const edgeDriverRef = React.useRef<EdgeScrollDriver | null>(null);
    const lastPointerEventRef = React.useRef<PointerEvent | null>(null);

    /** 用**指定的**音符表解释下标 → 选区（绘制中 draft 比 baseNotes 多一枚）。 */
    const selectAgainst = React.useCallback(
        (table: readonly MidiNote[], indices: readonly number[], intentional: boolean) => {
            applySelection(handlesOfIndices(table, indices), intentional);
        },
        [applySelection],
    );

    /** 打开上下文菜单（右键点 / 触摸长按共用）。 */
    const openMenuAt = React.useCallback(
        (clientX: number, clientY: number, point: MidiContentPoint) => {
            const base = baseNotes();
            const view = readViewport();
            const rect = viewportApi.scrollerRef.current?.getBoundingClientRect();
            if (!rect) return;
            const x = clientX - rect.left;
            const y = clientY - rect.top;
            const hit = hitNote({ notes: base, v: view, xPx: x, yPx: y, edgeBandPx: 5 });
            if (hit) {
                const hitHandle = handleAt(base, hit.index);
                if (hitHandle && !selectionRef.current.has(hitHandle)) {
                    selectAgainst(base, [hit.index], false);
                }
            }
            menuPointerRef.current = { sec: point.sec, pitch: point.pitch };
            setMenu({
                x: clientX,
                y: clientY,
                surface: hit ? "note" : "empty",
                sec: point.sec,
                pitch: point.pitch,
            });
        },
        [baseNotes, readViewport, selectAgainst, viewportApi.scrollerRef],
    );

    /**
     * 框选**预览**：只写 ref + 请求一帧。
     *
     * 【为什么返回下标而不是 handle】handle 是"值键 + 出现序号"的字符串，为 300 个
     * 命中音符各拼一次是每个 move 的主要分配来源。下标在提交时才转成 key。
     */
    const updateMarqueePreview = React.useCallback(
        (gesture: GestureState, current: MidiContentPoint) => {
            marqueeRef.current = { anchor: gesture.anchorPoint, current };
            const rect = normalizeContentRect(gesture.anchorPoint, current);
            const hits = hitNotesInContentRect({
                notes: gesture.base,
                startSec: rect.startSec,
                endSec: rect.endSec,
                lowPitch: rect.lowPitch,
                highPitch: rect.highPitch,
            });
            previewSelectionRef.current = new Set(hits);
            // 框本身每帧都要动，因此这里每帧请求一次（合并到 rAF）。
            viewportRef.current.kernel.requestFrame();
        },
        [],
    );

    /** 框选**提交**：松手时一次 setState。 */
    const commitMarqueeSelection = React.useCallback(
        (gesture: GestureState, indices: ReadonlySet<number>) => {
            const hitKeys = new Set<MidiNoteHandle>();
            for (const index of indices) {
                const handle = handleAt(gesture.base, index);
                if (handle) hitKeys.add(handle);
            }
            const mode = gesture.downMods.rangeSelectActive
                ? "add"
                : gesture.downMods.multiSelectToggleActive
                  ? "toggle"
                  : "replace";
            applySelection(
                mergeMarqueeSelection({
                    originSelection: gesture.originSelection,
                    hitKeys,
                    mode,
                }),
                true,
            );
        },
        [applySelection],
    );

    // ── 手势收尾 ────────────────────────────────────────────────────
    const finishGesture = React.useCallback(
        (
            gesture: GestureState,
            reason: GestureEndReason,
            event: globalThis.PointerEvent | null,
        ) => {
            marqueeRef.current = null;
            snapGuideRef.current = null;
            readout.hidePointer();
            if (longPressTimerRef.current != null) {
                window.clearTimeout(longPressTimerRef.current);
                longPressTimerRef.current = null;
            }
            // 收尾三条路径（pointerup / pointercancel / 失焦）共用这里：
            // 边缘滚屏与试听都必须在这里停，否则“松手后视图还在滑、音符还在响”。
            edgeDriverRef.current?.stop();
            edgeDriverRef.current = null;
            stopAudition();
            consumeOnceModifiers();

            if (reason === "cancel") {
                draftRef.current = null;
                repaint();
                return;
            }

            if (gesture.kind === "pan") {
                applyCursor(toolDefaultCursor, null);
                repaint();
                return;
            }

            if (gesture.kind === "menu") {
                if (!gesture.dragging) {
                    openMenuAt(event?.clientX ?? 0, event?.clientY ?? 0, gesture.lastPoint);
                } else {
                    // 右键**拖动** = 框选：松手才提交选区（手势期间只更新预览）。
                    const preview = previewSelectionRef.current;
                    previewSelectionRef.current = null;
                    if (preview) commitMarqueeSelection(gesture, preview);
                }
                repaint();
                return;
            }

            if (gesture.kind === "marquee") {
                const preview = previewSelectionRef.current;
                previewSelectionRef.current = null;
                if (preview) commitMarqueeSelection(gesture, preview);
                repaint();
                return;
            }

            if (gesture.kind === "velocity") {
                const draft = draftRef.current;
                if (draft) {
                    const keep = new Set<MidiNoteHandle>();
                    for (const index of gesture.indices) {
                        const handle = handleAt(draft, index);
                        if (handle) keep.add(handle);
                    }
                    const ops = buildOpsForNextNotes(gesture.base, draft);
                    // 【顺序】先立 pending（同一 tick），再清 draft —— 见 beginCommit 的说明。
                    const token = ops.length > 0 ? beginCommit(ops, keep) : null;
                    draftRef.current = null;
                    repaint();
                    if (token) void flushCommit(token);
                    return;
                }
                draftRef.current = null;
                repaint();
                return;
            }

            if (!gesture.dragging) {
                /*
                 * 没有越过 4px 阈值 = **点击**。
                 *
                 * 【为什么范围选择在这里才发生】Shift 在点击上是“范围选择”、在拖拽上
                 * 是“免吸附”。若按下就做范围选择，用户 Shift+拖动想移动音符时会先
                 * 把选区改掉 —— 这正是旧实现“两个修饰键都绑 Shift、互相覆盖”的余波。
                 */
                draftRef.current = null;
                if (gesture.downMods.rangeSelectActive && snapshotRef.current) {
                    const anchor =
                        selectionAnchorRef.current ??
                        anchorFromPoint(gesture.anchorPoint.sec, gesture.anchorPoint.pitch);
                    const result = applyRangeSelection({
                        notes: gesture.base,
                        anchor,
                        targetSec: gesture.lastPoint.sec,
                        targetPitch: gesture.lastPoint.pitch,
                    });
                    applySelection(result.selection, true);
                    selectionAnchorRef.current = anchorFromPoint(
                        gesture.lastPoint.sec,
                        gesture.lastPoint.pitch,
                    );
                    repaint();
                    return;
                }
                repaint();
                return;
            }

            const draft = draftRef.current;
            if (!draft) {
                repaint();
                return;
            }

            if (gesture.kind === "erase") {
                const indices = [...gesture.erased].sort((a, b) => a - b);
                const token =
                    indices.length > 0
                        ? beginCommit([{ type: "remove_notes", indices }], new Set())
                        : null;
                draftRef.current = null;
                repaint();
                if (token) void flushCommit(token);
                return;
            }

            if (gesture.kind === "draw") {
                const created = draft[gesture.drawIndex] ?? draft[draft.length - 1] ?? null;
                draftRef.current = null;
                repaint();
                if (created) void insertNotesAt([created]);
                return;
            }

            if (gesture.kind === "copy-move") {
                // 副本追加在 base 之后，取尾部即可（原音符保持不动）。
                const copies = draft.slice(gesture.base.length);
                draftRef.current = null;
                repaint();
                if (copies.length > 0) void insertNotesAt(copies);
                return;
            }

            const keep = new Set<MidiNoteHandle>();
            for (const index of gesture.indices) {
                const handle = handleAt(draft, index);
                if (handle) keep.add(handle);
            }
            const ops = buildOpsForNextNotes(gesture.base, draft);
            /*
             * 【先立 pending，再清 draft】`beginCommit` 是同步的：它把 pending 写进
             * ref 并立刻 `repaint()`。随后清 draft 再重绘，画布读到的就是
             * `pending.after` —— 用户看到音符**停在新位置**，而不是先回到原位。
             */
            const token = ops.length > 0 ? beginCommit(ops, keep) : null;
            draftRef.current = null;
            repaint();
            if (token) void flushCommit(token);
        },
        [
            applyCursor,
            applySelection,
            beginCommit,
            commitMarqueeSelection,
            flushCommit,
            insertNotesAt,
            openMenuAt,
            repaint,
            readout,
            stopAudition,
            toolDefaultCursor,
        ],
    );

    /**
     * 移动手势的读数：第一行是**音符落到哪**（项目时间格式），第二行是音高与半音增量。
     *
     * 【为什么不是 `"+2 st · 0.125s"`】那是调试输出：`st` 是英文缩写、秒是裸数字，
     * 而且与标尺 / 光标读数的时间口径不同（用户报告的第 1 条审计项）。用户真正要回答的
     * 两个问题是"落点在哪"和"移了几个半音"。
     */
    const showNoteMoveReadout = React.useCallback(
        (
            event: { clientX: number; clientY: number },
            note: MidiNote | undefined,
            deltaPitch: number,
        ) => {
            if (!note) return;
            const label = midiToLabel(Math.round(note.note));
            readout.showPointer(event, [
                readoutPosition(note.startSec),
                deltaPitch === 0 ? label : `${label} (${deltaPitch > 0 ? "+" : ""}${deltaPitch})`,
            ]);
        },
        [readout, readoutPosition],
    );

    /** 手势移动（window 级）。 */
    const handleGestureMove = React.useCallback(
        (event: globalThis.PointerEvent) => {
            const gesture = gestureRef.current;
            if (!gesture || event.pointerId !== gesture.pointerId) return;
            // 指针键已经全部松开 ⇒ 那次 pointerup 丢了（切窗、指针被抢、元素被卸载）。
            // 走 "up" 而不是 "cancel"：用户确实完成了这一笔，只是我们没收到事件。
            if (event.buttons === 0) {
                gestureEndRef.current?.();
                return;
            }
            const { x, y } = canvasPoint(event);
            const view = readViewport();
            const point: MidiContentPoint = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
            gesture.lastPoint = point;
            gesture.lastX = x;
            gesture.lastY = y;

            // 一旦真的开始拖（而不是点一下），试听立刻停：拖 100 个音符时持续发一个音
            // 只会变成噪声。框选与力度手势本来就不发声，无需处理。
            if (gesture.kind !== "marquee" && gesture.kind !== "velocity") stopAudition();

            lastPointerEventRef.current = event;
            edgeDriverRef.current?.track(event.clientX, event.clientY);

            if (gesture.kind === "velocity") {
                const laneY = event.clientY - gesture.laneTop;
                const usable = Math.max(1, gesture.laneHeight - 12);
                const value = Math.round(127 * Math.max(0, Math.min(1, 1 - (laneY - 6) / usable)));
                draftRef.current = planVelocity({
                    base: gesture.base,
                    indices: gesture.indices,
                    primaryIndex: gesture.primaryIndex,
                    value,
                    // 按住“精细调整”时按相对增量同步整组（保持力度差），
                    // 否则整组设为同值 —— 与 DAW 的多选力度编辑一致。
                    relative: isModifierActive(kbFineAdjust, event),
                });
                readout.showPointer(event, [t("midi_velocity_lane") + " " + String(value)]);
                repaint();
                return;
            }

            if (gesture.kind === "pan") {
                // 平移用**绝对**位置写入：相对累加会在指针回到原点时回不到原点。
                viewportRef.current.scrollToPx(
                    gesture.panLeft - (x - gesture.startX),
                    gesture.panTop - (y - gesture.startY),
                );
                return;
            }

            const dxPx = (point.sec - gesture.anchorPoint.sec) * view.pxPerSec;
            const dyPx = -(point.pitch - gesture.anchorPoint.pitch) * view.rowHeightPx;

            if (!gesture.dragging) {
                if (Math.hypot(x - gesture.startX, y - gesture.startY) < MIDI_DRAG_THRESHOLD_PX) {
                    return;
                }
                gesture.dragging = true;
                if (gesture.kind === "menu") {
                    // 右键拖动 = 框选（与右键点开菜单区分开）。
                    applyCursor("crosshair", null);
                }
                if (
                    gesture.kind === "move" ||
                    gesture.kind === "resize-left" ||
                    gesture.kind === "resize-right"
                ) {
                    const anchorKey = handleAt(gesture.base, gesture.primaryIndex);
                    if (
                        shouldCollapseSelectionOnDrag({
                            selectionSize: gesture.indices.length,
                            intentional: selectionIntentionalRef.current,
                            anchorInSelection:
                                anchorKey != null && selectionRef.current.has(anchorKey),
                            copyModifier: false,
                        })
                    ) {
                        selectAgainst(gesture.base, [gesture.primaryIndex], false);
                    }
                }
            }

            if (gesture.kind === "menu" || gesture.kind === "marquee") {
                // 手势期间**不碰 React**：只更新预览 ref 并请求一帧。
                updateMarqueePreview(gesture, point);
                return;
            }

            if (gesture.kind === "erase") {
                const hit = hitNote({
                    notes: gesture.base,
                    v: view,
                    xPx: x,
                    yPx: y,
                    edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
                });
                if (!hit) return;
                if (!addErasedIndex(gesture.erased, hit.index)) return;
                draftRef.current = gesture.base.filter(
                    (_note, index) => !gesture.erased.has(index),
                );
                repaint();
                return;
            }

            const noSnap = gesture.downMods.altKeyDown ? false : isModifierActive(kbNoSnap, event);

            if (gesture.kind === "draw") {
                const next = createNoteAt(
                    gesture.anchorPoint.sec,
                    Math.round(gesture.anchorPoint.pitch),
                    point.sec,
                );
                if (noSnap) {
                    // 免吸附：起点也不需要吸格。
                    const raw = planDrawNote({
                        startSec: gesture.anchorPoint.sec,
                        endSec: point.sec,
                        pitch: gesture.anchorPoint.pitch,
                        gridSec,
                        lengthSec: noteLengthSec,
                        velocity: midiSettings.defaultVelocity,
                        channel: midiSettings.defaultChannel,
                        snapEnabled: false,
                    });
                    draftRef.current = [...gesture.base, raw];
                    snapGuideRef.current = raw.endSec;
                    readout.showPointer(event, [
                        readoutPosition(raw.startSec),
                        t("midi_readout_length") + " " + readoutDuration(raw.endSec - raw.startSec),
                    ]);
                } else {
                    draftRef.current = [...gesture.base, next];
                    snapGuideRef.current = next.endSec;
                    readout.showPointer(event, [
                        readoutPosition(next.startSec),
                        t("midi_readout_length") +
                            " " +
                            readoutDuration(next.endSec - next.startSec),
                    ]);
                }
                repaint();
                return;
            }

            if (gesture.kind === "copy-move") {
                const plan = planMoveNotes({
                    base: gesture.base,
                    indices: gesture.indices,
                    primaryIndex: gesture.primaryIndex,
                    dxPx,
                    dyPx,
                    pxPerSec: view.pxPerSec,
                    rowHeightPx: view.rowHeightPx,
                    gridSec,
                    snapEnabled: snapEnabled && !noSnap,
                });
                if (!plan) return;
                const copies: MidiNote[] = [];
                for (const index of gesture.indices) copies.push(plan.notes[index]!);
                draftRef.current = [...gesture.base, ...copies];
                snapGuideRef.current = plan.notes[gesture.primaryIndex]?.startSec ?? null;
                showNoteMoveReadout(event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
                repaint();
                return;
            }

            if (gesture.kind === "move") {
                const plan = planMoveNotes({
                    base: gesture.base,
                    indices: gesture.indices,
                    primaryIndex: gesture.primaryIndex,
                    dxPx,
                    dyPx,
                    pxPerSec: view.pxPerSec,
                    rowHeightPx: view.rowHeightPx,
                    gridSec,
                    snapEnabled: snapEnabled && !noSnap,
                });
                if (!plan) return;
                draftRef.current = plan.notes;
                snapGuideRef.current = plan.notes[gesture.primaryIndex]?.startSec ?? null;
                showNoteMoveReadout(event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
                repaint();
                return;
            }

            const edge = gesture.kind === "resize-left" ? "left" : "right";
            const plan = planResizeNotes({
                base: gesture.base,
                indices: gesture.indices,
                primaryIndex: gesture.primaryIndex,
                edge,
                dxPx,
                pxPerSec: view.pxPerSec,
                gridSec,
                snapEnabled: snapEnabled && !noSnap,
            });
            if (!plan) return;
            draftRef.current = plan.notes;
            const primary = plan.notes[gesture.primaryIndex];
            snapGuideRef.current =
                edge === "left" ? (primary?.startSec ?? null) : (primary?.endSec ?? null);
            if (primary) {
                readout.showPointer(event, [
                    readoutPosition(edge === "left" ? primary.startSec : primary.endSec),
                    t("midi_readout_length") +
                        " " +
                        readoutDuration(primary.endSec - primary.startSec),
                ]);
            }
            repaint();
        },
        [
            applyCursor,
            updateMarqueePreview,
            canvasPoint,
            createNoteAt,
            gridSec,
            kbFineAdjust,
            kbNoSnap,
            midiSettings.defaultChannel,
            midiSettings.defaultVelocity,
            noteLengthSec,
            readViewport,
            readout,
            readoutDuration,
            readoutPosition,
            repaint,
            selectAgainst,
            showNoteMoveReadout,
            snapEnabled,
            stopAudition,
            t,
        ],
    );

    /** 开始一次手势（window 级 move / up / cancel）。 */
    const beginGesture = React.useCallback(
        (state: GestureState, captureTarget: Element | null) => {
            gestureRef.current = state;
            let unregisterAbort: (() => void) | null = null;
            const handle = startPointerGesture({
                pointerId: state.pointerId,
                captureTarget,
                onMove: (event) => handleGestureMove(event),
                onEnd: (reason, event) => {
                    unregisterAbort?.();
                    unregisterAbort = null;
                    const current = gestureRef.current;
                    gestureRef.current = null;
                    gestureEndRef.current = null;
                    if (current) finishGesture(current, reason, event);
                },
                extra: [
                    {
                        type: "contextmenu",
                        listener: (event) => event.preventDefault(),
                    },
                ],
            });
            gestureEndRef.current = handle.end;
            /*
             * 边缘自动滚屏：一条手势一个驱动。
             *
             * 两条轴共用同一份矩形（驱动每帧只取一次 getBoundingClientRect），
             * 速度常量按“每秒多少 CSS px”给，与帧率无关。
             */
            edgeDriverRef.current = createEdgeScrollDriver({
                getBounds: () => {
                    const el = viewportRef.current.scrollerRef.current;
                    if (!el) return null;
                    const rect = el.getBoundingClientRect();
                    return {
                        left: rect.left,
                        right: rect.right,
                        top: rect.top,
                        bottom: rect.bottom,
                    };
                },
                axes: [
                    createHorizontalEdgeScrollAxis({
                        getScrollLeft: () => viewportRef.current.readViewport().scrollLeftPx,
                        setScrollLeft: (next) => {
                            const view = viewportRef.current.readViewport();
                            viewportRef.current.scrollToPx(next, view.scrollTopPx);
                        },
                        getMaxScrollLeft: () => {
                            const view = viewportRef.current.readViewport();
                            return Math.max(0, view.contentWidthPx - view.viewportWidthPx);
                        },
                        getMinScrollLeft: () => 0,
                        maxSpeedPxPerSec: MIDI_EDGE_SCROLL_X_PX_PER_SEC,
                    }),
                    createVerticalEdgeScrollAxis({
                        getScrollTop: () => viewportRef.current.readViewport().scrollTopPx,
                        setScrollTop: (next) => {
                            const view = viewportRef.current.readViewport();
                            viewportRef.current.scrollToPx(view.scrollLeftPx, next);
                        },
                        getMaxScrollTop: () => maxScrollTopPx(viewportRef.current.readViewport()),
                        maxSpeedPxPerSec: MIDI_EDGE_SCROLL_Y_PX_PER_SEC,
                    }),
                ],
                onScrolled: () => {
                    // 视图动了：用**同一个**指针位置重算 —— 内容坐标让锚点留在内容上，
                    // 于是框/音符跟着时间轴扩展，而不是留在屏幕上。
                    const last = lastPointerEventRef.current;
                    if (last) handleGestureMove(last);
                },
            });
            // 【为什么必须接这一层】拖拽途中 Alt+Tab 切走（或最小化）并在窗口外松手时，
            // WebView2 不会把 pointerup / pointercancel 派回本窗口 —— 收尾永不执行，
            // 草稿、吸附提示线与读数全部冻在画面上。
            unregisterAbort = registerDragAbort(() => handle.end("cancel"));
        },
        [finishGesture, handleGestureMove],
    );

    // ── 画布指针 ────────────────────────────────────────────────────
    const onCanvasPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current) return;
            const native = event.nativeEvent;
            const target = event.currentTarget;
            // 一次只允许一个手势。第二根手指（掌压）、笔尖切换、以及“上一笔的
            // pointerup 丢了”都会走到这里；宁可丢掉这一次按下。
            if (gestureRef.current) return;

            const { x, y } = canvasPoint(native);
            const view = readViewport();
            const point: MidiContentPoint = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
            const base = liveNotes();
            const mods = resolveMidiSelectionModifiers({
                event: native,
                multiSelectKb: kbMultiSelect,
                rangeSelectKb: kbRangeSelect,
            });

            /*
             * 中键拖动 = 平移视图（不改任何音符）。
             *
             * 【为什么必须有】128 行音高 + 长片段，没有中键平移就只能去够那两条
             * 8px 的滚动条。
             */
            if (native.button === 1) {
                native.preventDefault();
                applyCursor("grabbing", target);
                beginGesture(
                    {
                        kind: "pan",
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        downMods: mods,
                        anchorPoint: point,
                        originSelection: selectionRef.current,
                        base,
                        indices: [],
                        primaryIndex: -1,
                        drawIndex: -1,
                        erased: new Set(),
                        laneTop: 0,
                        laneHeight: 0,
                        panLeft: view.scrollLeftPx,
                        panTop: view.scrollTopPx,
                        dragging: true,
                        lastPoint: point,
                        lastX: x,
                        lastY: y,
                    },
                    target,
                );
                panEndRef.current = gestureEndRef.current;
                return;
            }

            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(native.pointerType === "touch"),
            });

            // 右键：按下只记录，拖动升级为框选，松开（未拖动）才开菜单。
            if (native.button === 2) {
                native.preventDefault();
                beginGesture(
                    {
                        kind: "menu",
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        downMods: mods,
                        anchorPoint: point,
                        originSelection: selectionRef.current,
                        base,
                        indices: [],
                        primaryIndex: -1,
                        drawIndex: -1,
                        erased: new Set(),
                        laneTop: 0,
                        laneHeight: 0,
                        panLeft: view.scrollLeftPx,
                        panTop: view.scrollTopPx,
                        dragging: false,
                        lastPoint: point,
                        lastX: x,
                        lastY: y,
                    },
                    target,
                );
                return;
            }

            if (native.button !== 0) return;

            // 触摸没有右键：长按 = 上下文菜单。
            if (native.pointerType === "touch") {
                if (longPressTimerRef.current != null) {
                    window.clearTimeout(longPressTimerRef.current);
                }
                longPressTimerRef.current = window.setTimeout(() => {
                    longPressTimerRef.current = null;
                    const current = gestureRef.current;
                    if (!current || current.dragging) return;
                    openMenuAt(native.clientX, native.clientY, current.lastPoint);
                    gestureEndRef.current?.("cancel");
                }, MIDI_LONG_PRESS_MENU_MS);
            }

            // Alt = 擦除（旁路一切选择修饰键）。
            if (mods.altKeyDown) {
                if (!canWrite) return;
                const erased = new Set<number>();
                if (hit) addErasedIndex(erased, hit.index);
                draftRef.current = base.filter((_note, index) => !erased.has(index));
                beginGesture(
                    {
                        kind: "erase",
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        downMods: mods,
                        anchorPoint: point,
                        originSelection: selectionRef.current,
                        base,
                        indices: [],
                        primaryIndex: hit ? hit.index : -1,
                        drawIndex: -1,
                        erased,
                        laneTop: 0,
                        laneHeight: 0,
                        panLeft: view.scrollLeftPx,
                        panTop: view.scrollTopPx,
                        dragging: false,
                        lastPoint: point,
                        lastX: x,
                        lastY: y,
                    },
                    target,
                );
                repaint();
                return;
            }

            if (hit) {
                let indices = indicesOfHandles(base, selectionRef.current);
                let intentional = selectionIntentionalRef.current;
                if (mods.multiSelectToggleActive) {
                    const result = applyClickSelection({
                        notes: base,
                        selection: selectionRef.current,
                        index: hit.index,
                        mods,
                    });
                    applySelection(result.selection, true);
                    indices = indicesOfHandles(base, result.selection);
                    intentional = true;
                } else if (!indices.includes(hit.index)) {
                    selectAgainst(base, [hit.index], false);
                    indices = [hit.index];
                    intentional = false;
                }
                // 锚点：点击即更新（Shift 范围选择从这里扩展）。
                selectionAnchorRef.current = anchorFromNote(
                    base,
                    hit.index,
                    point.sec,
                    point.pitch,
                );
                if (indices.length === 0) return;
                if (!canWrite) return;

                // 点音符短促试听：用户第一件想知道的事是“这枚音符是什么音”。
                const auditioned = base[hit.index];
                if (auditioned) startAudition(auditioned.note, auditioned.velocity);

                const copyDrag = isModifierActive(kbCopyDrag, native);
                const kind: GestureKind = copyDrag
                    ? "copy-move"
                    : hit.edge === "left"
                      ? "resize-left"
                      : hit.edge === "right"
                        ? "resize-right"
                        : "move";
                const gesture: GestureState = {
                    kind,
                    pointerId: native.pointerId,
                    startX: x,
                    startY: y,
                    downMods: mods,
                    anchorPoint: point,
                    originSelection: selectionRef.current,
                    base,
                    indices,
                    primaryIndex: primaryIndexOf(base, indices),
                    drawIndex: -1,
                    erased: new Set(),
                    laneTop: 0,
                    laneHeight: 0,
                    panLeft: view.scrollLeftPx,
                    panTop: view.scrollTopPx,
                    dragging: false,
                    lastPoint: point,
                    lastX: x,
                    lastY: y,
                };
                void intentional;
                beginGesture(gesture, target);
                return;
            }

            // 空白：左键 = 画音符（REAPER 工厂默认）。
            selectionAnchorRef.current = anchorFromPoint(point.sec, point.pitch);
            if (!canWrite) {
                applySelection(new Set(), false);
                return;
            }
            const created = createNoteAt(point.sec, point.pitch);
            const draft = [...base, created];
            draftRef.current = draft;
            selectAgainst(draft, [draft.length - 1], false);
            beginGesture(
                {
                    kind: "draw",
                    pointerId: native.pointerId,
                    startX: x,
                    startY: y,
                    downMods: mods,
                    anchorPoint: point,
                    originSelection: selectionRef.current,
                    base,
                    indices: [draft.length - 1],
                    primaryIndex: draft.length - 1,
                    drawIndex: draft.length - 1,
                    erased: new Set(),
                    laneTop: 0,
                    laneHeight: 0,
                    panLeft: view.scrollLeftPx,
                    panTop: view.scrollTopPx,
                    dragging: false,
                    lastPoint: point,
                    lastX: x,
                    lastY: y,
                },
                target,
            );
            repaint();
        },
        [
            applyCursor,
            applySelection,
            beginGesture,
            canWrite,
            canvasPoint,
            createNoteAt,
            kbCopyDrag,
            kbMultiSelect,
            kbRangeSelect,
            liveNotes,
            openMenuAt,
            readViewport,
            repaint,
            selectAgainst,
            startAudition,
        ],
    );

    /**
     * 悬停：只改光标，不做别的。
     *
     * 命中需要 draft（拖动中的草稿），而 draft 是模型的 ref。画布只负责画，
     * 光标由模型算 —— 两者共用同一份几何。
     */
    const onCanvasPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) {
                applyCursor("grabbing", event.currentTarget);
                return;
            }
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = liveNotes();
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
            });
            applyCursor(
                midiCursorFor({
                    hit,
                    dragging: false,
                    overVelocityBar: false,
                    canWrite,
                    eraseModifier: event.nativeEvent.altKey,
                }),
                event.currentTarget,
            );
        },
        [applyCursor, canWrite, canvasPoint, liveNotes, readViewport],
    );

    /** 指针离开画布：光标回到默认值（不留在 move / ew-resize 上）。 */
    const onCanvasPointerLeave = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) return;
            applyCursor(toolDefaultCursor, event.currentTarget);
        },
        [applyCursor, toolDefaultCursor],
    );

    /**
     * 双击。
     *
     * REAPER 的工厂默认是**双击音符 = 删除**（不是打开检查器）。检查器移到
     * 右键菜单 / Alt+Enter —— 那是低频动作，不该占用最高频的双击。
     */
    const onCanvasDoubleClick = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current) return;
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = baseNotes();
            const hit = hitNote({ notes: base, v: view, xPx: x, yPx: y, edgeBandPx: 5 });
            if (hit) {
                if (!canWrite) return;
                void commitOps([{ type: "remove_notes", indices: [hit.index] }], new Set());
                return;
            }
            if (!canWrite) return;
            const created = createNoteAt(xToSec(view, x), pitchAtY(view, y));
            void insertNotesAt([created]);
        },
        [baseNotes, canWrite, canvasPoint, commitOps, createNoteAt, insertNotesAt, readViewport],
    );

    /** 右键菜单事件只吞掉浏览器菜单；真正的菜单由 pointerup 决定。 */
    const onCanvasContextMenu = React.useCallback((event: React.MouseEvent<HTMLCanvasElement>) => {
        event.preventDefault();
    }, []);

    // ── 力度 lane ───────────────────────────────────────────────────
    const onVelocityPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current || event.button !== 0) return;
            if (gestureRef.current) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const x = event.clientX - rect.left;
            const view = readViewport();
            const base = baseNotes();
            const hit = hitVelocityBar({ notes: base, v: view, xPx: x, tolerancePx: 6 });
            if (hit == null) return;
            /*
             * 【为什么"命中柱在选区里"要改整组】和弦的柱是**一根**，而选区可能是八枚
             * 音符。此时用户按下的意思是"把这批一起调"，不是"只调这一枚"；反之若命中
             * 的柱不在选区里，选区先被替换成这一根柱代表的全部音符（聚合柱 = 整组）。
             */
            let indices = indicesOfHandles(base, selectionRef.current);
            if (!hit.indices.some((index) => indices.includes(index))) {
                selectAgainst(base, hit.indices, false);
                indices = [...hit.indices];
            }
            draftRef.current = base;
            beginGesture(
                {
                    kind: "velocity",
                    pointerId: event.nativeEvent.pointerId,
                    startX: x,
                    startY: event.clientY - rect.top,
                    downMods: resolveMidiSelectionModifiers({
                        event: event.nativeEvent,
                        multiSelectKb: kbMultiSelect,
                        rangeSelectKb: kbRangeSelect,
                    }),
                    anchorPoint: { sec: xToSec(view, x), pitch: 0 },
                    originSelection: selectionRef.current,
                    base,
                    indices,
                    primaryIndex: hit.index,
                    drawIndex: -1,
                    erased: new Set(),
                    laneTop: rect.top,
                    laneHeight: rect.height,
                    panLeft: 0,
                    panTop: 0,
                    dragging: true,
                    lastPoint: { sec: xToSec(view, x), pitch: 0 },
                    lastX: x,
                    lastY: event.clientY - rect.top,
                },
                event.currentTarget,
            );
        },
        [baseNotes, beginGesture, kbMultiSelect, kbRangeSelect, readViewport, selectAgainst],
    );

    /**
     * 力度行悬停：柱子上是 ns-resize + 该柱的力度读数，空白是默认箭头。
     *
     * 【为什么悬停也给读数】拖动时才出现的读数等于"只有动手的人看得到"：用户在
     * 决定"要不要动这一笔"之前就想知道它是多少。参数编辑器的曲线读数也是悬停即有。
     */
    const onVelocityPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) {
                applyCursor("grabbing", event.currentTarget);
                return;
            }
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const base = baseNotes();
            const hit = hitVelocityBar({
                notes: base,
                v: view,
                xPx: event.clientX - rect.left,
                tolerancePx: 6,
            });
            applyCursor(hit == null ? "default" : "ns-resize", event.currentTarget);
            const note = hit == null ? undefined : base[hit.index];
            if (note) {
                readout.showPointer(event, [
                    t("midi_velocity_lane") + " " + String(Math.round(note.velocity)),
                ]);
            } else {
                readout.hidePointer();
            }
        },
        [applyCursor, baseNotes, readout, readViewport, t],
    );

    /** 离开力度行：读数必须跟着消失（拖动中不隐藏 —— 那时读数由手势层接管）。 */
    const onVelocityPointerLeave = React.useCallback(() => {
        if (gestureRef.current) return;
        readout.hidePointer();
    }, [readout]);

    // ── 控制器行编辑（阶段 4）──────────────────────────────────────
    const expressionGestureRef = React.useRef<ExpressionGestureState | null>(null);
    const expressionGestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(
        null,
    );
    const expressionAbortRef = React.useRef<(() => void) | null>(null);

    /** 指针位置 → 内容坐标（时间 + 值），lane 与手势共用同一份换算。 */
    const expressionLanePoint = React.useCallback(
        (canvas: HTMLCanvasElement, clientX: number, clientY: number) => {
            const rect = canvas.getBoundingClientRect();
            const view = {
                ...readViewport(),
                viewportWidthPx: Math.max(1, Math.round(rect.width)),
                viewportHeightPx: Math.max(1, Math.round(rect.height)),
            };
            const x = clientX - rect.left;
            const y = clientY - rect.top;
            return {
                rect,
                view,
                x,
                y,
                timeSec: Math.max(0, Math.min(lengthSec, xToSec(view, x))),
                value: expressionLaneValueAtY(expressionSource, y, rect.height),
            };
        },
        [expressionSource, lengthSec, readViewport],
    );

    const hitExpressionAt = React.useCallback(
        (args: {
            readonly events: readonly MidiExpressionEvent[];
            readonly view: MidiViewport;
            readonly x: number;
            readonly y: number;
            readonly height: number;
        }) =>
            hitExpressionPoint({
                events: args.events,
                source: expressionSource,
                // 命中按**显示**过滤：用户看得见的那条曲线才点得到。
                channel: expressionChannel,
                view: args.view,
                xPx: args.x,
                yPx: args.y,
                heightPx: args.height,
                tolerancePx: 6,
            }),
        [expressionChannel, expressionSource],
    );

    /** 控制器手势收尾：一次手势 = 一条 set_expression。 */
    const finishExpressionGesture = React.useCallback(
        (reason: GestureEndReason) => {
            const gesture = expressionGestureRef.current;
            expressionGestureRef.current = null;
            expressionGestureEndRef.current = null;
            const abort = expressionAbortRef.current;
            expressionAbortRef.current = null;
            abort?.();
            const draft = expressionDraftRef.current;
            expressionDraftRef.current = null;
            if (gesture && draft && reason !== "cancel" && draft !== gesture.base) {
                void commitOps(
                    [
                        {
                            type: "set_expression",
                            expression: draft.map(toBackendExpression),
                        },
                    ],
                    null,
                );
            }
            readout.hidePointer();
            viewportRef.current.kernel.requestFrame();
        },
        [commitOps, readout],
    );

    const handleExpressionGestureMove = React.useCallback(
        (event: globalThis.PointerEvent) => {
            const gesture = expressionGestureRef.current;
            if (!gesture) return;
            const point = expressionLanePoint(gesture.canvas, event.clientX, event.clientY);
            if (gesture.mode === "erase") {
                const hit = hitExpressionAt({
                    events: gesture.base,
                    view: point.view,
                    x: point.x,
                    y: point.y,
                    height: point.rect.height,
                });
                if (hit && !gesture.erased.has(hit.index)) {
                    gesture.erased.add(hit.index);
                    expressionDraftRef.current = removePoints({
                        events: gesture.base,
                        indices: [...gesture.erased],
                    });
                    viewportRef.current.kernel.requestFrame();
                }
                return;
            }
            if (gesture.mode === "move") {
                const baseEvent = gesture.base[gesture.pointIndex];
                // Shift = 只改值（时间锁在原处）：微调 CC 时手会横向抖。
                const timeSec = event.shiftKey && baseEvent ? baseEvent.timeSec : point.timeSec;
                expressionDraftRef.current = movePoint({
                    events: gesture.base,
                    index: gesture.pointIndex,
                    timeSec,
                    value: point.value,
                    lengthSec,
                });
                readout.showPointer(event, [
                    tVars("midi_readout_point", {
                        time: readoutPosition(timeSec),
                        value: Math.round(point.value),
                    }),
                ]);
                viewportRef.current.kernel.requestFrame();
                return;
            }
            const last = gesture.stroke[gesture.stroke.length - 1];
            if (last && Math.abs(point.x - gesture.lastX) < 2) {
                // 同一个 x：覆盖最后那个采样（不是再插一个）。
                last.timeSec = point.timeSec;
                last.value = point.value;
            } else {
                gesture.stroke.push({ timeSec: point.timeSec, value: point.value });
                gesture.lastX = point.x;
            }
            expressionDraftRef.current = applyStroke({
                events: gesture.base,
                source: expressionSource,
                channel: gesture.channel,
                samples: gesture.stroke,
            });
            readout.showPointer(event, [
                tVars("midi_readout_point", {
                    time: readoutPosition(point.timeSec),
                    value: Math.round(point.value),
                }),
            ]);
            viewportRef.current.kernel.requestFrame();
        },
        [
            expressionLanePoint,
            expressionSource,
            hitExpressionAt,
            lengthSec,
            readout,
            readoutPosition,
            tVars,
        ],
    );

    const onExpressionPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (laneReadonly || !canWrite || !snapshotRef.current) return;
            if (gestureRef.current || expressionGestureRef.current) return;
            const canvas = event.currentTarget;
            const point = expressionLanePoint(canvas, event.clientX, event.clientY);
            const base = expressionEventsRef.current;
            const hit = hitExpressionAt({
                events: base,
                view: point.view,
                x: point.x,
                y: point.y,
                height: point.rect.height,
            });
            const mode: ExpressionGestureState["mode"] = event.altKey
                ? "erase"
                : hit
                  ? "move"
                  : "stroke";
            const gesture: ExpressionGestureState = {
                pointerId: event.nativeEvent.pointerId,
                mode,
                canvas,
                base,
                channel: expressionEditChannel,
                stroke: [],
                pointIndex: hit?.index ?? -1,
                erased: new Set(),
                lastX: point.x,
            };
            if (mode === "stroke") {
                gesture.stroke.push({ timeSec: point.timeSec, value: point.value });
                expressionDraftRef.current = applyStroke({
                    events: base,
                    source: expressionSource,
                    channel: gesture.channel,
                    samples: gesture.stroke,
                });
            } else if (mode === "erase") {
                if (hit) gesture.erased.add(hit.index);
                expressionDraftRef.current = hit
                    ? removePoints({ events: base, indices: [hit.index] })
                    : base;
            } else {
                expressionDraftRef.current = base;
            }
            expressionGestureRef.current = gesture;
            event.preventDefault();
            const handle = startPointerGesture({
                pointerId: gesture.pointerId,
                captureTarget: canvas,
                onMove: handleExpressionGestureMove,
                onEnd: (reason) => {
                    const abort = expressionAbortRef.current;
                    expressionAbortRef.current = null;
                    abort?.();
                    finishExpressionGesture(reason);
                },
            });
            expressionGestureEndRef.current = handle.end;
            expressionAbortRef.current = registerDragAbort(() => handle.end("cancel"));
            viewportRef.current.kernel.requestFrame();
        },
        [
            canWrite,
            expressionEditChannel,
            expressionLanePoint,
            expressionSource,
            finishExpressionGesture,
            handleExpressionGestureMove,
            hitExpressionAt,
            laneReadonly,
        ],
    );

    /** 双击一个点 = 删掉它（与卷帘双击音符同一条手势语言）。 */
    const onExpressionDoubleClick = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            if (laneReadonly || !canWrite) return;
            const point = expressionLanePoint(event.currentTarget, event.clientX, event.clientY);
            const base = expressionEventsRef.current;
            const hit = hitExpressionAt({
                events: base,
                view: point.view,
                x: point.x,
                y: point.y,
                height: point.rect.height,
            });
            if (!hit) return;
            void commitOps(
                [
                    {
                        type: "set_expression",
                        expression: removePoints({ events: base, indices: [hit.index] }).map(
                            toBackendExpression,
                        ),
                    },
                ],
                null,
            );
        },
        [canWrite, commitOps, expressionLanePoint, hitExpressionAt, laneReadonly],
    );

    /**
     * 控制器行悬停：给出**指针处那条曲线**的值。
     *
     * 【为什么取"最后一条不晚于指针的事件"】CC 与弯音都是阶跃量：指针停在两点之间时，
     * 那一段的真实取值就是前一个点。弯音在 DAW 里通常画成折线，但读数取阶跃值不会
     * 误导用户 —— 它回答的是"此刻这条 lane 上是什么值"。
     *
     * 【为什么只读】控制器行目前不可编辑（见 `MidiExpressionLane` 头注）；读数在这里
     * 的作用是"看"，与参数编辑器看曲线同一条理由。
     */
    const onExpressionPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            const rect = event.currentTarget.getBoundingClientRect();
            const view = {
                ...readViewport(),
                viewportWidthPx: Math.max(1, Math.round(rect.width)),
            };
            const sec = xToSec(view, event.clientX - rect.left);
            const channel = expressionChannel;
            let found: MidiExpressionEvent | null = null;
            for (const entry of expressionEvents) {
                if (entry.timeSec > sec) break;
                const entryChannel = "channel" in entry.kind ? entry.kind.channel : null;
                if (channel != null && entryChannel !== channel) continue;
                if (expressionKind === "pitch_bend") {
                    if (entry.kind.type !== "pitch_bend") continue;
                } else if (
                    entry.kind.type !== "control_change" ||
                    entry.kind.controller !== expressionController
                ) {
                    continue;
                }
                found = entry;
            }
            if (!found) {
                readout.hidePointer();
                return;
            }
            if (found.kind.type === "pitch_bend") {
                const value = found.kind.value;
                readout.showPointer(event, [
                    tVars("midi_readout_pitch_bend", {
                        value: (value > 0 ? "+" : "") + String(value),
                    }),
                ]);
                return;
            }
            if (found.kind.type === "control_change") {
                readout.showPointer(event, [
                    tVars("midi_readout_cc", {
                        n: found.kind.controller,
                        value: found.kind.value,
                    }),
                ]);
            }
        },
        [
            expressionChannel,
            expressionController,
            expressionEvents,
            expressionKind,
            readout,
            readViewport,
            tVars,
        ],
    );

    const onExpressionPointerLeave = React.useCallback(() => {
        readout.hidePointer();
    }, [readout]);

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
    }, [applySelection, rootRef]);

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
        writeSeqRef.current.invalidate();
        gestureEndRef.current?.("cancel");
        void refreshTake({ silent: true });
    }, [historyRevision, refreshTake]);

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
        writeSeqRef.current.invalidate();
        gestureEndRef.current?.("cancel");
        void refreshTake({ silent: true });
    }, [refreshTake, takeContentKey]);

    // ── 快捷键列 ────────────────────────────────────────────────────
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
    const visibleNotes = displayNotes;
    const menuInput = React.useMemo(() => {
        const mixed = {
            pitch: new Set(selectedNotes.map((note) => Math.round(note.note))).size > 1,
            channel: new Set(selectedNotes.map((note) => Math.round(note.channel))).size > 1,
            velocity: new Set(selectedNotes.map((note) => Math.round(note.velocity))).size > 1,
            muted: new Set(selectedNotes.map((note) => note.muted)).size > 1,
        };
        const single =
            selectedNotes.length === 1
                ? {
                      pitch: selectedNotes[0]!.note,
                      startSec: selectedNotes[0]!.startSec,
                      lengthSec: selectedNotes[0]!.endSec - selectedNotes[0]!.startSec,
                      velocity: selectedNotes[0]!.velocity,
                      channel: selectedNotes[0]!.channel,
                      muted: selectedNotes[0]!.muted,
                  }
                : null;
        return {
            selectionCount: selectedNotes.length,
            selectionMixed: mixed,
            single,
            // 【为什么现读 ref】菜单只在打开时渲染一次；播放头由传输层高频更新，
            // 订阅它等于给整块面板加一条 33Hz 重渲染通路（见 playheadSecRef）。
            playheadInClip: clip != null && projectToSource(clip, playheadSecRef.current) != null,
            canWrite,
            caps,
            view: {
                ghostNotes: showGhosts,
                showMidiLayer: timelineSnap.showMidiNotesInParamEditor,
            },
            role: (snapshot?.role ?? "midi_take") as "midi_take" | "pitch_reference",
            clipboardCount: noteClipboard.length,
            noteCount: displayNotes.length,
            shortcuts: shortcutLabels,
            midiSnapEnabled: snapEnabled,
            midiGrid: grid,
            t,
        };
    }, [
        canWrite,
        caps,
        clip,
        displayNotes.length,
        grid,
        noteClipboard.length,
        selectedNotes,
        shortcutLabels,
        showGhosts,
        snapEnabled,
        snapshot?.role,
        t,
        timelineSnap.showMidiNotesInParamEditor,
    ]);

    const menuEntries: MidiMenuEntry[] = React.useMemo(() => {
        if (!menu) return [];
        return buildMidiMenu({
            ...menuInput,
            surface: menu.surface,
            pointer: { sec: menu.sec, pitch: menu.pitch },
        });
    }, [menu, menuInput]);

    // ── 传输 ────────────────────────────────────────────────────────
    const locateClipStart = React.useCallback(() => {
        if (!clip) return;
        dispatch(setPlayheadSec(clip.startSec));
        void dispatch(seekPlayhead(clip.startSec));
        viewportRef.current.scrollToSec(0);
    }, [clip, dispatch]);

    const seekClipEdge = React.useCallback(
        (edge: "start" | "end") => {
            if (!clip) return;
            const target = edge === "start" ? clip.startSec : clip.startSec + clip.lengthSec;
            dispatch(setPlayheadSec(target));
            void dispatch(seekPlayhead(target));
            if (edge === "start") viewportRef.current.scrollToSec(0);
        },
        [clip, dispatch],
    );

    // ── 标尺 ────────────────────────────────────────────────────────
    /*
     * 标尺 seek：**必须做源域 → 工程域映射**。
     *
     * 标尺的 x 轴是 take 的源域秒（reverse/loop 下源→工程不是线性映射），而播放头
     * 活在工程域。映射不出来（源位置在窗口之前）时不动播放头 —— 那里没有
     * “对应的工程时刻”，猜一个比不动更糟。
     *
     * 吸附读的是 **MIDI 自己的** snapEnabled / gridSec（与工具条一致）。
     */
    const onRulerSeek = React.useCallback(
        (sec: number, rawEvent?: { shiftKey?: boolean }) => {
            if (!Number.isFinite(sec)) return;
            const noSnap = Boolean(rawEvent?.shiftKey);
            const target = snapEnabled && !noSnap ? Math.round(sec / gridSec) * gridSec : sec;
            const project = clip ? sourceToProject(clip, target) : target;
            if (project == null || !Number.isFinite(project)) return;
            dispatch(setPlayheadSec(project));
            void dispatch(seekPlayhead(project));
        },
        [clip, dispatch, gridSec, snapEnabled],
    );

    // ── 派生 ────────────────────────────────────────────────────────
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
        [clip],
    );
    const readPlayheadSourceSec = React.useCallback(
        () => (clip ? projectToSource(clip, playheadSecRef.current) : null),
        [clip],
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
        midiSettings,
        patchMidiSettings,
        colors,
        isDark,
        fontFamily,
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
        patchPreview,
        toggleChannelFilter,
        // 传输
        isPlaying,
        locateClipStart,
        // lane / 视图
        lane,
        laneVisible,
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
        onRulerSeek,
        seekClipEdge,
        // 菜单
        menu,
        setMenu,
        menuEntries,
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
        // 自动滚屏（全局视图行为，见上方 selector 的说明）
        autoScrollEnabled,
        autoScrollMode,
        toggleAutoScroll,
        setAutoScrollMode: applyAutoScrollMode,
        // 命令（对话框提交用）
        commitNextNotes,
        commitOps,
        applyPreview,
        changeRole,
        copyMidiToClipboard,
        zoomToFit,
        zoomToSelection,
        setVelocityFixed,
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
