/**
 * MIDI 音符编辑器的面板模型。
 *
 * # 它负责什么
 *
 * 快照读写（CAS 提交）、选区、工具、lane、视图开关、手势接线、命令派发、
 * 菜单构建、对话框状态。**不负责**任何像素：绘制由 `MidiEditorNotesCanvas`
 * 从 ref 读，投影由 `midiViewport` 算。
 *
 * # 三条硬约束
 *
 * 1. **一次手势 = 一次 IPC**。手势期间只改 `draftRef`（内存），松手才提交。
 *    旧实现每个小改动发一次 `edit_midi_take`，撤销栈被灌满；而且它用渲染闭包里的
 *    旧 hash 当 `expectedHash`，连续两次手势第二次必然 CAS 失败 —— 用户看到
 *    "刚画的东西闪一下又回来"。
 * 2. **手势期间不触发 React 重渲染**。draft、框选矩形、吸附线、读数全部走 ref，
 *    画布通过订阅同步重绘。React 状态只在"选区 / 工具 / 快照 / 缩放"变化时更新。
 * 3. **命令只有一个入口**。菜单项、快捷键（`hifi:midiEditOp`）、工具条溢出
 *    全部落到 `runCommand`；没有第二份实现。
 *
 * # 为什么指针移动走 window 监听而不是 React 的 onPointerMove
 *
 * 拖动途中把指针移出面板再松手是**常见动作**（尤其是从窄面板拖到时间轴上参考）。
 * React 的 `onPointerMove` 只在元素内触发，离开就断；`startPointerGesture`
 * 在 window 上装监听，并在 pointercancel / 失焦时给出取消语义（回滚而不是提交）。
 */

import React from "react";

import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import {
    fetchTimeline,
    seekPlayhead,
    setGrid,
    setPlayheadSec,
    setTimelineSnapSettings,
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
import { waveformMipmapStore } from "../../../utils/waveformMipmapStore";
import { paramsApi } from "../../../services/api/params";
import { coreApi } from "../../../services/api/core";
import {
    canImportMidiAsClip,
    canReadHostMidi,
    canWriteHostMidi,
    isPluginMode,
} from "../../../services/hostCapabilities";
import { useAppTheme } from "../../../theme/AppThemeProvider";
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
    toBackendNote,
    type MidiEditOp,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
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
import type { TimeFormatContext } from "../timeline/timeFormat";
import { useMidiEditorViewport } from "./useMidiEditorViewport";
import { resolveMidiEditorColors } from "./midiEditorColors";
import {
    addErasedIndex,
    buildOpsForNextNotes,
    indicesToSelection,
    minNoteLengthSec,
    noteId,
    normalizeMarquee,
    planDrawNote,
    planDrawResize,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
    primaryIndexOf,
    selectionToIndices,
    type MidiEditorTool,
    type MidiLaneKind,
} from "./midiEditorState";
import {
    buildMidiMenu,
    isMidiEditCommand,
    MIDI_COMMAND_ACTION_IDS,
    type MidiEditCommand,
    type MidiMenuCaps,
    type MidiMenuEntry,
    type MidiMenuShortcuts,
} from "./midiMenuModel";
import { edgeBandForInput, hitNote, hitNotesInRect, hitVelocityBar } from "./midiHitTest";
import { midiCursorFor, type MidiCursor } from "./midiCursor";
import { buildTempoMapFromTake, sourceToProject, takeBeatsPerBar } from "./midiTimeMapping";
import type { MidiWheelBindings } from "./midiWheel";
import { maxScrollTopPx, pitchAtY, xToSec } from "./midiViewport";

/** 时间轴刷新节流：一次手势的提交只需要刷一次时间轴。 */
const TIMELINE_REFRESH_INTERVAL_MS = 250;

/** 方向键在**没有选区**时的视图滚动步长（CSS px）。 */
const MIDI_ARROW_SCROLL_PX = 40;

/** 边缘自动滚屏的满带速度（CSS px / 秒）。与参数编辑器的 420 / 720 同一量级。 */
const MIDI_EDGE_SCROLL_X_PX_PER_SEC = 1080;
const MIDI_EDGE_SCROLL_Y_PX_PER_SEC = 720;

/**
 * 竖直边缘滚屏轴（像素域）。
 *
 * 【为什么不用 createHorizontalEdgeScrollAxis】那一支的语义是"时间轴横向"，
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
 * 当前"活跃"的 MIDI 编辑器根节点。
 *
 * 【为什么需要】面板可以开多个实例（同时看两个片段的音符是真实需求），而
 * `hifi:midiEditOp` 是 window 级事件 —— 不认领的话所有实例会同时执行同一个命令。
 * 认领判据是"最后一次指针按下落在哪个实例里"，与 `focusSurface` 的 activeSurface
 * 同一条思路。
 */
let activeMidiEditorRoot: HTMLElement | null = null;

/** 声明某个实例为活跃实例（面板在 pointerdown 捕获阶段调用）。 */
export function setActiveMidiEditorRoot(root: HTMLElement | null): void {
    activeMidiEditorRoot = root;
}

/** 该实例是否应当处理 window 级的 MIDI 命令。 */
export function isActiveMidiEditorRoot(root: HTMLElement | null): boolean {
    if (root === null) return false;
    if (activeMidiEditorRoot === null) return true;
    if (!activeMidiEditorRoot.isConnected) return true;
    return activeMidiEditorRoot === root;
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
    | "velocity";

interface GestureState {
    readonly kind: GestureKind;
    readonly pointerId: number;
    readonly startX: number;
    readonly startY: number;
    readonly base: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly primaryIndex: number;
    readonly originSelection: ReadonlySet<string>;
    /** draw 用：新建的音符在 draft 末尾的下标。 */
    readonly drawIndex: number;
    /** erase 用：已删除的下标集合。 */
    readonly erased: Set<number>;
    /** 力度 lane 用：lane 顶边在客户端坐标中的位置（其余手势为 0）。 */
    readonly laneTop: number;
    /** 力度 lane 用：lane 的可绘制高度（其余手势为 0）。 */
    readonly laneHeight: number;
}

export interface MidiEditorModelArgs {
    readonly clipId: string;
    readonly takeId: string;
    readonly rootRef: React.RefObject<HTMLDivElement | null>;
}

export interface MidiEditorDialogs {
    readonly newClip: boolean;
    readonly quantize: boolean;
    readonly transpose: boolean;
    readonly legato: boolean;
    readonly preview: boolean;
    readonly info: boolean;
    readonly inspector: boolean;
    readonly velocityFixed: boolean;
}

const EMPTY_DIALOGS: MidiEditorDialogs = {
    newClip: false,
    quantize: false,
    transpose: false,
    legato: false,
    preview: false,
    info: false,
    inspector: false,
    velocityFixed: false,
};

export function useMidiEditorModel(args: MidiEditorModelArgs) {
    const { clipId, takeId, rootRef } = args;
    const dispatch = useAppDispatch();
    const { t, tVars } = useI18n();
    const { mode: themeMode } = useAppTheme();
    const isDark = themeMode === "dark";

    const clips = useAppSelector((state) => state.session.clips);
    const playheadSec = useAppSelector((state) => state.session.playheadSec);
    const bpm = useAppSelector((state) => state.session.bpm);
    const beatsPerBar = useAppSelector((state) => state.session.project.beatsPerBar);
    const grid = useAppSelector((state) => state.session.grid);
    const snapEnabled = useAppSelector((state) => state.session.snapEnabled);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryTimeUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryTimeUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const rulerLabelSpacingPx = useAppSelector((state) => state.session.rulerLabelSpacingPx);
    const tempoMap = useAppSelector((state) => state.session.tempoMap);
    const autoScrollEnabled = useAppSelector((state) => state.session.autoScrollEnabled);
    const autoScrollMode = useAppSelector((state) => state.session.autoScrollMode);
    const isPlaying = useAppSelector((state) => state.session.runtime.isPlaying);
    const keybindings = useAppSelector(selectMergedKeybindings);

    /*
     * 滚轮语义的四个修饰键绑定（与时间轴/参数编辑器同一套 ActionId）。
     *
     * 只有这一处读取，卷帘与标尺共用同一份 —— 写死 Ctrl/Alt/Shift 会让
     * "用户改了键位但只有时间轴生效"这种缺陷无法被察觉。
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
    const wheelBindings = React.useMemo<MidiWheelBindings>(
        () => ({
            horizontalZoom: kbWheelHorizontalZoom,
            verticalZoom: kbWheelVerticalZoom,
            scrollHorizontal: kbWheelScrollHorizontal,
            scrollVertical: kbWheelScrollVertical,
        }),
        [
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
        () => clips.find((entry) => entry.id === clipId) ?? null,
        [clipId, clips],
    );
    const isMidiClip = clip != null && resolveClipContentKind(clip) !== "audio";

    // ── 状态 ────────────────────────────────────────────────────────
    const [snapshot, setSnapshot] = React.useState<MidiTakeSnapshot | null>(null);
    const [notes, setNotes] = React.useState<MidiNote[]>([]);
    const [selection, setSelection] = React.useState<ReadonlySet<string>>(() => new Set());
    const [tool, setTool] = React.useState<MidiEditorTool>("select");
    const [lane, setLane] = React.useState<MidiLaneKind>("velocity");
    const [expressionKind, setExpressionKind] = React.useState<"pitch_bend" | "cc">("pitch_bend");
    const [expressionController, setExpressionController] = React.useState(1);
    const [expressionChannel, setExpressionChannel] = React.useState<number | null>(null);
    /**
     * 试听设置的**乐观草稿**。
     *
     * 【为什么需要】试听开关与通道掩码的写入是异步的（一次 IPC + 一次快照回读）。
     * 连续点击两个通道时，第二次点击读到的还是**上一份快照**里的掩码 ——
     * 于是第二次的补集覆盖掉第一次的结果，用户看到"点了没反应"。
     * 草稿在提交时立即生效、快照到达时清空，因此每一次点击都基于"上一次点击的意图"。
     */
    const [previewDraft, setPreviewDraft] = React.useState<MidiPreviewSettings | null>(null);
    const [showGhosts, setShowGhosts] = React.useState(false);
    const [ghostNotes, setGhostNotes] = React.useState<MidiNote[]>([]);
    const [loading, setLoading] = React.useState(false);
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState("");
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
    const [waveform, setWaveform] = React.useState<{
        min: Float32Array;
        max: Float32Array;
        dataStartSec: number;
        dataDurationSec: number;
    } | null>(null);

    // ── refs（手势期间的可变状态）────────────────────────────────────
    const snapshotRef = React.useRef<MidiTakeSnapshot | null>(null);
    const notesRef = React.useRef<MidiNote[]>([]);
    const selectionRef = React.useRef<ReadonlySet<string>>(new Set());
    const draftRef = React.useRef<MidiNote[] | null>(null);
    const marqueeRef = React.useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(
        null,
    );
    const snapGuideRef = React.useRef<number | null>(null);
    const gestureRef = React.useRef<GestureState | null>(null);
    const gestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);
    const readoutRef = React.useRef<HTMLDivElement | null>(null);
    const lastTimelineRefreshRef = React.useRef(0);
    const noticeTimerRef = React.useRef<number | null>(null);
    const paintListenersRef = React.useRef(new Set<() => void>());
    const menuPointerRef = React.useRef<{ sec: number; pitch: number }>({ sec: 0, pitch: 60 });

    React.useEffect(() => {
        notesRef.current = notes;
    }, [notes]);
    React.useEffect(() => {
        selectionRef.current = selection;
    }, [selection]);
    React.useEffect(() => {
        snapshotRef.current = snapshot;
    }, [snapshot]);

    const lengthSec = Math.max(0.1, snapshot?.data.lengthSec ?? 4);

    /*
     * 编辑器的**音乐时间**来自 take 自己，而不是工程。
     *
     * 【为什么】140 BPM 的 MIDI 导入到 120 BPM 的工程里，音符的源域秒是按 140 BPM
     * 记的。网格若按工程 BPM 画，每一拍都会偏移 —— 音符落在小节线之间，量化
     * 也"对不齐"。片段在时间轴上按 playbackRate 拉伸，那是工程侧的事；
     * 编辑器内部只认 take 自己的速度与拍号（见 midiTimeMapping 的头注）。
     *
     * take 不携带速度信息时（手画的空白片段、旧数据）回落到工程值 —— 那是
     * "这份 take 没有自己的音乐时间"的正确表达，而不是一个猜出来的默认值。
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

    const gridSec = React.useMemo(() => gridSecFor(editorBpm, grid), [editorBpm, grid]);
    const minLengthSec = React.useMemo(() => minNoteLengthSec(gridSec), [gridSec]);

    const viewportApi = useMidiEditorViewport({
        lengthSec,
        primaryUnit: primaryTimeUnit,
        secondaryUnit: secondaryTimeUnit,
        bpm: editorBpm,
        beatsPerBar: editorBeatsPerBar,
        grid,
        minLabelSpacingPx: rulerLabelSpacingPx,
        minGridSpacingPx: timelineSnap.gridMinSpacingPx,
        swingPercent: timelineSnap.swingEnabled ? timelineSnap.swingPercent : 0,
        tempoMap: editorTempoMap,
        wheelBindings,
    });
    const { readViewport, reportCanvasSize, subscribe } = viewportApi;

    /**
     * 视口 API 的**最新值**（命令式访问用）。
     *
     * 【为什么不能把 `viewportApi` 放进 effect 的依赖】`useMidiEditorViewport` 每次
     * 渲染都返回一个新的对象字面量（成员都是稳定的 `useCallback`，但**袋子本身**
     * 每次都是新的）。把它写进依赖等于"每次渲染都变"：`loadSnapshot` 与"跟随播放头"
     * 两个 effect 会因此每渲染后重跑一次，各自 setState，再渲染 —— 浏览器里报
     * `Maximum update depth exceeded`，面板尺寸停在 1×1。
     *
     * 依赖只写**值**（clipId / takeId / playheadSec…），需要命令式调用时读这个 ref。
     */
    const viewportRef = React.useRef(viewportApi);
    viewportRef.current = viewportApi;

    const colors = React.useMemo(() => resolveMidiEditorColors(isDark), [isDark]);
    /** 标尺的时间格式上下文（与时间轴/参数编辑器同一份形状）。 */
    const timeContext = React.useMemo<TimeFormatContext>(
        () => ({
            bpm: editorBpm,
            beatsPerBar: editorBeatsPerBar,
            grid,
            tempoMap: editorTempoMap,
        }),
        [editorBpm, editorBeatsPerBar, editorTempoMap, grid],
    );

    const repaint = React.useCallback(() => {
        for (const listener of paintListenersRef.current) listener();
    }, []);
    const subscribePaint = React.useCallback((listener: () => void) => {
        paintListenersRef.current.add(listener);
        return () => {
            paintListenersRef.current.delete(listener);
        };
    }, []);

    // 视口变化（滚动 / 缩放）也要重绘画布。
    React.useEffect(() => subscribe(repaint), [repaint, subscribe]);

    // ── 能力位 ──────────────────────────────────────────────────────
    const canWrite = !isPluginMode() || canWriteHostMidi();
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
     * 应用一份快照，并按**身份键**恢复选区。
     *
     * 【为什么是 id 而不是下标】`normalizeMidiTakeSnapshot` 会按
     * (起点, 音高, 通道) 重新排序。用下标表达"刚插入的那几枚"在插入位置不是
     * 表尾时就会指错音符；用身份键则天然跟着音符走。
     */
    const applySnapshot = React.useCallback(
        (next: MidiTakeSnapshot, keepIds?: ReadonlySet<string> | null) => {
            snapshotRef.current = next;
            setSnapshot(next);
            notesRef.current = next.data.notes;
            setNotes(next.data.notes);
            draftRef.current = null;
            // 快照到达 = 服务端已确认，草稿使命结束（此后的读值一律以快照为准）。
            setPreviewDraft(null);
            const present = new Set(next.data.notes.map((note) => noteId(note)));
            const kept = new Set<string>();
            if (keepIds) {
                for (const id of keepIds) if (present.has(id)) kept.add(id);
            }
            selectionRef.current = kept;
            setSelection(kept);
        },
        [],
    );

    const loadSnapshot = React.useCallback(async () => {
        if (!clipId || !isMidiClip) {
            snapshotRef.current = null;
            setSnapshot(null);
            notesRef.current = [];
            setNotes([]);
            const empty = new Set<string>();
            selectionRef.current = empty;
            setSelection(empty);
            return;
        }
        setLoading(true);
        setError("");
        try {
            const result = await paramsApi.getMidiTake(clipId, takeId || null);
            if (!result.ok || !result.snapshot) {
                setError(String(result.error ?? "midi_take_unavailable"));
                setSnapshot(null);
                return;
            }
            const normalized = normalizeMidiTakeSnapshot(result.snapshot);
            applySnapshot(normalized);
            // 初始视图：让音符的中位音高落在视口中心（没有音符时落 C4）。
            const pitches = normalized.data.notes.map((note) => Math.round(note.note));
            const center =
                pitches.length === 0
                    ? 60
                    : [...pitches].sort((a, b) => a - b)[Math.floor(pitches.length / 2)]!;
            viewportRef.current.centerOnPitch(center);
        } catch (cause) {
            setError(String(cause));
        } finally {
            setLoading(false);
        }
    }, [applySnapshot, clipId, isMidiClip, takeId]);

    React.useEffect(() => {
        void loadSnapshot();
    }, [loadSnapshot, clip?.midiTakeContentHash]);

    const showNotice = React.useCallback((text: string) => {
        setNotice(text);
        if (noticeTimerRef.current != null) window.clearTimeout(noticeTimerRef.current);
        noticeTimerRef.current = window.setTimeout(() => setNotice(""), 2400);
    }, []);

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

    /** 提交一次编辑（CAS）。一次手势只调用一次。 */
    const commitOps = React.useCallback(
        async (ops: MidiEditOp[], keepIds?: ReadonlySet<string> | null) => {
            const current = snapshotRef.current;
            if (!current || ops.length === 0) return false;
            setBusy(true);
            setError("");
            try {
                const result = await paramsApi.editMidiTake(current.clipId, takeId || null, {
                    expectedHash: current.contentHash,
                    ops,
                });
                if (result && result.ok === false) {
                    setError(t("midi_conflict_reloaded"));
                    await loadSnapshot();
                    return false;
                }
                if (result?.data) {
                    applySnapshot(
                        normalizeMidiTakeSnapshot({
                            ...current,
                            data: result.data,
                            contentHash: result.contentHash ?? current.contentHash,
                        }),
                        keepIds ?? null,
                    );
                } else {
                    await loadSnapshot();
                }
                refreshTimeline();
                if (isPluginMode()) {
                    // 插件写回宿主之后后端会再同步一次，稍后补读一次快照。
                    window.setTimeout(() => void loadSnapshot(), 120);
                }
                return true;
            } catch (cause) {
                setError(String(cause));
                await loadSnapshot();
                return false;
            } finally {
                setBusy(false);
            }
        },
        [applySnapshot, loadSnapshot, refreshTimeline, t, takeId],
    );

    // ── 选区 ────────────────────────────────────────────────────────
    const selectedIndices = React.useCallback(
        () => selectionToIndices(notesRef.current, selectionRef.current),
        [],
    );

    const applySelectionIndices = React.useCallback((indices: readonly number[]) => {
        const next = indicesToSelection(notesRef.current, indices);
        selectionRef.current = next;
        setSelection(next);
    }, []);

    const selectedNotes = React.useMemo(
        () =>
            selectionToIndices(notes, selection)
                .map((index) => notes[index]!)
                .filter(Boolean),
        [notes, selection],
    );

    // ── 鬼影 ────────────────────────────────────────────────────────
    const ghostTakeIds = React.useMemo(
        () =>
            (clip?.takes ?? [])
                .map((entry) => entry.id)
                .filter((id) => id !== takeId)
                .join(","),
        [clip?.takes, takeId],
    );

    React.useEffect(() => {
        if (!showGhosts || !clipId || ghostTakeIds === "") {
            setGhostNotes([]);
            return;
        }
        let cancelled = false;
        void (async () => {
            const collected: MidiNote[] = [];
            for (const id of ghostTakeIds.split(",")) {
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
    }, [clipId, ghostTakeIds, showGhosts]);

    // ── 参考波形 ────────────────────────────────────────────────────
    React.useEffect(() => {
        const path = clip?.sourcePath?.trim();
        const sampleRate = clip?.sourceSampleRate ?? 0;
        if (!path || sampleRate <= 0 || !isMidiClip) {
            setWaveform(null);
            return;
        }
        let cancelled = false;
        const recompute = () => {
            if (cancelled) return;
            const view = readViewport();
            const level = waveformMipmapStore.selectLevel(sampleRate / Math.max(1, view.pxPerSec));
            const startSec = Math.max(0, view.scrollLeftPx / view.pxPerSec);
            const durationSec = Math.max(0.001, view.viewportWidthPx / Math.max(1, view.pxPerSec));
            const slice = waveformMipmapStore.getBestSliceView(
                path,
                level,
                startSec,
                durationSec,
                clip?.channelMode,
                clip?.sourceChannels,
            );
            setWaveform(
                slice
                    ? {
                          min: slice.min,
                          max: slice.max,
                          dataStartSec: slice.dataStartSec,
                          dataDurationSec: slice.dataDurationSec,
                      }
                    : null,
            );
        };
        recompute();
        void waveformMipmapStore.batchPreload([path]).then(() => recompute());
        const unsubscribe = waveformMipmapStore.addListener((changed, status) => {
            if (changed === path && status === "done") recompute();
        });
        return () => {
            cancelled = true;
            unsubscribe();
        };
    }, [
        clip?.channelMode,
        clip?.sourceChannels,
        clip?.sourcePath,
        clip?.sourceSampleRate,
        isMidiClip,
        readViewport,
    ]);

    // ── 编辑命令 ────────────────────────────────────────────────────
    const pasteAnchorSec = React.useCallback(() => {
        if (clip) {
            const source = projectToSource(clip, playheadSec);
            if (source != null) return Math.max(0, source);
        }
        const view = readViewport();
        return Math.max(0, view.scrollLeftPx / view.pxPerSec);
    }, [clip, playheadSec, readViewport]);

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
            await commitOps(ops, new Set(inserted.map((note) => noteId(note))));
        },
        [commitOps],
    );

    const deleteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, selectedIndices]);

    const copySelected = React.useCallback(() => {
        const clipboard = copyNotesRelative(notesRef.current, selectedIndices());
        if (clipboard.length === 0) return;
        setNoteClipboard(clipboard);
        showNotice(t("midi_copied"));
    }, [selectedIndices, showNotice, t]);

    const cutSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        copySelected();
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, copySelected, selectedIndices]);

    const duplicateSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const picked = indices
            .map((index) => notesRef.current[index])
            .filter((note): note is MidiNote => note != null);
        if (picked.length === 0) return;
        const span =
            Math.max(...picked.map((note) => note.endSec)) -
            Math.min(...picked.map((note) => note.startSec));
        await insertNotesAt(
            duplicateNotes(notesRef.current, indices, span > 1e-6 ? span : gridSec),
        );
    }, [gridSec, insertNotesAt, selectedIndices]);

    /** 用"改完之后的整份表"提交，并把选区保持在改后的那些音符上。 */
    const commitNextNotes = React.useCallback(
        async (next: readonly MidiNote[], indices: readonly number[]) => {
            const ops = buildOpsForNextNotes(notesRef.current, next);
            if (ops.length === 0) return;
            const keep = new Set<string>();
            for (const index of indices) {
                const note = next[index];
                if (note) keep.add(noteId(note));
            }
            await commitOps(ops, keep);
        },
        [commitOps],
    );

    const nudgeSelected = React.useCallback(
        async (deltaSec: number, deltaPitch: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = nudgeNotes(notesRef.current, indices, deltaSec, deltaPitch);
            if (!next) {
                setError(t("midi_transpose_out_of_range"));
                return;
            }
            await commitNextNotes(next, indices);
        },
        [commitNextNotes, selectedIndices, t],
    );

    const changeVelocity = React.useCallback(
        async (delta: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = notesRef.current.map((note, index) =>
                indices.includes(index)
                    ? {
                          ...note,
                          velocity: Math.max(0, Math.min(127, Math.round(note.velocity + delta))),
                      }
                    : note,
            );
            await commitNextNotes(next, indices);
        },
        [commitNextNotes, selectedIndices],
    );

    const setVelocityFixed = React.useCallback(
        async (value: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = planVelocity({
                base: notesRef.current,
                indices,
                primaryIndex: indices[0]!,
                value,
                relative: false,
            });
            await commitNextNotes(next, indices);
        },
        [commitNextNotes, selectedIndices],
    );

    const toggleMuteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const base = notesRef.current;
        const allMuted = indices.every((index) => base[index]?.muted === true);
        const next = base.map((note, index) =>
            indices.includes(index) ? { ...note, muted: !allMuted } : note,
        );
        await commitNextNotes(next, indices);
    }, [commitNextNotes, selectedIndices]);

    const splitAtPlayhead = React.useCallback(async () => {
        const indices = selectedIndices();
        const current = snapshotRef.current;
        if (indices.length === 0 || !clip || !current) return;
        const at = projectToSource(clip, playheadSec);
        if (at == null) {
            setError(t("midi_split_playhead_outside"));
            return;
        }
        const { updates, inserts } = splitNotesAt(notesRef.current, indices, at);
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
        const keep = new Set<string>();
        for (const entry of updates) keep.add(noteId(entry.note));
        for (const note of inserts) keep.add(noteId(note));
        await commitOps(ops, keep);
    }, [clip, commitOps, playheadSec, selectedIndices, t]);

    const joinSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length < 2) return;
        const merged = joinNotes(notesRef.current, indices);
        if (!merged) {
            setError(t("midi_join_need_same_pitch"));
            return;
        }
        await commitOps(
            [{ type: "replace_notes", notes: merged.notes.map(toBackendNote) }],
            new Set([noteId(merged.notes[merged.selection[0]!]!)]),
        );
    }, [commitOps, selectedIndices, t]);

    const changeRole = React.useCallback(
        async (role: "midi_take" | "pitch_reference") => {
            if (!clip) return;
            await paramsApi.setMidiTakeRole(clip.id, takeId || null, role);
            await dispatch(fetchTimeline());
            await loadSnapshot();
        },
        [clip, dispatch, loadSnapshot, takeId],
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
            await loadSnapshot();
        },
        [clip, dispatch, loadSnapshot, takeId],
    );

    /** 当前生效的试听设置：草稿（刚点下的意图）优先，否则取快照。 */
    const preview: MidiPreviewSettings | null = previewDraft ?? snapshot?.data.preview ?? null;

    /**
     * 只改试听设置的某几项。
     *
     * 读的是**草稿或快照**里的最新值，而不是渲染闭包里的旧对象 —— 连续点击两个
     * 通道时，第二次必须看到第一次的结果（见 `previewDraft` 的说明）。
     */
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
            setError(String(result.error ?? "midi_copy_failed"));
            return;
        }
        showNotice(t("midi_copied"));
    }, [clip, showNotice, t, takeId]);

    const exportMidi = React.useCallback(async () => {
        if (!clip) return;
        const picked = await coreApi.pickMidiOutputPath();
        if (!picked.ok || picked.canceled || !picked.path) return;
        const result = await paramsApi.exportMidiTake(clip.id, picked.path);
        if (result && result.ok === false) setError(t("midi_export_failed"));
    }, [clip, t]);

    const openHostEditor = React.useCallback(async () => {
        if (!clip) return;
        const result = await paramsApi.openHostMidiEditor(clip.id);
        if (result && result.ok === false) setError(String(result.error ?? ""));
    }, [clip]);

    const zoomToFit = React.useCallback(() => {
        viewportRef.current.zoomToRange(0, lengthSec);
        const pitches = notesRef.current.map((note) => note.note);
        if (pitches.length > 0) {
            viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
        }
    }, [lengthSec]);

    /*
     * 缩放至选区：**时间与音高一起缩**。
     *
     * 旧实现只缩时间轴，于是"缩放至选区"之后音高范围仍是原来那几十个半音 ——
     * 用户以为这个命令坏了（选区明明只有三个音，画面却还是整片音域）。
     */
    const zoomToSelection = React.useCallback(() => {
        const indices = selectedIndices();
        const base = notesRef.current;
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
    }, [selectedIndices]);

    /** 命令入口（菜单 / 快捷键 / 工具条溢出共用）。 */
    const runCommand = React.useCallback(
        (command: MidiEditCommand, payload?: string | number) => {
            switch (command) {
                case "toolSelect":
                    setTool("select");
                    return;
                case "toolDraw":
                    setTool("draw");
                    return;
                case "toolErase":
                    setTool("erase");
                    return;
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
                    applySelectionIndices(notesRef.current.map((_, index) => index));
                    return;
                case "deselect":
                    applySelectionIndices([]);
                    return;
                case "quantize":
                    setDialogs((previous) => ({ ...previous, quantize: true }));
                    return;
                case "transpose":
                    setDialogs((previous) => ({ ...previous, transpose: true }));
                    return;
                case "legato":
                    setDialogs((previous) => ({ ...previous, legato: true }));
                    return;
                case "split":
                    void splitAtPlayhead();
                    return;
                case "join":
                    void joinSelected();
                    return;
                /*
                 * 方向键：**有选区 = 微移音符，无选区 = 滚动视图**。
                 *
                 * 【为什么滚动必须在这里做】全局的 window keydown 捕获先命中
                 * midiEditor.nudge* 并 stopPropagation，滚动容器的 onKeyDown 永远收不到
                 * 方向键。旧实现在 scroller 上写了一份箭头滚动，那是彻底的死代码 ——
                 * 用户"没有选区时按 →"什么都不会发生。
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
                    setShowGhosts((previous) => !previous);
                    return;
                case "toggleMidiLayer":
                    dispatch(
                        setTimelineSnapSettings({
                            showMidiNotesInParamEditor: !timelineSnap.showMidiNotesInParamEditor,
                        }),
                    );
                    return;
                case "setGrid":
                    if (typeof payload === "string") dispatch(setGrid(payload as GridSize));
                    return;
                case "setLane":
                    if (payload === "none" || payload === "velocity" || payload === "expression") {
                        setLane(payload);
                    }
                    return;
                case "setChannel": {
                    const channel = typeof payload === "number" ? payload : Number(payload);
                    if (!Number.isInteger(channel)) return;
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const next = notesRef.current.map((note, index) =>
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
                        .then(() => loadSnapshot());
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
                    const created = planDrawNote({
                        startSec: menuPointerRef.current.sec,
                        pitch: menuPointerRef.current.pitch,
                        gridSec,
                        velocity: 100,
                        channel: 0,
                        snapEnabled,
                    });
                    void insertNotesAt([created]);
                    return;
                }
                default:
                    return;
            }
        },
        [
            applySelectionIndices,
            changeRole,
            changeVelocity,
            clip,
            commitNextNotes,
            copyMidiToClipboard,
            copySelected,
            cutSelected,
            deleteSelected,
            dispatch,
            duplicateSelected,
            exportMidi,
            gridSec,
            insertNotesAt,
            joinSelected,
            loadSnapshot,
            nudgeSelected,
            openHostEditor,
            pasteAnchorSec,
            selectedIndices,
            snapEnabled,
            splitAtPlayhead,
            takeId,
            timelineSnap.showMidiNotesInParamEditor,
            toggleMuteSelected,
            zoomToFit,
            zoomToSelection,
            noteClipboard,
        ],
    );

    // ── 读数气泡（命令式：拖动期间不触发 React 重渲染）──────────────
    const updateReadout = React.useCallback((text: string | null, x?: number, y?: number) => {
        const node = readoutRef.current;
        if (!node) return;
        if (text == null) {
            node.style.display = "none";
            return;
        }
        node.style.display = "block";
        node.textContent = text;
        node.style.transform = `translate(${Math.round(x ?? 0) + 16}px, ${Math.round(y ?? 0) + 16}px)`;
    }, []);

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
     *
     * 它也不受 preview.enabled 控制 —— 那个开关管的是"工程里能不能听到这条 MIDI"，
     * 而试听是"我点了一下这个音，它是什么声音"。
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
    /*
     * 光标命令式写入 style.cursor，不走 setState：指针每移动一像素都要判定一次，
     * 走 React 等于给整块面板加一条 60Hz 的重渲染通路。值相同时直接返回，
     * 因此这里也不会反复触碰 DOM。
     */
    const cursorRef = React.useRef<MidiCursor | null>(null);
    const applyCursor = React.useCallback((next: MidiCursor, canvas: HTMLCanvasElement | null) => {
        if (!canvas) return;
        if (cursorRef.current === next) return;
        cursorRef.current = next;
        canvas.style.cursor = next;
    }, []);
    /** 工具切换后，指针可能没有移动 —— 光标要跟着工具立刻复位。 */
    const toolDefaultCursor: MidiCursor = !canWrite
        ? "default"
        : tool === "draw"
          ? "crosshair"
          : "default";

    // ── 中键平移 ────────────────────────────────────────────────────
    const panRef = React.useRef<{
        left: number;
        top: number;
        x: number;
        y: number;
    } | null>(null);
    const panEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(null);

    // ── 边缘自动滚屏 ────────────────────────────────────────────────
    const edgeDriverRef = React.useRef<EdgeScrollDriver | null>(null);
    const lastPointerEventRef = React.useRef<PointerEvent | null>(null);

    // ── 手势收尾 ────────────────────────────────────────────────────
    const finishGesture = React.useCallback(
        (gesture: GestureState, reason: GestureEndReason) => {
            marqueeRef.current = null;
            snapGuideRef.current = null;
            updateReadout(null);
            // 收尾三条路径（pointerup / pointercancel / 失焦）共用这里：
            // 边缘滚屏与试听都必须在这里停，否则"松手后视图还在滑、音符还在响"。
            edgeDriverRef.current?.stop();
            edgeDriverRef.current = null;
            stopAudition();
            consumeOnceModifiers();
            const draft = draftRef.current;
            draftRef.current = null;
            repaint();
            if (reason === "cancel") return;
            if (gesture.kind === "marquee") return;
            if (!draft) return;
            if (gesture.kind === "erase") {
                const indices = [...gesture.erased].sort((a, b) => a - b);
                if (indices.length > 0)
                    void commitOps([{ type: "remove_notes", indices }], new Set());
                return;
            }
            if (gesture.kind === "draw") {
                const created = draft[gesture.drawIndex];
                if (created) void insertNotesAt([created]);
                return;
            }
            if (gesture.kind === "copy-move") {
                // 副本追加在 base 之后，取尾部即可（原音符保持不动）。
                const copies = draft.slice(gesture.base.length);
                if (copies.length > 0) void insertNotesAt(copies);
                return;
            }
            const keep = new Set<string>();
            for (const index of gesture.indices) {
                const note = draft[index];
                if (note) keep.add(noteId(note));
            }
            const ops = buildOpsForNextNotes(gesture.base, draft);
            if (ops.length > 0) void commitOps(ops, keep);
        },
        [commitOps, insertNotesAt, repaint, stopAudition, updateReadout],
    );

    /** 手势移动（window 级）。 */
    const handleGestureMove = React.useCallback(
        (event: PointerEvent) => {
            const gesture = gestureRef.current;
            if (!gesture || event.pointerId !== gesture.pointerId) return;
            // 指针键已经全部松开 ⇒ 那次 pointerup 丢了（切窗、指针被抢、元素被卸载）。
            // 不补这一条，手势会一直挂着：切回来单纯移动鼠标就继续拖。
            // 走 "up" 而不是 "cancel"：用户确实完成了这一笔，只是我们没收到事件。
            if (event.buttons === 0) {
                gestureEndRef.current?.();
                return;
            }
            const { x, y } = canvasPoint(event);
            const view = readViewport();
            const noSnap = isModifierActive(kbNoSnap, event);

            // 一旦真的开始拖（而不是点一下），试听立刻停：拖 100 个音符时持续发一个音
            // 只会变成噪声。框选与力度手势本来就不发声，无需处理。
            if (gesture.kind !== "marquee" && gesture.kind !== "velocity") stopAudition();

            /*
             * 边缘自动滚屏：把指针位置交给驱动，它按"带内比例 × 帧时长"推进视图。
             * 视图一动，onScrolled 会用**同一个**指针位置重跑本函数 —— 于是拖到边缘
             * 时音符跟着指针走，而不是停在原地。
             */
            lastPointerEventRef.current = event;
            edgeDriverRef.current?.track(event.clientX, event.clientY);

            if (gesture.kind === "velocity") {
                const y = event.clientY - gesture.laneTop;
                const usable = Math.max(1, gesture.laneHeight - 12);
                const value = Math.round(127 * Math.max(0, Math.min(1, 1 - (y - 6) / usable)));
                draftRef.current = planVelocity({
                    base: gesture.base,
                    indices: gesture.indices,
                    primaryIndex: gesture.primaryIndex,
                    value,
                    // 按住"精细调整"时按相对增量同步整组（保持力度差），
                    // 否则整组设为同值 —— 与 DAW 的多选力度编辑一致。
                    relative: isModifierActive(kbFineAdjust, event),
                });
                updateReadout(String(value), x, y);
                repaint();
                return;
            }

            if (gesture.kind === "marquee") {
                marqueeRef.current = { x0: gesture.startX, y0: gesture.startY, x1: x, y1: y };
                const rect = normalizeMarquee(gesture.startX, gesture.startY, x, y);
                const hits = hitNotesInRect({ notes: gesture.base, v: view, rect });
                const merged = new Set<number>(
                    gesture.originSelection.size > 0
                        ? selectionToIndices(gesture.base, gesture.originSelection)
                        : [],
                );
                for (const index of hits) merged.add(index);
                applySelectionIndices([...merged]);
                repaint();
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
                draftRef.current = gesture.base.filter((_, index) => !gesture.erased.has(index));
                repaint();
                return;
            }

            if (gesture.kind === "draw") {
                const draft = draftRef.current;
                const created = draft?.[gesture.drawIndex];
                if (!draft || !created) return;
                const next = planDrawResize(
                    created,
                    xToSec(view, x),
                    gridSec,
                    snapEnabled && !noSnap,
                );
                const copy = [...draft];
                copy[gesture.drawIndex] = next;
                draftRef.current = copy;
                snapGuideRef.current = next.endSec;
                updateReadout(`${next.endSec.toFixed(3)}s`, x, y);
                repaint();
                return;
            }

            const dxPx = x - gesture.startX;
            const dyPx = y - gesture.startY;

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
                updateReadout(
                    `${plan.deltaPitch >= 0 ? "+" : ""}${plan.deltaPitch} st · ${plan.deltaSec.toFixed(3)}s`,
                    x,
                    y,
                );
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
                updateReadout(
                    `${plan.deltaPitch >= 0 ? "+" : ""}${plan.deltaPitch} st · ${plan.deltaSec.toFixed(3)}s`,
                    x,
                    y,
                );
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
            updateReadout(`${plan.deltaSec >= 0 ? "+" : ""}${plan.deltaSec.toFixed(3)}s`, x, y);
            repaint();
        },
        [
            applySelectionIndices,
            canvasPoint,
            gridSec,
            kbFineAdjust,
            kbNoSnap,
            readViewport,
            repaint,
            snapEnabled,
            stopAudition,
            updateReadout,
        ],
    );

    /** 开始一次手势（window 级 move / up / cancel）。 */
    const beginGesture = React.useCallback(
        (state: GestureState, captureTarget: Element | null) => {
            gestureRef.current = state;
            // 窗口失焦收尾的注销句柄。它必须在 onEnd 里先注销 —— 三条收尾路径
            // （pointerup / pointercancel / 失焦）共用同一个 handle.end，而
            // handle.end 自身幂等，因此注销顺序不影响结果。
            let unregisterAbort: (() => void) | null = null;
            const handle = startPointerGesture({
                pointerId: state.pointerId,
                captureTarget,
                onMove: (event) => handleGestureMove(event),
                onEnd: (reason) => {
                    unregisterAbort?.();
                    unregisterAbort = null;
                    const current = gestureRef.current;
                    gestureRef.current = null;
                    gestureEndRef.current = null;
                    if (current) finishGesture(current, reason);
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
             * 速度常量按"每秒多少 CSS px"给，与帧率无关。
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
                    // 视图动了：用**同一个**指针位置重算草稿，音符因此跟着指针走。
                    const last = lastPointerEventRef.current;
                    if (last) handleGestureMove(last);
                },
            });
            // 【为什么必须接这一层】拖拽途中 Alt+Tab 切走（或最小化）并在窗口外松手时，
            // WebView2 不会把 pointerup / pointercancel 派回本窗口 —— 收尾永不执行，
            // 草稿、吸附提示线与读数全部冻在画面上，切回来单纯移动鼠标还会继续拖。
            // 走 "cancel" 而不是 "up"：这是一次没走完的手势，不能提交。
            unregisterAbort = registerDragAbort(() => handle.end("cancel"));
        },
        [finishGesture, handleGestureMove],
    );

    // ── 画布指针 ────────────────────────────────────────────────────
    const onCanvasPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current) return;
            /*
             * 中键拖动 = 平移视图（不改任何音符）。
             *
             * 【为什么必须有】128 行音高 + 长片段，没有中键平移就只能去够那两条
             * 8px 的滚动条。参数编辑器早已支持它，卷帘缺这一条是纯粹的不一致。
             */
            if (event.button === 1) {
                event.preventDefault();
                if (gestureRef.current || panRef.current) return;
                const target = event.currentTarget;
                const native = event.nativeEvent;
                const view = readViewport();
                panRef.current = {
                    left: view.scrollLeftPx,
                    top: view.scrollTopPx,
                    x: native.clientX,
                    y: native.clientY,
                };
                applyCursor("grabbing", target);
                let unregisterAbort: (() => void) | null = null;
                const handle = startPointerGesture({
                    pointerId: native.pointerId,
                    captureTarget: target,
                    onMove: (moveEvent) => {
                        const pan = panRef.current;
                        if (!pan) return;
                        viewportRef.current.scrollToPx(
                            pan.left - (moveEvent.clientX - pan.x),
                            pan.top - (moveEvent.clientY - pan.y),
                        );
                    },
                    onEnd: () => {
                        unregisterAbort?.();
                        unregisterAbort = null;
                        panRef.current = null;
                        panEndRef.current = null;
                        applyCursor(tool === "draw" ? "crosshair" : "default", target);
                    },
                    extra: [{ type: "contextmenu", listener: (e) => e.preventDefault() }],
                });
                panEndRef.current = handle.end;
                unregisterAbort = registerDragAbort(() => handle.end("cancel"));
                return;
            }
            if (event.button !== 0) return;
            // 一次只允许一个手势。第二根手指（掌压）、笔尖切换、以及"上一笔的
            // pointerup 丢了"都会走到这里；若直接覆盖 `gestureRef` / `gestureEndRef`，
            // 旧 handle 的收尾与它的失焦注销就永久悬空 —— 而悬空的注销会在下一次
            // 窗口失焦时把**当时**那一笔取消掉。宁可丢掉这一次按下。
            if (gestureRef.current) return;
            const native = event.nativeEvent;
            const { x, y } = canvasPoint(native);
            const view = readViewport();
            const sec = xToSec(view, x);
            const pitch = pitchAtY(view, y);
            const base = draftRef.current ?? notesRef.current;
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(native.pointerType === "touch"),
            });
            const multi = isModifierActive(kbMultiSelect, native);
            const range = isModifierActive(kbRangeSelect, native);
            const copyDrag = isModifierActive(kbCopyDrag, native);

            if (tool === "erase") {
                if (!hit) return;
                const erased = new Set<number>();
                addErasedIndex(erased, hit.index);
                draftRef.current = base.filter((_, index) => !erased.has(index));
                beginGesture(
                    {
                        kind: "erase",
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        base,
                        indices: [hit.index],
                        primaryIndex: hit.index,
                        originSelection: selectionRef.current,
                        drawIndex: -1,
                        erased,
                        laneTop: 0,
                        laneHeight: 0,
                    },
                    event.currentTarget,
                );
                repaint();
                return;
            }

            if (tool === "draw" && !hit) {
                const created = planDrawNote({
                    startSec: sec,
                    pitch,
                    gridSec,
                    velocity: 100,
                    channel: 0,
                    snapEnabled,
                });
                const draft = [...base, created];
                draftRef.current = draft;
                beginGesture(
                    {
                        kind: "draw",
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        base,
                        indices: [draft.length - 1],
                        primaryIndex: draft.length - 1,
                        originSelection: selectionRef.current,
                        drawIndex: draft.length - 1,
                        erased: new Set(),
                        laneTop: 0,
                        laneHeight: 0,
                    },
                    event.currentTarget,
                );
                repaint();
                return;
            }

            if (hit) {
                let indices = selectionToIndices(base, selectionRef.current);
                if (multi) {
                    indices = indices.includes(hit.index)
                        ? indices.filter((index) => index !== hit.index)
                        : [...indices, hit.index];
                } else if (!indices.includes(hit.index)) {
                    indices = [hit.index];
                }
                applySelectionIndices(indices);
                if (indices.length === 0) return;
                // 点音符短促试听：用户第一件想知道的事是"这枚音符是什么音"。
                const auditioned = base[hit.index];
                if (auditioned) startAudition(auditioned.note, auditioned.velocity);
                const kind: GestureKind = copyDrag
                    ? "copy-move"
                    : hit.edge === "left"
                      ? "resize-left"
                      : hit.edge === "right"
                        ? "resize-right"
                        : "move";
                draftRef.current = base;
                beginGesture(
                    {
                        kind,
                        pointerId: native.pointerId,
                        startX: x,
                        startY: y,
                        base,
                        indices,
                        primaryIndex: primaryIndexOf(base, indices),
                        originSelection: selectionRef.current,
                        drawIndex: -1,
                        erased: new Set(),
                        laneTop: 0,
                        laneHeight: 0,
                    },
                    event.currentTarget,
                );
                return;
            }

            const originSelection = range ? selectionRef.current : new Set<string>();
            applySelectionIndices(selectionToIndices(base, originSelection));
            marqueeRef.current = { x0: x, y0: y, x1: x, y1: y };
            beginGesture(
                {
                    kind: "marquee",
                    pointerId: native.pointerId,
                    startX: x,
                    startY: y,
                    base,
                    indices: [],
                    primaryIndex: -1,
                    originSelection,
                    drawIndex: -1,
                    erased: new Set(),
                    laneTop: 0,
                    laneHeight: 0,
                },
                event.currentTarget,
            );
            repaint();
        },
        [
            applyCursor,
            applySelectionIndices,
            beginGesture,
            canvasPoint,
            gridSec,
            kbCopyDrag,
            kbMultiSelect,
            kbRangeSelect,
            readViewport,
            repaint,
            snapEnabled,
            startAudition,
            tool,
        ],
    );

    /**
     * 悬停：只改光标，不做别的。
     *
     * 【为什么命中测试放在这里而不是画布里】命中需要 draft（拖动中的草稿），
     * 而 draft 是模型的 ref。画布只负责画，光标由模型算 —— 两者共用同一份几何。
     */
    const onCanvasPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current || panRef.current) {
                applyCursor("grabbing", event.currentTarget);
                return;
            }
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = draftRef.current ?? notesRef.current;
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
            });
            applyCursor(
                midiCursorFor({
                    tool,
                    hit,
                    dragging: false,
                    overVelocityBar: false,
                    canWrite,
                }),
                event.currentTarget,
            );
        },
        [applyCursor, canWrite, canvasPoint, readViewport, tool],
    );

    /** 指针离开画布：光标回到工具默认值（不留在 move / ew-resize 上）。 */
    const onCanvasPointerLeave = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current || panRef.current) return;
            applyCursor(toolDefaultCursor, event.currentTarget);
        },
        [applyCursor, toolDefaultCursor],
    );

    /** 双击：音符 → 音符属性；空白 → 在网格步长上新建。 */
    const onCanvasDoubleClick = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current) return;
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = notesRef.current;
            const hit = hitNote({ notes: base, v: view, xPx: x, yPx: y, edgeBandPx: 5 });
            if (hit) {
                applySelectionIndices([hit.index]);
                setDialogs((previous) => ({ ...previous, inspector: true }));
                return;
            }
            if (tool === "erase" || !canWrite) return;
            const created = planDrawNote({
                startSec: xToSec(view, x),
                pitch: pitchAtY(view, y),
                gridSec,
                velocity: 100,
                channel: 0,
                snapEnabled,
            });
            void insertNotesAt([created]);
        },
        [
            applySelectionIndices,
            canWrite,
            canvasPoint,
            gridSec,
            insertNotesAt,
            readViewport,
            snapEnabled,
            tool,
        ],
    );

    const onCanvasContextMenu = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            event.preventDefault();
            const native = event.nativeEvent;
            const { x, y } = canvasPoint(native);
            const view = readViewport();
            const base = notesRef.current;
            const hit = hitNote({ notes: base, v: view, xPx: x, yPx: y, edgeBandPx: 5 });
            if (hit) {
                const target = base[hit.index]!;
                if (!selectionRef.current.has(noteId(target))) {
                    applySelectionIndices([hit.index]);
                }
            }
            menuPointerRef.current = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
            setMenu({
                x: native.clientX,
                y: native.clientY,
                surface: hit ? "note" : "empty",
                sec: menuPointerRef.current.sec,
                pitch: menuPointerRef.current.pitch,
            });
        },
        [applySelectionIndices, canvasPoint, readViewport],
    );

    // ── 力度 lane ───────────────────────────────────────────────────
    const onVelocityPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (!snapshotRef.current || event.button !== 0) return;
            // 与画布同一条判据：卷帘与力度 lane 共用同一个手势槽。
            if (gestureRef.current) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const x = event.clientX - rect.left;
            const view = readViewport();
            const base = notesRef.current;
            const index = hitVelocityBar({ notes: base, v: view, xPx: x, tolerancePx: 6 });
            if (index == null) return;
            let indices = selectionToIndices(base, selectionRef.current);
            if (!indices.includes(index)) {
                indices = [index];
                applySelectionIndices(indices);
            }
            draftRef.current = base;
            beginGesture(
                {
                    kind: "velocity",
                    pointerId: event.nativeEvent.pointerId,
                    startX: x,
                    startY: event.clientY - rect.top,
                    base,
                    indices,
                    primaryIndex: index,
                    originSelection: selectionRef.current,
                    drawIndex: -1,
                    erased: new Set(),
                    laneTop: rect.top,
                    laneHeight: rect.height,
                },
                event.currentTarget,
            );
        },
        [applySelectionIndices, beginGesture, readViewport],
    );

    /** 力度行悬停：柱子上是 ns-resize，空白是默认箭头。 */
    const onVelocityPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) {
                applyCursor("grabbing", event.currentTarget);
                return;
            }
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const index = hitVelocityBar({
                notes: notesRef.current,
                v: view,
                xPx: event.clientX - rect.left,
                tolerancePx: 6,
            });
            applyCursor(index == null ? "default" : "ns-resize", event.currentTarget);
        },
        [applyCursor, readViewport],
    );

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
     * 自动滚屏：直接消费全局的 `autoScrollEnabled / autoScrollMode`。
     *
     * 【为什么不再有本地的"跟随播放头"】全局已经有一整套自动滚屏（工具栏按钮 +
     * 滚动式/翻页式 + 落盘 + 快捷键）。MIDI 编辑器再造一个同名的本地开关，语义却是
     * "越界才滚"，于是同一个词在两个地方指两件事 —— 用户在时间轴上打开"自动滚屏"，
     * MIDI 编辑器却不动，只能怀疑是不是坏了。
     *
     * 滚动的几何走 `resolveAutoScrollTarget`（与时间轴/参数编辑器同一个入口），
     * 因此两种模式的手感天然一致。
     */
    React.useEffect(() => {
        if (!autoScrollEnabled || !isPlaying || !clip) return;
        const source = projectToSource(clip, playheadSec);
        if (source == null) return;
        viewportRef.current.autoScrollTo(source, autoScrollMode);
    }, [autoScrollEnabled, autoScrollMode, clip, isPlaying, playheadSec]);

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
            playheadInClip: clip != null && projectToSource(clip, playheadSec) != null,
            grid,
            canWrite,
            caps,
            view: {
                ghostNotes: showGhosts,
                showMidiLayer: timelineSnap.showMidiNotesInParamEditor,
                lane,
            },
            previewEnabled: preview?.enabled ?? false,
            role: (snapshot?.role ?? "midi_take") as "midi_take" | "pitch_reference",
            clipboardCount: noteClipboard.length,
            shortcuts: shortcutLabels,
            t,
        };
    }, [
        canWrite,
        caps,
        clip,
        grid,
        lane,
        noteClipboard.length,
        playheadSec,
        preview?.enabled,
        selectedNotes,
        shortcutLabels,
        showGhosts,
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
    /**
     * 跳到片段开头。
     *
     * 【为什么面板需要它】空格走的是全局 `playback.toggle`，而播放头可能停在片段
     * 之外 —— 那时"按了播放"听到的是工程里别处的静音，用户会以为面板不能播放。
     * 一个"定位到片段开头"的按钮把这件事变成一次点击，同时把卷帘滚回源 0。
     */
    const locateClipStart = React.useCallback(() => {
        if (!clip) return;
        dispatch(setPlayheadSec(clip.startSec));
        void dispatch(seekPlayhead(clip.startSec));
        viewportRef.current.scrollToSec(0);
    }, [clip, dispatch]);

    /**
     * 播放头到片段起点 / 终点（Home / End）。
     *
     * 【为什么用工程域而不是源域】Home/End 是"播放头跳到哪儿"，播放头活在工程域；
     * 片段的起止点正是它在时间轴上的两端。
     */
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
     * 标尺的 x 轴是 take 的源域秒（reverse/loop 下源→工程不是线性映射，
     * 画在工程域会让同一枚音符出现在多个 x），而播放头活在工程域。
     * 旧实现把量到的源秒直接当工程秒写进去：片段起点不在 0 时整体错位，
     * 反向片段更是跳到相反的一端。映射不出来（源位置在窗口之前）时不动播放头 ——
     * 那里没有"对应的工程时刻"，猜一个比不动更糟。
     */
    const onRulerSeek = React.useCallback(
        (sec: number) => {
            if (!Number.isFinite(sec)) return;
            const project = clip ? sourceToProject(clip, sec) : sec;
            if (project == null || !Number.isFinite(project)) return;
            dispatch(setPlayheadSec(project));
            void dispatch(seekPlayhead(project));
        },
        [clip, dispatch],
    );

    // ── 派生 ────────────────────────────────────────────────────────
    const consumeWindow = React.useMemo(() => (clip ? clipSourceWindow(clip) : null), [clip]);
    const playheadSourceSec = React.useMemo(
        () => (clip ? projectToSource(clip, playheadSec) : null),
        [clip, playheadSec],
    );
    const expressionEvents: readonly MidiExpressionEvent[] = snapshot?.data.expression ?? [];

    return {
        // 数据
        clip,
        isMidiClip,
        takeId,
        snapshot,
        notes,
        selection,
        selectedNotes,
        noteCount: notes.length,
        selectedCount: selectedNotes.length,
        expressionEvents,
        ghostNotes,
        waveform,
        lengthSec,
        gridSec,
        minLengthSec,
        grid,
        snapEnabled,
        colors,
        isDark,
        timeContext,
        editorBpm,
        editorBeatsPerBar,
        editorTempoMap,
        consumeWindow,
        playheadSourceSec,
        // 能力
        canWrite,
        caps,
        // 状态
        loading,
        busy,
        error,
        notice,
        setError,
        // 试听（草稿优先，见 previewDraft）
        preview,
        patchPreview,
        // 传输
        isPlaying,
        locateClipStart,
        // 工具 / lane / 视图
        tool,
        setTool,
        lane,
        setLane,
        expressionKind,
        setExpressionKind,
        expressionController,
        setExpressionController,
        expressionChannel,
        setExpressionChannel,
        showGhosts,
        setShowGhosts,
        // 视口
        viewportApi,
        reportCanvasSize,
        subscribePaint,
        readViewport,
        // refs
        draftRef,
        marqueeRef,
        snapGuideRef,
        readoutRef,
        rootRef,
        // 交互
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onVelocityPointerDown,
        onVelocityPointerMove,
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
