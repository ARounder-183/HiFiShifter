/**
 * 卷帘的**手势状态机**：按下 → 移动 → 收尾。
 *
 * # 它负责什么
 *
 * 一个 `gestureRef`（同一时刻只允许一个手势）、window 级的 move / up / cancel、
 * 边缘自动滚屏、光标，以及"松手时按 `gesture.kind` 提交"的那一张表。
 *
 * # 它不负责什么
 *
 * 命中测试与手势的**构造**（哪一枚音符、按了什么修饰键）在
 * `useMidiEditorCanvasHandlers` 里：那是"画布表面"的知识，不是"手势机器"的。
 *
 * # 三层状态里它只碰 draft
 *
 * confirmed / pending 由会话层写；手势期间唯一的写入是 `draftRef`（内存草稿）。
 * 松手时先立 pending、再清草稿 —— 顺序错了用户会看到音符先闪回原位。
 *
 * # 收尾三条路径共用一份
 *
 * pointerup / pointercancel / 窗口失焦（`registerDragAbort`）都必须走到
 * `finishGesture`：边缘滚屏与试听都在那里停，否则"松手后视图还在滑、音符还在响"。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { consumeOnceModifiers } from "../../../features/keybindings/modifierState";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { midiToLabel } from "../pianoRoll/utils";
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
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCursor } from "./midiCursor";
import type { GestureState, MidiContentPoint } from "./midiGestureState";
import type { MidiSelectionAnchor } from "./midiSelection";
import {
    MIDI_GESTURE_DRAG_THRESHOLD_PX,
    planEmptyGestureUpgrade,
    planMidiGestureRelease,
} from "./midiGesturePlanner";
import { liveEndLatch, type MidiSnapGuide, type MidiSnapLatch } from "./midiSnapLatch";
import {
    addErasedIndex,
    buildOpsForNextNotes,
    planDrawNote,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
} from "./midiEditorState";
import { planVelocityRamp } from "./midiVelocityRamp";
import { velocityValueAtY } from "./midiLaneGeometry";
import { edgeBandForInput, hitNote } from "./midiHitTest";
import { hitVelocityBar } from "./midiVelocityLayout";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import {
    anchorFromPoint,
    applyRangeSelection,
    shouldCollapseSelectionOnDrag,
} from "./midiSelection";
import { maxScrollTopPx, pitchAtY, xToSec } from "./midiViewport";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiEditOp } from "../../../features/midiEditor/types";
import type { MessageKey } from "../../../i18n/messages";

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

export interface MidiEditorGesturesApi {
    /** 开始一次手势（window 级 move / up / cancel + 边缘滚屏）。 */
    beginGesture(state: GestureState, captureTarget: Element | null): void;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 没有工具模式之后，默认光标只由"能否写入"决定。 */
    readonly toolDefaultCursor: MidiCursor;
    /** 最近一次指针事件（边缘滚屏重放 / 收尾后重算悬停）。 */
    readonly lastPointerEventRef: React.RefObject<PointerEvent | null>;
}

export interface MidiEditorGesturesArgs {
    readonly canWrite: boolean;
    readonly marqueeRef: React.RefObject<{
        anchor: MidiContentPoint;
        current: MidiContentPoint;
    } | null>;
    readonly snapGuideRef: React.RefObject<MidiSnapGuide | null>;
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly snapshotRef: React.RefObject<unknown>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionAnchorRef: React.RefObject<MidiSelectionAnchor | null>;
    readonly repaint: () => void;
    readonly canvasPoint: (event: { clientX: number; clientY: number }) => { x: number; y: number };
    readonly readViewport: () => ReturnType<MidiEditorViewportApi["readViewport"]>;
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly readoutDuration: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（读数里的"标签 + 值"必须走模板键，不能拼接）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly clearHover: () => void;
    readonly showNoteHoverAt: (clientX: number, clientY: number) => void;
    readonly clearMarqueePreview: () => ReadonlySet<number> | null;
    readonly commitMarqueeSelection: (gesture: GestureState, indices: ReadonlySet<number>) => void;
    readonly updateMarqueePreview: (gesture: GestureState, current: MidiContentPoint) => void;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    readonly openMenuAt: (
        clientX: number,
        clientY: number,
        point: { sec: number; pitch: number },
    ) => void;
    readonly beginCommit: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => MidiCommitToken | null;
    readonly flushCommit: (token: MidiCommitToken, attempt?: number) => Promise<boolean>;
    readonly insertNotesAt: (notes: readonly MidiNote[]) => Promise<unknown>;
    readonly createNoteAt: (
        sec: number,
        pitch: number,
        endSec?: number,
        latch?: MidiSnapLatch,
    ) => MidiNote;
    readonly seekToSource: (sourceSec: number, noSnap: boolean) => void;
    readonly stopAudition: () => void;
    readonly auditionDrawNote: (note: MidiNote) => void;
    /** 拖动已有音符时，主音符音高变化才发一个短音（去重 + 节流在 hook 里）。 */
    readonly auditionDragNote: (note: MidiNote | null) => void;
    readonly snapPitchRef: React.RefObject<(pitch: number) => number>;
    readonly kbNoSnap: Keybinding;
    readonly kbFineAdjust: Keybinding;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
    readonly lengthSec: number;
    readonly noteLengthSec: number;
    readonly minLengthSec: number;
    readonly midiSettings: MidiEditorSettings;
    readonly showNotice: (text: string) => void;
    readonly longPressTimerRef: React.RefObject<number | null>;
    /**
     * 同一时刻只允许一个手势。
     *
     * 【为什么由调用方持有】悬停层（在它之前建立）也要回答"现在有没有手势"，
     * 而"有没有手势"就是这一个 ref。让模型持有它，两层就都读同一份事实，
     * 谁也不必为了拿到它而排在另一层之后。
     */
    readonly gestureRef: React.RefObject<GestureState | null>;
    readonly gestureEndRef: React.RefObject<((reason?: GestureEndReason) => void) | null>;
}

export function useMidiEditorGestures(args: MidiEditorGesturesArgs): MidiEditorGesturesApi {
    const {
        applySelection,
        auditionDragNote,
        auditionDrawNote,
        beginCommit,
        canWrite,
        canvasPoint,
        clearHover,
        clearMarqueePreview,
        commitMarqueeSelection,
        createNoteAt,
        draftRef,
        flushCommit,
        gestureEndRef,
        gestureRef,
        gridSec,
        insertNotesAt,
        kbFineAdjust,
        kbNoSnap,
        lengthSec,
        longPressTimerRef,
        marqueeRef,
        midiSettings,
        minLengthSec,
        noteLengthSec,
        openMenuAt,
        readout,
        readoutDuration,
        readoutPosition,
        readViewport,
        repaint,
        selectAgainst,
        selectionAnchorRef,
        selectionIntentionalRef,
        selectionRef,
        seekToSource,
        showNoteHoverAt,
        showNotice,
        snapEnabled,
        snapGuideRef,
        snapPitchRef,
        snapshotRef,
        stopAudition,
        t,
        tVars,
        updateMarqueePreview,
        viewportRef,
    } = args;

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

    // ── 边缘自动滚屏 ────────────────────────────────────────────────
    const edgeDriverRef = React.useRef<EdgeScrollDriver | null>(null);
    const lastPointerEventRef = React.useRef<PointerEvent | null>(null);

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
            // 手势结束：悬停读数重新可用（见 useMidiReadout 的优先级）。
            readout.setGestureActive(false);
            if (longPressTimerRef.current != null) {
                window.clearTimeout(longPressTimerRef.current);
                longPressTimerRef.current = null;
            }
            // 收尾三条路径（pointerup / pointercancel / 失焦）共用这里：
            // 边缘滚屏与试听都必须在这里停，否则“松手后视图还在滑、音符还在响”。
            edgeDriverRef.current?.stop();
            edgeDriverRef.current = null;
            stopAudition();
            // 拖动试听的去重状态也要清：下一次拖动要从"还没发过音"开始。
            auditionDragNote(null);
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
                    const preview = clearMarqueePreview();
                    if (preview) commitMarqueeSelection(gesture, preview);
                }
                repaint();
                return;
            }

            if (gesture.kind === "marquee") {
                const preview = clearMarqueePreview();
                if (preview) commitMarqueeSelection(gesture, preview);
                repaint();
                return;
            }

            if (
                gesture.kind === "velocity" ||
                gesture.kind === "velocity-ramp" ||
                gesture.kind === "velocity-paint"
            ) {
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
                 * 没有越过 4px = **单击**。
                 *
                 * 【空白单击只移动播放光标，绝不创建音符】这是本轮明确的行为纠正：
                 * 单击与拖拽的差别不是"做不做"，而是"拖出来了没有"。空手势在按下
                 * 时没有写 draft、没有选中、没有预览；松手就只 seek。
                 *
                 * 【为什么范围选择在这里才发生】范围修饰键在点击上是"扩展选区"、
                 * 在拖拽上是"免吸附"。若按下就做范围选择，用户按住它想拖音符时会先
                 * 把选区改掉。范围选择也不 seek：用户在做选择，不是在做定位。
                 */
                draftRef.current = null;
                if (
                    planMidiGestureRelease({
                        kind: gesture.kind === "empty" ? "empty" : "other",
                        dragging: false,
                        hasDraftNote: false,
                    }) === "seek"
                ) {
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
                    // 免吸附修饰键在按下时冻结（`startLatch.noSnap`），与绘制同一条。
                    seekToSource(gesture.anchorPoint.sec, gesture.startLatch.noSnap);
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
                // 只提交**真正拖出来的那一枚**：drawIndex < 0 说明升级没有发生
                // （只读或起点在片段外），这时绝不能从 base 里捡一枚提交。
                const created = gesture.drawIndex >= 0 ? (draft[gesture.drawIndex] ?? null) : null;
                const release = planMidiGestureRelease({
                    kind: "draw",
                    dragging: true,
                    hasDraftNote: created != null,
                });
                if (release !== "commit-draw") {
                    draftRef.current = null;
                    repaint();
                    return;
                }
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
            auditionDragNote,
            beginCommit,
            clearMarqueePreview,
            commitMarqueeSelection,
            draftRef,
            flushCommit,
            longPressTimerRef,
            insertNotesAt,
            marqueeRef,
            openMenuAt,
            readout,
            repaint,
            seekToSource,
            selectionAnchorRef,
            snapGuideRef,
            snapshotRef,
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

            if (gesture.kind === "velocity-ramp") {
                const fromValue = velocityValueAtY(gesture.startY, gesture.laneHeight);
                const toValue = velocityValueAtY(
                    event.clientY - gesture.laneTop,
                    gesture.laneHeight,
                );
                draftRef.current = planVelocityRamp({
                    notes: gesture.base,
                    indices: gesture.indices,
                    fromSec: xToSec(view, gesture.startX),
                    toSec: xToSec(view, x),
                    fromValue,
                    toValue,
                });
                readout.showPointer(event, [
                    tVars("midi_velocity_ramp_values", {
                        label: t("midi_velocity_ramp"),
                        from: fromValue,
                        to: toValue,
                    }),
                ]);
                repaint();
                return;
            }

            if (gesture.kind === "velocity-paint") {
                const value = velocityValueAtY(event.clientY - gesture.laneTop, gesture.laneHeight);
                const bar = hitVelocityBar({
                    notes: gesture.base,
                    v: view,
                    xPx: x,
                    tolerancePx: 1,
                });
                if (bar) {
                    const current = draftRef.current ?? gesture.base;
                    const next = current.map((note, index) =>
                        bar.indices.includes(index) ? { ...note, velocity: value } : note,
                    );
                    draftRef.current = next;
                    // 触摸到的柱都记进 indices：收尾时选区保持在"被刷过的那几枚"上。
                    const touched = new Set([...gesture.indices, ...bar.indices]);
                    gesture.indices = [...touched];
                }
                readout.showPointer(event, [
                    tVars("midi_velocity_value", { lane: t("midi_velocity_lane"), value }),
                ]);
                repaint();
                return;
            }

            if (gesture.kind === "velocity") {
                const value = velocityValueAtY(event.clientY - gesture.laneTop, gesture.laneHeight);
                draftRef.current = planVelocity({
                    base: gesture.base,
                    indices: gesture.indices,
                    primaryIndex: gesture.primaryIndex,
                    value,
                    // 按住“精细调整”时按相对增量同步整组（保持力度差），
                    // 否则整组设为同值 —— 与 DAW 的多选力度编辑一致。
                    relative: isModifierActive(kbFineAdjust, event),
                });
                readout.showPointer(event, [
                    tVars("midi_velocity_value", { lane: t("midi_velocity_lane"), value }),
                ]);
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
                if (
                    Math.hypot(x - gesture.startX, y - gesture.startY) <
                    MIDI_GESTURE_DRAG_THRESHOLD_PX
                ) {
                    return;
                }
                gesture.dragging = true;
                /*
                 * 【空手势在这里升级成绘制】阈值之前什么都没发生（没有 draft、
                 * 没有选区、没有预览）；越过阈值才创建**唯一**的那一枚，并把
                 * drawIndex 固定下来 —— 之后每次 move 只更新它。
                 */
                if (gesture.kind === "empty") {
                    const upgrade = planEmptyGestureUpgrade({
                        canWrite,
                        anchorSec: gesture.anchorPoint.sec,
                        itemEndSec: lengthSec,
                    });
                    if (upgrade === "ignored-readonly") {
                        // 只读：手势继续存在（用于收尾），但永远不进入绘制。
                        return;
                    }
                    if (upgrade === "ignored-beyond-item") {
                        // 起点在片段之外：拖拽尝试才提示；单击定位不提示。
                        showNotice(t("midi_notice_beyond_item"));
                        return;
                    }
                    const created = createNoteAt(
                        gesture.anchorPoint.sec,
                        gesture.anchorPoint.pitch,
                        undefined,
                        gesture.startLatch,
                    );
                    const draft = [...gesture.base, created];
                    auditionDrawNote(created);
                    draftRef.current = draft;
                    gesture.kind = "draw";
                    gesture.indices = [draft.length - 1];
                    gesture.primaryIndex = draft.length - 1;
                    gesture.drawIndex = draft.length - 1;
                    selectAgainst(draft, [draft.length - 1], false);
                    repaint();
                }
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

            // 升级没有发生（只读 / 起点在片段外）：这一帧什么都不画。
            if (gesture.kind === "empty") return;

            if (gesture.kind === "draw") {
                /*
                 * 【起点锁死、终点实时】起点用按下时冻结的 `startLatch`，终点用
                 * `liveEndLatch`（只把修饰键换成此刻的值）。拖到一半按 Shift 时
                 * 起点不会跳，终点立刻自由 —— 这正是用户要的"分开判定"。
                 */
                const endLatch = liveEndLatch(
                    gesture.startLatch,
                    isModifierActive(kbNoSnap, event),
                );
                // 终点必须按实时 latch 重算：createNoteAt 的 endLatch 是起点那一份。
                const drawn = planDrawNote({
                    anchorSec: gesture.anchorPoint.sec,
                    anchorLatch: gesture.startLatch,
                    endSec: point.sec,
                    endLatch,
                    pitch: Math.round(gesture.anchorPoint.pitch),
                    gridSec,
                    lengthSec: noteLengthSec,
                    velocity: midiSettings.defaultVelocity,
                    channel: midiSettings.defaultChannel,
                    snapPitch: snapPitchRef.current,
                    // 预览即所见：拖到片段外时终点停在片段末端。
                    itemEndSec: lengthSec,
                });
                draftRef.current = [...gesture.base, drawn];
                snapGuideRef.current = { startSec: drawn.startSec, endSec: drawn.endSec };
                readout.showPointer(event, [
                    readoutPosition(drawn.startSec),
                    tVars("midi_readout_length_value", {
                        label: t("midi_readout_length"),
                        value: readoutDuration(drawn.endSec - drawn.startSec),
                    }),
                ]);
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
                    bounds: { endSec: lengthSec, minLengthSec },
                    // 音阶吸附：开启时整组落到音级上，和弦不变形（见 planMoveNotes）。
                    snapPitch: snapPitchRef.current,
                });
                if (!plan) return;
                const copies: MidiNote[] = [];
                for (const index of gesture.indices) copies.push(plan.notes[index]!);
                draftRef.current = [...gesture.base, ...copies];
                snapGuideRef.current = {
                    startSec: null,
                    endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
                };
                showNoteMoveReadout(event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
                // 拖动试听：只有主音符的**音高真的变了**才发一个短音（去重 + 节流）。
                auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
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
                    // 整组停在片段末端（已越界的那一枚不参与夹取）。
                    bounds: { endSec: lengthSec, minLengthSec },
                    snapPitch: snapPitchRef.current,
                });
                if (!plan) return;
                draftRef.current = plan.notes;
                snapGuideRef.current = {
                    startSec: null,
                    endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
                };
                showNoteMoveReadout(event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
                auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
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
                bounds: { endSec: lengthSec, minLengthSec },
            });
            if (!plan) return;
            draftRef.current = plan.notes;
            const primary = plan.notes[gesture.primaryIndex];
            snapGuideRef.current = {
                startSec: edge === "left" ? (primary?.startSec ?? null) : null,
                endSec: edge === "right" ? (primary?.endSec ?? null) : null,
            };
            if (primary) {
                readout.showPointer(event, [
                    readoutPosition(edge === "left" ? primary.startSec : primary.endSec),
                    tVars("midi_readout_length_value", {
                        label: t("midi_readout_length"),
                        value: readoutDuration(primary.endSec - primary.startSec),
                    }),
                ]);
            }
            repaint();
        },
        [
            applyCursor,
            auditionDragNote,
            auditionDrawNote,
            updateMarqueePreview,
            canWrite,
            canvasPoint,
            createNoteAt,
            gestureEndRef,
            gestureRef,
            gridSec,
            kbFineAdjust,
            kbNoSnap,
            tVars,
            lengthSec,
            midiSettings.defaultChannel,
            midiSettings.defaultVelocity,
            minLengthSec,
            noteLengthSec,
            readViewport,
            readout,
            readoutDuration,
            readoutPosition,
            repaint,
            selectAgainst,
            selectionIntentionalRef,
            selectionRef,
            showNoteMoveReadout,
            showNotice,
            snapEnabled,
            snapGuideRef,
            snapPitchRef,
            draftRef,
            stopAudition,
            t,
            viewportRef,
        ],
    );

    /** 开始一次手势（window 级 move / up / cancel）。 */
    const beginGesture = React.useCallback(
        (state: GestureState, captureTarget: Element | null) => {
            gestureRef.current = state;
            readout.setGestureActive(true);
            // 手势一开始就没有"悬停"：下标、读数、最后指针一起清。
            clearHover();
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
                    /*
                     * 手势结束后按**最后指针位置**重算一次悬停：用户松手时指针
                     * 可能正停在一枚音符上（拖完之后它就该显示悬停反馈），也可能
                     * 已经离开画布（那就必须是 -1）。取消手势不重算 —— 那是异常
                     * 收尾，不该顺手把悬停亮起来。
                     */
                    if (reason !== "cancel") {
                        const last = lastPointerEventRef.current;
                        if (last && current && current.kind !== "pan" && current.kind !== "menu") {
                            showNoteHoverAt(last.clientX, last.clientY);
                        }
                    }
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
        [
            clearHover,
            finishGesture,
            gestureEndRef,
            gestureRef,
            handleGestureMove,
            readout,
            showNoteHoverAt,
            viewportRef,
        ],
    );
    return {
        beginGesture,
        applyCursor,
        toolDefaultCursor,
        lastPointerEventRef,
    };
}
