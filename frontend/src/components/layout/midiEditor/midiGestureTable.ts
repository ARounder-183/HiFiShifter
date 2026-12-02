/**
 * 卷帘手势的**唯一一张表**：每种手势"移动时做什么、松手时做什么"。
 *
 * # 为什么是表
 *
 * 旧实现是 900 多行 hook 里的一条 `if (gesture.kind === …)` 长链 —— 移动一条、
 * 收尾一条，两处各自 10 个分支。读的人要同时记住两张分支表才知道"拖到一半按 Esc
 * 会怎样"，而加一种手势要改两个地方、漏一个也不会有任何报错。
 *
 * 现在**种类是联合的判别式、表是穷尽的映射**（`satisfies` 对键做检查）：
 * 新增一种手势，联合里加一支，表里不加就编译失败。
 *
 * # 上下文
 *
 * 手势期间不能碰 React：表里的函数只写 ref（草稿、框选、吸附线）、只调稳定句柄
 * （提交、读数、试听）。这些句柄一次性打包成 `MidiGestureContext` —— 与旧实现
 * 的 30 个参数是同一批东西，但按需取用。
 */
import type React from "react";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { midiToLabel } from "../pianoRoll/utils";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiSelectionAnchor } from "./midiSelection";
import {
    anchorFromPoint,
    applyRangeSelection,
    shouldCollapseSelectionOnDrag,
} from "./midiSelection";
import type { MidiCursor } from "./midiCursor";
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
import { planMidiGestureRelease } from "./midiGesturePlanner";
import type {
    MidiContentPoint,
    MidiGesture,
    MidiGestureBase,
    MidiGestureOf,
} from "./midiGestureState";
import { xToSec, type MidiViewport } from "./midiViewport";

/**
 * 手势层需要的全部句柄。
 *
 * 字段与 `useMidiEditorGestures` 的入参一致 —— 那边只额外持有 `gestureRef` /
 * `gestureEndRef`（"同一时刻一个手势"的守卫，表本身不需要知道）。
 */
export interface MidiGestureContext {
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
    readonly readViewport: () => MidiViewport;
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
    readonly commitMarqueeSelection: (
        gesture: MidiGestureBase,
        indices: ReadonlySet<number>,
    ) => void;
    readonly updateMarqueePreview: (gesture: MidiGestureBase, current: MidiContentPoint) => void;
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
    /** 拖拽开始时切换光标（右键拖动 = 框选，光标要变成十字）。 */
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /**
     * 手势收尾时把光标复位。
     *
     * 【为什么带参数】复位要作用在**捕获指针的那块画布**上。旧实现传 null，
     * 而 `applyCursor` 对 null 直接返回 —— 平移结束后光标停在 grabbing（D-03）。
     */
    readonly resetCursor: (gesture: MidiGestureBase) => void;
}

/** 一条手势的三个入口。 */
export interface MidiGestureHandler<G extends MidiGesture = MidiGesture> {
    /**
     * 越过 4px 阈值时的**一次性**副作用（光标、多选收拢）。
     *
     * 【为什么在表里】"右键拖动时显示十字""拖动多选时收成主音符"都是**这一种
     * 手势**的语义。写在状态机里就又是一条 `if (gesture.kind === …)`：加一种
     * 手势要改两个地方，漏一个不会有任何报错。
     *
     * 不写 = 这一种手势拖起来什么都不用额外做。
     */
    readonly onDragStart?: (gesture: G, ctx: MidiGestureContext) => void;
    readonly onMove: (
        gesture: G,
        ctx: MidiGestureContext,
        point: MidiContentPoint,
        event: globalThis.PointerEvent,
    ) => void;
    readonly onRelease: (
        gesture: G,
        ctx: MidiGestureContext,
        event: globalThis.PointerEvent | null,
    ) => void;
}

/** 这一次移动是否"免吸附"（按下时按住 Alt 的那一路永不吸附，与绘制同一条）。 */
function noSnapFor(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): boolean {
    return gesture.downMods.altKeyDown ? false : isModifierActive(ctx.kbNoSnap, event);
}

/** 移动读数：音名 + 音程（与绘制读数同一套模板键）。 */
function showNoteMoveReadout(
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
    note: MidiNote | undefined,
    deltaPitch: number,
): void {
    if (!note) return;
    const label = midiToLabel(Math.round(note.note));
    ctx.readout.showPointer(event, [
        deltaPitch === 0
            ? label
            : ctx.tVars("midi_note_move_delta", {
                  pitch: label,
                  delta: (deltaPitch > 0 ? "+" : "") + String(deltaPitch),
              }),
    ]);
}

/**
 * 收尾：把草稿变成一次提交（移动 / 拉伸 / 力度共用）。
 *
 * 【先立 pending，再清 draft】`beginCommit` 是同步的：它把 pending 写进 ref 并立刻
 * `repaint()`。随后清 draft 再重绘，画布读到的就是 `pending.after` —— 用户看到
 * 音符**停在新位置**，而不是先回到原位。
 */
function commitDraft(
    ctx: MidiGestureContext,
    gesture: MidiGestureBase,
    indices: readonly number[],
): void {
    const draft = ctx.draftRef.current;
    if (!draft) {
        ctx.repaint();
        return;
    }
    const keep = new Set<MidiNoteHandle>();
    for (const index of indices) {
        const handle = handleAt(draft, index);
        if (handle) keep.add(handle);
    }
    const ops = buildOpsForNextNotes(gesture.base, draft);
    const token = ops.length > 0 ? ctx.beginCommit(ops, keep) : null;
    ctx.draftRef.current = null;
    ctx.repaint();
    if (token) void ctx.flushCommit(token);
}

/**
 * 单击（没有越过阈值）的收尾：范围选择或定位播放头。
 *
 * 【空白单击只移动播放光标，绝不创建音符】单击与拖拽的差别不是"做不做"，而是
 * "拖出来了没有"。
 *
 * 【为什么范围选择在这里才发生】范围修饰键在点击上是"扩展选区"、在拖拽上是"免吸附"。
 * 若按下就做范围选择，用户按住它想拖音符时会先把选区改掉。范围选择也不 seek：
 * 用户在做选择，不是在做定位。
 */
function releaseAsClick(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
    ctx.draftRef.current = null;
    if (gesture.downMods.rangeSelectActive && ctx.snapshotRef.current) {
        const anchor =
            ctx.selectionAnchorRef.current ??
            anchorFromPoint(gesture.anchorPoint.sec, gesture.anchorPoint.pitch);
        const result = applyRangeSelection({
            notes: gesture.base,
            anchor,
            targetSec: gesture.lastPoint.sec,
            targetPitch: gesture.lastPoint.pitch,
        });
        ctx.applySelection(result.selection, true);
        ctx.selectionAnchorRef.current = anchorFromPoint(
            gesture.lastPoint.sec,
            gesture.lastPoint.pitch,
        );
        ctx.repaint();
        return;
    }
    ctx.repaint();
    // 免吸附修饰键在按下时冻结（`startLatch.noSnap`），与绘制同一条。
    ctx.seekToSource(gesture.anchorPoint.sec, gesture.startLatch.noSnap);
}

/** 移动类手势（移动 / 左拉伸 / 右拉伸）的公共实现。 */
function moveLike(
    gesture: MidiGestureBase & {
        readonly indices: readonly number[];
        readonly primaryIndex: number;
    },
    ctx: MidiGestureContext,
    edge: "move" | "left" | "right",
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const dxPx = (gesture.lastPoint.sec - gesture.anchorPoint.sec) * view.pxPerSec;
    const dyPx = -(gesture.lastPoint.pitch - gesture.anchorPoint.pitch) * view.rowHeightPx;
    const noSnap = noSnapFor(gesture, ctx, event);
    const bounds = { endSec: ctx.lengthSec, minLengthSec: ctx.minLengthSec };

    if (edge === "move") {
        const plan = planMoveNotes({
            base: gesture.base,
            indices: gesture.indices,
            primaryIndex: gesture.primaryIndex,
            dxPx,
            dyPx,
            pxPerSec: view.pxPerSec,
            rowHeightPx: view.rowHeightPx,
            gridSec: ctx.gridSec,
            snapEnabled: ctx.snapEnabled && !noSnap,
            // 整组停在片段末端（已越界的那一枚不参与夹取）。
            bounds,
            snapPitch: ctx.snapPitchRef.current,
        });
        if (!plan) return;
        ctx.draftRef.current = plan.notes;
        ctx.snapGuideRef.current = {
            startSec: null,
            endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
        };
        showNoteMoveReadout(ctx, event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
        ctx.auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
        ctx.repaint();
        return;
    }

    const plan = planResizeNotes({
        base: gesture.base,
        indices: gesture.indices,
        primaryIndex: gesture.primaryIndex,
        edge,
        dxPx,
        pxPerSec: view.pxPerSec,
        gridSec: ctx.gridSec,
        snapEnabled: ctx.snapEnabled && !noSnap,
        bounds,
    });
    if (!plan) return;
    ctx.draftRef.current = plan.notes;
    const primary = plan.notes[gesture.primaryIndex];
    ctx.snapGuideRef.current = {
        startSec: edge === "left" ? (primary?.startSec ?? null) : null,
        endSec: edge === "right" ? (primary?.endSec ?? null) : null,
    };
    if (primary) {
        ctx.readout.showPointer(event, [
            ctx.readoutPosition(edge === "left" ? primary.startSec : primary.endSec),
            ctx.tVars("midi_readout_length_value", {
                label: ctx.t("midi_readout_length"),
                value: ctx.readoutDuration(primary.endSec - primary.startSec),
            }),
        ]);
    }
    ctx.repaint();
}

/** 绘制：起点锁死、终点实时。 */
function drawMove(
    gesture: MidiGestureOf<"draw">,
    ctx: MidiGestureContext,
    point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const endLatch = liveEndLatch(gesture.startLatch, isModifierActive(ctx.kbNoSnap, event));
    // 终点必须按实时 latch 重算：createNoteAt 的 endLatch 是起点那一份。
    const drawn = planDrawNote({
        anchorSec: gesture.anchorPoint.sec,
        anchorLatch: gesture.startLatch,
        endSec: point.sec,
        endLatch,
        pitch: Math.round(gesture.anchorPoint.pitch),
        gridSec: ctx.gridSec,
        lengthSec: ctx.noteLengthSec,
        velocity: ctx.midiSettings.defaultVelocity,
        channel: ctx.midiSettings.defaultChannel,
        snapPitch: ctx.snapPitchRef.current,
        // 预览即所见：拖到片段外时终点停在片段末端。
        itemEndSec: ctx.lengthSec,
    });
    ctx.draftRef.current = [...gesture.base, drawn];
    ctx.snapGuideRef.current = { startSec: drawn.startSec, endSec: drawn.endSec };
    ctx.readout.showPointer(event, [
        ctx.readoutPosition(drawn.startSec),
        ctx.tVars("midi_readout_length_value", {
            label: ctx.t("midi_readout_length"),
            value: ctx.readoutDuration(drawn.endSec - drawn.startSec),
        }),
    ]);
    ctx.repaint();
}

/** 复制拖动：副本追加在 base 之后，原音符保持不动。 */
function copyMove(
    gesture: MidiGestureOf<"copy-move">,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const dxPx = (gesture.lastPoint.sec - gesture.anchorPoint.sec) * view.pxPerSec;
    const dyPx = -(gesture.lastPoint.pitch - gesture.anchorPoint.pitch) * view.rowHeightPx;
    const plan = planMoveNotes({
        base: gesture.base,
        indices: gesture.indices,
        primaryIndex: gesture.primaryIndex,
        dxPx,
        dyPx,
        pxPerSec: view.pxPerSec,
        rowHeightPx: view.rowHeightPx,
        gridSec: ctx.gridSec,
        snapEnabled: ctx.snapEnabled && !noSnapFor(gesture, ctx, event),
        bounds: { endSec: ctx.lengthSec, minLengthSec: ctx.minLengthSec },
        // 音阶吸附：开启时整组落到音级上，和弦不变形（见 planMoveNotes）。
        snapPitch: ctx.snapPitchRef.current,
    });
    if (!plan) return;
    const copies: MidiNote[] = [];
    for (const index of gesture.indices) copies.push(plan.notes[index]!);
    ctx.draftRef.current = [...gesture.base, ...copies];
    ctx.snapGuideRef.current = {
        startSec: null,
        endSec: plan.notes[gesture.primaryIndex]?.startSec ?? null,
    };
    showNoteMoveReadout(ctx, event, plan.notes[gesture.primaryIndex], plan.deltaPitch);
    // 拖动试听：只有主音符的**音高真的变了**才发一个短音（去重 + 节流）。
    ctx.auditionDragNote(plan.notes[gesture.primaryIndex] ?? null);
    ctx.repaint();
}

/** 擦除：扫过哪一枚删哪一枚（手势期间只改草稿）。 */
function eraseMove(
    gesture: MidiGestureOf<"erase">,
    ctx: MidiGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const hit = hitNote({
        notes: gesture.base,
        v: view,
        xPx: gesture.lastX,
        yPx: gesture.lastY,
        edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
    });
    if (!hit) return;
    if (!addErasedIndex(gesture.erased, hit.index)) return;
    ctx.draftRef.current = gesture.base.filter((_note, index) => !gesture.erased.has(index));
    ctx.repaint();
}

/** 力度：整组设为同一个值（按住精细调整时按相对增量）。 */
function velocityMove(
    gesture: MidiGestureOf<"velocity">,
    ctx: MidiGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const value = velocityValueAtY(event.clientY - gesture.laneTop, gesture.laneHeight);
    ctx.draftRef.current = planVelocity({
        base: gesture.base,
        indices: gesture.indices,
        primaryIndex: gesture.primaryIndex,
        value,
        // 按住"精细调整"时按相对增量同步整组（保持力度差），否则整组设为同值。
        relative: isModifierActive(ctx.kbFineAdjust, event),
    });
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_value", { lane: ctx.t("midi_velocity_lane"), value }),
    ]);
    ctx.repaint();
}

/** 力度斜坡：按下点到当前位置画一条线性斜坡。 */
function velocityRampMove(
    gesture: MidiGestureOf<"velocity-ramp">,
    ctx: MidiGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const fromValue = velocityValueAtY(gesture.startY, gesture.laneHeight);
    const toValue = velocityValueAtY(event.clientY - gesture.laneTop, gesture.laneHeight);
    ctx.draftRef.current = planVelocityRamp({
        notes: gesture.base,
        indices: gesture.indices,
        fromSec: xToSec(view, gesture.startX),
        toSec: xToSec(view, gesture.lastX),
        fromValue,
        toValue,
    });
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_ramp_values", {
            label: ctx.t("midi_velocity_ramp"),
            from: fromValue,
            to: toValue,
        }),
    ]);
    ctx.repaint();
}

/** 力度涂抹：扫过的柱子刷成当前高度。 */
function velocityPaintMove(
    gesture: MidiGestureOf<"velocity-paint">,
    ctx: MidiGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const value = velocityValueAtY(event.clientY - gesture.laneTop, gesture.laneHeight);
    const bar = hitVelocityBar({
        notes: gesture.base,
        v: view,
        xPx: gesture.lastX,
        tolerancePx: 1,
    });
    if (bar) {
        const current = ctx.draftRef.current ?? gesture.base;
        const next = current.map((note, index) =>
            bar.indices.includes(index) ? { ...note, velocity: value } : note,
        );
        ctx.draftRef.current = next;
        // 触摸到的柱都记进 indices：收尾时选区保持在"被刷过的那几枚"上。
        const touched = new Set([...gesture.indices, ...bar.indices]);
        gesture.indices = [...touched];
    }
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_value", { lane: ctx.t("midi_velocity_lane"), value }),
    ]);
    ctx.repaint();
}

/** 平移：用**绝对**位置写入（相对累加会在指针回到原点时回不到原点）。 */
function panMove(gesture: MidiGestureOf<"pan">, ctx: MidiGestureContext): void {
    ctx.viewportRef.current.scrollToPx(
        gesture.panLeft - (gesture.lastX - gesture.startX),
        gesture.panTop - (gesture.lastY - gesture.startY),
    );
}

/** 框选（含右键拖动）：手势期间**不碰 React**，只更新预览 ref 并请求一帧。 */
function marqueeMove(
    gesture: MidiGestureBase,
    ctx: MidiGestureContext,
    point: MidiContentPoint,
): void {
    ctx.updateMarqueePreview(gesture, point);
}

/**
 * 拖拽开始：把多选收成主音符。
 *
 * 【为什么不是所有拖拽都收】"点到选区里再拖"的意图是移动整组，所以收成一个；
 * 而 Ctrl 复制（`copy-move`）必须保留多选 —— 用户要复制的是整组，收成一个
 * 就只复制一枚。`shouldCollapseSelectionOnDrag` 里那条"故意多选"的判据
 * 是两者共用的。
 */
function collapseSelectionOnDrag(
    gesture: MidiGestureOf<"move" | "resize-left" | "resize-right">,
    ctx: MidiGestureContext,
): void {
    const anchorKey = handleAt(gesture.base, gesture.primaryIndex);
    if (
        !shouldCollapseSelectionOnDrag({
            selectionSize: gesture.indices.length,
            intentional: ctx.selectionIntentionalRef.current,
            anchorInSelection: anchorKey != null && ctx.selectionRef.current.has(anchorKey),
            copyModifier: false,
        })
    ) {
        return;
    }
    ctx.selectAgainst(gesture.base, [gesture.primaryIndex], false);
}

/**
 * 拖拽开始：右键拖动 = 框选，光标切成十字。
 *
 * 【为什么要传画布】`applyCursor` 对 null 直接返回 —— 旧实现传 null，等于
 * 什么都没做（D-03）。捕获指针的那块画布才是有光标的那一块。
 */
function beginRightDrag(gesture: MidiGestureBase, ctx: MidiGestureContext): void {
    ctx.applyCursor("crosshair", gesture.captureTarget);
}

/**
 * 每种手势的移动 / 收尾。
 *
 * 【为什么 `satisfies` 而不是类型注解】它同时检查两件事：每个 `kind` 都有一条，
 * 且每条只接受自己那一支的参数类型。少了任何一条都是编译错误。
 */
export const MIDI_GESTURE_TABLE = {
    empty: {
        onMove: () => undefined,
        onRelease: (gesture, ctx) => releaseAsClick(gesture, ctx),
    },
    draw: {
        onMove: (gesture, ctx, point, event) => drawMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            const draft = ctx.draftRef.current;
            if (!draft) {
                ctx.repaint();
                return;
            }
            // 只提交**真正拖出来的那一枚**：drawIndex < 0 说明升级没有发生
            // （只读或起点在片段外），这时绝不能从 base 里捡一枚提交。
            const created = gesture.drawIndex >= 0 ? (draft[gesture.drawIndex] ?? null) : null;
            const release = planMidiGestureRelease({
                kind: "draw",
                dragging: true,
                hasDraftNote: created != null,
            });
            ctx.draftRef.current = null;
            ctx.repaint();
            if (release !== "commit-draw" || !created) return;
            void ctx.insertNotesAt([created]);
        },
    },
    move: {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "move", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "resize-left": {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "left", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "resize-right": {
        onDragStart: (gesture, ctx) => collapseSelectionOnDrag(gesture, ctx),
        onMove: (gesture, ctx, _point, event) => moveLike(gesture, ctx, "right", event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            commitDraft(ctx, gesture, gesture.indices);
        },
    },
    "copy-move": {
        onMove: (gesture, ctx, _point, event) => copyMove(gesture, ctx, event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            // 副本追加在 base 之后，取尾部即可（原音符保持不动）。
            const draft = ctx.draftRef.current;
            const copies = draft ? draft.slice(gesture.base.length) : [];
            ctx.draftRef.current = null;
            ctx.repaint();
            if (copies.length > 0) void ctx.insertNotesAt(copies);
        },
    },
    erase: {
        onMove: (gesture, ctx, point, event) => eraseMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => {
            if (!gesture.dragging) {
                releaseAsClick(gesture, ctx);
                return;
            }
            const indices = [...gesture.erased].sort((a, b) => a - b);
            const token =
                indices.length > 0
                    ? ctx.beginCommit([{ type: "remove_notes", indices }], new Set())
                    : null;
            ctx.draftRef.current = null;
            ctx.repaint();
            if (token) void ctx.flushCommit(token);
        },
    },
    marquee: {
        onMove: (gesture, ctx, point) => marqueeMove(gesture, ctx, point),
        onRelease: (gesture, ctx) => {
            const preview = ctx.clearMarqueePreview();
            if (preview) ctx.commitMarqueeSelection(gesture, preview);
            ctx.repaint();
        },
    },
    menu: {
        onDragStart: (gesture, ctx) => beginRightDrag(gesture, ctx),
        onMove: (gesture, ctx, point) => marqueeMove(gesture, ctx, point),
        onRelease: (gesture, ctx, event) => {
            if (!gesture.dragging) {
                ctx.openMenuAt(event?.clientX ?? 0, event?.clientY ?? 0, gesture.lastPoint);
            } else {
                // 右键**拖动** = 框选：松手才提交选区（手势期间只更新预览）。
                const preview = ctx.clearMarqueePreview();
                if (preview) ctx.commitMarqueeSelection(gesture, preview);
            }
            ctx.repaint();
        },
    },
    pan: {
        onMove: (gesture, ctx) => panMove(gesture, ctx),
        onRelease: (gesture, ctx) => {
            ctx.resetCursor(gesture);
            ctx.repaint();
        },
    },
    velocity: {
        onMove: (gesture, ctx, point, event) => velocityMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitDraft(ctx, gesture, gesture.indices),
    },
    "velocity-ramp": {
        onMove: (gesture, ctx, point, event) => velocityRampMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitDraft(ctx, gesture, gesture.indices),
    },
    "velocity-paint": {
        onMove: (gesture, ctx, point, event) => velocityPaintMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitDraft(ctx, gesture, gesture.indices),
    },
} satisfies { readonly [K in MidiGesture["kind"]]: MidiGestureHandler<MidiGestureOf<K>> };
