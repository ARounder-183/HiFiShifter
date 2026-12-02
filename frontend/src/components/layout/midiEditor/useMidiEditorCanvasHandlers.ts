/**
 * 画布表面的**指针入口**：命中什么、按了什么修饰键、于是开哪一种手势。
 *
 * # 为什么与手势状态机分开
 *
 * 状态机（`useMidiEditorGestures`）回答"这一笔怎么进行、怎么收尾"；这里回答
 * "按下的一刻发生了什么"。混在一起时，改一个命中容差要读穿 700 行状态机。
 *
 * # 指针表（REAPER 出厂默认）
 *
 * | 区域 | 输入 | 动作 |
 * |---|---|---|
 * | 卷帘空白 | 左键单击 | 播放光标跳到该处（不创建音符） |
 * | 卷帘空白 | 左键拖拽 | 画音符（越过 4px 才创建） |
 * | 音符主体 | 左键 | 选中并移动（Ctrl=复制、Shift=免吸附、Alt=擦除） |
 * | 音符边缘 | 左键 | 改起点 / 终点 |
 * | 任意位置 | 右键点 | 上下文菜单 |
 * | 任意位置 | 右键拖 | 框选（Shift 追加、Ctrl 切换） |
 * | 任意位置 | 中键拖 | 平移视图 |
 * | 音符 | 双击 | 删除 |
 *
 * 没有"工具模式"。用户不需要先想"我现在在哪个模式"。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { Keybinding } from "../../../features/keybindings/types";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import type { MidiCursor } from "./midiCursor";
import type { GestureKind, GestureState, MidiContentPoint } from "./midiGestureState";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import { midiCursorFor } from "./midiCursor";
import { latchSnap } from "./midiSnapLatch";
import { addErasedIndex, primaryIndexOf } from "./midiEditorState";
import { indicesOfHandles } from "./midiNoteIdentity";
import { edgeBandForInput, hitNote } from "./midiHitTest";
import {
    anchorFromNote,
    anchorFromPoint,
    applyClickSelection,
    resolveMidiSelectionModifiers,
} from "./midiSelection";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { pitchAtY, xToSec } from "./midiViewport";

/** 触摸长按打开上下文菜单的时延。 */
const MIDI_LONG_PRESS_MENU_MS = 500;

export interface MidiEditorCanvasHandlersApi {
    readonly onCanvasPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    readonly onCanvasContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}

export interface MidiEditorCanvasHandlersArgs {
    readonly snapshotRef: React.RefObject<unknown>;
    readonly canWrite: boolean;
    readonly gestureRef: React.RefObject<GestureState | null>;
    readonly gestureEndRef: React.RefObject<((reason?: GestureEndReason) => void) | null>;
    readonly beginGesture: (state: GestureState, captureTarget: Element | null) => void;
    readonly canvasPoint: (event: { clientX: number; clientY: number }) => { x: number; y: number };
    readonly readViewport: () => ReturnType<MidiEditorViewportApi["readViewport"]>;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    readonly toolDefaultCursor: MidiCursor;
    readonly clearHover: () => void;
    readonly showNoteHoverAt: (clientX: number, clientY: number) => void;
    readonly clearHoverKeepPointer: (clientX: number, clientY: number) => void;
    readonly openMenuAt: (
        clientX: number,
        clientY: number,
        point: { sec: number; pitch: number },
    ) => void;
    readonly repaint: () => void;
    readonly baseNotes: () => readonly MidiNote[];
    readonly liveNotes: () => readonly MidiNote[];
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionAnchorRef: React.RefObject<unknown>;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    readonly commitOps: (
        ops: { type: "remove_notes"; indices: number[] }[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    readonly startAudition: (midi: number, velocity: number, channel?: number | null) => void;
    readonly longPressTimerRef: React.RefObject<number | null>;
    readonly kbMultiSelect: Keybinding;
    readonly kbRangeSelect: Keybinding;
    readonly kbCopyDrag: Keybinding;
    readonly kbNoSnap: Keybinding;
    /** 「擦除」（默认 Alt）：点击音符 / 控制器点 = 删掉它。 */
    readonly kbErase: Keybinding;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
}

export function useMidiEditorCanvasHandlers(
    args: MidiEditorCanvasHandlersArgs,
): MidiEditorCanvasHandlersApi {
    const {
        applyCursor,
        applySelection,
        baseNotes,
        beginGesture,
        canWrite,
        canvasPoint,
        clearHover,
        clearHoverKeepPointer,
        commitOps,
        draftRef,
        gestureEndRef,
        gestureRef,
        gridSec,
        kbCopyDrag,
        kbMultiSelect,
        kbNoSnap,
        kbErase,
        kbRangeSelect,
        liveNotes,
        longPressTimerRef,
        openMenuAt,
        readViewport,
        repaint,
        selectAgainst,
        selectionAnchorRef,
        selectionIntentionalRef,
        selectionRef,
        showNoteHoverAt,
        snapEnabled,
        snapshotRef,
        startAudition,
        toolDefaultCursor,
    } = args;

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
                        startLatch: latchSnap({ gridSec, snapEnabled, noSnapModifier: false }),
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
                        startLatch: latchSnap({ gridSec, snapEnabled, noSnapModifier: false }),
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

            // 「擦除」修饰键（`modifier.noteErase`，默认 Alt）旁路一切选择修饰键。
            if (isModifierActive(kbErase, native)) {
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
                        startLatch: latchSnap({ gridSec, snapEnabled, noSnapModifier: false }),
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

                /*
                 * 点音符短促试听：用户第一件想知道的事是"这枚音符是什么音"。
                 *
                 * 【为什么在 canWrite 之前】试听是**监控**，不是内容编辑（I1）。旧实现
                 * 把它放在 `if (!canWrite) return;` 之后，于是只读 take（非活动 take、
                 * 只读宿主）上点音符完全不发声 —— 用户以为音频引擎坏了。
                 */
                const auditioned = base[hit.index];
                if (auditioned) {
                    startAudition(auditioned.note, auditioned.velocity, auditioned.channel);
                }

                // 只读：选中与试听照常，但不开始手势（拖动不改内容）。
                if (!canWrite) return;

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
                    startLatch: latchSnap({
                        gridSec,
                        snapEnabled,
                        noSnapModifier: isModifierActive(kbNoSnap, native),
                    }),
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

            /*
             * 空白：左键 = **空手势**。
             *
             * 按下时只记录锚点（以及吸附判定的冻结值），**不创建任何音符**：
             * - 松手时没有越过 4px ⇒ 这是单击 ⇒ 移动播放光标；
             * - 越过 4px ⇒ 在 move 里升级为 `draw`，那一刻才创建预览。
             *
             * 只读不是"不能移动播放头"：空手势在只读 take 上同样成立，只是永远
             * 不会升级成绘制。
             */
            selectionAnchorRef.current = anchorFromPoint(point.sec, point.pitch);
            // 无修饰键的空白按下 = 开始一次全新选择（与 DAW 一致）；带多选 / 范围
            // 修饰键时保留当前选区 —— 用户辛苦选出的和弦不该被一次空白点击丢掉。
            if (!mods.multiSelectToggleActive && !mods.rangeSelectActive) {
                applySelection(new Set(), false);
            }
            const startLatch = latchSnap({
                gridSec,
                snapEnabled,
                noSnapModifier: isModifierActive(kbNoSnap, native),
            });
            beginGesture(
                {
                    kind: "empty",
                    pointerId: native.pointerId,
                    startX: x,
                    startY: y,
                    downMods: mods,
                    anchorPoint: point,
                    originSelection: selectionRef.current,
                    startLatch,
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
            repaint();
        },
        [
            applyCursor,
            applySelection,
            beginGesture,
            canWrite,
            canvasPoint,
            gestureEndRef,
            gridSec,
            kbCopyDrag,
            kbNoSnap,
            kbErase,
            snapEnabled,
            kbMultiSelect,
            kbRangeSelect,
            draftRef,
            gestureRef,
            liveNotes,
            longPressTimerRef,
            openMenuAt,
            readViewport,
            repaint,
            selectAgainst,
            selectionAnchorRef,
            selectionIntentionalRef,
            selectionRef,
            snapshotRef,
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
                    eraseModifier: isModifierActive(kbErase, event.nativeEvent),
                }),
                event.currentTarget,
            );
            if (hit) {
                showNoteHoverAt(event.clientX, event.clientY);
            } else {
                clearHoverKeepPointer(event.clientX, event.clientY);
            }
        },
        [
            applyCursor,
            canWrite,
            canvasPoint,
            clearHoverKeepPointer,
            kbErase,
            gestureRef,
            liveNotes,
            readViewport,
            showNoteHoverAt,
        ],
    );

    /** 指针离开画布：光标回到默认值（不留在 move / ew-resize 上）。 */
    const onCanvasPointerLeave = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) return;
            applyCursor(toolDefaultCursor, event.currentTarget);
            clearHover();
        },
        [applyCursor, clearHover, gestureRef, toolDefaultCursor],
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
            /*
             * 空白双击 = 两次「空手势单击」。它们各自 seek 一次，然后什么都不发生 ——
             * **不创建**。单击不创建之后，这里也不再有"刚建出来又被删掉"的冲突。
             */
        },
        [baseNotes, canWrite, canvasPoint, commitOps, readViewport, snapshotRef],
    );

    /** 右键菜单事件只吞掉浏览器菜单；真正的菜单由 pointerup 决定。 */
    const onCanvasContextMenu = React.useCallback((event: React.MouseEvent<HTMLCanvasElement>) => {
        event.preventDefault();
    }, []);

    return {
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
    };
}
