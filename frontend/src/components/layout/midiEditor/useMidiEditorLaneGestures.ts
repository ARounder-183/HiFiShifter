/**
 * 控制器行的手势层：力度柱（velocity）与控制器点（expression）。
 *
 * # 为什么与卷帘手势分开
 *
 * 两条手势共享的只有"一次只允许一个手势"这条纪律，其余全部不同：力度行的命中
 * 是"经过某个 x 的柱"，控制器行的命中是"曲线上的一个点"；力度写的是音符表，
 * 控制器写的是事件表。合在一个 hook 里，每个 `switch (gesture.kind)` 都要多一条
 * 永远不会命中的分支。
 *
 * # 为什么草稿单独一份
 *
 * 控制器的草稿（`expressionDraftRef`）是**事件表**，不是音符表。拖动期间它让
 * 曲线跟手，松手才合成一条 `set_expression`（一次手势 = 一次 undo）。
 *
 * # 时间吸附发生在产生落点的那一处
 *
 * 只吸附"画出来的那条线"会让写回的点与用户看到的线错开。`expressionLanePoint`
 * 因此是唯一的落点来源：绘制、移动、删除、右键都从它取时间与值。
 */

import React from "react";

import type {
    MidiEditOp,
    MidiExpressionEvent,
    MidiNote,
    MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import type { MessageKey } from "../../../i18n/messages";
import { toBackendExpression } from "../../../features/midiEditor/types";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { MidiCursor } from "./midiCursor";
import { hitVelocityBar } from "./midiVelocityLayout";
import { expressionLaneValueAtY, hitExpressionPoint } from "./midiExpressionLayout";
import {
    applyStroke,
    movePoint,
    removePoints,
    snapExpressionTime,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import type { ExpressionGestureState, GestureState } from "./midiGestureState";
import type { MidiLaneMenuContext, MidiLaneMenuState } from "./useMidiEditorMenu";
import type { MidiLaneMenuSurface } from "./midiLaneContextMenu";
import { latchSnap } from "./midiSnapLatch";
import { indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import { resolveMidiSelectionModifiers } from "./midiSelection";
import { xToSec, type MidiViewport } from "./midiViewport";
import type { MidiReadoutApi } from "./useMidiReadout";

export interface MidiEditorLaneGesturesApi {
    readonly onVelocityPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onVelocityPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onVelocityPointerLeave: () => void;
    readonly onVelocityContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    readonly onExpressionPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onExpressionPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onExpressionPointerLeave: () => void;
    readonly onExpressionDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    readonly onExpressionContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    /** lane 画的就是这一份（`draft ?? confirmed`）。 */
    readonly readExpressionEvents: () => readonly MidiExpressionEvent[];
}

export interface MidiEditorLaneGesturesArgs {
    readonly snapshotRef: React.RefObject<MidiTakeSnapshot | null>;
    readonly canWrite: boolean;
    /** 控制器行是否只读（宿主不返回全部 CC 时）。 */
    readonly laneReadonly: boolean;
    readonly gridSec: number;
    readonly snapEnabled: boolean;
    readonly lengthSec: number;
    readonly kbNoSnap: Keybinding;
    /** 「只改值」（默认 Ctrl / ⌘）：拖动控制器点时锁住时间。 */
    readonly kbValueOnly: Keybinding;
    /** 「擦除」（默认 Alt）：点击控制器点 = 删掉它。 */
    readonly kbErase: Keybinding;
    /** 「力度斜坡」（默认 Alt）：拖动力度柱 = 画斜坡。 */
    readonly kbVelocityRamp: Keybinding;
    readonly kbMultiSelect: Keybinding;
    readonly kbRangeSelect: Keybinding;
    readonly baseNotes: () => readonly MidiNote[];
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    /** 开始一次卷帘手势（力度手势也走同一条收尾路径）。 */
    readonly beginGesture: (state: GestureState, captureTarget: Element | null) => void;
    readonly gestureRef: React.RefObject<GestureState | null>;
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly laneMenuRef: React.RefObject<MidiLaneMenuContext | null>;
    readonly setLaneMenu: React.Dispatch<React.SetStateAction<MidiLaneMenuState | null>>;
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 请求一帧（控制器草稿跟手）。 */
    readonly requestFrame: () => void;
    readonly readViewport: () => MidiViewport;
    readonly expressionEvents: readonly MidiExpressionEvent[];
    /**
     * 控制器事件的**同步镜像**（命令层读它，不读 state）。
     *
     * 【为什么由调用方持有】命令层与手势层都要读它，而命令层在手势层之前建立 ——
     * 让模型持有这份镜像，两层就都只依赖一个 ref，不必互相等待。
     */
    readonly expressionEventsRef: React.RefObject<readonly MidiExpressionEvent[]>;
    readonly expressionKind: "pitch_bend" | "cc";
    readonly expressionController: number;
    readonly expressionChannel: number | null;
    readonly expressionEditChannel: number;
    readonly expressionSource: MidiExpressionSource;
}

export function useMidiEditorLaneGestures(
    args: MidiEditorLaneGesturesArgs,
): MidiEditorLaneGesturesApi {
    const {
        applyCursor,
        baseNotes,
        beginGesture,
        canWrite,
        commitOps,
        draftRef,
        expressionChannel,
        expressionController,
        expressionEditChannel,
        expressionEvents,
        expressionEventsRef,
        expressionKind,
        expressionSource,
        gestureRef,
        gridSec,
        kbMultiSelect,
        kbNoSnap,
        kbRangeSelect,
        kbValueOnly,
        kbErase,
        kbVelocityRamp,
        laneMenuRef,
        laneReadonly,
        lengthSec,
        readViewport,
        readout,
        readoutPosition,
        requestFrame,
        selectAgainst,
        selectionRef,
        setLaneMenu,
        snapEnabled,
        snapshotRef,
        t,
        tVars,
    } = args;

    /*
     * 控制器草稿的**三层读取**（draft → confirmed）。
     *
     * 【为什么必须有 ref】拖动期间草稿在 `expressionDraftRef` 里，面板不重渲染；
     * lane 的 paint 由内核帧驱动，读的是这个函数。只读 state 会让曲线停在抬手前的
     * 位置，直到回包。
     */
    const expressionDraftRef = React.useRef<readonly MidiExpressionEvent[] | null>(null);
    const readExpressionEvents = React.useCallback(
        (): readonly MidiExpressionEvent[] =>
            expressionDraftRef.current ?? expressionEventsRef.current,
        [expressionEventsRef],
    );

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
            if (hit == null) {
                /*
                 * 【空白处按下 = 力度涂抹】没有命中任何柱子时，此前是"什么都不做"：
                 * 用户在力度行上拖动，界面毫无反应。DAW 的语义是"这一笔划过哪些柱，
                 * 就把它们刷成指针的高度" —— 一条手势、一次 undo。
                 *
                 * 起点不选中、不改选区：涂抹是"改值"，不是"选谁"。
                 */
                if (!canWrite || laneReadonly) return;
                draftRef.current = base;
                beginGesture(
                    {
                        kind: "velocity-paint",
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
                        startLatch: latchSnap({ gridSec, snapEnabled, noSnapModifier: false }),
                        base,
                        indices: [],
                        primaryIndex: -1,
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
                return;
            }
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
            /*
             * Alt + 拖动 = 力度**渐变**（起点值 → 终点值，区间内线性插值）。
             * 与自由笔画互斥：按下时的修饰键决定这一笔走哪条路径。
             */
            beginGesture(
                {
                    kind: isModifierActive(kbVelocityRamp, event) ? "velocity-ramp" : "velocity",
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
                    startLatch: latchSnap({ gridSec, snapEnabled, noSnapModifier: false }),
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
        [
            baseNotes,
            beginGesture,
            canWrite,
            draftRef,
            gestureRef,
            gridSec,
            kbMultiSelect,
            kbRangeSelect,
            kbVelocityRamp,
            laneReadonly,
            readViewport,
            selectAgainst,
            selectionRef,
            snapEnabled,
            snapshotRef,
        ],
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
                readout.showHover(event, [
                    tVars("midi_velocity_value", {
                        lane: t("midi_velocity_lane"),
                        value: Math.round(note.velocity),
                    }),
                ]);
            } else {
                readout.hideHover();
            }
        },
        [applyCursor, baseNotes, gestureRef, readout, readViewport, t, tVars],
    );

    /** 离开力度行：读数必须跟着消失（拖动中不隐藏 —— 那时读数由手势层接管）。 */
    const onVelocityPointerLeave = React.useCallback(() => {
        if (gestureRef.current) return;
        readout.hideHover();
    }, [gestureRef, readout]);

    /**
     * 力度行右键：打开**项目自己的**菜单。
     *
     * 【为什么必须 preventDefault】不拦就会落到 WebView 的默认菜单（重新加载 /
     * 检查元素）—— 在一个 DAW 里对着力度柱右键弹出浏览器菜单，等于暴露了宿主。
     */
    const onVelocityContextMenu = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            event.preventDefault();
            if (!snapshotRef.current) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const x = event.clientX - rect.left;
            const view = readViewport();
            const base = baseNotes();
            const hit = hitVelocityBar({ notes: base, v: view, xPx: x, tolerancePx: 6 });
            const note = hit ? base[hit.index] : undefined;
            const context = {
                surface: (hit ? "velocity-bar" : "velocity-empty") as MidiLaneMenuSurface,
                barIndices: hit?.indices ?? [],
                pointIndex: -1,
                timeSec: xToSec(view, x),
                value: note ? Math.round(note.velocity) : 0,
                muted: hit ? hit.indices.every((index) => base[index]?.muted === true) : false,
            };
            laneMenuRef.current = context;
            setLaneMenu({ x: event.clientX, y: event.clientY, ...context });
        },
        [baseNotes, laneMenuRef, readViewport, setLaneMenu, snapshotRef],
    );

    // ── 控制器行编辑 ─────────────────────────────────────────────────
    const expressionGestureRef = React.useRef<ExpressionGestureState | null>(null);
    const expressionGestureEndRef = React.useRef<((reason?: GestureEndReason) => void) | null>(
        null,
    );
    const expressionAbortRef = React.useRef<(() => void) | null>(null);

    /**
     * 指针位置 → 内容坐标（时间 + 值），lane 与手势共用同一份换算。
     *
     * 【时间吸附在这里，不在绘制里】只吸附"画出来的那条线"会让写回的点与用户
     * 看到的线错开；吸附必须发生在**产生落点**的这一处。
     *
     * @param noSnap 用户此刻按住"免吸附"修饰键（由调用方按绑定判定）。
     */
    const expressionLanePoint = React.useCallback(
        (canvas: HTMLCanvasElement, clientX: number, clientY: number, noSnap = false) => {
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
                timeSec: snapExpressionTime({
                    timeSec: xToSec(view, x),
                    gridSec,
                    snapEnabled,
                    noSnap,
                    lengthSec,
                }),
                value: expressionLaneValueAtY(expressionSource, y, rect.height),
            };
        },
        [expressionSource, gridSec, lengthSec, readViewport, snapEnabled],
    );

    const hitExpressionAt = React.useCallback(
        (hitArgs: {
            readonly events: readonly MidiExpressionEvent[];
            readonly view: MidiViewport;
            readonly x: number;
            readonly y: number;
            readonly height: number;
        }) =>
            hitExpressionPoint({
                events: hitArgs.events,
                source: expressionSource,
                // 命中按**显示**过滤：用户看得见的那条曲线才点得到。
                channel: expressionChannel,
                view: hitArgs.view,
                xPx: hitArgs.x,
                yPx: hitArgs.y,
                heightPx: hitArgs.height,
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
            readout.setGestureActive(false);
            requestFrame();
        },
        [commitOps, readout, requestFrame],
    );

    const handleExpressionGestureMove = React.useCallback(
        (event: globalThis.PointerEvent) => {
            const gesture = expressionGestureRef.current;
            if (!gesture) return;
            const point = expressionLanePoint(
                gesture.canvas,
                event.clientX,
                event.clientY,
                isModifierActive(kbNoSnap, event),
            );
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
                    requestFrame();
                }
                return;
            }
            if (gesture.mode === "move") {
                const baseEvent = gesture.base[gesture.pointIndex];
                /*
                 * 「只改值」= 时间锁在原处（微调 CC 时手会横向抖）。
                 *
                 * 【为什么不再读 event.shiftKey】Shift 同时是"免吸附"的默认键 ——
                 * 写死之后，用户把免吸附改绑到 Alt，Shift 就只剩"锁时间"这一半语义；
                 * 把"只改值"改绑到别处更是完全无效。两个维度各读各的绑定。
                 */
                const timeSec =
                    isModifierActive(kbValueOnly, event) && baseEvent
                        ? baseEvent.timeSec
                        : point.timeSec;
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
                requestFrame();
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
            requestFrame();
        },
        [
            expressionLanePoint,
            expressionSource,
            hitExpressionAt,
            kbNoSnap,
            kbValueOnly,
            lengthSec,
            readout,
            readoutPosition,
            requestFrame,
            tVars,
        ],
    );

    const onExpressionPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (laneReadonly || !canWrite || !snapshotRef.current) return;
            if (gestureRef.current || expressionGestureRef.current) return;
            const canvas = event.currentTarget;
            const point = expressionLanePoint(
                canvas,
                event.clientX,
                event.clientY,
                isModifierActive(kbNoSnap, event.nativeEvent),
            );
            const base = expressionEventsRef.current;
            const hit = hitExpressionAt({
                events: base,
                view: point.view,
                x: point.x,
                y: point.y,
                height: point.rect.height,
            });
            const mode: ExpressionGestureState["mode"] = isModifierActive(kbErase, event)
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
            readout.setGestureActive(true);
            readout.hideHover();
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
            requestFrame();
        },
        [
            canWrite,
            expressionEditChannel,
            expressionEventsRef,
            expressionLanePoint,
            expressionSource,
            finishExpressionGesture,
            gestureRef,
            handleExpressionGestureMove,
            hitExpressionAt,
            kbNoSnap,
            kbErase,
            laneReadonly,
            readout,
            requestFrame,
            snapshotRef,
        ],
    );

    /** 双击一个点 = 删掉它（与卷帘双击音符同一条手势语言）。 */
    const onExpressionDoubleClick = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            if (laneReadonly || !canWrite) return;
            const point = expressionLanePoint(
                event.currentTarget,
                event.clientX,
                event.clientY,
                isModifierActive(kbNoSnap, event.nativeEvent),
            );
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
        [
            canWrite,
            commitOps,
            expressionEventsRef,
            expressionLanePoint,
            hitExpressionAt,
            kbNoSnap,
            laneReadonly,
        ],
    );

    /**
     * 控制器行悬停：给出**指针处那条曲线**的值。
     *
     * 【为什么取"最后一条不晚于指针的事件"】CC 与弯音都是阶跃量：指针停在两点之间时，
     * 那一段的真实取值就是前一个点。弯音在 DAW 里通常画成折线，但读数取阶跃值不会
     * 误导用户 —— 它回答的是"此刻这条 lane 上是什么值"。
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
                readout.hideHover();
                return;
            }
            if (found.kind.type === "pitch_bend") {
                const value = found.kind.value;
                readout.showHover(event, [
                    tVars("midi_readout_pitch_bend", {
                        value: (value > 0 ? "+" : "") + String(value),
                    }),
                ]);
                return;
            }
            if (found.kind.type === "control_change") {
                readout.showHover(event, [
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
        readout.hideHover();
    }, [readout]);

    /** 控制器行右键（同一条纪律：拦默认菜单，开项目菜单）。 */
    const onExpressionContextMenu = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            event.preventDefault();
            if (!snapshotRef.current) return;
            const point = expressionLanePoint(
                event.currentTarget,
                event.clientX,
                event.clientY,
                isModifierActive(kbNoSnap, event.nativeEvent),
            );
            const base = expressionEventsRef.current;
            const hit = hitExpressionAt({
                events: base,
                view: point.view,
                x: point.x,
                y: point.y,
                height: point.rect.height,
            });
            const context = {
                surface: (hit ? "expression-point" : "expression-empty") as MidiLaneMenuSurface,
                barIndices: [],
                pointIndex: hit?.index ?? -1,
                timeSec: point.timeSec,
                value: Math.round(point.value),
                muted: false,
            };
            laneMenuRef.current = context;
            setLaneMenu({ x: event.clientX, y: event.clientY, ...context });
        },
        [
            expressionEventsRef,
            expressionLanePoint,
            hitExpressionAt,
            kbNoSnap,
            laneMenuRef,
            setLaneMenu,
            snapshotRef,
        ],
    );

    return {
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
    };
}
