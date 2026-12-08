/**
 * 卷帘的**手势状态机**：按下 → 移动 → 收尾。
 *
 * # 它现在只剩四件事
 *
 * 1. 一个 `gestureRef`（同一时刻只允许一个手势）；
 * 2. window 级的 move / up / cancel 与边缘自动滚屏；
 * 3. 4px 阈值与"空手势升级成绘制"这一次判定；
 * 4. 把每一次移动 / 收尾**交给手势表**（`MIDI_GESTURE_TABLE`）。
 *
 * "移动时做什么、松手时提交什么"已经不在这里 —— 它们在 `midiGestureTable` 里，
 * 按手势种类穷尽。这个文件因此从 942 行降到 300 多行，且不再有任何
 * `if (gesture.kind === …)` 长链。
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

import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { consumeOnceModifiers } from "../../../features/keybindings/modifierState";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import type { EdgeScrollDriver } from "../pianoRoll/kernel/edgeScrollDriver";
import { createMidiEdgeScrollDriver } from "./midiGestureEdgeScroll";
import { resolveMidiEdgeScrollAxes } from "../../../features/midiEditor/drawAxisPolicy";
import type { MidiCursor } from "./midiCursor";
import type { MidiInteractionScope } from "./midiInteractionScope";
import type { MidiGesture, MidiGestureOf } from "./midiGestureState";
import {
    MIDI_GESTURE_TABLE,
    type MidiGestureContext,
    type MidiGestureHandler,
} from "./midiGestureTable";
import {
    MIDI_GESTURE_DRAG_THRESHOLD_PX,
    midiGestureExtendsTime,
    planEmptyGestureUpgrade,
} from "./midiGesturePlanner";
import { pitchAtY, xToSec } from "./midiViewport";
import {
    resolveHoverAfterGesture,
    type PointerTruth,
} from "../../../features/midiEditor/hoverTruth";

export interface MidiEditorGesturesApi {
    /** 开始一次手势（window 级 move / up / cancel + 边缘滚屏）。 */
    beginGesture(state: MidiGesture, captureTarget: Element | null): void;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 没有工具模式之后，默认光标只由"能否写入"决定。 */
    readonly toolDefaultCursor: MidiCursor;
    /** 最近一次指针事件（边缘滚屏重放 / 收尾后重算悬停）。 */
    readonly lastPointerEventRef: React.RefObject<PointerEvent | null>;
}

/** 手势层入参 = 手势表的上下文 + 三个"只有状态机自己知道"的 ref。 */
export interface MidiEditorGesturesArgs extends Omit<
    MidiGestureContext,
    "applyCursor" | "constraintCyclerRef"
> {
    /**
     * 一次交互的瞬态收口（I13）。
     *
     * 【为什么由它持有光标】"光标复位"是七样瞬态之一，与草稿 / 框选 / 吸附线 /
     * 读数 / 试听同一个生命周期。放在状态机里就意味着"两个手势机各要记得复位一次"，
     * 而旧实现里只有平移那一支记得。
     */
    readonly interactionScope: MidiInteractionScope;
    /**
     * 同一时刻只允许一个手势。
     *
     * 【为什么由调用方持有】悬停层（在它之前建立）也要回答"现在有没有手势"，
     * 而"有没有手势"就是这一个 ref。
     */
    readonly gestureRef: React.RefObject<MidiGesture | null>;
    readonly gestureEndRef: React.RefObject<((reason?: GestureEndReason) => void) | null>;
    readonly longPressTimerRef: React.RefObject<number | null>;
}

export function useMidiEditorGestures(args: MidiEditorGesturesArgs): MidiEditorGesturesApi {
    const {
        applySelection,
        interactionScope,
        canvasPoint,
        clearHover,
        draftRef,
        gestureEndRef,
        gestureRef,
        longPressTimerRef,
        readViewport,
        readout,
        repaint,
        selectAgainst,
        selectionIntentionalRef,
        selectionRef,
        showNoteHoverAt,
        showNotice,
        t,
        viewportRef,
        ...context
    } = args;

    /*
     * 光标住在收口里（它是七样瞬态之一）。
     *
     * 【为什么不再有一份自己的 ref】两份光标状态必然分叉：状态机记住"我把它设成了
     * grabbing"，收口记住"我把它复位成 crosshair"，而 DOM 上只有一个值。
     */
    const { applyCursor, toolDefaultCursor } = interactionScope;

    // ── 边缘自动滚屏 ────────────────────────────────────────────────
    const edgeDriverRef = React.useRef<EdgeScrollDriver | null>(null);
    const lastPointerEventRef = React.useRef<PointerEvent | null>(null);
    const constraintCyclerRef = React.useRef<(() => void) | null>(null);

    /**
     * 手势表看到的上下文。
     *
     * 【为什么每次渲染重建】它是纯数据的袋子（字段全是稳定句柄），重建不产生任何
     * 副作用；"稳定引用"由下面那个 ref 提供 —— 事件里读的永远是**此刻**的那一份。
     */
    const gestureContext: MidiGestureContext = {
        ...context,
        applyCursor,
        applySelection,
        canWrite: args.canWrite,
        canvasPoint,
        clearHover,
        draftRef,
        showNoteHoverAt,
        readViewport,
        readout,
        repaint,
        selectAgainst,
        selectionRef,
        selectionIntentionalRef,
        showNotice,
        t,
        viewportRef,
        keybindings: args.keybindings,
        constraintCyclerRef,
    };
    /*
     * 上下文进 ref：`finishGesture` / `handleGestureMove` 因此可以拥有**恒定身份**
     * （它们是 `beginGesture` 的依赖，也挂在 window 监听上）。写入发生在渲染期，
     * 但只写 ref、不触发渲染 —— 任何指针事件都在本轮提交之后。
     */
    const contextRef = React.useRef<MidiGestureContext>(gestureContext);
    contextRef.current = gestureContext;

    // ── 手势收尾 ────────────────────────────────────────────────────
    /**
     * 收尾：**先业务，后收口**。
     *
     * 【顺序是承重的】`commitDraft` 要读 `draftRef`，框选的 `onRelease` 要读命中
     * 集合 —— 先清瞬态就等于先抹掉证据。而"清理"本身不能绑在"有没有提交"上：
     * 拖动音符又拖回原位是零 op（没有提交、没有回读），旧实现里吸附提示线因此
     * 永久留屏（F-03）。
     */
    const finishGesture = React.useCallback(
        (gesture: MidiGesture, reason: GestureEndReason, event: globalThis.PointerEvent | null) => {
            if (longPressTimerRef.current != null) {
                window.clearTimeout(longPressTimerRef.current);
                longPressTimerRef.current = null;
            }
            // 收尾三条路径（pointerup / pointercancel / 失焦）共用这里：
            // 边缘滚屏必须在这里停，否则"松手后视图还在滑"。
            edgeDriverRef.current?.stop();
            edgeDriverRef.current = null;
            constraintCyclerRef.current?.();
            constraintCyclerRef.current = null;
            consumeOnceModifiers();

            // (1) 业务收尾：提交 / 回滚。取消不提交（用户看不到窗口时不该发生编辑）。
            if (reason !== "cancel") releaseGesture(gesture, contextRef.current, event);

            // (2) 交还可滚范围（手势期间它被临时推出去过）。
            contextRef.current.viewportRef.current.releaseContentExtension();

            // (3) 收口瞬态：七样一律清空，不看原因、不看有没有提交（I13）。
            interactionScope.end(reason, gesture);
        },
        [interactionScope, longPressTimerRef],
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
            const point = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
            gesture.lastPoint = point;
            gesture.lastX = x;
            gesture.lastY = y;

            lastPointerEventRef.current = event;
            edgeDriverRef.current?.track(event.clientX, event.clientY);

            // ── 4px 阈值：越过之前什么都不做 ──────────────────────────
            if (!gesture.dragging) {
                if (
                    Math.hypot(x - gesture.startX, y - gesture.startY) <
                    MIDI_GESTURE_DRAG_THRESHOLD_PX
                ) {
                    return;
                }
                gesture.dragging = true;
                const ctx = contextRef.current;
                const upgraded = upgradeOnThreshold(gesture, ctx, point);
                if (upgraded) {
                    gestureRef.current = upgraded;
                    moveGesture(upgraded, ctx, point, event);
                    return;
                }
                /*
                 * 一旦真的开始拖（而不是点一下），试听立刻停：拖 100 个音符时
                 * 持续发一个音只会变成噪声。框选 / 力度手势本来就不发声，而
                 * "停一个没在响的音"是幂等的 —— 所以这一条不需要按种类分支。
                 */
                ctx.stopAudition();
                // 这一种手势拖起来还要做什么（光标、多选收拢）住在表里。
                dragStartGesture(gesture, ctx);
            }

            const ctx = contextRef.current;
            moveGesture(gesture, ctx, point, event);
            /*
             * 手势期间把可滚动的右界推到指针之后一小节。
             *
             * 【为什么用指针位置而不是草稿的最大末端】撞墙的永远是**指针**：指针在
             * 60 秒处，可滚范围就该到 60 秒 + 1 小节。草稿里那枚音符的末端最多比
             * 指针再远一个它自己的长度，而那一截在松手之后由 `resolveTakeLength`
             * 自动并入内容长度。用指针是 O(1)，用草稿末端是每帧 O(n)。
             * 只有"会产生更远内容"的手势才推（判据见 midiGestureExtendsTime）。
             */
            if (midiGestureExtendsTime(gesture.kind)) {
                ctx.viewportRef.current.extendContentTo(point.sec + ctx.barSec);
            }
        },
        [canvasPoint, gestureEndRef, gestureRef, readViewport],
    );

    /** 开始一次手势（window 级 move / up / cancel）。 */
    const beginGesture = React.useCallback(
        (state: MidiGesture, captureTarget: Element | null) => {
            gestureRef.current = state;
            // 手势一开始就没有"悬停"：置"手势中"、清下标与读数（收口负责）。
            interactionScope.begin(state);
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
                    if (current && current.kind !== "menu") {
                        const scroller = viewportRef.current.scrollerRef.current;
                        const rect = scroller?.getBoundingClientRect() ?? null;
                        const insideCanvas =
                            event != null &&
                            rect != null &&
                            event.clientX >= rect.left &&
                            event.clientX <= rect.right &&
                            event.clientY >= rect.top &&
                            event.clientY <= rect.bottom;
                        const last = lastPointerEventRef.current;
                        const lastMove: PointerTruth | null = last
                            ? {
                                  clientX: last.clientX,
                                  clientY: last.clientY,
                                  pointerId: last.pointerId,
                              }
                            : null;
                        const hover = resolveHoverAfterGesture({
                            event,
                            lastMove,
                            insideCanvas,
                            cancelled: reason === "cancel",
                        });
                        if (hover) showNoteHoverAt(hover.clientX, hover.clientY);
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
             * 速度常量按"每秒多少 CSS px"给，与帧率无关。
             */
            edgeDriverRef.current = createMidiEdgeScrollDriver({
                viewportRef,
                resolveAxes: () =>
                    resolveMidiEdgeScrollAxes({
                        kind: gestureRef.current?.kind ?? "none",
                        marqueeMode:
                            gestureRef.current?.kind === "menu"
                                ? gestureRef.current.marqueeMode
                                : undefined,
                    }),
                onScrolled: () => {
                    // 视图动了：用**同一个**指针位置重算 —— 内容坐标让锚点留在内容上。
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
            finishGesture,
            gestureEndRef,
            gestureRef,
            handleGestureMove,
            interactionScope,
            showNoteHoverAt,
            viewportRef,
        ],
    );

    return { beginGesture, applyCursor, toolDefaultCursor, lastPointerEventRef };
}

/**
 * 按种类派发。
 *
 * 【为什么需要这两个薄壳】表的键是联合的判别式，直接索引会得到"所有分支的交集"
 * （= `never`）。在派发点收窄成"任意一种手势的处理函数"之后，表本身的穷尽性
 * 仍由 `satisfies` 保证。
 */
function dragStartGesture(gesture: MidiGesture, ctx: MidiGestureContext): void {
    const handler = MIDI_GESTURE_TABLE[gesture.kind] as MidiGestureHandler;
    handler.onDragStart?.(gesture, ctx);
}

function moveGesture(
    gesture: MidiGesture,
    ctx: MidiGestureContext,
    point: { readonly sec: number; readonly pitch: number },
    event: globalThis.PointerEvent,
): void {
    // 收窄成"任意一种手势的处理函数"：表本身的穷尽性由 `satisfies` 保证。
    const handler = MIDI_GESTURE_TABLE[gesture.kind] as MidiGestureHandler;
    handler.onMove(gesture, ctx, point, event);
}

function releaseGesture(
    gesture: MidiGesture,
    ctx: MidiGestureContext,
    event: globalThis.PointerEvent | null,
): void {
    const handler = MIDI_GESTURE_TABLE[gesture.kind] as MidiGestureHandler;
    handler.onRelease(gesture, ctx, event);
}

/**
 * 越过 4px 阈值时的**一次**判定：空手势升级成绘制、或什么都不改。
 *
 * 【为什么单独成函数】它是"单击与拖拽不是两个手势"这条不变量的唯一实现点：
 * 阈值之前什么都不做；越过之后要么升级成 `draw`（返回新状态），要么保持原样
 * （返回 null：只读）。
 */
function upgradeOnThreshold(
    gesture: MidiGesture,
    ctx: MidiGestureContext,
    _point: { readonly sec: number; readonly pitch: number },
): MidiGestureOf<"draw"> | null {
    if (gesture.kind !== "empty") return null;
    const upgrade = planEmptyGestureUpgrade({ canWrite: ctx.canWrite });
    if (upgrade === "ignored-readonly") {
        // 只读：手势继续存在（用于收尾），但永远不进入绘制。
        return null;
    }
    const created = ctx.createNoteAt(
        gesture.anchorPoint.sec,
        gesture.anchorPoint.pitch,
        undefined,
        gesture.startLatch,
    );
    const draft = [...gesture.base, created];
    ctx.auditionDrawNote(created);
    ctx.draftRef.current = draft;
    const index = draft.length - 1;
    ctx.selectAgainst(draft, [index], false);
    ctx.repaint();
    return { ...gesture, kind: "draw", drawIndex: index, indices: [index], primaryIndex: index };
}

void isModifierActive;
