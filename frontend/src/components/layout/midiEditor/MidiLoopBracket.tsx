/**
 * 标尺上的**循环括号** —— 「这一整段就是循环内容，它会被播 K 次」（I49 / S-11 / F-01 / F-12）。
 *
 * # 它取代了什么
 *
 * Loop 片段此前只有两种视觉：一层灰影（旧 §3c 把同一份内容平移重画 5 次）和每圈一条
 * 虚线。两者都表达"这里还有内容"，而真正需要表达的是"**内容只有一份，它会被播 K 次**"。
 *
 * # 两个把手，两个数（**每个可见的边只拥有一个数**）
 *
 * ~~~text
 * 标尺  ┃             ┃ ×5
 *       ┃─────────────┃      <- 一个周期 = 一份内容
 *       │ 音符        │      <- 区外压暗
 *       ↑             ↑ ↑
 *    左缘(不可拖)   周期  圈数
 * ~~~
 *
 * | 把手 | 改的数 | 写回 | 为什么是它 |
 * |---|---|---|---|
 * | 右端竖线（`role="slider"`） | **周期**（一份内容多长） | `sourceEndSec` | 它是"内容到此为止"的那条边，与画布里的遮罩左缘是同一个数 |
 * | `×K` 标签（`role="spinbutton"`） | **圈数**（播几次） | `lengthSec` | 它是"播几次"这句话本身；拖那个数字比拖一个隐形把手更直接 |
 *
 * 左缘**故意不可拖**：它是 `sourceStartSec`，由 Slip 编辑（Alt + 拖动）负责。
 * 给它再加一个把手，等于让同一根线有两种手势语义。
 *
 * 周期与圈数各自的换算在 `features/midiEditor/loopCycle`，本组件只负责
 * "指针 → 那个数"与"那个数 → 位置"。
 *
 * # 为什么是 DOM 而不是 canvas
 *
 * 它要显示**文本**（`×5`）并随滚动逐帧移动。画布能画文本，但要走 `canvasFont` /
 * 测量 / 省略号那一整套；而这里的位置只有一个左缘与一个宽度，与
 * `MidiItemEndBand` 的锚点是同一类问题 —— 那个组件已经证明了"DOM + 命令式
 * `place()`"在这块区域是稳的（拖动期间不碰 React）。
 *
 * # 为什么只有 Loop 片段才画
 *
 * 非 Loop 片段的"可编辑区"就是片段本身，末端已有专门的手柄与边界线（I23）。
 * 再画一个与末端重合的括号，只会让用户以为有两件事可以拖。
 *
 * # 可访问性
 *
 * 两个把手都是**真正的控件**：可 Tab 到达、有 `aria-valuenow` / `aria-valuetext`、
 * 键盘能改（←/→ 一步、PageUp/Down 一小节、Home/End 到端点、Enter 收口）。
 * 容器本身不再 `aria-hidden`（那会让两个把手从无障碍树里整体消失）—— 装饰层
 * （线 / 竖线 / 文字背景）各自 `aria-hidden`。
 *
 * # 拖动期间不碰 React
 *
 * 位置与 `aria-valuenow` 都在同一个 `place()` 里命令式写入（与
 * `MidiItemEndBand` 同一条路径）：一次拖动 = 零次 React 渲染 + 松手时一条
 * `set_clip_state` = 一个撤销单元。
 */
import React from "react";

import { readDevicePixelRatio, wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import {
    MIDI_LOOP_CYCLE,
    MIDI_LOOP_REPEAT,
    clampLoopCycle,
    clampLoopRepeat,
    resolveLoopCycleDrag,
    resolveLoopRepeatDrag,
} from "../../../features/midiEditor/loopCycle";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { beginSnapGesture, endSnapGesture } from "../../../utils/timelineSnapping";
import { startPointerGesture } from "../pianoRoll/gestures/pointerGesture";
import { secToX, type MidiViewport } from "./midiViewport";
import { MIDI_ITEM_END_HIT_PX } from "./MidiItemEndBand";

/** 括号两端竖线的高度（CSS px）：比一条发丝线显眼，又不至于盖住小节刻度。 */
const BRACKET_TICK_PX = 5;

/**
 * 括号容器的总高（CSS px）。
 *
 * 【为什么不是 5】5px 的竖线是**视觉**，10px 是**命中面积**：两个把手都要能用
 * 指针抓住，而 5px 在 4K 屏上只有 2.5 CSS px 的余量。容器从 `MIDI_ITEM_END_HIT_PX`
 * 往上长，因此与标尺底那条末端命中带**不重叠**（两者抢手势会让"拖末端"和
 * "拖周期"各有一半概率落空）。
 */
export const MIDI_LOOP_BRACKET_HEIGHT_PX = 10;

/** 括号底边距标尺底的距离：紧贴末端命中带之上（两者不抢指针面积）。 */
export const MIDI_LOOP_BRACKET_BOTTOM_PX = MIDI_ITEM_END_HIT_PX;

/** 两个把手的命中宽度（CSS px）。8px 是"能抓住"与"不挡住相邻刻度"的折中。 */
const HANDLE_W = 8;

/** 圈数拖动：多少像素 = 一圈。16px 与标尺一个拍点的间距同量级。 */
export const MIDI_LOOP_REPEAT_DRAG_PX = 16;

/** 修饰键判定的最小事件形状（与 `isModifierActive` 的入参一致）。 */
type ModifierEventLike = {
    readonly altKey: boolean;
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly metaKey?: boolean;
};

/** 读数请求（由调用方决定文案，组件不拼字符串）。 */
export type MidiLoopReadout =
    | { readonly kind: "cycle"; readonly sec: number }
    | { readonly kind: "repeats"; readonly cycles: number };

/** 一个把手的三句话：念什么、拖得动时说什么、拖不动时说什么。 */
export interface MidiLoopBracketHandle {
    readonly label: string;
    readonly tooltip: string;
    readonly blockedTooltip: string;
    /** 现在能不能拖（只读 / 宿主决定周期 / 非 Loop 都落到 `false`）。 */
    readonly editable: boolean;
}

export interface MidiLoopBracketHandles {
    readonly cycle: MidiLoopBracketHandle;
    readonly repeats: MidiLoopBracketHandle;
}

export function MidiLoopBracket({
    readViewport,
    readItemWindow,
    subscribePaint,
    handles,
    snapCycle,
    isNoSnap,
    stepSecAt,
    barSecAt,
    onDraft,
    onCommitCycle,
    onCommitRepeats,
    onResetCycle,
    onReadout,
    onReadoutEnd,
    formatRepeat,
    formatLength,
    color,
}: {
    readViewport: () => MidiViewport;
    readItemWindow: () => MidiItemWindow;
    subscribePaint: (listener: () => void) => () => void;
    /** 两个把手：各自的文案与可拖性。 */
    readonly handles: MidiLoopBracketHandles;
    /** 源域吸附（`null` = 吸附关闭）。 */
    snapCycle: ((sourceSec: number) => number) | null;
    /** 事件是否按住「免吸附」修饰键（用户绑定，不是写死的 Shift）。 */
    isNoSnap: (event: ModifierEventLike) => boolean;
    /** 当前网格步长（秒）—— 键盘 ←/→ 的步长。 */
    stepSecAt: (sourceSec: number) => number;
    /** 一小节的秒数 —— 键盘 PageUp/Down 的步长。 */
    barSecAt: (sourceSec: number) => number;
    /** 拖动中：写入源域右缘草稿（`null` = 结束草稿）。 */
    onDraft: (sourceEndSec: number | null) => void;
    onCommitCycle: (cycleSec: number) => void;
    onCommitRepeats: (cycles: number) => void;
    /** 收口：周期 = 内容长度。 */
    onResetCycle: () => void;
    onReadout: (anchor: { clientX: number; clientY: number }, value: MidiLoopReadout) => void;
    onReadoutEnd: () => void;
    /** 圈数 → 可读文本（走 `tVars("midi_loop_repeat")`，不在组件里拼字符串）。 */
    formatRepeat: (cycles: number) => string;
    /** 秒 → 可读文本（与标尺、读数同一套格式化器）。 */
    formatLength: (sec: number) => string;
    /** 线色（与片段边界同一条线语言：1 物理像素的实体线）。 */
    color: string;
}) {
    const canEditCycle = handles.cycle.editable;
    const canEditRepeats = handles.repeats.editable;
    const hostRef = React.useRef<HTMLDivElement | null>(null);
    const lineRef = React.useRef<HTMLDivElement | null>(null);
    const startTickRef = React.useRef<HTMLDivElement | null>(null);
    const endTickRef = React.useRef<HTMLDivElement | null>(null);
    const cycleRef = React.useRef<HTMLDivElement | null>(null);
    const repeatRef = React.useRef<HTMLDivElement | null>(null);
    /*
     * 格式化函数走 ref：调用方传的是内联箭头（每次渲染都是新身份），直接进依赖会让
     * `place` 每次渲染都换身份 ⇒ 视口订阅每次渲染都重新注册。位置本身不该因为
     * "这一帧的文案闭包"而重建。
     */
    const formatRepeatRef = React.useRef(formatRepeat);
    formatRepeatRef.current = formatRepeat;
    const formatLengthRef = React.useRef(formatLength);
    formatLengthRef.current = formatLength;

    /** 把括号、两个把手与 aria 值放到当前窗口（视口坐标，每帧刷新）。 */
    const place = React.useCallback(() => {
        const host = hostRef.current;
        const line = lineRef.current;
        const startTick = startTickRef.current;
        const endTick = endTickRef.current;
        const cycleHandle = cycleRef.current;
        const repeatHandle = repeatRef.current;
        if (!host || !line || !startTick || !endTick || !cycleHandle || !repeatHandle) return;
        const region = resolveLoopRegion(readItemWindow());
        if (!region.looped) {
            // 整组隐藏：非 Loop 片段没有"一份内容多长"这个问题。
            host.style.display = "none";
            return;
        }
        const view = readViewport();
        const hairline = wholeDevicePxLength(1, readDevicePixelRatio());
        const startX = secToX(view, region.startSec);
        const endX = secToX(view, region.endSec);
        const viewportWidth = Math.max(1, view.viewportWidthPx);
        // 完全在视口之外：整组隐藏（含把手），否则把手会贴在边缘上闪。
        if (endX < -HANDLE_W || startX > viewportWidth + HANDLE_W) {
            host.style.display = "none";
            return;
        }
        host.style.display = "";
        /*
         * 两端各自夹到视口内，但**不**因此改变"哪里是起点"：夹取只影响可见范围。
         * 用 left/width 而不是两段 left，是因为括号必须是一整条 —— 两段在中间
         * 会留一道缝（半像素抗锯齿），读作"这里断开了"。
         */
        const left = Math.max(0, Math.min(viewportWidth, startX));
        const right = Math.max(0, Math.min(viewportWidth, endX));
        line.style.left = left + "px";
        line.style.width = Math.max(1, right - left) + "px";
        line.style.height = hairline + "px";
        for (const [element, x] of [
            [startTick, startX],
            [endTick, endX],
        ] as const) {
            if (x < -BRACKET_TICK_PX || x > viewportWidth + BRACKET_TICK_PX) {
                element.style.display = "none";
                continue;
            }
            element.style.display = "";
            element.style.left = x + "px";
            element.style.width = hairline + "px";
            element.style.height = BRACKET_TICK_PX + "px";
        }
        /*
         * 把手位置：**不夹取**。夹取会让"周期末端在视口外"时把手贴在边缘，
         * 用户按下去却是在拖一个看不见的边 —— 宁可让把手跑到视口外，用户先滚过去。
         */
        cycleHandle.style.left = endX - HANDLE_W / 2 + "px";
        cycleHandle.style.display = "";
        cycleHandle.setAttribute("aria-valuenow", String(Math.round(region.cycleSec * 1000)));
        cycleHandle.setAttribute("aria-valuetext", formatLengthRef.current(region.cycleSec));
        repeatHandle.style.left = endX + 4 + "px";
        repeatHandle.style.display = "";
        repeatHandle.textContent = formatRepeatRef.current(region.repeatCount);
        repeatHandle.setAttribute("aria-valuenow", String(region.repeatCount));
        repeatHandle.setAttribute("aria-valuetext", formatRepeatRef.current(region.repeatCount));
    }, [readItemWindow, readViewport]);

    React.useLayoutEffect(() => {
        place();
    });
    React.useEffect(() => subscribePaint(place), [place, subscribePaint]);

    /** 读一次当前窗口 + 周期状态（手势开始时拍快照，拖动期间不重读）。 */
    const snapshot = React.useCallback(() => {
        const window = readItemWindow();
        const region = resolveLoopRegion(window);
        return { window, region };
    }, [readItemWindow]);

    const onCyclePointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            event.currentTarget.focus({ preventScroll: true });
            if (!canEditCycle) return;
            const view = readViewport();
            const { window, region } = snapshot();
            const startX = event.clientX;
            const startCycle = region.cycleSec;
            const pxPerSec = Math.max(1e-9, view.pxPerSec);
            let draftCycle = startCycle;
            let abort: (() => void) | null = null;
            beginSnapGesture("midi");
            const handle = startPointerGesture({
                pointerId: event.nativeEvent.pointerId,
                captureTarget: event.currentTarget,
                onMove: (move) => {
                    /*
                     * 位移直接加在**周期**上（周期是"从左缘量起的长度"）。
                     * 起点是按下那一刻的窗口：每帧重读会把已经写进草稿的周期当成
                     * 起点，位移被反复累加（"越拖越快"）。
                     */
                    draftCycle = resolveLoopCycleDrag({
                        window,
                        startCycleSec: startCycle,
                        deltaSec: (move.clientX - startX) / pxPerSec,
                        snap: snapCycle == null || isNoSnap(move) ? null : snapCycle,
                    });
                    onDraft(window.sourceStartSec + draftCycle);
                    place();
                    onReadout(
                        { clientX: move.clientX, clientY: move.clientY },
                        { kind: "cycle", sec: draftCycle },
                    );
                },
                onEnd: (reason) => {
                    endSnapGesture("midi");
                    abort?.();
                    abort = null;
                    onDraft(null);
                    place();
                    onReadoutEnd();
                    if (reason === "cancel") return;
                    if (Math.abs(draftCycle - startCycle) < 1e-6) return;
                    onCommitCycle(draftCycle);
                },
            });
            abort = registerDragAbort(() => handle.end("cancel"));
        },
        [
            canEditCycle,
            isNoSnap,
            onCommitCycle,
            onDraft,
            onReadout,
            onReadoutEnd,
            place,
            readViewport,
            snapCycle,
            snapshot,
        ],
    );

    const onRepeatPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            event.currentTarget.focus({ preventScroll: true });
            if (!canEditRepeats) return;
            const startX = event.clientX;
            const { region } = snapshot();
            const startRepeat = region.repeatCount;
            let draftRepeat = startRepeat;
            let abort: (() => void) | null = null;
            beginSnapGesture("midi");
            const handle = startPointerGesture({
                pointerId: event.nativeEvent.pointerId,
                captureTarget: event.currentTarget,
                onMove: (move) => {
                    draftRepeat = resolveLoopRepeatDrag({
                        startRepeat,
                        deltaPx: move.clientX - startX,
                        pxPerRepeat: MIDI_LOOP_REPEAT_DRAG_PX,
                    });
                    /*
                     * 圈数没有"草稿窗口"：它写的是 `lengthSec`，而长度的草稿通路
                     * 属于末端手柄（`itemEndDraftRef`）。两个把手共用一个草稿 ref
                     * 会让"拖圈数"顺手把末端手柄的草稿覆盖掉。这里只更新读数，
                     * 松手时提交一次 —— 拖动期间括号本身**不该动**（周期没变）。
                     */
                    onReadout(
                        { clientX: move.clientX, clientY: move.clientY },
                        { kind: "repeats", cycles: draftRepeat },
                    );
                },
                onEnd: (reason) => {
                    endSnapGesture("midi");
                    abort?.();
                    abort = null;
                    onReadoutEnd();
                    if (reason === "cancel") return;
                    if (draftRepeat === startRepeat) return;
                    onCommitRepeats(draftRepeat);
                },
            });
            abort = registerDragAbort(() => handle.end("cancel"));
        },
        [canEditRepeats, onCommitRepeats, onReadout, onReadoutEnd, snapshot],
    );

    const onCycleKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            if (!canEditCycle) return;
            const { window, region } = snapshot();
            const current = region.cycleSec;
            const fine = isNoSnap(event.nativeEvent);
            const step = fine ? 0.001 : Math.max(0.001, stepSecAt(window.sourceStartSec + current));
            const bar = Math.max(0.05, barSecAt(window.sourceStartSec + current));
            let next: number;
            switch (event.key) {
                case "ArrowLeft":
                case "ArrowDown":
                    next = current - step;
                    break;
                case "ArrowRight":
                case "ArrowUp":
                    next = current + step;
                    break;
                case "PageDown":
                    next = current - bar;
                    break;
                case "PageUp":
                    next = current + bar;
                    break;
                case "Home":
                    next = MIDI_LOOP_CYCLE.min;
                    break;
                case "End":
                    next = MIDI_LOOP_CYCLE.max;
                    break;
                case "Enter":
                    event.preventDefault();
                    event.stopPropagation();
                    onResetCycle();
                    return;
                default:
                    return;
            }
            event.preventDefault();
            event.stopPropagation();
            const clamped = clampLoopCycle(next);
            if (Math.abs(clamped - current) < 1e-9) return;
            onCommitCycle(clamped);
        },
        [barSecAt, canEditCycle, isNoSnap, onCommitCycle, onResetCycle, snapshot, stepSecAt],
    );

    const onRepeatKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            if (!canEditRepeats) return;
            const current = snapshot().region.repeatCount;
            let next: number;
            switch (event.key) {
                case "ArrowDown":
                case "ArrowLeft":
                    next = current - 1;
                    break;
                case "ArrowUp":
                case "ArrowRight":
                    next = current + 1;
                    break;
                case "PageDown":
                    next = current - 4;
                    break;
                case "PageUp":
                    next = current + 4;
                    break;
                case "Home":
                    next = MIDI_LOOP_REPEAT.min;
                    break;
                case "End":
                    next = MIDI_LOOP_REPEAT.max;
                    break;
                default:
                    return;
            }
            event.preventDefault();
            event.stopPropagation();
            const clamped = clampLoopRepeat(next);
            if (clamped === current) return;
            onCommitRepeats(clamped);
        },
        [canEditRepeats, onCommitRepeats, snapshot],
    );

    return (
        <div
            ref={hostRef}
            data-hs-midi-loop-bracket
            className="pointer-events-none absolute left-0 right-0"
            style={{ bottom: MIDI_LOOP_BRACKET_BOTTOM_PX, height: MIDI_LOOP_BRACKET_HEIGHT_PX }}
        >
            <div
                ref={lineRef}
                aria-hidden
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            <div
                ref={startTickRef}
                aria-hidden
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            <div
                ref={endTickRef}
                aria-hidden
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            {/*
             * 周期把手：`role="slider"`。
             *
             * 【为什么是 slider 而不是 button】它有一个连续数值（秒）、有值域、
             * 有"当前值"—— 读屏念得出来的正是这三样。
             */}
            <div
                ref={cycleRef}
                data-hs-midi-loop-end
                role="slider"
                tabIndex={0}
                aria-orientation="horizontal"
                aria-label={handles.cycle.label}
                aria-valuemin={Math.round(MIDI_LOOP_CYCLE.min * 1000)}
                aria-valuemax={Math.round(MIDI_LOOP_CYCLE.max * 1000)}
                aria-disabled={canEditCycle ? undefined : true}
                data-tooltip={canEditCycle ? handles.cycle.tooltip : handles.cycle.blockedTooltip}
                className="pointer-events-auto absolute cursor-col-resize select-none"
                style={{
                    bottom: 0,
                    width: HANDLE_W,
                    height: MIDI_LOOP_BRACKET_HEIGHT_PX,
                    touchAction: "none",
                }}
                onPointerDown={onCyclePointerDown}
                onKeyDown={onCycleKeyDown}
                onDoubleClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (!canEditCycle) return;
                    onResetCycle();
                }}
            />
            {/*
             * 圈数把手：`role="spinbutton"`。
             *
             * 【为什么它不是一个把手而是文字本身】"×5"这句话就是"播五次"。拖它
             * 比拖一个藏在旁边的三角形更直接，也回答了 S-12 的"手柄看起来像改
             * 内容长度"—— 改长度的手柄仍然在标尺底部（末端），改圈数的是这个数。
             */}
            <div
                ref={repeatRef}
                data-hs-midi-loop-repeat
                role="spinbutton"
                tabIndex={0}
                aria-label={handles.repeats.label}
                aria-valuemin={MIDI_LOOP_REPEAT.min}
                aria-valuemax={MIDI_LOOP_REPEAT.max}
                aria-disabled={canEditRepeats ? undefined : true}
                data-tooltip={
                    canEditRepeats ? handles.repeats.tooltip : handles.repeats.blockedTooltip
                }
                className="pointer-events-auto absolute cursor-ew-resize select-none whitespace-nowrap text-qt-xs"
                style={{
                    bottom: 0,
                    color: "var(--qt-text-muted)",
                    transform: "translateY(1px)",
                    touchAction: "none",
                }}
                onPointerDown={onRepeatPointerDown}
                onKeyDown={onRepeatKeyDown}
            />
        </div>
    );
}
