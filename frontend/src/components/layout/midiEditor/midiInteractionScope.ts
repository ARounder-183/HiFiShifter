/**
 * 一次交互的**唯一瞬态收口**（不变量 I13）。
 *
 * > 只在一次交互期间存在的任何东西，都必须由同一个"开始 / 结束"对收口；
 * > 一次交互结束的那一刻，屏幕上不得留下任何属于上一次交互的像素。
 *
 * # 它收哪七样
 *
 * | # | 瞬态 | 存储 |
 * |---|---|---|
 * | 1 | 手势草稿 | `draftRef` |
 * | 2 | 框选矩形 | `marqueeRef` |
 * | 3 | 框选命中预览 | `marqueeRef.hits`（与矩形同一个对象） |
 * | 4 | 吸附提示线 | `snapGuideRef` |
 * | 5 | 指针读数 | 开始：`readout.setGestureActive(true)`（**移交**，不藏）；结束：`setGestureActive(false)` + `hidePointer` |
 * | 6 | 手势光标 | `applyCursor(toolDefaultCursor, …)` |
 * | 7 | 拖动试听去重 | `stopAudition` + `auditionDragNote(null)` |
 *
 * 另外还有一对**登记**（不是瞬态，但必须与它同生共死）：`beginSnapGesture("midi")` /
 * `endSnapGesture("midi")`。工具条的吸附按钮靠它知道"现在真的在拖"（I24）；
 * 登记在别处就一定会有一条路径忘了注销，按钮就永久停在翻转状态。
 *
 * # 为什么必须只有一份
 *
 * 旧实现里这七样各自由**不同的代码路径**清理：草稿在每个 `onRelease`、框选预览在
 * `clearMarqueePreview`、框选矩形与吸附线**只在快照到达时**、读数**只有行栈**、
 * 光标**只有平移**。于是"松手之后屏幕上还剩什么"取决于**这一次有没有产生一次宿主
 * 往返**：
 *
 * - 拖动音符又拖回原位 → 零 op → 没有提交 → 没有回读 → **吸附线永久留屏**；
 * - 右键框选松手 → 只清预览 → **选择框永久留屏**；
 * - 拖拽后松手在空白处 → `hideHover()` 被"只藏悬停"守卫挡掉 → **气泡永久留屏**；
 * - Alt+Tab 切走 → 只清草稿 → **框选与吸附线都留屏**。
 *
 * 把清理绑在"有没有提交"上，就等于让 IPC 的快慢决定屏幕内容 —— 那不是交互语义。
 * 因此 `end()` **不看原因、不看有没有提交**，七样一律清空。唯一按路径分叉的是
 * "要不要提交"，那是手势表 `onRelease` 的事，不是清理的事。
 *
 * # 顺序（承重）
 *
 * 1. **业务收尾在 `end()` 之前** —— `commitDraft` 要读 `draftRef`，框选的
 *    `onRelease` 要读命中集合。先清瞬态就等于先抹掉证据。
 * 2. **`end()` 在悬停重算之前** —— 否则 `hidePointer` 会把刚点亮的悬停气泡也藏掉。
 * 3. **`setGestureActive(false)` 在 `showHover` 之前** —— `showHover` 在持有者是
 *    `gesture` 时会被表直接忽略。
 * 4. **开始时的 `setGestureActive(true)` 在 `clearHover()` 之前** —— 前者把悬停读数
 *    原地移交给手势，后者那一次 `hideHover()` 因此被表忽略；顺序颠倒就是"按下
 *    的一刻气泡消失，直到第一次移动才回来"。
 */
import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import { beginSnapGesture, endSnapGesture } from "../../../utils/timelineSnapping";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import type { MidiCursor } from "./midiCursor";
import type { MidiAnyGesture, MidiGestureBase, MidiMarquee } from "./midiGestureState";
import { midiGestureShowsReadout } from "./midiGesturePlanner";
import type { MidiSnapGuide } from "./midiSnapLatch";
import type { MidiReadoutApi } from "./useMidiReadout";

/** 内容层的三个瞬态（草稿 / 框选 / 吸附线）。 */
export interface MidiTransientSlots {
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly marqueeRef: React.RefObject<MidiMarquee | null>;
    readonly snapGuideRef: React.RefObject<MidiSnapGuide | null>;
}

/**
 * 清掉内容层的三个瞬态。
 *
 * 【为什么单独成一个函数】"快照到达"（`clearTransient`）与"交互结束"（`end`）
 * 都要清这三样，但前者**不该**动读数 / 光标 / 试听 —— 一次宿主回读不是一次交互
 * 结束。分成两个入口之后，"`marqueeRef.current = null` 只出现在本模块"这条门禁
 * 才成立。
 */
export function clearMidiTransients(slots: MidiTransientSlots): void {
    slots.draftRef.current = null;
    slots.marqueeRef.current = null;
    slots.snapGuideRef.current = null;
}

/**
 * 一次交互结束时的七个动作。
 *
 * 【为什么是一个"结算单"而不是七个参数】它是 I13 的可断言形态：测试只要给七个
 * 探针，就能断言"七样都被清掉了"，而不需要渲染整个面板。
 */
export interface MidiInteractionSettlement {
    /** 1–4：草稿 / 框选矩形 / 框选命中 / 吸附线。 */
    readonly clearTransients: () => void;
    /** 5a：把持有者交还给 `none`（必须先于 5b）。 */
    readonly setGestureActive: (active: boolean) => void;
    /** 5b：藏掉指针气泡。 */
    readonly hidePointer: () => void;
    /** 6：光标回到"这一块画布的默认光标"。 */
    readonly resetCursor: () => void;
    /** 7a：停掉还在响的试听。 */
    readonly stopAudition: () => void;
    /** 7b：清掉拖动试听的去重状态（下一次要从"还没发过音"开始）。 */
    readonly auditionDragNote: (note: MidiNote | null) => void;
    /** 重绘一帧：清掉的瞬态必须**立刻**从画布上消失。 */
    readonly repaint: () => void;
}

/**
 * 一次交互结束：七个瞬态一律清空，不看原因、不看有没有提交。
 *
 * 判据（`midiInteractionScope.test.ts` 逐条断言）：调用之后读这七项，必须是"空"。
 */
export function settleMidiInteraction(settlement: MidiInteractionSettlement): void {
    settlement.clearTransients();
    settlement.setGestureActive(false);
    settlement.hidePointer();
    settlement.resetCursor();
    settlement.stopAudition();
    settlement.auditionDragNote(null);
    settlement.repaint();
}

export interface MidiInteractionScopeArgs extends MidiTransientSlots {
    /** 能不能写：决定"默认光标"是十字还是箭头。 */
    readonly canWrite: boolean;
    readonly readout: MidiReadoutApi;
    /** 手势一开始就没有悬停（下标、读数、最后指针一起清）。 */
    readonly clearHover: () => void;
    readonly stopAudition: () => void;
    readonly auditionDragNote: (note: MidiNote | null) => void;
    readonly repaint: () => void;
}

/** 两个手势机共享的收口。 */
export interface MidiInteractionScope {
    /**
     * 一次交互开始：置"手势中"、**移交**读数、清悬停。
     *
     * 【为什么收的是整支手势而不是一个布尔】"这一次要不要读数"是**手势种类**的
     * 事实（见 `midiGestureShowsReadout`），不是调用点各判一次的事情 —— 两个手势机
     * 各判一次，就一定有一边忘了判。
     */
    begin(gesture: MidiAnyGesture): void;
    /** 一次交互结束：七个瞬态一律清空。 */
    end(reason: GestureEndReason, gesture: MidiGestureBase | null): void;
    /** 光标写入的唯一入口（手势与悬停共用）。 */
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 这一块画布的默认光标（由"能否写入"决定）。 */
    readonly toolDefaultCursor: MidiCursor;
}

export function useMidiInteractionScope(args: MidiInteractionScopeArgs): MidiInteractionScope {
    const { auditionDragNote, canWrite, clearHover, readout, repaint, stopAudition } = args;

    // 三个 ref 每次渲染都是同一个对象；放进 ref 是为了让 begin / end 拥有恒定身份
    // （它们是两个手势机 effect 依赖的一部分）。
    const slotsRef = React.useRef<MidiTransientSlots>(args);
    slotsRef.current = args;

    // ── 光标 ────────────────────────────────────────────────────────
    const cursorRef = React.useRef<MidiCursor | null>(null);
    const applyCursor = React.useCallback((next: MidiCursor, canvas: HTMLCanvasElement | null) => {
        if (!canvas) return;
        if (cursorRef.current === next) return;
        cursorRef.current = next;
        canvas.style.cursor = next;
    }, []);
    const toolDefaultCursor: MidiCursor = canWrite ? "crosshair" : "default";

    const begin = React.useCallback(
        (gesture: MidiAnyGesture) => {
            // 手势开始：登记到 "midi" 这个主人名下（吸附按钮据此翻灰）。
            beginSnapGesture("midi");
            /*
             * 【顺序承重：先移交，再清悬停】
             *
             * `setGestureActive(true)` 把屏上那枚悬停读数**原地接管**成手势读数（不藏、
             * 不动内容）。紧随其后的 `clearHover()` 里那一次 `hideHover()` 在持有者
             * 是手势时本来就被表忽略（见 `MIDI_READOUT_OWNER_TABLE`），于是"按下"对
             * 气泡而言是一次**无变化**。
             *
             * 反过来先清悬停，就等于按下瞬间把气泡藏掉，直到第一次 `showPointer` 才
             * 回来 —— 那正是用户报的"按住鼠标读数消失、一动又出现"。
             */
            readout.setGestureActive(true);
            /*
             * 没有读数的手势（擦除 / 右键 / 空白）必须显式藏掉：悬停气泡描述的那一枚
             * 马上就不存在了（或这一笔根本不描述任何东西），留在屏上就是错的。
             */
            if (!midiGestureShowsReadout(gesture.kind)) readout.hidePointer();
            clearHover();
        },
        [clearHover, readout],
    );

    const end = React.useCallback(
        (_reason: GestureEndReason, gesture: MidiGestureBase | null) => {
            /*
             * 先注销：结算里的 repaint 会让画布重画一帧，那一帧不该再属于"手势中"。
             * 与 begin 成对，且只注销自己的主人 —— 时间轴的高亮不受影响（I24）。
             */
            endSnapGesture("midi");
            settleMidiInteraction({
                clearTransients: () => clearMidiTransients(slotsRef.current),
                setGestureActive: readout.setGestureActive,
                hidePointer: readout.hidePointer,
                resetCursor: () => {
                    if (gesture) applyCursor(toolDefaultCursor, gesture.captureTarget);
                },
                stopAudition,
                auditionDragNote,
                repaint,
            });
        },
        [
            applyCursor,
            auditionDragNote,
            readout.hidePointer,
            readout.setGestureActive,
            repaint,
            stopAudition,
            toolDefaultCursor,
        ],
    );

    return React.useMemo<MidiInteractionScope>(
        () => ({ begin, end, applyCursor, toolDefaultCursor }),
        [applyCursor, begin, end, toolDefaultCursor],
    );
}
