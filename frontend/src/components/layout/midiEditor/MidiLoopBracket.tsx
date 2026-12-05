/**
 * 标尺上的**循环括号** —— 「这一整段就是循环内容」的唯一视觉（I49 / S-11 / F-12）。
 *
 * # 它取代了什么
 *
 * Loop 片段此前只有两种视觉：一层灰影（旧 §3c 把同一份内容平移重画 5 次）和每圈一条
 * 虚线。两者都表达"这里还有内容"，而真正需要表达的是"**内容只有一份，它会被播 K 次**"。
 *
 * 现在括号画出**可编辑区**（`resolveLoopRegion`），右端外侧写 `×K`：
 *
 * ~~~text
 * 标尺  ┃      ┃
 *       ┃──────┃ ×5          <- 一个周期 = 一份内容；×5 = 播五圈
 * 卷帘  │ 音符 │ (区外压暗)
 * ~~~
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
 */
import React from "react";

import { readDevicePixelRatio, wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import { secToX, type MidiViewport } from "./midiViewport";
import { MIDI_ITEM_END_HIT_PX } from "./MidiItemEndBand";

/** 括号两端竖线的高度（CSS px）：比一条发丝线显眼，又不至于盖住小节刻度。 */
const BRACKET_TICK_PX = 5;

/** 括号在标尺底部的偏移：紧贴末端命中带之上（两者不抢指针面积）。 */
export const MIDI_LOOP_BRACKET_BOTTOM_PX = MIDI_ITEM_END_HIT_PX;

export function MidiLoopBracket({
    readViewport,
    readItemWindow,
    subscribePaint,
    formatRepeat,
    color,
}: {
    readViewport: () => MidiViewport;
    readItemWindow: () => MidiItemWindow;
    subscribePaint: (listener: () => void) => () => void;
    /** 圈数 → 可读文本（走 `tVars("midi_loop_repeat")`，不在组件里拼字符串）。 */
    formatRepeat: (cycles: number) => string;
    /** 线色（与片段边界同一条线语言：1 物理像素的实体线）。 */
    color: string;
}) {
    const lineRef = React.useRef<HTMLDivElement | null>(null);
    const startTickRef = React.useRef<HTMLDivElement | null>(null);
    const endTickRef = React.useRef<HTMLDivElement | null>(null);
    const labelRef = React.useRef<HTMLDivElement | null>(null);
    /*
     * 格式化函数走 ref：调用方传的是内联箭头（每次渲染都是新身份），直接进依赖会让
     * `place` 每次渲染都换身份 ⇒ 视口订阅每次渲染都重新注册。位置本身不该因为
     * "这一帧的文案闭包"而重建。
     */
    const formatRepeatRef = React.useRef(formatRepeat);
    formatRepeatRef.current = formatRepeat;

    const place = React.useCallback(() => {
        const line = lineRef.current;
        const startTick = startTickRef.current;
        const endTick = endTickRef.current;
        const label = labelRef.current;
        if (!line || !startTick || !endTick || !label) return;
        const region = resolveLoopRegion(readItemWindow());
        if (!region.looped) {
            line.style.display = "none";
            startTick.style.display = "none";
            endTick.style.display = "none";
            label.style.display = "none";
            return;
        }
        const view = readViewport();
        const hairline = wholeDevicePxLength(1, readDevicePixelRatio());
        const startX = secToX(view, region.startSec);
        const endX = secToX(view, region.endSec);
        const viewportWidth = Math.max(1, view.viewportWidthPx);
        // 完全在视口之外：整组隐藏（含标签），否则标签会贴在边缘上闪。
        if (endX < 0 || startX > viewportWidth) {
            line.style.display = "none";
            startTick.style.display = "none";
            endTick.style.display = "none";
            label.style.display = "none";
            return;
        }
        /*
         * 两端各自夹到视口内，但**不**因此改变"哪里是起点"：夹取只影响可见范围。
         * 用 left/width 而不是两段 left，是因为括号必须是一整条 —— 两段在中间
         * 会留一道缝（半像素抗锯齿），读作"这里断开了"。
         */
        const left = Math.max(0, Math.min(viewportWidth, startX));
        const right = Math.max(0, Math.min(viewportWidth, endX));
        line.style.display = "";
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
        label.style.display = "";
        label.textContent = formatRepeatRef.current(region.repeatCount);
        label.style.left = Math.min(viewportWidth, Math.max(0, endX)) + 4 + "px";
    }, [readItemWindow, readViewport]);

    React.useLayoutEffect(() => {
        place();
    });
    React.useEffect(() => subscribePaint(place), [place, subscribePaint]);

    return (
        <div
            data-hs-midi-loop-bracket
            aria-hidden
            className="pointer-events-none absolute left-0 right-0"
            style={{ bottom: MIDI_LOOP_BRACKET_BOTTOM_PX, height: BRACKET_TICK_PX }}
        >
            <div
                ref={lineRef}
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            <div
                ref={startTickRef}
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            <div
                ref={endTickRef}
                className="absolute"
                style={{ bottom: 0, background: color, opacity: 0.9 }}
            />
            <div
                ref={labelRef}
                className="absolute whitespace-nowrap text-qt-xs"
                style={{
                    bottom: 0,
                    color: "var(--qt-text-muted)",
                    transform: "translateY(1px)",
                }}
            />
        </div>
    );
}
