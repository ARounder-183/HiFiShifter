/**
 * MIDI 卷帘的**播放头叠加层**。
 *
 * # 为什么从音符画布里拆出来
 *
 * 音符画布的重绘由“数据变了”驱动（拖动、选区、滚动）。播放头是**时间**驱动的 ——
 * 每秒 60 帧。把两者画在同一张 canvas 上，等于每帧重画整块卷帘（1000 个音符 +
 * 鬼影 + 波形），播放时 CPU 直接翻倍。拆成一张只画一条线的 canvas 之后，每帧的
 * 工作量是 O(1)，音符画布完全不动。
 *
 * # 颜色为什么不能直接用 `var(--qt-playhead)`
 *
 * Canvas2D 的 `strokeStyle` **不解析 CSS 变量**：赋一个 `var(...)` 会被静默忽略，
 * 实际沿用上一次的描边色（通常是音符描边，接近黑色）。旧实现正是这么写的 ——
 * 用户看到的是“播放光标样式不对”。这里走 `normalizeCssColor`（与参数编辑器同一
 * 函数），并按主题缓存解析结果。
 *
 * # 像素对齐
 *
 * 位置走 `playheadLineLeftViewportPx`（与时间轴 / 参数编辑器 / 标尺**同一个**函数），
 * 线宽走 `wholeDevicePxLength`（整数物理像素）。dpr 1 / 1.25 / 1.5 / 2 下线体都
 * 覆盖恰好整数个设备像素，不会一会儿 1px、一会儿 2px。
 */

import React from "react";

import { readDevicePixelRatio, wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { normalizeCssColor } from "../pianoRoll/colors";
import { playheadLineLeftViewportPx } from "../renderKernel/timelineAxis";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";

/** 命令式句柄：驱动每帧调用，不经过 React。 */
export interface MidiPlayheadCanvasHandle {
    draw: (sourceSec: number | null) => void;
}

export function MidiPlayheadOverlay({
    readViewport,
    subscribePaint,
    colors,
    handleRef,
}: {
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    colors: MidiEditorColors;
    handleRef: React.RefObject<MidiPlayheadCanvasHandle | null>;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const secRef = React.useRef<number | null>(null);
    const strokeRef = React.useRef<string>("");
    const strokeThemeRef = React.useRef<MidiEditorColors | null>(null);

    const draw = React.useCallback(
        (sourceSec?: number | null) => {
            if (sourceSec !== undefined) secRef.current = sourceSec;
            const canvas = canvasRef.current;
            if (!canvas) return;
            const rect = canvas.getBoundingClientRect();
            const width = Math.max(1, Math.round(rect.width));
            const height = Math.max(1, Math.round(rect.height));
            const dpr = readDevicePixelRatio();
            if (
                canvas.width !== Math.round(width * dpr) ||
                canvas.height !== Math.round(height * dpr)
            ) {
                canvas.width = Math.round(width * dpr);
                canvas.height = Math.round(height * dpr);
            }
            const ctx = canvas.getContext("2d");
            if (!ctx) return;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.clearRect(0, 0, width, height);
            const sec = secRef.current;
            if (sec == null || !Number.isFinite(sec)) return;
            const view = readViewport();
            const left = playheadLineLeftViewportPx({
                sec,
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeftPx,
                dpr,
            });
            if (left < -2 || left > width + 2) return;
            if (strokeThemeRef.current !== colors) {
                strokeThemeRef.current = colors;
                strokeRef.current = normalizeCssColor(colors.playheadLine);
            }
            ctx.strokeStyle = strokeRef.current;
            ctx.lineWidth = wholeDevicePxLength(1, dpr);
            ctx.beginPath();
            ctx.moveTo(left, 0);
            ctx.lineTo(left, height);
            ctx.stroke();
        },
        [colors, readViewport],
    );

    // 句柄必须在 layout effect 里注册：驱动可能在同一帧的 layout 阶段就调用它。
    React.useLayoutEffect(() => {
        handleRef.current = { draw };
        return () => {
            handleRef.current = null;
        };
    }, [draw, handleRef]);

    React.useLayoutEffect(() => {
        draw();
    });
    React.useEffect(() => subscribePaint(() => draw()), [draw, subscribePaint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-playhead
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full"
        />
    );
}
