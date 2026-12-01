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
 * # 为什么是 `fillRect` 而不是 `stroke`
 *
 * `playheadLineLeftViewportPx` 的契约（函数名与单测都写着）是返回线的**左缘**，
 * 并且已经替调用方补了"奇数物理宽度 + 半个设备像素"。`stroke()` 的中心语义与
 * 这个契约天然冲突：以左缘为中心向两侧各扩半个线宽，线体跨在两列像素上，被
 * 抗锯齿成两条半透明的暗红线 —— 这就是用户看到的"播放光标发虚"。
 * `fillRect(left, 0, width, height)` 的左缘语义与契约逐字一致。
 *
 * # 为什么必须有 ResizeObserver
 *
 * 叠加层只在 `subscribePaint`（视口变化）与播放帧里重绘。**停止播放时**若布局变了
 * （lane 展开/收起、面板改高），画布既不重设尺寸也不重绘 —— 旧像素留在底部，
 * 就是用户截图里那条红色残影。尺寸变化必须独立于播放状态触发一次重绘。
 *
 * # 颜色为什么不能直接用 `var(--qt-playhead)`
 *
 * Canvas2D 的 `fillStyle` **不解析 CSS 变量**：赋一个 `var(...)` 会被静默忽略，
 * 实际沿用上一次的颜色。这里走 `normalizeCssColor`（与参数编辑器同一函数），
 * 并按主题缓存解析结果。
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
            /*
             * 【尺寸取 CSS 布局盒，不取 getBoundingClientRect】后者会被父级的
             * transform 缩放影响；叠加层要的是"这块画布实际占多少 CSS 像素"。
             */
            const width = Math.max(1, Math.round(canvas.clientWidth));
            const height = Math.max(1, Math.round(canvas.clientHeight));
            const dpr = readDevicePixelRatio();
            const backingWidth = Math.max(1, Math.round(width * dpr));
            const backingHeight = Math.max(1, Math.round(height * dpr));
            if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
                canvas.width = backingWidth;
                canvas.height = backingHeight;
            }
            const ctx = canvas.getContext("2d");
            if (!ctx) return;
            // 【先清整块 backing store】任何一次重绘都不允许留下上一次的像素。
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

            const sec = secRef.current;
            if (sec == null || !Number.isFinite(sec)) return;
            const view = readViewport();
            const left = playheadLineLeftViewportPx({
                sec,
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeftPx,
                dpr,
            });
            const lineWidth = wholeDevicePxLength(1, dpr);
            // 视口外不画（留 1px 余量，避免半条线在边缘闪）。
            if (left < -lineWidth - 1 || left > width + 1) return;
            if (strokeThemeRef.current !== colors) {
                strokeThemeRef.current = colors;
                strokeRef.current = normalizeCssColor(colors.playheadLine);
            }
            ctx.fillStyle = strokeRef.current;
            ctx.fillRect(left, 0, lineWidth, height);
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

    /*
     * 尺寸变化必重绘 —— 与播放状态无关。停止播放后展开 / 收起 lane 时，
     * 这条是唯一的"有人还记得要擦掉旧像素"的路径。
     */
    React.useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || typeof ResizeObserver !== "function") return;
        const observer = new ResizeObserver(() => draw());
        observer.observe(canvas);
        return () => observer.disconnect();
    }, [draw]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-playhead
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full"
        />
    );
}
