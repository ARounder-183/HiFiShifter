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
 * `planMidiPlayhead` 的契约（函数名与单测都写着）是返回线的**左缘**，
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

import { wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import { normalizeCssColor } from "../pianoRoll/colors";
import type { MidiEditorColors } from "./midiEditorColors";
import { planMidiPlayhead } from "./midiPlayheadPlacement";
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
    const secRef = React.useRef<number | null>(null);
    const strokeRef = React.useRef<string>("");
    const strokeThemeRef = React.useRef<MidiEditorColors | null>(null);

    /*
     * 【尺寸取 CSS 布局盒，不取 getBoundingClientRect】后者会被父级的 transform
     * 缩放影响；叠加层要的是"这块画布实际占多少 CSS 像素"（`measure: "client"`）。
     */
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, height, dpr } = frame;
            const view = readViewport();
            /*
             * 落点判据与标尺线、lane 线**同一个函数**（I27）。这里不再自己写
             * “在不在视口里”：旧实现比的是 canvas 宽度，驱动比的是
             * `viewportWidthPx`，1px 边框下两个数差一格 —— 表现为“标尺还有线、
             * 画布已经没了”。清屏已由 `useCanvasLayer` 做过，所以不可见时直接
             * return 就是“擦干净”，不会留旧像素。
             */
            const place = planMidiPlayhead({
                sourceSec: secRef.current,
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeftPx,
                viewportWidthPx: view.viewportWidthPx,
                dpr,
            });
            if (!place.visible) return;
            if (strokeThemeRef.current !== colors) {
                strokeThemeRef.current = colors;
                strokeRef.current = normalizeCssColor(colors.playheadLine);
            }
            ctx.fillStyle = strokeRef.current;
            ctx.fillRect(place.leftPx, 0, wholeDevicePxLength(1, dpr), height);
        },
        [colors, readViewport],
    );

    const { canvasRef, repaint } = useCanvasLayer({
        data: null,
        paint,
        subscribe: subscribePaint,
        measure: "client",
    });

    /** 每帧入口：先记下播放头位置，再画一帧（不经过 React）。 */
    const draw = React.useCallback(
        (sourceSec?: number | null) => {
            if (sourceSec !== undefined) secRef.current = sourceSec;
            repaint();
        },
        [repaint],
    );

    // 句柄必须在 layout effect 里注册：驱动可能在同一帧的 layout 阶段就调用它。
    React.useLayoutEffect(() => {
        handleRef.current = { draw };
        return () => {
            handleRef.current = null;
        };
    }, [draw, handleRef]);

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
    }, [canvasRef, draw]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-playhead
            aria-hidden
            className="pointer-events-none absolute inset-0 h-full w-full"
        />
    );
}
