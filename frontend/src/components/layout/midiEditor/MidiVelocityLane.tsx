/**
 * 力度 lane（可写）。
 *
 * 柱子的 x 来自 `midiVelocityLayout.velocityBarRects`（与命中测试**同一份**几何），
 * 因此横向滚动、缩放、改变行高都不会让柱子与音符错位；同起点的和弦按 1px 扇开，
 * 超过四枚并成一根聚合柱。柱宽 3px 是刻意的：再宽会在密集和弦上糊成一片。
 *
 * 拖动改力度由面板模型处理（窗口级手势），本组件只负责画与"按下"。
 */

import React from "react";

import {
    deviceColumnLeftPx,
    horizontalHairlineGeometry,
    readDevicePixelRatio,
    wholeDevicePxLength,
} from "../../../utils/devicePixelLine";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";
import { velocityBarRects } from "./midiVelocityLayout";
import { velocityValueToY } from "./midiLaneGeometry";
import { drawLaneGrid } from "./midiLaneChrome";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

export function MidiVelocityLane({
    ticks,
    readNotes,
    readSelected,
    colors,
    readViewport,
    subscribePaint,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onContextMenu,
}: {
    /** 与卷帘同一份刻度（见 midiLaneChrome.drawLaneGrid）。 */
    ticks: readonly TimelineTick[];
    /**
     * 音符表**读取函数**（不是数组）。
     *
     * 【为什么是函数】力度拖动期间音符在 `draftRef` 里变，而面板**不重渲染**
     * （那是"手势期间不碰 React"的全部意义）。传数组会让 lane 永远画 confirmed，
     * 用户拖力度时柱子不动。画布与 lane 读同一个 `displayNotes` 入口。
     */
    readNotes: () => readonly MidiNote[];
    /** 选中音符的下标集合（与画布同一份，见 MidiNotesCanvasData.readSelected）。 */
    readSelected: () => ReadonlySet<number>;
    colors: MidiEditorColors;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    /** 悬停：光标在柱子上是 ns-resize（上下拖动改力度），并给出该柱的力度读数。 */
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    /** 离开：读数必须跟着消失（否则它会停在最后那个位置上）。 */
    onPointerLeave?: () => void;
    /** 右键：打开项目自己的菜单（不拦会落到 WebView 的默认菜单上）。 */
    onContextMenu?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const dataRef = React.useRef({ ticks, readNotes, readSelected, colors });

    const paint = React.useCallback(() => {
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

        const d = dataRef.current;
        const selected = d.readSelected();
        const view: MidiViewport = {
            ...readViewport(),
            viewportWidthPx: width,
            viewportHeightPx: height,
        };

        ctx.fillStyle = d.colors.laneBackground;
        ctx.fillRect(0, 0, width, height);

        // 与卷帘同一份刻度、同一套设备像素落笔（见 drawLaneGrid）。
        drawLaneGrid(ctx, {
            ticks: d.ticks,
            scrollLeftPx: view.scrollLeftPx,
            widthPx: width,
            heightPx: height,
            dpr,
            color: d.colors.laneGrid,
        });

        const yFor = (velocity: number) => velocityValueToY(velocity, height);

        /*
         * 参考线：127 / 64 / 0 三档，只画横线不写数字（数字在读数气泡里）。
         *
         * 【为什么走 horizontalHairlineGeometry】`Math.round(y) + 0.5` 是"CSS 像素
         * 半格"的写法：dpr=1.5 时它落在 1.5 个物理像素上，线宽被抗锯齿摊成两行灰 ——
         * 与网格竖线（严格 1 物理像素）粗细不一致。这里与卷帘共用同一套落笔。
         */
        ctx.fillStyle = d.colors.laneGrid;
        for (const value of [127, 64, 0]) {
            const geometry = horizontalHairlineGeometry(yFor(value), 1, dpr);
            ctx.fillRect(0, geometry.top, width, geometry.height);
        }

        const notes = d.readNotes();
        for (const bar of velocityBarRects(notes, view)) {
            if (bar.x < -bar.width || bar.x > width) continue;
            /*
             * 【为什么柱高取组内**最大**力度】聚合柱代表多枚音符，画平均高度会让它
             * 看起来像"另一个值"；取最大值（最矮的那根柱的顶端）保证"柱子里至少有
             * 一枚音符的力度"这个事实成立。单柱柱就是它自己的力度。
             */
            let velocity = 0;
            let muted = true;
            let isSelected = false;
            for (const index of bar.indices) {
                const note = notes[index]!;
                velocity = Math.max(velocity, note.velocity);
                if (!note.muted) muted = false;
                if (selected.has(index)) isSelected = true;
            }
            const top = yFor(velocity);
            const bottom = yFor(0);
            ctx.fillStyle = muted
                ? d.colors.noteMutedFill
                : isSelected
                  ? d.colors.velocityBarSelected
                  : d.colors.velocityBar;
            /*
             * 柱子的左缘与宽度都按**设备像素**取整：只 `Math.round(x)` 是取整到
             * CSS 像素，dpr=1.5 时柱缘落在半格上，同一排柱子粗细不一。
             */
            const barLeft = deviceColumnLeftPx(bar.x, dpr, 1);
            const barWidth = wholeDevicePxLength(bar.width, dpr);
            ctx.fillRect(barLeft, top, barWidth, Math.max(1, bottom - top));
        }
    }, [readViewport]);

    /*
     * 【赋值与绘制必须在同一个 layout effect 里】见 MidiEditorNotesCanvas 的同名说明：
     * passive effect 里的赋值晚于 layout effect 里的绘制，画布就会永远读上一次提交的
     * 选中集合 / `colors`。力度行曾经也是这个写法。
     */
    React.useLayoutEffect(() => {
        dataRef.current = { ticks, readNotes, readSelected, colors };
        paint();
    });
    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-velocity-lane
            className="absolute inset-0 h-full w-full"
            style={{ touchAction: "none" }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onContextMenu={onContextMenu}
        />
    );
}
