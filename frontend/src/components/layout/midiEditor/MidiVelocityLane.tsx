/**
 * 力度 lane（可写）。
 *
 * 柱子位置取音符**起点**的 `secToX`（与卷帘同一投影），因此横向滚动、缩放、
 * 改变行高都不会让柱子与音符错位。柱宽 3px 是刻意的：再宽会在密集和弦上糊成一片。
 *
 * 拖动改力度由面板模型处理（窗口级手势），本组件只负责画与"按下"。
 */

import React from "react";

import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import { secToX, type MidiViewport } from "./midiViewport";

/** 柱子宽度（CSS px）。 */
const BAR_WIDTH_PX = 3;
/** 上下留白（顶部给 127 的柱子、底部给 0 的柱子）。 */
const LANE_PADDING_PX = 6;

export function MidiVelocityLane({
    readNotes,
    readSelected,
    colors,
    readViewport,
    subscribePaint,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
}: {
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
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const dataRef = React.useRef({ readNotes, readSelected, colors });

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

        const usable = Math.max(1, height - LANE_PADDING_PX * 2);
        const yFor = (velocity: number) =>
            LANE_PADDING_PX + (1 - Math.max(0, Math.min(127, velocity)) / 127) * usable;

        // 参考线：127 / 64 / 0 三档，只画横线不写数字（数字在读数气泡里）。
        ctx.strokeStyle = d.colors.laneGrid;
        ctx.lineWidth = 1;
        for (const value of [127, 64, 0]) {
            const y = Math.round(yFor(value)) + 0.5;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
        }

        const notes = d.readNotes();
        for (let index = 0; index < notes.length; index += 1) {
            const note = notes[index]!;
            const x = secToX(view, note.startSec);
            if (x < -BAR_WIDTH_PX || x > width) continue;
            const isSelected = selected.has(index);
            const top = yFor(note.velocity);
            const bottom = yFor(0);
            ctx.fillStyle = note.muted
                ? d.colors.noteMutedFill
                : isSelected
                  ? d.colors.velocityBarSelected
                  : d.colors.velocityBar;
            ctx.fillRect(Math.round(x), top, BAR_WIDTH_PX, Math.max(1, bottom - top));
        }
    }, [readViewport]);

    /*
     * 【赋值与绘制必须在同一个 layout effect 里】见 MidiEditorNotesCanvas 的同名说明：
     * passive effect 里的赋值晚于 layout effect 里的绘制，画布就会永远读上一次提交的
     * 选中集合 / `colors`。力度行曾经也是这个写法。
     */
    React.useLayoutEffect(() => {
        dataRef.current = { readNotes, readSelected, colors };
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
        />
    );
}
