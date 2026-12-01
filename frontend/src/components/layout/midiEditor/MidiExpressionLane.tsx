/**
 * 表情 lane（**只读**）。
 *
 * 一次只画一条曲线（弯音，或某一个 CC 号）：把 16 通道 × 128 控制器全叠在一根条上
 * 等于交给用户一张糊掉的图。编辑（画曲线）留给后续版本 —— 它需要一套"画线"手势
 * 与冲突规则，草率加进去只会让用户以为能画、实际画歪。
 */

import React from "react";

import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import { secToX, type MidiViewport } from "./midiViewport";

/** 表情源：弯音，或某一个控制器号。 */
export type MidiExpressionSource =
    | { readonly kind: "pitch_bend" }
    | { readonly kind: "control_change"; readonly controller: number };

const LANE_PADDING_PX = 6;

export function MidiExpressionLane({
    events,
    source,
    channel,
    colors,
    readViewport,
    subscribePaint,
    onPointerMove,
    onPointerLeave,
}: {
    events: readonly MidiExpressionEvent[];
    source: MidiExpressionSource;
    channel: number | null;
    colors: MidiEditorColors;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    /** 悬停读数（只读）：给出指针处那条曲线的值。 */
    onPointerMove?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave?: () => void;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const dataRef = React.useRef({ events, source, channel, colors });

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
        const view: MidiViewport = {
            ...readViewport(),
            viewportWidthPx: width,
            viewportHeightPx: height,
        };
        ctx.fillStyle = d.colors.laneBackground;
        ctx.fillRect(0, 0, width, height);

        const usable = Math.max(1, height - LANE_PADDING_PX * 2);
        const mid = LANE_PADDING_PX + usable / 2;
        ctx.strokeStyle = d.colors.laneGrid;
        ctx.lineWidth = 1;
        const baseY = d.source.kind === "pitch_bend" ? mid : height - LANE_PADDING_PX;
        ctx.beginPath();
        ctx.moveTo(0, Math.round(baseY) + 0.5);
        ctx.lineTo(width, Math.round(baseY) + 0.5);
        ctx.stroke();

        const matches = (event: MidiExpressionEvent): boolean => {
            if (d.channel != null && eventChannel(event) !== d.channel) return false;
            if (d.source.kind === "pitch_bend") return event.kind.type === "pitch_bend";
            return (
                event.kind.type === "control_change" &&
                event.kind.controller === d.source.controller
            );
        };

        if (d.source.kind === "pitch_bend") {
            ctx.strokeStyle = d.colors.expressionLine;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            let started = false;
            let carry: number | null = null;
            for (const event of d.events) {
                if (event.kind.type !== "pitch_bend") continue;
                if (d.channel != null && event.kind.channel !== d.channel) continue;
                const x = secToX(view, event.timeSec);
                const y = mid - (event.kind.value / 8192) * (usable / 2 - 3);
                if (x < 0) {
                    carry = y;
                    continue;
                }
                if (!started) {
                    ctx.moveTo(Math.min(x, 0), carry ?? y);
                    started = true;
                }
                if (x > width) break;
                ctx.lineTo(x, y);
            }
            if (started) ctx.stroke();
            return;
        }

        ctx.fillStyle = d.colors.expressionPoint;
        for (const event of d.events) {
            if (!matches(event)) continue;
            if (event.kind.type !== "control_change") continue;
            const x = secToX(view, event.timeSec);
            if (x < 0 || x > width) continue;
            const h = (event.kind.value / 127) * (usable - 2);
            ctx.fillRect(Math.round(x), height - LANE_PADDING_PX - h, 1.5, Math.max(1, h));
        }
    }, [readViewport]);

    /*
     * 【赋值与绘制必须在同一个 layout effect 里】见 MidiEditorNotesCanvas 的同名说明。
     * 这条 lane 的 `events` 直接来自快照（不是 ref），所以它更依赖这个顺序：
     * 分开写就等于永远画上一次提交的事件表。
     */
    React.useLayoutEffect(() => {
        dataRef.current = { events, source, channel, colors };
        paint();
    });
    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-expression-lane
            className="absolute inset-0 h-full w-full"
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            aria-hidden
        />
    );
}

/** 事件的通道（所有种类都带 channel）。 */
function eventChannel(event: MidiExpressionEvent): number | null {
    const kind = event.kind;
    return "channel" in kind ? kind.channel : null;
}
