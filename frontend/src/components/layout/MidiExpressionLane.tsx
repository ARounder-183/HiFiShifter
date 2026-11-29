import React from "react";
import type { MidiExpressionEvent } from "../../features/midiEditor/types";
import { MIDI_KEYBOARD_WIDTH, type MidiEditorView } from "./midiEditorCanvasGeometry";

/**
 * 表情源：弯音，或某一个控制器号。
 *
 * 【为什么只让选一个源】把 16 个通道 × 128 个控制器全画在同一根条上，等于把
 * 一张糊掉的图交给用户。一次看一条曲线，才读得出"这里有个渐强"。
 */
export type MidiExpressionSource =
    { kind: "pitch_bend" } | { kind: "control_change"; controller: number };

interface Props {
    canvasRef: React.RefObject<HTMLCanvasElement | null>;
    view: MidiEditorView;
    expression: readonly MidiExpressionEvent[];
    source: MidiExpressionSource;
    /** null = 全部通道。 */
    channel: number | null;
    height: number;
}

/**
 * 只读表情条（CC / 弯音）。
 *
 * 【为什么只读】这一版的编辑入口是音符；表情事件的编辑要配一套"画曲线"的手势
 * 与冲突规则，草率加进去只会让用户以为能画、实际画歪。先让它**看得见**，
 * 编辑留给后续版本。
 */
export function MidiExpressionLane(props: Props) {
    const drawRef = React.useRef(props);
    drawRef.current = props;

    const paint = React.useCallback(() => {
        const canvas = props.canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const dpr = window.devicePixelRatio || 1;
        const width = Math.max(1, props.view.width);
        const height = Math.max(1, props.height);
        if (
            canvas.width !== Math.round(width * dpr) ||
            canvas.height !== Math.round(height * dpr)
        ) {
            canvas.width = Math.round(width * dpr);
            canvas.height = Math.round(height * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const css = getComputedStyle(canvas);
        const color = (name: string, fallback: string) =>
            css.getPropertyValue(name).trim() || fallback;
        const bg = color("--qt-graph-bg", "#1c1f24");
        const panel = color("--qt-window", "#252932");
        const muted = color("--qt-text-muted", "#7e8798");
        const accent = color("--qt-accent", "#4f8ef7");

        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, width, height);
        ctx.fillStyle = panel;
        ctx.fillRect(0, 0, MIDI_KEYBOARD_WIDTH, height);
        ctx.fillStyle = muted;
        ctx.font = "10px ui-sans-serif, system-ui";
        ctx.textBaseline = "middle";
        const label =
            props.source.kind === "pitch_bend" ? "PB" : "CC " + String(props.source.controller);
        ctx.fillText(label, 6, height / 2);

        const contentLeft = MIDI_KEYBOARD_WIDTH;
        const usable = Math.max(1, height - 6);
        const mid = height / 2;
        // 基线：弯音画 0 线，CC 画底边
        ctx.strokeStyle = "rgba(255,255,255,0.10)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        const baseY = props.source.kind === "pitch_bend" ? mid : height - 3;
        ctx.moveTo(contentLeft, baseY + 0.5);
        ctx.lineTo(width, baseY + 0.5);
        ctx.stroke();

        const xFor = (timeSec: number) =>
            contentLeft + (timeSec - props.view.viewStartSec) * props.view.pxPerSec;
        const visible = props.expression.filter((event) => {
            if (props.channel != null && !eventMatchesChannel(event, props.channel)) return false;
            return eventMatchesSource(event, props.source);
        });
        if (visible.length === 0) return;

        if (props.source.kind === "pitch_bend") {
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            let started = false;
            // 视口左侧之外的最后一个事件决定进入视口时的高度，否则线会从中间凭空开始。
            for (const event of props.expression) {
                if (event.kind.type !== "pitch_bend") continue;
                if (props.channel != null && event.kind.channel !== props.channel) continue;
                const x = xFor(event.timeSec);
                if (x < contentLeft) {
                    const y = mid - (event.kind.value / 8192) * (usable / 2 - 3);
                    ctx.moveTo(contentLeft, y);
                    started = true;
                    continue;
                }
                break;
            }
            for (const event of visible) {
                if (event.kind.type !== "pitch_bend") continue;
                const x = xFor(event.timeSec);
                if (x > width) break;
                const y = mid - (event.kind.value / 8192) * (usable / 2 - 3);
                if (!started) {
                    ctx.moveTo(x, y);
                    started = true;
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.stroke();
            return;
        }

        ctx.fillStyle = accent;
        for (const event of visible) {
            if (event.kind.type !== "control_change") continue;
            const x = xFor(event.timeSec);
            if (x < contentLeft || x > width) continue;
            const h = (event.kind.value / 127) * (usable - 4);
            ctx.fillRect(Math.round(x), height - 3 - h, 1.5, h);
        }
    }, [props]);

    React.useEffect(() => {
        paint();
    }, [paint]);

    return (
        <canvas
            ref={props.canvasRef}
            className="block"
            style={{ width: props.view.width, height: props.height }}
        />
    );
}

function eventMatchesSource(event: MidiExpressionEvent, source: MidiExpressionSource): boolean {
    if (source.kind === "pitch_bend") return event.kind.type === "pitch_bend";
    return event.kind.type === "control_change" && event.kind.controller === source.controller;
}

function eventMatchesChannel(event: MidiExpressionEvent, channel: number): boolean {
    const kind = event.kind;
    if (kind.type === "sys_ex" || kind.type === "meta") return false;
    return kind.channel === channel;
}
