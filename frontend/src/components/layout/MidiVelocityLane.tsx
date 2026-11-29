import React from "react";
import { channelColor, type MidiNote } from "../../features/midiEditor/types";
import { MIDI_KEYBOARD_WIDTH, type MidiEditorView } from "./midiEditorCanvasGeometry";

interface Props {
    canvasRef: React.RefObject<HTMLCanvasElement | null>;
    view: MidiEditorView;
    notes: readonly MidiNote[];
    selection: ReadonlySet<number>;
    height: number;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerUp: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
}

export function MidiVelocityLane(props: Props) {
    const { canvasRef, view, notes, selection, height } = props;
    React.useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const dpr = window.devicePixelRatio || 1;
        const width = Math.max(1, view.width);
        if (
            canvas.width !== Math.round(width * dpr) ||
            canvas.height !== Math.round(height * dpr)
        ) {
            canvas.width = Math.round(width * dpr);
            canvas.height = Math.round(height * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = "rgba(0,0,0,0.18)";
        ctx.fillRect(0, 0, width, height);
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.beginPath();
        ctx.moveTo(0, 0.5);
        ctx.lineTo(width, 0.5);
        ctx.stroke();
        const top = 6;
        const usable = Math.max(1, height - 12);
        for (let index = 0; index < notes.length; index += 1) {
            const note = notes[index]!;
            const x = MIDI_KEYBOARD_WIDTH + (note.startSec - view.viewStartSec) * view.pxPerSec;
            if (x < MIDI_KEYBOARD_WIDTH - 2 || x > width + 2) continue;
            const barHeight = Math.max(1, usable * (note.velocity / 127));
            ctx.fillStyle = channelColor(note.channel);
            ctx.globalAlpha = selection.has(index) ? 1 : 0.62;
            ctx.fillRect(x, top + usable - barHeight, 3, barHeight);
            ctx.globalAlpha = 1;
        }
        ctx.fillStyle = "rgba(255,255,255,0.35)";
        ctx.font = "9px ui-sans-serif, system-ui";
        ctx.fillText("VEL", 4, height / 2);
    }, [canvasRef, height, notes, selection, view]);
    return (
        <canvas
            ref={canvasRef}
            className="absolute inset-0 h-full w-full touch-none"
            onPointerDown={props.onPointerDown}
            onPointerMove={props.onPointerMove}
            onPointerUp={props.onPointerUp}
            onPointerLeave={props.onPointerLeave}
        />
    );
}
