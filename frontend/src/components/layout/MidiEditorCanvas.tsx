import React from "react";
import type { ClipInfo } from "../../features/session/sessionTypes";
import { buildMidiGrid } from "../../features/midiEditor/midiEditorModel";
import {
    channelColor,
    isBlackKey,
    noteName,
    velocityAlpha,
    type MidiNote,
} from "../../features/midiEditor/types";
import {
    MIDI_KEYBOARD_WIDTH,
    MIDI_RULER_HEIGHT,
    midiNoteRect,
    type MidiEditorView,
    type MidiWaveformSlice,
} from "./midiEditorCanvasGeometry";

interface Props {
    canvasRef: React.RefObject<HTMLCanvasElement | null>;
    view: MidiEditorView;
    notes: readonly MidiNote[];
    /**
     * 其他 take 的音符（只读鬼影）。
     *
     * 画在真音符之下、透明度更低：用户看得到"同一位置的另一版"，
     * 但它不参与命中测试与选择 —— 看得见 ≠ 可点。
     */
    ghostNotes?: readonly MidiNote[];
    /** 试听通道掩码；被关掉的通道画得更淡（听到什么就看到什么）。 */
    audibleChannels?: number;
    /** 片段源媒体的参考波形（只有音频源才有）。 */
    waveform?: MidiWaveformSlice | null;
    selection: ReadonlySet<number>;
    clip: ClipInfo | null;
    lengthSec: number;
    gridSec: number;
    bpm: number;
    beatsPerBar: number;
    playheadSec: number | null;
    marquee: { x0: number; y0: number; x1: number; y1: number } | null;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerUp: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    onWheel: (event: React.WheelEvent<HTMLCanvasElement>) => void;
    onContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}

export function MidiEditorCanvas(props: Props) {
    const {
        canvasRef,
        view,
        notes,
        selection,
        clip,
        lengthSec,
        gridSec,
        bpm,
        beatsPerBar,
        playheadSec,
        marquee,
        ghostNotes,
        audibleChannels,
        waveform,
    } = props;
    const drawRef = React.useRef(props);
    drawRef.current = props;

    const paint = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const dpr = window.devicePixelRatio || 1;
        const width = Math.max(1, view.width);
        const height = Math.max(1, view.height);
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
        const border = color("--qt-border", "#3b414d");
        const muted = color("--qt-text-muted", "#7e8798");
        const accent = color("--qt-accent", "#4f8ef7");
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, width, height);
        const usable = Math.max(1, height - MIDI_RULER_HEIGHT);
        const rowHeight = usable / Math.max(1, view.semitones);
        const contentLeft = MIDI_KEYBOARD_WIDTH;
        const contentRight = width;
        // 音高行
        for (let row = 0; row <= view.semitones; row += 1) {
            const pitch = view.pitchTop - row - 1;
            const y = MIDI_RULER_HEIGHT + row * rowHeight;
            ctx.fillStyle = isBlackKey(pitch) ? "rgba(0,0,0,0.18)" : "rgba(255,255,255,0.012)";
            ctx.fillRect(contentLeft, y, contentRight - contentLeft, rowHeight);
        }
        // 网格线与标尺
        const grid = buildMidiGrid({
            bpm,
            beatsPerBar,
            endSec: view.viewStartSec + (width - contentLeft) / view.pxPerSec + 1,
            subdivision: Math.max(1, Math.round(60 / Math.max(1, bpm) / Math.max(1e-4, gridSec))),
        });
        ctx.font = "10px ui-sans-serif, system-ui";
        ctx.textBaseline = "middle";
        for (const point of grid) {
            const x = contentLeft + (point.sec - view.viewStartSec) * view.pxPerSec;
            if (x < contentLeft - 2 || x > width + 2) continue;
            ctx.strokeStyle = point.strong ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.055)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(Math.round(x) + 0.5, MIDI_RULER_HEIGHT);
            ctx.lineTo(Math.round(x) + 0.5, height);
            ctx.stroke();
            if (point.strong) {
                ctx.fillStyle = muted;
                ctx.fillText(`${point.bar}`, x + 3, MIDI_RULER_HEIGHT / 2);
            }
        }
        // 钢琴键盘
        ctx.fillStyle = panel;
        ctx.fillRect(0, 0, MIDI_KEYBOARD_WIDTH, height);
        for (let row = 0; row <= view.semitones; row += 1) {
            const pitch = view.pitchTop - row - 1;
            const y = MIDI_RULER_HEIGHT + row * rowHeight;
            ctx.fillStyle = isBlackKey(pitch) ? "#14171c" : "#d9dde5";
            ctx.fillRect(0, y, MIDI_KEYBOARD_WIDTH - 1, Math.max(1, rowHeight - 0.5));
            if (rowHeight >= 9 && Number.isInteger(pitch)) {
                ctx.fillStyle = isBlackKey(pitch) ? "#b9c0cc" : "#38404d";
                ctx.fillText(noteName(pitch), 4, y + rowHeight / 2);
            }
        }
        ctx.strokeStyle = border;
        ctx.beginPath();
        ctx.moveTo(0.5, 0);
        ctx.lineTo(0.5, height);
        ctx.moveTo(MIDI_KEYBOARD_WIDTH + 0.5, 0);
        ctx.lineTo(MIDI_KEYBOARD_WIDTH + 0.5, height);
        ctx.moveTo(0, MIDI_RULER_HEIGHT + 0.5);
        ctx.lineTo(width, MIDI_RULER_HEIGHT + 0.5);
        ctx.stroke();
        // Clip 消费窗口遮罩
        if (clip) {
            const start = Math.max(0, clip.sourceStartSec);
            const end = Math.max(start, clip.sourceEndSec > 0 ? clip.sourceEndSec : lengthSec);
            const left = contentLeft + (start - view.viewStartSec) * view.pxPerSec;
            const right = contentLeft + (end - view.viewStartSec) * view.pxPerSec;
            ctx.fillStyle = "rgba(255,255,255,0.035)";
            if (left > contentLeft)
                ctx.fillRect(
                    contentLeft,
                    MIDI_RULER_HEIGHT,
                    Math.max(0, left - contentLeft),
                    usable,
                );
            if (right < width)
                ctx.fillRect(right, MIDI_RULER_HEIGHT, Math.max(0, width - right), usable);
        }
        // 播放头
        if (playheadSec != null && clip) {
            const rate = clip.playbackRate > 1e-6 ? clip.playbackRate : 1;
            const local = playheadSec - clip.startSec;
            if (local >= -1e-9 && local <= clip.lengthSec + 1e-9) {
                const source = clip.reversed
                    ? clip.sourceEndSec - local * rate
                    : clip.sourceStartSec + local * rate;
                const x = contentLeft + (source - view.viewStartSec) * view.pxPerSec;
                if (x >= contentLeft && x <= width) {
                    ctx.strokeStyle = accent;
                    ctx.lineWidth = 1.5;
                    ctx.beginPath();
                    ctx.moveTo(x, MIDI_RULER_HEIGHT);
                    ctx.lineTo(x, height);
                    ctx.stroke();
                }
            }
        }
        // 参考波形：垫在最底层，让人声的起伏与音符对齐着看
        if (waveform && waveform.min.length > 0 && waveform.dataDurationSec > 1e-9) {
            const center = MIDI_RULER_HEIGHT + usable / 2;
            const half = Math.max(1, usable / 2 - 2);
            const count = waveform.min.length;
            ctx.fillStyle = "rgba(126,135,152,0.30)";
            for (let index = 0; index < count; index += 1) {
                const sec = waveform.dataStartSec + (index / count) * waveform.dataDurationSec;
                const x = contentLeft + (sec - view.viewStartSec) * view.pxPerSec;
                if (x < contentLeft || x > width) continue;
                const top = center - (waveform.max[index] ?? 0) * half;
                const bottom = center - (waveform.min[index] ?? 0) * half;
                ctx.fillRect(Math.round(x), top, 1, Math.max(1, bottom - top));
            }
        }
        // 鬼影音符（其他 take）：先画，压在真音符下面
        if (ghostNotes && ghostNotes.length > 0) {
            for (const note of ghostNotes) {
                const rect = midiNoteRect(note, view, lengthSec);
                if (rect.x + rect.width < contentLeft || rect.x > width) continue;
                ctx.globalAlpha = 0.18;
                ctx.fillStyle = channelColor(note.channel);
                const radius = Math.min(4, rect.height / 2);
                ctx.beginPath();
                ctx.roundRect(rect.x, rect.y, rect.width, rect.height, radius);
                ctx.fill();
            }
            ctx.globalAlpha = 1;
        }
        // 音符
        for (let index = 0; index < notes.length; index += 1) {
            const note = notes[index]!;
            const rect = midiNoteRect(note, view, lengthSec);
            if (rect.x + rect.width < contentLeft || rect.x > width) continue;
            const selected = selection.has(index);
            const audible =
                audibleChannels == null ||
                note.channel >= 16 ||
                (audibleChannels & (1 << note.channel)) !== 0;
            const alpha = note.muted ? 0.32 : velocityAlpha(note.velocity);
            ctx.globalAlpha = audible ? alpha : alpha * 0.35;
            ctx.fillStyle = note.muted ? "#6b7280" : channelColor(note.channel);
            const radius = Math.min(4, rect.height / 2);
            ctx.beginPath();
            ctx.roundRect(rect.x, rect.y, rect.width, rect.height, radius);
            ctx.fill();
            if (note.muted) {
                ctx.globalAlpha = 0.75;
                ctx.strokeStyle = "#9aa3b2";
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(rect.x + 2, rect.y + rect.height - 1);
                ctx.lineTo(rect.x + rect.width - 2, rect.y + 1);
                ctx.stroke();
            }
            ctx.globalAlpha = 1;
            if (selected) {
                ctx.strokeStyle = accent;
                ctx.lineWidth = 1.6;
                ctx.strokeRect(
                    rect.x + 0.5,
                    rect.y + 0.5,
                    Math.max(1, rect.width - 1),
                    Math.max(1, rect.height - 1),
                );
            }
        }
        // 框选
        if (marquee) {
            const x = Math.min(marquee.x0, marquee.x1);
            const y = Math.min(marquee.y0, marquee.y1);
            const w = Math.abs(marquee.x1 - marquee.x0);
            const h = Math.abs(marquee.y1 - marquee.y0);
            ctx.fillStyle = "rgba(79,142,247,0.14)";
            ctx.fillRect(x, y, w, h);
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 0.5, y + 0.5, w, h);
        }
    }, [
        audibleChannels,
        bpm,
        beatsPerBar,
        canvasRef,
        clip,
        ghostNotes,
        gridSec,
        waveform,
        lengthSec,
        marquee,
        notes,
        playheadSec,
        selection,
        view,
    ]);

    React.useEffect(() => {
        paint();
    }, [paint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-surface="midiEditor"
            className="absolute inset-0 h-full w-full touch-none select-none"
            style={{ cursor: "crosshair" }}
            onPointerDown={props.onPointerDown}
            onPointerMove={props.onPointerMove}
            onPointerUp={props.onPointerUp}
            onPointerLeave={props.onPointerLeave}
            onDoubleClick={props.onDoubleClick}
            onWheel={props.onWheel}
            onContextMenu={props.onContextMenu}
        />
    );
}
