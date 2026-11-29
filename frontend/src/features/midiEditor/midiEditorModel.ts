import type { ClipInfo } from "../session/sessionTypes";
import { clampPitch, type MidiNote } from "./types";

export interface MidiGridPoint {
    bar: number;
    beat: number;
    sec: number;
    strong: boolean;
}

/** 工程秒 → 小节/拍网格点（仅用于编辑器标尺与网格线）。 */
export function buildMidiGrid(args: {
    bpm: number;
    beatsPerBar: number;
    endSec: number;
    subdivision?: number;
}): MidiGridPoint[] {
    const bpm = Number.isFinite(args.bpm) && args.bpm > 1 ? args.bpm : 120;
    const beatsPerBar = Math.max(1, Math.round(args.beatsPerBar || 4));
    const subdivision = Math.max(1, args.subdivision ?? 4);
    const beatSec = 60 / bpm;
    const stepSec = beatSec / subdivision;
    const out: MidiGridPoint[] = [];
    const total = Math.max(0, args.endSec);
    for (let index = 0; index * stepSec <= total + 1e-9; index += 1) {
        const sec = index * stepSec;
        const beatIndex = index / subdivision;
        out.push({
            bar: Math.floor(beatIndex / beatsPerBar) + 1,
            beat: (beatIndex % beatsPerBar) + 1,
            sec,
            strong: index % (subdivision * beatsPerBar) === 0,
        });
    }
    return out;
}

export function snapSec(value: number, gridSec: number): number {
    if (!Number.isFinite(value) || !Number.isFinite(gridSec) || gridSec <= 1e-9)
        return Math.max(0, value);
    return Math.max(0, Math.round(value / gridSec) * gridSec);
}

export function gridSecFor(bpm: number, grid: string): number {
    const match = /^1\/(\d+)([dt]?)$/.exec(grid);
    const denominator = match ? Number(match[1]) : 4;
    const beat = 60 / (Number.isFinite(bpm) && bpm > 1 ? bpm : 120);
    const base = beat * (4 / Math.max(1, denominator));
    if (match?.[2] === "d") return base * 1.5;
    if (match?.[2] === "t") return base * (2 / 3);
    return base;
}

export function noteAtPitch(note: MidiNote, pitch: number): boolean {
    return Math.floor(note.note) === Math.floor(pitch);
}

export function hitTestNote(args: {
    notes: readonly MidiNote[];
    timeSec: number;
    pitch: number;
    pxPerSec: number;
    rowHeight: number;
    toleranceSec?: number;
}): { index: number; edge: "left" | "right" | null } | null {
    const tolerance = Math.max(0, args.toleranceSec ?? 0);
    const edgePx = 5;
    for (let index = args.notes.length - 1; index >= 0; index -= 1) {
        const note = args.notes[index]!;
        if (!noteAtPitch(note, args.pitch)) continue;
        const left = note.startSec - tolerance;
        const right = note.endSec + tolerance;
        if (args.timeSec < left || args.timeSec > right) continue;
        const edgeSec = edgePx / Math.max(1, args.pxPerSec);
        if (args.timeSec <= note.startSec + edgeSec) return { index, edge: "left" };
        if (args.timeSec >= note.endSec - edgeSec) return { index, edge: "right" };
        return { index, edge: null };
    }
    return null;
}

export function moveNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    deltaSec: number,
    deltaPitch: number,
): MidiNote[] {
    const selected = new Set(indices);
    return notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const start = Math.max(0, note.startSec + deltaSec);
        return {
            ...note,
            startSec: start,
            endSec: Math.max(start + 1e-4, note.endSec + deltaSec),
            note: clampPitch(note.note + deltaPitch),
        };
    });
}

export function resizeNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    edge: "left" | "right",
    deltaSec: number,
): MidiNote[] {
    const selected = new Set(indices);
    return notes.map((note, index) => {
        if (!selected.has(index)) return note;
        if (edge === "left") {
            const start = Math.max(0, Math.min(note.endSec - 1e-4, note.startSec + deltaSec));
            return { ...note, startSec: start };
        }
        return { ...note, endSec: Math.max(note.startSec + 1e-4, note.endSec + deltaSec) };
    });
}

export function createNote(args: {
    startSec: number;
    pitch: number;
    gridSec: number;
    velocity?: number;
    channel?: number;
}): MidiNote {
    const start = snapSec(args.startSec, args.gridSec);
    return {
        startSec: start,
        endSec: start + Math.max(1e-3, args.gridSec),
        note: clampPitch(Math.round(args.pitch)),
        velocity: args.velocity ?? 100,
        channel: args.channel ?? 0,
        muted: false,
        releaseVelocity: 0,
    };
}

export function quantizeNotesLocal(args: {
    notes: readonly MidiNote[];
    indices: readonly number[];
    gridSec: number;
    strength: number;
    target: "start" | "end" | "both";
}): MidiNote[] {
    const selected = new Set(args.indices);
    const strength = Math.max(0, Math.min(1, args.strength));
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const start =
            args.target === "end"
                ? note.startSec
                : note.startSec + (snapSec(note.startSec, args.gridSec) - note.startSec) * strength;
        const end =
            args.target === "start"
                ? note.endSec
                : note.endSec + (snapSec(note.endSec, args.gridSec) - note.endSec) * strength;
        return {
            ...note,
            startSec: Math.max(0, start),
            endSec: Math.max(Math.max(0, start) + 1e-4, end),
        };
    });
}

export function transposeNotesLocal(
    notes: readonly MidiNote[],
    indices: readonly number[],
    semitones: number,
): MidiNote[] | null {
    const selected = new Set(indices);
    for (const index of selected) {
        const value = notes[index]!.note + semitones;
        if (value < 0 || value > 127) return null;
    }
    return notes.map((note, index) =>
        selected.has(index) ? { ...note, note: note.note + semitones } : note,
    );
}

export function legatoNotesLocal(args: {
    notes: readonly MidiNote[];
    indices: readonly number[];
    mode: "next" | "overlap" | "fixed";
    overlapSec: number;
    fixedSec: number;
}): MidiNote[] {
    const starts = args.notes.map((note) => note.startSec).sort((a, b) => a - b);
    const selected = new Set(args.indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        if (args.mode === "fixed")
            return { ...note, endSec: note.startSec + Math.max(1e-3, args.fixedSec) };
        const next = starts.find((value) => value > note.startSec + 1e-9);
        if (next == null) return note;
        const end = args.mode === "overlap" ? next + Math.max(0, args.overlapSec) : next;
        return { ...note, endSec: Math.max(note.startSec + 1e-4, end) };
    });
}

/** 当前 Clip 实际消费的源域窗口（用于编辑器遮罩）。 */
export function clipSourceWindow(clip: ClipInfo): { startSec: number; endSec: number } {
    const rate =
        Number.isFinite(clip.playbackRate) && clip.playbackRate > 1e-6 ? clip.playbackRate : 1;
    const end =
        Number.isFinite(clip.sourceEndSec) && clip.sourceEndSec > 0
            ? clip.sourceEndSec
            : clip.lengthSec * rate;
    const start = clip.reversed ? end - clip.lengthSec * rate : clip.sourceStartSec;
    return { startSec: Math.max(0, start), endSec: Math.max(0, end) };
}

/** 工程时间 → 源域时间（与 midi_preview.rs 同一套窗口公式；失败返回 null）。 */
export function projectToSource(clip: ClipInfo, projectSec: number): number | null {
    if (!Number.isFinite(projectSec)) return null;
    const rate =
        Number.isFinite(clip.playbackRate) && clip.playbackRate > 1e-6 ? clip.playbackRate : 1;
    const local = projectSec - clip.startSec;
    if (local < -1e-9 || local > clip.lengthSec + 1e-9) return null;
    const window = clipSourceWindow(clip);
    const span = Math.max(0, window.endSec - window.startSec);
    if (span <= 1e-9) return null;
    if (clip.loopEnabled) {
        const cycle = Math.max(
            1e-6,
            Math.min(
                span,
                clip.loopPeriodSec && clip.loopPeriodSec > 0 ? clip.loopPeriodSec : span,
            ),
        );
        const offset = ((local % cycle) + cycle) % cycle;
        return clip.reversed ? window.endSec - offset * rate : window.startSec + offset * rate;
    }
    const offset = local * rate;
    return clip.reversed ? window.endSec - offset : window.startSec + offset;
}

export function noteDurationText(startSec: number, endSec: number): string {
    return `${Math.max(0, endSec - startSec).toFixed(3)}s`;
}
