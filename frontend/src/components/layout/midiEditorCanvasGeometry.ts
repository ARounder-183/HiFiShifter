import type { MidiNote } from "../../features/midiEditor/types";

export const MIDI_KEYBOARD_WIDTH = 48;
export const MIDI_RULER_HEIGHT = 24;

export interface MidiEditorView {
    width: number;
    height: number;
    pxPerSec: number;
    viewStartSec: number;
    pitchTop: number;
    semitones: number;
}

export function midiNoteRect(note: MidiNote, view: MidiEditorView, lengthSec: number) {
    const usable = Math.max(1, view.height - MIDI_RULER_HEIGHT);
    const rowHeight = usable / Math.max(1, view.semitones);
    const x = MIDI_KEYBOARD_WIDTH + (note.startSec - view.viewStartSec) * view.pxPerSec;
    const width = Math.max(2, (note.endSec - note.startSec) * view.pxPerSec);
    const y = MIDI_RULER_HEIGHT + (view.pitchTop - note.note - 1) * rowHeight;
    const maxX = MIDI_KEYBOARD_WIDTH + Math.max(0, lengthSec - view.viewStartSec) * view.pxPerSec;
    return {
        x,
        y,
        width: Math.min(width, Math.max(2, maxX - x + 2)),
        height: Math.max(3, rowHeight * 0.72),
        rowHeight,
    };
}

export function midiPitchAtY(view: MidiEditorView, y: number): number {
    const usable = Math.max(1, view.height - MIDI_RULER_HEIGHT);
    const rowHeight = usable / Math.max(1, view.semitones);
    return view.pitchTop - (y - MIDI_RULER_HEIGHT) / rowHeight;
}

export function midiTimeAtX(view: MidiEditorView, x: number): number {
    return Math.max(0, view.viewStartSec + (x - MIDI_KEYBOARD_WIDTH) / Math.max(1, view.pxPerSec));
}

/**
 * 参考波形切片（源域秒 + 每像素一列的 min/max）。
 *
 * 【为什么由面板算好再传进来】画布不该认识波形存储与预加载；它只负责把
 * 已经算好的包络画到正确的 x 上。
 */
export interface MidiWaveformSlice {
    min: Float32Array;
    max: Float32Array;
    dataStartSec: number;
    dataDurationSec: number;
}
