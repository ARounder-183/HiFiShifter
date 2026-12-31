/**
 * 选区时间伸缩（纯函数）。
 *
 * 锚点决定"哪一端不动"：起点 / 终点 / 中心。按比例缩放每个音符相对锚点的
 * 起止距离；结果保持每个音符的最小长度，并夹在 0 之后。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { minNoteLengthSec, normalizeIndices } from "./midiEditorState";

/** 伸缩锚点。 */
export type MidiTimeStretchAnchor = "start" | "end" | "center";

/** 合法的锚点清单（持久化 / 菜单校验共用）。 */
export const MIDI_TIME_STRETCH_ANCHORS: readonly MidiTimeStretchAnchor[] = [
    "start",
    "end",
    "center",
];

export function isMidiTimeStretchAnchor(value: unknown): value is MidiTimeStretchAnchor {
    return (
        typeof value === "string" &&
        (MIDI_TIME_STRETCH_ANCHORS as readonly string[]).includes(value)
    );
}

/**
 * 按比例伸缩选区。
 *
 * @returns 新数组；没有可伸缩的音符时返回 `null`。
 */
export function stretchNotes(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    /** 10%–400%（0.1–4）。非法值按 1 处理。 */
    readonly factor: number;
    readonly anchor: MidiTimeStretchAnchor;
    /** 锚点处的网格步长（兼容旧调用方）。 */
    readonly gridSec: number;
    /**
     * 锚点处的最小长度（秒）。
     *
     * 【为什么优先于 gridSec】Tempo Map 下同一音乐时值在不同秒处长度不同：
     * 4 秒前 1/16 = 0.25s、4 秒后 = 0.5s。调用方拿**锚点所在位置**的步长算
     * 最小长度；传 `gridSec` 一个常数会把后段的最小长度按前段算。
     */
    readonly minLengthSecAt?: (atSec: number) => number;
}): MidiNote[] | null {
    const indices = normalizeIndices(args.indices, args.notes.length);
    if (indices.length === 0) return null;
    const factor =
        Number.isFinite(args.factor) && args.factor >= 0.1 && args.factor <= 4 ? args.factor : 1;
    if (Math.abs(factor - 1) < 1e-9) return args.notes.slice();

    let minStart = Number.POSITIVE_INFINITY;
    let maxEnd = Number.NEGATIVE_INFINITY;
    for (const index of indices) {
        const note = args.notes[index];
        if (!note) continue;
        minStart = Math.min(minStart, note.startSec);
        maxEnd = Math.max(maxEnd, note.endSec);
    }
    if (!Number.isFinite(minStart) || !Number.isFinite(maxEnd)) return null;
    const anchorSec =
        args.anchor === "start"
            ? minStart
            : args.anchor === "end"
              ? maxEnd
              : (minStart + maxEnd) / 2;
    const minLength =
        args.minLengthSecAt != null
            ? Math.max(0.005, args.minLengthSecAt(anchorSec))
            : minNoteLengthSec(args.gridSec);
    const selected = new Set(indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const startSec = Math.max(0, anchorSec + (note.startSec - anchorSec) * factor);
        const endSec = Math.max(
            startSec + minLength,
            anchorSec + (note.endSec - anchorSec) * factor,
        );
        return { ...note, startSec, endSec };
    });
}
