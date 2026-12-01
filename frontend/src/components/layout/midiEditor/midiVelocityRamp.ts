/**
 * 力度"直线 / 渐变"（纯函数）。
 *
 * 起点值 → 终点值，区间内每枚选中音符按**起点时间**线性插值。与自由笔画
 * 互斥：由按下时的修饰键决定走哪条路径。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { normalizeIndices } from "./midiEditorState";

/** 线性插值后的力度表。 */
export function planVelocityRamp(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly fromSec: number;
    readonly toSec: number;
    readonly fromValue: number;
    readonly toValue: number;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.notes.length);
    if (indices.length === 0) return args.notes.slice();
    const fromSec = Number.isFinite(args.fromSec) ? args.fromSec : 0;
    const toSec = Number.isFinite(args.toSec) ? args.toSec : fromSec;
    const span = Math.abs(toSec - fromSec);
    const fromValue = Math.max(0, Math.min(127, Math.round(args.fromValue)));
    const toValue = Math.max(0, Math.min(127, Math.round(args.toValue)));
    const selected = new Set(indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const t =
            span < 1e-9
                ? 0
                : Math.max(0, Math.min(1, (note.startSec - fromSec) / (toSec - fromSec)));
        const velocity = Math.max(
            0,
            Math.min(127, Math.round(fromValue + (toValue - fromValue) * t)),
        );
        return { ...note, velocity };
    });
}
