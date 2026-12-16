import { clampNoteVelocity, MIDI_NOTE_VELOCITY_MAX } from "../../../features/midiEditor/clamps";
/**
 * 力度"直线 / 渐变"（纯函数）。
 *
 * 起点值 → 终点值，区间内每枚选中音符按**起点时间**插值。与自由笔画互斥：由按下
 * 时的修饰键决定走哪条路径。
 *
 * # 三种曲线（M-04）
 *
 * | 曲线 | 形状 | 什么时候用 |
 * |---|---|---|
 * | `linear` | `t` | 默认。用户画一条直线，得到一条直线 |
 * | `ease` | `t²(3−2t)`（smoothstep） | 两头平、中间快 —— 音乐里的渐强几乎总是这样 |
 * | `random` | 线性 + 确定性抖动 | "别太机械"，但**可复现**：同一批音符、同一种子，永远同一个结果 |
 *
 * 【为什么随机用种子而不是 `Math.random`】人性化已经用了一颗确定性种子
 * （`MIDI_HUMANIZE_SEED`）；这里复用同一颗。用户撤销再重做、或在另一台机器上打开
 * 同一个工程，看到的必须是同一组力度。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { MIDI_HUMANIZE_SEED, normalizeIndices } from "./midiEditorState";

/** 力度曲线类型。 */
export type MidiVelocityCurve = "linear" | "ease" | "random";

/** 全部曲线（UI 与归一化共用同一份）。 */
export const MIDI_VELOCITY_CURVES: readonly MidiVelocityCurve[] = ["linear", "ease", "random"];

/** 把任意输入折成合法曲线（坏值 → 线性）。 */
export function normalizeVelocityCurve(value: unknown): MidiVelocityCurve {
    return value === "ease" || value === "random" ? value : "linear";
}

/**
 * 确定性噪声：`[-1, 1)`，同 `(seed, index, salt)` 永远同一个值。
 *
 * 与 `midiEditorState` 的人性化用同一条公式 —— 两处各写一份会让"同一个种子"
 * 在两条命令里给出不同的抖动。
 */
function noise(seed: number, index: number, salt: number): number {
    const x = Math.sin((seed + index * 12.9898 + salt * 78.233) * 43758.5453) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
}

/** 曲线形状：把 `t` 折成插值系数。 */
function shapeOf(curve: MidiVelocityCurve, t: number): number {
    const clamped = Math.max(0, Math.min(1, t));
    if (curve === "ease") return clamped * clamped * (3 - 2 * clamped);
    return clamped;
}

/** 插值后的力度表。 */
export function planVelocityRamp(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly fromSec: number;
    readonly toSec: number;
    readonly fromValue: number;
    readonly toValue: number;
    /** 曲线类型（缺省线性）。 */
    readonly curve?: MidiVelocityCurve;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.notes.length);
    if (indices.length === 0) return args.notes.slice();
    const fromSec = Number.isFinite(args.fromSec) ? args.fromSec : 0;
    const toSec = Number.isFinite(args.toSec) ? args.toSec : fromSec;
    const span = Math.abs(toSec - fromSec);
    const fromValue = clampNoteVelocity(args.fromValue);
    const toValue = clampNoteVelocity(args.toValue);
    const curve = normalizeVelocityCurve(args.curve);
    const selected = new Set(indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const t =
            span < 1e-9
                ? 0
                : Math.max(0, Math.min(1, (note.startSec - fromSec) / (toSec - fromSec)));
        let shaped = shapeOf(curve, t);
        if (curve === "random") {
            // 抖动幅度取"这一段跨度的 12%"：它跟着用户画的方向走，不会把
            // 渐强变成噪声墙；端点不抖（首尾必须等于用户填的两个值）。
            const jitter = noise(MIDI_HUMANIZE_SEED, index, 0x5eed) * 0.12;
            const edge = Math.min(1, Math.min(t, 1 - t) * 6);
            shaped = Math.max(0, Math.min(1, shaped + jitter * edge));
        }
        const velocity = Math.min(
            MIDI_NOTE_VELOCITY_MAX,
            Math.round(fromValue + (toValue - fromValue) * shaped),
        );
        return { ...note, velocity };
    });
}
