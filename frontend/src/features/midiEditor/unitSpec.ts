/**
 * MIDI 参数的**单位声明**（I32）：音乐参数用音乐时值，物理参数用秒。
 *
 * # 为什么需要
 *
 * 同一个对话框里混着三种单位而界面上看不出来：
 *
 * | 参数 | 改之前 | 应该 |
 * |---|---|---|
 * | 连奏「固定长度」 | 秒（0.5） | 音乐时值（1/8） |
 * | 人性化「时间范围」 | 毫秒（8） | 网格步长的百分比（15%） |
 * | 时间伸缩 | 百分比 | 百分比（比率不是时值，保留） |
 * | 力度 | 绝对值 | 绝对值（保留） |
 * | 量化强度 | 百分比 | 百分比（保留） |
 *
 * Tempo Map 在 4 秒从 120 变 60 之后，「固定 0.5 秒」与「固定 1/8 音符」是两个
 * 不同的结果，而对话框里看不出自己用的是哪一种。
 *
 * # 两条纪律
 *
 * 1. **提交值永远是单位的原生值**（音乐时值就是 `GridSize`，百分比就是 0..100），
 *    不在提交时换算 —— 否则 Tempo Map 一变，历史值就漂了；
 * 2. 换算只发生在**使用点**，并且用落点所在那一段的 `stepSecAt(sec)`（不是 0 秒的）。
 */
import type { GridSize } from "../session/sessionTypes";

/** 一个数值字段的单位。 */
export type MidiFieldUnit = "musical" | "seconds" | "percent" | "ratio" | "absolute";

/** 一个字段的完整声明（对话框按它选控件与写提示）。 */
export interface MidiFieldSpec {
    readonly unit: MidiFieldUnit;
    /** 音乐单位的取值（13 档，与 `MIDI_GRID_SIZE_CHOICES` 同一份）。 */
    readonly musical?: GridSize;
}

/** 秒 → "≈ 133 ms"（辅助读数：**只显示，不作为提交值**）。 */
export function formatSecondsHint(sec: number): string {
    const value = Number.isFinite(sec) ? Math.max(0, sec) : 0;
    if (value < 1) return `≈ ${Math.round(value * 1000)} ms`;
    return `≈ ${value.toFixed(2)} s`;
}

/**
 * 网格步长的百分比 → 秒。
 *
 * @param percent 0..100（提交值）。
 * @param stepSec 该落点所在段的网格步长（秒）。
 */
export function percentOfStepToSec(percent: number, stepSec: number): number {
    const safePercent = Number.isFinite(percent) ? Math.max(0, percent) : 0;
    const safeStep = Number.isFinite(stepSec) ? Math.max(0, stepSec) : 0;
    return (safePercent / 100) * safeStep;
}

/** 秒 → 网格步长的百分比（把旧值迁移到新单位时用）。 */
export function secToPercentOfStep(sec: number, stepSec: number): number {
    if (!(stepSec > 1e-9)) return 0;
    return Math.max(0, Math.min(100, ((Number.isFinite(sec) ? sec : 0) / stepSec) * 100));
}
