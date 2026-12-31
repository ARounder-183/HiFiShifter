/**
 * 量化的**落点预览**（F-02）。
 *
 * # 为什么量化需要预览
 *
 * 量化是一次**批量写入**：12 枚音符同时换位置，而其中任意一枚都可能落在用户没
 * 预期的地方（Swing、Tempo Map 变化点附近、或"两端"模式把短音符拉成负长度）。
 * 提交之后用户看到的是"整段变了"，但看不出**哪几枚**变了、变成了什么样。
 *
 * # 为什么它必须复用 `quantizeNotesLocal`
 *
 * 预览若自己算一遍 `snapSec`，就必然在某次修改（换网格、加 Swing、改强度）之后
 * 与真正的提交分叉 —— 而"预览说会到这里、提交后却到了那里"比没有预览更糟。
 * 本模块**调用**同一个函数，然后只做一件事：把"没有移动的音符"筛掉。
 *
 * # 为什么不移动的音符也要留在结果里
 *
 * 留在结果里会让画布为每一枚选中的音符画一个与自身重合的框 —— 满屏强调，等于
 * 什么都没强调。筛掉之后，剩下的恰好是"这次量化真的会动的那几枚"。
 */
import type { MidiNote } from "./types";
import type { MidiMusicalGrid } from "./musicalGrid";
import { quantizeNotesLocal } from "./midiEditorModel";

/** 一次量化预览里**会移动**的一枚音符。 */
export interface QuantizePreviewMove {
    /** 目标起点（源域秒）。 */
    readonly startSec: number;
    /** 目标终点（源域秒）。 */
    readonly endSec: number;
    /** 音高（画框用）。 */
    readonly note: number;
    /** 原起点（画"从哪里来"的连线用）。 */
    readonly fromStartSec: number;
    /** 原终点。 */
    readonly fromEndSec: number;
}

/** 位移小于这个量（秒）就不算"会移动"（浮点噪声不是移动）。 */
const MOVE_EPS_SEC = 1e-6;

/**
 * 规划一次量化预览。
 *
 * @returns 会移动的音符（可能为空数组 —— 空表示"这次量化什么都不改"）。
 */
export function planQuantizePreview(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly grid: MidiMusicalGrid;
    /** 0..1（对话框里是 0..100 的百分比）。 */
    readonly strength: number;
    readonly target: "start" | "end" | "both";
}): readonly QuantizePreviewMove[] {
    if (args.indices.length === 0) return [];
    const quantized = quantizeNotesLocal({
        notes: args.notes,
        indices: args.indices,
        grid: args.grid,
        strength: args.strength,
        target: args.target,
    });
    const out: QuantizePreviewMove[] = [];
    for (const index of args.indices) {
        const before = args.notes[index];
        const after = quantized[index];
        if (!before || !after) continue;
        if (
            Math.abs(before.startSec - after.startSec) < MOVE_EPS_SEC &&
            Math.abs(before.endSec - after.endSec) < MOVE_EPS_SEC
        ) {
            continue;
        }
        out.push({
            startSec: after.startSec,
            endSec: after.endSec,
            note: after.note,
            fromStartSec: before.startSec,
            fromEndSec: before.endSec,
        });
    }
    return out;
}
