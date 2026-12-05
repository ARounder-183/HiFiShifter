/**
 * MIDI 音符预览的**分辨率几何**：occurrences → blocks / grid / profile。
 *
 * # 三个真值，各来自一个模块
 *
 * | 量 | 唯一来源 |
 * |---|---|
 * | 音高 → y（行边界 / 块高 / 行心） | `projection/pitchLattice`（I41 / I42 / I43） |
 * | 时间 → 列（一列 = 一个物理像素） | `projection/previewWindow`（I44 / I45） |
 * | 逐枚 / 栅格 / 轮廓 | `projection/lodHysteresis`（I46） |
 *
 * 本模块**只做组合**：把 occurrence 摆到格上，产出三种形态之一。任何一条纵向或
 * 横向公式再出现在这里，就说明又长出了第二份真值。
 *
 * # 为什么输出是 clip 局部坐标
 *
 * 窗口（`PreviewWindow`）只决定**分辨率**，不改变坐标原点：所有 `leftPx` 仍然以
 * 片段左缘为 0。这样消费方的 `clipLeftPx + leftPx` 一个都不用改，而"窗口化"
 * 只体现为"这一次只算可见的那一段"。窗口左缘已经落在设备像素边界上，所以
 * `window.leftPx + column * columnCssPx` 与"全局设备列"逐格对齐 —— 滚动不会
 * 改变量化相位。
 *
 * # 旧的纵向实现为什么被推翻
 *
 * 旧实现把块高写成 `clamp(heightPx * 0.12, 2.5, 7)` —— 只与画布高度有关，与
 * "一个半音占多少像素"毫无关系。于是同一段内容在放大时是一排漂浮的细横条
 * （行距 17px、块高 7px），缩小时却因为 grid 的行高恒为 2px 而连成厚带。
 * 用户看到的"缩小比放大好看"就是这两条互不相干的常数偶然相等的结果。
 *
 * 现在音高轴先被切成**行**（一个半音一行，边界共享、落在物理像素上），块占满
 * 自己那一行（扣除一条行缝），于是 grid 与 blocks 在任意缩放下描述的是**同一个
 * 东西**，缩放只改变横向分辨率。
 */
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import { sweepRowRuns } from "./midiGridSweep";
import { MIDI_PREVIEW_MAX_CELL_VISITS } from "./midiPreviewBudget";
import {
    resolvePreviewLod,
    type PitchLattice,
    type PreviewLodMode,
    type PreviewWindow,
} from "./projection";

/** 一个音符块（clip 局部像素坐标）。 */
export interface MidiNoteBlock {
    readonly leftPx: number;
    readonly topPx: number;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly channel: number;
    readonly muted: boolean;
    readonly velocity: number;
}

/** 占用栅格里的一段水平 run（clip 局部像素坐标）。 */
export interface MidiPreviewRun {
    readonly leftPx: number;
    readonly topPx: number;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 极窄片段的一列轮廓（clip 局部像素坐标）。 */
export interface MidiPreviewProfileColumn {
    readonly leftPx: number;
    readonly widthPx: number;
    readonly topPx: number;
    readonly heightPx: number;
    /** p50 中线的 y（与 topPx/heightPx 同坐标系）。 */
    readonly centerPx: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 预览形态。 */
export type MidiNotePreview =
    | { readonly mode: "blocks"; readonly blocks: readonly MidiNoteBlock[] }
    | {
          readonly mode: "grid";
          readonly runs: readonly MidiPreviewRun[];
          readonly rows: number;
          readonly columns: number;
      }
    | {
          readonly mode: "profile";
          readonly columns: readonly MidiPreviewProfileColumn[];
      };

/** 单次预览最多逐枚画的块数。 */
export const MIDI_PREVIEW_MAX_BLOCKS = 2048;

/** 栅格单元格上限（行 × 列）。 */
export const MIDI_PREVIEW_MAX_GRID_CELLS = 128 * 4096;

const MAX_GRID_ROWS = 128;
const MIN_BLOCK_WIDTH_PX = 1.25;

/**
 * 预览规划（纯函数）。
 *
 * @param args.occurrences 已投影到 **clip 局部秒** 的 occurrence。
 * @param args.window 横向量化格（`projection/previewWindow`）。
 * @param args.lattice 纵向行格栅（`projection/pitchLattice`）。
 * @param args.pxPerSec 时间轴缩放。
 * @param args.previousLod 上一次的形态（迟滞用；`null` = 没有历史）。
 * @param args.frozen 手势进行中：形态冻结。
 * @param args.maxCellVisits 「音符 × 列」的访问次数上限（来自
 *        `midiPreviewBudget.planPreviewBudget`；缺省用同一常量）。
 */
export function planMidiNotePreview(args: {
    readonly occurrences: readonly MidiNoteOccurrence[];
    readonly window: PreviewWindow;
    readonly lattice: PitchLattice;
    readonly pxPerSec: number;
    readonly previousLod?: PreviewLodMode | null;
    readonly frozen?: boolean;
    readonly maxCellVisits?: number;
}): MidiNotePreview {
    const { window } = args;
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    if (!(window.widthPx > 0) || !(args.lattice.heightPx > 0) || args.occurrences.length === 0) {
        return { mode: "blocks", blocks: [] };
    }

    const windowLeft = window.leftPx;
    const windowRight = window.leftPx + window.widthPx;
    const clipped: ClippedNote[] = [];
    for (const occurrence of args.occurrences) {
        const startPx = occurrence.startSec * pxPerSec;
        const endPx = occurrence.endSec * pxPerSec;
        if (endPx < windowLeft || startPx > windowRight) continue;
        clipped.push({
            startPx: Math.max(windowLeft, startPx),
            endPx: Math.min(windowRight, endPx),
            note: occurrence.note,
            velocity: occurrence.velocity,
            channel: occurrence.channel,
            muted: occurrence.muted,
        });
    }
    if (clipped.length === 0) return { mode: "blocks", blocks: [] };

    const mode = resolvePreviewLod({
        notesPerPx: clipped.length / window.widthPx,
        columns: window.columns,
        previous: args.previousLod ?? null,
        frozen: args.frozen === true,
    });
    if (mode === "blocks") return { mode: "blocks", blocks: planBlocks(clipped, args.lattice) };
    if (mode === "profile") {
        return {
            mode: "profile",
            columns: planProfileColumns(
                clipped,
                window,
                args.lattice,
                args.maxCellVisits ?? MIDI_PREVIEW_MAX_CELL_VISITS,
            ),
        };
    }
    return planGrid(clipped, window, args.lattice);
}

interface ClippedNote {
    /** clip 局部像素（已裁剪到窗口内）。 */
    readonly startPx: number;
    readonly endPx: number;
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
    readonly muted: boolean;
}

function planBlocks(
    notes: readonly ClippedNote[],
    lattice: PitchLattice,
): readonly MidiNoteBlock[] {
    const stride = Math.max(1, Math.ceil(notes.length / MIDI_PREVIEW_MAX_BLOCKS));
    const blocks: MidiNoteBlock[] = [];
    for (let index = 0; index < notes.length; index += stride) {
        const note = notes[index]!;
        blocks.push({
            leftPx: note.startPx,
            // 纵向几何**全部**来自格栅：上缘、块高，不再有第二套常数。
            topPx: lattice.topPx(note.note),
            widthPx: Math.max(MIN_BLOCK_WIDTH_PX, note.endPx - note.startPx - 0.6),
            heightPx: lattice.blockHeightPx,
            channel: note.channel,
            muted: note.muted,
            velocity: note.velocity,
        });
    }
    return blocks;
}

function planGrid(
    notes: readonly ClippedNote[],
    window: PreviewWindow,
    lattice: PitchLattice,
): MidiNotePreview {
    /*
     * 行 = 半音。行数取格栅枚举到的整数半音数，因此每一行都对应一个真实音高，
     * 行边界与钢琴键的行边界重合（同一个 `edgePx`）。
     *
     * 【为什么不再按单元格预算缩行】行数上限 128、列数上限 4096，二者相乘
     * 恰好等于 `MIDI_PREVIEW_MAX_GRID_CELLS`，预算永远成立。旧实现按
     * `round(heightPx / 2)` 取行再折半缩行，既丢掉了"行=半音"的语义，又让
     * 缩小时的纹理随缩放跳变。
     */
    const firstPitch = lattice.firstPitch;
    const rowCount = Math.max(1, Math.min(MAX_GRID_ROWS, lattice.rows));

    /*
     * 【为什么是扫描线】旧实现是 `for (note) for (column = start..end)` ——
     * 代价与「音符跨了多少列」成正比。一条长片段上每枚音符都可能跨满全宽，
     * 于是 5 万音符 × 4096 列 = 两亿次内层写入，而它发生在**每次窗口变化**上
     * （Slip 的每一帧）。扫描线把这一步换成 O(音符数 + 行数 × 列数)，
     * 两项都有编译期上界。语义（run 边界 / 主导通道 / 静音位）见
     * `midiGridSweep` 的文件头。
     */
    const rowRuns = sweepRowRuns({
        notes,
        rowCount,
        columns: window.columns,
        firstPitch,
        widthPx: window.widthPx,
        originPx: window.leftPx,
    });

    const runs: MidiPreviewRun[] = [];
    const blockHeightPx = lattice.blockHeightPx;
    for (const run of rowRuns) {
        // 行 p 的块上缘：**唯一**语义（两种模式相同）。
        const topPx = lattice.topPx(firstPitch + run.row);
        runs.push({
            // 列 → 像素走 `columnToLocalPx` 的同一条式子（这里内联展开以免每 run 一次调用）。
            leftPx: window.leftPx + run.startColumn * window.columnCssPx,
            topPx,
            widthPx: (run.endColumn - run.startColumn + 1) * window.columnCssPx,
            heightPx: blockHeightPx,
            channel: run.channel,
            muted: run.muted,
        });
    }
    return { mode: "grid", runs, rows: rowCount, columns: window.columns };
}

function planProfileColumns(
    notes: readonly ClippedNote[],
    window: PreviewWindow,
    lattice: PitchLattice,
    maxVisits: number,
): readonly MidiPreviewProfileColumn[] {
    const columns = window.columns;
    const buckets: Array<Array<{ note: number; channel: number; muted: boolean }>> = Array.from(
        { length: columns },
        () => [],
    );
    const columnScale = columns / window.widthPx;
    const originPx = window.leftPx;
    const columnOf = (px: number): number =>
        Math.max(0, Math.min(columns - 1, Math.round((px - originPx) * columnScale)));
    /*
     * 【为什么这里也要有预算】轮廓模式只在很窄的窗口上生效，但它是
     * **唯一**仍然按「音符 × 列」遍历的路径：5 万音符 × 47 列 = 235 万次
     * 对象分配，而它同样发生在每次窗口变化上。超预算时按步长抽稀**输入音符**：
     * 窄带子上少一半音符看不出来，重跑一遍 235 万次却看得出来（掉帧）。
     *
     * 抽稀只影响这一档分辨率下的 p10/p50/p90 采样，不改变任何阈值判定 ——
     * 是否进入轮廓模式仍由 `lodHysteresis` 决定。
     */
    const budget = Math.max(1, Math.floor(maxVisits) || 1);
    const noteStride = Math.max(1, Math.ceil((notes.length * columns) / budget));
    for (let noteIndex = 0; noteIndex < notes.length; noteIndex += noteStride) {
        const note = notes[noteIndex]!;
        const startColumn = columnOf(note.startPx);
        const endColumn = Math.max(startColumn, columnOf(note.endPx));
        for (let column = startColumn; column <= endColumn; column += 1) {
            buckets[column]!.push({ note: note.note, channel: note.channel, muted: note.muted });
        }
    }
    const out: MidiPreviewProfileColumn[] = [];
    for (let column = 0; column < columns; column += 1) {
        const bucket = buckets[column]!;
        if (bucket.length === 0) continue;
        bucket.sort((a, b) => a.note - b.note);
        const percentile = (p: number): number =>
            bucket[Math.max(0, Math.min(bucket.length - 1, Math.floor((bucket.length - 1) * p)))]!
                .note;
        const low = percentile(0.1);
        const middle = percentile(0.5);
        const high = percentile(0.9);
        const counts = new Map<number, number>();
        let anyUnmuted = false;
        for (const entry of bucket) {
            counts.set(entry.channel, (counts.get(entry.channel) ?? 0) + 1);
            if (!entry.muted) anyUnmuted = true;
        }
        let channel = 0;
        let best = -1;
        for (const [value, count] of counts) {
            if (count > best) {
                channel = value;
                best = count;
            }
        }
        /*
         * 带宽下限 = **行高**（不是旧的 `noteHeight × 2`）：
         * p10..p90 之间至少覆盖它们之间的每一行，否则缩小后轮廓会比实际音域窄，
         * 看起来像"高音被吞了"。
         *
         * 【p10/p90 现在都读块上缘】旧实现把 `topOf(high)` 当上缘、`topOf(low) + 行高`
         * 当下缘 —— 而 `topOf` 在两个分支里语义不同（E-01），于是轮廓模式在时间轴上
         * 整体低一个半音。现在 `topPx` / `bottomPx` 是一对，不存在选错的可能。
         */
        const top = Math.max(0, Math.min(lattice.heightPx, lattice.topPx(high)));
        const bottom = Math.min(
            lattice.heightPx,
            Math.max(top + lattice.rowHeightPx, lattice.bottomPx(low)),
        );
        out.push({
            leftPx: originPx + column * window.columnCssPx,
            widthPx: window.columnCssPx,
            topPx: top,
            heightPx: Math.max(1, bottom - top),
            centerPx: Math.max(0, Math.min(lattice.heightPx, lattice.centerPx(middle))),
            channel,
            muted: !anyUnmuted,
        });
    }
    return out;
}
