/**
 * 音符预览的**唯一几何**：音符 → 像素块，或者密度带（I33）。
 *
 * # 为什么需要降级
 *
 * 时间轴此前对每条 MIDI 片段逐枚 `fillRect` / `roundRect`，没有上限、没有视口
 * 裁剪（只有 clip 矩形裁剪）、没有 LOD。一个 16 通道、上万枚音符的 MIDI 在 40px
 * 宽的片段上仍然逐枚绘制 —— 既看不清，也画不完。
 *
 * 降级判据是**每像素音符数**，不是音符数：同样 3000 枚音符，在 2000px 宽的片段上
 * 是清晰的复调，在 40px 宽上是一团色。阈值取 0.5（每 2px 一枚）：`blocks` 模式下
 * 音符块最小宽 1.25px、高 2.5–7px，每 2px 超过一枚时相邻块必然重叠 —— 重叠之后
 * "看见的是块还是一团色"已无区别，不如换成有信息量的密度带（该列的音高范围）。
 *
 * # 为什么输入是 occurrences 而不是源域音符
 *
 * "源域音符 → clip 局部时间"的投影（窗口 / 倒放 / 速率 / Loop 重复 / 裁剪）只有
 * 一份实现：`buildMidiNoteOccurrences`。本模块从它手里接**已经投影好的**块，
 * 于是密度分桶不会变成第二份投影。
 */
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";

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

/** 一列密度带（1px 宽；`topPx` / `heightPx` 是该列的音高范围）。 */
export interface MidiDensityColumn {
    readonly leftPx: number;
    readonly widthPx: number;
    readonly topPx: number;
    readonly heightPx: number;
    /** 0..1：该列内音符数 / 最大列音符数。 */
    readonly density: number;
    /** 该列的主导通道（通道着色用）；多通道混合时为 null。 */
    readonly channel: number | null;
}

/** 预览形态。 */
export type MidiNotePreview =
    | { readonly mode: "blocks"; readonly blocks: readonly MidiNoteBlock[] }
    | { readonly mode: "density"; readonly columns: readonly MidiDensityColumn[] };

/** 缺省降级阈值：每 2px 一枚音符。 */
export const MIDI_NOTE_PREVIEW_DENSITY_THRESHOLD = 0.5;

/** 音符块的最小宽度（与绘制端的历史常量一致）。 */
const MIN_BLOCK_WIDTH_PX = 1.25;

/** 密度带的最小高度（1px 高的带在 1 倍屏上会消失）。 */
const MIN_DENSITY_HEIGHT_PX = 1.5;

/**
 * 音符块 / 密度带规划（纯函数，无 DOM）。
 *
 * @param args.occurrences 已投影到 clip 局部时间的音符块（`buildMidiNoteOccurrences`）。
 * @param args.widthPx clip body 宽度（CSS px）。
 * @param args.heightPx clip body 高度（CSS px）。
 * @param args.pitchRange 纵轴音高范围（半音，可为小数）。
 * @param args.pxPerSec 横向缩放（每秒像素）。
 * @param args.densityThreshold 每像素音符数超过它就降级。
 * @param args.rowHeightPx 逐半音的行高。给了就按**行**排（卷帘 / 参数编辑器的
 *        钢琴轴：音高 60 永远在同一行），不给就按 clip 的**音域**归一化
 *        （时间轴：一条 3 个音的片段也该占满 body 高度）。两种排法不是风格差异，
 *        是"纵轴回答什么"的差异：钢琴轴回答"这是哪个音"，时间轴回答"高音在
 *        上、低音在下"。同一个函数接住两者，是为了让**块的大小与降级判据**
 *        只有一份。
 */
export function planMidiNotePreview(args: {
    readonly occurrences: readonly MidiNoteOccurrence[];
    readonly widthPx: number;
    readonly heightPx: number;
    readonly pitchRange: { readonly min: number; readonly max: number };
    readonly pxPerSec: number;
    readonly densityThreshold?: number;
    readonly rowHeightPx?: number;
}): MidiNotePreview {
    const widthPx = Math.max(0, Number(args.widthPx) || 0);
    const heightPx = Math.max(0, Number(args.heightPx) || 0);
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    if (widthPx <= 0 || heightPx <= 0 || args.occurrences.length === 0) {
        return { mode: "blocks", blocks: [] };
    }
    /*
     * 先裁剪到 clip 矩形，再决定形态。密度分桶**必须**在裁剪之后：一条横跨
     * 整个片段的音符会把"越界部分"的音高带进第一列，密度带因此比实际更宽。
     */
    const clipped: Array<{
        readonly startSec: number;
        readonly endSec: number;
        readonly note: number;
        readonly velocity: number;
        readonly channel: number;
        readonly muted: boolean;
    }> = [];
    for (const occurrence of args.occurrences) {
        const left = occurrence.startSec * pxPerSec;
        const right = occurrence.endSec * pxPerSec;
        if (right < 0 || left > widthPx) continue;
        clipped.push({
            startSec: Math.max(0, left) / pxPerSec,
            endSec: Math.min(widthPx, right) / pxPerSec,
            note: occurrence.note,
            velocity: occurrence.velocity,
            channel: occurrence.channel,
            muted: occurrence.muted,
        });
    }
    if (clipped.length === 0) return { mode: "blocks", blocks: [] };

    const threshold = args.densityThreshold ?? MIDI_NOTE_PREVIEW_DENSITY_THRESHOLD;
    const notesPerPixel = clipped.length / widthPx;
    const axis = pitchAxis(heightPx, args.pitchRange, args.rowHeightPx);
    if (notesPerPixel > threshold) {
        return {
            mode: "density",
            columns: planDensityColumns(clipped, widthPx, axis, pxPerSec),
        };
    }
    return {
        mode: "blocks",
        blocks: planBlocks(clipped, axis, pxPerSec),
    };
}

interface ClippedNote {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
    readonly muted: boolean;
}

interface PitchAxis {
    readonly noteHeightPx: number;
    /** 音高 → 该行**中心**的 y。 */
    readonly yOf: (pitch: number) => number;
}

/**
 * 纵轴：音高 → 行中心 y 与块高。
 *
 * 两种模式见 `rowHeightPx` 的说明。归一化模式的 10% 上下留白与时间轴此前的
 * 绘制逐像素一致（`pad = max(noteHeight/2 + 1, height*0.06)`），不要"顺手"改成
 * 更漂亮的数字 —— 那会让所有既有片段的预览整体移位。
 */
function pitchAxis(
    heightPx: number,
    pitchRange: { readonly min: number; readonly max: number },
    rowHeightPx?: number,
): PitchAxis {
    const min = Number.isFinite(pitchRange.min) ? pitchRange.min : 0;
    const max = Number.isFinite(pitchRange.max) ? pitchRange.max : 127;
    const span = Math.max(1, max - min);
    if (rowHeightPx !== undefined && Number.isFinite(rowHeightPx) && rowHeightPx > 0) {
        const noteHeightPx = Math.max(2, Math.min(rowHeightPx, rowHeightPx * 0.62));
        const yOf = (pitch: number): number => {
            const normalized = (pitch + 0.5 - min) / span;
            return (1 - normalized) * heightPx;
        };
        return { noteHeightPx, yOf };
    }
    const noteHeightPx = Math.max(2.5, Math.min(7, heightPx * 0.12));
    const pad = Math.max(noteHeightPx / 2 + 1, heightPx * 0.06);
    const usable = Math.max(1, heightPx - pad * 2);
    const yOf = (pitch: number): number => {
        const normalized = Math.max(0, Math.min(1, (pitch - min) / span));
        return pad + (1 - normalized) * usable;
    };
    return { noteHeightPx, yOf };
}

function planBlocks(
    notes: readonly ClippedNote[],
    axis: PitchAxis,
    pxPerSec: number,
): readonly MidiNoteBlock[] {
    const { noteHeightPx, yOf } = axis;
    const blocks: MidiNoteBlock[] = [];
    for (const note of notes) {
        const leftPx = note.startSec * pxPerSec;
        blocks.push({
            leftPx,
            topPx: yOf(note.note) - noteHeightPx / 2,
            widthPx: Math.max(MIN_BLOCK_WIDTH_PX, (note.endSec - note.startSec) * pxPerSec - 0.6),
            heightPx: noteHeightPx,
            channel: note.channel,
            muted: note.muted,
            velocity: note.velocity,
        });
    }
    return blocks;
}

function planDensityColumns(
    notes: readonly ClippedNote[],
    widthPx: number,
    axis: PitchAxis,
    pxPerSec: number,
): readonly MidiDensityColumn[] {
    const columnCount = Math.max(1, Math.min(4096, Math.ceil(widthPx)));
    const minPitch = new Float32Array(columnCount).fill(Number.POSITIVE_INFINITY);
    const maxPitch = new Float32Array(columnCount).fill(Number.NEGATIVE_INFINITY);
    const counts = new Uint32Array(columnCount);
    /** 该列出现过的通道：先记第一个，遇到不同的就置 -1（混合）。 */
    const channelOf = new Int16Array(columnCount).fill(-2);
    for (const note of notes) {
        const firstColumn = Math.max(
            0,
            Math.min(columnCount - 1, Math.floor(note.startSec * pxPerSec)),
        );
        const lastColumn = Math.max(
            firstColumn,
            Math.min(columnCount - 1, Math.ceil(note.endSec * pxPerSec) - 1),
        );
        for (let column = firstColumn; column <= lastColumn; column += 1) {
            counts[column] = counts[column]! + 1;
            if (note.note < minPitch[column]!) minPitch[column] = note.note;
            if (note.note > maxPitch[column]!) maxPitch[column] = note.note;
            const current = channelOf[column]!;
            if (current === -2) channelOf[column] = note.channel;
            else if (current !== note.channel) channelOf[column] = -1;
        }
    }
    let maxCount = 0;
    for (let column = 0; column < columnCount; column += 1) {
        if (counts[column]! > maxCount) maxCount = counts[column]!;
    }
    const { noteHeightPx, yOf } = axis;
    const columns: MidiDensityColumn[] = [];
    for (let column = 0; column < columnCount; column += 1) {
        const count = counts[column]!;
        if (count === 0) continue;
        const top = yOf(maxPitch[column]!);
        const bottom = yOf(minPitch[column]!);
        const channel = channelOf[column]!;
        columns.push({
            leftPx: column,
            widthPx: 1,
            topPx: Math.min(top, bottom) - noteHeightPx / 2,
            heightPx: Math.max(MIN_DENSITY_HEIGHT_PX, Math.abs(bottom - top) + noteHeightPx),
            density: maxCount === 0 ? 0 : count / maxCount,
            channel: channel >= 0 ? channel : null,
        });
    }
    return columns;
}
