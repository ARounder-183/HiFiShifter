/**
 * MIDI 音符预览的**分辨率几何**：occurrences → blocks / grid / profile。
 *
 * # 一条规则：先有"行"，再有"块"
 *
 * 旧实现把块高写成 `clamp(heightPx * 0.12, 2.5, 7)` —— 只与画布高度有关，与
 * "一个半音占多少像素"毫无关系。于是同一段内容在放大时是一排漂浮的细横条
 * （行距 17px、块高 7px），缩小时却因为 grid 的行高恒为 2px 而连成厚带。
 * 用户看到的"缩小比放大好看"就是这两条互不相干的常数偶然相等的结果。
 *
 * 现在音高轴先被切成**行**（一个半音一行），块占满自己那一行：
 *
 * | 参数 | 取值 |
 * |---|---|
 * | `rowHeightPx` | 时间轴：clip 音域在可用高度里的均分；参数编辑器：`height / span` |
 * | 块高 | 行高 ≥ 6px 时减去一条设备像素缝，否则 `rowHeight × 0.92`；夹到 [1.5, 28] |
 * | grid 行 | **按半音分行**（行数 = 音域内的半音数），不再是 `height / 2` |
 * | 最小块宽 | 1.25px |
 *
 * 于是 grid 与 blocks 在任意缩放下描述的是**同一个东西**（每条半音行上的占用），
 * 缩放只改变横向分辨率。这是"缩小比放大好看"的正解，也是本模块的全部要点。
 *
 * 本模块只消费**已投影到 clip 局部时间**的 occurrence；源域窗口解析在
 * `clipPreview.ts`，二者不混。
 */
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";
import { MIN_PITCH_SPAN_SEMITONES, normalizePitchRange } from "./clipFacts";
import { pitchValueToY } from "./previewProjection";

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

/** 占用栅格里的一段水平 run。 */
export interface MidiPreviewRun {
    readonly leftPx: number;
    readonly topPx: number;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 极窄片段的一列轮廓。 */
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

/** blocks → grid 的分界：每像素超过半枚就认为块会互相盖住。 */
export const MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX = 0.5;

/** 少于这么多可见列时，栅格不再可读，改用轮廓。 */
export const MIDI_PREVIEW_MIN_GRID_COLUMNS = 48;

/** 单次预览最多逐枚画的块数。 */
export const MIDI_PREVIEW_MAX_BLOCKS = 2048;

/** 栅格单元格上限（行 × 列）。 */
export const MIDI_PREVIEW_MAX_GRID_CELLS = 128 * 4096;

const MAX_GRID_ROWS = 128;
const MIN_BLOCK_WIDTH_PX = 1.25;
/** 块高的绝对上下限：低于 1.5px 画不出"行"，高于 28px 一行也太厚。 */
const MIN_BLOCK_HEIGHT_PX = 1.5;
const MAX_BLOCK_HEIGHT_PX = 28;
/**
 * 块高的相对上限：一枚音符最多占 body 高度的 34%。
 *
 * 【为什么需要一条相对上限】绝对上限 28px 在矮 body（40px）上已经是 70% ——
 * 那时"一枚音符"看起来像"这条片段的全部内容"。相对上限让"一条细带"在任何
 * body 高度下都成立，而不是只在大 body 上成立。
 */
const MAX_BLOCK_HEIGHT_RATIO = 0.34;

/**
 * 音高轴的"行"：本模块唯一的纵向真值。
 *
 * 【为什么要有 `topOf` 和 `centerOf` 两个】块由行心定位（与钢琴键同一约定），
 * 栅格由行体定位（相邻行必须严丝合缝，不能有缝也不能叠）。两者差半行，
 * 只留一个就一定会有人用错。
 */
interface PitchRows {
    /** 一个半音的高度（CSS px）。 */
    readonly rowHeightPx: number;
    /** 块高（已含行缝与上下限）。 */
    readonly blockHeightPx: number;
    /** 行体上缘。 */
    readonly topOf: (pitch: number) => number;
    /** 行心（`pitch + 0.5` 的投影）。 */
    readonly centerOf: (pitch: number) => number;
}

/**
 * 把音高轴切成行。
 *
 * @param args.heightPx 画布高度。
 * @param args.pitchRange 覆盖的音高范围（半音，可为小数）。
 * @param args.rowHeightPx 给了就按**绝对行中心**投影（参数编辑器：与钢琴键同一函数）；
 *        没给就按 clip 音域归一化（时间轴）。
 * @param args.dpr 设备像素比（决定行缝的粗细）。
 */
export function pitchRows(args: {
    readonly heightPx: number;
    readonly pitchRange: { readonly min: number; readonly max: number };
    readonly rowHeightPx?: number;
    readonly dpr?: number;
}): PitchRows {
    const heightPx = Math.max(1, Number(args.heightPx) || 1);
    const min = Number.isFinite(args.pitchRange.min) ? args.pitchRange.min : 0;
    const max = Number.isFinite(args.pitchRange.max) ? args.pitchRange.max : 127;
    const dpr = Number.isFinite(args.dpr) && (args.dpr as number) > 0 ? (args.dpr as number) : 1;
    const absolute =
        args.rowHeightPx !== undefined && Number.isFinite(args.rowHeightPx) && args.rowHeightPx > 0;

    let rowHeightPx: number;
    let topOf: (pitch: number) => number;
    let centerOf: (pitch: number) => number;
    if (absolute) {
        /*
         * 绝对模式：**必须**与钢琴键用同一函数、同一入参（`pitchValueToY`）。
         *
         * 行高不再取调用方传进来的 `rowHeightPx` —— 那个值只是"是不是绝对模式"
         * 的标记。真值由 `height / span` 给出，于是块心与键行心逐像素相同；
         * 一旦有人给两边传了不同的 span，这里也不会制造第二真相。
         */
        const span = Math.max(1e-6, max - min);
        const center = (min + max) / 2;
        rowHeightPx = heightPx / span;
        topOf = (pitch) => pitchValueToY(pitch + 1, center, span, heightPx);
        centerOf = (pitch) => pitchValueToY(pitch + 0.5, center, span, heightPx);
    } else {
        /*
         * 最小跨度在这里**重新居中**，而不是只把分母夹到 12：只夹分母会让一个
         * "只有 C4"的音域落到 body 底部（因为 min 仍是 60），上方的 11/12 全空。
         * 归一化同时撑开范围与移动边界，内容因此落在中央。
         *
         * 绝对模式（参数编辑器）不走这一步：那里的音域是**用户当前的钢琴轴**，
         * 撑开它等于偷偷改掉用户的缩放。
         */
        const normalized = normalizePitchRange({ min, max });
        const span = Math.max(MIN_PITCH_SPAN_SEMITONES, normalized.max - normalized.min);
        const pad = Math.min(heightPx * 0.25, Math.max(1, heightPx * 0.06));
        const usable = Math.max(1, heightPx - pad * 2);
        rowHeightPx = usable / span;
        topOf = (pitch) => pad + (1 - (pitch - normalized.min) / span) * usable;
        centerOf = (pitch) => pad + (1 - (pitch + 0.5 - normalized.min) / span) * usable;
    }

    const gap = rowHeightPx >= 6 ? Math.max(1, 1 / dpr) : 0;
    const rawHeight = gap > 0 ? rowHeightPx - gap : rowHeightPx * 0.92;
    const blockHeightPx = Math.max(
        MIN_BLOCK_HEIGHT_PX,
        Math.min(MAX_BLOCK_HEIGHT_PX, heightPx * MAX_BLOCK_HEIGHT_RATIO, rawHeight),
    );
    return { rowHeightPx, blockHeightPx, topOf, centerOf };
}

/**
 * 预览规划（纯函数）。
 *
 * @param args.pitchRange 时间轴：clip 自身音域（整数对齐、可含留白）；
 *        参数编辑器：当前钢琴轴覆盖的绝对音高范围。
 * @param args.rowHeightPx 给了就按绝对行中心投影（参数编辑器）；否则按
 *        clip 音域归一化（时间轴）。
 * @param args.dpr 设备像素比（行缝粗细；缺省 1）。
 */
export function planMidiNotePreview(args: {
    readonly occurrences: readonly MidiNoteOccurrence[];
    readonly widthPx: number;
    readonly heightPx: number;
    readonly pitchRange: { readonly min: number; readonly max: number };
    readonly pxPerSec: number;
    readonly rowHeightPx?: number;
    readonly dpr?: number;
}): MidiNotePreview {
    const widthPx = Math.max(0, Number(args.widthPx) || 0);
    const heightPx = Math.max(0, Number(args.heightPx) || 0);
    const pxPerSec = Number.isFinite(args.pxPerSec) && args.pxPerSec > 0 ? args.pxPerSec : 1;
    if (widthPx <= 0 || heightPx <= 0 || args.occurrences.length === 0) {
        return { mode: "blocks", blocks: [] };
    }

    const clipped: ClippedNote[] = [];
    for (const occurrence of args.occurrences) {
        const startPx = occurrence.startSec * pxPerSec;
        const endPx = occurrence.endSec * pxPerSec;
        if (endPx < 0 || startPx > widthPx) continue;
        clipped.push({
            startPx: Math.max(0, startPx),
            endPx: Math.min(widthPx, endPx),
            note: occurrence.note,
            velocity: occurrence.velocity,
            channel: occurrence.channel,
            muted: occurrence.muted,
        });
    }
    if (clipped.length === 0) return { mode: "blocks", blocks: [] };

    const rows = pitchRows({
        heightPx,
        pitchRange: args.pitchRange,
        rowHeightPx: args.rowHeightPx,
        dpr: args.dpr,
    });
    const notesPerPixel = clipped.length / widthPx;
    const columns = Math.max(1, Math.min(4096, Math.ceil(widthPx)));
    if (notesPerPixel <= MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX) {
        return { mode: "blocks", blocks: planBlocks(clipped, rows) };
    }
    if (columns < MIDI_PREVIEW_MIN_GRID_COLUMNS) {
        return {
            mode: "profile",
            columns: planProfileColumns(clipped, widthPx, heightPx, rows, columns),
        };
    }
    return planGrid(clipped, widthPx, heightPx, args.pitchRange, rows, columns);
}

interface ClippedNote {
    readonly startPx: number;
    readonly endPx: number;
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
    readonly muted: boolean;
}

function planBlocks(notes: readonly ClippedNote[], rows: PitchRows): readonly MidiNoteBlock[] {
    const stride = Math.max(1, Math.ceil(notes.length / MIDI_PREVIEW_MAX_BLOCKS));
    const blocks: MidiNoteBlock[] = [];
    for (let index = 0; index < notes.length; index += stride) {
        const note = notes[index]!;
        blocks.push({
            leftPx: note.startPx,
            topPx: rows.centerOf(note.note) - rows.blockHeightPx / 2,
            widthPx: Math.max(MIN_BLOCK_WIDTH_PX, note.endPx - note.startPx - 0.6),
            heightPx: rows.blockHeightPx,
            channel: note.channel,
            muted: note.muted,
            velocity: note.velocity,
        });
    }
    return blocks;
}

function planGrid(
    notes: readonly ClippedNote[],
    widthPx: number,
    heightPx: number,
    pitchRange: { readonly min: number; readonly max: number },
    rows: PitchRows,
    columns: number,
): MidiNotePreview {
    /*
     * 行 = 半音。行数取音域内的整数半音数（`ceil(min)` 到 `floor(max)`），
     * 因此每一行都对应一个真实音高，行边界与钢琴键的行边界重合。
     *
     * 【为什么不再按单元格预算缩行】行数上限 128、列数上限 4096，二者相乘
     * 恰好等于 `MIDI_PREVIEW_MAX_GRID_CELLS`，预算永远成立。旧实现按
     * `round(heightPx / 2)` 取行再折半缩行，既丢掉了"行=半音"的语义，又让
     * 缩小时的纹理随缩放跳变。
     */
    const min = Number.isFinite(pitchRange.min) ? pitchRange.min : 0;
    const max = Number.isFinite(pitchRange.max) ? pitchRange.max : 127;
    const firstPitch = Math.ceil(min);
    const lastPitch = Math.floor(max);
    const rowCount = Math.max(1, Math.min(MAX_GRID_ROWS, lastPitch - firstPitch + 1));
    const cellCount = rowCount * columns;
    const primaryChannel = new Int8Array(cellCount).fill(-1);
    const primaryCount = new Uint16Array(cellCount);
    const unmuted = new Uint8Array(cellCount);
    const mixedCounts = new Map<number, Uint16Array>();

    for (const note of notes) {
        const startColumn = Math.max(
            0,
            Math.min(columns - 1, Math.floor((note.startPx / widthPx) * columns)),
        );
        const endColumn = Math.max(
            startColumn,
            Math.min(columns - 1, Math.ceil((note.endPx / widthPx) * columns) - 1),
        );
        const row = Math.max(0, Math.min(rowCount - 1, Math.round(note.note) - firstPitch));
        const rowOffset = row * columns;
        const channel = Math.max(0, Math.min(15, Math.round(note.channel)));
        for (let column = startColumn; column <= endColumn; column += 1) {
            const cell = rowOffset + column;
            const base = primaryChannel[cell]!;
            if (base < 0) {
                primaryChannel[cell] = channel;
                primaryCount[cell] = 1;
            } else if (base === channel) {
                primaryCount[cell] = Math.min(65535, primaryCount[cell]! + 1);
            } else {
                let counts = mixedCounts.get(cell);
                if (!counts) {
                    counts = new Uint16Array(16);
                    mixedCounts.set(cell, counts);
                }
                counts[channel] = Math.min(65535, counts[channel]! + 1);
            }
            if (!note.muted) unmuted[cell] = 1;
        }
    }

    const channelOfCell = (cell: number): number => {
        const counts = mixedCounts.get(cell);
        const base = primaryChannel[cell]!;
        if (!counts) return base;
        let best = base;
        let bestCount = primaryCount[cell]!;
        for (let channel = 0; channel < 16; channel += 1) {
            if (counts[channel]! > bestCount) {
                best = channel;
                bestCount = counts[channel]!;
            }
        }
        return best;
    };

    const runs: MidiPreviewRun[] = [];
    for (let row = 0; row < rowCount; row += 1) {
        const rowOffset = row * columns;
        // 行体上缘 = 该半音行的上边界（`firstPitch + row + 1` 的行心上方一行）。
        const topPx = Math.max(0, Math.min(heightPx, rows.topOf(firstPitch + row + 1)));
        const heightPxRow = Math.max(1, rows.rowHeightPx);
        let column = 0;
        while (column < columns) {
            if (primaryChannel[rowOffset + column]! < 0) {
                column += 1;
                continue;
            }
            const start = column;
            let anyUnmuted = false;
            const votes = new Map<number, number>();
            while (column < columns && primaryChannel[rowOffset + column]! >= 0) {
                const cell = rowOffset + column;
                const channel = channelOfCell(cell);
                votes.set(channel, (votes.get(channel) ?? 0) + 1);
                if (unmuted[cell] !== 0) anyUnmuted = true;
                column += 1;
            }
            let bestChannel = 0;
            let bestVotes = -1;
            for (const [channel, count] of votes) {
                if (count > bestVotes) {
                    bestChannel = channel;
                    bestVotes = count;
                }
            }
            runs.push({
                leftPx: (start / columns) * widthPx,
                topPx,
                widthPx: Math.max(1 / columns, ((column - start) / columns) * widthPx),
                heightPx: heightPxRow,
                channel: bestChannel,
                muted: !anyUnmuted,
            });
        }
    }
    return { mode: "grid", runs, rows: rowCount, columns };
}

function planProfileColumns(
    notes: readonly ClippedNote[],
    widthPx: number,
    heightPx: number,
    rows: PitchRows,
    columns: number,
): readonly MidiPreviewProfileColumn[] {
    const buckets: Array<Array<{ note: number; channel: number; muted: boolean }>> = Array.from(
        { length: columns },
        () => [],
    );
    for (const note of notes) {
        const startColumn = Math.max(
            0,
            Math.min(columns - 1, Math.floor((note.startPx / widthPx) * columns)),
        );
        const endColumn = Math.max(
            startColumn,
            Math.min(columns - 1, Math.ceil((note.endPx / widthPx) * columns) - 1),
        );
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
         */
        const top = Math.max(0, Math.min(heightPx, rows.topOf(high)));
        const bottom = Math.min(
            heightPx,
            Math.max(top + rows.rowHeightPx, rows.topOf(low) + rows.rowHeightPx),
        );
        out.push({
            leftPx: (column / columns) * widthPx,
            widthPx: Math.max(1 / columns, widthPx / columns),
            topPx: top,
            heightPx: Math.max(1, bottom - top),
            centerPx: Math.max(0, Math.min(heightPx, rows.centerOf(middle))),
            channel,
            muted: !anyUnmuted,
        });
    }
    return out;
}
