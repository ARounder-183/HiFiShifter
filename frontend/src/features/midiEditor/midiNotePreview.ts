/**
 * MIDI 音符预览的**分辨率几何**：occurrences → blocks / grid / profile。
 *
 * 旧实现的 density 把每 1px 内的最低音到最高音画成一条带；多通道时还会退化成
 * 灰色。密度高的段落本来有节奏和声部，却被画成一排全高柱。现在按可见分辨率
 * 三态降级：稀疏逐枚块、密集中等占用栅格、极窄轮廓；任何形态都不允许
 * “最低音到最高音”的实心色带。
 *
 * 本模块只消费**已投影到 clip 局部时间**的 occurrence；源域窗口解析在
 * `clipPreview.ts`，二者不混。
 */
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";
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
const MIN_GRID_ROWS = 8;
const MIN_BLOCK_WIDTH_PX = 1.25;

/**
 * 预览规划（纯函数）。
 *
 * @param args.pitchRange 时间轴：clip 自身音域（可含留白）；参数编辑器：
 *        当前钢琴轴覆盖的绝对音高范围。
 * @param args.rowHeightPx 给了就按绝对行中心投影（参数编辑器）；否则按
 *        clip 音域归一化（时间轴）。
 */
export function planMidiNotePreview(args: {
    readonly occurrences: readonly MidiNoteOccurrence[];
    readonly widthPx: number;
    readonly heightPx: number;
    readonly pitchRange: { readonly min: number; readonly max: number };
    readonly pxPerSec: number;
    readonly rowHeightPx?: number;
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

    const notesPerPixel = clipped.length / widthPx;
    const columns = Math.max(1, Math.min(4096, Math.ceil(widthPx)));
    if (notesPerPixel <= MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX) {
        return {
            mode: "blocks",
            blocks: planBlocks(clipped, heightPx, args.pitchRange, args.rowHeightPx),
        };
    }
    if (columns < MIDI_PREVIEW_MIN_GRID_COLUMNS) {
        return {
            mode: "profile",
            columns: planProfileColumns(
                clipped,
                widthPx,
                heightPx,
                args.pitchRange,
                args.rowHeightPx,
                columns,
            ),
        };
    }
    return planGrid(clipped, widthPx, heightPx, args.pitchRange, columns);
}

interface ClippedNote {
    readonly startPx: number;
    readonly endPx: number;
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
    readonly muted: boolean;
}

interface PitchAxis {
    readonly noteHeightPx: number;
    readonly yOf: (pitch: number) => number;
}

function pitchAxis(
    heightPx: number,
    pitchRange: { readonly min: number; readonly max: number },
    rowHeightPx?: number,
): PitchAxis {
    const min = Number.isFinite(pitchRange.min) ? pitchRange.min : 0;
    const max = Number.isFinite(pitchRange.max) ? pitchRange.max : 127;
    const span = Math.max(1, max - min);
    if (rowHeightPx !== undefined && Number.isFinite(rowHeightPx) && rowHeightPx > 0) {
        const noteHeightPx = Math.max(2, Math.min(6, rowHeightPx * 0.62));
        return {
            noteHeightPx,
            yOf: (pitch) => pitchValueToY(pitch + 0.5, (min + max) / 2, span, heightPx),
        };
    }
    const noteHeightPx = Math.max(2.5, Math.min(7, heightPx * 0.12));
    const pad = Math.max(noteHeightPx / 2 + 1, heightPx * 0.06);
    const usable = Math.max(1, heightPx - pad * 2);
    return {
        noteHeightPx,
        yOf: (pitch) => {
            const normalized = Math.max(0, Math.min(1, (pitch - min) / span));
            return pad + (1 - normalized) * usable;
        },
    };
}

function planBlocks(
    notes: readonly ClippedNote[],
    heightPx: number,
    pitchRange: { readonly min: number; readonly max: number },
    rowHeightPx?: number,
): readonly MidiNoteBlock[] {
    const { noteHeightPx, yOf } = pitchAxis(heightPx, pitchRange, rowHeightPx);
    const stride = Math.max(1, Math.ceil(notes.length / MIDI_PREVIEW_MAX_BLOCKS));
    const blocks: MidiNoteBlock[] = [];
    for (let index = 0; index < notes.length; index += stride) {
        const note = notes[index]!;
        blocks.push({
            leftPx: note.startPx,
            topPx: yOf(note.note) - noteHeightPx / 2,
            widthPx: Math.max(MIN_BLOCK_WIDTH_PX, note.endPx - note.startPx - 0.6),
            heightPx: noteHeightPx,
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
    columns: number,
): MidiNotePreview {
    let rows = Math.max(MIN_GRID_ROWS, Math.min(MAX_GRID_ROWS, Math.round(heightPx / 2)));
    while (rows > MIN_GRID_ROWS && rows * columns > MIDI_PREVIEW_MAX_GRID_CELLS) {
        rows = Math.max(MIN_GRID_ROWS, Math.floor(rows / 2));
    }
    const min = Number.isFinite(pitchRange.min) ? pitchRange.min : 0;
    const max = Number.isFinite(pitchRange.max) ? pitchRange.max : 127;
    const span = Math.max(1, max - min);
    const cellCount = rows * columns;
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
        const normalized = Math.max(0, Math.min(1, (note.note - min) / span));
        const row = Math.max(0, Math.min(rows - 1, Math.floor((1 - normalized) * rows)));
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
    const rowHeightPx = heightPx / rows;
    for (let row = 0; row < rows; row += 1) {
        const rowOffset = row * columns;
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
                topPx: row * rowHeightPx,
                widthPx: Math.max(1 / columns, ((column - start) / columns) * widthPx),
                heightPx: Math.max(1, rowHeightPx),
                channel: bestChannel,
                muted: !anyUnmuted,
            });
        }
    }
    return { mode: "grid", runs, rows, columns };
}

function planProfileColumns(
    notes: readonly ClippedNote[],
    widthPx: number,
    heightPx: number,
    pitchRange: { readonly min: number; readonly max: number },
    rowHeightPx: number | undefined,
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
    const { noteHeightPx, yOf } = pitchAxis(heightPx, pitchRange, rowHeightPx);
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
        const top = yOf(high) - noteHeightPx / 2;
        const bottom = yOf(low) + noteHeightPx / 2;
        out.push({
            leftPx: (column / columns) * widthPx,
            widthPx: Math.max(1 / columns, widthPx / columns),
            topPx: Math.min(heightPx, Math.max(0, top)),
            heightPx: Math.max(1, Math.min(heightPx, bottom) - Math.max(0, top)),
            centerPx: yOf(middle),
            channel,
            muted: !anyUnmuted,
        });
    }
    return out;
}
