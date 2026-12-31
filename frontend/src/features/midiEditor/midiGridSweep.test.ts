/**
 * 占用栅格扫描线的对拍与上界。
 *
 * 【要钉死什么】扫描线是**纯优化**：它必须与「逐音符 × 逐列」的直白实现逐字段相等，
 * 而且它的迭代次数必须与「音符跨了多少列」无关 —— 后者才是 Slip 卡死的成因。
 */
import { describe, expect, it } from "vitest";

import { sweepRowRuns, type RowRun, type SweepNote } from "./midiGridSweep";
import { MIDI_PREVIEW_MAX_GRID_CELLS } from "./midiNotePreview";

/** 确定性伪随机（mulberry32）：对拍必须可复现，不能靠 Math.random。 */
function rng(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * 直白实现（对拍参照）：先逐列标占用，再对每段 run 遍历该行全部音符求和。
 *
 * 【为什么它就是「规范」】扫描线的价值在于把这段 O(音符 × 跨列) 的循环换掉；
 * 如果参照实现也用扫描线，对拍就只是自己和自己比。这里刻意写成最笨的版本。
 */
function reference(args: {
    notes: readonly SweepNote[];
    rowCount: number;
    columns: number;
    firstPitch: number;
    widthPx: number;
    originPx: number;
}): RowRun[] {
    const { notes, rowCount, columns, firstPitch, widthPx, originPx } = args;
    const clampInt = (value: number, low: number, high: number) =>
        Math.max(low, Math.min(high, Math.round(value)));
    const columnScale = columns / widthPx;
    /*
     * 起点**对称**分桶、终点向外取整 —— 与实现同一条规则。
     * 参照实现若仍用 `floor`，对拍就会把「单向偏左」当成规范。
     */
    const startOf = (px: number) =>
        Math.max(0, Math.min(columns - 1, Math.round((px - originPx) * columnScale)));
    const endOf = (px: number) =>
        Math.max(0, Math.min(columns - 1, Math.ceil((px - originPx) * columnScale) - 1));
    const byRow: Array<Array<{ start: number; end: number; channel: number; muted: boolean }>> =
        Array.from({ length: rowCount }, () => []);
    for (const note of notes) {
        const row = clampInt(Math.round(note.note) - firstPitch, 0, rowCount - 1);
        const start = startOf(note.startPx);
        const end = Math.max(start, endOf(note.endPx));
        byRow[row]!.push({
            start,
            end,
            channel: clampInt(note.channel, 0, 15),
            muted: note.muted,
        });
    }
    const out: RowRun[] = [];
    for (let row = 0; row < rowCount; row += 1) {
        const occupied = new Array<boolean>(columns).fill(false);
        for (const note of byRow[row]!) {
            for (let column = note.start; column <= note.end; column += 1) occupied[column] = true;
        }
        let column = 0;
        while (column < columns) {
            if (!occupied[column]) {
                column += 1;
                continue;
            }
            const start = column;
            while (column < columns && occupied[column]) column += 1;
            const end = column - 1;
            const weights = new Array<number>(16).fill(0);
            let anyUnmuted = false;
            for (const note of byRow[row]!) {
                const overlap = Math.min(note.end, end) - Math.max(note.start, start) + 1;
                if (overlap <= 0) continue;
                weights[note.channel]! += overlap;
                if (!note.muted) anyUnmuted = true;
            }
            let bestChannel = 0;
            for (let channel = 1; channel < 16; channel += 1) {
                if (weights[channel]! > weights[bestChannel]!) bestChannel = channel;
            }
            out.push({
                row,
                startColumn: start,
                endColumn: end,
                channel: bestChannel,
                muted: !anyUnmuted,
            });
        }
    }
    return out;
}

const BASE = { rowCount: 48, columns: 300, firstPitch: 36, widthPx: 300, originPx: 0 } as const;

describe("sweepRowRuns · 对拍", () => {
    it("200 组随机 fixture 与直白实现逐字段相等", () => {
        for (let seed = 1; seed <= 200; seed += 1) {
            const random = rng(seed);
            const count = 1 + Math.floor(random() * 60);
            const notes: SweepNote[] = Array.from({ length: count }, () => {
                const startPx = random() * BASE.widthPx;
                const width = 1 + random() * random() * BASE.widthPx;
                return {
                    startPx,
                    endPx: Math.min(BASE.widthPx, startPx + width),
                    note: 36 + Math.floor(random() * 48),
                    channel: Math.floor(random() * 4),
                    muted: random() < 0.25,
                };
            });
            expect(sweepRowRuns({ ...BASE, notes }), `seed=${seed}`).toEqual(
                reference({ ...BASE, notes }),
            );
        }
    });

    it("单音符 / 全空 / 全满 / 跨全宽 / 多通道混排", () => {
        const single: SweepNote[] = [
            { startPx: 10, endPx: 20, note: 60, channel: 3, muted: false },
        ];
        expect(sweepRowRuns({ ...BASE, notes: single })).toEqual(
            reference({ ...BASE, notes: single }),
        );

        expect(sweepRowRuns({ ...BASE, notes: [] })).toEqual([]);

        const full: SweepNote[] = [
            { startPx: 0, endPx: BASE.widthPx, note: 60, channel: 1, muted: false },
            { startPx: 0, endPx: BASE.widthPx, note: 61, channel: 2, muted: true },
        ];
        const fullRuns = sweepRowRuns({ ...BASE, notes: full });
        expect(fullRuns).toHaveLength(2);
        for (const run of fullRuns) {
            expect(run.startColumn).toBe(0);
            expect(run.endColumn).toBe(BASE.columns - 1);
        }
        expect(fullRuns).toEqual(reference({ ...BASE, notes: full }));

        // 同一行多通道混排：run 的通道取覆盖列数最多者，静音位按「全静音才静音」。
        const mixed: SweepNote[] = [
            { startPx: 0, endPx: 100, note: 60, channel: 5, muted: false },
            { startPx: 50, endPx: 200, note: 60, channel: 7, muted: true },
            { startPx: 250, endPx: 300, note: 60, channel: 9, muted: true },
        ];
        expect(sweepRowRuns({ ...BASE, notes: mixed })).toEqual(
            reference({ ...BASE, notes: mixed }),
        );
    });

    it("行外音高被夹到首末行（不产生越界下标）", () => {
        const notes: SweepNote[] = [
            { startPx: 0, endPx: 10, note: -20, channel: 0, muted: false },
            { startPx: 0, endPx: 10, note: 400, channel: 0, muted: false },
        ];
        const runs = sweepRowRuns({ ...BASE, notes });
        expect(runs.map((run) => run.row).sort()).toEqual([0, BASE.rowCount - 1]);
    });
});

describe("sweepRowRuns · 迭代上界", () => {
    it("1 万音符各跨满全宽：迭代次数与「跨列数」无关", () => {
        const notes: SweepNote[] = Array.from({ length: 10_000 }, (_, index) => ({
            startPx: 0,
            endPx: BASE.widthPx,
            note: 36 + (index % 48),
            channel: index % 16,
            muted: index % 7 === 0,
        }));
        const stats = { iterations: 0 };
        const runs = sweepRowRuns({ ...BASE, notes, stats });
        // 每行一段 run。
        expect(runs).toHaveLength(BASE.rowCount);
        /*
         * 逐音符 × 逐列的旧实现是 10 000 × 300 = 3 000 000 次；扫描线的上界是
         * 「音符数 + 行数 × 列数 + run × 活动音符」。这里给一个宽松但真实的界。
         */
        const linear = notes.length + BASE.rowCount * BASE.columns + notes.length * 3;
        expect(stats.iterations).toBeLessThanOrEqual(linear);
        expect(stats.iterations).toBeLessThan((notes.length * BASE.columns) / 10);
    });

    it("栅格单元格上限仍然成立（行 × 列 ≤ 常量）", () => {
        expect(128 * 4096).toBe(MIDI_PREVIEW_MAX_GRID_CELLS);
    });
});
