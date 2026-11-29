/**
 * MIDI 命中测试的单测。
 *
 * 核心断言是**一致性**：随机撒 1000 个指针位置，逐一比较"hitNote 的结论"与
 * "按 noteRect 与整行带算出来的结论"。两者只要有一处口径不同（例如纵向用矩形
 * 高度而不是行高、或边缘带没有按宽度收缩），这条断言就会失败 —— 这正是旧实现
 * "左键选择有偏移"与"行内 28% 点不中"两类问题的共同根因。
 *
 * 注意垂直判定的口径：**整行**（`rowTopAtPitch` 起的 `rowHeightPx`），
 * 不是音符矩形高度。这是"行内无死区"的实现点（见 `midiHitTest` 模块头）。
 */
import { describe, expect, it } from "vitest";

import { hitNote, hitNotesInRect, hitVelocityBar, edgeBandForInput } from "./midiHitTest";
import {
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    noteRect,
    rowTopAtPitch,
    secToX,
    type MidiNoteLike,
    type MidiViewport,
} from "./midiViewport";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        contentWidthPx: 512,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
        ...overrides,
    };
}

/** 可复现的伪随机（同一 seed 给出同一批点，失败可重放）。 */
function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

const NOTES: readonly MidiNoteLike[] = [
    { startSec: 0.0, endSec: 0.5, note: 60 },
    { startSec: 0.5, endSec: 1.2, note: 64 },
    { startSec: 1.2, endSec: 1.25, note: 67 },
    { startSec: 0.25, endSec: 2.0, note: 60 },
    { startSec: 2.0, endSec: 2.1, note: 72 },
];

/** 参考实现：与 hitNote 的文档口径逐字一致（用来交叉验证，不是同一份代码）。 */
function referenceHit(
    notes: readonly MidiNoteLike[],
    v: MidiViewport,
    x: number,
    y: number,
    band: number,
): number | null {
    for (let index = notes.length - 1; index >= 0; index -= 1) {
        const note = notes[index]!;
        const rowTop = rowTopAtPitch(v, note.note);
        if (y < rowTop || y > rowTop + v.rowHeightPx) continue;
        const rect = noteRect(v, note);
        if (x < rect.left - band || x > rect.left + rect.width + band) continue;
        return index;
    }
    return null;
}

describe("hitNote 与绘制几何一致", () => {
    it("1000 个随机点上两者结论完全相同", () => {
        const random = mulberry32(0x5eed);
        const v = view();
        const band = 5;
        const mismatches: string[] = [];
        for (let i = 0; i < 1000; i += 1) {
            const x = random() * v.viewportWidthPx;
            const y = random() * v.viewportHeightPx;
            const actual = hitNote({ notes: NOTES, v, xPx: x, yPx: y, edgeBandPx: band });
            const expected = referenceHit(NOTES, v, x, y, band);
            if ((actual?.index ?? null) !== expected) {
                mismatches.push(
                    `(${x.toFixed(1)}, ${y.toFixed(1)}) 期望 ${expected} 实得 ${actual?.index ?? "null"}`,
                );
            }
        }
        expect(mismatches.slice(0, 5)).toEqual([]);
    });

    it("音符矩形的纵向中心处必定命中（不会偏上/偏下）", () => {
        const v = view({ scrollTopPx: 77 });
        for (const note of NOTES) {
            const rect = noteRect(v, note);
            const hit = hitNote({
                notes: NOTES,
                v,
                xPx: rect.left + rect.width / 2,
                yPx: rect.top + rect.height / 2,
                edgeBandPx: 5,
            });
            // 重叠时取后画的那个，因此只断言"命中了同一行且覆盖了该点"
            expect(hit).not.toBeNull();
            const hitNoteValue = NOTES[hit!.index]!;
            expect(hitNoteValue.note).toBe(note.note);
            const hitRect = noteRect(v, hitNoteValue);
            expect(rect.left + rect.width / 2).toBeGreaterThanOrEqual(hitRect.left - 5);
        }
    });

    it("行内靠下 1/4 处仍命中该行（旧实现在这里漏掉 28%）", () => {
        const v = view({ rowHeightPx: 12 });
        const single: readonly MidiNoteLike[] = [{ startSec: 1, endSec: 2, note: 60 }];
        const rowTop = rowTopAtPitch(v, 60);
        const x = secToX(v, 1.5);
        for (const fraction of [0.02, 0.25, 0.5, 0.75, 0.98]) {
            const hit = hitNote({
                notes: single,
                v,
                xPx: x,
                yPx: rowTop + fraction * v.rowHeightPx,
                edgeBandPx: 5,
            });
            expect(hit?.index, `fraction=${fraction}`).toBe(0);
        }
    });

    it("边缘带按宽度收缩：短音符中段仍是移动而不是拉伸", () => {
        const v = view({ pxPerSec: 20 });
        const single: readonly MidiNoteLike[] = [{ startSec: 1, endSec: 1.15, note: 60 }];
        const rect = noteRect(v, single[0]!);
        const y = rect.top + rect.height / 2;
        const center = hitNote({
            notes: single,
            v,
            xPx: rect.left + rect.width / 2,
            yPx: y,
            edgeBandPx: 5,
        });
        expect(center?.edge).toBeNull();
        const leftEdge = hitNote({ notes: single, v, xPx: rect.left + 0.5, yPx: y, edgeBandPx: 5 });
        expect(leftEdge?.edge).toBe("left");
    });

    it("重叠音符取最上层（数组末尾）", () => {
        const v = view();
        const stacked: readonly MidiNoteLike[] = [
            { startSec: 1, endSec: 2, note: 60 },
            { startSec: 1, endSec: 2, note: 60 },
        ];
        const rect = noteRect(v, stacked[0]!);
        const hit = hitNote({
            notes: stacked,
            v,
            xPx: rect.left + rect.width / 2,
            yPx: rect.top + rect.height / 2,
            edgeBandPx: 5,
        });
        expect(hit?.index).toBe(1);
    });

    it("非有限输入返回 null（不猜坐标）", () => {
        const v = view();
        expect(hitNote({ notes: NOTES, v, xPx: Number.NaN, yPx: 10, edgeBandPx: 5 })).toBeNull();
        expect(
            hitNote({ notes: NOTES, v, xPx: 10, yPx: Number.POSITIVE_INFINITY, edgeBandPx: 5 }),
        ).toBeNull();
        expect(hitNote({ notes: NOTES, v, xPx: 10, yPx: 10, edgeBandPx: Number.NaN })).toBeNull();
    });

    it("空白处返回 null", () => {
        const v = view();
        expect(
            hitNote({ notes: NOTES, v, xPx: 700, yPx: 400, edgeBandPx: 5 }),
        ).toBeNull();
    });
});

describe("框选", () => {
    it("相交即选中（不要求完全包含）", () => {
        const v = view();
        const rect = noteRect(v, NOTES[0]!);
        const indices = hitNotesInRect({
            notes: NOTES,
            v,
            rect: { left: rect.left + 4, top: rect.top + 1, width: 6, height: 4 },
        });
        expect(indices).toContain(0);
    });

    it("空矩形不选中任何东西", () => {
        const v = view();
        const indices = hitNotesInRect({
            notes: NOTES,
            v,
            rect: { left: 5000, top: 5000, width: 1, height: 1 },
        });
        expect(indices).toEqual([]);
    });

    it("非有限矩形返回空", () => {
        const v = view();
        expect(
            hitNotesInRect({
                notes: NOTES,
                v,
                rect: { left: Number.NaN, top: 0, width: 1, height: 1 },
            }),
        ).toEqual([]);
    });
});

describe("力度柱命中", () => {
    it("取横向最近且在容差内的音符", () => {
        const v = view();
        const x = secToX(v, NOTES[3]!.startSec) + 2;
        expect(hitVelocityBar({ notes: NOTES, v, xPx: x, tolerancePx: 6 })).toBe(3);
    });

    it("超出容差返回 null", () => {
        const v = view();
        const x = secToX(v, NOTES[3]!.startSec) + 40;
        expect(hitVelocityBar({ notes: NOTES, v, xPx: x, tolerancePx: 6 })).toBeNull();
    });

    it("非有限输入返回 null", () => {
        const v = view();
        expect(
            hitVelocityBar({ notes: NOTES, v, xPx: Number.NaN, tolerancePx: 6 }),
        ).toBeNull();
    });
});

describe("设备剖面", () => {
    it("触摸形态的边缘带比桌面宽", () => {
        expect(edgeBandForInput(true)).toBeGreaterThan(edgeBandForInput(false));
    });
});
