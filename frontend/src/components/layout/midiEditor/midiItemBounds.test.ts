// @vitest-environment node
/**
 * 片段边界：三段区域模型与四条写入路径的截断。
 *
 * 【为什么这一条是本轮的核心语义】用户报告的第 3 条是"画到 MIDI 区域以外应该截断"。
 * 旧实现把 length_sec 当"内容长度"，画到外面就自动补一条 set_length 把片段撑长 ——
 * 于是"片段的边界"这个概念在编辑器里根本不存在。
 *
 * 这里钉住三件事：
 * 1. 边界是 [0, L]，越界部分被截；
 * 2. 起点已经在外面的**不允许创建**；
 * 3. 已经在界外的导入音符**不被拽回**（数据安全）。
 */
import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import type { MidiNote } from "../../../features/midiEditor/types";
import { latchSnap } from "./midiSnapLatch";
import { planDrawNote, planMoveNotes, planResizeNotes } from "./midiEditorState";
import {
    boundsChanged,
    clampNoteToBounds,
    clampNotesToBounds,
    isBeyondItem,
} from "./midiItemBounds";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

/** 片段边界：[0, endSec)（源域秒）。 */
const B = (endSec: number) => ({ startSec: 0, endSec });

const LATCH_ON = latchSnap({ grid: testGrid(0.25), snapEnabled: true, noSnapModifier: false });
const LATCH_OFF = latchSnap({ grid: testGrid(0.25), snapEnabled: false, noSnapModifier: false });

describe("clampNoteToBounds", () => {
    it("truncates the end at the item boundary", () => {
        const clamped = clampNoteToBounds(note({ startSec: 3.5, endSec: 4.5 }), B(4), 0.05);
        expect(clamped?.endSec).toBe(4);
        expect(clamped?.startSec).toBe(3.5);
    });

    it("refuses a note that starts outside the item", () => {
        expect(clampNoteToBounds(note({ startSec: 4.2, endSec: 4.7 }), B(4), 0.05)).toBeNull();
        expect(clampNoteToBounds(note({ startSec: -0.2, endSec: 0.3 }), B(4), 0.05)).toBeNull();
    });

    it("pulls the start back so the minimum length fits", () => {
        const clamped = clampNoteToBounds(note({ startSec: 3.99, endSec: 5 }), B(4), 0.1);
        expect(clamped?.startSec).toBeCloseTo(3.9, 9);
        expect(clamped?.endSec).toBe(4);
    });
});

describe("clampNotesToBounds", () => {
    it("drops the notes that fall outside and keeps the rest", () => {
        const clamped = clampNotesToBounds(
            [note({ startSec: 0, endSec: 1 }), note({ startSec: 5, endSec: 6 })],
            B(4),
            0.05,
        );
        expect(clamped).toHaveLength(1);
        expect(clamped[0]!.endSec).toBe(1);
    });
});

describe("isBeyondItem / boundsChanged", () => {
    it("reports the two beyond states independently", () => {
        expect(isBeyondItem(note({ startSec: -1, endSec: 0.5 }), B(4))).toEqual({
            start: true,
            end: false,
        });
        expect(isBeyondItem(note({ startSec: 3, endSec: 5 }), B(4))).toEqual({
            start: false,
            end: true,
        });
        expect(isBeyondItem(note({ startSec: 0, endSec: 4 }), B(4))).toEqual({
            start: false,
            end: false,
        });
    });

    it("detects when a clamp changed something", () => {
        const before = [note({ startSec: 0, endSec: 5 })];
        expect(boundsChanged(before, clampNotesToBounds(before, B(4), 0.05))).toBe(true);
        expect(boundsChanged(before, clampNotesToBounds(before, B(6), 0.05))).toBe(false);
    });
});

describe("planDrawNote honours the item end", () => {
    it("truncates the preview at the boundary", () => {
        const drawn = planDrawNote({
            anchorSec: 3.5,
            anchorLatch: LATCH_ON,
            endSec: 5,
            endLatch: LATCH_OFF,
            pitch: 60,
            grid: testGrid(0.25),
            lengthSec: 0.25,
            velocity: 100,
            channel: 0,
            itemEndSec: 4,
        });
        expect(drawn.startSec).toBe(3.5);
        expect(drawn.endSec).toBe(4);
    });

    it("pulls the start back when a click lands a hair before the end", () => {
        const drawn = planDrawNote({
            anchorSec: 3.99,
            anchorLatch: LATCH_OFF,
            pitch: 60,
            grid: testGrid(0.25),
            lengthSec: 0.25,
            velocity: 100,
            channel: 0,
            itemEndSec: 4,
        });
        expect(drawn.endSec).toBe(4);
        expect(drawn.endSec - drawn.startSec).toBeGreaterThan(0);
    });

    it("leaves geometry untouched when it already fits", () => {
        const drawn = planDrawNote({
            anchorSec: 0,
            anchorLatch: LATCH_ON,
            pitch: 60,
            grid: testGrid(0.25),
            lengthSec: 0.25,
            velocity: 100,
            channel: 0,
            itemEndSec: 4,
        });
        expect(drawn.endSec).toBe(0.25);
    });
});

describe("planMoveNotes / planResizeNotes stop at the item end", () => {
    const base = [note({ startSec: 0, endSec: 0.5 }), note({ startSec: 1, endSec: 1.5, note: 64 })];

    it("stops the whole group at the boundary instead of squashing it", () => {
        const plan = planMoveNotes({
            base,
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: 1000,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.25),
            snapEnabled: false,
            bounds: { startSec: 0, endSec: 2, minLengthSec: 0.01 },
        });
        expect(plan).not.toBeNull();
        // 最晚的那枚停在 2s，另一枚保持相对距离（和弦不变形）。
        const ends = plan!.notes.map((entry) => entry.endSec);
        expect(Math.max(...ends)).toBeCloseTo(2, 9);
        expect(plan!.notes[1]!.endSec - plan!.notes[0]!.endSec).toBeCloseTo(1, 9);
    });

    it("does not drag an already-beyond note back inside", () => {
        const beyond = [note({ startSec: 0, endSec: 0.5 }), note({ startSec: 5, endSec: 5.5 })];
        const plan = planMoveNotes({
            base: beyond,
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: 1000,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            grid: testGrid(0.25),
            snapEnabled: false,
            bounds: { startSec: 0, endSec: 2, minLengthSec: 0.01 },
        });
        expect(plan!.notes[0]!.endSec).toBeCloseTo(2, 9);
        // 夹取按**界内**那枚算位移（0.5 → 2 需要 +1.5s），界外那枚跟着同一个位移走。
        expect(plan!.notes[1]!.startSec).toBeCloseTo(6.5, 9);
    });

    it("stops a right-edge resize at the boundary", () => {
        const plan = planResizeNotes({
            base,
            indices: [0],
            primaryIndex: 0,
            edge: "right",
            dxPx: 500,
            pxPerSec: 100,
            grid: testGrid(0.25),
            snapEnabled: false,
            bounds: { startSec: 0, endSec: 2, minLengthSec: 0.01 },
        });
        expect(plan!.notes[0]!.endSec).toBeCloseTo(2, 9);
    });
});
