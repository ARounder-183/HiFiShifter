/**
 * 索引与线性命中**逐项等价**。
 *
 * 【为什么用随机比对】命中规则有五个分支（行内倒序、整行高、外扩边缘带、
 * 带宽 `min(band, width/3)`、无效音符跳过）。逐条写用例覆盖不全，而"与旧实现
 * 逐项相同"可以用一张随机表直接证明 —— 这正是重构该有的证据形式。
 */
import { describe, expect, it } from "vitest";

import { hitNote } from "./midiHitTest";
import { hitIndexed, indexFor, indexNotes } from "./midiNoteIndex";
import type { MidiNoteLike, MidiViewport } from "./midiViewport";

const VIEW = {
    pxPerSec: 80,
    scrollLeftPx: 40,
    scrollTopPx: 120,
    rowHeightPx: 9,
    topPitch: 96,
    viewportWidthPx: 900,
    viewportHeightPx: 500,
    documentWidthPx: 4000,
    contentWidthPx: 4000,
    paddedContentWidthPx: 4900,
} as unknown as MidiViewport;

/** 确定性伪随机（不用 Math.random：失败要能复现）。 */
function lcg(seed: number) {
    let state = seed;
    return () => {
        state = (state * 1664525 + 1013904223) % 4294967296;
        return state / 4294967296;
    };
}

function randomNotes(count: number): MidiNoteLike[] {
    const random = lcg(20261206);
    const notes: MidiNoteLike[] = [];
    for (let index = 0; index < count; index += 1) {
        const startSec = Math.round(random() * 800) / 100;
        const length = 0.05 + Math.round(random() * 60) / 100;
        notes.push({
            startSec,
            endSec: startSec + length,
            note: Math.floor(random() * 60) + 30,
            velocity: 100,
            channel: 0,
            muted: false,
            releaseVelocity: 0,
        } as MidiNoteLike);
    }
    return notes;
}

describe("midiNoteIndex", () => {
    it("随机 500 枚音符 × 200 个点：与线性命中逐项相同", () => {
        const notes = randomNotes(500);
        const index = indexNotes(notes);
        const random = lcg(42);
        for (let at = 0; at < 200; at += 1) {
            const xPx = random() * VIEW.viewportWidthPx;
            const yPx = random() * VIEW.viewportHeightPx;
            const linear = hitNote({ notes, v: VIEW, xPx, yPx, edgeBandPx: 5 });
            const indexed = hitIndexed(index, VIEW, xPx, yPx, 5);
            expect(indexed, `点 ${xPx},${yPx}`).toEqual(linear);
        }
    });

    it("行边界上的点：上下两行都能命中（与线性一致）", () => {
        const notes = randomNotes(200);
        const index = indexNotes(notes);
        const rowTop = (96 - 60) * VIEW.rowHeightPx - VIEW.scrollTopPx;
        for (const yPx of [rowTop - 0.5, rowTop, rowTop + 0.5]) {
            for (const xPx of [40, 120, 260, 400]) {
                expect(hitIndexed(index, VIEW, xPx, yPx, 5)).toEqual(
                    hitNote({ notes, v: VIEW, xPx, yPx, edgeBandPx: 5 }),
                );
            }
        }
    });

    it("同一份表只建一次索引（按数组身份缓存）", () => {
        const notes = randomNotes(10);
        expect(indexFor(notes)).toBe(indexFor(notes));
    });

    it("无效音符（NaN / Infinity）不参与索引", () => {
        const notes = [
            { startSec: Number.NaN, endSec: 1, note: 60 } as MidiNoteLike,
            { startSec: 0, endSec: Number.POSITIVE_INFINITY, note: 60 } as MidiNoteLike,
            { startSec: 0, endSec: 1, note: 60 } as MidiNoteLike,
        ];
        const index = indexNotes(notes);
        for (const list of index.rows.values()) {
            expect(list).not.toContain(0);
            expect(list).not.toContain(1);
        }
    });
});
