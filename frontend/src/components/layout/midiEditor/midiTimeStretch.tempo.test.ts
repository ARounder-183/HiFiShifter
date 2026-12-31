/**
 * Tempo Map 下的最小音符长度（F47 / I425）。
 *
 * 旧实现把 0 秒处的网格步长当成常数：4 秒后 1/16 已经是 0.5s，但伸缩仍按
 * 0.25s 算最小长度 —— 后段的音符会被压得比网格还短。新判据按**锚点**取
 * `minStepSecAt(anchorSec)`。
 */
import { describe, expect, it } from "vitest";

import { stretchNotes } from "./midiTimeStretch";
import type { MidiNote } from "../../../features/midiEditor/types";

function note(startSec: number, endSec: number): MidiNote {
    return {
        note: 60,
        startSec,
        endSec,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

/** 4 秒处变速：1/16 = 0.25s → 0.5s。 */
const minLengthSecAt = (atSec: number) => (atSec >= 4 ? 0.5 / 8 : 0.25 / 8);

describe("时间伸缩 · Tempo Map", () => {
    it("前段锚点用 0.25s 网格的最小长度", () => {
        const next = stretchNotes({
            notes: [note(1, 1.02)],
            indices: [0],
            factor: 0.1,
            anchor: "start",
            gridSec: 0.25,
            minLengthSecAt,
        })!;
        expect(next[0]!.endSec - next[0]!.startSec).toBeCloseTo(0.25 / 8, 9);
    });

    it("后段锚点用 0.5s 网格的最小长度（旧实现会短一半）", () => {
        const next = stretchNotes({
            notes: [note(5, 5.02)],
            indices: [0],
            factor: 0.1,
            anchor: "start",
            gridSec: 0.25,
            minLengthSecAt,
        })!;
        expect(next[0]!.endSec - next[0]!.startSec).toBeCloseTo(0.5 / 8, 9);
    });

    it("同一批音符跨过变速点时，最小长度按各自锚点（选区整体锚点）取", () => {
        const next = stretchNotes({
            notes: [note(3.5, 3.52), note(5, 5.02)],
            indices: [0, 1],
            factor: 0.1,
            anchor: "start",
            gridSec: 0.25,
            minLengthSecAt,
        })!;
        // 选区锚点 = 3.5（<4）⇒ 两条都用 0.25s 网格的最小长度。
        expect(next[0]!.endSec - next[0]!.startSec).toBeCloseTo(0.25 / 8, 9);
        expect(next[1]!.endSec - next[1]!.startSec).toBeCloseTo(0.25 / 8, 9);
    });

    it("没有 minLengthSecAt 时退回 gridSec（旧调用方不变）", () => {
        const next = stretchNotes({
            notes: [note(5, 5.02)],
            indices: [0],
            factor: 0.1,
            anchor: "start",
            gridSec: 0.5,
        })!;
        expect(next[0]!.endSec - next[0]!.startSec).toBeCloseTo(0.5 / 8, 9);
    });
});
