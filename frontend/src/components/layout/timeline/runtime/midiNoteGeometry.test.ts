import { describe, expect, it } from "vitest";

import { buildMidiNoteOccurrences } from "./midiNoteGeometry";

const note = (startSec: number, endSec: number, pitch = 60) => ({
    startSec,
    endSec,
    note: pitch,
    velocity: 100,
    channel: 0,
});

describe("buildMidiNoteOccurrences", () => {
    it("projects notes through the non-loop source window", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(1, 2)],
            clipLengthSec: 2,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            sourceStartSec: 1,
            sourceEndSec: 3,
        });
        expect(out).toHaveLength(1);
        expect(out[0]!.startSec).toBeCloseTo(0);
        expect(out[0]!.endSec).toBeCloseTo(1);
    });

    it("mirrors notes inside the non-loop reverse window", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(2, 3)],
            clipLengthSec: 2,
            playbackRate: 1,
            reversed: true,
            loopEnabled: false,
            sourceStartSec: 0,
            sourceEndSec: 4,
        });
        expect(out).toHaveLength(1);
        expect(out[0]!.startSec).toBeCloseTo(1);
        expect(out[0]!.endSec).toBeCloseTo(2);
    });

    it("repeats every note once per loop cycle", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(0, 0.5)],
            clipLengthSec: 3,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 1,
            loopCycle: { cycleSec: 1, fwdAnchorSec: 0, revAnchorEndSec: 1 },
        });
        expect(out.map((item) => item.startSec)).toEqual([0, 1, 2]);
    });

    it("anchors reverse loop notes at the reverse edge", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(3, 4)],
            clipLengthSec: 5,
            playbackRate: 1,
            reversed: true,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 4,
            loopCycle: { cycleSec: 4, fwdAnchorSec: 0, revAnchorEndSec: 4 },
        });
        expect(out.map((item) => item.startSec)).toEqual([0, 4]);
    });

    it("keeps a note that crosses the cycle boundary continuous", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(0.75, 1.25)],
            clipLengthSec: 3,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 1,
            loopCycle: { cycleSec: 1, fwdAnchorSec: 0, revAnchorEndSec: 1 },
        });
        /*
         * 跨越回绕边界的音符在**每一圈**都是同一段连续块，包括片段起点：
         * 上一圈那次出现（-0.25…0.25）的尾音压在 0 之后，所以第一段是 0…0.25。
         */
        expect(out.map((item) => [item.startSec, item.endSec])).toEqual([
            [0, 0.25],
            [0.75, 1.25],
            [1.75, 2.25],
            [2.75, 3],
        ]);
    });

    /*
     * ── G-LOOP-HEAD：片段起点已在响的尾音不许丢 ─────────────────────────────
     *
     * 现场：一条 Loop 片段（周期 = 内容长度 20s、放置 20s）左缘向右修剪 0.3s。
     * 相位落在 [0, 0.3) 的那几枚音符随之回绕到 ~19.7s —— 已经越过片段末端，
     * 于是整块从预览里消失。而试听（内核 `note_age`）里它们的年龄仍是 0.22s，
     * 照常在响：**预览与声音不一致**。
     *
     * 判据：源位置落在音符内部就发声。于是"上一圈那次出现"的尾音必须从 0 画起。
     */
    it("★ 左缘修剪之后，片段起点已在响的尾音仍然画出来（Loop 溢回）", () => {
        const loopArgs = {
            notes: [note(0, 20), note(0, 2.85)],
            clipLengthSec: 19.7,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0.3,
            sourceEndSec: 20,
            loopCycle: { cycleSec: 20, fwdAnchorSec: 0.3, revAnchorEndSec: 20 },
        };
        const out = buildMidiNoteOccurrences(loopArgs);
        expect(out).toHaveLength(2);
        for (const occurrence of out) {
            expect(occurrence.startSec).toBeCloseTo(0);
        }
        expect(out[0]!.endSec).toBeCloseTo(19.7);
        expect(out[1]!.endSec).toBeCloseTo(2.55);
    });

    it("修剪量与相位无关：溢回那一段的长度由「相位 + 长度 − 周期」决定", () => {
        // 相位 19.9（修剪后），长度 1s ⇒ 上一圈的尾音是 0.9s。
        const out = buildMidiNoteOccurrences({
            notes: [note(19.6, 20.6)],
            clipLengthSec: 10,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 20,
            loopCycle: { cycleSec: 20, fwdAnchorSec: 0, revAnchorEndSec: 20 },
        });
        expect(out[0]!.startSec).toBeCloseTo(0);
        expect(out[0]!.endSec).toBeCloseTo(0.6);
    });

    it("倒放的 Loop 同样补上一圈的尾音", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(19.6, 20.6)],
            clipLengthSec: 10,
            playbackRate: 1,
            reversed: true,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 20,
            loopCycle: { cycleSec: 20, fwdAnchorSec: 0, revAnchorEndSec: 20 },
        });
        // 倒放相位 = (20 − 20.6) mod 20 = 19.4；长度 1 ⇒ 溢回 19.4 + 1 − 20 = 0.4s。
        expect(out[0]!.startSec).toBeCloseTo(0);
        expect(out[0]!.endSec).toBeCloseTo(0.4);
    });

    it("scales cycle and note positions by playback rate", () => {
        const out = buildMidiNoteOccurrences({
            notes: [note(0, 0.5)],
            clipLengthSec: 2,
            playbackRate: 2,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 1,
            loopCycle: { cycleSec: 1, fwdAnchorSec: 0, revAnchorEndSec: 1 },
        });
        expect(out.map((item) => item.startSec)).toEqual([0, 0.5, 1, 1.5]);
    });
});
