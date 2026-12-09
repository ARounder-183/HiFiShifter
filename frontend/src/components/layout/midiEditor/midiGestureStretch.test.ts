/**
 * 时间伸缩手势（`Alt` + 右缘）的**几何**：拖到哪一秒 ⇒ 整组缩放多少。
 *
 * 【为什么单测它】这条算术错的表现是"伸缩出来的音符和拖的位置对不上"——
 * 不崩、不报错，只是用户觉得"这个手势不听话"。比例、锚点、吸附三件事各自都能
 * 悄悄错一次，而它们叠起来在屏幕上看起来都像"差不多"。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiGestureOf } from "./midiGestureState";
import type { MidiGestureContext } from "./midiGestureTable";
import { stretchMove } from "./midiGestureStretch";

const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/16",
    tempoMap: null,
    swingPercent: 0,
});

function note(startSec: number, endSec: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

function stretch(base: readonly MidiNote[], pointerSec: number, snapEnabled = false) {
    const draftRef: { current: MidiNote[] | null } = { current: null };
    const ctx = {
        grid: GRID,
        snapEnabled,
        takeLengthSec: 16,
        midiSettings: { snapTargets: {} },
        readPlayheadSourceSec: () => null,
        readViewport: () => ({ pxPerSec: 100, rowHeightPx: 12, viewportWidthPx: 800 }),
        draftRef,
        snapGuideRef: { current: null },
        readout: { showPointer: () => undefined },
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        t: (key: string) => key,
        tVars: (key: string) => key,
        repaint: () => undefined,
    } as unknown as MidiGestureContext;
    const gesture = {
        kind: "stretch",
        base,
        indices: base.map((_note, index) => index),
        primaryIndex: 0,
        lastPoint: { sec: pointerSec, pitch: 60 },
        downMods: { altKeyDown: true },
    } as unknown as MidiGestureOf<"stretch">;
    stretchMove(gesture, ctx, { altKey: true } as globalThis.PointerEvent);
    return draftRef.current;
}

describe("stretchMove", () => {
    it("拖到一半长：整组缩到一半（锚点是选区起点）", () => {
        const draft = stretch([note(1, 2)], 1.5);
        expect(draft).not.toBeNull();
        expect(draft![0]!.startSec).toBeCloseTo(1, 9);
        expect(draft![0]!.endSec).toBeCloseTo(1.5, 9);
    });

    it("拖到两倍长：整组拉长一倍", () => {
        const draft = stretch([note(1, 2)], 3);
        expect(draft![0]!.endSec).toBeCloseTo(3, 9);
    });

    it("多枚音符按**同一个比例**缩放（形状保持）", () => {
        const draft = stretch([note(1, 1.5), note(1.5, 2, 64)], 1.5);
        expect(draft![0]!.endSec - draft![0]!.startSec).toBeCloseTo(0.25, 9);
        expect(draft![1]!.startSec).toBeCloseTo(1.25, 9);
        expect(draft![1]!.endSec).toBeCloseTo(1.5, 9);
    });

    it("吸附开着时落点先吸到网格（1/16 = 0.125 秒）", () => {
        const draft = stretch([note(1, 2)], 1.56, true);
        // 1.56 吸到 1.5625（最近的 1/16）—— 比例因此不是"随手的那个数"。
        expect(draft![0]!.endSec).toBeGreaterThan(1.55);
        expect(draft![0]!.endSec).toBeLessThan(1.58);
    });

    it("零跨度选区什么都不做（比例没有定义）", () => {
        expect(stretch([note(1, 1)], 2)).toBeNull();
    });
});
