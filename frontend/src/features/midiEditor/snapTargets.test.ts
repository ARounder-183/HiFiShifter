/**
 * 吸附目标集合：像素阈值 / 优先级 / 与网格的关系。
 *
 * 这一组钉的是"这条 take 只有一个末端"（I102）：
 * - 阈值按**像素**算，于是"换个缩放就吸不到"不会发生；
 * - 同距离时网格优先（它是用户最常预期的落点）；
 * - 内容末端**更近时**赢（"拖到末端"是吸附，不是顶住）；
 * - 网格是兜底，**不设阈值**（"有时候吸附什么都不做"读起来就是 bug）；
 * - 旧载荷里的 `item`（片段边界）**不存在**，也默认不可能是它。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "./musicalGrid";
import {
    collectMidiSnapCandidates,
    DEFAULT_MIDI_SNAP_TARGETS,
    nearestMidiSnap,
    withMidiSnapTargets,
    type MidiSnapTargets,
} from "./snapTargets";
import { readMidiEditorSettings } from "./settings";
import type { MidiNote } from "./types";

const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/16",
    tempoMap: null,
    swingPercent: 0,
});
// 120BPM 的 1/16 = 0.125s。

function targets(overrides: Partial<MidiSnapTargets> = {}): MidiSnapTargets {
    return { ...DEFAULT_MIDI_SNAP_TARGETS, ...overrides };
}

function note(startSec: number, endSec: number): MidiNote {
    return {
        startSec,
        endSec,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("只有一个末端：内容长度（默认开）", () => {
    it("默认值：网格 + 内容末端，其余关", () => {
        expect(DEFAULT_MIDI_SNAP_TARGETS).toEqual({
            grid: true,
            contentEnd: true,
            playhead: false,
            note: false,
        });
    });

    it("候选里只有 contentEnd 这一个末端（没有 itemEnd / itemStart）", () => {
        const candidates = collectMidiSnapCandidates({
            grid: GRID,
            contentEndSec: 4,
            playheadSourceSec: null,
            notes: [],
            aroundSec: 4.02,
            radiusSec: 0.1,
            targets: targets(),
        });
        const kinds = candidates.map((entry) => entry.kind);
        expect(kinds).toContain("contentEnd");
        expect(kinds).not.toContain("itemEnd");
        expect(kinds).not.toContain("itemStart");
    });

    it("关掉之后不产生候选", () => {
        const candidates = collectMidiSnapCandidates({
            grid: GRID,
            contentEndSec: 4,
            playheadSourceSec: null,
            notes: [],
            aroundSec: 4.02,
            radiusSec: 0.1,
            targets: targets({ contentEnd: false }),
        });
        expect(candidates.some((entry) => entry.kind === "contentEnd")).toBe(false);
    });

    it("打开时：在半径内是一个候选，且比网格更近时赢", () => {
        const snap = withMidiSnapTargets(GRID, {
            contentEndSec: 4.02,
            playheadSourceSec: null,
            notes: [],
            targets: targets(),
            pxPerSec: 100,
        });
        // 4.02 离最近的格点（4.0）0.02、离内容末端 0 —— 内容末端赢。
        expect(snap.snapSec(4.02)).toBeCloseTo(4.02, 9);
        // 远离时退回网格。
        expect(snap.snapSec(4.5)).toBeCloseTo(4.5, 9);
    });

    it("旧设置里的 item 字段被忽略（它吸的是一个幻影数）", () => {
        const settings = readMidiEditorSettings({
            snapTargets: { grid: true, item: true, contentEnd: false },
        });
        expect(settings.snapTargets).not.toHaveProperty("item");
        // 用户显式关掉 contentEnd 的意图仍然被尊重。
        expect(settings.snapTargets.contentEnd).toBe(false);
    });
});

describe("collectMidiSnapCandidates", () => {
    it("网格 + 内容末端（默认开启的两类）", () => {
        const candidates = collectMidiSnapCandidates({
            grid: GRID,
            contentEndSec: 2.03,
            playheadSourceSec: 1,
            notes: [],
            aroundSec: 0.13,
            radiusSec: 0.1,
            targets: targets(),
        });
        expect(candidates.map((entry) => entry.kind).sort()).toEqual(["contentEnd", "grid"]);
        expect(candidates.find((entry) => entry.kind === "grid")?.sec).toBeCloseTo(0.125, 9);
    });

    it("播放头与音符默认不参与", () => {
        const candidates = collectMidiSnapCandidates({
            grid: GRID,
            contentEndSec: null,
            playheadSourceSec: 1,
            notes: [note(0.5, 1.5)],
            aroundSec: 1,
            radiusSec: 1,
            targets: targets(),
        });
        expect(candidates.map((entry) => entry.kind)).not.toContain("playhead");
        expect(candidates.map((entry) => entry.kind)).not.toContain("note");
    });

    it("打开音符目标后只收集半径内的起止", () => {
        const candidates = collectMidiSnapCandidates({
            grid: GRID,
            contentEndSec: null,
            playheadSourceSec: null,
            notes: [note(0.5, 1.5), note(9, 9.5)],
            aroundSec: 1,
            radiusSec: 0.6,
            targets: targets({ note: true }),
        });
        const notes = candidates.filter((entry) => entry.kind === "note").map((entry) => entry.sec);
        expect(notes.sort()).toEqual([0.5, 1.5]);
    });
});

describe("nearestMidiSnap", () => {
    it("取最近的候选", () => {
        expect(
            nearestMidiSnap(
                [
                    { kind: "grid", sec: 0.125 },
                    { kind: "contentEnd", sec: 0.14 },
                ],
                // 距内容末端 0.005、距格点 0.01 ⇒ 末端更近，赢。
                0.135,
                0.1,
            ),
        ).toEqual({ sec: 0.14, kind: "contentEnd" });
    });

    it("同距离时按优先级：网格 > 内容末端 > 播放头 > 音符", () => {
        expect(
            nearestMidiSnap(
                [
                    { kind: "contentEnd", sec: 0.5 },
                    { kind: "grid", sec: 0.5 },
                ],
                0.5,
                0.1,
            )?.kind,
        ).toBe("grid");
        expect(
            nearestMidiSnap(
                [
                    { kind: "note", sec: 0.5 },
                    { kind: "contentEnd", sec: 0.5 },
                ],
                0.5,
                0.1,
            )?.kind,
        ).toBe("contentEnd");
    });

    it("全部超出阈值 ⇒ null", () => {
        expect(nearestMidiSnap([{ kind: "grid", sec: 1 }], 0, 0.1)).toBeNull();
        expect(nearestMidiSnap([], 0, 1)).toBeNull();
    });
});

describe("withMidiSnapTargets", () => {
    const decorated = withMidiSnapTargets(GRID, {
        contentEndSec: 1.03,
        playheadSourceSec: null,
        notes: [],
        targets: targets(),
        pxPerSec: 100,
    });

    it("其余成员原样委托（它仍然是一个网格）", () => {
        expect(decorated.stepSecAt(0)).toBeCloseTo(GRID.stepSecAt(0), 12);
        expect(decorated.stepSecAt(2)).toBeCloseTo(GRID.stepSecAt(2), 12);
    });

    it("离内容末端更近时吸到末端（而不是最近的格点）", () => {
        // 末端 1.03；最近的格点 1.0。1.02 距末端 0.01、距格点 0.02。
        expect(decorated.snapSec(1.02)).toBeCloseTo(1.03, 9);
    });

    it("网格仍然是兜底：离格点更近时吸到格点", () => {
        // 1.01 距格点 0.01、距末端 0.02。
        expect(decorated.snapSec(1.01)).toBeCloseTo(1.0, 9);
    });

    it("网格**不设阈值**：离得很远也仍然对格（否则读起来就是「吸附坏了」）", () => {
        const far = withMidiSnapTargets(GRID, {
            contentEndSec: null,
            playheadSourceSec: null,
            notes: [],
            targets: targets({ contentEnd: false }),
            pxPerSec: 10,
        });
        // 10px/s 下阈值是 0.8s。内容末端关掉，只留网格：无论离得多远，
        // 网格都给出落点 —— 它是兜底，不是"够近才生效的目标"。
        expect(far.snapSec(0.1)).toBeCloseTo(0.125, 9);
    });

    it("内容末端超出像素阈值时不生效（8px @ 100px/s = 0.08s）", () => {
        const wide = withMidiSnapTargets(GRID, {
            contentEndSec: 1.2,
            playheadSourceSec: null,
            notes: [],
            targets: targets(),
            pxPerSec: 100,
        });
        // 1.1 距末端 0.1 > 0.08 ⇒ 不吸末端；距格点 0.1 也不够近，但网格是兜底。
        expect(wide.snapSec(1.1)).toBeCloseTo(1.125, 9);
    });

    it("关闭内容末端后只剩网格", () => {
        const gridOnly = withMidiSnapTargets(GRID, {
            contentEndSec: 1.03,
            playheadSourceSec: null,
            notes: [],
            targets: targets({ contentEnd: false }),
            pxPerSec: 100,
        });
        expect(gridOnly.snapSec(1.02)).toBeCloseTo(1.0, 9);
    });
});
