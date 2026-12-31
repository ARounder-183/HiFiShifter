import { describe, expect, it } from "vitest";

import type { ClipInfo } from "../../../features/session/sessionTypes";
import {
    buildTempoMapFromTake,
    sourceToProject,
    takeBeatsPerBar,
    type MidiTakeTempoSource,
} from "./midiTimeMapping";

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip",
        trackId: "root",
        name: "Clip",
        startSec: 10,
        lengthSec: 4,
        color: "blue",
        gain: 1,
        muted: false,
        sourceStartSec: 2,
        sourceEndSec: 6,
        playbackRate: 1,
        reversed: false,
        channelMode: 0,
        loopEnabled: false,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 1,
        fadeOutShape: 1,
        fadeInDir: 0,
        fadeOutDir: 0,
        ...overrides,
    } as ClipInfo;
}

function take(overrides: Partial<MidiTakeTempoSource> = {}): MidiTakeTempoSource {
    return { sourceBpm: 0, tempoMap: [], timeSignatures: [], ...overrides };
}

describe("sourceToProject", () => {
    it("maps the trimmed window at rate 1", () => {
        const base = clip();
        expect(sourceToProject(base, 2)).toBeCloseTo(10, 9);
        expect(sourceToProject(base, 4)).toBeCloseTo(12, 9);
        expect(sourceToProject(base, 6)).toBeCloseTo(14, 9);
    });

    it("divides by the playback rate", () => {
        const fast = clip({ playbackRate: 2, lengthSec: 2 });
        // 源域窗口仍是 [2, 6)，但片段只消费其中 4 秒源 → 2 秒工程。
        expect(sourceToProject(fast, 2)).toBeCloseTo(10, 9);
        expect(sourceToProject(fast, 6)).toBeCloseTo(12, 9);

        const slow = clip({ playbackRate: 0.5, lengthSec: 8 });
        expect(sourceToProject(slow, 2)).toBeCloseTo(10, 9);
        expect(sourceToProject(slow, 4)).toBeCloseTo(14, 9);
    });

    it("measures from the right edge when reversed", () => {
        const reversed = clip({ reversed: true, sourceStartSec: 2, sourceEndSec: 6 });
        expect(sourceToProject(reversed, 6)).toBeCloseTo(10, 9);
        expect(sourceToProject(reversed, 2)).toBeCloseTo(14, 9);
        // 窗口之外仍然有线性外延（换算不是定位，I202）：源 8 s 在工程 8 s。
        expect(sourceToProject(reversed, 8)).toBeCloseTo(8, 9);
    });

    it("folds the offset into one loop cycle", () => {
        const looped = clip({
            loopEnabled: true,
            loopPeriodSec: 2,
            lengthSec: 8,
            sourceStartSec: 2,
            sourceEndSec: 10,
        });
        // 源 4 落在第 2 秒 → 一个周期 2 秒 → 折回 0。
        expect(sourceToProject(looped, 4)).toBeCloseTo(10, 9);
        expect(sourceToProject(looped, 8)).toBeCloseTo(10, 9);
        expect(sourceToProject(looped, 5)).toBeCloseTo(11, 9);
    });

    /*
     * 【为什么不是 null】这是**换算**，不是**定位**。钳制或返回 null 会让
     * "点哪儿 → 光标在哪儿 → 画在哪儿"这条往返不闭合（用户点 6 秒、光标画在
     * 4 秒）。窗口之外的源位置给出线性的外延值；"该跳到哪儿"是另一个问题
     * （`resolveMidiSourceSeek`），而它的答案同样不钳制。
     */
    it("keeps the linear extension outside the window", () => {
        expect(sourceToProject(clip(), 1.5)).toBeCloseTo(9.5, 9);
        // 非有限输入仍然按源原点处理（不是 NaN 传播）。
        expect(sourceToProject(clip(), Number.NaN)).toBeCloseTo(8, 9);
    });

    /*
     * 【为什么陈旧 sourceEndSec 必须被忽略】它是**存储**字段：裁剪之后、长度改动
     * 之后都可能还是旧值。正放分支的窗口由 `sourceStart + length × rate` 唯一决定，
     * 读它就等于让"上一次的长度"决定"这一次能点到哪里"。
     */
    it("ignores a stale sourceEndSec in the forward branch", () => {
        expect(sourceToProject(clip({ sourceEndSec: 2 }), 2)).toBeCloseTo(10, 9);
        expect(sourceToProject(clip({ sourceEndSec: 2 }), 6)).toBeCloseTo(14, 9);
    });

    it("keeps positions past the window end (the ruler extends there)", () => {
        expect(sourceToProject(clip(), 7)).toBeCloseTo(15, 9);
    });
});

describe("buildTempoMapFromTake", () => {
    it("returns null when the take carries no tempo information", () => {
        expect(buildTempoMapFromTake(take())).toBeNull();
    });

    it("synthesizes a single point at zero from the take bpm", () => {
        const map = buildTempoMapFromTake(take({ sourceBpm: 140 }));
        expect(map?.points).toHaveLength(1);
        expect(map?.points[0]).toMatchObject({ positionSec: 0, bpm: 140, timeSignature: null });
    });

    it("anchors every tempo event and carries the last one forward", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                tempoMap: [
                    { timeSec: 0, bpm: 100 },
                    { timeSec: 2, bpm: 140 },
                ],
            }),
        );
        expect(map?.points.map((point) => [point.positionSec, point.bpm])).toEqual([
            [0, 100],
            [2, 140],
        ]);
    });

    it("attaches the time signature in force at each point", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                timeSignatures: [{ timeSec: 0, numerator: 3, denominator: 4 }],
            }),
        );
        expect(map?.points[0]?.timeSignature).toEqual({ numerator: 3, denominator: 4 });
        expect(
            takeBeatsPerBar(
                take({ timeSignatures: [{ timeSec: 4, numerator: 6, denominator: 8 }] }),
            ),
        ).toBe(6);
        expect(takeBeatsPerBar(take())).toBeNull();
    });

    it("folds key signatures into the scale of each point (F-12)", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                keySignatures: [
                    { timeSec: 0, sharpsFlats: 0 },
                    { timeSec: 4, sharpsFlats: 2 },
                ],
            }),
        );
        // 调号是变化点：0 秒 C（0 个升号）、4 秒 D（2 个升号）。
        expect(map?.points.map((point) => [point.positionSec, point.scale])).toEqual([
            [0, { key: "C" }],
            [4, { key: "D" }],
        ]);
    });

    it("carries the last key signature forward across tempo-only points", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                tempoMap: [
                    { timeSec: 0, bpm: 120 },
                    { timeSec: 2, bpm: 90 },
                ],
                keySignatures: [{ timeSec: 1, sharpsFlats: -3 }],
            }),
        );
        expect(map?.points.map((point) => [point.positionSec, point.scale])).toEqual([
            [0, null],
            [1, { key: "Eb" }],
            [2, { key: "Eb" }],
        ]);
    });

    it("ignores non-finite key signatures but keeps their neighbours", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                keySignatures: [
                    { timeSec: Number.NaN, sharpsFlats: 4 },
                    { timeSec: 3, sharpsFlats: Number.NaN },
                    { timeSec: 5, sharpsFlats: 1 },
                ],
            }),
        );
        expect(map?.points.map((point) => point.positionSec)).toEqual([0, 5]);
        expect(map?.points[1]?.scale).toEqual({ key: "G" });
    });

    it("returns null for a take with only key signatures (no source-domain time base)", () => {
        // 没有速度信息就没有源域的音乐时间：调号无处安放，只能回落到工程网格。
        expect(
            buildTempoMapFromTake(take({ keySignatures: [{ timeSec: 0, sharpsFlats: 2 }] })),
        ).toBeNull();
    });

    it("sorts unsorted events and ignores non-finite positions", () => {
        const map = buildTempoMapFromTake(
            take({
                sourceBpm: 120,
                tempoMap: [
                    { timeSec: 4, bpm: 150 },
                    { timeSec: Number.NaN, bpm: 90 },
                    { timeSec: 1, bpm: 130 },
                ],
            }),
        );
        expect(map?.points.map((point) => point.positionSec)).toEqual([0, 1, 4]);
        expect(map?.points[0]?.bpm).toBe(120);
    });
});
