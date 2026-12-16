/**
 * 内容域投影与旧实现的**逐帧对拍**（48 组）。
 *
 * 【为什么这是本模块唯一的准入条件】这条路径是「重写数学」。任何等价性假设
 * 一旦不成立（首帧偏移、末周期截断、倒放镜像、速率缩放、fillGaps），曲线就会
 * 与音频相位错开 —— 而错开在界面上看起来「就是这样」，没有人会怀疑。
 * 因此参照实现保留**逐圈写入**的双层循环（不做任何平铺），用组合矩阵对拍，
 * NaN 视为相等。参照实现本身必须是正确的那一个 —— 它从 −1 圈开始，因为上一圈
 * 那次出现的尾音可能压在片段起点之后（详见 `projectLoop` 的说明）。
 */
import { describe, expect, it } from "vitest";

import {
    CURVE_BASE_FRAME_PERIOD_MS,
    fillCurveFromIntervals,
    projectCurveToClip,
    type CurveInterval,
    type CurveNote,
    type CurveProjectionStats,
} from "./midiCurveDomain";
import { FRAME_PERIOD_MS, type LoopCycleDescriptor } from "./pitchCurve";
import { modEuclid } from "../../utils/loopRender";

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

/** 旧实现（逐字保留）：对拍参照。 */
function reference(args: {
    notes: readonly CurveNote[];
    clipLengthSec: number;
    sourceStartSec: number;
    sourceEndSec: number;
    playbackRate: number;
    reversed: boolean;
    fillGaps: boolean;
    loopCycle: LoopCycleDescriptor | null;
}): number[] {
    const fp = FRAME_PERIOD_MS;
    const targetFrames = Math.max(1, Math.round((args.clipLengthSec * 1000) / fp));
    const curve = new Array<number>(targetFrames).fill(Number.NaN);
    const pr = args.playbackRate > 0 ? args.playbackRate : 1;
    const srcTotalLen = args.sourceEndSec - args.sourceStartSec;
    for (const note of args.notes) {
        if (args.loopCycle && note.endSec - note.startSec > 1e-9) {
            const { cycleSec, fwdAnchorSec, revAnchorEndSec } = args.loopCycle;
            const u0 = args.reversed
                ? modEuclid(revAnchorEndSec - note.endSec, cycleSec)
                : modEuclid(note.startSec - fwdAnchorSec, cycleSec);
            const firstStartFrame = Math.round(((u0 / pr) * 1000) / fp);
            const lenFrames = Math.max(
                1,
                Math.round((((note.endSec - note.startSec) / pr) * 1000) / fp),
            );
            const cycleFrames = Math.max(1, Math.round(((cycleSec / pr) * 1000) / fp));
            const noteValue = note.note;
            /*
             * 【为什么从 −1 圈开始】"源位置落在音符内部就发声"是唯一判据（与试听
             * `midi_preview::note_age` 同一把尺子）。`first + len` 越过一个周期
             * 时，**上一圈**那次出现的尾音压在片段起点之后 —— 那是正在响的内容，
             * 参照实现漏掉它就等于把缺陷当成标准。
             */
            for (
                let cycleOffset = -cycleFrames;
                cycleOffset < targetFrames;
                cycleOffset += cycleFrames
            ) {
                const writeStart = Math.max(0, cycleOffset + firstStartFrame);
                const writeEnd = Math.min(cycleOffset + firstStartFrame + lenFrames, targetFrames);
                if (writeStart >= writeEnd) continue;
                for (let frame = writeStart; frame < writeEnd; frame += 1) {
                    if (!Number.isFinite(curve[frame]) || noteValue > curve[frame]!)
                        curve[frame] = noteValue;
                }
            }
            continue;
        }
        if (note.endSec <= args.sourceStartSec || note.startSec >= args.sourceEndSec) continue;
        const relStart = Math.max(0, note.startSec - args.sourceStartSec);
        const relEnd = Math.min(srcTotalLen, note.endSec - args.sourceStartSec);
        if (relEnd <= relStart) continue;
        const [effStart, effEnd] = args.reversed
            ? [Math.max(0, srcTotalLen - relEnd), Math.min(srcTotalLen, srcTotalLen - relStart)]
            : [relStart, relEnd];
        if (effEnd <= effStart) continue;
        const noteStartFrame = Math.round(((effStart / pr) * 1000) / fp);
        const noteEndFrame = Math.round(((effEnd / pr) * 1000) / fp);
        const writeEnd = Math.min(noteEndFrame, targetFrames);
        for (let frame = noteStartFrame; frame < writeEnd; frame += 1) {
            if (!Number.isFinite(curve[frame]) || note.note > curve[frame]!)
                curve[frame] = note.note;
        }
    }
    if (args.fillGaps && curve.length > 0) {
        let first = -1;
        for (let i = 0; i < curve.length; i += 1)
            if (Number.isFinite(curve[i])) {
                first = i;
                break;
            }
        let last = -1;
        for (let i = curve.length - 1; i >= 0; i -= 1)
            if (Number.isFinite(curve[i])) {
                last = i;
                break;
            }
        if (first >= 0 && last > first) {
            let lastPitch = Number.NaN;
            for (let i = first; i <= last; i += 1) {
                if (Number.isFinite(curve[i])) lastPitch = curve[i]!;
                else if (Number.isFinite(lastPitch)) curve[i] = lastPitch;
            }
        }
    }
    return curve;
}

function expectSameCurve(actual: number[], expected: number[], label: string): void {
    expect(actual.length, label).toBe(expected.length);
    for (let frame = 0; frame < expected.length; frame += 1) {
        const a = actual[frame]!;
        const b = expected[frame]!;
        if (Number.isNaN(b)) {
            expect(Number.isNaN(a), `${label} frame=${frame}`).toBe(true);
        } else {
            expect(a, `${label} frame=${frame}`).toBe(b);
        }
    }
}

describe("projectCurveToClip · 48 组对拍", () => {
    it("2 速率 × 正放/倒放 × Loop 开/关 × 3 种 trim × fillGaps 开/关", () => {
        let cases = 0;
        const trims = [
            { sourceStartSec: 0, sourceEndSec: 4, label: "full" },
            { sourceStartSec: 0.7, sourceEndSec: 3.1, label: "trimmed" },
            { sourceStartSec: -0.5, sourceEndSec: 4.5, label: "padded" },
        ] as const;
        for (const playbackRate of [1, 1.5]) {
            for (const reversed of [false, true]) {
                for (const loopEnabled of [false, true]) {
                    for (const trim of trims) {
                        for (const fillGaps of [false, true]) {
                            const random = rng(7000 + cases);
                            const notes: CurveNote[] = Array.from({ length: 18 }, (_, index) => {
                                const startSec = random() * 4.5 - 0.3;
                                return {
                                    startSec,
                                    endSec: startSec + 0.05 + random() * 0.4,
                                    note: 45 + Math.floor(random() * 30) + index * 0,
                                };
                            });
                            const args = {
                                notes,
                                clipLengthSec: 3,
                                sourceStartSec: trim.sourceStartSec,
                                sourceEndSec: trim.sourceEndSec,
                                playbackRate,
                                reversed,
                                fillGaps,
                                loopCycle: loopEnabled
                                    ? ({
                                          cycleSec: 1.5,
                                          fwdAnchorSec: trim.sourceStartSec,
                                          revAnchorEndSec: trim.sourceEndSec,
                                          cycleFromMedia: true,
                                      } as LoopCycleDescriptor)
                                    : null,
                            };
                            const label = `rate=${playbackRate} rev=${reversed} loop=${loopEnabled} trim=${trim.label} fill=${fillGaps}`;
                            expectSameCurve(projectCurveToClip(args), reference(args), label);
                            cases += 1;
                        }
                    }
                }
            }
        }
        expect(cases).toBe(48);
    });
});

describe("projectCurveToClip · 代价结构", () => {
    it("区间数与帧数由输入规模决定，**与音符长度无关**", () => {
        const build = (noteLengthSec: number) => {
            const notes: CurveNote[] = Array.from({ length: 500 }, (_, index) => ({
                startSec: index * 0.2,
                endSec: index * 0.2 + noteLengthSec,
                note: 48 + (index % 24),
            }));
            const stats: CurveProjectionStats = { intervals: 0, frames: 0 };
            projectCurveToClip({
                notes,
                clipLengthSec: 100,
                sourceStartSec: 0,
                sourceEndSec: 100,
                playbackRate: 1,
                reversed: false,
                fillGaps: false,
                loopCycle: null,
                stats,
            });
            return stats;
        };
        const short = build(0.1);
        const long = build(5);
        expect(long.intervals).toBe(short.intervals);
        expect(long.frames).toBe(short.frames);
        // 区间数 ≤ 音符数（每枚音符一个区间），与「每枚音符写多少帧」无关。
        expect(short.intervals).toBeLessThanOrEqual(500);
        expect(short.frames).toBe(20_000);
    });

    it("Loop 下区间数 ≤ 音符数 × 2（跨回绕边界折成两段，一个环就够）", () => {
        const notes: CurveNote[] = Array.from({ length: 300 }, (_, index) => ({
            startSec: index * 0.01,
            endSec: index * 0.01 + 0.9,
            note: 60,
        }));
        const stats: CurveProjectionStats = { intervals: 0, frames: 0 };
        projectCurveToClip({
            notes,
            clipLengthSec: 60,
            sourceStartSec: 0,
            sourceEndSec: 1,
            playbackRate: 1,
            reversed: false,
            fillGaps: false,
            loopCycle: { cycleSec: 1, fwdAnchorSec: 0, revAnchorEndSec: 1, cycleFromMedia: true },
            stats,
        });
        expect(stats.intervals).toBeLessThanOrEqual(notes.length * 2);
        // 只扫**一个**环（一个周期），不是「每帧 × 轮数」，也不再是「首圈 + 环」两份。
        expect(stats.frames).toBe(200);
    });
});

describe("fillCurveFromIntervals", () => {
    it("重叠区间取最大音高；区间外是 NaN", () => {
        const intervals: CurveInterval[] = [
            { startFrame: 0, endFrame: 3, value: 60 },
            { startFrame: 2, endFrame: 5, value: 64 },
            { startFrame: 1, endFrame: 4, value: 62 },
        ];
        expect(fillCurveFromIntervals(6, intervals)).toEqual([60, 62, 64, 64, 64, Number.NaN]);
    });

    it("乱序输入与越界区间都被正确处理", () => {
        const intervals: CurveInterval[] = [
            { startFrame: 4, endFrame: 99, value: 70 },
            { startFrame: -5, endFrame: 2, value: 55 },
        ];
        expect(fillCurveFromIntervals(5, intervals)).toEqual([55, 55, Number.NaN, Number.NaN, 70]);
    });

    it("空区间数组返回全 NaN，不抛错", () => {
        expect(fillCurveFromIntervals(3, [])).toEqual([Number.NaN, Number.NaN, Number.NaN]);
    });
});

describe("常量", () => {
    it("本模块的默认帧周期与 pitchCurve 的常量一致", () => {
        expect(CURVE_BASE_FRAME_PERIOD_MS).toBe(FRAME_PERIOD_MS);
    });
});
