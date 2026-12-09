/**
 * Loop 曲线的「一个环 + 平铺」必须与**逐圈写入**的朴素实现逐帧相同。
 *
 * 【为什么这条测试是这次改造的准入条件】平铺是纯优化：它把
 * 「每枚音符 × 每个回绕周期」的写入换成「一个周期 + 一次 memcpy」。任何
 * 语义偏差（首帧偏移、末周期截断、跨周期长音符）都会让曲线与音频相位错开，
 * 而错开在界面上看起来「就是这样」—— 没有人会怀疑。因此参照实现保留逐圈写入
 * 的双层循环（它不做任何平铺），用随机 fixture 对拍。
 *
 * 【参照实现为什么从 −1 圈开始】"源位置落在音符内部就发声"是唯一判据（与试听
 * `midi_preview::note_age` 同一把尺子）。上一圈那次出现的尾音可能压在片段
 * 起点之后 —— 那是**正在响**的内容，参照实现漏掉它就等于把缺陷当成标准。
 */
import { describe, expect, it } from "vitest";

import {
    FRAME_PERIOD_MS,
    generateMidiCurveFromNotes,
    type LoopCycleDescriptor,
} from "./pitchCurve";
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

/** 旧实现（逐字保留的双层循环）：对拍参照。 */
function referenceCurve(args: {
    notes: ReadonlyArray<{ startSec: number; endSec: number; note: number }>;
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
             * 【为什么从 −1 圈开始】判据是"源位置落在音符内部就发声"。`first + len`
             * 越过一个周期时，**上一圈**那次出现仍有尾音压在片段起点之后 ——
             * 漏掉它，左缘修剪一点点就会让那几枚音符从曲线上整块消失，而试听照常
             * 在响。参照实现必须是**正确**的那个，否则对拍只会把缺陷钉死。
             */
            for (
                let cycleOffset = -cycleFrames;
                cycleOffset < targetFrames;
                cycleOffset += cycleFrames
            ) {
                const writeStart = Math.max(0, cycleOffset + firstStartFrame);
                const writeEnd = Math.min(cycleOffset + firstStartFrame + lenFrames, targetFrames);
                if (writeStart >= writeEnd) continue;
                for (let frame = writeStart; frame < writeEnd; frame++) {
                    if (!Number.isFinite(curve[frame]) || noteValue > curve[frame]!) {
                        curve[frame] = noteValue;
                    }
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
        for (let frame = noteStartFrame; frame < writeEnd; frame++) {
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

describe("generateMidiCurveFromNotes · Loop 平铺对拍", () => {
    it("48 组（速率 × 方向 × Loop × 周期）逐帧相同", () => {
        let cases = 0;
        for (const playbackRate of [1, 2, 0.5]) {
            for (const reversed of [false, true]) {
                for (const cycleSec of [0.05, 0.3, 2]) {
                    for (const fillGaps of [false, true]) {
                        const random = rng(1000 + cases);
                        const notes = Array.from({ length: 24 }, (_, index) => {
                            const startSec = random() * cycleSec * 2;
                            return {
                                startSec,
                                endSec: startSec + 0.02 + random() * 0.2,
                                note: 48 + Math.floor(random() * 24) + index * 0,
                            };
                        });
                        const args = {
                            notes,
                            clipLengthSec: 3,
                            sourceStartSec: 0,
                            sourceEndSec: cycleSec,
                            playbackRate,
                            reversed,
                            fillGaps,
                            loopCycle: {
                                cycleSec,
                                fwdAnchorSec: 0,
                                revAnchorEndSec: cycleSec,
                                cycleFromMedia: true,
                            } as LoopCycleDescriptor,
                        };
                        const actual = generateMidiCurveFromNotes(
                            args.notes,
                            args.clipLengthSec,
                            args.sourceStartSec,
                            args.sourceEndSec,
                            args.playbackRate,
                            args.reversed,
                            args.fillGaps,
                            args.loopCycle,
                        );
                        const expected = referenceCurve(args);
                        expect(actual.length).toBe(expected.length);
                        for (let frame = 0; frame < expected.length; frame += 1) {
                            const a = actual[frame]!;
                            const b = expected[frame]!;
                            if (Number.isNaN(b)) {
                                expect(
                                    Number.isNaN(a),
                                    `rate=${playbackRate} rev=${reversed} cycle=${cycleSec} fill=${fillGaps} frame=${frame}`,
                                ).toBe(true);
                            } else {
                                expect(
                                    a,
                                    `rate=${playbackRate} rev=${reversed} cycle=${cycleSec} fill=${fillGaps} frame=${frame}`,
                                ).toBe(b);
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }
        expect(cases).toBe(36);
    });

    it("病态周期（0.05 s）在 120 s 片段上仍然瞬时完成", () => {
        const notes = Array.from({ length: 500 }, (_, index) => ({
            startSec: index * 0.001,
            endSec: index * 0.001 + 0.03,
            note: 48 + (index % 24),
        }));
        const started = Date.now();
        const curve = generateMidiCurveFromNotes(notes, 120, 0, 0.05, 1, false, false, {
            cycleSec: 0.05,
            fwdAnchorSec: 0,
            revAnchorEndSec: 0.05,
            cycleFromMedia: true,
        });
        const elapsed = Date.now() - started;
        expect(curve.length).toBe(24_000);
        // 旧实现在这条输入上是 500 × 2400 = 120 万次内层写入；这里给一个宽松上界。
        expect(elapsed).toBeLessThan(500);
    });
});

describe("generateMidiCurveFromNotes · 帧周期预算", () => {
    it("帧周期放大后数组按比例变短，且值仍落在同一时间点", () => {
        const notes = [{ startSec: 0, endSec: 1, note: 60 }];
        const fine = generateMidiCurveFromNotes(notes, 4, 0, 4, 1, false, false, null);
        const coarse = generateMidiCurveFromNotes(notes, 4, 0, 4, 1, false, false, null, {
            framePeriodMs: 10,
        });
        expect(fine.length).toBe(800);
        expect(coarse.length).toBe(400);
        // 0..1 s 的音符在 10 ms 下占前 100 帧。
        expect(coarse.slice(0, 100).every((value) => value === 60)).toBe(true);
        expect(Number.isNaN(coarse[200]!)).toBe(true);
    });
});
