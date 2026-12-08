import { describe, expect, it } from "vitest";
import {
    projectToSource,
    projectToSourceInClip,
    resolveClipConsumption,
    sourceToProject,
    sourceToProjectInClip,
    type ClipConsumption,
    type ClipConsumptionFacts,
} from "./clipConsumption";

/*
 * 小网格穷举，不引入 fast-check（仓库没有这个依赖）。
 *
 * 与 @@windowMapping.property.test.ts@@ 同一个风格：把"域"压到十几个组合上，
 * 但每一条都真的算过一遍。它拦的不是"某个特殊的速率"，而是"某个分支漏了 mod"
 * 或"某个分支把两端写反了" —— 那两类错在小网格上就会现形。
 */

const RATES = [0.25, 0.5, 1, 2, 4] as const;
const REVERSED = [false, true] as const;
const LOOP = [false, true] as const;
const CONTENT = [1, 4, 16] as const;

const base: ClipConsumptionFacts = {
    startSec: 10,
    lengthSec: 8,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    loopPeriodSec: null,
    contentLengthSec: 4,
};

/** 一遍取用跨度之内的 8 个采样点（两端各让开 1/9，避免踩在边界上）。 */
function samplesInPass(c: ClipConsumption): number[] {
    const out: number[] = [];
    for (let index = 1; index <= 8; index += 1) {
        const offset = (index / 9) * c.spanSec;
        out.push(c.reversed ? c.passEndSec - offset : c.passStartSec + offset);
    }
    return out;
}

describe("source → project → source 在全部组合上互逆", () => {
    for (const rate of RATES) {
        for (const reversed of REVERSED) {
            for (const loop of LOOP) {
                for (const content of CONTENT) {
                    it(
                        "rate=" +
                            rate +
                            " reversed=" +
                            reversed +
                            " loop=" +
                            loop +
                            " content=" +
                            content,
                        () => {
                            const c = resolveClipConsumption({
                                ...base,
                                playbackRate: rate,
                                reversed,
                                loopEnabled: loop,
                                contentLengthSec: content,
                            });
                            for (const sourceSec of samplesInPass(c)) {
                                const projectSec = sourceToProject(c, sourceSec, 0).projectSec;
                                const back = projectToSource(c, projectSec);
                                expect(back, "映射不出工程位置").not.toBeNull();
                                expect(back!.sourceSec).toBeCloseTo(sourceSec, 6);
                            }
                        },
                    );
                }
            }
        }
    }
});

describe("project → source → project 在非 Loop 上严格互逆（含片段之外）", () => {
    for (const rate of RATES) {
        for (const reversed of REVERSED) {
            it("rate=" + rate + " reversed=" + reversed, () => {
                const c = resolveClipConsumption({
                    ...base,
                    playbackRate: rate,
                    reversed,
                    loopEnabled: false,
                    contentLengthSec: 4,
                });
                for (let index = -6; index <= 24; index += 1) {
                    const projectSec = c.projectStartSec + index * 0.5;
                    const mapped = projectToSource(c, projectSec);
                    expect(mapped, "非 Loop 恒有答案").not.toBeNull();
                    expect(sourceToProject(c, mapped!.sourceSec, 0).projectSec).toBeCloseTo(
                        projectSec,
                        6,
                    );
                }
            });
        }
    }
});

describe("工程域 → 源域在片段内是连续的（没有跳变）", () => {
    it("非 Loop 上相邻两点映射后仍然相邻", () => {
        const c = resolveClipConsumption({ ...base, loopEnabled: false, contentLengthSec: 4 });
        for (let index = 0; index < 16; index += 1) {
            const a = projectToSource(c, c.projectStartSec + index * 0.5)!;
            const b = projectToSource(c, c.projectStartSec + (index + 1) * 0.5)!;
            expect(Math.abs(b.sourceSec - a.sourceSec)).toBeCloseTo(0.5 * c.rate, 6);
        }
    });
});

/*
 * 可达层与总层的关系：**同一个算术，多一条判据**。
 *
 * 这条属性同时钉两件事：
 *   1. 交互层绝不接受总层认为"不在片段里"的位置（不是另一套换算）；
 *   2. 交互层接受的位置，其源秒与总层给出的完全一致（不是另一套取模）。
 *
 * 少了任何一半，都会出现"点这里、线画在那里"——两层各算各的那种缺陷。
 */
describe("交互层是总层加一条判据，不是第二套换算", () => {
    for (const rate of RATES) {
        for (const reversed of REVERSED) {
            for (const loop of LOOP) {
                for (const content of CONTENT) {
                    it(
                        "rate=" +
                            rate +
                            " reversed=" +
                            reversed +
                            " loop=" +
                            loop +
                            " content=" +
                            content,
                        () => {
                            const c = resolveClipConsumption({
                                ...base,
                                playbackRate: rate,
                                reversed,
                                loopEnabled: loop,
                                contentLengthSec: content,
                            });
                            const total = c.projectLengthSec * c.rate;
                            for (
                                let index = -8;
                                index <= Math.ceil(total / c.cycleSec) * 8 + 8;
                                index += 1
                            ) {
                                const projectSec = c.projectStartSec + (index * c.cycleSec) / 8;
                                const strict = projectToSourceInClip(c, projectSec);
                                const loose = projectToSource(c, projectSec)!;
                                if (strict == null) {
                                    expect(loose.inClip).toBe(false);
                                    continue;
                                }
                                expect(loose.inClip).toBe(true);
                                expect(strict.sourceSec).toBeCloseTo(loose.sourceSec, 9);
                                expect(strict.lap).toBe(loose.lap);
                                // 反向：从源秒回到工程秒，必须回到同一圈。
                                const back = sourceToProjectInClip(c, strict.sourceSec, strict.lap);
                                expect(back).not.toBeNull();
                                expect(back!.projectSec).toBeCloseTo(projectSec, 6);
                            }
                        },
                    );
                }
            }
        }
    }
});
