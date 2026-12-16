/**
 * 可达层（I300）：**窗口之内是位置，窗口之外是"没有位置"**。
 *
 * 这一组用例的存在理由是四条实测缺陷：点 6 秒得到 16 秒、Loop 把窗口外的源秒
 * 折回窗口内、标尺与卷帘给出两个答案、片段末端绕回起点。四条的共同成因是
 * "换算对任何输入都有答案"，于是"有没有位置"从来没有被问过。
 *
 * 所以这里测的不是"某个函数返回什么"，而是**可达性的边界**：窗口内每 0.25 秒
 * 都可达且互逆，窗口外 1e-3 秒就不可达；部分末圈只在前几圈可达；末端属于最后
 * 一圈。任何一条被放松，"点哪儿、光标去哪儿"就会在边界上重新裂开。
 */
import { describe, expect, it } from "vitest";

import {
    nearestReachableLap,
    projectToSource,
    projectToSourceInClip,
    resolveClipConsumption,
    resolveDraftConsumption,
    seekTargetForSource,
    sourceToProjectInClip,
    type ClipConsumption,
    type ClipConsumptionFacts,
} from "./clipConsumption";

const RATES = [0.25, 0.5, 1, 2, 4] as const;
const REVERSED = [false, true] as const;
const PERIODS = [1, 4, 16] as const;
const PLACEMENTS = [2, 8, 10, 20] as const;

/** 基线夹具：非 Loop，放置 4 秒、内容 4 秒。 */
const plain: ClipConsumptionFacts = {
    startSec: 10,
    lengthSec: 4,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
    contentLengthSec: 4,
};

/** 窗口内的采样点（两端各让开 1/4 秒，不踩边界）。 */
function samplesInside(c: ClipConsumption, stepSec = 0.25): number[] {
    const out: number[] = [];
    for (let offset = stepSec; offset < c.spanSec; offset += stepSec) {
        out.push(c.reversed ? c.passEndSec - offset : c.passStartSec + offset);
    }
    return out;
}

describe("G-REACHABLE-SEEK · 非 Loop：窗口内互逆，窗口外一律 null", () => {
    for (const rate of RATES) {
        for (const reversed of REVERSED) {
            it(`rate=${rate} reversed=${reversed}`, () => {
                const c = resolveClipConsumption({ ...plain, playbackRate: rate, reversed });
                for (const sourceSec of samplesInside(c)) {
                    const mapped = sourceToProjectInClip(c, sourceSec, 0);
                    expect(mapped, `源 ${sourceSec} 应当可达`).not.toBeNull();
                    const back = projectToSourceInClip(c, mapped!.projectSec);
                    expect(back, `工程 ${mapped!.projectSec} 应当可达`).not.toBeNull();
                    expect(back!.sourceSec).toBeCloseTo(sourceSec, 6);
                    expect(back!.lap).toBe(0);
                }
                // 窗口之外 1e-3 秒就不可达 —— 不是"钳到端点"，是"没有位置"。
                const outsideBefore = c.passStartSec - 1e-3;
                const outsideAfter = c.passEndSec + 1e-3;
                expect(sourceToProjectInClip(c, outsideBefore, 0)).toBeNull();
                expect(sourceToProjectInClip(c, outsideAfter, 0)).toBeNull();
                // 总层对同样两个输入仍然有值（鬼影需要），但 inClip 是 false。
                expect(projectToSource(c, c.projectStartSec - 1e-3)!.inClip).toBe(false);
                expect(
                    projectToSource(c, c.projectStartSec + c.projectLengthSec + 1e-3)!.inClip,
                ).toBe(false);
            });
        }
    }
});

describe("G-REACHABLE-SEEK · Loop：所有圈内可达，周期之外不折回", () => {
    for (const period of PERIODS) {
        for (const placement of PLACEMENTS) {
            it(`周期=${period} 放置=${placement}`, () => {
                const c = resolveClipConsumption({
                    ...plain,
                    lengthSec: placement,
                    loopEnabled: true,
                    loopPeriodSec: period,
                    contentLengthSec: period,
                });
                for (const sourceSec of samplesInside(c)) {
                    // 每一圈里都可达（除非被部分末圈切掉）。
                    for (let lap = 0; lap < c.laps; lap += 1) {
                        const mapped = sourceToProjectInClip(c, sourceSec, lap);
                        const local = lap * c.cycleSec + (sourceSec - c.passStartSec);
                        const inLastPartial = local > c.projectLengthSec * c.rate + 1e-9;
                        if (inLastPartial) {
                            expect(mapped, `第 ${lap} 圈应当是部分末圈之外`).toBeNull();
                        } else {
                            expect(mapped, `第 ${lap} 圈应当可达`).not.toBeNull();
                            expect(projectToSourceInClip(c, mapped!.projectSec)!.lap).toBe(lap);
                        }
                    }
                    // 圈号上界之外没有位置。
                    expect(sourceToProjectInClip(c, sourceSec, c.laps)).toBeNull();
                }
                /*
                 * 周期之外的源秒：旧实现按 floorMod 折回窗口内。这是本计划要
                 * 消灭的那条缺陷，必须在周期 + 1e-3 上就拒绝。
                 */
                const beyond = c.passStartSec + c.spanSec + 1e-3;
                expect(sourceToProjectInClip(c, beyond, 0)).toBeNull();
                expect(seekTargetForSource(c, beyond, c.projectStartSec)).toBeNull();
            });
        }
    }
});

describe("G-REACHABLE-SEEK · 部分末圈", () => {
    it("放置 10 秒、周期 4 秒 ⇒ 第 3 圈只有 2 秒，源 3 秒在末圈不可达", () => {
        const c = resolveClipConsumption({
            ...plain,
            lengthSec: 10,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 4,
        });
        expect(c.laps).toBe(3);
        expect(sourceToProjectInClip(c, 3, 0)).not.toBeNull();
        expect(sourceToProjectInClip(c, 3, 1)).not.toBeNull();
        expect(sourceToProjectInClip(c, 3, 2)).toBeNull();
        // 从前一圈往外找：首选末圈不可达时退回第 2 圈（0 基 1）。
        expect(nearestReachableLap(c, 3, 2)).toBe(1);
        expect(nearestReachableLap(c, 3, 0)).toBe(0);
        // 完全不可达（窗口之外）时没有圈。
        expect(nearestReachableLap(c, 9, 0)).toBeNull();
    });

    it("放置 18 秒、周期 4 秒 ⇒ 4.5 圈，末端属于最后一圈", () => {
        const c = resolveClipConsumption({
            ...plain,
            lengthSec: 18,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 8,
        });
        expect(c.laps).toBe(5);
        const atEnd = projectToSource(c, c.projectStartSec + 18)!;
        expect(atEnd.lap).toBe(4);
        expect(atEnd.sourceSec).toBeCloseTo(2, 9);
        // 末端的工程秒在交互层也应当是可达的（它就是片段自己的右边界）。
        expect(projectToSourceInClip(c, c.projectStartSec + 18)).not.toBeNull();
    });
});

describe("G-REACHABLE-SEEK · 末端与退化输入", () => {
    it("非 Loop 的窗口外：总层外延，交互层 null", () => {
        const c = resolveClipConsumption(plain);
        // 片段 [10, 14]：工程 16 秒是线性外延的源 6 秒。
        expect(projectToSource(c, 16)!.sourceSec).toBeCloseTo(6, 9);
        expect(projectToSourceInClip(c, 16)).toBeNull();
        expect(seekTargetForSource(c, 6, 12)).toBeNull();
    });

    it("零跨度片段：全部 null，不抛异常", () => {
        const c = resolveClipConsumption({ ...plain, lengthSec: 0, contentLengthSec: 0 });
        expect(projectToSourceInClip(c, 10)).toBeNull();
        expect(sourceToProjectInClip(c, 0, 0)).toBeNull();
        expect(seekTargetForSource(c, 0, 10)).toBeNull();
        expect(nearestReachableLap(c, 0, 0)).toBeNull();
    });

    it("非有限输入：全部 null", () => {
        const c = resolveClipConsumption(plain);
        expect(projectToSourceInClip(c, Number.NaN)).toBeNull();
        expect(sourceToProjectInClip(c, Number.NaN, 0)).toBeNull();
        expect(seekTargetForSource(c, Number.NaN, 10)).toBeNull();
        expect(nearestReachableLap(c, Number.NaN, 0)).toBeNull();
    });

    it("草稿：窗口是 [起点, 起点 + 长度]，窗口外不跳", () => {
        const draft = resolveDraftConsumption(8, 12);
        expect(draft.projectStartSec).toBe(12);
        expect(seekTargetForSource(draft, 7.9, 0)).toBeCloseTo(19.9, 9);
        expect(seekTargetForSource(draft, 8.1, 0)).toBeNull();
        expect(seekTargetForSource(draft, -0.1, 0)).toBeNull();
    });

    it("倒放的短 Loop：窗口从锚点末端往回取，不是从起点往前取", () => {
        // 放置 2 秒、周期 4 秒 ⇒ 只播 2 秒；倒放从锚点末端往回 2 秒。
        const c = resolveClipConsumption({
            ...plain,
            lengthSec: 2,
            loopEnabled: true,
            loopPeriodSec: 4,
            reversed: true,
            sourceStartSec: 0,
            sourceEndSec: 4,
            contentLengthSec: 4,
        });
        // 存储窗口仍然是一整个周期 [0,4]；**可达**的只有从末端往回 2 秒的 [2,4]。
        expect(c.passEndSec).toBeCloseTo(4, 9);
        expect(c.passStartSec).toBeCloseTo(0, 9);
        // 源 3 秒在可达窗口内 ⇒ 距末端 1 秒 ⇒ 工程 11 秒。
        expect(sourceToProjectInClip(c, 3, 0)!.projectSec).toBeCloseTo(11, 9);
        // 源 1 秒在可达窗口之外（距末端 3 秒 > 放置 2 秒）⇒ 没有位置。
        expect(sourceToProjectInClip(c, 1, 0)).toBeNull();
    });

    it("圈号搜索在超大 laps 上不退化（上限 1000 圈）", () => {
        const c = resolveClipConsumption({
            ...plain,
            lengthSec: 60_000,
            loopEnabled: true,
            loopPeriodSec: 0.05,
            contentLengthSec: 0.05,
        });
        expect(c.laps).toBeGreaterThan(1_000_000);
        // 末圈不可达（部分末圈之外）时仍然要能在有界时间里给出答案。
        const started = Date.now();
        const lap = nearestReachableLap(c, 0.04, 0);
        expect(Date.now() - started).toBeLessThan(50);
        expect(lap).toBe(0);
    });
});

describe("G-REACHABLE-SEEK · 往返在窗口内严格闭合", () => {
    it("source → project → source 在 Loop 的每一圈上都闭合", () => {
        const c = resolveClipConsumption({
            ...plain,
            lengthSec: 10,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 4,
        });
        for (const sourceSec of [0.5, 1.5, 2.5, 3.5]) {
            for (let lap = 0; lap < c.laps; lap += 1) {
                const mapped = sourceToProjectInClip(c, sourceSec, lap);
                if (!mapped) continue;
                const back = projectToSourceInClip(c, mapped.projectSec)!;
                expect(back.sourceSec).toBeCloseTo(sourceSec, 6);
                expect(back.lap).toBe(lap);
            }
        }
    });
});
