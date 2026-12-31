import { describe, expect, it } from "vitest";
import {
    lapAtProject,
    projectToSource,
    projectToSourceInClip,
    resolveClipConsumption,
    resolveClipConsumptionFromClip,
    resolveDraftConsumption,
    seekTargetForSource,
    sourceToProject,
    type ClipConsumptionFacts,
} from "./clipConsumption";

/** 基线夹具：Loop 片段，放置 8 秒，内容 4 秒，源窗口 [0, 4)。 */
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

describe("循环周期 = take 的内容长度（I201）", () => {
    it("内容长度变了，周期跟着变 —— 不是存储的源窗口跨度", () => {
        const before = resolveClipConsumption(base);
        const after = resolveClipConsumption({ ...base, contentLengthSec: 2 });
        expect(before.cycleSec).toBeCloseTo(4, 9);
        expect(after.cycleSec).toBeCloseTo(2, 9);
        /*
         * 存储的源窗口跨度仍然是 4（sourceEnd − sourceStart）—— 它**不是**周期。
         * 这一条钉的就是"不许拿窗口跨度当周期"。
         */
        expect(after.storedWindowEndSec - after.storedWindowStartSec).toBeCloseTo(4, 9);
        expect(after.spanSec).toBeCloseTo(2, 9);
        expect(after.passEndSec - after.passStartSec).toBeCloseTo(2, 9);
    });

    it("工程 13 s 在周期 2 s 时落在源域 1 s（第 2 圈）", () => {
        const c = resolveClipConsumption({ ...base, contentLengthSec: 2 });
        const mapped = projectToSource(c, 13);
        expect(mapped).not.toBeNull();
        expect(mapped!.sourceSec).toBeCloseTo(1, 9);
        expect(mapped!.lap).toBe(1); // 0 基：第 1 圈 = 0
        expect(mapped!.inClip).toBe(true);
    });

    it("宿主给了 SECTION 时周期用宿主的", () => {
        const c = resolveClipConsumption({ ...base, loopPeriodSec: 1, contentLengthSec: 4 });
        expect(c.cycleSec).toBeCloseTo(1, 9);
        expect(c.cycleFromContent).toBe(true);
    });

    it("内容长度未知时退回窗口跨度（不崩、不返回 0）", () => {
        const c = resolveClipConsumption({ ...base, contentLengthSec: null });
        expect(c.cycleSec).toBeCloseTo(4, 9);
        expect(c.cycleFromContent).toBe(false);
    });

    it("非 Loop 没有周期这个概念：cycle = 一遍跨度", () => {
        const c = resolveClipConsumption({ ...base, loopEnabled: false, contentLengthSec: 12 });
        expect(c.cycleSec).toBeCloseTo(8, 9);
        expect(c.cycleFromContent).toBe(false);
        expect(c.laps).toBe(1);
    });

    it("圈数按周期算：放置 8 秒 / 周期 2 秒 = 4 圈", () => {
        expect(resolveClipConsumption({ ...base, contentLengthSec: 2 }).laps).toBe(4);
        // 放置 7 秒 / 周期 2 秒 = 3.5 圈 ⇒ 最后一圈是半圈，仍然算一圈。
        expect(resolveClipConsumption({ ...base, lengthSec: 7, contentLengthSec: 2 }).laps).toBe(4);
    });
});

describe("速率与锚点与引擎逐字一致", () => {
    it("速率沿用引擎的夹取（不另加 [0.1, 10]）", () => {
        // 引擎：finite && > 1e-6 ? rate : 1 —— 0.05 是**合法**速率。
        expect(resolveClipConsumption({ ...base, playbackRate: 0.05 }).rate).toBeCloseTo(0.05, 9);
        expect(resolveClipConsumption({ ...base, playbackRate: 0 }).rate).toBe(1);
        expect(resolveClipConsumption({ ...base, playbackRate: Number.NaN }).rate).toBe(1);
        expect(resolveClipConsumption({ ...base, playbackRate: -3 }).rate).toBe(1);
    });

    it("倒放锚点只钳内容长度上界，不做 max(0)", () => {
        const c = resolveClipConsumption({
            ...base,
            reversed: true,
            sourceStartSec: 0,
            sourceEndSec: 9,
            contentLengthSec: 4,
        });
        expect(c.reverseAnchorSec).toBeCloseTo(4, 9);
        const negative = resolveClipConsumption({
            ...base,
            reversed: true,
            sourceStartSec: -6,
            sourceEndSec: -1,
            contentLengthSec: 4,
        });
        // 负锚点不钳到 0：由 floorMod 环绕。
        expect(negative.reverseAnchorSec).toBeCloseTo(-1, 9);
    });

    it("倒放的非 Loop 片段：一遍跨度是 [se − len·rate, se)", () => {
        const c = resolveClipConsumption({
            ...base,
            loopEnabled: false,
            reversed: true,
            sourceStartSec: 8,
            sourceEndSec: 12,
            lengthSec: 4,
            contentLengthSec: 12,
        });
        expect(c.passStartSec).toBeCloseTo(8, 9);
        expect(c.passEndSec).toBeCloseTo(12, 9);
        expect(c.spanSec).toBeCloseTo(4, 9);
    });

    it("-0 被归一成 0（否则 toBe(0) 会莫名其妙地红）", () => {
        const c = resolveClipConsumption({ ...base, startSec: -0, sourceStartSec: -0 });
        expect(Object.is(c.projectStartSec, 0)).toBe(true);
        expect(Object.is(c.forwardAnchorSec, 0)).toBe(true);
    });
});

describe("交互层：窗口之内有位置，窗口之外没有（I300）", () => {
    it("非 Loop：源 6 s 在放置 4 s 的片段之外 ⇒ 没有落点", () => {
        const c = resolveClipConsumption({
            startSec: 20,
            lengthSec: 4,
            sourceStartSec: 0,
            sourceEndSec: 4,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            loopPeriodSec: null,
            contentLengthSec: 12,
        });
        /*
         * 旧实现把"点 6 秒"线性外延成工程 26 秒 —— 一个不在片段放置范围里、
         * 因而没有这条 take 的声音的位置。正确的答案是"那里没有位置"。
         */
        expect(seekTargetForSource(c, 6, 20)).toBeNull();
        // 总层仍然算得出外延值：鬼影与循环绘制需要它，交互层只是不接受它。
        expect(projectToSource(c, 26)!.sourceSec).toBeCloseTo(6, 9);
        expect(projectToSource(c, 26)!.inClip).toBe(false);
        expect(projectToSourceInClip(c, 26)).toBeNull();
        // 窗口之内两端都可达。
        expect(seekTargetForSource(c, 0, 20)).toBeCloseTo(20, 9);
        expect(seekTargetForSource(c, 4, 20)).toBeCloseTo(24, 9);
    });

    it("Loop 里点第 2 圈的内容，落点留在第 2 圈", () => {
        const c = resolveClipConsumption(base);
        // 播放头 14 s ⇒ 第 2 圈（0 基 lap 1）；点源域 2 s ⇒ 工程 16 s。
        // 旧实现（恒第 1 圈）会给 12 s。
        expect(seekTargetForSource(c, 2, 14)).toBeCloseTo(16, 9);
        expect(projectToSource(c, 16)!.sourceSec).toBeCloseTo(2, 9);
        expect(projectToSource(c, 16)!.lap).toBe(1);
    });

    it("Loop 上窗口之外的源秒不折回窗口内", () => {
        // 放置 18 秒、周期 4 秒、take 8 秒：4.5 圈。
        const c = resolveClipConsumption({
            ...base,
            lengthSec: 18,
            loopPeriodSec: 4,
            contentLengthSec: 8,
        });
        // 源 6 / 10 秒不在 0..4 的周期里。旧实现把 6 折到 2、把 10 折到 2。
        expect(seekTargetForSource(c, 6, 12)).toBeNull();
        expect(seekTargetForSource(c, 10, 12)).toBeNull();
        // 窗口之内照常。
        expect(seekTargetForSource(c, 3.9, 12)).toBeCloseTo(13.9, 9);
        // 总层的取模仍然存在（循环绘制要用），只是不再冒充"位置"。
        expect(sourceToProject(c, 6, 0).projectSec).toBeCloseTo(12, 9);
    });

    it("播放头不在片段里时落第 1 圈", () => {
        const c = resolveClipConsumption({ ...base, contentLengthSec: 2 });
        expect(seekTargetForSource(c, 1, 0)).toBeCloseTo(11, 9);
        expect(lapAtProject(c, 0)).toBe(0);
    });

    it("倒放片段：窗口两端仍然是窗口两端", () => {
        const c = resolveClipConsumption({
            startSec: 20,
            lengthSec: 4,
            sourceStartSec: 8,
            sourceEndSec: 12,
            playbackRate: 1,
            reversed: true,
            loopEnabled: false,
            loopPeriodSec: null,
            contentLengthSec: 12,
        });
        // 倒放消费 [8, 12)：源 12 s 在**工程起点**，源 8 s 在**工程末端**。
        expect(seekTargetForSource(c, 12, 20)).toBeCloseTo(20, 9);
        expect(seekTargetForSource(c, 8, 20)).toBeCloseTo(24, 9);
        // 源 6 s 在窗口之前 —— 倒放的线性外延会往工程后方走，但那里没有位置。
        expect(seekTargetForSource(c, 6, 20)).toBeNull();
    });

    it("片段末端映射到最后一圈的末端，不是绕回起点", () => {
        // 放置 18 秒、周期 4 秒 ⇒ 4.5 圈；末端 18 秒的源位置是 2 秒。
        const c = resolveClipConsumption({
            ...base,
            lengthSec: 18,
            loopPeriodSec: 4,
            contentLengthSec: 8,
        });
        const atEnd = projectToSource(c, 28)!;
        expect(atEnd.sourceSec).toBeCloseTo(2, 9);
        expect(atEnd.lap).toBe(4); // 0 基第 4 圈 = 第 5 圈（最后一圈）
        expect(atEnd.inClip).toBe(true);
    });

    it("圈号在末端钳到 laps − 1（不出现不存在的圈）", () => {
        const c = resolveClipConsumption({ ...base, contentLengthSec: 2 });
        expect(c.laps).toBe(4);
        expect(lapAtProject(c, 18)).toBe(3);
        // 片段之外也不会跑出圈数上界。
        expect(lapAtProject(c, 40)).toBe(3);
    });
});

describe("ClipInfo 形状的入口", () => {
    it("缺 sourceEndSec 时派生成 起点 + 长度 × 速率（不读成 0）", () => {
        const c = resolveClipConsumptionFromClip({
            startSec: 4,
            lengthSec: 6,
            sourceStartSec: 2,
            sourceEndSec: undefined,
            playbackRate: 2,
            reversed: false,
            loopEnabled: false,
            midiTakeLengthSec: 12,
        });
        expect(c.storedWindowEndSec).toBeCloseTo(14, 9);
        expect(c.spanSec).toBeCloseTo(12, 9);
    });

    it("midiTakeLengthSec 就是内容长度", () => {
        const c = resolveClipConsumptionFromClip({
            startSec: 10,
            lengthSec: 8,
            sourceStartSec: 0,
            sourceEndSec: 4,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            midiTakeLengthSec: 2,
        });
        expect(c.cycleSec).toBeCloseTo(2, 9);
    });

    it("草稿 take 与工程域同坐标系", () => {
        const draft = resolveDraftConsumption(8);
        expect(draft.projectStartSec).toBe(0);
        expect(draft.spanSec).toBe(8);
        expect(projectToSource(draft, 3)!.sourceSec).toBeCloseTo(3, 9);
        expect(seekTargetForSource(draft, 3, 0)).toBeCloseTo(3, 9);
    });
});

describe("退化的片段", () => {
    it("零长非 Loop 片段没有可映射的跨度（返回 null，而不是 0）", () => {
        const c = resolveClipConsumption({
            ...base,
            loopEnabled: false,
            lengthSec: 0,
            contentLengthSec: 0,
        });
        expect(projectToSource(c, 10)).toBeNull();
    });

    it("零长 Loop 片段的周期仍然来自存储窗口（不会塌成 0）", () => {
        const c = resolveClipConsumption({ ...base, lengthSec: 0, contentLengthSec: 0 });
        expect(c.cycleSec).toBeCloseTo(4, 9);
        expect(projectToSource(c, 10)!.sourceSec).toBeCloseTo(0, 9);
    });

    it("非有限输入返回 null", () => {
        const c = resolveClipConsumption(base);
        expect(projectToSource(c, Number.NaN)).toBeNull();
    });
});
