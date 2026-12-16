/**
 * 预览预算的纯契约。
 *
 * 【要钉死什么】不管片段多长、音符多密、Loop 周期多离谱，**迭代次数都有上界**，
 * 而且降级只允许发生在「分辨率」这一维 —— 内容的首尾必须还在。
 */
import { beforeEach, describe, expect, it } from "vitest";

import {
    MIDI_PREVIEW_BASE_FRAME_PERIOD_MS,
    MIDI_PREVIEW_MAX_CELL_VISITS,
    MIDI_PREVIEW_MAX_CURVE_FRAMES,
    MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS,
    planPreviewBudget,
    reportPreviewBudgetDegradation,
    resetPreviewBudgetTelemetryForTests,
} from "./midiPreviewBudget";
import { drainEditTelemetry, resetEditTelemetryForTests } from "../session/editTelemetry";

const base = {
    contentDurSec: 60,
    playbackRate: 1,
    noteCount: 100,
    widthPx: 300,
    heightPx: 40,
    loopEnabled: false,
} as const;

beforeEach(() => {
    resetPreviewBudgetTelemetryForTests();
    resetEditTelemetryForTests();
});

describe("planPreviewBudget · 帧周期", () => {
    it("短片段不降级：帧周期仍是 5 ms", () => {
        for (const clipLengthSec of [0.5, 5, 60]) {
            const budget = planPreviewBudget({ ...base, clipLengthSec });
            expect(budget.framePeriodMs).toBe(MIDI_PREVIEW_BASE_FRAME_PERIOD_MS);
            expect(budget.degraded).toBe(false);
            expect(budget.reason).toBeNull();
        }
    });

    it("四档长度下槽位数恒不超过常量（含 6000 s 的病态片段）", () => {
        for (const clipLengthSec of [5, 60, 600, 6000]) {
            const budget = planPreviewBudget({ ...base, clipLengthSec });
            expect(budget.maxCurveFrames).toBeLessThanOrEqual(MIDI_PREVIEW_MAX_CURVE_FRAMES);
            // 降级后仍要覆盖整条片段：帧数 × 周期 ≈ 片段长度。
            const coveredSec = (budget.maxCurveFrames * budget.framePeriodMs) / 1000;
            expect(Math.abs(coveredSec - clipLengthSec)).toBeLessThan(clipLengthSec * 0.01 + 0.05);
        }
    });

    it("600 s 恰好落在预算内，6000 s 才放大帧周期（2 的幂）", () => {
        expect(planPreviewBudget({ ...base, clipLengthSec: 600 }).framePeriodMs).toBe(5);
        const long = planPreviewBudget({ ...base, clipLengthSec: 6000 });
        expect(long.reason).toBe("curve-frames");
        expect(long.framePeriodMs).toBeGreaterThan(5);
        // 2 的幂：除以基础周期之后仍是 2 的整数次幂。
        const ratio = long.framePeriodMs / MIDI_PREVIEW_BASE_FRAME_PERIOD_MS;
        expect(Number.isInteger(Math.log2(ratio))).toBe(true);
    });

    it("降级后曲线至少还有两帧（不会退化成空）", () => {
        for (const clipLengthSec of [1e5, 1e6]) {
            expect(
                planPreviewBudget({ ...base, clipLengthSec }).maxCurveFrames,
            ).toBeGreaterThanOrEqual(2);
        }
    });
});

describe("planPreviewBudget · occurrence 迭代", () => {
    it("非 Loop：迭代数 = 音符数，普通密度不降级", () => {
        const budget = planPreviewBudget({ ...base, clipLengthSec: 10, noteCount: 1000 });
        expect(budget.reason).toBeNull();
        expect(budget.estimatedOccurrences).toBe(1000);
    });

    it("十万音符 + 300px 片段：迭代本身没超，但栅格访问超了", () => {
        // 这一条把「两个预算各管一件事」钉死：迭代上限不拦它，单元格上限才拦。
        const budget = planPreviewBudget({ ...base, clipLengthSec: 10, noteCount: 100_000 });
        expect(budget.reason).toBe("cells");
        expect(budget.estimatedOccurrences).toBe(100_000);
    });

    it("病态 Loop（0.1 s 周期 × 1 万音符）被判为超预算", () => {
        // 这正是「Loop 源 + 长片段」会挂死的输入：115 s / 0.1 s ≈ 1151 轮 × 1 万音符。
        const budget = planPreviewBudget({
            ...base,
            clipLengthSec: 115,
            contentDurSec: 0.1,
            noteCount: 10_000,
            loopEnabled: true,
        });
        expect(budget.reason).toBe("occurrences");
        expect(budget.estimatedOccurrences).toBe(MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS);
        expect(budget.maxOccurrenceIterations).toBe(MIDI_PREVIEW_MAX_OCCURRENCE_ITERATIONS);
    });

    it("Loop 速率加快时轮数按 rate 折算", () => {
        const slow = planPreviewBudget({
            ...base,
            clipLengthSec: 100,
            contentDurSec: 10,
            noteCount: 1000,
            loopEnabled: true,
        });
        const fast = planPreviewBudget({
            ...base,
            clipLengthSec: 100,
            contentDurSec: 10,
            playbackRate: 2,
            noteCount: 1000,
            loopEnabled: true,
        });
        expect(fast.estimatedOccurrences).toBeGreaterThan(slow.estimatedOccurrences);
    });
});

describe("planPreviewBudget · 栅格访问", () => {
    it("宽视口 + 高密度被判为超预算", () => {
        const budget = planPreviewBudget({
            ...base,
            clipLengthSec: 60,
            noteCount: 100_000,
            widthPx: 4096,
        });
        expect(budget.reason).toBe("cells");
        expect(budget.maxCellVisits).toBe(MIDI_PREVIEW_MAX_CELL_VISITS);
    });

    it("降级原因只报最靠前的那一条（帧周期优先）", () => {
        const budget = planPreviewBudget({
            ...base,
            clipLengthSec: 6000,
            noteCount: 100_000,
            widthPx: 4096,
        });
        expect(budget.reason).toBe("curve-frames");
    });
});

describe("reportPreviewBudgetDegradation", () => {
    it("未降级时不产生任何埋点", () => {
        reportPreviewBudgetDegradation("clip", planPreviewBudget({ ...base, clipLengthSec: 5 }));
        expect(drainEditTelemetry().events).toHaveLength(0);
    });

    it("同一 clip 同一原因只报一次（Slip 期间每帧都会调用）", () => {
        const budget = planPreviewBudget({ ...base, clipLengthSec: 6000 });
        for (let index = 0; index < 50; index += 1) {
            reportPreviewBudgetDegradation("clip-a", budget);
        }
        const events = drainEditTelemetry().events.filter((e) => e.kind === "midi.preview.budget");
        expect(events).toHaveLength(1);
        expect(events[0]!.fields.reason).toBe("curve-frames");
        expect(events[0]!.fields.clipId).toBe("clip-a");
    });

    it("不同 clip 各自上报一次", () => {
        const budget = planPreviewBudget({ ...base, clipLengthSec: 6000 });
        reportPreviewBudgetDegradation("clip-a", budget);
        reportPreviewBudgetDegradation("clip-b", budget);
        const events = drainEditTelemetry().events.filter((e) => e.kind === "midi.preview.budget");
        expect(events).toHaveLength(2);
    });
});
