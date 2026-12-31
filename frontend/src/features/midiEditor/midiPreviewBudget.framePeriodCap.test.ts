/**
 * 帧周期放大循环的**终止性**（D-12 / G-08）。
 *
 * 【要钉死什么】循环的进展量是 `curveFrames`，而它由 `clipLengthSec` 算出。
 * 上游一旦给出 `Infinity` 或天文数字，循环就永远不终止 —— 而它跑在主线程上。
 * 这里的断言分两层：非有限长度被**夹成 0**（不降级、不循环），天文数字在
 * `MAX_FRAME_PERIOD_DOUBLINGS` 次之后**必须**停下来。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_PREVIEW_BASE_FRAME_PERIOD_MS,
    MIDI_PREVIEW_MAX_FRAME_PERIOD_DOUBLINGS,
    planPreviewBudget,
    resetPreviewBudgetTelemetryForTests,
} from "./midiPreviewBudget";

function budget(clipLengthSec: number) {
    resetPreviewBudgetTelemetryForTests();
    return planPreviewBudget({
        clipLengthSec,
        contentDurSec: null,
        playbackRate: 1,
        noteCount: 10,
        widthPx: 800,
        heightPx: 200,
        loopEnabled: false,
    });
}

describe("planPreviewBudget · 帧周期上界", () => {
    it("非有限长度：立即返回，不降级（长度被夹成 0）", () => {
        for (const length of [Number.POSITIVE_INFINITY, Number.NaN, -5]) {
            const planned = budget(length);
            expect(planned.framePeriodMs).toBe(MIDI_PREVIEW_BASE_FRAME_PERIOD_MS);
            expect(planned.maxCurveFrames).toBe(1);
            expect(planned.degraded).toBe(false);
        }
    });

    it("★ 天文数字长度：在 MAX_FRAME_PERIOD_DOUBLINGS 次之后停下", () => {
        const planned = budget(1e300);
        expect(planned.degraded).toBe(true);
        expect(planned.reason).toBe("curve-frames");
        expect(planned.framePeriodMs).toBe(
            MIDI_PREVIEW_BASE_FRAME_PERIOD_MS * 2 ** MIDI_PREVIEW_MAX_FRAME_PERIOD_DOUBLINGS,
        );
    });

    it("真实长度按 2 的幂降级（10 000 s ⇒ 160 ms 帧周期）", () => {
        const planned = budget(10_000);
        expect(planned.framePeriodMs).toBe(160);
        expect(planned.reason).toBe("curve-frames");
        expect(planned.maxCurveFrames).toBeLessThanOrEqual(120_000);
    });

    it("600 s 以内的片段不降级（预算不该惩罚正常片段）", () => {
        const planned = budget(600);
        expect(planned.framePeriodMs).toBe(MIDI_PREVIEW_BASE_FRAME_PERIOD_MS);
        expect(planned.degraded).toBe(false);
    });
});
