import { describe, expect, it, vi } from "vitest";
import { createParamWindowJitterReporter } from "./paramWindowJitter";

describe("param window jitter reporter", () => {
    it("does not emit for the first sample or for an unchanged window", () => {
        const emit = vi.fn();
        const reporter = createParamWindowJitterReporter({ emit, now: () => 0 });
        expect(
            reporter.note("track|pitch", { startFrame: 10, frameCount: 20, source: "effect" }),
        ).toBe(false);
        expect(
            reporter.note("track|pitch", { startFrame: 10, frameCount: 20, source: "refresh" }),
        ).toBe(false);
        expect(emit).not.toHaveBeenCalled();
    });

    it("emits one line when the window changes", () => {
        const emit = vi.fn();
        const reporter = createParamWindowJitterReporter({ emit, now: () => 1_000 });
        reporter.note("track|pitch", { startFrame: 10, frameCount: 20, source: "effect" });
        expect(
            reporter.note("track|pitch", { startFrame: 11, frameCount: 20, source: "viewport" }),
        ).toBe(true);
        expect(emit).toHaveBeenCalledWith({
            scope: "track|pitch",
            from: { startFrame: 10, frameCount: 20, source: "effect" },
            to: { startFrame: 11, frameCount: 20, source: "viewport" },
        });
    });

    it("throttles repeated jitter inside the interval", () => {
        const emit = vi.fn();
        let now = 1_000;
        const reporter = createParamWindowJitterReporter({
            emit,
            now: () => now,
            intervalMs: 5_000,
        });
        reporter.note("scope", { startFrame: 0, frameCount: 10, source: "effect" });
        expect(reporter.note("scope", { startFrame: 1, frameCount: 10, source: "viewport" })).toBe(
            true,
        );
        now = 2_000;
        expect(reporter.note("scope", { startFrame: 0, frameCount: 10, source: "viewport" })).toBe(
            false,
        );
        now = 6_500;
        expect(reporter.note("scope", { startFrame: 1, frameCount: 10, source: "viewport" })).toBe(
            true,
        );
        expect(emit).toHaveBeenCalledTimes(2);
    });
});
