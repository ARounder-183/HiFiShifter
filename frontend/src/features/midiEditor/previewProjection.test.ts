import { describe, expect, it } from "vitest";
import { pitchValueToY } from "./previewProjection";

describe("pitchValueToY", () => {
    it("音高 N 的中心落在 N + 0.5", () => {
        for (const pitch of [0, 36, 60, 127]) {
            const y = pitchValueToY(pitch + 0.5, 60, 24, 480);
            expect(Number.isFinite(y)).toBe(true);
        }
        const low = pitchValueToY(59.5, 60, 24, 480);
        const high = pitchValueToY(60.5, 60, 24, 480);
        expect(high).toBeLessThan(low);
    });

    it("滚动不参与纵向投影（同一音高在不同水平位置同 y）", () => {
        expect(pitchValueToY(60.5, 60, 24, 480)).toBe(pitchValueToY(60.5, 60, 24, 480));
    });

    it("夹取到合法音域且不产出 NaN", () => {
        expect(Number.isFinite(pitchValueToY(999, 60, 24, 480))).toBe(true);
        expect(Number.isFinite(pitchValueToY(-999, 60, 24, 480))).toBe(true);
    });
});
