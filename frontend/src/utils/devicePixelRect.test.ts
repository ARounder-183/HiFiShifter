import { describe, expect, it } from "vitest";
import { deviceSpan } from "./devicePixelRect";

describe("deviceSpan", () => {
    it("左缘与宽度都落在整数物理像素边界", () => {
        for (const dpr of [1, 1.25, 1.5, 2]) {
            for (let phase = 0; phase < 1; phase += 0.1) {
                const span = deviceSpan(10.3 + phase, 3, dpr);
                expect(Number.isInteger(span.physicalLeft)).toBe(true);
                expect(Number.isInteger(span.physicalWidth)).toBe(true);
                expect(span.physicalWidth).toBeGreaterThan(0);
                expect(span.left * dpr).toBeCloseTo(span.physicalLeft, 8);
            }
        }
    });

    it("滚动只改变左缘，不改变同一根柱的物理宽度", () => {
        for (const dpr of [1, 1.25, 1.5, 2]) {
            const widths = [];
            for (let x = 0; x < 10; x += 0.37) {
                widths.push(deviceSpan(x, 3, dpr).physicalWidth);
            }
            expect(new Set(widths).size).toBe(1);
        }
    });

    it("最小物理像素宽度不会消失", () => {
        expect(deviceSpan(0, 0, 2).physicalWidth).toBe(1);
    });
});
