import { describe, expect, it } from "vitest";
import { resolveMidiEdgeScrollAxes } from "./drawAxisPolicy";

describe("resolveMidiEdgeScrollAxes", () => {
    it("绘制与空手势只有水平轴", () => {
        expect(resolveMidiEdgeScrollAxes({ kind: "draw" })).toEqual({ x: true, y: false });
        expect(resolveMidiEdgeScrollAxes({ kind: "empty" })).toEqual({ x: true, y: false });
    });

    it("拉伸只有水平轴", () => {
        expect(resolveMidiEdgeScrollAxes({ kind: "resize-left" })).toEqual({ x: true, y: false });
        expect(resolveMidiEdgeScrollAxes({ kind: "resize-right" })).toEqual({ x: true, y: false });
    });

    it("移动 / 复制 / 擦除两轴", () => {
        for (const kind of ["move", "copy-move", "erase"] as const) {
            expect(resolveMidiEdgeScrollAxes({ kind })).toEqual({ x: true, y: true });
        }
    });

    it("框选按模式决定轴", () => {
        expect(resolveMidiEdgeScrollAxes({ kind: "menu", marqueeMode: "normal" })).toEqual({
            x: true,
            y: true,
        });
        expect(resolveMidiEdgeScrollAxes({ kind: "menu", marqueeMode: "horizontal" })).toEqual({
            x: true,
            y: false,
        });
        expect(resolveMidiEdgeScrollAxes({ kind: "menu", marqueeMode: "vertical" })).toEqual({
            x: false,
            y: true,
        });
    });

    it("没有手势 = 没有轴", () => {
        expect(resolveMidiEdgeScrollAxes({ kind: "none" })).toEqual({ x: false, y: false });
    });
});
