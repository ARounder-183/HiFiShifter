import { describe, expect, it } from "vitest";
import { createTimelineAxis } from "../../../components/layout/renderKernel/timelineAxis";
import { pitchLatticeSignature, resolvePianoRollSurfaceFrame } from "./surfaceFrame";

const axis = createTimelineAxis({
    pxPerSec: 150,
    scrollLeftPx: 10,
    viewportWidthPx: 401.5,
    dpr: 1.5,
});

describe("resolvePianoRollSurfaceFrame", () => {
    it("axis 是调用方传入的同一个对象", () => {
        const frame = resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            widthPx: 401.5,
            heightPx: 300.25,
            dpr: 1.5,
        });
        expect(frame.axis).toBe(axis);
    });

    it("尺寸与 dpr 原样保留（不取整）", () => {
        const frame = resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            widthPx: 401.5,
            heightPx: 300.25,
            dpr: 1.5,
        });
        expect(frame.widthPx).toBe(401.5);
        expect(frame.heightPx).toBe(300.25);
        expect(frame.dpr).toBe(1.5);
    });

    it("格栅高度使用精确高度", () => {
        const frame = resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            widthPx: 401.5,
            heightPx: 300.25,
            dpr: 1.5,
        });
        expect(frame.pitchLattice.heightPx).toBe(300.25);
        expect(frame.pitchLattice.dpr).toBe(1.5);
    });

    it("同一份输入产出同一份格栅签名", () => {
        const args = {
            axis,
            pitchAxis: { mode: "absolute" as const, valueCenter: 60, valueSpan: 24 },
            widthPx: 401.5,
            heightPx: 300.25,
            dpr: 1.5,
        };
        expect(pitchLatticeSignature(resolvePianoRollSurfaceFrame(args).pitchLattice)).toBe(
            pitchLatticeSignature(resolvePianoRollSurfaceFrame(args).pitchLattice),
        );
    });

    it("高度差 0.5px 会改变签名（不能被取整吞掉）", () => {
        const a = resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            widthPx: 400,
            heightPx: 300.25,
            dpr: 1.5,
        });
        const b = resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            widthPx: 400,
            heightPx: 300.75,
            dpr: 1.5,
        });
        expect(pitchLatticeSignature(a.pitchLattice)).not.toBe(
            pitchLatticeSignature(b.pitchLattice),
        );
    });
});
