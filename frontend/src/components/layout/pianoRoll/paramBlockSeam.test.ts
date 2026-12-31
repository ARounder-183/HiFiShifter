import { describe, expect, it } from "vitest";
import { createTimelineAxis } from "../renderKernel/timelineAxis.js";
import {
    hitTestParamBlockSeam,
    layoutParamBlockSeam,
    listParamBlockSeams,
    resolveSeamHalfWidthFrames,
    seamReadoutText,
} from "./paramBlockSeam";

const axis = createTimelineAxis({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 800 });

describe("listParamBlockSeams", () => {
    it("lists only adjacent blocks with a known equal source and keeps transitionSec as half width", () => {
        const seams = listParamBlockSeams([
            { id: "a", startSec: 0, endSec: 1, transitionSec: 0.2, sourceKey: "s" },
            { id: "b", startSec: 1, endSec: 2, sourceKey: "s" },
            { id: "c", startSec: 2.5, endSec: 3, sourceKey: "s" },
            { id: "d", startSec: 3, endSec: 4, sourceKey: "other" },
            { id: "e", startSec: 4, endSec: 5 },
        ]);
        expect(seams).toEqual([
            {
                key: "a@200",
                leftId: "a",
                rightId: "b",
                boundarySec: 1,
                halfWidthSec: 0.2,
            },
        ]);
    });

    it("does not join adjacent blocks without a source identity", () => {
        expect(
            listParamBlockSeams([
                { id: "a", startSec: 0, endSec: 1 },
                { id: "b", startSec: 1, endSec: 2 },
            ]),
        ).toEqual([]);
    });
});

describe("layoutParamBlockSeam", () => {
    const seam = {
        key: "a@200",
        leftId: "a",
        rightId: "b",
        boundarySec: 1,
        halfWidthSec: 0.1,
    };

    it("places a 24x24 anchor above the union top with bottom at topY - 8", () => {
        const geometry = layoutParamBlockSeam({
            seam,
            left: { topPx: 100, heightPx: 20 },
            right: { topPx: 130, heightPx: 20 },
            axis,
            viewportHeightPx: 400,
        });
        expect(geometry.topY).toBe(100);
        expect(geometry.bottomY).toBe(150);
        expect(geometry.placement).toBe("above");
        expect(geometry.anchorPX).toEqual({ x: 100, y: 80 });
        expect(geometry.anchorRect).toEqual({ x: 88, y: 68, w: 24, h: 24 });
        expect(geometry.anchorRect.y + geometry.anchorRect.h).toBe(geometry.topY - 8);
    });

    it("builds a symmetric rail with 6x14 caps and 18x18 cap hit boxes", () => {
        const geometry = layoutParamBlockSeam({
            seam,
            left: { topPx: 100, heightPx: 20 },
            right: { topPx: 100, heightPx: 20 },
            axis,
            viewportHeightPx: 400,
        });
        expect(geometry.rail).toMatchObject({
            startX: 90,
            endX: 110,
            y: 88,
            capLeft: { x: 87, y: 81, w: 6, h: 14 },
            capRight: { x: 107, y: 81, w: 6, h: 14 },
            capLeftHit: { x: 81, y: 79, w: 18, h: 18 },
            capRightHit: { x: 101, y: 79, w: 18, h: 18 },
        });
    });

    it("flips below when above does not fit, and clamps to the viewport when neither fits", () => {
        const below = layoutParamBlockSeam({
            seam,
            left: { topPx: 10, heightPx: 20 },
            right: { topPx: 20, heightPx: 20 },
            axis,
            viewportHeightPx: 400,
        });
        expect(below.placement).toBe("below");
        expect(below.anchorPX.y).toBe(40 + 20);

        const clamped = layoutParamBlockSeam({
            seam,
            left: { topPx: 0, heightPx: 390 },
            right: { topPx: 0, heightPx: 390 },
            axis,
            viewportHeightPx: 400,
        });
        expect(clamped.placement).toBe("below");
        expect(clamped.anchorRect.y).toBeGreaterThanOrEqual(0);
        expect(clamped.anchorRect.y + clamped.anchorRect.h).toBeLessThanOrEqual(400);
    });

    it("has no rail at width zero", () => {
        const geometry = layoutParamBlockSeam({
            seam: { ...seam, halfWidthSec: 0 },
            left: { topPx: 100, heightPx: 20 },
            right: { topPx: 100, heightPx: 20 },
            axis,
            viewportHeightPx: 400,
        });
        expect(geometry.rail).toBeNull();
    });
});

describe("resolveSeamHalfWidthFrames", () => {
    it("uses the shorter of the two blocks, not just the right block", () => {
        expect(
            resolveSeamHalfWidthFrames({
                pointerSec: 10,
                boundarySec: 1,
                framePeriodMs: 5,
                leftFrames: 10,
                rightFrames: 100,
            }),
        ).toBe(5);
    });

    it("quantizes by frame period and treats sub-frame distances as zero", () => {
        expect(
            resolveSeamHalfWidthFrames({
                pointerSec: 1.0009,
                boundarySec: 1,
                framePeriodMs: 5,
                leftFrames: 100,
                rightFrames: 100,
            }),
        ).toBe(0);
        expect(
            resolveSeamHalfWidthFrames({
                pointerSec: 1.011,
                boundarySec: 1,
                framePeriodMs: 5,
                leftFrames: 100,
                rightFrames: 100,
            }),
        ).toBe(2);
    });
});

describe("hitTestParamBlockSeam", () => {
    const makeGeometry = (boundarySec: number, halfWidthSec: number, key: string) => {
        const seam = { key, leftId: "a", rightId: "b", boundarySec, halfWidthSec };
        return {
            seam,
            geometry: layoutParamBlockSeam({
                seam,
                left: { topPx: 100, heightPx: 20 },
                right: { topPx: 100, heightPx: 20 },
                axis,
                viewportHeightPx: 400,
            }),
        };
    };

    it("hits the anchor at width zero and not the rail body at width > 0", () => {
        const zero = makeGeometry(1, 0, "a@200");
        expect(
            hitTestParamBlockSeam({ clientX: 100, localY: 80 }, [zero.seam], [zero.geometry], axis)
                ?.target,
        ).toBe("anchor");

        const wide = makeGeometry(1, 0.1, "a@200");
        expect(
            hitTestParamBlockSeam({ clientX: 100, localY: 88 }, [wide.seam], [wide.geometry], axis),
        ).toBeNull();
        expect(
            hitTestParamBlockSeam({ clientX: 90, localY: 88 }, [wide.seam], [wide.geometry], axis)
                ?.target,
        ).toBe("left-cap");
        expect(
            hitTestParamBlockSeam({ clientX: 110, localY: 88 }, [wide.seam], [wide.geometry], axis)
                ?.target,
        ).toBe("right-cap");
    });

    it("picks only the nearest seam when two hit boxes overlap", () => {
        const first = makeGeometry(1, 0, "a@200");
        const second = makeGeometry(1.1, 0, "c@220");
        const seams = [first.seam, second.seam];
        const layouts = [first.geometry, second.geometry];
        expect(
            hitTestParamBlockSeam({ clientX: 104, localY: 80 }, seams, layouts, axis)?.seam.key,
        ).toBe("a@200");
        expect(
            hitTestParamBlockSeam({ clientX: 106, localY: 80 }, seams, layouts, axis)?.seam.key,
        ).toBe("c@220");
    });
});

describe("seamReadoutText", () => {
    it("uses total span in the UI and keeps the half value for the side note", () => {
        const tVars = (_key: string, vars: Record<string, string | number>) =>
            vars.total + "/" + vars.half;
        expect(seamReadoutText({ halfWidthSec: 0.125, tVars })).toBe("250/125");
    });
});
