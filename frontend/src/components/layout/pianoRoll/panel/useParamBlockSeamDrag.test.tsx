import { describe, expect, it } from "vitest";
import {
    isParamBlockSeamDragBeyondDeadzone,
    resolveParamBlockSeamGestureOutcome,
    resolveSeamHalfWidthFrames,
} from "./useParamBlockSeamDrag";

describe("seam drag — dead zone and no-jump start", () => {
    it("does not activate inside the 3px dead zone", () => {
        expect(
            isParamBlockSeamDragBeyondDeadzone(
                { clientX: 10, clientY: 20 },
                { clientX: 12, clientY: 20 },
            ),
        ).toBe(false);
        expect(
            isParamBlockSeamDragBeyondDeadzone(
                { clientX: 10, clientY: 20 },
                { clientX: 13, clientY: 20 },
            ),
        ).toBe(true);
    });

    it("pressing an end cap has no jump: pointer distance resolves back to startFrames", () => {
        const args = {
            boundarySec: 1,
            framePeriodMs: 5,
            leftFrames: 200,
            rightFrames: 200,
        };
        expect(resolveSeamHalfWidthFrames({ ...args, pointerSec: 1.05 })).toBe(10);
        expect(resolveSeamHalfWidthFrames({ ...args, pointerSec: 0.95 })).toBe(10);
        // Centre handle (width 0) dragging either side grows symmetrically.
        expect(resolveSeamHalfWidthFrames({ ...args, pointerSec: 1.1 })).toBe(20);
        expect(resolveSeamHalfWidthFrames({ ...args, pointerSec: 0.9 })).toBe(20);
    });
});

describe("seam drag — end decision", () => {
    it("commits once only for an up gesture with a changed width", () => {
        expect(
            resolveParamBlockSeamGestureOutcome({
                reason: "up",
                aborted: false,
                started: true,
                startFrames: 4,
                targetFrames: 9,
            }),
        ).toBe("commit");
        expect(
            resolveParamBlockSeamGestureOutcome({
                reason: "up",
                aborted: false,
                started: true,
                startFrames: 4,
                targetFrames: 4,
            }),
        ).toBe("none");
    });

    it("Escape / pointercancel never commits", () => {
        expect(
            resolveParamBlockSeamGestureOutcome({
                reason: "cancel",
                aborted: true,
                started: true,
                startFrames: 4,
                targetFrames: 9,
            }),
        ).toBe("cancel");
        expect(
            resolveParamBlockSeamGestureOutcome({
                reason: "up",
                aborted: true,
                started: true,
                startFrames: 4,
                targetFrames: 9,
            }),
        ).toBe("cancel");
    });
});
