/**
 * Parameter-block seams: pure geometry and hit testing.
 *
 * A seam is the boundary between two adjacent same-source blocks. It is a
 * first-class object now, not a field on the left block: render, hover, hit
 * tests and the accessibility layer all consume the same layout output.
 */
import { secToViewportPx, type TimelineAxis } from "../renderKernel/timelineAxis.js";
import { sortParamBlocksByTime } from "./paramBlocks";
import type { MessageKey } from "../../../i18n/messages";

export interface Rect {
    readonly x: number;
    readonly y: number;
    readonly w: number;
    readonly h: number;
}

/** The subset of a block rect needed to lay out its adjacent seam. */
export interface BlockRect {
    readonly id?: string;
    readonly startSec?: number;
    readonly endSec?: number;
    readonly topPx: number;
    readonly heightPx: number;
    readonly selected?: boolean;
}

export interface ParamBlockSeam {
    /** Stable identity: left block + boundary frame. */
    readonly key: string;
    readonly leftId: string;
    readonly rightId: string;
    readonly boundarySec: number;
    /** transitionOutSec: half-width, applied symmetrically around the boundary. */
    readonly halfWidthSec: number;
}

export type ParamBlockSeamSpec = ParamBlockSeam;

export interface ParamBlockSeamGeometry {
    readonly seam: ParamBlockSeam;
    readonly boundaryPX: number;
    /** Union top of both blocks. */
    readonly topY: number;
    /** Union bottom of both blocks. */
    readonly bottomY: number;
    /** Centre of the 24x24 handle hit box. */
    readonly anchorPX: { readonly x: number; readonly y: number };
    readonly anchorRect: Rect;
    readonly rail: {
        readonly startX: number;
        readonly endX: number;
        readonly y: number;
        /** Visual 6x14 end caps. */
        readonly capLeft: Rect;
        readonly capRight: Rect;
        /** 18x18 hit boxes centred on the end caps. */
        readonly capLeftHit: Rect;
        readonly capRightHit: Rect;
    } | null;
    readonly placement: "above" | "below";
}

export interface ParamBlockSeamHit {
    readonly seam: ParamBlockSeam;
    readonly geometry: ParamBlockSeamGeometry;
    readonly target: "anchor" | "left-cap" | "right-cap";
    readonly distance: number;
}

function clamp(value: number, min: number, max: number): number {
    return Math.min(max, Math.max(min, value));
}

function rect(x: number, y: number, w: number, h: number): Rect {
    return { x, y, w, h };
}

/**
 * Adjacent same-source seams, in time order.
 *
 * The predicate is the one the old transition-handle helper used: sorted
 * neighbours, |left.end - right.start| <= 1e-6, and a defined, equal sourceKey.
 */
export function listParamBlockSeams<
    T extends {
        readonly id: string;
        readonly startSec: number;
        readonly endSec: number;
        readonly transitionSec?: number;
        readonly sourceKey?: string;
    },
>(blocks: readonly T[], framePeriodMs = 5): ParamBlockSeam[] {
    const sorted = sortParamBlocksByTime(blocks);
    const fps = Math.max(1, Number.isFinite(framePeriodMs) ? framePeriodMs : 5);
    const seams: ParamBlockSeam[] = [];
    for (let index = 0; index + 1 < sorted.length; index += 1) {
        const left = sorted[index]!;
        const right = sorted[index + 1]!;
        if (Math.abs(left.endSec - right.startSec) > 1e-6) continue;
        if (left.sourceKey === undefined || left.sourceKey !== right.sourceKey) continue;
        const boundarySec = right.startSec;
        const boundaryFrame = Math.round((boundarySec * 1000) / fps);
        seams.push({
            key: left.id + "@" + boundaryFrame,
            leftId: left.id,
            rightId: right.id,
            boundarySec,
            halfWidthSec: Math.max(0, left.transitionSec ?? 0),
        });
    }
    return seams;
}

/**
 * Layout the seam handle and its symmetric rail.
 *
 * The 24x24 anchor box sits 8px above the taller block top, so its bottom edge
 * is topY - 8 and never enters the block-edge resize slop. If it cannot fit
 * above, it moves below the union; if neither fits, it is clamped on-screen.
 */
export function layoutParamBlockSeam(args: {
    readonly seam: ParamBlockSeam;
    readonly left: BlockRect;
    readonly right: BlockRect;
    readonly axis: TimelineAxis;
    readonly viewportHeightPx: number;
}): ParamBlockSeamGeometry {
    const { seam, left, right, axis, viewportHeightPx } = args;
    const boundaryPX = secToViewportPx(axis, seam.boundarySec);
    const leftTop = Number.isFinite(left.topPx) ? left.topPx : 0;
    const rightTop = Number.isFinite(right.topPx) ? right.topPx : 0;
    const leftHeight = Math.max(1, Number.isFinite(left.heightPx) ? left.heightPx : 1);
    const rightHeight = Math.max(1, Number.isFinite(right.heightPx) ? right.heightPx : 1);
    const topY = Math.min(leftTop, rightTop);
    const bottomY = Math.max(leftTop + leftHeight, rightTop + rightHeight);

    const aboveCenterY = topY - 8 - 12;
    const belowCenterY = bottomY + 8 + 12;
    let placement: "above" | "below" = "above";
    let anchorY = aboveCenterY;
    if (aboveCenterY - 12 < 0) {
        placement = "below";
        anchorY = belowCenterY;
        if (belowCenterY + 12 > viewportHeightPx) {
            anchorY = clamp(belowCenterY, 12, Math.max(12, viewportHeightPx - 12));
        }
    }
    const anchorRect = rect(boundaryPX - 12, anchorY - 12, 24, 24);
    const anchorPX = { x: boundaryPX, y: anchorY };

    let rail: ParamBlockSeamGeometry["rail"] = null;
    if (seam.halfWidthSec > 0) {
        const wPx = seam.halfWidthSec * axis.pxPerSec;
        const startX = boundaryPX - wPx;
        const endX = boundaryPX + wPx;
        const y = topY - 12;
        rail = {
            startX,
            endX,
            y,
            capLeft: rect(startX - 3, y - 7, 6, 14),
            capRight: rect(endX - 3, y - 7, 6, 14),
            capLeftHit: rect(startX - 9, y - 9, 18, 18),
            capRightHit: rect(endX - 9, y - 9, 18, 18),
        };
    }
    return {
        seam,
        boundaryPX,
        topY,
        bottomY,
        anchorPX,
        anchorRect,
        rail,
        placement,
    };
}

/**
 * Resolve a pointer x to a whole-frame half-width, using both block lengths.
 *
 * The old implementation only looked at the right block's half-length; that
 * allowed the left side to run past its block and then silently clamp in the
 * curve builder.
 */
export function resolveSeamHalfWidthFrames(args: {
    readonly pointerSec: number;
    readonly boundarySec: number;
    readonly framePeriodMs: number;
    readonly leftFrames: number;
    readonly rightFrames: number;
}): number {
    const fp = Math.max(1, Number.isFinite(args.framePeriodMs) ? args.framePeriodMs : 5);
    const minFrames = Math.max(0, Math.min(args.leftFrames, args.rightFrames));
    const maxFrames = Math.max(1, Math.floor(minFrames / 2));
    const raw = Math.round((Math.abs(args.pointerSec - args.boundarySec) * 1000) / fp);
    const clamped = clamp(raw, 0, maxFrames);
    return clamped < 1 ? 0 : Math.round(clamped);
}

function pointInRect(px: number, py: number, box: Rect): boolean {
    return px >= box.x && px <= box.x + box.w && py >= box.y && py <= box.y + box.h;
}

/**
 * Nearest seam target, or null. A width-0 seam exposes only its anchor; a
 * width>0 seam exposes only its two end-cap hit boxes (the centre and the rail
 * body are deliberately not draggable).
 */
export function hitTestParamBlockSeam(
    point: { readonly clientX: number; readonly localY: number },
    seams: readonly ParamBlockSeam[],
    layouts: readonly ParamBlockSeamGeometry[],
    _axis?: TimelineAxis,
): ParamBlockSeamHit | null {
    const allowed = seams.length > 0 ? new Set(seams.map((seam) => seam.key)) : null;
    let best: ParamBlockSeamHit | null = null;
    for (const geometry of layouts) {
        if (allowed !== null && !allowed.has(geometry.seam.key)) continue;
        const candidates: Array<{
            readonly target: ParamBlockSeamHit["target"];
            readonly box: Rect;
            readonly cx: number;
            readonly cy: number;
        }> = [];
        if (geometry.seam.halfWidthSec <= 0) {
            candidates.push({
                target: "anchor",
                box: geometry.anchorRect,
                cx: geometry.anchorPX.x,
                cy: geometry.anchorPX.y,
            });
        } else if (geometry.rail !== null) {
            candidates.push({
                target: "left-cap",
                box: geometry.rail.capLeftHit,
                cx: geometry.rail.capLeft.x + geometry.rail.capLeft.w / 2,
                cy: geometry.rail.capLeft.y + geometry.rail.capLeft.h / 2,
            });
            candidates.push({
                target: "right-cap",
                box: geometry.rail.capRightHit,
                cx: geometry.rail.capRight.x + geometry.rail.capRight.w / 2,
                cy: geometry.rail.capRight.y + geometry.rail.capRight.h / 2,
            });
        }
        for (const candidate of candidates) {
            if (!pointInRect(point.clientX, point.localY, candidate.box)) continue;
            const distance = Math.hypot(point.clientX - candidate.cx, point.localY - candidate.cy);
            if (best === null || distance < best.distance) {
                best = {
                    seam: geometry.seam,
                    geometry,
                    target: candidate.target,
                    distance,
                };
            }
        }
    }
    return best;
}

/** Pointer dead-zone before a seam drag starts. */
export const PARAM_BLOCK_SEAM_DRAG_DEADZONE_PX = 3;

export function isParamBlockSeamDragBeyondDeadzone(
    start: { readonly clientX: number; readonly clientY: number },
    current: { readonly clientX: number; readonly clientY: number },
    deadzonePx = PARAM_BLOCK_SEAM_DRAG_DEADZONE_PX,
): boolean {
    return (
        Math.hypot(current.clientX - start.clientX, current.clientY - start.clientY) >= deadzonePx
    );
}

export type ParamBlockSeamGestureOutcome = "commit" | "none" | "cancel";

/** One place for the drag-end decision: cancel wins, then unchanged, then commit. */
export function resolveParamBlockSeamGestureOutcome(args: {
    readonly reason: "up" | "cancel";
    readonly aborted: boolean;
    readonly started: boolean;
    readonly startFrames: number;
    readonly targetFrames: number;
}): ParamBlockSeamGestureOutcome {
    if (args.reason !== "up" || args.aborted) return "cancel";
    if (!args.started || Math.round(args.targetFrames) === Math.round(args.startFrames)) {
        return "none";
    }
    return "commit";
}

/** Readout text: the UI always uses the full span; persistence stays half-width. */
export function seamReadoutText(args: {
    readonly halfWidthSec: number;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}): string {
    const halfMs = Math.round(Math.max(0, args.halfWidthSec) * 1000);
    return args.tVars("param_block_seam_readout", {
        total: halfMs * 2,
        half: halfMs,
    });
}
