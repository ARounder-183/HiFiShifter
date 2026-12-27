/**
 * Pure seam-drag helpers shared by the pointer handler seam branch and its tests.
 *
 * The gesture state itself lives inside the pan/zoom pointer-down hook; these
 * helpers keep the dead-zone and commit/cancel decisions independently testable.
 */
export {
    isParamBlockSeamDragBeyondDeadzone,
    PARAM_BLOCK_SEAM_DRAG_DEADZONE_PX,
    resolveParamBlockSeamGestureOutcome,
    resolveSeamHalfWidthFrames,
} from "../paramBlockSeam";
