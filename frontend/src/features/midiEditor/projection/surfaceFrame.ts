/**
 * 参数编辑器主画布的**完整表面帧**：横向轴 + 纵向音高格栅 + 精确尺寸 + dpr。
 *
 * 预览层不再自己 `resolvePitchLattice`：它消费主画布这一帧用的**同一个对象**。
 * 两个 canvas 因此不是"约定相等"，而是同一性。
 */
import type { TimelineAxis } from "../../../components/layout/renderKernel/timelineAxis";
import { resolvePitchLattice, type PitchAxisSpec, type PitchLattice } from "./pitchLattice";

export interface PianoRollSurfaceFrame {
    readonly axis: TimelineAxis;
    readonly pitchLattice: PitchLattice;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly dpr: number;
}

export function resolvePianoRollSurfaceFrame(args: {
    readonly axis: TimelineAxis;
    readonly pitchAxis: PitchAxisSpec;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly dpr: number;
}): PianoRollSurfaceFrame {
    return {
        axis: args.axis,
        pitchLattice: resolvePitchLattice({
            axis: args.pitchAxis,
            heightPx: args.heightPx,
            dpr: args.dpr,
        }),
        widthPx: args.widthPx,
        heightPx: args.heightPx,
        dpr: args.dpr,
    };
}

/** 格栅签名（缓存键用；对象本身带闭包，不能直接进键）。 */
export function pitchLatticeSignature(lattice: PitchLattice): string {
    return [
        lattice.mode,
        lattice.firstPitch,
        lattice.lastPitch,
        Math.round(lattice.heightPx * 1000),
        Math.round(lattice.dpr * 1000),
        Math.round(lattice.blockHeightPx * 1000),
    ].join("|");
}
