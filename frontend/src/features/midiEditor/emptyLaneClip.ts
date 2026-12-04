/**
 * 空轨双击 → 新建 MIDI 片段的位置与长度（M-03）。
 *
 * # 为什么落点是"小节起点"而不是指针的精确秒
 *
 * 新建的片段长度就是一**小节**。从指针所在小节的起点开始，双击得到的永远是一条
 * 与网格对齐、且不会与相邻片段重叠的片段；落在指针的精确位置则会得到"半小节起、
 * 一小节长"的片段 —— 每一次都要手动对齐。
 *
 * # 为什么同一小节已有内容就拒绝
 *
 * 时间轴允许重叠，但"双击空白"的语义是"这里什么都没有，给我一条"。若这一小节
 * 里已经有片段（哪怕指针恰好落在它的空隙上），再建一条会叠在一起：用户看到的
 * 是"双击之后多了一条盖住原来的片段"，而原本他只想要一次播放头跳转。
 *
 * 拒绝时返回 `null`，调用方退回 seek —— 双击仍然有可见结果。
 */

/** 判定所需的最小片段形状。 */
export interface EmptyLaneClipLike {
    readonly trackId: string;
    readonly startSec: number;
    readonly lengthSec: number;
}

export interface EmptyLaneClipPlan {
    /** 片段起点（小节对齐，秒）。 */
    readonly startSec: number;
    /** 片段长度（= 一小节，秒）。 */
    readonly lengthSec: number;
}

/**
 * 算出"双击空轨空白"要建的片段。
 *
 * @param args 轨道、指针时间、小节长度、现有片段
 * @returns 可创建的位置与长度；该小节已被占用时返回 `null`
 */
export function planEmptyLaneMidiClip(args: {
    readonly trackId: string;
    readonly timeSec: number;
    readonly barSec: number;
    readonly clips: readonly EmptyLaneClipLike[];
}): EmptyLaneClipPlan | null {
    const barSec = Number.isFinite(args.barSec) && args.barSec > 1e-6 ? args.barSec : 2;
    const timeSec = Number.isFinite(args.timeSec) ? Math.max(0, args.timeSec) : 0;
    const startSec = Math.floor(timeSec / barSec) * barSec;
    const endSec = startSec + barSec;
    const occupied = args.clips.some(
        (clip) =>
            clip.trackId === args.trackId &&
            clip.startSec < endSec - 1e-6 &&
            clip.startSec + clip.lengthSec > startSec + 1e-6,
    );
    return occupied ? null : { startSec, lengthSec: barSec };
}
