/**
 * 画布上的**手画虚线**（唯一的虚线原语）。
 *
 * # 为什么不用 `setLineDash`
 *
 * `ctx.setLineDash` 的段长是按**当前变换**量出来的：叠加层与内容层都按 dpr 设了
 * `setTransform(dpr, …)`，于是同一个 `[4, 4]` 在不同 dpr 下落在不同设备像素列上，
 * 段与段之间还会因为抗锯齿变成半透明。虚线在这里的语义是"这条线不是实体，是一条
 * 规则"（草稿边界、Loop 的循环分界），它必须与实线一样**严格 1 物理像素**、每段都
 * 落在设备列上。
 *
 * # 为什么是一个共用原语
 *
 * 草稿边界与循环分界是同一种记号。两处各写一遍虚线循环，迟早出现一处 4/4、
 * 一处 3/2 —— 并排时一眼看得出来，而且没有任何断言会红。
 */

/** 实线段长度（CSS px）：草稿边界与循环分界同一档。 */
export const DASHED_COLUMN_DASH_PX = 4;
/** 空隙长度（CSS px）。 */
export const DASHED_COLUMN_GAP_PX = 4;

/**
 * 画一列手画的虚线（一串短矩形，每段都落在同一列上）。
 *
 * 线宽与左缘由调用方算好 —— 它们各自有自己的对齐来源（网格线宽表 / 边界线宽表），
 * 这里只负责"沿 y 轴铺段"。
 *
 * @param args.ctx 目标上下文（已按 dpr 设好变换，坐标是 CSS px）。
 * @param args.leftPx 列的左缘（设备列对齐后的 CSS px）。
 * @param args.lineWidth 列宽（CSS px）。
 * @param args.heightPx 列高（CSS px）。
 * @param args.dashPx 实线段长度；缺省 {@link DASHED_COLUMN_DASH_PX}。
 * @param args.gapPx 空隙长度；缺省 {@link DASHED_COLUMN_GAP_PX}。
 */
export function strokeDashedColumn(args: {
    readonly ctx: CanvasRenderingContext2D;
    readonly leftPx: number;
    readonly lineWidth: number;
    readonly heightPx: number;
    readonly dashPx?: number;
    readonly gapPx?: number;
}): void {
    const dash = Math.max(1, args.dashPx ?? DASHED_COLUMN_DASH_PX);
    const gap = Math.max(1, args.gapPx ?? DASHED_COLUMN_GAP_PX);
    const period = dash + gap;
    for (let y = 0; y < args.heightPx; y += period) {
        args.ctx.fillRect(args.leftPx, y, args.lineWidth, Math.min(dash, args.heightPx - y));
    }
}
