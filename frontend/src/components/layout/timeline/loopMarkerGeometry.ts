/**
 * Loop 回绕 / 媒体边界 "▽" 的**唯一一份扫描线几何**。
 *
 * 【为什么需要共享】这个标记有两个消费者：WebGL 波形面（把每行展开成一对顶点）
 * 与 Canvas 细节层（把每行填成一个设备像素高的矩形）。此前两边各写一遍
 * "size = clamp(height × 0.16) / halfWidth = size × 0.62 / 逐行收窄 / 贴边裁剪"，
 * 任何一边改一个系数，同一条 Clip 上音频 lane 与 MIDI lane 的三角就会一大一小。
 *
 * 【坐标约定】`xPx` / `topPx` / `heightPx` / 裁剪边界都是 CSS px；`y` 是
 * **设备行中心**（CSS px）。行厚恰好一个设备像素（`1 / dpr`），行距同样按设备
 * 像素取整 —— 这是波形面包络列的既有栅格，标记必须落在同一张栅格上，否则
 * 分数 DPR 下会出现 1~2px 的行高抖动与行间缝隙。
 *
 * @param args.xPx 三角中心（CSS px）。
 * @param args.topPx 标记贴附区域的上缘（CSS px）。
 * @param args.heightPx 区域高度（CSS px），决定三角大小。
 * @param args.dpr 设备像素比（非法值按 1）。
 * @param args.clipLeftPx / args.clipRightPx Clip 本体左右缘；缺省 = 不裁剪。
 * @returns 逐行线段；完全落在 Clip 之外的行不产出。
 */
export interface LoopMarkerRow {
    /** 行左端（CSS px）。 */
    readonly x0: number;
    /** 行右端（CSS px）。 */
    readonly x1: number;
    /** 行中心 y（CSS px，设备行中心）。 */
    readonly y: number;
}

export function loopMarkerRows(args: {
    xPx: number;
    topPx: number;
    heightPx: number;
    dpr: number;
    clipLeftPx?: number;
    clipRightPx?: number;
}): LoopMarkerRow[] {
    const dpr = Number.isFinite(args.dpr) && args.dpr > 0 ? args.dpr : 1;
    const size = Math.min(7, Math.max(4.5, args.heightPx * 0.16));
    const halfWidth = size * 0.62;
    // 与波形包络列同一条设备栅格：1 CSS px 列在 dpr=2 时是 2 设备像素。
    const columnDeviceWidth = Math.max(1, Math.round(dpr));
    const x = (Math.round(args.xPx * dpr) + 0.5) / dpr;
    const firstRowDevice = Math.round(args.topPx * dpr);
    const steps = Math.max(2, Math.round((size * dpr) / columnDeviceWidth));
    const hasBounds = Number.isFinite(args.clipLeftPx) && Number.isFinite(args.clipRightPx);
    const boundsLo = hasBounds
        ? Math.min(args.clipLeftPx as number, args.clipRightPx as number)
        : Number.NEGATIVE_INFINITY;
    const boundsHi = hasBounds
        ? Math.max(args.clipLeftPx as number, args.clipRightPx as number)
        : Number.POSITIVE_INFINITY;
    const rows: LoopMarkerRow[] = [];
    for (let i = 0; i < steps; i += 1) {
        const hw = halfWidth * (1 - i / steps);
        if (hw < 0.5 / dpr) break;
        const y = (firstRowDevice + i * columnDeviceWidth + 0.5) / dpr;
        const x0 = Math.max(x - hw, boundsLo);
        const x1 = Math.min(x + hw, boundsHi);
        // 该行完全落在 Clip 之外 ⇒ 不产生退化线段。
        if (!(x1 > x0)) continue;
        rows.push({ x0, x1, y });
    }
    return rows;
}
