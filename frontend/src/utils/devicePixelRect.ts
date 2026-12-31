/**
 * 设备像素栅格上的**面积**几何。
 *
 * 线有 `deviceColumnLeftPx` / `verticalHairlineGeometry`；有宽度的块不能复用它们：
 * 线的 helper 把 x 当中心，再减半个物理像素；面积若也这么做，左缘会落在半格上。
 * 本模块只回答一件事：一个 CSS 起点的**左缘**与一个 CSS 长度的**宽度**，各自
 * 取整到整数物理像素，再换算回 CSS。
 *
 * 【为什么不是 round(start) 与 round(end) 相减】右缘会随滚动相位改变，同一根
 * 力度柱在水平滚动时宽度跳 1 个物理像素。宽度必须在取整前独立决定，滚动只改变
 * 左缘。
 */

export interface DeviceSpan {
    /** 左缘（CSS px，物理像素边界）。 */
    readonly left: number;
    /** 宽度（CSS px，整数物理像素）。 */
    readonly width: number;
    /** 左缘（整数物理像素）。 */
    readonly physicalLeft: number;
    /** 宽度（正整数物理像素）。 */
    readonly physicalWidth: number;
}

/** 把任意 dpr 收成合法值。 */
function safeDpr(dpr: number): number {
    return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
}

/**
 * 面积的水平设备像素几何。
 *
 * @param startCss 左缘（CSS px）。
 * @param lengthCss 期望宽度（CSS px）。
 * @param dpr 设备像素比。
 * @param minPhysical 最小物理像素宽度（默认 1，避免 0 宽块消失）。
 */
export function deviceSpan(
    startCss: number,
    lengthCss: number,
    dpr: number,
    minPhysical = 1,
): DeviceSpan {
    const ratio = safeDpr(dpr);
    const start = Number.isFinite(startCss) ? startCss : 0;
    const length = Number.isFinite(lengthCss) ? Math.max(0, lengthCss) : 0;
    const physicalLeft = Math.round(start * ratio);
    const physicalWidth = Math.max(
        Math.max(1, Math.round(minPhysical)),
        Math.round(length * ratio),
    );
    return {
        left: physicalLeft / ratio,
        width: physicalWidth / ratio,
        physicalLeft,
        physicalWidth,
    };
}
