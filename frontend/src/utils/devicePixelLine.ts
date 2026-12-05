/** 设备像素栅格对齐工具（播放光标等 1px 竖线的"粗细不一"修复）。 */

/** 读取当前设备像素比；`window` 缺失（测试/SSR 环境）时回退 1。 */
export function readDevicePixelRatio(): number {
    if (typeof window === "undefined") return 1;
    return window.devicePixelRatio || 1;
}

/**
 * **全应用唯一一份线宽表**（物理像素）。
 *
 * 网格、标尺、播放头、片段边界、吸附线都从这里取宽度 —— 任何一处再写一个
 * `1` / `2` 字面量，就会在 125%/150% 缩放下与其它层分叉成"两套线"。
 */
export const HAIRLINE_PHYSICAL_PX = 1;
export const BAR_LINE_PHYSICAL_PX = 2;

/**
 * 半音行之间的**可见缝**（物理像素）—— 全应用唯一一份行缝常量。
 *
 * 【为什么是物理像素而不是 CSS 像素】旧实现有两套：卷帘 `MIDI_ROW_GAP_PX = 1`
 * （CSS）与预览层 `Math.max(1, 1 / dpr)`（物理意图但没落到栅格上）。dpr = 1.25 时
 * 同一份内容在两个表面上的行缝分别是 1 与 0.8 CSS 像素，屏幕上是 1.25 与 1 个
 * 物理像素 —— 并排看就是"两种线"。
 *
 * 行距小于 3 物理像素时不画缝（`pitchLattice` 的压缩模式）：那时一条缝会吃掉
 * 三分之一的行，内容反而看不清。
 */
export const ROW_GAP_PHYSICAL_PX = 1;

/** 把任意 dpr 收成合法值（非有限 / 非正一律按 1）。 */
function safeRatio(dpr: number): number {
    return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
}

/**
 * 把 CSS 像素坐标吸附到设备像素边界。
 *
 * `Math.round(x * dpr) / dpr`：任何输入的落点相位都归零，配合整数物理
 * 像素线宽即可做到"任意缩放下粗细恒定"。非法输入（NaN/∞）回退 0。
 */
export function snapToDevicePx(cssX: number, dpr: number): number {
    if (!Number.isFinite(cssX)) return 0;
    return Math.round(cssX * safeRatio(dpr)) / safeRatio(dpr);
}

/**
 * 把 CSS 像素长度取整到**整数个物理像素**。
 *
 * 规则：取最接近原意图（`cssLen` CSS 像素）的整数物理像素数。
 * - dpr=1 → 1 物理像素（与旧 `w-px` 完全一致）；
 * - dpr=1.25 → 1 物理像素（旧行为是 1.25，边缘必发虚）；
 * - dpr=1.5 → 2 物理像素（四舍五入）；
 * - dpr=2 → 2 物理像素（= 1 CSS px，与旧 `w-px` 一致）。
 *
 * 下限 1：防止极端 dpr 下取整到 0 导致线消失。
 */
export function wholeDevicePxLength(cssLen: number, dpr: number): number {
    const ratio = safeRatio(dpr);
    const len = Number.isFinite(cssLen) && cssLen > 0 ? cssLen : 1;
    return Math.max(1, Math.round(len * ratio)) / ratio;
}

/**
 * 一条**竖线**左缘的设备像素坐标（CSS px）。
 *
 * 【契约】`physicalWidthPx` 是**物理像素**宽度（1 = 发丝线，2 = 小节线），
 * 与调用方写下的数字逐字相同 —— 不再乘 dpr。这条契约曾经是反的：形参叫
 * physical，实现却乘了 dpr，而调用方传的是 1/2（物理意图），于是 125%/150%
 * 缩放下标尺的线比网格粗 1.5–2 倍，两层看起来像"两套线"。
 *
 * 【为什么左缘要在设备空间里算】先吸附中心、再减去 `width/2` 时，宽度为奇数
 * 个物理像素的线两边都落在半像素边界上，横跨相邻两列各覆盖一半 —— 恰恰是最
 * 该避免的抗锯齿。这里在设备空间取整左缘，线体**恰好覆盖整数列**。
 *
 * @param cssX 线中心的 CSS 像素位置（内容或视口坐标，可为小数）。
 * @param dpr 设备像素比。
 * @param physicalWidthPx 物理像素宽度（默认 1）。
 */
export function deviceColumnLeftPx(cssX: number, dpr: number, physicalWidthPx = 1): number {
    const ratio = safeRatio(dpr);
    const physical = Math.max(1, Math.round(physicalWidthPx > 0 ? physicalWidthPx : 1));
    const x = Number.isFinite(cssX) ? cssX : 0;
    return Math.round(x * ratio - physical / 2) / ratio;
}

/**
 * 竖直细线的**设备像素几何**：位置吸附到设备像素栅格、宽度取整数个物理像素，
 * 并以 `x` 为中心。
 *
 * 【为什么必须成对做这两件事】只吸附位置、宽度仍是 `1px` CSS：在 dpr=1.25 下
 * 1px CSS = 1.25 物理像素，边缘必然落在半个物理像素上被抗锯齿。只取整宽度、不
 * 吸附位置：线跨在两个物理像素之间，覆盖度随位置的小数部分变化 —— 同一排竖线
 * **粗细不一**（系统缩放率 > 1 时尤其明显，用户报告过）。
 *
 * 两者都做之后，任何 dpr 下线体都覆盖**恰好** `physicalWidthPx` 个物理像素，
 * 且左右边缘都落在设备像素边界上，粗细恒定。
 *
 * @param x 线中心的 CSS 像素位置（内容坐标，可为小数）。
 * @param physicalWidthPx 期望的物理像素宽度（1 = 发丝线，2 = 小节线）。
 * @param dpr 设备像素比。
 */
export function verticalHairlineGeometry(
    x: number,
    physicalWidthPx: number,
    dpr: number,
): { left: number; width: number } {
    const ratio = safeRatio(dpr);
    const physical = Math.max(1, Math.round(physicalWidthPx > 0 ? physicalWidthPx : 1));
    return { left: deviceColumnLeftPx(x, ratio, physical), width: physical / ratio };
}

/**
 * 横向细线的设备像素几何 —— `verticalHairlineGeometry` 的转置。
 *
 * 用途：控制器行 / 卷帘里的 1 物理像素横向参考线。与竖线同一套理由：位置与
 * 厚度必须**成对**取整，否则同一排横线粗细不一。
 *
 * @param y 线中心的 CSS 像素位置。
 * @param physicalHeightPx 期望的物理像素高度（1 = 发丝线）。
 * @param dpr 设备像素比。
 */
export function horizontalHairlineGeometry(
    y: number,
    physicalHeightPx: number,
    dpr: number,
): { top: number; height: number } {
    const ratio = safeRatio(dpr);
    const physical = Math.max(1, Math.round(physicalHeightPx > 0 ? physicalHeightPx : 1));
    return { top: deviceColumnLeftPx(y, ratio, physical), height: physical / ratio };
}
