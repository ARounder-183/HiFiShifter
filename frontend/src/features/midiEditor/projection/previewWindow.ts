/**
 * 预览的**横向量化格**：时间 → 列的唯一解析（I44 / I45）。
 *
 * # 它取代了什么
 *
 * 旧实现的列数是 `min(4096, ceil(widthPx))`，而两个调用点传进来的 `widthPx` 都是
 * **整条片段的 CSS 宽度**（时间轴 `item.width`、参数编辑器
 * `durationToWidthPx(axis, clip.lengthSec)`）。于是：
 *
 * | regime | 条件 | 一列 = | 分桶偏置 |
 * |---|---|---|---|
 * | A | `widthPx <= 4096` | 1 CSS 像素（dpr 2 时 = 2 物理像素） | `[0, 1)` CSS px |
 * | B | `widthPx > 4096` | `widthPx / 4096` CSS px（可达数十像素） | `[0, W)` CSS px |
 *
 * 而分桶用的是 `Math.floor` —— **单向偏左**，均值 `W/2`。这条只在 grid / profile
 * 模式下生效（blocks 用精确的 `startSec * pxPerSec`），所以症状是"缩小后有偏移、
 * 放大后没有"；而"有没有进入 grid"由「音符数 / 片段宽度」决定，于是**同一份内容在
 * 时间轴与参数编辑器里可能落在不同模式**，两个表面对它给出不同的横向量化。
 *
 * # 现在的三条规则
 *
 * 1. **一列 = 一个物理像素**（`columnCssPx = 1 / dpr`）。分辨率跟着**屏幕**走，
 *    不跟着片段长度、不跟着缩放、不跟着内容多少；
 * 2. **窗口 = 片段 ∩ (视口 ± 预构建边距)**，列数只与视口宽有关。4K + dpr 2 时
 *    物理像素数会超过 `MIDI_PREVIEW_MAX_COLUMNS`，那时按 2 的幂退化
 *    （2 物理像素/列 → 4 → …）并发一条遥测；
 * 3. **分桶对称**（`Math.round`）：任意 x 的量化误差 ≤ 半列，均值 0。
 *
 * # 为什么窗口左缘要落到设备像素边界
 *
 * 列格是**全局**的：`column(x) = round((x - leftPx) / columnCssPx)`。只有 `leftPx`
 * 本身是设备像素边界、且 `columnCssPx` 整除 `1/dpr` 时，这个式子才等于
 * `round(x * dpr) - const` —— 也就是"滚动不改变量化相位"。否则同一枚音符在滚动
 * 时会左右抖半个像素（而那种抖动在截图里永远看不出来，只能靠这条注释记住）。
 *
 * # 坐标域
 *
 * 窗口是 **clip 局部**的（`leftPx = 0` 是片段左缘）。这样缓存键与滚动解耦的
 * 那一半仍然成立（几何输出也是 clip 局部），而滚动只改变"算哪一段"。
 */
/** 列数上限。超过时按 2 的幂退化（退化只可能由视口宽引起）。 */
export const MIDI_PREVIEW_MAX_COLUMNS = 4096;

/**
 * 预构建边距（CSS px）：与内核的水平预构建边距同量级。
 *
 * 【为什么必须有】窗口若严格等于视口，滚动时新进入视口的列没有任何缓存可用，
 * 每一帧都要重建；而边距让"刚滚出去"的那一段仍然在预算内。取 256px 是内核
 * 水平预构建边距的数量级，再大就只是白算。
 */
export const MIDI_PREVIEW_OVERSCAN_PX = 256;

/** 预览的横向量化格。 */
export interface PreviewWindow {
    /** 窗口左缘（clip 局部 CSS px，已落在设备像素边界上）。 */
    readonly leftPx: number;
    /** 窗口宽度（CSS px）。恒等于 `columns * columnCssPx`。 */
    readonly widthPx: number;
    /** 列数。 */
    readonly columns: number;
    /** 每列多少 CSS px（`1 / dpr` 或它的 2 的幂倍）。 */
    readonly columnCssPx: number;
    /** 是否因为列数上限而退化。 */
    readonly degraded: boolean;
}

function safeRatio(dpr: number): number {
    return Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
}

/** 空的窗口（片段完全在视口之外，或尺寸无效）：仍返回合法对象，调用方不必判空。 */
function emptyWindow(): PreviewWindow {
    return { leftPx: 0, widthPx: 0, columns: 1, columnCssPx: 1, degraded: false };
}

/**
 * 解析预览窗口。
 *
 * @param args.clipLeftPx 片段左缘在**视口**坐标里的位置（CSS px）。
 * @param args.clipWidthPx 片段宽度（CSS px）。
 * @param args.viewportWidthPx 视口宽度（CSS px）。
 * @param args.dpr 设备像素比。
 * @param args.overscanPx 预构建边距（缺省 {@link MIDI_PREVIEW_OVERSCAN_PX}）。
 */
export function resolvePreviewWindow(args: {
    readonly clipLeftPx: number;
    readonly clipWidthPx: number;
    readonly viewportWidthPx: number;
    readonly dpr: number;
    readonly overscanPx?: number;
}): PreviewWindow {
    const dpr = safeRatio(args.dpr);
    const clipWidthPx = Number.isFinite(args.clipWidthPx) ? args.clipWidthPx : 0;
    const rawViewportWidthPx = Math.max(
        0,
        Number.isFinite(args.viewportWidthPx) ? args.viewportWidthPx : 0,
    );
    const clipLeftPx = Number.isFinite(args.clipLeftPx) ? args.clipLeftPx : 0;
    if (!(clipWidthPx > 0)) return emptyWindow();
    /*
     * 【视口宽 <= 1 = 还没量到】首帧、离屏渲染、纯几何消费者（时间轴模型在
     * TimelineAxis 缺省视口时就是这种）都会给出 1。那时按**整条片段**规划：
     * 画面因此是"粗一点"，而不是"一片空白" —— 后者会被当成"MIDI 内容丢了"。
     *
     * 这不违反 I44：列数仍然只由"可见范围"决定，只是这一次的可见范围未知。
     */
    const viewportWidthPx = rawViewportWidthPx > 1 ? rawViewportWidthPx : clipWidthPx;

    const overscan =
        Number.isFinite(args.overscanPx) && (args.overscanPx as number) >= 0
            ? (args.overscanPx as number)
            : MIDI_PREVIEW_OVERSCAN_PX;

    /*
     * 全程用**视口坐标**：片段占 [clipLeftPx, clipLeftPx + clipWidthPx]，可见窗口是
     * [-overscan, viewportWidth + overscan]。两者的交集就是这一段要算的范围。
     *
     * 【为什么不再混用内容坐标】旧写法把 scrollLeftPx（内容域）与 clipLeftPx
     * （视口域）相减 —— 两个域一减，"窗口"就取决于滚动量而不是片段在屏幕上的位置。
     */
    const localLeft = Math.max(0, -overscan - clipLeftPx);
    const localRight = Math.min(clipWidthPx, viewportWidthPx + overscan - clipLeftPx);
    if (!(localRight > localLeft)) return emptyWindow();

    /*
     * 向外取整到设备像素：左缘 floor、右缘 ceil。**不许向内取整** —— 向内会让
     * 窗口边缘那半个物理像素上的音符被裁掉，而那恰好是"滚到边上音符消失"。
     */
    const leftDev = Math.max(0, Math.floor(localLeft * dpr));
    const rightDev = Math.min(Math.ceil(clipWidthPx * dpr), Math.ceil(localRight * dpr));
    const spanDev = Math.max(1, rightDev - leftDev);

    let step = 1;
    while (spanDev / step > MIDI_PREVIEW_MAX_COLUMNS) step *= 2;
    const columns = Math.max(1, Math.ceil(spanDev / step));
    const columnCssPx = step / dpr;
    return {
        leftPx: leftDev / dpr,
        widthPx: columns * columnCssPx,
        columns,
        columnCssPx,
        degraded: step > 1,
    };
}

/**
 * 一列多宽（CSS px）—— **唯一**的换算，供分桶与反投影共用。
 *
 * 反投影（列 → 像素）必须是这一条的正向：`leftPx = column * columnCssPx`。
 * 两边各写一次除法，第 4096 列就会差半个像素。
 */
export function columnToLocalPx(lattice: PreviewWindow, column: number): number {
    return lattice.leftPx + column * lattice.columnCssPx;
}

/**
 * 局部像素 → 列（**对称**分桶，I45）。
 *
 * 旧实现用 `Math.floor`，偏置恒为负、均值半个列宽。`Math.round` 的偏置对称、
 * 均值 0 —— 而"平均偏左半个像素"在密集段落里读作"整块内容往左错了一点"。
 */
export function localPxToColumn(lattice: PreviewWindow, localPx: number): number {
    const raw = (localPx - lattice.leftPx) / lattice.columnCssPx;
    if (!Number.isFinite(raw)) return 0;
    return Math.max(0, Math.min(lattice.columns - 1, Math.round(raw)));
}
