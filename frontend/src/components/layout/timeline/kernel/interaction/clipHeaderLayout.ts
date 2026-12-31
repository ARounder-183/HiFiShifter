/**
 * 时间轴 Clip header 的可视布局。
 *
 * 【重叠语义】同轨重叠时，后一个 Clip 的 header 显示在重叠区上方；前一个
 * Clip 只在它未被覆盖的宽度里排版。前者的名称与右侧 dB / 倍率信息必须整体
 * 向左移动并截断，不能伸进重叠区被后一个块面盖住。
 *
 * 【为什么需要纯函数】绘制端、命中端与行内编辑定位都用这一份结果。三处各自
 * 计算边界，迟早会出现“文字左移了，但点击区还在原处”的漂移。
 *
 * 【坐标系】所有值都是 clip 内相对坐标。`trailingOverlapPx` 从右缘向左量；
 * 返回的 `visibleRightPx` 是第一个被后序 Clip 覆盖的 x。
 */

export interface ClipHeaderLayoutArgs {
    /** Clip 自身宽度（clip 内相对坐标，CSS px）。 */
    readonly clipWidthPx: number;
    /** 右侧被后序同轨 Clip 覆盖的宽度（clip 内相对坐标，CSS px）。 */
    readonly trailingOverlapPx: number;
    /** 左侧控件区右缘（clip 内相对坐标）。 */
    readonly leadingControlsWidth: number;
    readonly showGainLabel: boolean;
    readonly showPlaybackRate: boolean;
    readonly gainLabelWidth: number;
    readonly rateLabelWidth: number;
    /**
     * MIDI 片段的事实读数（音域 · 音符数，见 F-5）。
     *
     * 【为什么宽度由调用方量好传进来】它和增益 / 倍率标签是同一条纪律：绘制端与
     * 命中端必须读同一份宽度，否则"看到的"与"可点的"会分叉。
     */
    readonly showMidiFacts?: boolean;
    readonly midiFactsWidth?: number;
}

export interface ClipHeaderLayout {
    readonly trailingOverlapPx: number;
    readonly visibleRightPx: number;
    readonly contentRightPx: number;
    readonly nameMinWidthPx: number;
    readonly nameLeftPx: number;
    readonly nameRightPx: number;
    readonly nameWidthPx: number;
    readonly nameVisible: boolean;
    readonly gainLabelLeftPx: number;
    readonly gainLabelRightPx: number;
    readonly gainLabelVisible: boolean;
    readonly rateLabelLeftPx: number;
    readonly rateLabelRightPx: number;
    readonly rateLabelVisible: boolean;
    readonly midiFactsLeftPx: number;
    readonly midiFactsRightPx: number;
    readonly midiFactsVisible: boolean;
}

/** 与绘制端“> 12px 才画名称”同一阈值。 */
export const CLIP_HEADER_NAME_MIN_WIDTH_PX = 12;
/** 右侧标签与 clip 可见右缘的内缩。 */
export const CLIP_HEADER_RIGHT_INSET_PX = 6;
/** 速率标签与增益标签之间的间距。 */
export const CLIP_HEADER_RATE_GAP_PX = 8;
/** 名称与尾部标签之间的最小间隔。 */
export const CLIP_HEADER_NAME_GAP_PX = 4;
/** 速率徽标（行内编辑锚点）的固定宽度（CSS px）。 */
export const CLIP_HEADER_RATE_BADGE_ANCHOR_WIDTH_PX = 72;

const EPS = 1e-6;

function finiteNonNegative(value: number): number {
    return Number.isFinite(value) ? Math.max(0, value) : 0;
}

/**
 * 计算一个 Clip 可见 header 的名称区与尾部标签位置。
 *
 * 后序 Clip 的 header 不会把自己左侧的控件藏起来；因此这里完全不看
 * `leadingOverlapPx`。前序 Clip 的尾部 `visibleRightPx` 由调用方给出，名称与
 * 右侧标签都收敛在它左边。
 */
export function resolveClipHeaderLayout(args: ClipHeaderLayoutArgs): ClipHeaderLayout {
    const width = Math.max(1, Number.isFinite(args.clipWidthPx) ? args.clipWidthPx : 1);
    const trailingOverlapPx = Math.min(width, finiteNonNegative(args.trailingOverlapPx));
    const visibleRightPx = Math.max(0, width - trailingOverlapPx);
    const controls = Math.min(visibleRightPx, finiteNonNegative(args.leadingControlsWidth));
    const contentRightPx = Math.max(0, visibleRightPx - CLIP_HEADER_RIGHT_INSET_PX);

    const gainWidth = finiteNonNegative(args.gainLabelWidth);
    const rateWidth = finiteNonNegative(args.rateLabelWidth);
    const gainLabelRightPx = contentRightPx;
    const gainLabelLeftPx = Math.max(0, gainLabelRightPx - gainWidth);
    const gainLabelVisible =
        args.showGainLabel &&
        gainWidth > EPS &&
        gainLabelLeftPx >= controls - EPS &&
        gainLabelRightPx - gainLabelLeftPx > EPS &&
        gainLabelRightPx <= visibleRightPx + EPS;

    const rateLabelRightPx = Math.max(0, gainLabelLeftPx - CLIP_HEADER_RATE_GAP_PX);
    const rateLabelLeftPx = Math.max(0, rateLabelRightPx - rateWidth);
    const rateLabelVisible =
        args.showPlaybackRate &&
        rateWidth > EPS &&
        rateLabelLeftPx >= controls - EPS &&
        rateLabelRightPx - rateLabelLeftPx > EPS &&
        rateLabelRightPx <= visibleRightPx + EPS;

    /*
     * 事实读数排在倍率 / 增益**左侧**：它是"这条片段是什么"，而那两者是"它被
     * 怎么处理"。左→右的读法因此是 名字 → 内容 → 参数，与用户的提问顺序一致。
     */
    const factsWidth = finiteNonNegative(args.midiFactsWidth ?? 0);
    const factsLabelRightPx = Math.max(
        0,
        (rateLabelVisible ? rateLabelLeftPx : gainLabelVisible ? gainLabelLeftPx : contentRightPx) -
            CLIP_HEADER_RATE_GAP_PX,
    );
    const midiFactsLeftPx = Math.max(0, factsLabelRightPx - factsWidth);
    const midiFactsVisible =
        args.showMidiFacts === true &&
        factsWidth > EPS &&
        midiFactsLeftPx >= controls - EPS &&
        factsLabelRightPx - midiFactsLeftPx > EPS &&
        factsLabelRightPx <= visibleRightPx + EPS;

    const labelsLeftPx = midiFactsVisible
        ? midiFactsLeftPx
        : rateLabelVisible
          ? rateLabelLeftPx
          : gainLabelVisible
            ? gainLabelLeftPx
            : contentRightPx;
    const nameLeftPx = controls;
    const nameRightPx = Math.max(
        nameLeftPx,
        Math.min(contentRightPx, labelsLeftPx - CLIP_HEADER_NAME_GAP_PX),
    );
    const nameWidthPx = Math.max(0, nameRightPx - nameLeftPx);

    return {
        trailingOverlapPx,
        visibleRightPx,
        contentRightPx,
        nameMinWidthPx: CLIP_HEADER_NAME_MIN_WIDTH_PX,
        nameLeftPx,
        nameRightPx,
        nameWidthPx,
        nameVisible: nameWidthPx > CLIP_HEADER_NAME_MIN_WIDTH_PX,
        gainLabelLeftPx,
        gainLabelRightPx,
        gainLabelVisible,
        rateLabelLeftPx,
        rateLabelRightPx,
        rateLabelVisible,
        midiFactsLeftPx,
        midiFactsRightPx: factsLabelRightPx,
        midiFactsVisible,
    };
}

/**
 * 视口几何（sticky header）的输入。
 *
 * 【为什么需要它】此前 header 的排版宽度只看 clip 自身宽度——clip 左缘滚出
 * 视口后，控件 / 名称仍画在内容坐标的 clip 左缘上（看不见），右侧却留着一整片
 * 空白。现在 header 内容改为**按可见部分排版**：锚点在可见左缘，可用宽度到
 * 可见右缘（并遵守后序 Clip 的尾部遮挡）。
 */
export interface ClipHeaderViewportGeometryArgs {
    /** Clip 左缘（内容坐标，CSS px）。 */
    readonly clipLeftPx: number;
    /** Clip 自身宽度（CSS px）。 */
    readonly clipWidthPx: number;
    /** 右侧被后序同轨 Clip 覆盖的宽度（clip 内相对坐标，CSS px）。 */
    readonly trailingOverlapPx: number;
    /** 视口左缘（内容坐标，CSS px，= scrollLeft）。 */
    readonly viewportLeftPx: number;
    /** 视口宽度（CSS px）。 */
    readonly viewportWidthPx: number;
}

/** 一个 Clip header 的视口几何。 */
export interface ClipHeaderViewportGeometry {
    /**
     * 内容锚点（clip 内相对 x）：clip 左缘可见时为 0；被滚出左边后等于
     * 「视口左缘 − clip 左缘」——header 内容粘在可见部分的开头。
     */
    readonly contentLeftPx: number;
    /** 从锚点到可见右缘的可用宽度（已扣掉尾部遮挡与视口右缘）。 */
    readonly availableWidthPx: number;
    /** 是否处于 sticky 状态（clip 左缘已滚出视口）。 */
    readonly sticky: boolean;
}

/**
 * 计算一个 Clip header 的**可见部分**几何。
 *
 * 与「只看 clip 宽度」的旧口径相比，这里同时考虑视口左缘 / 右缘：
 * - 左缘滚出后，内容锚点跟着视口左缘走（sticky），不再固定在 clip 左缘；
 * - 右缘也会被视口截断：clip 延伸到视口外时，右侧标签贴在可见右缘上，
 *   而不是画在屏幕外的 clip 右缘；
 * - 后序 Clip 的尾部遮挡仍然有效（可见右缘取二者的较早者）。
 *
 * 所有输出都做了非负/有限夹取：视口与 clip 不相交时 availableWidthPx 为 0。
 */
export function resolveClipHeaderViewportGeometry(
    args: ClipHeaderViewportGeometryArgs,
): ClipHeaderViewportGeometry {
    const clipLeft = Number.isFinite(args.clipLeftPx) ? args.clipLeftPx : 0;
    const width = Math.max(1, Number.isFinite(args.clipWidthPx) ? args.clipWidthPx : 1);
    const trailingOverlapPx = Math.min(width, finiteNonNegative(args.trailingOverlapPx));
    const viewportLeft = Number.isFinite(args.viewportLeftPx) ? args.viewportLeftPx : 0;
    const viewportWidth = finiteNonNegative(args.viewportWidthPx);
    const viewportRight = viewportLeft + viewportWidth;

    const visibleRightPx = Math.max(
        0,
        Math.min(width - trailingOverlapPx, viewportRight - clipLeft),
    );
    const contentLeftPx = Math.min(visibleRightPx, Math.max(0, viewportLeft - clipLeft));
    const availableWidthPx = Math.max(0, visibleRightPx - contentLeftPx);
    return {
        contentLeftPx,
        availableWidthPx,
        sticky: contentLeftPx > 0,
    };
}

/**
 * 控件是否完整落在自身 Clip 的可见 header 区里。
 *
 * 跨在尾部遮挡边界上的控件不画也不可点：半截按钮既看不清，也容易误触。
 */
export function isClipHeaderControlVisible(
    args: { readonly leftPx: number; readonly widthPx: number },
    layout: ClipHeaderLayout,
): boolean {
    const left = Number.isFinite(args.leftPx) ? Math.max(0, args.leftPx) : 0;
    const width = Number.isFinite(args.widthPx) ? Math.max(0, args.widthPx) : 0;
    return width > 0 && left + width <= layout.visibleRightPx + EPS;
}

/** 右对齐文字是否仍完整落在可见 header 区。 */
export function isClipHeaderRightLabelVisible(
    args: { readonly leftPx: number; readonly widthPx?: number },
    layout: ClipHeaderLayout,
): boolean {
    const left = Number.isFinite(args.leftPx) ? Math.max(0, args.leftPx) : 0;
    const width = Number.isFinite(args.widthPx ?? 0) ? Math.max(0, args.widthPx ?? 0) : 0;
    return left >= -EPS && left + width <= layout.visibleRightPx + EPS;
}
