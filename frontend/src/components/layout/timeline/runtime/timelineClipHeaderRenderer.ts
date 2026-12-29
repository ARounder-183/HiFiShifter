/**
 * 时间轴 Clip header 内容层（**视口坐标**渲染）。
 *
 * 【为什么单独一层】header 的控件 / 名称 / 读数要跟着**用户的视点**走：clip 左缘滚出
 * 画面后，内容锚定在可见部分的左缘（sticky），而不是死贴在内容坐标的 clip 左缘上。
 * 这个锚点随 `scrollLeft` 每帧变化，而细节层是「内容坐标 + 窗口平移」的滚动零重绘层
 * —— 两者不可能共存于同一张画布。因此 header 内容单独成层：宿主建一张视口大小的
 * 画布，每帧（滚动 / 缩放 / 重建）按当前视口重画。
 *
 * 【与其它模块的关系】
 * - 布局几何：`clipHeaderLayout.resolveClipHeaderViewportGeometry` 算「可见部分的
 *   clip 内起点 + 可用宽度」，`resolveClipHeaderLayout` 再用这个宽度排版；
 * - 样式：`buildTimelineClipVisualStyle` 的 `widthPx` 传**可见宽度**——档位阈值
 *   （`timelineClipHeaderVisibility` 的阶梯）就此按「当前能看到多宽」生效，
 *   窄的时候少显示、宽的时候全显示；
 * - 命中：`hitClipHeaderControl` 与 `getClipHeaderAnchor` 用同一份几何（同一套
 *   函数），「看到的 = 可点的」才成立。
 *
 * 【坐标系】传入的 ctx 已由宿主平移到**内容坐标**（translate(-scrollLeft, -scrollTop)）；
 * 本模块内的 x 仍是内容坐标。
 */

import { midiChipBars, midiChipGeometry } from "../kernel/interaction/clipMidiChip.js";
import {
    isClipHeaderControlVisible,
    resolveClipHeaderLayout,
    resolveClipHeaderViewportGeometry,
    type ClipHeaderLayout,
} from "../kernel/interaction/clipHeaderLayout.js";
import {
    buildTimelineClipVisualStyle,
    CLIP_HEADER_LABEL_FONT_STYLE,
    ellipsizeClipNameToWidth,
    measureTextWidth,
    resolveFontFamily,
} from "./timelineCanvasStyle.js";

/** `buildTimelineClipVisualStyle` 的返回类型（与绘制端同一份样式）。 */
type ClipHeaderStyle = ReturnType<typeof buildTimelineClipVisualStyle>;

/** 一个 clip header 内容的绘制参数（全部为内容坐标）。 */
export interface ClipHeaderContentDrawArgs {
    readonly style: ClipHeaderStyle;
    readonly layout: ClipHeaderLayout;
    /** 内容锚点（clip 内 sticky 起点换算到内容坐标后的左缘）。 */
    readonly leftPx: number;
    readonly topPx: number;
    /** 参与排版的可见宽度（= `layout` 的 `clipWidthPx`）。 */
    readonly widthPx: number;
    readonly headerHeightPx: number;
    readonly name: string;
    readonly isRenaming: boolean;
    readonly midiFactsLabel: string | null;
    readonly isGroupDisabled: boolean;
}

/**
 * 画一个 clip header 的内容（旋钮 / 徽标 / 身份 chip / 两类标签 / 事实读数 / 名称）。
 *
 * @param ctx 目标上下文（已平移到内容坐标）。
 * @param args 样式 + 布局 + 锚点。
 * @param fontFamily CSS 字体族。
 * @returns 无返回值。
 */
export function drawClipHeaderContent(
    ctx: CanvasRenderingContext2D,
    args: ClipHeaderContentDrawArgs,
    fontFamily: string,
): void {
    const { style, layout } = args;
    const clipLeft = args.leftPx;
    const clipTop = args.topPx;
    const clipWidth = args.widthPx;
    const headerHeight = args.headerHeightPx;
    const factsLabel = args.midiFactsLabel;
    ctx.globalAlpha = style.mutedAlpha;

    if (
        style.showGainKnob &&
        isClipHeaderControlVisible(
            {
                leftPx: style.gainKnobCenterOffsetX - style.gainKnobRadius,
                widthPx: style.gainKnobRadius * 2,
            },
            layout,
        )
    ) {
        const knobCenterX = clipLeft + style.gainKnobCenterOffsetX;
        const knobCenterY = clipTop + style.gainKnobCenterOffsetY;
        ctx.fillStyle = style.gainKnobFill;
        ctx.strokeStyle = style.gainKnobStroke;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(knobCenterX, knobCenterY, style.gainKnobRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.fillStyle = style.gainKnobCoreFill;
        ctx.arc(knobCenterX, knobCenterY, 1.7, 0, Math.PI * 2);
        ctx.fill();
        const angle = ((style.gainKnobAngleDeg - 90) * Math.PI) / 180;
        const outerX = knobCenterX + Math.cos(angle) * (style.gainKnobRadius - 1.1);
        const outerY = knobCenterY + Math.sin(angle) * (style.gainKnobRadius - 1.1);
        const innerX = knobCenterX + Math.cos(angle) * 1.6;
        const innerY = knobCenterY + Math.sin(angle) * 1.6;
        ctx.beginPath();
        ctx.strokeStyle = style.gainKnobIndicator;
        ctx.lineWidth = 1.2;
        ctx.moveTo(innerX, innerY);
        ctx.lineTo(outerX, outerY);
        ctx.stroke();
    }

    if (
        style.showChainBadge &&
        isClipHeaderControlVisible(
            { leftPx: style.chainBadgeOffsetX, widthPx: style.chainBadgeWidth },
            layout,
        )
    ) {
        const badgeX = clipLeft + style.chainBadgeOffsetX;
        const badgeY = clipTop + style.chainBadgeOffsetY;
        const badgeW = style.chainBadgeWidth;
        const badgeH = style.chainBadgeHeight;
        const badgeR = style.chainBadgeRadius;
        const badgeCx = badgeX + badgeW / 2;
        const badgeCy = badgeY + badgeH / 2;
        ctx.beginPath();
        ctx.roundRect(badgeX, badgeY, badgeW, badgeH, badgeR);
        ctx.fillStyle = style.chainBadgeFill;
        ctx.fill();
        ctx.strokeStyle = style.chainBadgeStroke;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.strokeStyle = style.chainBadgeTextFill;
        ctx.lineWidth = 1.5;
        ctx.lineCap = "round";
        const leftCx = badgeCx - 3;
        const rightCx = badgeCx + 3;
        const linkR = 2.5;
        ctx.beginPath();
        ctx.ellipse(leftCx, badgeCy - 0.5, linkR, linkR * 0.7, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.ellipse(rightCx, badgeCy + 0.5, linkR, linkR * 0.7, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(leftCx + linkR * 0.5, badgeCy - 1);
        ctx.lineTo(rightCx - linkR * 0.5, badgeCy);
        ctx.stroke();
        ctx.lineCap = "butt";
        if (args.isGroupDisabled) {
            ctx.beginPath();
            ctx.strokeStyle = style.chainBadgeStroke;
            ctx.lineWidth = 1.5;
            ctx.moveTo(badgeX + 3, badgeY + 2);
            ctx.lineTo(badgeX + badgeW - 3, badgeY + badgeH - 2);
            ctx.stroke();
        }
    }

    /*
     * 两类状态徽标走同一个循环：静音 / 共振峰。
     *
     * 身份徽标（`SRC` / `MIDI` chip）不在这里：它是**控件**，下面单独画。
     */
    for (const badge of [
        {
            visible: style.showMuteBadge,
            leftPx: style.muteBadgeOffsetX,
            widthPx: style.muteBadgeWidth,
            yPx: style.muteBadgeOffsetY,
            heightPx: style.muteBadgeHeight,
            radius: style.muteBadgeRadius,
            label: style.muteBadgeLabel,
            fillStyle: style.muteBadgeFill,
            strokeStyle: style.muteBadgeStroke,
            textFill: style.muteBadgeTextFill,
        },
        {
            visible: style.showFormantBadge,
            leftPx: style.formantBadgeOffsetX,
            widthPx: style.formantBadgeWidth,
            yPx: style.formantBadgeOffsetY,
            heightPx: style.formantBadgeHeight,
            radius: style.formantBadgeRadius,
            label: style.formantBadgeLabel,
            fillStyle: style.formantBadgeFill,
            strokeStyle: style.formantBadgeStroke,
            textFill: style.formantBadgeTextFill,
        },
    ]) {
        if (
            !badge.visible ||
            !isClipHeaderControlVisible({ leftPx: badge.leftPx, widthPx: badge.widthPx }, layout)
        ) {
            continue;
        }
        const badgeX = clipLeft + badge.leftPx;
        const badgeY = clipTop + badge.yPx;
        ctx.beginPath();
        ctx.roundRect(badgeX, badgeY, badge.widthPx, badge.heightPx, badge.radius);
        ctx.fillStyle = badge.fillStyle;
        ctx.fill();
        ctx.strokeStyle = badge.strokeStyle;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = badge.textFill;
        ctx.font = `bold 9px ${fontFamily}`;
        ctx.textBaseline = "middle";
        ctx.textAlign = "center";
        ctx.fillText(badge.label, badgeX + badge.widthPx / 2, badgeY + badge.heightPx / 2 + 0.5);
        ctx.textAlign = "start";
    }

    /*
     * MIDI 身份 chip：三段琴键 + 来源下划线 + 监听圆点。
     *
     * 绘制与命中读同一份矩形（midiChipGeometry），因此「看到的」与「可点的」不会分叉。
     */
    if (style.showIdentityBadge) {
        const chip = midiChipGeometry(style);
        if (
            chip.visible &&
            isClipHeaderControlVisible({ leftPx: chip.x, widthPx: chip.width }, layout)
        ) {
            const chipX = clipLeft + chip.x;
            const chipY = clipTop + chip.y;
            ctx.beginPath();
            ctx.roundRect(chipX, chipY, chip.width, chip.height, style.identityBadgeRadius);
            ctx.fillStyle = style.identityBadgeFill;
            ctx.fill();
            ctx.strokeStyle = style.identityBadgeStroke;
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = style.identityBadgeGlyph;
            for (const bar of midiChipBars(chip, style.identityBadgeKind)) {
                ctx.fillRect(clipLeft + bar.x, clipTop + bar.y, bar.width, bar.height);
            }
            // 来源：底部 2px 的 accent 下划线（与「普通 MIDI」在不看颜色时也能分开）。
            if (style.identityBadgeKind === "midiPitchSource") {
                ctx.fillRect(chipX + 2, chipY + chip.height - 3, chip.width - 4, 2);
            }
            // 监听开：右上角 3px 圆点。
            if (style.identityBadgeMonitor) {
                ctx.beginPath();
                ctx.arc(chipX + chip.width - 3.5, chipY + 3.5, 1.5, 0, Math.PI * 2);
                ctx.fill();
            }
        }
    }

    if (style.showGainLabel && layout.gainLabelVisible) {
        ctx.fillStyle = style.textFill;
        ctx.font = `10px ${fontFamily}`;
        ctx.textBaseline = "middle";
        if (style.showPlaybackRate && layout.rateLabelVisible) {
            ctx.fillText(style.playbackRateLabel, clipLeft + layout.rateLabelLeftPx, clipTop + 9);
        }
        ctx.fillText(style.gainLabel, clipLeft + layout.gainLabelLeftPx, clipTop + 9);
    }

    /*
     * MIDI 事实读数：`C3–C5`。
     *
     * 【为什么用 0.75 的透明度而不是另取一个颜色】Canvas2D 读不到 `--qt-text-muted`
     * （那是一个 CSS 变量），而头部文字色已经是按主题算好的对比色；压到 75% 就是
     * 「同一行里更次要的那一段」，与 `x1 0 dB` 并排但不同档 —— 不需要第二份色值。
     */
    if (factsLabel !== null && layout.midiFactsVisible) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(clipLeft, clipTop, clipWidth, headerHeight);
        ctx.clip();
        ctx.fillStyle = style.textFill;
        ctx.globalAlpha = style.mutedAlpha * 0.75;
        ctx.font = CLIP_HEADER_LABEL_FONT_STYLE + " " + fontFamily;
        ctx.textBaseline = "middle";
        ctx.fillText(factsLabel, clipLeft + layout.midiFactsLeftPx, clipTop + 9);
        ctx.restore();
        ctx.globalAlpha = style.mutedAlpha;
    }

    if (!args.isRenaming && style.showName && layout.nameVisible) {
        const textStartX = clipLeft + layout.nameLeftPx;
        const availableWidth = layout.nameWidthPx;
        const name = ellipsizeClipNameToWidth(args.name, availableWidth, fontFamily);
        if (name.length > 0) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(textStartX, clipTop, availableWidth, headerHeight);
            ctx.clip();
            ctx.fillStyle = style.textFill;
            ctx.font = `12px ${fontFamily}`;
            ctx.textBaseline = "middle";
            ctx.fillText(name, textStartX, clipTop + 9);
            ctx.restore();
        }
    }
    ctx.globalAlpha = 1;
}

/**
 * header 层消费的 clip 字段子集。
 *
 * 刻意做成**结构化子集**（与 drawTimelineCanvas 的 clips 参数同形，可选字段
 * 保持一致）：宿主把同一份 detailDrawClips 同时喂给细节层与本层，两边字段
 * 不同步就会分叉。
 */
export interface TimelineClipHeaderLayerClip {
    readonly id: string;
    readonly trackId: string;
    readonly name: string;
    readonly leftPx: number;
    readonly topPx: number;
    readonly widthPx: number;
    readonly heightPx: number;
    readonly headerHeightPx: number;
    readonly selected: boolean;
    readonly muted: boolean;
    readonly gain: number;
    readonly playbackRate: number;
    readonly groupId?: string;
    readonly contentKind?: import("../../../../utils/clipContentKind").ClipContentKind;
    readonly previewIdentityKind?: import("../../../../features/midiEditor/previewIdentity").MidiPreviewIdentityKind;
    readonly midiPreviewEnabled?: boolean;
    readonly midiFactsLabel?: string;
    readonly trailingHeaderOverlapPx?: number;
    readonly isRenaming?: boolean;
    readonly trackColor?: string;
}

/** Clip header 层的绘制参数（视口层：ctx 已平移到当前视口的内容原点）。 */
export interface TimelineClipHeaderLayerArgs {
    /** 视口宽 / 高（CSS px）。 */
    readonly width: number;
    readonly height: number;
    readonly clips: readonly TimelineClipHeaderLayerClip[];
    /** 当前视口左缘 / 上缘（内容坐标，CSS px）。 */
    readonly viewportLeftPx: number;
    readonly viewportTopPx: number;
    readonly fontFamily?: string;
    readonly darkMode?: boolean;
    readonly activeGroupIds?: ReadonlySet<string>;
    readonly disabledGroupIds?: readonly string[];
}

/**
 * 重画一张视口大小的 clip header 层。
 *
 * 【为什么每帧都重画】header 的锚点与可用宽度都是 `scrollLeft` 的函数：clip 左缘
 * 滚出画面后内容粘在可见左缘，滚动一下排版就要重算（右侧标签也贴可见右缘）。这
 * 一层只有可见的十几个 clip，重画成本远小于细节层（淡变曲线 / 音高折线 / 音符
 * 预览都在细节层，照旧滚动零重绘）。
 *
 * @param ctx 目标上下文（已平移到内容坐标）。
 * @param args 视口 + clip 模型。
 * @returns 无返回值。
 */
export function drawTimelineClipHeaderLayer(
    ctx: CanvasRenderingContext2D,
    args: TimelineClipHeaderLayerArgs,
): void {
    const fontFamily = args.fontFamily || resolveFontFamily();
    const darkMode =
        args.darkMode ??
        (typeof document !== "undefined" && document.documentElement.dataset.theme === "dark");
    const viewportRightPx = args.viewportLeftPx + args.width;
    const viewportBottomPx = args.viewportTopPx + args.height;

    /*
     * 绘制顺序 = 时间顺序（后开始的片段后画 → 压在先开始之上），与旧实现里
     * `overlapHeaderItems` 的最终重绘顺序同源。同起点按 id 升序定序（稳定）。
     */
    const ordered = args.clips
        .filter((clip) => {
            const clipWidthPx = Math.max(1, clip.widthPx);
            if (clip.leftPx + clipWidthPx < args.viewportLeftPx) return false;
            if (clip.leftPx > viewportRightPx) return false;
            const headerHeightPx = Math.max(1, Math.min(clip.heightPx, clip.headerHeightPx));
            if (clip.topPx + headerHeightPx < args.viewportTopPx) return false;
            return clip.topPx <= viewportBottomPx;
        })
        .sort((a, b) => {
            const byLeft = a.leftPx - b.leftPx;
            if (Math.abs(byLeft) > 1e-9) return byLeft;
            return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
        });

    for (const clip of ordered) {
        const clipWidthPx = Math.max(1, clip.widthPx);
        const headerHeightPx = Math.max(1, Math.min(clip.heightPx, clip.headerHeightPx));
        const trailingOverlapPx = Math.max(0, clip.trailingHeaderOverlapPx ?? 0);
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: clip.leftPx,
            clipWidthPx,
            trailingOverlapPx,
            viewportLeftPx: args.viewportLeftPx,
            viewportWidthPx: args.width,
        });
        if (geometry.availableWidthPx <= 0) continue;

        const isGroupActive =
            clip.groupId != null && args.activeGroupIds?.has(clip.groupId) === true;
        const isGroupDisabled =
            clip.groupId != null && (args.disabledGroupIds?.includes(clip.groupId) ?? false);
        /*
         * 样式档位（哪些控件 / 标签 / 名字可见）按**可见宽度**重算：clip 只露出
         * 很窄一截时自然退到低档位，露得多就恢复完整控件条。
         */
        const style = buildTimelineClipVisualStyle({
            widthPx: geometry.availableWidthPx,
            trackColor: clip.trackColor,
            selected: clip.selected,
            muted: clip.muted,
            gain: clip.gain,
            playbackRate: clip.playbackRate,
            name: clip.name,
            fontFamily,
            contentKind: clip.contentKind,
            identityKind: clip.previewIdentityKind ?? null,
            midiPreviewEnabled: clip.midiPreviewEnabled === true,
            groupId: clip.groupId,
            isGroupActive,
            isGroupDisabled,
            darkMode,
        });
        const factsLabel = clip.midiFactsLabel ?? null;
        const factsWidth =
            factsLabel === null
                ? 0
                : measureTextWidth(factsLabel, CLIP_HEADER_LABEL_FONT_STYLE, fontFamily);
        const layout = resolveClipHeaderLayout({
            clipWidthPx: geometry.availableWidthPx,
            trailingOverlapPx: 0,
            leadingControlsWidth: style.leadingControlsWidth,
            showGainLabel: style.showGainLabel,
            showPlaybackRate: style.showPlaybackRate,
            gainLabelWidth: style.gainLabelWidth,
            rateLabelWidth: style.rateLabelWidth,
            showMidiFacts: factsLabel !== null,
            midiFactsWidth: factsWidth,
        });
        drawClipHeaderContent(
            ctx,
            {
                style,
                layout,
                leftPx: clip.leftPx + geometry.contentLeftPx,
                topPx: clip.topPx,
                widthPx: geometry.availableWidthPx,
                headerHeightPx,
                name: clip.name,
                isRenaming: clip.isRenaming === true,
                midiFactsLabel: factsLabel,
                isGroupDisabled,
            },
            fontFamily,
        );
    }
}
