import { describe, expect, it } from "vitest";

import {
    isClipHeaderControlVisible,
    resolveClipHeaderLayout,
    resolveClipHeaderViewportGeometry,
} from "./clipHeaderLayout";

describe("resolveClipHeaderLayout", () => {
    it("无重叠时名称与右侧标签保持原位置", () => {
        const layout = resolveClipHeaderLayout({
            clipWidthPx: 300,
            trailingOverlapPx: 0,
            leadingControlsWidth: 80,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: 45,
            rateLabelWidth: 22,
        });
        expect(layout.visibleRightPx).toBe(300);
        expect(layout.gainLabelRightPx).toBe(294);
        expect(layout.gainLabelLeftPx).toBe(249);
        expect(layout.rateLabelLeftPx).toBe(219);
        expect(layout.nameLeftPx).toBe(80);
        expect(layout.nameRightPx).toBe(215);
        expect(layout.nameVisible).toBe(true);
    });

    it("后序 Clip 覆盖尾部时名称与 dB/倍率整体左移", () => {
        const layout = resolveClipHeaderLayout({
            clipWidthPx: 300,
            trailingOverlapPx: 100,
            leadingControlsWidth: 80,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: 45,
            rateLabelWidth: 22,
        });
        expect(layout.visibleRightPx).toBe(200);
        expect(layout.gainLabelRightPx).toBe(194);
        expect(layout.gainLabelLeftPx).toBe(149);
        expect(layout.rateLabelLeftPx).toBe(119);
        expect(layout.nameRightPx).toBe(115);
        expect(layout.nameWidthPx).toBe(35);
        expect(layout.nameVisible).toBe(true);
    });

    it("尾部重叠过宽时先隐藏倍率、再隐藏 dB，不裁半个标签", () => {
        const rateHidden = resolveClipHeaderLayout({
            clipWidthPx: 300,
            trailingOverlapPx: 165,
            leadingControlsWidth: 80,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: 45,
            rateLabelWidth: 22,
        });
        expect(rateHidden.gainLabelVisible).toBe(true);
        expect(rateHidden.rateLabelVisible).toBe(false);

        const bothHidden = resolveClipHeaderLayout({
            clipWidthPx: 300,
            trailingOverlapPx: 260,
            leadingControlsWidth: 80,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: 45,
            rateLabelWidth: 22,
        });
        expect(bothHidden.gainLabelVisible).toBe(false);
        expect(bothHidden.rateLabelVisible).toBe(false);
        expect(bothHidden.nameVisible).toBe(false);
    });

    it("尾部遮挡宽度超过自身宽度时收敛到 Clip 宽度", () => {
        const layout = resolveClipHeaderLayout({
            clipWidthPx: 100,
            trailingOverlapPx: 999,
            leadingControlsWidth: 80,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: 45,
            rateLabelWidth: 22,
        });
        expect(layout.trailingOverlapPx).toBe(100);
        expect(layout.visibleRightPx).toBe(0);
        expect(layout.nameVisible).toBe(false);
        expect(layout.gainLabelVisible).toBe(false);
        expect(layout.rateLabelVisible).toBe(false);
    });

    it("非有限输入按 0 处理，不产生 NaN 几何", () => {
        const layout = resolveClipHeaderLayout({
            clipWidthPx: Number.NaN,
            trailingOverlapPx: Number.NaN,
            leadingControlsWidth: Number.NaN,
            showGainLabel: true,
            showPlaybackRate: true,
            gainLabelWidth: Number.NaN,
            rateLabelWidth: Number.NaN,
        });
        expect(layout.visibleRightPx).toBe(1);
        expect(Number.isFinite(layout.nameLeftPx)).toBe(true);
        expect(Number.isFinite(layout.nameRightPx)).toBe(true);
        expect(Number.isFinite(layout.gainLabelLeftPx)).toBe(true);
    });
});

describe("控件可见性", () => {
    const layout = resolveClipHeaderLayout({
        clipWidthPx: 300,
        trailingOverlapPx: 100,
        leadingControlsWidth: 80,
        showGainLabel: true,
        showPlaybackRate: true,
        gainLabelWidth: 45,
        rateLabelWidth: 22,
    });

    it("完全落在可见 header 区的左旋钮 / 徽标可见", () => {
        expect(isClipHeaderControlVisible({ leftPx: 4, widthPx: 22 }, layout)).toBe(true);
        expect(isClipHeaderControlVisible({ leftPx: 28, widthPx: 20 }, layout)).toBe(true);
    });

    it("跨过尾部重叠边界或完全被覆盖的控件不可见", () => {
        expect(isClipHeaderControlVisible({ leftPx: 192, widthPx: 20 }, layout)).toBe(false);
        expect(isClipHeaderControlVisible({ leftPx: 210, widthPx: 20 }, layout)).toBe(false);
    });
});

describe("resolveClipHeaderViewportGeometry（sticky 视口几何）", () => {
    it("clip 完全可见：锚点为 0，可用宽度 = clip 宽度", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: 100,
            clipWidthPx: 300,
            trailingOverlapPx: 0,
            viewportLeftPx: 0,
            viewportWidthPx: 800,
        });
        expect(geometry.contentLeftPx).toBe(0);
        expect(geometry.availableWidthPx).toBe(300);
        expect(geometry.sticky).toBe(false);
    });

    it("clip 左缘滚出视口后，锚点跟随视口左缘（sticky）", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: 0,
            clipWidthPx: 1000,
            trailingOverlapPx: 0,
            viewportLeftPx: 250,
            viewportWidthPx: 500,
        });
        expect(geometry.contentLeftPx).toBe(250);
        expect(geometry.availableWidthPx).toBe(500);
        expect(geometry.sticky).toBe(true);
    });

    it("clip 右缘超出视口：可用宽度截到视口右缘", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: 0,
            clipWidthPx: 1000,
            trailingOverlapPx: 0,
            viewportLeftPx: 0,
            viewportWidthPx: 500,
        });
        expect(geometry.contentLeftPx).toBe(0);
        expect(geometry.availableWidthPx).toBe(500);
    });

    it("尾部遮挡参与可见右缘：可用宽度 = 遮挡前宽度", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: 0,
            clipWidthPx: 300,
            trailingOverlapPx: 100,
            viewportLeftPx: 0,
            viewportWidthPx: 800,
        });
        expect(geometry.availableWidthPx).toBe(200);
    });

    it("sticky 锚点与尾部遮挡同时生效", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: 0,
            clipWidthPx: 300,
            trailingOverlapPx: 100,
            viewportLeftPx: 150,
            viewportWidthPx: 500,
        });
        expect(geometry.contentLeftPx).toBe(150);
        expect(geometry.availableWidthPx).toBe(50);
    });

    it("视口与 clip 不相交时可用宽度为 0", () => {
        const outside = resolveClipHeaderViewportGeometry({
            clipLeftPx: 1000,
            clipWidthPx: 200,
            trailingOverlapPx: 0,
            viewportLeftPx: 0,
            viewportWidthPx: 400,
        });
        expect(outside.availableWidthPx).toBe(0);

        const passed = resolveClipHeaderViewportGeometry({
            clipLeftPx: 0,
            clipWidthPx: 200,
            trailingOverlapPx: 0,
            viewportLeftPx: 400,
            viewportWidthPx: 400,
        });
        expect(passed.availableWidthPx).toBe(0);
    });

    it("非有限输入按 0 处理，不产生 NaN 几何", () => {
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: Number.NaN,
            clipWidthPx: Number.NaN,
            trailingOverlapPx: Number.NaN,
            viewportLeftPx: Number.NaN,
            viewportWidthPx: Number.NaN,
        });
        expect(Number.isFinite(geometry.contentLeftPx)).toBe(true);
        expect(Number.isFinite(geometry.availableWidthPx)).toBe(true);
        expect(geometry.availableWidthPx).toBe(0);
    });
});
