import { describe, expect, it } from "vitest";

import type { TimelineClipHeaderLayerClip } from "./timelineClipHeaderRenderer.js";

/** 最小记录型上下文：只关心 fillText 的位置（header 内容层没有块面合批）。 */
class HeaderRecordingContext {
    fillStyle = "";
    strokeStyle = "";
    lineWidth = 1;
    globalAlpha = 1;
    font = "";
    textBaseline = "";
    textAlign = "start";
    lineCap = "butt";
    fillTexts: Array<{ text: string; x: number; y: number }> = [];
    clipCount = 0;

    beginPath(): void {}
    roundRect(): void {}
    rect(): void {}
    arc(): void {}
    ellipse(): void {}
    moveTo(): void {}
    lineTo(): void {}
    closePath(): void {}
    fill(): void {}
    stroke(): void {}
    fillRect(): void {}
    save(): void {}
    restore(): void {}
    clip(): void {
        this.clipCount += 1;
    }
    fillText(text: string, x: number, y: number): void {
        this.fillTexts.push({ text, x, y });
    }
}

function clip(overrides: Partial<TimelineClipHeaderLayerClip> = {}): TimelineClipHeaderLayerClip {
    return {
        id: "clip",
        trackId: "track",
        name: "Clip name",
        leftPx: 0,
        topPx: 0,
        widthPx: 400,
        heightPx: 90,
        headerHeightPx: 18,
        selected: false,
        muted: false,
        gain: 0,
        playbackRate: 1,
        ...overrides,
    };
}

async function load() {
    return import("./timelineClipHeaderRenderer.js");
}

describe("drawTimelineClipHeaderLayer", () => {
    it("clip 完全可见时内容仍在 clip 自身左缘排版", async () => {
        const { drawTimelineClipHeaderLayer } = await load();
        const ctx = new HeaderRecordingContext();
        drawTimelineClipHeaderLayer(ctx as unknown as CanvasRenderingContext2D, {
            width: 800,
            height: 90,
            clips: [clip({ leftPx: 120, widthPx: 400 })],
            viewportLeftPx: 0,
            viewportTopPx: 0,
            fontFamily: "sans-serif",
            darkMode: true,
        });
        const name = ctx.fillTexts.find((item) => item.text.includes("Clip"));
        expect(name).toBeDefined();
        expect(name!.x).toBeGreaterThan(120);
    });

    it("clip 左缘滚出后，header 内容锚定到视口左缘（sticky）", async () => {
        const { drawTimelineClipHeaderLayer } = await load();
        const ctx = new HeaderRecordingContext();
        drawTimelineClipHeaderLayer(ctx as unknown as CanvasRenderingContext2D, {
            width: 400,
            height: 90,
            clips: [clip({ leftPx: 0, widthPx: 1200, name: "Sticky name" })],
            viewportLeftPx: 600,
            viewportTopPx: 0,
            fontFamily: "sans-serif",
            darkMode: true,
        });
        const name = ctx.fillTexts.find((item) => item.text.includes("Sticky"));
        expect(name).toBeDefined();
        // 锚点 = 内容坐标 600（视口左缘），不是被滚走的 clip 左缘 0。
        expect(name!.x).toBeGreaterThanOrEqual(600);
        expect(name!.x).toBeLessThan(600 + 400);
    });

    it("可见宽度变窄时按控件优先级收敛（不画名称，保留低档控件）", async () => {
        const { drawTimelineClipHeaderLayer } = await load();
        const ctx = new HeaderRecordingContext();
        drawTimelineClipHeaderLayer(ctx as unknown as CanvasRenderingContext2D, {
            width: 60,
            height: 90,
            clips: [clip({ leftPx: 0, widthPx: 1200, name: "Narrow name" })],
            viewportLeftPx: 1140,
            viewportTopPx: 0,
            fontFamily: "sans-serif",
            darkMode: true,
        });
        expect(ctx.fillTexts.some((item) => item.text.includes("Narrow"))).toBe(false);
        expect(ctx.fillTexts.some((item) => item.text === "M")).toBe(true);
        expect(ctx.fillTexts.some((item) => item.text === "F")).toBe(false);
    });

    it("后开始的 Clip 的 header 后画，占据重叠区", async () => {
        const { drawTimelineClipHeaderLayer } = await load();
        const ctx = new HeaderRecordingContext();
        drawTimelineClipHeaderLayer(ctx as unknown as CanvasRenderingContext2D, {
            width: 2200,
            height: 90,
            clips: [
                clip({ id: "later", name: "Later", leftPx: 500, widthPx: 1500 }),
                clip({
                    id: "earlier",
                    name: "Earlier",
                    widthPx: 600,
                    trailingHeaderOverlapPx: 100,
                }),
            ],
            viewportLeftPx: 0,
            viewportTopPx: 0,
            fontFamily: "sans-serif",
            darkMode: true,
        });
        expect(
            ctx.fillTexts
                .filter((item) => item.text === "Earlier" || item.text === "Later")
                .map((item) => item.text),
        ).toEqual(["Earlier", "Later"]);
    });

    it("前一个 Clip 的名称与右侧标签在尾部重叠边界前收边", async () => {
        const { drawTimelineClipHeaderLayer } = await load();
        const ctx = new HeaderRecordingContext();
        drawTimelineClipHeaderLayer(ctx as unknown as CanvasRenderingContext2D, {
            width: 600,
            height: 90,
            clips: [
                clip({
                    id: "earlier",
                    name: "CONTROL ROOM",
                    widthPx: 300,
                    gain: 2,
                    playbackRate: 2,
                    trailingHeaderOverlapPx: 100,
                }),
            ],
            viewportLeftPx: 0,
            viewportTopPx: 0,
            fontFamily: "sans-serif",
            darkMode: true,
        });
        const tailTexts = ctx.fillTexts.filter(
            (item) => item.y === 9 && (item.text.includes("dB") || item.text.startsWith("x")),
        );
        expect(tailTexts.length).toBeGreaterThan(0);
        for (const item of tailTexts) {
            expect(item.x).toBeLessThanOrEqual(194);
        }
    });
});
