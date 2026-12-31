/**
 * 细节层：回绕三角**逐 lane** 落笔（F4–F7 / I408）。
 *
 * 模型层已经保证每条 MIDI lane 带自己的 `loopMarkersPx`；这里验证绘制端真的
 * 按 lane 的 top 平移，而不是把整排三角画在 body 顶部。用记录式 2D 上下文：
 * `translate` 会累积到 `fillRect` 的坐标上，于是断言的是**内容坐标**。
 */
import { beforeEach, describe, expect, it } from "vitest";

import { drawTimelineCanvas } from "./timelineCanvasRenderer";
import type { TimelineCanvasClipModel } from "./timelineCanvasModel";

class RecordingPath2D {
    readonly rects: Array<{ x: number; y: number; w: number; h: number }> = [];
    roundRect(x: number, y: number, w: number, h: number): void {
        this.rects.push({ x, y, w, h });
    }
}

interface Rect {
    x: number;
    y: number;
    w: number;
    h: number;
}

class RecordingContext {
    fillStyle = "";
    strokeStyle = "";
    lineWidth = 1;
    globalAlpha = 1;
    font = "";
    textAlign = "left";
    textBaseline = "alphabetic";
    lineCap = "butt";
    globalCompositeOperation = "source-over";
    readonly rects: Rect[] = [];
    private offset = { x: 0, y: 0 };
    private stack: Array<{ x: number; y: number }> = [];

    save(): void {
        this.stack.push({ ...this.offset });
    }
    restore(): void {
        const prev = this.stack.pop();
        if (prev) this.offset = prev;
    }
    translate(x: number, y: number): void {
        this.offset = { x: this.offset.x + x, y: this.offset.y + y };
    }
    setTransform(): void {}
    clearRect(): void {}
    beginPath(): void {}
    closePath(): void {}
    moveTo(): void {}
    lineTo(): void {}
    arc(): void {}
    ellipse(): void {}
    roundRect(): void {}
    strokeRect(): void {}
    rect(): void {}
    clip(): void {}
    fill(): void {}
    stroke(): void {}
    fillText(): void {}
    measureText(text: string): { width: number } {
        return { width: text.length * 6 };
    }
    fillRect(x: number, y: number, w: number, h: number): void {
        this.rects.push({ x: x + this.offset.x, y: y + this.offset.y, w, h });
    }
    createLinearGradient(): unknown {
        return { addColorStop(): void {} };
    }
}

function clip(overrides: Partial<TimelineCanvasClipModel> = {}): TimelineCanvasClipModel {
    return {
        id: "mix",
        trackId: "track",
        name: "Mix",
        leftPx: 0,
        topPx: 0,
        widthPx: 200,
        heightPx: 90,
        headerHeightPx: 18,
        fadeInPx: 0,
        fadeOutPx: 0,
        fadeInShape: 0,
        fadeOutShape: 0,
        fadeInDir: 0,
        fadeOutDir: 0,
        selected: false,
        muted: false,
        gain: 1,
        playbackRate: 1,
        isMidiClip: true,
        contentKind: "midi_take",
        isRenaming: false,
        snapOffsetPx: 0,
        ...overrides,
    };
}

let ctx: RecordingContext;

beforeEach(() => {
    ctx = new RecordingContext();
    (globalThis as unknown as { Path2D: unknown }).Path2D = RecordingPath2D;
    if ((globalThis as unknown as { window?: unknown }).window === undefined) {
        (globalThis as unknown as { window: unknown }).window = { devicePixelRatio: 1 };
    }
});

describe("drawTimelineCanvas · 逐 lane 回绕标记", () => {
    it("两条 MIDI lane 各自在自己的 top 处画三角", () => {
        drawTimelineCanvas(ctx as unknown as CanvasRenderingContext2D, {
            width: 400,
            height: 90,
            fontFamily: "sans-serif",
            darkMode: true,
            clips: [
                clip({
                    midiTakePreviewLanes: [
                        {
                            takeId: "a",
                            topPx: 0,
                            heightPx: 36,
                            inactive: false,
                            loopMarkersPx: [10],
                        },
                        {
                            takeId: "b",
                            topPx: 36,
                            heightPx: 36,
                            inactive: true,
                            loopMarkersPx: [20],
                        },
                    ],
                }),
            ],
        });
        const rows = ctx.rects.filter((rect) => rect.h <= 1.01 && rect.w > 0 && rect.w < 12);
        // 两条 lane 各有一枚三角（每个三角由多行设备像素组成）。
        const top = rows.filter((rect) => rect.y < 18 + 36);
        const bottom = rows.filter((rect) => rect.y >= 18 + 36);
        expect(top.length).toBeGreaterThan(0);
        expect(bottom.length).toBeGreaterThan(0);
        // 三角中心 x 落在各自的标记位置附近（行宽逐行收窄，取最宽行）。
        const widest = (list: Rect[]) =>
            list.reduce((best, rect) => (rect.w > best.w ? rect : best));
        expect(widest(top).x + widest(top).w / 2).toBeCloseTo(10.5, 0);
        expect(widest(bottom).x + widest(bottom).w / 2).toBeCloseTo(20.5, 0);
    });

    it("没有 lane 标记时不在 body 顶部画任何三角", () => {
        drawTimelineCanvas(ctx as unknown as CanvasRenderingContext2D, {
            width: 400,
            height: 90,
            fontFamily: "sans-serif",
            darkMode: true,
            clips: [clip()],
        });
        const rows = ctx.rects.filter((rect) => rect.h <= 1.01 && rect.w > 0 && rect.w < 12);
        expect(rows).toEqual([]);
    });
});
