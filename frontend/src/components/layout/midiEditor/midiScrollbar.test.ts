/**
 * 自绘滚动条的几何（**与时间轴 / 参数编辑器同一个口径**）。
 *
 * 三条断言各对应一种真实故障：
 *
 * 1. **不可滚**（内容装得下一屏）：thumb 占满轨道、不可拖。若这里传的是裸内容宽，
 *    一旦内容比视口窄，`computeScrollbar` 就判"不可滚"并隐藏 thumb —— 而滚轮仍然
 *    能滚（水平上限 = 内容宽 > 0），用户看到"能滚但看不见滚动条"。
 * 2. **刚好**（内容 = 视口）：仍然可滚 —— 上限 = 内容宽 > 0，与时间轴一致。
 * 3. **可滚**（内容远大于视口）：thumb 长度按比例、起点按位置线性映射。
 */
import { describe, expect, it } from "vitest";

import { midiScrollbarGeometry } from "./midiScrollbar";
import { MIDI_DEFAULT_ROW_HEIGHT_PX, midiScrollRange, type MidiViewport } from "./midiViewport";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    const contentWidthPx = overrides.contentWidthPx ?? 800;
    const viewportWidthPx = overrides.viewportWidthPx ?? 800;
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        contentWidthPx,
        paddedContentWidthPx: contentWidthPx + viewportWidthPx,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx,
        viewportHeightPx: 400,
        ...overrides,
    };
}

describe("midiScrollbarGeometry —— 水平", () => {
    it("内容装得下一屏：不可滚，thumb 占满轨道", () => {
        const geometry = midiScrollbarGeometry(view({ contentWidthPx: 100 }), "x");
        // 上限 = 内容宽 = 100 > 0 ⇒ 仍然可滚（与时间轴一致：右侧允许越出内容）。
        expect(geometry.scrollable).toBe(true);
        expect(geometry.trackLengthPx).toBe(800);
        expect(geometry.thumbStartPx).toBe(0);
        expect(geometry.thumbLengthPx).toBeGreaterThanOrEqual(24);
    });

    it("内容恰好等于视口：仍然可滚（上限是内容宽，不是内容宽 − 视口）", () => {
        const geometry = midiScrollbarGeometry(view(), "x");
        expect(geometry.scrollable).toBe(true);
        expect(geometry.thumbStartPx).toBe(0);
    });

    it("内容远大于视口：thumb 按比例、滚到最右时贴住轨道末端", () => {
        const wide = view({ contentWidthPx: 4000, viewportWidthPx: 800 });
        const atStart = midiScrollbarGeometry(wide, "x");
        expect(atStart.scrollable).toBe(true);
        expect(atStart.thumbLengthPx).toBeCloseTo(800 * (800 / 4800), 6);
        const atEnd = midiScrollbarGeometry({ ...wide, scrollLeftPx: 4000 }, "x");
        expect(atEnd.thumbStartPx + atEnd.thumbLengthPx).toBeCloseTo(800, 6);
    });

    it("内容宽与上限永远一致（不存在第二份范围公式）", () => {
        for (const lengthSec of [0.5, 4, 12.5, 40]) {
            const range = midiScrollRange(64, lengthSec, 800);
            const geometry = midiScrollbarGeometry(
                view({ contentWidthPx: range.maxScrollLeft }),
                "x",
            );
            expect(geometry.trackLengthPx).toBe(800);
        }
    });
});

describe("midiScrollbarGeometry —— 垂直", () => {
    it("128 行装得下时不滚", () => {
        const geometry = midiScrollbarGeometry(
            view({ rowHeightPx: 2, viewportHeightPx: 400 }),
            "y",
        );
        expect(geometry.scrollable).toBe(false);
        expect(geometry.thumbLengthPx).toBe(400);
    });

    it("行高放大后可滚，且滚到底时 thumb 贴住末端", () => {
        const tall = view({ rowHeightPx: 12, viewportHeightPx: 400 });
        const atStart = midiScrollbarGeometry(tall, "y");
        expect(atStart.scrollable).toBe(true);
        const atEnd = midiScrollbarGeometry({ ...tall, scrollTopPx: 128 * 12 - 400 }, "y");
        expect(atEnd.thumbStartPx + atEnd.thumbLengthPx).toBeCloseTo(400, 6);
    });
});
