/**
 * 力度柱几何（D4 的回归）。
 *
 * 【为什么这五条】它们分别对应五种"看起来能用、实际不能用"的形态：
 * 1. 单音符：基线（柱在起点、宽 3px）；
 * 2. 三音和弦：**三根柱的 x 必须互不相同** —— 这正是旧实现的失败点（三根重合）；
 * 3. 超过四枚：并成一根聚合柱，且它代表**全部**下标（否则拖不到被并掉的那几枚）；
 * 4. 滚动后：x 跟着视口走（几何必须来自投影，不能自己拿秒数当像素）；
 * 5. 空表：不产出空壳柱。
 */
import { describe, expect, it } from "vitest";

import { hitVelocityBar, velocityBarRects, VELOCITY_BAR_WIDTH_PX } from "./midiVelocityLayout";
import { MIDI_DEFAULT_ROW_HEIGHT_PX, secToX, type MidiViewport } from "./midiViewport";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        contentWidthPx: 512,
        paddedContentWidthPx: 1312,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
        ...overrides,
    };
}

function note(startSec: number, channel = 0) {
    return { startSec, endSec: startSec + 0.25, note: 60, channel };
}

describe("力度柱几何", () => {
    it("单音符：一根柱，落在起点像素列", () => {
        const v = view();
        const rects = velocityBarRects([note(1)], v);
        expect(rects).toHaveLength(1);
        expect(rects[0]!.x).toBe(Math.round(secToX(v, 1)));
        expect(rects[0]!.width).toBe(VELOCITY_BAR_WIDTH_PX);
        expect(rects[0]!.indices).toEqual([0]);
        expect(rects[0]!.lane).toBe(0);
    });

    it("三音和弦：三根柱的 x 互不相同，且都在这一个像素列附近", () => {
        const v = view();
        const rects = velocityBarRects([note(1, 0), note(1, 1), note(1, 2)], v);
        expect(rects).toHaveLength(3);
        expect(new Set(rects.map((rect) => rect.x)).size).toBe(3);
        expect(rects.map((rect) => rect.lane)).toEqual([0, 1, 2]);
        const column = Math.round(secToX(v, 1));
        expect(rects.map((rect) => rect.x)).toEqual([column, column + 1, column + 2]);
    });

    it("超过四枚：并成一根聚合柱，代表组内全部音符", () => {
        const v = view();
        const notes = [note(1), note(1), note(1), note(1), note(1), note(1)];
        const rects = velocityBarRects(notes, v);
        expect(rects).toHaveLength(1);
        expect(rects[0]!.indices).toEqual([0, 1, 2, 3, 4, 5]);
        expect(rects[0]!.index).toBe(0);
        expect(rects[0]!.width).toBeGreaterThan(VELOCITY_BAR_WIDTH_PX);
        expect(rects[0]!.lane).toBe(-1);
    });

    it("滚动之后柱跟着视口走", () => {
        const notes = [note(1)];
        const before = velocityBarRects(notes, view());
        const after = velocityBarRects(notes, view({ scrollLeftPx: 32 }));
        expect(after[0]!.x).toBe(before[0]!.x - 32);
    });

    it("空表没有柱", () => {
        expect(velocityBarRects([], view())).toEqual([]);
        // 非有限起点不产柱（NaN 会被 Math.round 保留成 NaN，进而污染整组）。
        expect(velocityBarRects([note(Number.NaN)], view())).toEqual([]);
    });

    it("命中：柱身内部优先于 1px 之外的相邻柱", () => {
        const v = view();
        const notes = [note(1, 0), note(1, 1)];
        const rects = velocityBarRects(notes, v);
        const second = rects[1]!;
        const hit = hitVelocityBar({ notes, v, xPx: second.x + 1, tolerancePx: 6 });
        expect(hit?.indices).toEqual([second.index]);
    });

    it("命中：聚合柱返回组内全部音符", () => {
        const v = view();
        const notes = [note(1), note(1), note(1), note(1), note(1)];
        const hit = hitVelocityBar({
            notes,
            v,
            xPx: Math.round(secToX(v, 1)) + 3,
            tolerancePx: 6,
        });
        expect(hit?.indices).toEqual([0, 1, 2, 3, 4]);
    });

    it("命中：远离与非法输入返回 null", () => {
        const v = view();
        const notes = [note(1)];
        expect(hitVelocityBar({ notes, v, xPx: secToX(v, 1) + 40, tolerancePx: 6 })).toBeNull();
        expect(hitVelocityBar({ notes, v, xPx: Number.NaN, tolerancePx: 6 })).toBeNull();
    });
});
