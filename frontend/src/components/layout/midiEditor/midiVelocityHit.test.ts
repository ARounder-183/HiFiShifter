/**
 * 力度柱的命中是**矩形，不是列**（I94 / I95）。
 *
 * 用户报的原始现象：指针停在柱子**上方**的空白里，光标是 `ns-resize`，读数气泡
 * 还写着「力度 100」—— 按下就抓住了那根柱。根因是旧命中只看 x（注释还专门写了
 * 「纵向不参与」），而 lane 的纵轴是**力度值**：柱子的高度**就是**它的值，柱子上方
 * 那块空白没有值。
 *
 * 四类断言：
 * 1. 柱子上方 1px ⇒ 按点命中为 null、按列命中仍然命中（涂抹必须还能用）；
 * 2. 柱身内部 ⇒ 两者都命中；
 * 3. 低力度柱（值 3）的命中高度 ≥ 6px（否则"低力度点不中"）；
 * 4. 聚合柱的值 = 组内最大（与画出来的高度同一条规则）。
 */
import { describe, expect, it } from "vitest";

import {
    VELOCITY_BAR_HIT_SLOP_PX,
    VELOCITY_BAR_MIN_HIT_PX,
    velocityBarAtColumnX,
    velocityBarAtPoint,
    velocityBarRects,
    velocityBarValue,
} from "./midiVelocityLayout";
import { velocityValueToY } from "./midiLaneGeometry";
import { MIDI_DEFAULT_ROW_HEIGHT_PX, type MidiViewport } from "./midiViewport";

const HEIGHT = 96;

function view(): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 512,
        contentWidthPx: 512,
        paddedContentWidthPx: 1312,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
    };
}

function note(startSec: number, velocity: number, pitch = 60) {
    return { startSec, endSec: startSec + 0.25, note: pitch, velocity };
}

/** 一根柱的顶端 y（画出来的高度）。 */
function barTopY(velocity: number): number {
    return velocityValueToY(velocity, HEIGHT);
}

describe("velocityBarAtPoint（按点：矩形）", () => {
    it("柱子上方 3px（超出 2px 容差）⇒ 不命中；按列命中仍然命中（涂抹不受影响）", () => {
        const v = view();
        const notes = [note(1, 100)];
        const rect = velocityBarRects(notes, v)[0]!;
        const justAbove = barTopY(100) - VELOCITY_BAR_HIT_SLOP_PX - 1;
        expect(
            velocityBarAtPoint({
                notes,
                v,
                xPx: rect.x + 1,
                yPx: justAbove,
                heightPx: HEIGHT,
                tolerancePx: 6,
            }),
        ).toBeNull();
        // 同一个点，按列命中：涂抹的语义就是"我按在空白里"。
        expect(velocityBarAtColumnX({ notes, v, xPx: rect.x + 1, tolerancePx: 6 })).not.toBeNull();
    });

    it("柱身内部 ⇒ 命中", () => {
        const v = view();
        const notes = [note(1, 100)];
        const rect = velocityBarRects(notes, v)[0]!;
        const inside = (barTopY(100) + velocityValueToY(0, HEIGHT)) / 2;
        const hit = velocityBarAtPoint({
            notes,
            v,
            xPx: rect.x + 1,
            yPx: inside,
            heightPx: HEIGHT,
            tolerancePx: 6,
        });
        expect(hit?.indices).toEqual([0]);
    });

    it("纵向容差 = VELOCITY_BAR_HIT_SLOP_PX（再高一点就不行）", () => {
        const v = view();
        const notes = [note(1, 100)];
        const rect = velocityBarRects(notes, v)[0]!;
        const edge = barTopY(100) - VELOCITY_BAR_HIT_SLOP_PX;
        const args = {
            notes,
            v,
            xPx: rect.x + 1,
            heightPx: HEIGHT,
            tolerancePx: 6,
        };
        expect(velocityBarAtPoint({ ...args, yPx: edge + 0.5 })).not.toBeNull();
        expect(velocityBarAtPoint({ ...args, yPx: edge - 0.5 })).toBeNull();
    });

    it("低力度柱（值 3）仍然抓得住：命中高度至少 VELOCITY_BAR_MIN_HIT_PX", () => {
        const v = view();
        const notes = [note(1, 3)];
        const rect = velocityBarRects(notes, v)[0]!;
        const bottom = velocityValueToY(0, HEIGHT);
        // 柱身只有 2px 高，命中带必须把它撑到 6px。
        expect(bottom - barTopY(3)).toBeLessThan(VELOCITY_BAR_MIN_HIT_PX);
        expect(
            velocityBarAtPoint({
                notes,
                v,
                xPx: rect.x + 1,
                yPx: bottom - VELOCITY_BAR_MIN_HIT_PX + 1,
                heightPx: HEIGHT,
                tolerancePx: 6,
            }),
        ).not.toBeNull();
    });

    it("柱底之下也算命中（贴着底边那一下）", () => {
        const v = view();
        const notes = [note(1, 64)];
        const rect = velocityBarRects(notes, v)[0]!;
        expect(
            velocityBarAtPoint({
                notes,
                v,
                xPx: rect.x + 1,
                yPx: velocityValueToY(0, HEIGHT) + 1,
                heightPx: HEIGHT,
                tolerancePx: 6,
            }),
        ).not.toBeNull();
    });

    it("横向仍然是柱宽 + 容差（3px 的柱子在触控板上要抓得住）", () => {
        const v = view();
        const notes = [note(1, 64)];
        const rect = velocityBarRects(notes, v)[0]!;
        const inside = (barTopY(64) + velocityValueToY(0, HEIGHT)) / 2;
        const hitAt = (xPx: number) =>
            velocityBarAtPoint({ notes, v, xPx, yPx: inside, heightPx: HEIGHT, tolerancePx: 6 });
        expect(hitAt(rect.x + rect.width + 6)).not.toBeNull();
        expect(hitAt(rect.x + rect.width + 8)).toBeNull();
    });

    it("非法坐标 ⇒ null", () => {
        const v = view();
        const notes = [note(1, 64)];
        expect(
            velocityBarAtPoint({
                notes,
                v,
                xPx: Number.NaN,
                yPx: 10,
                heightPx: HEIGHT,
                tolerancePx: 6,
            }),
        ).toBeNull();
        expect(
            velocityBarAtPoint({
                notes,
                v,
                xPx: 10,
                yPx: Number.NaN,
                heightPx: HEIGHT,
                tolerancePx: 6,
            }),
        ).toBeNull();
    });
});

describe("velocityBarValue（一根柱的值只有一处计算）", () => {
    it("聚合柱 = 组内最大（与画出来的高度同一条规则）", () => {
        const v = view();
        const notes = [
            note(1, 30, 60),
            note(1, 118, 62),
            note(1, 77, 64),
            note(1, 12, 65),
            note(1, 99, 67),
        ];
        const rect = velocityBarRects(notes, v)[0]!;
        expect(rect.indices).toHaveLength(5);
        expect(velocityBarValue(notes, rect)).toBe(118);
    });

    it("缺字段 / 越界都夹进 0..127", () => {
        const v = view();
        const notes = [{ startSec: 1, endSec: 1.25, note: 60 }];
        const rect = velocityBarRects(notes, v)[0]!;
        expect(velocityBarValue(notes, rect)).toBe(0);
        expect(velocityBarValue([{ ...notes[0]!, velocity: 999 }], rect)).toBe(127);
    });
});
