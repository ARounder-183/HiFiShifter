/**
 * ★ 横向量化格的不变量（I44 / I45）。
 *
 * 【要钉死什么】旧实现的列数 = `min(4096, ceil(片段 CSS 宽度))` —— 分辨率跟着
 * **片段有多长**走，而不是跟着屏幕。于是长片段在缩小后整块内容往左偏（分桶用
 * `Math.floor`，单向偏置均值半列），而放大时又是准的。
 *
 * 这里钉三条：列数只由视口决定、退化只可能由视口宽引起、分桶对称。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_PREVIEW_MAX_COLUMNS,
    MIDI_PREVIEW_OVERSCAN_PX,
    columnToLocalPx,
    localPxToColumn,
    resolvePreviewWindow,
} from "./previewWindow";

describe("I44 · 一列 = 一个物理像素，列数与片段宽度无关", () => {
    it("完全可见时列数 = 视口宽的物理像素数", () => {
        for (const dpr of [1, 1.25, 1.5, 2]) {
            const window = resolvePreviewWindow({
                clipLeftPx: 0,
                clipWidthPx: 4000,
                viewportWidthPx: 800,
                dpr,
            });
            /*
             * 片段比视口宽 ⇒ 窗口 = [0, 视口宽 + 预构建边距]。左侧没有额外边距：
             * 窗口不会越过片段左缘（片段从 0 开始，左边没有内容可算）。
             */
            expect(window.columnCssPx).toBeCloseTo(1 / dpr, 12);
            expect(window.columns).toBe(Math.ceil((800 + MIDI_PREVIEW_OVERSCAN_PX) * dpr));
        }
    });

    it("★ 同一视口下，两条宽度完全不同的片段得到**同样的列宽**", () => {
        const narrow = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 600,
            viewportWidthPx: 800,
            dpr: 2,
        });
        const wide = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 180_000,
            viewportWidthPx: 800,
            dpr: 2,
        });
        expect(narrow.columnCssPx).toBe(wide.columnCssPx);
        // 窄片段的窗口就是它自己；宽片段被视口截断。
        expect(narrow.columns).toBe(Math.ceil(600 * 2));
        expect(wide.columns).toBe(Math.ceil((800 + MIDI_PREVIEW_OVERSCAN_PX) * 2));
    });

    it("窗口左缘落在设备像素边界上（滚动不改变量化相位）", () => {
        for (const dpr of [1, 1.25, 1.5, 2, 2.5]) {
            const window = resolvePreviewWindow({
                clipLeftPx: 137.3,
                clipWidthPx: 5000,
                viewportWidthPx: 640,
                dpr,
            });
            const physical = window.leftPx * dpr;
            expect(Math.abs(physical - Math.round(physical))).toBeLessThan(1e-9);
        }
    });

    it("片段完全在视口之外时窗口为空（不是画错，是不画）", () => {
        const window = resolvePreviewWindow({
            clipLeftPx: 3200,
            clipWidthPx: 720,
            viewportWidthPx: 1200,
            dpr: 1,
        });
        expect(window.widthPx).toBe(0);
        expect(window.columns).toBe(1);
    });

    it("视口宽 <= 1（还没量到）时退回整条片段：宁可粗一点，也不要一片空白", () => {
        const window = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 300,
            viewportWidthPx: 1,
            dpr: 1,
        });
        expect(window.widthPx).toBe(300);
        expect(window.columns).toBe(300);
    });

    it("列数超过上限时按 2 的幂退化（只可能由视口宽引起）", () => {
        // 3840 CSS px × dpr 2 = 7680 物理像素 > 4096。
        const window = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 20_000,
            viewportWidthPx: 3840,
            dpr: 2,
        });
        expect(window.degraded).toBe(true);
        expect(window.columns).toBeLessThanOrEqual(MIDI_PREVIEW_MAX_COLUMNS);
        // 退化档仍是整数倍：2 个物理像素一列。
        expect(window.columnCssPx).toBeCloseTo(2 / 2, 12);
        expect(window.widthPx).toBeCloseTo(window.columns * window.columnCssPx, 9);
    });

    it("窗口宽度恒等于 columns × columnCssPx（反投影不会漂移）", () => {
        for (const [clipWidthPx, viewportWidthPx, dpr] of [
            [400, 800, 1],
            [4000, 500, 1.5],
            [90_000, 2560, 2],
        ] as const) {
            const window = resolvePreviewWindow({
                clipLeftPx: 0,
                clipWidthPx,
                viewportWidthPx,
                dpr,
            });
            expect(window.widthPx).toBeCloseTo(window.columns * window.columnCssPx, 9);
        }
    });
});

describe("I45 · 分桶对称", () => {
    it("任意 x 的量化误差 ≤ 半列", () => {
        const window = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 4000,
            viewportWidthPx: 640,
            dpr: 2,
        });
        const half = window.columnCssPx / 2 + 1e-9;
        for (let x = 0; x <= 640; x += 0.37) {
            const column = localPxToColumn(window, x);
            const back = columnToLocalPx(window, column);
            // 落在窗口边界上的 x 会被夹到首/末列，那时误差可以更大。
            if (column === 0 || column === window.columns - 1) continue;
            expect(Math.abs(back - x)).toBeLessThanOrEqual(half);
        }
    });

    it("偏置**对称**：x 在半列两侧时取不同的列（不是恒向下取整）", () => {
        const window = resolvePreviewWindow({
            clipLeftPx: 0,
            clipWidthPx: 4000,
            viewportWidthPx: 640,
            dpr: 1,
        });
        const first = localPxToColumn(window, 10.2);
        const second = localPxToColumn(window, 10.8);
        expect(first).toBe(10);
        expect(second).toBe(11);
        // 均值 0：一半样本落在真值左侧、一半在右侧。
        let left = 0;
        let right = 0;
        for (let x = 5.05; x < 6; x += 0.05) {
            const back = columnToLocalPx(window, localPxToColumn(window, x));
            if (back < x - 1e-9) left += 1;
            else if (back > x + 1e-9) right += 1;
        }
        expect(left).toBeGreaterThan(0);
        expect(right).toBeGreaterThan(0);
    });

    it("列号被夹进 [0, columns − 1]（越界输入不产生负下标）", () => {
        const window = resolvePreviewWindow({
            clipLeftPx: 100,
            clipWidthPx: 400,
            viewportWidthPx: 640,
            dpr: 1,
        });
        expect(localPxToColumn(window, -1e6)).toBe(0);
        expect(localPxToColumn(window, 1e6)).toBe(window.columns - 1);
        expect(localPxToColumn(window, Number.NaN)).toBe(0);
    });
});
