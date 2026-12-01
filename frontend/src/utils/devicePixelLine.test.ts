import { expect, test } from "vitest";

import {
    deviceColumnLeftPx,
    horizontalHairlineGeometry,
    snapToDevicePx,
    verticalHairlineGeometry,
    wholeDevicePxLength,
} from "./devicePixelLine.ts";

test("snapToDevicePx pins positions onto device-pixel boundaries", () => {
    // dpr=1：回到整数像素。
    expect(snapToDevicePx(100.4, 1)).toBe(100);
    expect(snapToDevicePx(100.6, 1)).toBe(101);
    // dpr=1.25（Windows 125%）：设备像素边界落在 0.8 的倍数上。
    expect(snapToDevicePx(100.4, 1.25)).toBe(100.8); // 125.5 → round → 126 → 100.8
    expect(snapToDevicePx(100.0, 1.25)).toBe(100); // 已对齐则原样返回
    // dpr=1.5（150%）：边界落在 2/3 的倍数上。
    expect(snapToDevicePx(10.2, 1.5)).toBe(10); // 15.3 → 15 → 10
    expect(snapToDevicePx(10.5, 1.5)).toBe(10 + 2 / 3); // 15.75 → 16 → 10.666…
    // 负数（光标滚出视口左侧）同样吸附。
    expect(snapToDevicePx(-12.3, 1)).toBe(-12);
});

test("snapToDevicePx output always lands on a device-pixel boundary", () => {
    for (const dpr of [1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3]) {
        for (let x = -50; x <= 50; x += 0.37) {
            const snapped = snapToDevicePx(x, dpr);
            expect(Math.abs(snapped * dpr - Math.round(snapped * dpr))).toBeLessThan(1e-9);
        }
    }
});

test("snapToDevicePx guards non-finite input and bad dpr", () => {
    expect(snapToDevicePx(Number.NaN, 1.25)).toBe(0);
    expect(snapToDevicePx(Number.POSITIVE_INFINITY, 1.25)).toBe(0);
    expect(snapToDevicePx(10, Number.NaN)).toBe(10);
    expect(snapToDevicePx(10, 0)).toBe(10);
    expect(snapToDevicePx(10, -1)).toBe(10);
});

test("wholeDevicePxLength keeps the nearest whole physical-pixel width", () => {
    expect(wholeDevicePxLength(1, 1)).toBe(1); // 100%：与旧 w-px 一致
    expect(wholeDevicePxLength(1, 1.25)).toBe(0.8); // 1 物理像素
    expect(wholeDevicePxLength(1, 1.5)).toBe(4 / 3); // 2 物理像素（round(1.5)=2）
    expect(wholeDevicePxLength(1, 2)).toBe(1); // 200%：2 物理像素 = 1 CSS px
    expect(wholeDevicePxLength(2, 2)).toBe(2); // 4 物理像素
});

test("wholeDevicePxLength never collapses to zero", () => {
    expect(wholeDevicePxLength(1, 10)).toBe(1); // 10 物理像素 = 1 CSS px（宽度不变小）
    expect(wholeDevicePxLength(0, 2)).toBe(1); // 非法长度回退 1 CSS px 意图
    expect(wholeDevicePxLength(Number.NaN, 2)).toBe(1);
    expect(wholeDevicePxLength(1, Number.NaN)).toBe(1);
    expect(wholeDevicePxLength(1, 0)).toBe(1);
});

test("snapped position + whole-physical width exactly covers whole device columns", () => {
    // 修复的正确性组合不变量：left 与 left+width 都在设备像素边界上。
    for (const dpr of [1, 1.25, 1.5, 2]) {
        const width = wholeDevicePxLength(1, dpr);
        for (let x = 0; x <= 100; x += 0.43) {
            const left = snapToDevicePx(x, dpr);
            const right = left + width;
            expect(Math.abs(right * dpr - Math.round(right * dpr))).toBeLessThan(1e-9);
        }
    }
});

/**
 * 标尺竖线"粗细不一"的回归（系统缩放率 > 1 时最明显）。
 *
 * 曾经标尺的竖线用 `width: 1px` + 小数位置绘制：1px CSS 在 dpr=1.25 下等于 1.25
 * 个物理像素，且位置的小数部分使覆盖度逐条变化 —— 同一排线有的 1 个物理像素、有的
 * 2 个，肉眼就是"粗细不一"。
 *
 * 【契约】第二个参数是**物理像素**。此前实现把它乘了一次 dpr，于是 `(x, 1, dpr)`
 * 在 150% 缩放下画出 2 物理像素、`(x, 2, dpr)` 画出 3 物理像素 —— 标尺永远比网格
 * 粗一档，两层看起来像两套线。这里钉死"传入几就是几"。
 */
test("verticalHairlineGeometry covers exactly the requested physical columns", () => {
    for (const dpr of [1, 1.25, 1.5, 1.75, 2, 2.5, 3]) {
        for (const x of [0, 0.3, 12.5, 123.456, 1000.02, -17.7]) {
            for (const physical of [1, 2, 3]) {
                const { left, width } = verticalHairlineGeometry(x, physical, dpr);
                const deviceSpan = Math.round((left + width) * dpr) - Math.round(left * dpr);
                expect({ dpr, x, physical, deviceSpan }).toEqual({
                    dpr,
                    x,
                    physical,
                    deviceSpan: physical,
                });
            }
        }
    }
});

test("verticalHairlineGeometry edges land on device-pixel boundaries", () => {
    for (const dpr of [1, 1.25, 1.5, 1.75, 2, 2.5, 3]) {
        for (const x of [0, 0.3, 12.5, 123.456, 1000.02, -17.7]) {
            const { left, width } = verticalHairlineGeometry(x, 1, dpr);
            expect(Math.abs(left * dpr - Math.round(left * dpr))).toBeLessThan(1e-9);
            expect(Math.abs((left + width) * dpr - Math.round((left + width) * dpr))).toBeLessThan(
                1e-9,
            );
        }
    }
});

test("verticalHairlineGeometry keeps the line centred within half a device pixel", () => {
    for (const dpr of [1, 1.25, 1.5, 1.75, 2, 2.5, 3]) {
        for (const x of [0, 0.3, 12.5, 123.456, 1000.02, -17.7]) {
            const { left, width } = verticalHairlineGeometry(x, 1, dpr);
            expect(Math.abs(left + width / 2 - x)).toBeLessThanOrEqual(0.5 / dpr + 1e-9);
        }
    }
});

test("verticalHairlineGeometry guards bad dpr", () => {
    for (const bad of [Number.NaN, 0, -2, Number.POSITIVE_INFINITY]) {
        const { left, width } = verticalHairlineGeometry(5, 1, bad);
        expect(Number.isFinite(left)).toBe(true);
        expect(width).toBe(1);
    }
});

/**
 * 设备列相位：标尺竖线的左缘必须与网格弱线的设备列**完全相同**。
 *
 * 网格用 `deviceSnapHalf`（中心落在半格、覆盖 `floor(x·dpr)` 列），标尺用
 * `deviceColumnLeftPx`（左缘落在列边界）。两者在任意 dpr / 任意小数位置下必须
 * 指向同一列 —— 这就是"标尺与网格逐物理像素重合"的形式化表述。
 */
test("ruler hairline and grid hairline cover the same device column", () => {
    const gridSnapHalf = (cssX: number, dpr: number) => (Math.floor(cssX * dpr) + 0.5) / dpr;
    for (const dpr of [1, 1.25, 1.5, 1.75, 2, 2.5, 3]) {
        for (let x = -40; x <= 1400; x += 0.37) {
            const gridCenter = gridSnapHalf(x, dpr);
            const rulerLeft = deviceColumnLeftPx(x, dpr, 1);
            // 网格线的中心在列中间，标尺线的左缘在列边界 ⇒ 相差恰好半列。
            expect(Math.abs(gridCenter - rulerLeft - 0.5 / dpr)).toBeLessThan(1e-9);
        }
    }
});

test("deviceColumnLeftPx is the left edge of the column containing x", () => {
    for (const dpr of [1, 1.5, 2]) {
        for (const physical of [1, 2, 4]) {
            const left = deviceColumnLeftPx(37.4, dpr, physical);
            // 左缘落在设备边界上，且线体覆盖整数列。
            expect(Math.abs(left * dpr - Math.round(left * dpr))).toBeLessThan(1e-9);
            expect(Math.round((left + physical / dpr) * dpr) - Math.round(left * dpr)).toBe(
                physical,
            );
        }
    }
});

test("horizontalHairlineGeometry mirrors the vertical contract", () => {
    for (const dpr of [1, 1.25, 1.5, 2, 3]) {
        for (const physical of [1, 2]) {
            const { top, height } = horizontalHairlineGeometry(42.37, physical, dpr);
            expect(Math.abs(top * dpr - Math.round(top * dpr))).toBeLessThan(1e-9);
            expect(Math.round(height * dpr)).toBe(physical);
            expect(Math.abs(top + height / 2 - 42.37)).toBeLessThanOrEqual(0.5 / dpr + 1e-9);
        }
    }
});
