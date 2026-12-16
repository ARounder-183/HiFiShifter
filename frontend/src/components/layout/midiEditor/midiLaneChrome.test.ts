/**
 * 控制器行的**网格与参考线**（G-L4 / S-03）—— 值刻度不在这里。
 *
 * 【为什么值刻度那一组搬走了】它现在画在行带左侧的**值轴列**里（见 `laneAxis.ts`
 * 与 `laneAxis.test.ts`）。那份几何的对象是"轴列高度"，不是"画布宽 + 右缘内缩"，
 * 因此测试的断言对象也跟着换了 —— 留在原处只会钉住一套已经不存在的接口。
 *
 * 【为什么手柄那组测试不存在】它当年钉的是"手柄恒在 lane **内**"—— 那条不变量
 * 本身已经被推翻：手柄现在**居中在行带的顶边**上（上下各 3px），因为分隔线是两行
 * 共有的，抓的是那条线。替代它的是门禁 `G-LANE-GRIP-FULL-WIDTH`。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { MIDI_LANE_GRID_ALPHA, drawLaneGrid } from "./midiLaneGeometry";

/** 记录型 2D 上下文（只要本文件用到的那几个方法）。 */
function recorder() {
    const rects: { x: number; y: number; w: number; h: number; alpha: number }[] = [];
    let alpha = 1;
    const ctx = {
        get globalAlpha() {
            return alpha;
        },
        set globalAlpha(next: number) {
            alpha = next;
        },
        fillStyle: "",
        save() {},
        restore() {},
        fillRect(x: number, y: number, w: number, h: number) {
            rects.push({ x, y, w, h, alpha });
        },
    } as unknown as CanvasRenderingContext2D;
    return { ctx, rects };
}

describe("drawLaneGrid", () => {
    it("与卷帘同一份刻度：只画视口内的线，宽度按物理像素落笔", () => {
        const { ctx, rects } = recorder();
        drawLaneGrid(ctx, {
            ticks: [
                { contentPx: 0, isStrongGridLine: false } as never,
                { contentPx: 100, isStrongGridLine: true } as never,
                { contentPx: 10_000, isStrongGridLine: false } as never,
            ],
            scrollLeftPx: 0,
            widthPx: 400,
            heightPx: 96,
            dpr: 1,
            color: "#fff",
        });
        // 第三条在视口外：不画。
        expect(rects).toHaveLength(2);
        expect(rects.every((rect) => rect.alpha === MIDI_LANE_GRID_ALPHA)).toBe(true);
        // 发丝线 1 物理像素、小节线 2 物理像素（dpr = 1 时就是 1 / 2 CSS px）。
        expect(rects[0]!.w).toBeCloseTo(1, 9);
        expect(rects[1]!.w).toBeCloseTo(2, 9);
        expect(rects[0]!.h).toBe(96);
    });

    it("dpr = 1.5：线宽是 1 个物理像素（不是 1 个 CSS 像素）", () => {
        const { ctx, rects } = recorder();
        drawLaneGrid(ctx, {
            ticks: [{ contentPx: 10, isStrongGridLine: false } as never],
            scrollLeftPx: 0,
            widthPx: 400,
            heightPx: 96,
            dpr: 1.5,
            color: "#fff",
        });
        expect(rects[0]!.w).toBeCloseTo(1 / 1.5, 9);
    });
});

describe("lane 参考线", () => {
    /*
     * 【为什么单独钉】Math.round(y) + 0.5 是"CSS 像素半格"的写法：dpr = 1.5 时它
     * 落在 1.5 个物理像素上，线宽被抗锯齿摊成两行灰 —— 与网格竖线（严格 1 物理像素）
     * 粗细不一致。两条 lane 与值轴都必须走 horizontalHairlineGeometry。
     */
    it("绘图区与值轴都走设备像素横线（不再有 CSS 半格）", () => {
        for (const file of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx", "laneAxis.ts"]) {
            const source = readFileSync(
                join("src", "components", "layout", "midiEditor", file),
                "utf8",
            );
            // 半格写法只有一种：把 y 取整到 CSS 像素再加 0.5。注释里提到它是允许的，
            // 因此只看**代码行**（去掉块注释与行注释）。
            const code = source
                .split("\n")
                .filter((line) => !/^\s*(\*|\/\/|\/\*)/.test(line))
                .join("\n");
            expect(code, file + " 仍在用 CSS 半格画横线").not.toMatch(
                /Math\.round\([^)]*\)\s*\+\s*0\.5/,
            );
            expect(source, file + " 必须用共享的设备像素横线").toContain(
                "horizontalHairlineGeometry",
            );
        }
    });
});
