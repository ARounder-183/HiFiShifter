/**
 * 控制器行手柄几何（G-L1）。
 *
 * 【为什么值得单测】旧手柄是"lane 上边缘之外 5px"的一个盒子：它在截图上看起来
 * 只是"离得有点远"，但在交互上意味着用户抓到的那条线**不是**他以为的那条。
 * 这里把"手柄恒在 lane 内"写成属性测试，任何一次布局改动都不可能悄悄退回去。
 *
 * 【折叠态为什么没有了】折叠后不该再留一条可拖的隐形带 —— 用户看不见 lane，
 * 却在卷帘底部摸到一条会改变布局的控件。重新打开走工具条按钮 / 设置开关 / 菜单。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { MIDI_LANE_GRIP_PX, laneGripRect } from "./midiLaneChrome";

describe("laneGripRect", () => {
    it("永远不越出 lane（属性测试）", () => {
        for (let topPx = 0; topPx <= 800; topPx += 37) {
            for (let heightPx = 0; heightPx <= 400; heightPx += 13) {
                const rect = laneGripRect({ topPx, heightPx });
                expect(rect.topPx).toBeGreaterThanOrEqual(topPx);
                expect(rect.topPx + rect.heightPx).toBeLessThanOrEqual(topPx + heightPx + 1e-9);
            }
        }
    });

    it("正常高度下就是那条 6px 的带", () => {
        expect(laneGripRect({ topPx: 400, heightPx: 96 })).toEqual({
            topPx: 400,
            heightPx: MIDI_LANE_GRIP_PX,
        });
    });

    it("lane 比手柄还矮时按 lane 的高度收缩", () => {
        expect(laneGripRect({ topPx: 0, heightPx: 3 }).heightPx).toBe(3);
        expect(laneGripRect({ topPx: 0, heightPx: 0 }).heightPx).toBe(0);
    });
});

describe("lane 参考线", () => {
    /*
     * 【为什么单独钉】`Math.round(y) + 0.5` 是"CSS 像素半格"的写法：dpr=1.5 时它
     * 落在 1.5 个物理像素上，线宽被抗锯齿摊成两行灰 —— 与网格竖线（严格 1 物理像素）
     * 粗细不一致。两条 lane 都必须走 horizontalHairlineGeometry。
     */
    it("两条 lane 都走设备像素横线（不再有 Math.round(y) + 0.5）", () => {
        for (const file of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx"]) {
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
