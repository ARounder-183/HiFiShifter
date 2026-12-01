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
