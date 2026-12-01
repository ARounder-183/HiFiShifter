/**
 * 控制器行手柄几何（G-L1）与折叠态（G-L3 的纯函数部分）。
 *
 * 【为什么值得单测】旧手柄是"lane 上边缘之外 5px"的一个盒子：它在截图上看起来
 * 只是"离得有点远"，但在交互上意味着用户抓到的那条线**不是**他以为的那条。
 * 这里把"手柄恒在 lane 内"写成属性测试，任何一次布局改动都不可能悄悄退回去。
 */
import { describe, expect, it } from "vitest";

import { MIDI_LANE_GRIP_PX, collapsedGripRect, laneGripRect } from "./midiLaneChrome";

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

describe("collapsedGripRect", () => {
    it("贴在卷帘底边内侧", () => {
        const rect = collapsedGripRect({ bottomPx: 500 });
        expect(rect.heightPx).toBe(MIDI_LANE_GRIP_PX);
        expect(rect.topPx).toBe(500 - MIDI_LANE_GRIP_PX);
        expect(rect.topPx + rect.heightPx).toBe(500);
    });

    it("卷帘比手柄还矮时不落到负坐标", () => {
        expect(collapsedGripRect({ bottomPx: 2 }).topPx).toBe(0);
    });
});
