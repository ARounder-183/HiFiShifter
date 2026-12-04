/**
 * 空轨双击建片段的位置判定（M-03）。
 *
 * 四条用例对应四种会建错位置/不该建的形态：小节对齐、已有内容拒绝、
 * 其它轨道的片段不算占用、指针在负时间时钳到 0。
 */
import { describe, expect, it } from "vitest";

import { planEmptyLaneMidiClip } from "./emptyLaneClip";

function clip(trackId: string, startSec: number, lengthSec: number) {
    return { trackId, startSec, lengthSec };
}

describe("planEmptyLaneMidiClip", () => {
    it("落点对齐到指针所在小节的起点", () => {
        const plan = planEmptyLaneMidiClip({
            trackId: "t",
            timeSec: 5.3,
            barSec: 2,
            clips: [],
        });
        expect(plan).toEqual({ startSec: 4, lengthSec: 2 });
    });

    it("同一小节里已有片段：不建（返回 null）", () => {
        const plan = planEmptyLaneMidiClip({
            trackId: "t",
            timeSec: 5.3,
            barSec: 2,
            clips: [clip("t", 4.5, 0.2)],
        });
        expect(plan).toBeNull();
    });

    it("别的轨道上的片段不算占用", () => {
        const plan = planEmptyLaneMidiClip({
            trackId: "t",
            timeSec: 1,
            barSec: 2,
            clips: [clip("other", 0, 2)],
        });
        expect(plan).toEqual({ startSec: 0, lengthSec: 2 });
    });

    it("指针在负时间：钳到 0", () => {
        const plan = planEmptyLaneMidiClip({
            trackId: "t",
            timeSec: -3,
            barSec: 2,
            clips: [],
        });
        expect(plan).toEqual({ startSec: 0, lengthSec: 2 });
    });

    it("小节长度非法：退回 2 秒（不产生 NaN 起点）", () => {
        const plan = planEmptyLaneMidiClip({
            trackId: "t",
            timeSec: 3,
            barSec: Number.NaN,
            clips: [],
        });
        expect(plan).toEqual({ startSec: 2, lengthSec: 2 });
    });
});
