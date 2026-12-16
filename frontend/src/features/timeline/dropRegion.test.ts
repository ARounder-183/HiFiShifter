/**
 * 拖放判据：**一次拖放只有一个接收者，且由位置决定**（I26）。
 *
 * 【为什么这组测试值得写满】旧实现的四份判据各自"看起来都对"，而缺陷只出现在
 * 重叠与边缘：轨道头没有任何接收者、参数编辑器与时间轴同时收到同一个 Tauri 事件。
 * 这两类缺陷在 DOM 里几乎测不出来（要真的拖一次），但判据本身是纯函数。
 */
import { describe, expect, it } from "vitest";

import {
    dropRectContains,
    resolveDropRegion,
    resolveDropTarget,
    type DropRect,
} from "./dropRegion";

const VIEW: DropRect = { left: 200, right: 900, top: 100, bottom: 600 };
const HEADER: DropRect = { left: 0, right: 200, top: 100, bottom: 600 };
const PARAM: DropRect = { left: 200, right: 900, top: 600, bottom: 900 };

const region = (
    x: number,
    y: number,
    overrides: Partial<Parameters<typeof resolveDropRegion>[0]> = {},
) =>
    resolveDropRegion({
        point: { x, y },
        timelineView: VIEW,
        timelineHeader: HEADER,
        paramEditor: PARAM,
        ...overrides,
    });

describe("resolveDropRegion", () => {
    it("三个区域各命中一次", () => {
        expect(region(500, 300)).toBe("timelineView");
        expect(region(100, 300)).toBe("timelineHeader");
        expect(region(500, 700)).toBe("paramEditor");
    });

    it("边界算命中（像素是离散的，半开区间会漏掉最后一列）", () => {
        expect(dropRectContains(VIEW, 200, 300)).toBe(true);
        expect(dropRectContains(VIEW, 900, 600)).toBe(true);
        // 再往外 1px 就不是了。
        expect(dropRectContains(VIEW, 199, 300)).toBe(false);
        expect(dropRectContains(VIEW, 901, 300)).toBe(false);
    });

    it("都不在时返回 null（不是我的）", () => {
        expect(region(-10, 300)).toBeNull();
        expect(region(500, 950)).toBeNull();
    });

    it("重叠时更专一者优先：参数编辑器 > 视口 > 轨道头", () => {
        // 参数编辑器盖住视口下半部分。
        const overlap = { ...PARAM, top: 500 };
        expect(region(500, 550, { paramEditor: overlap })).toBe("paramEditor");
        // 视口盖住轨道头右缘。
        const wideView = { ...VIEW, left: 100 };
        expect(region(150, 300, { timelineView: wideView })).toBe("timelineView");
    });

    it("矩形缺失时跳过它（面板没挂载不是错误）", () => {
        expect(region(500, 300, { timelineView: null })).toBeNull();
        expect(region(100, 300, { timelineHeader: null })).toBeNull();
        expect(region(500, 700, { paramEditor: null })).toBeNull();
    });

    it("非有限坐标不命中任何区域（布局还没算出来的那一帧）", () => {
        expect(region(Number.NaN, 300)).toBeNull();
        expect(region(500, Number.POSITIVE_INFINITY)).toBeNull();
    });
});

describe("resolveDropTarget", () => {
    const target = (args: Partial<Parameters<typeof resolveDropTarget>[0]> = {}) =>
        resolveDropTarget({
            region: "timelineView",
            clientX: 400,
            clientY: 300,
            viewRect: VIEW,
            scrollLeftPx: 0,
            pxPerSec: 100,
            playheadSec: 7,
            trackIdAt: () => "track-a",
            snap: (sec) => sec,
            ...args,
        });

    it("视口内：x 换算成秒（含滚动量）", () => {
        // (400 - 200 + 0) / 100 = 2 秒
        expect(target()).toEqual({ trackId: "track-a", startSec: 2 });
        // 滚动 300px 之后同一个指针位置对应 5 秒。
        expect(target({ scrollLeftPx: 300 })).toEqual({ trackId: "track-a", startSec: 5 });
    });

    it("轨道头：落点是播放头（它没有时间轴，任何 x 都不可解释）", () => {
        expect(target({ region: "timelineHeader", clientX: 100 })).toEqual({
            trackId: "track-a",
            startSec: 7,
        });
        // x 完全不影响结果：同一个播放头永远得到同一个起点。
        expect(target({ region: "timelineHeader", clientX: 190 })).toEqual({
            trackId: "track-a",
            startSec: 7,
        });
    });

    it("不是我的区域返回 null（参数编辑器 / 空白处各有自己的链路）", () => {
        expect(target({ region: "paramEditor" })).toBeNull();
        expect(target({ region: null })).toBeNull();
    });

    it("吸附对两个区域都生效（同一条网格）", () => {
        const snap = (sec: number) => Math.round(sec);
        expect(target({ snap, clientX: 260 })?.startSec).toBe(1);
        expect(target({ region: "timelineHeader", snap, playheadSec: 7.4 })?.startSec).toBe(7);
    });

    it("负坐标夹到 0 秒；缩放为 0 时退回 0 秒（NaN 会一路渗到后端）", () => {
        expect(target({ clientX: 0 })?.startSec).toBe(0);
        expect(target({ pxPerSec: 0 })?.startSec).toBe(0);
        expect(target({ pxPerSec: Number.NaN })?.startSec).toBe(0);
    });

    it("轨道解析返回 null 时保留 null（= 新建轨道）", () => {
        expect(target({ trackIdAt: () => null })).toEqual({ trackId: null, startSec: 2 });
    });
});
