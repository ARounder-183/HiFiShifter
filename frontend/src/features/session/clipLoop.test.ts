/**
 * 片段循环开关的**唯一写路径**（I307）。
 *
 * 【为什么这条算术值得单独测】关掉循环的那一瞬间要把 `sourceEndSec` 按派生窗口归一
 * （= 起点 + 长度 × 速率）。写错的表现不是崩溃：静音区冻结、音频错位，而"打开再
 * 关掉"看起来一切正常 —— 只有真正播放时才听得出来。
 */
import { describe, expect, it, vi } from "vitest";

import { planClipLoopUpdates, toggleClipLoop } from "./clipLoop";
import type { ClipInfo } from "./sessionTypes";

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Clip",
        startSec: 10,
        lengthSec: 8,
        sourceStartSec: 2,
        sourceEndSec: 30,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        ...overrides,
    } as ClipInfo;
}

describe("planClipLoopUpdates", () => {
    it("打开循环：只改布尔，不动 sourceEndSec（关掉时还要用它）", () => {
        expect(planClipLoopUpdates([clip()], ["clip-1"], true)).toEqual([
            { clipId: "clip-1", loopEnabled: true },
        ]);
    });

    it("关闭循环：按派生窗口归一 sourceEndSec（起点 + 长度 × 速率）", () => {
        const updates = planClipLoopUpdates([clip({ playbackRate: 2 })], ["clip-1"], false);
        expect(updates).toEqual([
            { clipId: "clip-1", loopEnabled: false, sourceEndSec: 2 + 8 * 2 },
        ]);
    });

    it("倒放的片段不归一（它的窗口由倒放自己的规则决定）", () => {
        expect(planClipLoopUpdates([clip({ reversed: true })], ["clip-1"], false)).toEqual([
            { clipId: "clip-1", loopEnabled: false },
        ]);
    });

    it("速率缺失 / 非正数时按 1 处理（坏值有一个确定答案）", () => {
        expect(
            planClipLoopUpdates([clip({ playbackRate: 0 })], ["clip-1"], false)[0]!.sourceEndSec,
        ).toBe(2 + 8);
        expect(
            planClipLoopUpdates([clip({ playbackRate: Number.NaN })], ["clip-1"], false)[0]!
                .sourceEndSec,
        ).toBe(2 + 8);
    });

    it("找不到的片段照样给一条更新（宿主会拒绝，前端不猜）", () => {
        expect(planClipLoopUpdates([], ["clip-x"], true)).toEqual([
            { clipId: "clip-x", loopEnabled: true },
        ]);
    });
});

describe("toggleClipLoop", () => {
    it("一次 bulk 写 + 一个撤销步（不是 N 次 IPC / N 个撤销步）", () => {
        const dispatch = vi.fn();
        toggleClipLoop({ clips: [clip()], ids: ["clip-1"], loopEnabled: false, dispatch });
        expect(dispatch).toHaveBeenCalledTimes(1);
        /*
         * 一次 **bulk thunk**（不是普通 action）：批量通道是"一次 IPC + 一个撤销步"
         * 的实现，`checkpoint: true` 就在它的载荷里（见 `timelineThunks`）。
         */
        expect(typeof dispatch.mock.calls[0]![0]).toBe("function");
    });

    it("没有片段时什么都不发", () => {
        const dispatch = vi.fn();
        toggleClipLoop({ clips: [clip()], ids: [], loopEnabled: true, dispatch });
        expect(dispatch).not.toHaveBeenCalled();
    });
});
