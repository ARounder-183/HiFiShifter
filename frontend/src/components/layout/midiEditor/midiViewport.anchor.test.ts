// @vitest-environment jsdom
/**
 * 竖向锚点：**存音高，不存像素**。
 *
 * 【为什么这条必须存在】用户报告的第 5 条是"改面板高度，钢琴窗上下漂"。
 * 实测（浏览器，dpr=1.5）：面板 90→130px 时 scrollTop 720→760、上缘音高 68→64.667。
 * 唯一能解释的是浏览器滚动锚定 + 内核用旧 scrollTop 夹取。修法有两条：
 * 1. 内核存 `topPitch` 作为竖向真值，尺寸变化按它重算 scrollTop；
 * 2. 滚动容器加 `overflow-anchor: none`，从源头关掉那次改写。
 * 这里是第 1 条的形式化：**上缘音高在任意高度变化下不变**。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportController";
import {
    pitchTopAt,
    planZoom,
    scrollTopForTopPitch,
    topPitchOf,
    type MidiViewport,
} from "./midiViewport";

function fakeScroller(width = 800, height = 400) {
    const element = document.createElement("div");
    Object.defineProperties(element, {
        clientWidth: { get: () => width },
        clientHeight: { get: () => height },
    });
    return element;
}

function makeKernel(width: number, height: number) {
    const kernel = createMidiViewportKernel({ lengthSec: 60 });
    kernel.attach({ scroller: fakeScroller(width, height), spacer: document.createElement("div") });
    kernel.setSize(width, height);
    return kernel;
}

describe("topPitchOf / scrollTopForTopPitch", () => {
    it("are inverse on the scrollable range", () => {
        for (const rowHeightPx of [6, 12, 37]) {
            // 只取"在 400px 视口里真的能滚到"的上缘音高 —— 贴到底部时夹取是物理必然，
            // 那里本来就不该期望互逆（见下一个用例）。
            for (const topPitch of [128, 96.5, 68]) {
                const scrollTopPx = scrollTopForTopPitch(topPitch, rowHeightPx, 400);
                expect(topPitchOf({ scrollTopPx, rowHeightPx })).toBeCloseTo(topPitch, 9);
            }
        }
        // 低音区同样互逆（行高足够大时）。
        const deep = scrollTopForTopPitch(12.25, 37, 400);
        expect(topPitchOf({ scrollTopPx: deep, rowHeightPx: 37 })).toBeCloseTo(12.25, 9);
    });

    it("clamps only where physics demands it", () => {
        // 顶部：128 音高 ⇒ scrollTop 0。
        expect(scrollTopForTopPitch(128, 12, 400)).toBe(0);
        // 底部：内容比视口矮时没有可滚动量。
        expect(scrollTopForTopPitch(0, 12, 128 * 12 + 10)).toBe(0);
        // 正常区间内不做任何夹取。
        expect(scrollTopForTopPitch(68, 12, 400)).toBeCloseTo((128 - 68) * 12, 9);
    });

    it("guards non-finite input", () => {
        expect(topPitchOf({ scrollTopPx: Number.NaN, rowHeightPx: 12 })).toBe(128);
        expect(scrollTopForTopPitch(Number.NaN, 12, 400)).toBe(0);
        expect(Number.isFinite(scrollTopForTopPitch(68, Number.NaN, 400))).toBe(true);
    });
});

describe("kernel keeps the top pitch across viewport height changes", () => {
    it("keeps the top pitch when the panel grows or shrinks", () => {
        const kernel = makeKernel(800, 90);
        kernel.commit({ scrollLeftPx: 0, scrollTopPx: 720, reason: "scroll" });
        const before = pitchTopAt(kernel.read());
        expect(before).toBeCloseTo(68, 9);

        for (const height of [130, 700, 400, 90]) {
            kernel.setSize(800, height);
            // 上缘音高必须一个像素都不动（高度只决定"多看见几行"）。
            expect(pitchTopAt(kernel.read())).toBeCloseTo(before, 9);
            expect(kernel.read().scrollTopPx).toBeCloseTo(720, 9);
        }
    });

    it("keeps the top pitch when the lane is expanded or collapsed", () => {
        // lane 只是把卷帘视口改矮，与面板变高的语义完全相同。
        const kernel = makeKernel(800, 400);
        kernel.commit({ scrollLeftPx: 0, scrollTopPx: 500, reason: "scroll" });
        const before = pitchTopAt(kernel.read());
        kernel.setSize(800, 400 - 96);
        expect(pitchTopAt(kernel.read())).toBeCloseTo(before, 9);
    });

    it("still clamps at the very bottom instead of showing empty space", () => {
        const kernel = makeKernel(800, 400);
        const max = 128 * kernel.read().rowHeightPx - 400;
        kernel.commit({ scrollLeftPx: 0, scrollTopPx: max, reason: "scroll" });
        kernel.setSize(800, 700);
        const frame = kernel.read();
        expect(frame.scrollTopPx).toBeLessThanOrEqual(128 * frame.rowHeightPx - 700 + 1e-6);
        expect(frame.scrollTopPx).toBeGreaterThanOrEqual(0);
    });
});

describe("水平缩放锚点：指针 / 播放头（与时间轴同一套）", () => {
    /*
     * 用户报障第 3 条的另一半：工具条上的「基于播放光标缩放」在 MIDI 面板里**没有任何
     * 效果**。根因是 `planZoom` 的锚点恒为指针 —— 它自己写了一份缩放算术，而时间轴与
     * 参数编辑器用的是 `resolveHorizontalWheelZoom`。
     */
    const view: MidiViewport = {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 4096,
        contentWidthPx: 4096,
        paddedContentWidthPx: 4896,
        rowHeightPx: 12,
        viewportWidthPx: 800,
        viewportHeightPx: 400,
    };

    it("默认锚在指针下的内容秒", () => {
        const plan = planZoom({ view, lengthSec: 64 }, 2, 300);
        expect(plan).not.toBeNull();
        expect(plan!.pxPerSec).toBe(128);
        // 指针下那一秒 = 300 / 64 = 4.6875；缩放后它必须仍然停在 x = 300。
        expect(plan!.scrollLeftPx).toBeCloseTo(4.6875 * 128 - 300, 6);
    });

    it("打开「基于播放光标缩放」后，播放头在画面内就锚在播放头", () => {
        const plan = planZoom({ view, lengthSec: 64 }, 2, 300, {
            playheadZoomEnabled: true,
            // 5 秒在 x = 320 处（画面内）。
            playheadSourceSec: 5,
        });
        expect(plan!.scrollLeftPx).toBeCloseTo(5 * 128 - 320, 6);
    });

    it("播放头在画面外时被校正到画面正中", () => {
        const plan = planZoom({ view, lengthSec: 64 }, 2, 300, {
            playheadZoomEnabled: true,
            // 20 秒在 x = 1280 处（画面外）。
            playheadSourceSec: 20,
        });
        expect(plan!.scrollLeftPx).toBeCloseTo(20 * 128 - 400, 6);
    });

    it("播放头不在片段内时退化为指针锚点（不钳到片段末端）", () => {
        const plan = planZoom({ view, lengthSec: 64 }, 2, 300, {
            playheadZoomEnabled: true,
            playheadSourceSec: null,
        });
        expect(plan!.scrollLeftPx).toBeCloseTo(4.6875 * 128 - 300, 6);
    });

    it("开关关闭时与不传选项完全一致", () => {
        const withOptions = planZoom({ view, lengthSec: 64 }, 2, 300, {
            playheadZoomEnabled: false,
            playheadSourceSec: 5,
        });
        const without = planZoom({ view, lengthSec: 64 }, 2, 300);
        expect(withOptions).toEqual(without);
    });
});
