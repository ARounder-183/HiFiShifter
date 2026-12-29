/**
 * 标尺拖拽的水平边缘自动滚屏装配（./rulerDragAutoScroll）行为自检。
 *
 * 【守护什么】三条标尺共用这套装配，规则必须与内核 seek 手势一致：
 * 1. 未超过拖拽阈值不滚（单纯左键点击即使落在边缘带内也不得把视口滚走）；
 * 2. 越过阈值后指针停在边缘就按帧持续滚，滚动后回调 `onScrolled`（重放落点）；
 * 3. 只有水平轴 —— 指针在竖直方向移动不影响判定；
 * 4. stop() 后不再滚。
 *
 * 【与其他模块的关系】不依赖 DOM / React；驱动与轴直接复用已单测的
 * `pianoRoll/kernel/edgeScrollDriver` 与 `edgeScrollAxis`。
 */
import { describe, expect, it, vi } from "vitest";

import {
    createRulerDragAutoScroll,
    RULER_DRAG_AUTO_SCROLL_THRESHOLD_PX,
} from "./rulerDragAutoScroll";

const FRAME_MS = 1000 / 60;
/** 视口：left=0、right=800（边缘带 32px ⇒ 768 起算带内）。 */
const NEAR_RIGHT = 790;

function createHarness() {
    let clockMs = 0;
    let nextHandle = 1;
    const pending = new Map<number, () => void>();
    let scrollLeft = 0;
    const onScrolled = vi.fn();
    const autoScroll = createRulerDragAutoScroll({
        getBounds: () => ({ left: 0, right: 800 }),
        getScrollLeft: () => scrollLeft,
        setScrollLeft: (next) => {
            scrollLeft = next;
        },
        getMaxScrollLeft: () => 100000,
        maxSpeedPxPerSec: 720,
        onScrolled,
        now: () => clockMs,
        requestFrame: (callback) => {
            const handle = nextHandle++;
            pending.set(handle, callback);
            return handle;
        },
        cancelFrame: (handle) => {
            pending.delete(handle);
        },
    });
    return {
        autoScroll,
        onScrolled,
        scrollLeft: () => scrollLeft,
        flushFrame(deltaMs = FRAME_MS) {
            clockMs += deltaMs;
            const callbacks = [...pending.values()];
            pending.clear();
            for (const callback of callbacks) callback();
        },
        pendingFrames: () => pending.size,
    };
}

describe("createRulerDragAutoScroll", () => {
    it("低于拖拽阈值不启动滚动（单纯点击不得滚走视口）", () => {
        const h = createHarness();
        h.autoScroll.down(NEAR_RIGHT, 10);
        h.autoScroll.move(NEAR_RIGHT + RULER_DRAG_AUTO_SCROLL_THRESHOLD_PX - 1, 10);
        expect(h.pendingFrames()).toBe(0);
        h.autoScroll.stop();
        expect(h.scrollLeft()).toBe(0);
    });

    it("越过阈值后在边缘按帧滚动，并回调同一指针位置重放", () => {
        const h = createHarness();
        h.autoScroll.down(400, 10);
        h.autoScroll.move(NEAR_RIGHT, 10);
        expect(h.pendingFrames()).toBe(1);
        // 复位帧：frameMs=0，位移 0 但继续排帧。
        h.flushFrame();
        expect(h.scrollLeft()).toBe(0);
        h.flushFrame();
        expect(h.scrollLeft()).toBeGreaterThan(0);
        expect(h.onScrolled).toHaveBeenCalledWith(NEAR_RIGHT);
        h.autoScroll.stop();
    });

    it("只有水平轴：指针纵向移动不影响带内判定", () => {
        const h = createHarness();
        h.autoScroll.down(NEAR_RIGHT, 0);
        h.autoScroll.move(NEAR_RIGHT + 5, 5000);
        expect(h.pendingFrames()).toBe(1);
        h.flushFrame();
        h.flushFrame();
        expect(h.scrollLeft()).toBeGreaterThan(0);
        h.autoScroll.stop();
    });

    it("指针离开边缘带即取消挂起的帧，不再滚动", () => {
        const h = createHarness();
        h.autoScroll.down(400, 10);
        h.autoScroll.move(NEAR_RIGHT, 10);
        expect(h.pendingFrames()).toBe(1);
        h.autoScroll.move(400, 10);
        expect(h.pendingFrames()).toBe(0);
        h.flushFrame();
        expect(h.scrollLeft()).toBe(0);
        h.autoScroll.stop();
    });

    it("stop() 取消挂起的帧，之后 move 不再排帧", () => {
        const h = createHarness();
        h.autoScroll.down(NEAR_RIGHT, 10);
        h.autoScroll.move(NEAR_RIGHT, 10);
        h.autoScroll.stop();
        expect(h.pendingFrames()).toBe(0);
        h.autoScroll.move(NEAR_RIGHT, 10);
        expect(h.pendingFrames()).toBe(0);
        h.flushFrame();
        expect(h.scrollLeft()).toBe(0);
    });
});
