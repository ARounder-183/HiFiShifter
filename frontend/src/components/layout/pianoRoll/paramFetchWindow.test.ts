/**
 * 参数曲线取数窗口的纯契约。
 *
 * 【要钉死什么】请求窗口可以因为内存预算裁掉两侧余量，但**绝不能裁掉可见区**。
 * 旧实现把窗口硬钳到 200_000 帧，在 4K / 最小缩放下（可见 ~960s）右端只到
 * 可见区中间，后段参数线因此没有数据。
 */
import { expect, test } from "vitest";

import { MAX_PARAM_FRAMES, resolveParamFetchWindow } from "./paramFetchWindow";
import { timeToFrame } from "./utils";

test("远距滚动 + 宽视口：请求窗口必须覆盖可见区右端", () => {
    // 4K 窗口在 4 px/s 下约 960s 可见；模拟已经滚到 5000s。
    const window = resolveParamFetchWindow({
        visibleStartSec: 5000,
        visibleEndSec: 5960,
        framePeriodMs: 5,
    });
    const visibleStartFrame = timeToFrame(5000, 5);
    const visibleEndFrame = timeToFrame(5960, 5);
    expect(window.startFrame).toBeLessThanOrEqual(visibleStartFrame);
    expect(window.startFrame + window.frameCount).toBeGreaterThanOrEqual(visibleEndFrame + 1);
});

test("普通视口仍保留两侧余量", () => {
    const window = resolveParamFetchWindow({
        visibleStartSec: 100,
        visibleEndSec: 110,
        framePeriodMs: 5,
    });
    const visibleStartFrame = timeToFrame(100, 5);
    const visibleEndFrame = timeToFrame(110, 5);
    expect(window.startFrame).toBeLessThan(visibleStartFrame);
    expect(window.startFrame + window.frameCount).toBeGreaterThan(visibleEndFrame + 1);
    // 10s 视口、3 倍窗口 = 6000 帧左右；预算远大于它。
    expect(window.frameCount).toBeGreaterThanOrEqual(6000);
});

test("极端宽视口也不会把 frameCount 钳到可见区以内", () => {
    const window = resolveParamFetchWindow({
        visibleStartSec: 0,
        visibleEndSec: 10_000,
        framePeriodMs: 5,
    });
    const visibleFrames = timeToFrame(10_000, 5) + 1;
    expect(window.frameCount).toBeGreaterThanOrEqual(visibleFrames);
    expect(window.startFrame).toBe(0);
});

test("普通视口不降采样：stride = 1，requestCount = frameCount", () => {
    const window = resolveParamFetchWindow({
        visibleStartSec: 100,
        visibleEndSec: 110,
        framePeriodMs: 5,
    });
    expect(window.stride).toBe(1);
    expect(window.requestCount).toBe(window.frameCount);
});

test("★ 缩放到最小时采样点数被压到预算内，且仍覆盖可见区", () => {
    // 最小缩放（1 px/s）+ 1600px 视口 = 1600 s 可见；5 ms 帧周期 ≈ 320 000 帧。
    const visibleStartSec = 0;
    const visibleEndSec = 1600;
    const window = resolveParamFetchWindow({ visibleStartSec, visibleEndSec, framePeriodMs: 5 });
    expect(window.requestCount).toBeLessThanOrEqual(MAX_PARAM_FRAMES);
    expect(window.stride).toBeGreaterThan(1);
    // 覆盖不变量：最后一个采样点必须落在可见区右端之后。
    const visibleEndFrame = timeToFrame(visibleEndSec, 5);
    expect(window.startFrame + (window.requestCount - 1) * window.stride).toBeGreaterThanOrEqual(
        visibleEndFrame,
    );
    expect(window.startFrame).toBeLessThanOrEqual(timeToFrame(visibleStartSec, 5));
});

test("stride 恒为整数，且 requestCount × stride ≥ frameCount", () => {
    for (const visibleEndSec of [1, 60, 300, 900, 5000, 100_000]) {
        const window = resolveParamFetchWindow({
            visibleStartSec: 0,
            visibleEndSec,
            framePeriodMs: 5,
        });
        expect(Number.isInteger(window.stride)).toBe(true);
        expect(window.stride).toBeGreaterThanOrEqual(1);
        expect(window.requestCount * window.stride).toBeGreaterThanOrEqual(window.frameCount);
        expect(window.requestCount).toBeLessThanOrEqual(MAX_PARAM_FRAMES);
    }
});

test("非法输入不产生负 startFrame / 0 frameCount", () => {
    const window = resolveParamFetchWindow({
        visibleStartSec: Number.NaN,
        visibleEndSec: Number.NaN,
        framePeriodMs: Number.NaN,
    });
    expect(window.startFrame).toBeGreaterThanOrEqual(0);
    expect(window.frameCount).toBeGreaterThan(0);
    expect(window.requestCount).toBeGreaterThan(0);
    expect(window.stride).toBeGreaterThanOrEqual(1);
});

test("整工程缩放必须降采样：出站体积与采样点数挂钩", () => {
    // 332 s 工程、5 ms 帧周期、可见区就是整段 ⇒ 约 66 000 帧。
    // 旧预算 60 000 会让这条窗口以 stride=1 取 66 000 个点（两份数组 + JSON），
    // 现场出站因此达到 48 MB / 60 s，主线程被解析压住。
    const window = resolveParamFetchWindow({
        visibleStartSec: 0,
        visibleEndSec: 332,
        framePeriodMs: 5,
    });
    expect(window.frameCount).toBeGreaterThan(MAX_PARAM_FRAMES);
    expect(window.stride).toBeGreaterThanOrEqual(2);
    expect(window.requestCount).toBeLessThanOrEqual(MAX_PARAM_FRAMES);
    // 采样跨度必须覆盖整个基础窗口（与 `planParamStride` 的既有契约一致）。
    expect(window.requestCount * window.stride).toBeGreaterThanOrEqual(window.frameCount);
});
